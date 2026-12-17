// Preview renders (offline software rasterizer) with ball, sight lines, optical axes, target line, FOV.
import path from 'node:path';
import * as V from './vec.mjs';
import * as P from '../params.mjs';
import { meshOf } from './stl.mjs';
import { render } from './render.mjs';
import { fovDirs } from './checks.mjs';

export function renderAll({ dir, parts, ref, mods, report, bench, BX }) {
  const meshes = [...parts.map(p => ({ name: p.name, mesh: meshOf(p.solid), color: p.color, shell: !!p.shell })),
    ...ref.map(r => ({ name: r.name, mesh: meshOf(r.solid), color: r.color, alpha: r.alpha }))];
  const sight = [], scene = [];
  for (const c of mods.cams) {
    sight.push({ a: c.pos, b: P.BALL, color: [220, 0, 0], width: 2 });
    sight.push({ a: c.pos, b: V.add(c.pos, V.mul(c.f, V.len(V.sub(P.AIM, c.pos)) + 60)), color: [0, 90, 230], width: 1 });
    const d = V.len(V.sub(P.BALL, c.pos)) + 80;
    const fd = fovDirs(c).slice(0, 4).map(v => V.add(c.pos, V.mul(v, d)));
    for (let i = 0; i < 4; i++) { sight.push({ a: c.pos, b: fd[i], color: [150, 150, 150], width: 1 }); sight.push({ a: fd[i], b: fd[(i + 1) % 4], color: [150, 150, 150], width: 1 }); }
  }
  scene.push({ a: [-350, 0, 0], b: [520, 0, 0], color: [0, 150, 0], width: 2 });          // target line (X axis on the ground)
  scene.push({ a: [0, 0, -150], b: [0, 0, 520], color: [160, 200, 160], width: 1 });
  const vb = [];
  const B = P.VIEW_BOX; const bx = [B.min, B.max];
  const corner = (i, j, k) => [bx[i][0], bx[j][1], bx[k][2]];
  for (const [a, b] of [[[0, 0, 0], [1, 0, 0]], [[0, 1, 0], [1, 1, 0]], [[0, 0, 1], [1, 0, 1]], [[0, 1, 1], [1, 1, 1]], [[0, 0, 0], [0, 1, 0]], [[1, 0, 0], [1, 1, 0]], [[0, 0, 1], [0, 1, 1]], [[1, 0, 1], [1, 1, 1]], [[0, 0, 0], [0, 0, 1]], [[1, 0, 0], [1, 0, 1]], [[0, 1, 0], [0, 1, 1]], [[1, 1, 0], [1, 1, 1]]])
    vb.push({ a: corner(...a), b: corner(...b), color: [255, 140, 0], width: 1 });
  const items = (shellAlpha, filt = () => true) => meshes.filter(filt).map(m => ({ mesh: m.mesh, color: m.color, alpha: m.shell ? shellAlpha : m.alpha }));
  const boxC = V.toWorld(BX.F, [0, 170, 80]);
  const fwd = V.mul(BX.F.ez, -1), right = BX.F.ex;
  const o = report.optics, s = report.stereo;
  const cap = `C1 ${o[0].distToBallCentre}MM  C2 ${o[1].distToBallCentre}MM  CONVERGENCE ${s.convergenceAngleBetweenAxes} DEG`;
  const onlyProduct = m => !/^ball$/.test(m.name);
  const W = 1400, H = 1050;
  // hero: product alone, 3/4 from front-left-above, light grey background
  render({ items: items(1, onlyProduct), lines: [], width: 1200, height: 1200, file: path.join(dir, 'hero_3q.png'),
    eye: V.add(boxC, V.add(V.add(V.mul(fwd, 700), V.mul(right, -520)), [0, 380, 0])), target: boxC, bg: [236, 238, 241], title: 'UPRIGHT BOX  180 W X 314 H (+12 FEET) X ' + report.box.overallDepth + ' D' });
  render({ items: items(1, onlyProduct), lines: [], width: 1200, height: 1200, file: path.join(dir, 'hero_3q_right.png'),
    eye: V.add(boxC, V.add(V.add(V.mul(fwd, 650), V.mul(right, 600)), [0, 250, 0])), target: boxC, bg: [236, 238, 241], title: 'UPRIGHT BOX - FRONT RIGHT' });
  render({ items: items(1, onlyProduct), lines: [], width: 1200, height: 1200, file: path.join(dir, 'rear_3q.png'),
    eye: V.add(boxC, V.add(V.add(V.mul(fwd, -700), V.mul(right, 450)), [0, 400, 0])), target: boxC, bg: [236, 238, 241], title: 'REAR: USB3 X2, XT30, PICO USB, VENTS' });
  const tgt = V.mul(V.add(boxC, P.BALL), 0.5);
  const views = [
    ['scene_iso.png', { eye: V.add(tgt, [-700, 520, -620]), target: tgt, title: 'SCENE FROM BALL SIDE  ' + cap }, 1, [...sight, ...scene, ...vb]],
    ['top.png', { eye: [tgt[0], 2000, tgt[2]], target: tgt, up: [0, 0, -1], title: 'TOP (X RIGHT = TARGET, GOLFER AT TOP)' }, 1, [...sight, ...scene]],
    ['side_sightlines.png', { eye: V.add(V.toWorld(BX.F, [0, 160, 0]), V.mul(right, 2500)), target: V.toWorld(BX.F, [0, 160, -200]), title: 'SIDE (LOOKING ALONG -X OF THE BOX): RED = LENS TO BALL, BLUE = AXIS, GREY = ROI FOV' }, 1, [...sight, ...scene]],
    ['cutaway_side.png', { eye: V.add(V.toWorld(BX.F, [0, 170, 80]), V.mul(right, 2500)), target: V.toWorld(BX.F, [0, 170, 80]), scale: 2.6, title: 'CUTAWAY SIDE: SHELL TRANSLUCENT' }, 0.18, sight],
    ['cutaway_iso.png', { eye: V.add(boxC, V.add(V.add(V.mul(fwd, 600), V.mul(right, -500)), [0, 420, 0])), target: boxC, scale: 2.4, title: 'CUTAWAY: SHELL TRANSLUCENT' }, 0.2, []],
    ['from_ball.png', { eye: [-120, 90, -100], target: V.toWorld(BX.F, [0, 170, 60]), title: 'VIEW FROM BEHIND THE BALL' }, 1, [...scene]],
  ];
  for (const [f, opt, al, ln] of views) render({ items: items(al), lines: ln, width: W, height: H, file: path.join(dir, f), ...opt });
  // front view straight on (+ windows), with knee visible
  render({ items: items(1, onlyProduct), lines: [], width: 1000, height: 1200, file: path.join(dir, 'front.png'),
    eye: V.add(boxC, V.mul(fwd, 1500)), target: boxC, scale: 3.0, bg: [236, 238, 241], title: 'FRONT (FACING THE BALL)' });
  // bench plate seen along its normal
  const keep = new Set(['plate_bench', 'camera1', 'camera2', 'lens1', 'lens2', 'ring1', 'ring2', 'plugs1', 'plugs2']);
  const its = meshes.filter(m => keep.has(m.name) || /carrier|bracket/.test(m.name)).map(m => ({ mesh: m.mesh, color: m.color, alpha: /ring/.test(m.name) ? 0.35 : undefined }));
  const pc = V.toWorld(bench.BF, [90, -55, -40]);
  render({ items: its, lines: [], width: 1000, height: 1200, file: path.join(dir, 'bench_plate.png'), eye: V.add(pc, V.mul(bench.BF.ez, -900)), target: pc, up: [0, 1, 0], title: 'ALUMINIUM BENCH PLATE (6 MM) FROM THE OUTSIDE' });
  for (const c of mods.cams) {
    render({ items: items(1), lines: [], width: 900, height: 900, file: path.join(dir, `module_c${c.i + 1}_front.png`),
      eye: V.add(c.pos, V.mul(c.f, 600)), target: c.pos, up: [0, 1, 0], scale: 4, title: `C${c.i + 1} SEEN ALONG ITS AXIS` });
  }
}
