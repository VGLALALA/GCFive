// Preview renders (offline software rasterizer) with ball, sight lines, optical axes, target line, FOV.
import path from 'node:path';
import * as V from './vec.mjs';
import * as P from '../params.mjs';
import { meshOf } from './stl.mjs';
import { render } from './render.mjs';
import { fovDirs } from './checks.mjs';

export function renderAll({ dir, parts, ref, mods, report, bench }) {
  const shellNames = new Set(['base_front', 'base_rear', 'neck', 'head', 'bezel_c1', 'bezel_c2', 'hatch_c1', 'hatch_c2']);
  const meshes = [...parts.map(p => ({ name: p.name, mesh: meshOf(p.solid), color: p.color, shell: shellNames.has(p.name) })),
    ...ref.map(r => ({ name: r.name, mesh: meshOf(r.solid), color: r.color, alpha: r.alpha }))];
  const lines = [];
  for (const c of mods.cams) {
    lines.push({ a: c.pos, b: P.BALL, color: [220, 0, 0], width: 2 });                     // sight line to ball
    lines.push({ a: c.pos, b: V.add(c.pos, V.mul(c.f, V.len(V.sub(P.AIM, c.pos)) + 60)), color: [0, 90, 230], width: 1 });   // optical axis
    const d = V.len(V.sub(P.BALL, c.pos)) + 80;
    const fd = fovDirs(c).slice(0, 4).map(v => V.add(c.pos, V.mul(v, d)));
    for (let i = 0; i < 4; i++) { lines.push({ a: c.pos, b: fd[i], color: [140, 140, 140], width: 1 }); lines.push({ a: fd[i], b: fd[(i + 1) % 4], color: [140, 140, 140], width: 1 }); }
  }
  lines.push({ a: [-350, 0, 0], b: [500, 0, 0], color: [0, 150, 0], width: 2 });          // target line (X axis on the ground)
  lines.push({ a: [0, 0, -150], b: [0, 0, 600], color: [160, 200, 160], width: 1 });      // ball lateral line
  const B = P.VIEW_BOX; const bx = [B.min, B.max];
  const corner = (i, j, k) => [bx[i][0], bx[j][1], bx[k][2]];
  for (const [a, b] of [[[0, 0, 0], [1, 0, 0]], [[0, 1, 0], [1, 1, 0]], [[0, 0, 1], [1, 0, 1]], [[0, 1, 1], [1, 1, 1]], [[0, 0, 0], [0, 1, 0]], [[1, 0, 0], [1, 1, 0]], [[0, 0, 1], [0, 1, 1]], [[1, 0, 1], [1, 1, 1]], [[0, 0, 0], [0, 0, 1]], [[1, 0, 0], [1, 0, 1]], [[0, 1, 0], [0, 1, 1]], [[1, 1, 0], [1, 1, 1]]])
    lines.push({ a: corner(...a), b: corner(...b), color: [255, 140, 0], width: 1 });
  const items = (shellAlpha) => meshes.map(m => ({ mesh: m.mesh, color: m.color, alpha: m.shell ? shellAlpha : m.alpha }));
  const tgt = [170, 200, 230];
  const o = report.optics, s = report.stereo;
  const cap = `C1 ${o[0].distToBallCentre}MM AX-BALL ${o[0].axisToBallAngle}  C2 ${o[1].distToBallCentre}MM AX-BALL ${o[1].axisToBallAngle}  CONV ${s.convergenceAngleBetweenAxes}`;
  const views = [
    ['iso_front.png', { eye: V.add(tgt, [-700, 520, -620]), target: tgt, title: 'ISO FROM BALL SIDE  ' + cap }, 1],
    ['iso_rear.png', { eye: V.add(tgt, [800, 500, 750]), target: tgt, title: 'ISO FROM REAR (+X +Z)' }, 1],
    ['top.png', { eye: [tgt[0], 2000, tgt[2]], target: tgt, up: [0, 0, -1], title: 'TOP (X RIGHT = TARGET, GOLFER AT TOP)' }, 1],
    ['side_from_plusZ.png', { eye: [tgt[0], tgt[1], 2500], target: tgt, title: 'SIDE FROM +Z (X RIGHT = TARGET)' }, 1],
    ['cutaway_iso.png', { eye: V.add(tgt, [-700, 520, -620]), target: tgt, title: 'CUTAWAY: SHELL TRANSLUCENT' }, 0.22],
    ['cutaway_side.png', { eye: [tgt[0], tgt[1], 2500], target: tgt, title: 'CUTAWAY SIDE FROM +Z' }, 0.22],
    ['from_ball.png', { eye: [-150, 120, -120], target: [250, 200, 320], title: 'VIEW FROM BEHIND THE BALL' }, 1],
  ];
  if (process.env.EXTRA_VIEW) { const e = JSON.parse(process.env.EXTRA_VIEW); render({ items: items(e.alpha ?? 1), lines, width: 1000, height: 800, file: e.file, eye: e.eye, target: e.target, up: e.up || [0, 1, 0], scale: e.scale, title: 'DEBUG' }); return; }
  for (const [f, opt, al] of views) render({ items: items(al), lines, width: 1400, height: 1050, file: path.join(dir, f), ...opt });
  // optical bench seen along the plate normal (from the camera side), with brackets/carriers/cameras
  if (bench) {
    const keep = new Set(['plate_cam1', 'plate_cam2', 'plate_spine', 'camera1', 'camera2', 'lens1', 'lens2', 'ring1', 'ring2']);
    const its = [...meshes.filter(m => keep.has(m.name) || /carrier|bracket/.test(m.name)).map(m => ({ mesh: m.mesh, color: m.color, alpha: /ring/.test(m.name) ? 0.35 : undefined }))];
    const c = V.toWorld(bench.BF, [150, -47, -40]);
    render({ items: its, lines: [], width: 1400, height: 800, file: path.join(dir, 'bench_plates.png'), eye: V.add(c, V.mul(bench.BF.ez, 800)), target: c, up: bench.BF.ey, title: 'ALUMINIUM BENCH (6 MM PLATES) SEEN FROM THE CAMERA SIDE' });
  }
  // close-ups of each camera module (cutaway)
  for (const c of mods.cams) {
    const t = V.add(c.pos, V.mul(c.f, -50));
    const side = V.norm(V.cross(c.f, [0, 1, 0]));
    render({ items: items(0.2), lines, width: 1000, height: 900, file: path.join(dir, `module_c${c.i + 1}_closeup.png`),
      eye: V.add(t, V.add(V.mul(side, -500), V.add(V.mul(c.f, 300), [0, 250, 0]))), target: t, scale: 2.6, title: `C${c.i + 1} MODULE CUTAWAY` });
    render({ items: items(1), lines: [], width: 900, height: 900, file: path.join(dir, `module_c${c.i + 1}_front.png`),
      eye: V.add(c.pos, V.mul(c.f, 600)), target: c.pos, up: [0, 1, 0], scale: 4, title: `C${c.i + 1} SEEN ALONG ITS AXIS` });
  }
}
