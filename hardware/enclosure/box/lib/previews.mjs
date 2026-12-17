// Preview renders (offline software rasterizer).
import path from 'node:path';
import * as V from './vec.mjs';
import * as P from '../params.mjs';
import { meshOf } from './stl.mjs';
import { render } from './render.mjs';
import { fovDirs } from './checks.mjs';

export function renderAll({ dir, parts, ref, mods, report, BX, plate, only }) {
  const shellNames = /^(tray|lid)/;
  const meshes = [...parts.map(p => ({ name: p.name, mesh: meshOf(p.solid), color: p.color, shell: shellNames.test(p.name) })),
    ...ref.map(r => ({ name: r.name, mesh: meshOf(r.solid), color: r.color, alpha: r.alpha }))];
  const sight = [], fov = [], scene = [];
  for (const c of mods) {
    sight.push({ a: c.pos, b: P.BALL, color: [220, 0, 0], width: 2 });
    fov.push({ a: c.pos, b: V.add(c.pos, V.mul(c.f, V.len(V.sub(P.AIM, c.pos)) + 60)), color: [0, 90, 230], width: 1 });
    const d = V.len(V.sub(P.BALL, c.pos)) + 80; const fd = fovDirs(c).slice(0, 4).map(v => V.add(c.pos, V.mul(v, d)));
    for (let i = 0; i < 4; i++) { fov.push({ a: c.pos, b: fd[i], color: [150, 150, 150], width: 1 }); fov.push({ a: fd[i], b: fd[(i + 1) % 4], color: [150, 150, 150], width: 1 }); }
  }
  scene.push({ a: [-350, 0, 0], b: [550, 0, 0], color: [0, 150, 0], width: 2 }, { a: [0, 0, -150], b: [0, 0, 600], color: [170, 205, 170], width: 1 });
  const B = P.VIEW_BOX; const bx = [B.min, B.max]; const corner = (i, j, k) => [bx[i][0], bx[j][1], bx[k][2]];
  for (const [a, b] of [[[0, 0, 0], [1, 0, 0]], [[0, 1, 0], [1, 1, 0]], [[0, 0, 1], [1, 0, 1]], [[0, 1, 1], [1, 1, 1]], [[0, 0, 0], [0, 1, 0]], [[1, 0, 0], [1, 1, 0]], [[0, 0, 1], [0, 1, 1]], [[1, 0, 1], [1, 1, 1]], [[0, 0, 0], [0, 0, 1]], [[1, 0, 0], [1, 0, 1]], [[0, 1, 0], [0, 1, 1]], [[1, 1, 0], [1, 1, 1]]])
    scene.push({ a: corner(...a), b: corner(...b), color: [255, 150, 0], width: 1 });
  const items = (shellAlpha, filter = () => true) => meshes.filter(filter).map(m => ({ mesh: m.mesh, color: m.color, alpha: m.shell ? shellAlpha : m.alpha }));
  const noBall = m => m.name !== 'ball';
  const bc = V.toWorld(BX, [0, 70, 90]);                    // box centre
  const at = (du, dy, dw, dist) => V.add(bc, V.mul(V.norm(V.add(V.add(V.mul(BX.ex, du), V.mul(BX.ey, dy)), V.mul(BX.ez, dw))), dist));
  const o = report.optics, s = report.stereo;
  const cap = `C1 ${o[0].distToBallCentre}MM  C2 ${o[1].distToBallCentre}MM  CONVERGENCE ${s.convergenceAngleBetweenAxes} DEG`;
  const sceneC = V.mul(V.add(bc, P.BALL), 0.5);
  const views = [
    ['hero_3q.png', { items: items(1, noBall), lines: [], eye: at(-0.55, 0.42, -0.72, 1500), target: bc, up: [0, 1, 0], title: 'BOX VERSION - 3/4 VIEW FROM THE BALL SIDE' }],
    ['hero_rear.png', { items: items(1, noBall), lines: [], eye: at(0.6, 0.45, 0.66, 1500), target: bc, up: [0, 1, 0], title: 'REAR: USB3 X2, PICO USB, XT30, VENTS' }],
    ['scene_3q.png', { items: items(1), lines: [...sight, ...scene], eye: V.add(sceneC, [-700, 650, -520]), target: sceneC, title: 'SCENE  ' + cap }],
    ['top.png', { items: items(1), lines: [...sight, ...fov, ...scene], eye: [sceneC[0], 2500, sceneC[2]], target: sceneC, up: [0, 0, -1], title: 'TOP (X RIGHT = TARGET, GOLFER AT TOP)  ' + cap }],
    ['side.png', { items: items(1), lines: [...sight, ...scene], eye: V.add(sceneC, V.mul(BX.ex, -2500)), target: sceneC, up: [0, 1, 0], title: 'SIDE, LOOKING ALONG THE BOX (FROM THE C1 END)' }],
    ['side_plusZ.png', { items: items(1), lines: [...sight, ...fov, ...scene], eye: V.add(sceneC, [0, 0, 2500]), target: sceneC, up: [0, 1, 0], title: 'SIDE FROM +Z (X RIGHT = TARGET)' }],
    ['cutaway.png', { items: items(0.18, noBall), lines: [], eye: at(-0.5, 0.75, -0.45, 1500), target: bc, title: 'CUTAWAY: SHELL TRANSLUCENT (PLATE, CRADLES, CAMERAS, RINGS, BAFFLES, CONTROLLER)' }],
    ['cutaway_top.png', { items: items(0.15, noBall), lines: sight, eye: V.add(bc, [0, 2000, 0]), target: bc, up: V.mul(BX.ez, -1), title: 'CUTAWAY TOP (FRONT FACE AT THE TOP)' }],
    ['from_ball.png', { items: items(1, noBall), lines: [], eye: [P.BALL[0], P.BALL[1] + 4, P.BALL[2]], target: bc, up: [0, 1, 0], title: 'VIEW FROM THE BALL' }],
  ];
  for (const [f, opt] of views) if (!only || only.includes(f)) render({ width: 1400, height: 1000, file: path.join(dir, f), ...opt });
  if (!only || only.includes('bench.png')) {
    const keep = /^(plate|camera|lens|ring|controller|thumbs)|cradle/;
    const its = meshes.filter(m => keep.test(m.name)).map(m => ({ mesh: m.mesh, color: m.color }));
    const c = V.toWorld(BX, [0, 30, 70]);
    render({ items: its, lines: [], width: 1400, height: 900, file: path.join(dir, 'bench.png'), eye: V.add(c, V.add(V.mul(BX.ey, 900), V.mul(BX.ez, 700))), target: c, up: BX.ey, title: 'OPTICAL BENCH: ONE 6 MM AL PLATE, TWO CRADLES, CONTROLLER' });
  }
}
