// Preview renders (offline software rasterizer).
import path from 'node:path';
import * as V from './vec.mjs';
import * as P from '../params.mjs';
import { meshOf } from './stl.mjs';
import { render } from './render.mjs';
import { fromPlane } from './skeleton.mjs';

export function sceneItems(ctx, { shellAlpha = 1, hideRef = false } = {}) {
  const its = [];
  for (const p of ctx.parts) its.push({ name: p.name, mesh: meshOf(p.solid), color: p.color, alpha: p.shell ? shellAlpha : undefined });
  for (const r of ctx.ref) if (!hideRef || r.name === 'ball' || /^window/.test(r.name)) its.push({ name: r.name, mesh: meshOf(r.solid), color: r.color, alpha: r.alpha });
  return its;
}
export function heroViews(ctx) {
  const tgt = fromPlane(430, 270, 20);
  return {
    hero: { eye: V.add(tgt, V.add(V.mul(P.PLANE_D, -650), V.add(V.mul(P.PLANE_M, 900), [0, 380, 0]))), target: tgt },
    side: { eye: V.add(tgt, V.mul(P.PLANE_M, 2500)), target: fromPlane(300, 250, 0) },
  };
}
export function quickRender(ctx) {
  const items = sceneItems(ctx);
  const v = heroViews(ctx);
  render({ items, width: 1000, height: 900, file: path.join(ctx.PRE, 'q_hero.png'), ...v.hero, title: 'QUICK HERO' });
  render({ items, width: 1000, height: 800, file: path.join(ctx.PRE, 'q_side.png'), ...v.side, title: 'QUICK SIDE (ARM SIDE)' });
}

import { fovDirs } from './checks.mjs';
export function renderAll(ctx, report) {
  const { T, mods, PRE } = ctx;
  const base = sceneItems(ctx);
  const ground = { name: 'ground', mesh: meshOf(T.cyl(900, -2, -0.6, 96).rotate([-90, 0, 0]).translate([0, 0, 0]).translate(fromPlane(250, 0, 0))), color: [255, 255, 255] };
  const groundTop = { ...ground, mesh: meshOf(T.M.cylinder(1.4, 560, 560, 128).rotate([90, 0, 0]).translate(V.add(fromPlane(260, 0, 0), [0, -0.5, 0]))) };
  const lines = [];
  for (const c of mods.cams) {
    lines.push({ a: c.pos, b: P.BALL, color: [220, 0, 0], width: 2 });
    lines.push({ a: c.pos, b: V.add(c.pos, V.mul(c.f, V.len(V.sub(P.AIM, c.pos)) + 60)), color: [0, 90, 230], width: 1 });
    const d = V.len(V.sub(P.BALL, c.pos)) + 80;
    const fd = fovDirs(c).slice(0, 4).map(v => V.add(c.pos, V.mul(v, d)));
    for (let i = 0; i < 4; i++) { lines.push({ a: c.pos, b: fd[i], color: [140, 140, 140], width: 1 }); lines.push({ a: fd[i], b: fd[(i + 1) % 4], color: [140, 140, 140], width: 1 }); }
  }
  lines.push({ a: [-350, 0, 0], b: [500, 0, 0], color: [0, 150, 0], width: 2 });
  const B = P.VIEW_BOX; const bx = [B.min, B.max]; const corner = (i, j, k) => [bx[i][0], bx[j][1], bx[k][2]];
  for (const [a, b] of [[[0, 0, 0], [1, 0, 0]], [[0, 1, 0], [1, 1, 0]], [[0, 0, 1], [1, 0, 1]], [[0, 1, 1], [1, 1, 1]], [[0, 0, 0], [0, 1, 0]], [[1, 0, 0], [1, 1, 0]], [[0, 0, 1], [0, 1, 1]], [[1, 0, 1], [1, 1, 1]], [[0, 0, 0], [0, 0, 1]], [[1, 0, 0], [1, 0, 1]], [[0, 1, 0], [0, 1, 1]], [[1, 1, 0], [1, 1, 1]]])
    lines.push({ a: corner(...a), b: corner(...b), color: [255, 140, 0], width: 1 });
  const o = report.optics, s = report.stereo;
  const cap = `C1 ${o[0].distToBallCentre}MM AX-BALL ${o[0].axisToBallAngle}  C2 ${o[1].distToBallCentre}MM AX-BALL ${o[1].axisToBallAngle}  CONV ${s.convergenceAngleBetweenAxes}`;
  const shellA = a => base.map(it => ({ ...it, alpha: ctx.parts.find(p => p.name === it.name)?.shell ? a : it.alpha }));
  const v = heroViews(ctx);
  const tgt = fromPlane(430, 270, 20);
  const D = P.PLANE_D, Mw = P.PLANE_M;
  const views = [
    ['hero_3q.png', { items: [...base, groundTop], eye: v.hero.eye, target: v.hero.target, title: 'LAMP HOUSING - 3/4 VIEW (ARM SIDE)', width: 1400, height: 1200, scale: 1.55 }],
    ['hero_front.png', { items: [...base, groundTop], eye: V.add(tgt, V.add(V.mul(D, -900), V.add(V.mul(Mw, -650), [0, 330, 0]))), target: tgt, title: 'LAMP HOUSING - 3/4 VIEW (FRONT, HATCH SIDE)', width: 1400, height: 1200, scale: 1.55 }],
    ['side_sightlines.png', { items: base, lines, eye: V.add(fromPlane(260, 250, 0), V.mul(Mw, 2500)), target: fromPlane(260, 250, 0), title: 'SIDE (ARM SIDE), SIGHT LINES  ' + cap, width: 1500, height: 1000 }],
    ['cutaway_side.png', { items: shellA(0.18), lines, eye: V.add(fromPlane(330, 250, 0), V.mul(Mw, 2500)), target: fromPlane(330, 250, 0), title: 'CUTAWAY SIDE (SHELLS TRANSLUCENT)', width: 1500, height: 1100 }],
    ['cutaway_iso.png', { items: shellA(0.18), eye: V.add(tgt, V.add(V.mul(D, -650), V.add(V.mul(Mw, 900), [0, 380, 0]))), target: tgt, title: 'CUTAWAY 3/4: ALUMINIUM SKELETON, CAMERAS, CONTROLLER', width: 1400, height: 1200 }],
    ['from_ball.png', { items: base, lines, eye: [-150, 110, -120], target: fromPlane(380, 230, 0), title: 'VIEW FROM BEHIND THE BALL', width: 1400, height: 1050 }],
    ['top.png', { items: base, lines, eye: V.add(fromPlane(250, 0, 0), [0, 2000, 0]), target: fromPlane(250, 0, 0), up: [0, 0, -1], title: 'TOP (X RIGHT = TARGET, GOLFER AT TOP)', width: 1400, height: 1050 }],
  ];
  for (const [f, opt] of views) render({ file: path.join(PRE, f), ...opt });
  // module close-ups (cutaway) along their side
  for (const c of mods.cams) {
    const t = V.add(c.pos, V.mul(c.f, -60));
    render({ items: shellA(0.15), lines, width: 1100, height: 950, file: path.join(PRE, `module_c${c.i + 1}_cutaway.png`),
      eye: V.add(t, V.add(V.mul(Mw, -600), [0, 200, 0])), target: t, scale: 2.3, title: `C${c.i + 1} MODULE CUTAWAY (FROM THE HATCH SIDE)` });
    render({ items: base, width: 900, height: 900, file: path.join(PRE, `module_c${c.i + 1}_front.png`),
      eye: V.add(c.pos, V.mul(c.f, 600)), target: c.pos, scale: 3.6, title: `C${c.i + 1} SEEN ALONG ITS AXIS` });
  }
  // aluminium skeleton only
  const keep = /^(plate_|tube_|bolts|camera|lens|ring|controller)/;
  render({ items: base.filter(it => keep.test(it.name) || /carrier|bracket/.test(it.name)), width: 1400, height: 1100, file: path.join(PRE, 'skeleton.png'),
    eye: V.add(tgt, V.add(V.mul(D, -300), V.add(V.mul(Mw, 1200), [0, 300, 0]))), target: tgt, title: 'HIDDEN ALUMINIUM SKELETON (KEEL, TUBES, GUSSET, HEAD PLATE) + CAMERAS' });
}
export function debugView(ctx, file, eye, target, scale) {
  render({ items: sceneItems(ctx), width: 1000, height: 800, file, eye, target, scale, title: 'DEBUG' });
}
