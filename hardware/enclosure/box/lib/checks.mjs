// Numeric verification: optics, line-of-sight ray tests, clashes, clearances, stability.
import * as V from './vec.mjs';
import * as P from '../params.mjs';
import { meshOf } from './stl.mjs';
import { FPX } from './optics.mjs';

export function centroid(m) {
  const { pos, tri } = meshOf(m); let vol = 0; const c = [0, 0, 0];
  for (let t = 0; t < tri.length; t += 3) {
    const g = k => [pos[tri[t + k] * 3], pos[tri[t + k] * 3 + 1], pos[tri[t + k] * 3 + 2]]; const a = g(0), b = g(1), d = g(2);
    const v = V.dot(a, V.cross(b, d)) / 6; vol += v; for (let i = 0; i < 3; i++) c[i] += v * (a[i] + b[i] + d[i]) / 4;
  }
  return { vol, c: c.map(x => x / vol) };
}
export function fovDirs(c, roi = P.ROI_PX) {
  const hw = roi[0] / 2, hh = roi[1] / 2; const out = [];
  for (const [x, y] of [[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh], [0, -hh], [0, hh], [-hw, 0], [hw, 0]]) out.push(V.norm(V.dirToWorld(c.F.K, [x, y, -FPX])));
  return out;
}

export function runChecks({ T, mods, parts, ref, plate, feetWorld }) {
  const rep = {};
  rep.optics = mods.map(c => { const toBall = V.sub(P.BALL, c.pos);
    return { camera: 'C' + (c.i + 1), lensFront: c.pos.map(v => +v.toFixed(1)), distToBallCentre: +V.len(toBall).toFixed(1),
      axisToBallAngle: +V.angleBetween(c.f, toBall).toFixed(2), axisElevation: +V.deg(Math.asin(c.f[1])).toFixed(2),
      axisAzimuthFromMinusZ: +V.deg(Math.atan2(-c.f[0], -c.f[2])).toFixed(2), toeInVsBoxNormal: +V.angleBetween([c.f[0], 0, c.f[2]], V.mul(c.F.W.ez, -1)).toFixed(1),
      tilt: P.TILT, roll: P.ROLL[c.i], mmPerPxAtBall: +(V.len(toBall) * P.PIX_UM / 1000 / P.F_MM).toFixed(3) }; });
  const [c1, c2] = mods;
  rep.stereo = { convergenceAngleBetweenAxes: +V.angleBetween(c1.f, c2.f).toFixed(2), angleBetweenLinesToBall: +V.angleBetween(V.sub(P.BALL, c1.pos), V.sub(P.BALL, c2.pos)).toFixed(2),
    baselineLensFronts: +V.len(V.sub(c1.pos, c2.pos)).toFixed(1), boxYawFromTargetLine: P.PSI };

  // ---------- line of sight. Rays start on the FILTER front face (lens front - 5 mm).
  const obstacles = [...parts.map(p => ({ name: p.name, solid: p.solid })), ...ref.filter(r => !/^window|^ball|^glass|^filter/.test(r.name)).map(r => ({ name: r.name, solid: r.solid }))];
  const all = T.union(obstacles.map(o => o.solid));
  const B = P.VIEW_BOX; const grid = [];
  for (let i = 0; i <= 6; i++) for (let j = 0; j <= 3; j++) for (let k = 0; k <= 2; k++) grid.push([B.min[0] + (B.max[0] - B.min[0]) * i / 6, B.min[1] + (B.max[1] - B.min[1]) * j / 3, B.min[2] + (B.max[2] - B.min[2]) * k / 2]);
  const ballPts = [P.BALL]; for (let a = 0; a < 8; a++) { const t = a * Math.PI / 4; ballPts.push(V.add(P.BALL, [Math.cos(t) * P.BALL_R, Math.sin(t) * P.BALL_R, 0]), V.add(P.BALL, [0, Math.sin(t) * P.BALL_R, Math.cos(t) * P.BALL_R])); }
  const rayTest = (c, targets, label) => {
    const r = P.LENS.GLASS_D / 2 - 0.4, z = -P.FILTER.L - 0.05;
    const origins = [[0, 0], [r, 0], [-r, 0], [0, r], [0, -r]].map(([x, y]) => V.toWorld(c.F.K, [x, y, z]));
    let n = 0, blocked = 0; const by = {};
    for (const o of origins) for (const t of targets) {
      n++; const d = V.sub(t, o); const e = V.add(o, V.mul(d, 1 - 1 / V.len(d)));
      if (all.rayCast(o, e).length) { blocked++; for (const ob of obstacles) if (ob.solid.rayCast(o, e).length) by[ob.name] = (by[ob.name] || 0) + 1; }
    }
    return { camera: 'C' + (c.i + 1), target: label, rays: n, blocked, blockedBy: by };
  };
  rep.lineOfSight = [];
  for (const c of mods) {
    rep.lineOfSight.push(rayTest(c, ballPts, 'ball (centre + 16 surface points)'));
    rep.lineOfSight.push(rayTest(c, grid, `club/marker box X[${B.min[0]},${B.max[0]}] Y[${B.min[1]},${B.max[1]}] Z[${B.min[2]},${B.max[2]}] (7x4x3 grid)`));
    for (const [roi, lab] of [[P.ROI_PX, 'FOV ROI 640x320'], [P.SENSOR_PX, 'FOV full 640x480']])
      rep.lineOfSight.push(rayTest(c, fovDirs(c, roi).map(d => V.add(c.pos, V.mul(d, 700))), lab + ' corner/edge rays to 700 mm'));
  }
  rep.lineOfSightAllClear = rep.lineOfSight.every(r => r.blocked === 0);

  // ---------- clashes (interference volume > 0.5 mm3)
  const comps = [];
  for (const c of mods) { const k = c.i + 1;
    comps.push(['lens' + k, c.lens], ['filter' + k, c.filter], ['thumbscrew_sweep' + k, c.thumbSweep], ['camera' + k, c.cam], ['plugs+45mm_zone' + k, c.camClear.add(c.plugs)],
      ['ring' + k, c.board], ['led_optics' + k, c.optics], ['caps' + k, c.caps], ['j1' + k, c.j1], ['window' + k, c.window]); }
  comps.push(['plate', plate.world], ...ref.filter(r => r.name === 'controller').map(r => ['controller', r.solid]));
  rep.clashes = [];
  for (const [cn, cs] of comps) for (const p of parts) { const v = cs.intersect(p.solid).volume(); if (v > 0.5) rep.clashes.push({ component: cn, part: p.name, volume_mm3: +v.toFixed(1) }); }
  for (let i = 0; i < comps.length; i++) for (let j = i + 1; j < comps.length; j++) {
    if (/^(lens|filter|thumbscrew|camera|plugs)/.test(comps[i][0]) && /^(lens|filter|thumbscrew|camera|plugs)/.test(comps[j][0])) continue;  // same camera assembly
    const v = comps[i][1].intersect(comps[j][1]).volume(); if (v > 0.5) rep.clashes.push({ component: comps[i][0], part: comps[j][0], volume_mm3: +v.toFixed(1) }); }
  for (let i = 0; i < parts.length; i++) for (let j = i + 1; j < parts.length; j++) { const v = parts[i].solid.intersect(parts[j].solid).volume(); if (v > 0.5) rep.clashes.push({ component: parts[i].name, part: parts[j].name, volume_mm3: +v.toFixed(1) }); }

  // ---------- clearances (min gap, mm)
  rep.clearances = [];
  const gap = (a, b, name) => rep.clearances.push({ what: name, minGap: +a.minGap(b, 30).toFixed(2) });
  const part = n => parts.find(p => p.name === n).solid;
  const shell = T.union(parts.filter(p => /^tray|^lid/.test(p.name)).map(p => p.solid));
  for (const c of mods) { const k = c.i + 1;
    gap(part('baffle_c' + k), c.lens.add(c.filter), `C${k} baffle tube <-> lens + filter`);
    gap(part('baffle_c' + k), c.board.add(c.optics), `C${k} baffle <-> LED ring + optics`);
    gap(c.window, c.filter, `C${k} window <-> filter front`);
    gap(shell, c.board.add(c.optics).add(c.caps), `C${k} shell <-> LED ring/optics/caps`);
    gap(part('baffle_c' + k), c.caps.add(c.j1), `C${k} baffle <-> caps/J1`);
    gap(part('cradle_c' + k), c.thumbSweep, `C${k} cradle <-> thumbscrew sweep`);
    gap(c.board, c.thumbSweep, `C${k} LED ring <-> thumbscrew sweep`);
    gap(shell, c.camClear.add(c.plugs).add(c.cam), `C${k} shell <-> camera + plug zone`);
  }
  gap(shell, plate.world, 'shell <-> plate (pads touch by design)');

  // ---------- stability
  const items = [];
  for (const p of parts) { const { vol, c } = centroid(p.solid); items.push({ name: p.name, g: vol / 1000 * 1.27 * 0.85, c }); }
  { const { vol, c } = centroid(plate.world); items.push({ name: 'plate', g: vol / 1000 * 2.70, c }); }
  for (const c of mods) items.push({ name: 'camera', g: 75, c: centroid(c.cam).c }, { name: 'lens+filter', g: 125, c: centroid(c.lens).c }, { name: 'ring', g: 45, c: centroid(c.board).c }, { name: 'window', g: 36, c: centroid(c.window).c });
  const ctrl = ref.find(r => r.name === 'controller'); items.push({ name: 'controller', g: 60, c: centroid(ctrl.solid).c });
  const tot = items.reduce((s, i) => s + i.g, 0); const com = [0, 1, 2].map(a => items.reduce((s, i) => s + i.g * i.c[a], 0) / tot);
  const F = feetWorld.map(p => [p[0], p[2]]); let margin = 1e9; let inside = true;
  for (let i = 0; i < 3; i++) { const a = F[i], b = F[(i + 1) % 3], o = F[(i + 2) % 3];
    const nn = [-(b[1] - a[1]), b[0] - a[0]]; const L = Math.hypot(...nn);
    const s = ((com[0] - a[0]) * nn[0] + (com[2] - a[1]) * nn[1]) / L, so = ((o[0] - a[0]) * nn[0] + (o[1] - a[1]) * nn[1]) / L;
    const sd = Math.sign(so) * s; margin = Math.min(margin, sd); if (sd < 0) inside = false; }
  rep.stability = { estMass_g: Math.round(tot), massBreakdown_g: Object.fromEntries(Object.entries(items.reduce((m, i) => { const k = i.name.replace(/_c\d|_left|_right/, ''); m[k] = (m[k] || 0) + i.g; return m; }, {})).map(([k, v]) => [k, Math.round(v)])),
    centreOfMass: com.map(v => +v.toFixed(0)), comInsideFeetTriangle: inside, minDistComToTriangleEdge: +margin.toFixed(1),
    tipAngleDeg: +V.deg(Math.atan2(margin, com[1])).toFixed(1), note: 'PETG/ASA at 85% effective density; camera 75 g, lens+filter 125 g, ring 45 g ASSUMED' };
  const ballM = T.M.sphere(P.BALL_R, 48).translate(P.BALL);
  rep.closestToBall = parts.map(p => ({ part: p.name, gapToBallSurface: +ballM.minGap(p.solid, 1000).toFixed(0) })).sort((a, b) => a.gapToBallSurface - b.gapToBallSurface).slice(0, 4);
  return rep;
}
