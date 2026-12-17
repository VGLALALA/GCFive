// Numeric verification: optics, line-of-sight ray tests, clashes, clearances, stability.
import * as V from './vec.mjs';
import * as P from '../params.mjs';
import { meshOf } from './stl.mjs';

export function centroid(m) {
  const { pos, tri } = meshOf(m); let vol = 0; const c = [0, 0, 0];
  for (let t = 0; t < tri.length; t += 3) {
    const a = [pos[tri[t] * 3], pos[tri[t] * 3 + 1], pos[tri[t] * 3 + 2]], b = [pos[tri[t + 1] * 3], pos[tri[t + 1] * 3 + 1], pos[tri[t + 1] * 3 + 2]], d = [pos[tri[t + 2] * 3], pos[tri[t + 2] * 3 + 1], pos[tri[t + 2] * 3 + 2]];
    const v = V.dot(a, V.cross(b, d)) / 6; vol += v;
    for (let i = 0; i < 3; i++) c[i] += v * (a[i] + b[i] + d[i]) / 4;
  }
  return { vol, c: c.map(x => x / vol) };
}

// ray directions of the sensor (ROI) corners / edge midpoints in the camera frame (z backwards)
export function fovDirs(c, roi = P.ROI_PX) {
  const f = P.F_MM * 1000 / P.PIX_UM; const hw = roi[0] / 2, hh = roi[1] / 2; const out = [];
  for (const [x, y] of [[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh], [0, -hh], [0, hh], [-hw, 0], [hw, 0]])
    out.push(V.norm(V.dirToWorld(c.F.K, [x, y, -f])));
  return out;
}

export function runChecks({ T, mods, bench, parts, ref, ctrl, keepFree, anchors, BX }) {
  const rep = { units: 'mm, deg' };
  const [c1, c2] = mods.cams;
  // ---------- optics
  rep.optics = mods.cams.map(c => {
    const toBall = V.sub(P.BALL, c.pos);
    return { camera: 'C' + (c.i + 1), lensFront: c.pos.map(v => +v.toFixed(1)), distToBallCentre: +V.len(toBall).toFixed(1),
      axisToBallAngle: +V.angleBetween(c.f, toBall).toFixed(2), axisElevation: +V.deg(Math.asin(c.f[1])).toFixed(2),
      axisAzimuthFromMinusZ: +V.deg(Math.atan2(-c.f[0], -c.f[2])).toFixed(2), roll: c.i ? P.C2_ROLL : P.C1_ROLL,
      fovDeg_ROI: [+(2 * V.deg(Math.atan(P.ROI_PX[0] * P.PIX_UM / 2000 / P.F_MM))).toFixed(1), +(2 * V.deg(Math.atan(P.ROI_PX[1] * P.PIX_UM / 2000 / P.F_MM))).toFixed(1)],
      mmPerPxAtBall: +(V.len(toBall) * P.PIX_UM / 1000 / P.F_MM).toFixed(3) };
  });
  rep.stereo = { convergenceAngleBetweenAxes: +V.angleBetween(c1.f, c2.f).toFixed(2),
    angleBetweenLinesToBall: +V.angleBetween(V.sub(P.BALL, c1.pos), V.sub(P.BALL, c2.pos)).toFixed(2),
    baselineLensFronts: +V.len(V.sub(c1.pos, c2.pos)).toFixed(1) };

  // ---------- line of sight: obstacles = every printed part + plates + all components except windows/ball
  const obstacles = [...parts.map(p => ({ name: p.name, solid: p.solid })), ...ref.filter(r => !/^window|^ball|^glass|^filterGlass/.test(r.name)).map(r => ({ name: r.name, solid: r.solid }))];
  const all = T.union(obstacles.map(o => o.solid));
  const grid = [];
  const B = P.VIEW_BOX;
  for (let i = 0; i <= 6; i++) for (let j = 0; j <= 3; j++) for (let k = 0; k <= 2; k++)
    grid.push([B.min[0] + (B.max[0] - B.min[0]) * i / 6, B.min[1] + (B.max[1] - B.min[1]) * j / 3, B.min[2] + (B.max[2] - B.min[2]) * k / 2]);
  const ballPts = [P.BALL]; for (let a = 0; a < 8; a++) { const t = a * Math.PI / 4; ballPts.push(V.add(P.BALL, [Math.cos(t) * P.BALL_R, Math.sin(t) * P.BALL_R, 0]), V.add(P.BALL, [0, Math.sin(t) * P.BALL_R, Math.cos(t) * P.BALL_R])); }
  const rayTest = (c, targets, label) => {
    const r = P.LENS.GLASS_D / 2 - 0.4;
    const origins = [[0, 0], [r, 0], [-r, 0], [0, r], [0, -r]].map(([x, y]) => V.toWorld(c.F.K, [x, y, -0.05]));
    let n = 0, blocked = 0; const by = {}; let maxOff = 0;
    for (const o of origins) for (const t of targets) {
      n++; maxOff = Math.max(maxOff, V.angleBetween(c.f, V.sub(t, o)));
      // stop the segment 1 mm before the target (ball surface points would otherwise hit the ball itself)
      const d = V.sub(t, o); const e = V.add(o, V.mul(d, 1 - 1 / V.len(d)));
      const h = all.rayCast(o, e);
      if (h.length) { blocked++; for (const ob of obstacles) if (ob.solid.rayCast(o, e).length) by[ob.name] = (by[ob.name] || 0) + 1; }
    }
    return { camera: 'C' + (c.i + 1), target: label, rays: n, blocked, blockedBy: by, maxOffAxisDeg: +maxOff.toFixed(1) };
  };
  rep.lineOfSight = [];
  for (const c of mods.cams) {
    rep.lineOfSight.push(rayTest(c, ballPts, 'ball (centre + 16 surface points)'));
    rep.lineOfSight.push(rayTest(c, grid, `VIEW_BOX X[${B.min[0]},${B.max[0]}] Y[${B.min[1]},${B.max[1]}] Z[${B.min[2]},${B.max[2]}] (7x4x3 grid)`));
    // camera field of view (ROI and full sensor): corner/edge rays out to 700 mm
    for (const [roi, lab] of [[P.ROI_PX, 'FOV ROI 640x320'], [P.SENSOR_PX, 'FOV full 640x480']]) {
      const ends = fovDirs(c, roi).map(d => V.add(c.pos, V.mul(d, 700)));
      const res = rayTest(c, ends, lab + ' edge rays to 700 mm');
      rep.lineOfSight.push(res);
    }
  }
  // LED -> ball illumination rays (from each LED optic top to the ball centre and 4 ball-edge points)
  for (const c of mods.cams) {
    let n = 0, blocked = 0; const by = {};
    const tg = [P.BALL, ...[0, 1, 2, 3].map(a => V.add(P.BALL, [Math.cos(a * Math.PI / 2) * P.BALL_R, Math.sin(a * Math.PI / 2) * P.BALL_R, 0]))];
    for (const o of c.ledTops) for (const t of tg) { n++; const d = V.sub(t, o); const e = V.add(o, V.mul(d, 1 - 1 / V.len(d)));
      if (all.rayCast(o, e).length) { blocked++; for (const ob of obstacles) if (ob.solid.rayCast(o, e).length) by[ob.name] = (by[ob.name] || 0) + 1; } }
    rep.lineOfSight.push({ camera: 'C' + (c.i + 1), target: 'LED optic tops -> ball (illumination)', rays: n, blocked, blockedBy: by });
  }
  // ---------- clashes between components and printed parts (interference volume, mm3)
  const comps = [];
  for (const c of mods.cams) {
    const k = c.i + 1;
    comps.push(['lens' + k, c.lens], ['thumbscrew_sweep' + k, c.thumbSweep], ['camera' + k, c.cam], ['plugs+45mm_zone' + k, c.camClear],
      ['ring' + k, c.board], ['optics' + k, c.optics], ['caps' + k, c.caps], ['j1+plug' + k, c.j1], ['window' + k, c.window]);
  }
  for (const [k, m] of Object.entries(bench.plates)) comps.push(['plate_' + k, m]);
  comps.push(['controller', ctrl]);
  for (const c of mods.cams) comps.push(['filterRing' + (c.i + 1), c.filterRing]);
  rep.clashes = [];
  for (const [cn, cs] of comps) for (const p of parts) {
    if (cn.startsWith('window') && p.name.startsWith('bezel')) continue;   // window sits in the bezel pocket (contact)
    const v = cs.intersect(p.solid).volume(); if (v > 0.5) rep.clashes.push({ component: cn, part: p.name, volume_mm3: +v.toFixed(1) });
  }
  // printed parts against each other (should only touch)
  for (let i = 0; i < parts.length; i++) for (let j = i + 1; j < parts.length; j++) {
    const v = parts[i].solid.intersect(parts[j].solid).volume(); if (v > 0.5) rep.clashes.push({ component: parts[i].name, part: parts[j].name, volume_mm3: +v.toFixed(1) });
  }
  // ---------- clearances
  rep.clearances = [];
  const gap = (a, b, name) => { const g = a.minGap(b, 30); const o = { what: name, minGap: +g.toFixed(2) };
    if (g < 1.5 && /shell/.test(name)) o.closestPart = parts.filter(p => /^body|^lid|^bezel/.test(p.name)).map(p => [p.name, p.solid.minGap(b, 30)]).sort((x, y) => x[1] - y[1])[0][0];
    rep.clearances.push(o); };
  for (const c of mods.cams) {
    const k = c.i + 1; const baffle = parts.find(p => p.name === 'baffle_c' + k).solid; const carrier = parts.find(p => p.name === 'ring_carrier_c' + k).solid;
    gap(baffle, c.lens, `C${k} baffle tube <-> lens body`);
    gap(baffle, c.board, `C${k} baffle tube <-> LED ring front`);
    gap(c.window, c.caps, `C${k} window <-> electrolytic caps`);
    gap(c.window, c.lens, `C${k} window <-> lens front`);
    gap(c.window, c.filterRing, `C${k} window <-> 850 nm filter ring`);
    gap(c.window, c.optics, `C${k} window <-> LED optics`);
    gap(c.window, c.j1, `C${k} window <-> ring connector J1 + plug`);
    const shellParts = T.union(parts.filter(p => /^body|^lid|^bezel/.test(p.name)).map(p => p.solid));
    gap(shellParts, c.board, `C${k} printed shell <-> LED ring board`); gap(shellParts, T.union([c.optics, c.caps]), `C${k} printed shell <-> LED optics + caps`); gap(shellParts, c.j1, `C${k} printed shell <-> J1 + plug`);
    gap(shellParts, c.carrier, `C${k} printed shell <-> ring carrier`);
    gap(shellParts, T.union([c.cam, c.camClear]), `C${k} printed shell <-> camera + 45 mm plug zone`);
    gap(c.thumbSweep, c.board, `C${k} thumbscrew sweep <-> LED ring board (back face)`);
    gap(carrier, c.thumbSweep, `C${k} ring carrier <-> thumbscrew sweep`);
    gap(parts.find(p => p.name === 'cam_bracket_c' + k).solid, c.thumbSweep, `C${k} camera bracket <-> thumbscrew sweep`);
  }
  // ---------- stability (rough masses)
  const items = [];
  for (const p of parts) { const { vol, c } = centroid(p.solid); items.push({ name: p.name, g: vol / 1000 * 1.27 * 0.85, c }); }
  for (const k of Object.keys(bench.plates)) { const { vol, c } = centroid(bench.plates[k]); items.push({ name: 'plate_' + k, g: vol / 1000 * 2.70, c }); }
  for (const c of mods.cams) {
    items.push({ name: 'camera', g: 75, c: centroid(c.cam).c }, { name: 'lens', g: 110, c: centroid(c.lens).c },
      { name: 'ring+optics', g: 45, c: centroid(c.board).c }, { name: 'window', g: 36, c: centroid(c.window).c });
  }
  items.push({ name: 'controller', g: 60, c: centroid(ctrl).c });
  const tot = items.reduce((s, i) => s + i.g, 0); const com = [0, 1, 2].map(a => items.reduce((s, i) => s + i.g * i.c[a], 0) / tot);
  const F = P.FOOT.LOCAL.map(([x, z]) => { const w = V.toWorld(BX.F, [x, 0, z]); return [w[0], w[2]]; }); let margin = 1e9; let inside = true;
  for (let i = 0; i < 3; i++) {
    const a = F[i], b = F[(i + 1) % 3], o = F[(i + 2) % 3];
    const d = [b[0] - a[0], b[1] - a[1]]; const nn = [-d[1], d[0]]; const L = Math.hypot(...d);
    const s = ((com[0] - a[0]) * nn[0] + (com[2] - a[1]) * nn[1]) / L; const so = ((o[0] - a[0]) * nn[0] + (o[1] - a[1]) * nn[1]) / L;
    const sd = Math.sign(so) * s; margin = Math.min(margin, sd); if (sd < 0) inside = false;
  }
  rep.stability = { feetWorldXZ: F.map(f => f.map(v => +v.toFixed(0))), estMass_g: Math.round(tot), centreOfMass: com.map(v => +v.toFixed(0)), comInsideFeetTriangle: inside,
    minDistComToTriangleEdge: +margin.toFixed(1), tipAngleDeg: +V.deg(Math.atan2(margin, com[1])).toFixed(1),
    note: 'PETG at 85% effective density, lens 110 g assumed' };
  // closest approach of each printed part to the ball surface vs. the windows (shot exposure)
  const ballM = T.M.sphere(P.BALL_R, 48).translate(P.BALL);
  rep.closestToBall = [...parts.map(p => [p.name, p.solid]), ...mods.cams.map(c => ['window_c' + (c.i + 1), c.window])]
    .map(([n, s]) => ({ part: n, gapToBallSurface: +ballM.minGap(s, 1000).toFixed(0) })).sort((a, b) => a.gapToBallSurface - b.gapToBallSurface);
  rep.anchors = anchors.pts.map(a => ({ plate: a.plate, p: a.p, world: a.world.map(v => +v.toFixed(1)), skinDepth: +a.wallDepth.toFixed(1) }));
  return rep;
}
