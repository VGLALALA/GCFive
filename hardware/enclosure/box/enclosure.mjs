// Parametric 3D-printable housing, version "BOX": one low rounded box, both cameras side by side.
//   npm run build   -> stl/*.stl, preview/*.png, plates/*, report.json
// Parameters: params.mjs.  Geometry kernel: manifold-3d (Apache-2.0, manifold booleans).
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import Module from 'manifold-3d';
import * as V from './lib/vec.mjs';
import * as P from './params.mjs';
import { makeTools, WZ } from './lib/parts.mjs';
import { boxFrame, buildModules, buildPlate, controllerLocal, solidToBX, PLATE_TOP } from './lib/assembly.mjs';
import { dims, buildBox } from './lib/box.mjs';
import { meshOf, writeSTL, checkSTL } from './lib/stl.mjs';
import { runChecks } from './lib/checks.mjs';
import { renderAll } from './lib/previews.mjs';
import { writePlateDrawing } from './lib/plates.mjs';
import * as O from './lib/optics.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const STL = path.join(HERE, 'stl'), PRE = path.join(HERE, 'preview'), PLT = path.join(HERE, 'plates');
for (const d of [STL, PRE, PLT]) fs.mkdirSync(d, { recursive: true });
const t0 = Date.now(); const log = (...a) => console.log(`[${((Date.now() - t0) / 1000).toFixed(1)}s]`, ...a);
const ONLY = process.env.ONLY ? process.env.ONLY.split(',') : null;     // e.g. ONLY=hero_3q.png for fast look iterations

const wasm = await Module(); wasm.setup();
const T = makeTools(wasm);

// ---------------------------------------------------------------- components, box frame, sizes
const BX = boxFrame();
const mods = buildModules(T, BX); mods.BX = BX;
const L = m => solidToBX(BX, m);
const kfWorld = T.union(mods.flatMap(c => [c.lens, c.filter, c.thumbSweep, c.cam, c.plugs, c.camClear, c.board, c.optics, c.caps, c.j1, c.cradle, c.baffle]));
const kfBB = L(kfWorld).boundingBox();
let { U0, U1, WR } = dims(kfBB);
const ctrl = controllerLocal(T, WR - 8 - P.CTRL.W);
const plate = buildPlate(T, BX, mods, ctrl.holes);
U0 = Math.min(U0, plate.u0 - 2); U1 = Math.max(U1, plate.u1 + 2);
const blockTop = Math.max(...mods.map(c => P.CAM_Y + c.winC[1])) + P.BLOCK.HALF_Y;
const TOP = Math.ceil(Math.max(kfBB.max[1] + P.TOP_CLEAR + P.WALL, blockTop + P.LID_H + 1.5));
log('box inner u', U0, U1, 'rear', WR, 'top', TOP, 'block top', blockTop.toFixed(1));

// ---------------------------------------------------------------- shell
const bx = buildBox(T, { U0, U1, WR, TOP, mods, plate, ctrl });
log('shell built');

// keep-free (box-local) for flange rims: components, cradles, baffles, plate, controller, window zone
const keepFreeL = T.union([L(kfWorld), plate.local, ctrl.solid, ...mods.map(c => L(c.window))]);
const BIG = 3000;
function splitX(piece, x, negName, posName, rim, inner, outer) {
  const F = V.frameZ([x, 0, 0], [1, 0, 0]);
  const Hn = T.box([-BIG, -BIG, -BIG], [x, BIG, BIG]), Hp = T.box([x, -BIG, -BIG], [BIG, BIG, BIG]);
  let sn = piece.intersect(Hn), sp = piece.intersect(Hp); const bolts = [];
  if (rim) {
    const cs = inner.transform(V.mat4(V.invert(F))).slice(0);
    const W = P.FLANGE.W, Tf = P.FLANGE.T;
    const band = cs.offset(1.0, 'Round', 2, 32).subtract(cs.offset(-W, 'Round', 2, 32));
    const rim3 = T.place(band.extrude(2 * Tf).translate([0, 0, -Tf]), F).intersect(outer).intersect(rim.region).subtract(keepFreeL.add(rim.extraKeep));
    const mid = cs.offset(-W / 2, 'Round', 2, 32).toPolygons(); const cand = [];
    for (const poly of mid) for (let i = 0; i < poly.length; i++) { const a = poly[i], b = poly[(i + 1) % poly.length]; const l = Math.hypot(b[0] - a[0], b[1] - a[1]);
      for (let s = 0; s < l; s += 4) cand.push([a[0] + (b[0] - a[0]) * s / l, a[1] + (b[1] - a[1]) * s / l]); }
    const test = []; for (const c of cand) for (let a = 0; a < 8; a++) for (const z of [-Tf / 2, Tf / 2]) test.push(V.toWorld(F, [c[0] + 3.8 * Math.cos(a * Math.PI / 4), c[1] + 3.8 * Math.sin(a * Math.PI / 4), z]));
    const wn = cand.length ? rim3.windingNumber(test) : [];
    const ok = cand.filter((c, i) => wn.slice(i * 16, i * 16 + 16).every(v => v > 0.5));
    const chosen = []; for (const c of ok) if (chosen.every(q => Math.hypot(q[0] - c[0], q[1] - c[1]) >= P.FLANGE.BOLT_SPACING)) chosen.push(c);
    const ins = [], clr = [];
    for (const c of chosen) { bolts.push(V.toWorld(F, [c[0], c[1], 0]));
      ins.push(T.place(T.cyl(P.FLANGE.INSERT_D / 2, -Tf - 0.5, 0.01, 16, c[0], c[1]), F)); clr.push(T.place(T.cyl(P.FLANGE.CLEAR_D / 2, -0.01, Tf + 0.5, 16, c[0], c[1]), F)); }
    sn = sn.add(rim3.intersect(Hn)); sp = sp.add(rim3.intersect(Hp));
    if (ins.length) { sn = sn.subtract(T.union(ins)); sp = sp.subtract(T.union(clr)); }
  }
  return [{ name: negName, solid: sn, bolts }, { name: posName, solid: sp, bolts }];
}
const trayRegion = T.box([-BIG, -BIG, -BIG], [BIG, bx.yL, BIG]);
const [trayL, trayR] = splitX(bx.tray, P.SPLIT_U, 'tray_left', 'tray_right', { region: trayRegion, extraKeep: T.box([-BIG, bx.yL - 5, -BIG], [BIG, BIG, BIG]) }, bx.inner, bx.outer);
const [lidL, lidR] = splitX(bx.lid, P.SPLIT_U, 'lid_left', 'lid_right', null);
log('split: tray flange bolts', trayL.bolts.length);

// ---------------------------------------------------------------- parts (world pose) + print orientation
const W = m => T.place(m, BX);
const SHELL = [232, 233, 230], DARK = [38, 40, 44];
const parts = [
  { name: 'tray_left', solid: W(trayL.solid), up: [0, 1, 0], color: SHELL },
  { name: 'tray_right', solid: W(trayR.solid), up: [0, 1, 0], color: SHELL },
  { name: 'lid_left', solid: W(lidL.solid), up: [0, -1, 0], color: [222, 224, 222] },
  { name: 'lid_right', solid: W(lidR.solid), up: [0, -1, 0], color: [222, 224, 222] },
  ...mods.map(c => ({ name: 'cradle_c' + (c.i + 1), solid: c.cradle, up: [0, 1, 0], color: [230, 130, 40] })),
  ...mods.map(c => ({ name: 'baffle_c' + (c.i + 1), solid: c.baffle, up: BX.ez, color: [25, 25, 27] })),
  ...bx.trims.map((t, i) => ({ name: 'trim_c' + (i + 1), solid: W(t), up: V.mul(BX.ez, -1), color: DARK })),
];
const removedSlivers = [];
for (const p of parts) { const bodies = p.solid.decompose(); if (bodies.length < 2) continue;
  bodies.filter(b => b.volume() < P.MIN_BODY).forEach(b => removedSlivers.push({ part: p.name, volume_mm3: +b.volume().toFixed(0) }));
  p.solid = T.union(bodies.filter(b => b.volume() >= P.MIN_BODY)); }

function overhangArea(mesh) { const Q = mesh.pos, Tr = mesh.tri; let a = 0;
  for (let t = 0; t < Tr.length; t += 3) { const i = Tr[t] * 3, j = Tr[t + 1] * 3, k = Tr[t + 2] * 3;
    const n = V.cross([Q[j] - Q[i], Q[j + 1] - Q[i + 1], Q[j + 2] - Q[i + 2]], [Q[k] - Q[i], Q[k + 1] - Q[i + 1], Q[k + 2] - Q[i + 2]]); const A = V.len(n) / 2;
    if (A > 0 && n[2] / (2 * A) < -0.7072 && Math.min(Q[i + 2], Q[j + 2], Q[k + 2]) > 0.3) a += A; } return a / 100; }
function printPose(solid, up) {
  const F0 = V.frameZ([0, 0, 0], up, Math.abs(up[1]) > 0.9 ? [1, 0, 0] : [0, 1, 0]);
  const loc = solid.transform(V.mat4(V.invert(F0))); const mesh = meshOf(loc); let best = null;
  for (let a = 0; a < 180; a += 1) { const t = V.rad(a), c = Math.cos(t), s = Math.sin(t); let x0 = 1e9, x1 = -1e9, y0 = 1e9, y1 = -1e9;
    for (let i = 0; i < mesh.pos.length; i += 3) { const x = c * mesh.pos[i] - s * mesh.pos[i + 1], y = s * mesh.pos[i] + c * mesh.pos[i + 1]; x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); }
    const w = x1 - x0, h = y1 - y0; const fits = Math.max(w, h) <= Math.max(P.BED[0], P.BED[1]) && Math.min(w, h) <= Math.min(P.BED[0], P.BED[1]);
    const score = (fits ? 0 : 1e6) + Math.max(w, h); if (!best || score < best.score) best = { score, a, fits }; }
  const posed = loc.rotate([0, 0, best.a]); const bb = posed.boundingBox();
  const size = [0, 1, 2].map(i => bb.max[i] - bb.min[i]);
  return { out: posed.translate(bb.min.map(v => -v)), size, fits: best.fits && size[2] <= P.BED[2] };
}
const partReport = [];
for (const p of parts) {
  const pose = printPose(p.solid, p.up); const file = path.join(STL, p.name + '.stl');
  writeSTL(file, meshOf(pose.out), p.name); const chk = checkSTL(file);
  partReport.push({ name: p.name, bodies: p.solid.decompose().length, printSize: pose.size.map(v => +v.toFixed(1)), fitsBed: pose.fits, overhang45_cm2: +overhangArea(meshOf(pose.out)).toFixed(1),
    manifold: chk.manifold, badEdgeUse: chk.badEdgeUse, badDirected: chk.badDirected, triangles: chk.triangles, volume_cm3: +(chk.volume / 1000).toFixed(1), genus: p.solid.genus() });
  log('part', p.name, pose.size.map(v => v.toFixed(0)).join('x'), pose.fits ? 'fits' : 'DOES NOT FIT', chk.manifold ? 'manifold' : 'NOT MANIFOLD', 'bodies=' + p.solid.decompose().length);
}

// ---------------------------------------------------------------- reference geometry (not printed)
const ref = []; const R = (name, solid, color, alpha) => ref.push({ name, solid, color, alpha });
for (const c of mods) { const k = c.i + 1;
  R('lens' + k, c.lens, [55, 55, 60]); R('filter' + k, c.filter, [120, 30, 40]); R('glass' + k, c.glass, [20, 40, 90]); R('thumbs' + k, c.thumbs, [210, 160, 20]);
  R('camera' + k, c.cam, [35, 70, 170]); R('plugs' + k, c.plugs, [70, 130, 230]);
  R('ring' + k, c.board, [235, 235, 235]); R('optics' + k, c.optics, [250, 235, 170]); R('caps' + k, c.caps, [30, 30, 30]); R('j1_' + k, c.j1, [245, 245, 245]);
  R('window' + k, c.window, [30, 45, 70], 0.75); }
R('plate', plate.world, [175, 180, 188]); R('controller', W(ctrl.solid), [20, 120, 60]);
R('ball', T.M.sphere(P.BALL_R, 64).translate(P.BALL), [255, 255, 255]);
const feetWorld = plate.feet.map(([u, w]) => V.toWorld(BX, [u, 0, w]));
for (const f of feetWorld) R('foot', T.cyl(14, 0, P.FLOOR_Y - 1, 32).rotate([-90, 0, 0]).translate(f).add(T.cyl(3, 0, PLATE_TOP - 2, 16).rotate([-90, 0, 0]).translate(f)), [60, 60, 60]);
writeSTL(path.join(STL, 'assembly_preview.stl'), meshOf(T.union([...parts.map(p => p.solid), ...ref.map(r => r.solid)])), 'assembly_preview');
log('assembly preview written');

// ---------------------------------------------------------------- checks + optics studies
const report = { version: 'box', units: 'mm, deg, g' };
report.box = { outer_u: [U0 - P.WALL, U1 + P.WALL], length: U1 - U0 + 2 * P.WALL, depth: WR + P.WALL, height: TOP - P.FLOOR_Y, top: TOP, groundClearance: P.FLOOR_Y,
  lidSplitY: bx.yL, yawFromTargetLine: P.PSI, frontFaceNormal: V.mul(BX.ez, -1).map(v => +v.toFixed(3)),
  walls: { front: P.FRONT_WALL, frontAtTrimCounterbore: P.FRONT_WALL - P.TRIM.DEPTH, sideRearTop: P.WALL, floor: P.FLOOR_T } };
Object.assign(report, runChecks({ T, mods, parts, ref, plate, feetWorld }));
{ // leak test: random rays from inside the cavity
  const obs = T.union([...parts.map(p => p.solid), ...mods.map(c => c.window)]); const inner = W(bx.inner); const bb = inner.boundingBox();
  let n = 0, esc = 0, seed = 7; const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  while (n < 2000) { const p = [0, 1, 2].map(i => bb.min[i] + rnd() * (bb.max[i] - bb.min[i])); if (inner.windingNumber([p])[0] < 0.5) continue;
    const th = Math.acos(2 * rnd() - 1), ph = 2 * Math.PI * rnd(); const d = [Math.sin(th) * Math.cos(ph), Math.cos(th), Math.sin(th) * Math.sin(ph)];
    n++; if (!obs.rayCast(p, V.add(p, V.mul(d, 2000))).length) esc++; }
  report.leakTest = { rays: n, escaped: esc, note: 'escapes only via vents, cable exits, feet/screw holes' };
}
// optics studies
const camsNow = mods.map(c => ({ name: 'C' + (c.i + 1), K: c.F.K }));
const v1Pos = [[225, 78, 390], [225, 338, 194]];
const camsV1 = [{ name: 'v1 C1', K: O.poseFrames(v1Pos[0], 0, 12, 0, [40, 30, 0]).K }, { name: 'v1 C2', K: O.poseFrames(v1Pos[1], 0, 0, 0, [40, 30, 0]).K }];
report.layoutTradeoff = { note: 'best C1 position (X >= 50) per box yaw and lens spacing keeping both lenses 420-480 mm from the ball; convergence = angle between the lines to AIM', ...O.layoutScan() };
const tiltTable = [];
for (const tilt of [0, 1, 2, 3, 4]) for (const roll of [0, 10]) {
  const cs = O.lensPositions().map((p, i) => { const F = O.poseFrames(p, tilt, roll); return { name: 'C' + (i + 1), K: F.K, f: F.f, p }; });
  const fs_ = O.frameStudy(cs); const g = (m, k) => fs_[m].map(r => typeof r[k] === 'string' ? 'n/a' : r[k].framesAfterImpact).join('/');
  tiltTable.push({ tilt, roll, axisToBallDeg: cs.map(c => +V.angleBetween(c.f, V.sub(P.BALL, c.p)).toFixed(1)).join('/'),
    ROI1180_wedge: g('ROI 640x320 @1180', O.SHOTS[0].name), ROI1180_driver: g('ROI 640x320 @1180', O.SHOTS[1].name), ROI1180_club: fs_['ROI 640x320 @1180'].map(r => r['club 45 m/s, last 100 mm'].frames).join('/'),
    full791_wedge: g('full 640x480 @791', O.SHOTS[0].name), full791_driver: g('full 640x480 @791', O.SHOTS[1].name), full791_club: fs_['full 640x480 @791'].map(r => r['club 45 m/s, last 100 mm'].frames).join('/') });
}
report.highLaunch = { chosen: { tilt: P.TILT, roll: P.ROLL, aim: P.AIM }, notes: [
  'frames = whole ball inside the image, worst case over HLA -5/0/+5 and over exposure phase (floor of visible time x fps); ballistic, no drag',
  'club = face reference points (centre, top Y=45, heel/toe Z=+-30, low Y=8) over the last 100 mm before contact; frames = worst visible travel / (45 m/s / fps)',
  'C1 sits 50 mm forward of the ball and 425 mm away: AIM was moved from (40,30,0) to (33,30,0) so that the C1 axis stays <= 5 deg from the ball; tilt > ~1.2 deg breaks that limit for C1'],
  chosenDesign: O.frameStudy(camsNow), tiltRollTable: tiltTable, v1ForComparison: O.frameStudy(camsV1) };
// stereo precision (ESTIMATE)
const nFrames = (fs_, shot) => Math.min(...fs_['ROI 640x320 @1180'].map(r => typeof r[shot.name] === 'string' ? 0 : r[shot.name].framesAfterImpact + 1));
const fsNow = report.highLaunch.chosenDesign, fsV1 = report.highLaunch.v1ForComparison;
report.precisionEstimate = { model: 'ESTIMATE: each camera 0.3 px centroid noise (1-sigma), f = 1250 px, independent; least-squares triangulation covariance at the ball; launch angle from a straight-line fit through the N ball positions seen by BOTH cameras at 1180 fps (incl. the impact frame)',
  pointSigma_mm: { box: O.pointSigma(O.lensPositions()), v1: O.pointSigma(v1Pos) },
  convergenceDeg: { box: report.stereo.convergenceAngleBetweenAxes, v1: 45.3 },
  shots: O.SHOTS.map(s => { const nB = nFrames(fsNow, s), n1 = nFrames(fsV1, s), step = s.v * 1000 / P.FPS.roi;
    return { shot: s.name, box: { N: nB, ...O.anglePrecision(O.lensPositions(), s, nB, step) }, v1: { N: n1, ...O.anglePrecision(v1Pos, s, n1, step) },
      sameN5: { box: O.anglePrecision(O.lensPositions(), s, 5, step), v1: O.anglePrecision(v1Pos, s, 5, step) } }; }) };
{ // range setup aids (world coordinates of marks on the housing)
  const ref = V.toWorld(BX, [P.SIGHT.REF_UW[0], TOP, P.SIGHT.REF_UW[1]]);
  const fl = V.toWorld(BX, [U0 - P.WALL, 0, 0]), fr = V.toWorld(BX, [U1 + P.WALL, 0, 0]);
  report.setup = { sightRefPoint: ref.map(v => +v.toFixed(0)), sightRefHorizontalDistToBall: +Math.hypot(ref[0], ref[2]).toFixed(0),
    frontFaceEnd_C1side_ground: [+fl[0].toFixed(0), +fl[2].toFixed(0)], frontFaceEnd_C2side_ground: [+fr[0].toFixed(0), +fr[2].toFixed(0)],
    note: 'X/Z of the two ends of the front face (outer face plane, at the extremes of the box length incl. rounded corners extrapolated) on the ground; groove on the lid is parallel to the target line, notch points at the ball' };
}
report.parts = partReport; report.removedSlivers = removedSlivers; report.trayFlangeBolts = trayL.bolts.length;
report.plate = { size: [plate.u1 - plate.u0, P.PLATE_T, plate.w1 - plate.w0], holes: plate.holes.length };
writePlateDrawing(PLT, plate);
fs.writeFileSync(path.join(HERE, 'report.json'), JSON.stringify(report, null, 2));
log('report.json written');
renderAll({ dir: PRE, parts, ref, mods, report, BX, plate, only: ONLY });
log('previews done');
