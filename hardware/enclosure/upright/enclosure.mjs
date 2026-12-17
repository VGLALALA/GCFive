// Parametric 3D-printable housing, UPRIGHT BOX version, for the two-camera golf launch monitor.
//   npm run build      -> stl/*.stl, preview/*.png, report.json, plates/*.svg
// Parameters: params.mjs.  Geometry kernel: manifold-3d (Apache-2.0, guaranteed manifold booleans).
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import Module from 'manifold-3d';
import * as V from './lib/vec.mjs';
import * as P from './params.mjs';
import { makeTools, CAMZ, CARRIER } from './lib/parts.mjs';
import { boxFrame, buildModules, buildBench, WZB } from './lib/assembly.mjs';
import { shellLocal, bezelFeatures, hatchFeatures, controllerFrame, controllerSolid, rearFeatures, floorFeatures, lidFeatures, benchAnchors, rsq } from './lib/box.mjs';
import { meshOf, writeSTL, checkSTL } from './lib/stl.mjs';
import { runChecks } from './lib/checks.mjs';
import { renderAll } from './lib/previews.mjs';
import { writePlateDrawings } from './lib/plates.mjs';
import { makeCam, frameCounts, clubFrames, precision, rollSensitivity } from './lib/analysis.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const STL = path.join(HERE, 'stl'), PRE = path.join(HERE, 'preview');
for (const d of [STL, PRE, path.join(HERE, 'plates')]) fs.mkdirSync(d, { recursive: true });
const t0 = Date.now();
const log = (...a) => console.log(`[${((Date.now() - t0) / 1000).toFixed(1)}s]`, ...a);

const wasm = await Module(); wasm.setup();
const T = makeTools(wasm);
const { M } = T;

// ---------------------------------------------------------------- frame, components, bench
const BX = boxFrame();
const PB = m => T.place(m, BX.F);
const meshPts = m => { const { pos } = meshOf(m); const o = []; for (let i = 0; i < pos.length; i += 3) o.push([pos[i], pos[i + 1], pos[i + 2]]); return o; };                 // box-local -> world
const toL = p => V.toLocal(BX.F, p);
const mods = buildModules(T, BX);
const bench = buildBench(T, mods, BX);
const CF = controllerFrame(BX);
const ctrl = controllerSolid(T, CF);
const [c1, c2] = mods.cams;
log('modules + bench built; axial window gaps', mods.cams.map(c => c.axialGap.toFixed(1)).join(' / '), 'obliquity', mods.cams.map(c => c.windowObliquity.toFixed(1)).join(' / '), 'knee', BX.kneeY.toFixed(1));

// ---------------------------------------------------------------- shell
const sh = shellLocal(T, BX);
const outer = PB(sh.outer), inner = PB(sh.inner);
let shell = outer.subtract(inner);

// keep-free volume: nothing printed may enter it (except parts that are meant to touch)
const keepFree = T.union([
  ...mods.cams.flatMap(c => [
    T.place(T.cyl(P.RING.R_OUT + 3, -1, CARRIER.Z1 + 1, 96), c.F.R),
    T.place(T.cyl(P.LENS.D / 2 + P.LENS.THUMB_PROTRUDE + 1.5, -1, CAMZ.seat0 + 1, 64), c.F.R),
    T.place(T.box([-16.5, -16.5, CAMZ.seat0], [16.5, 16.5, CAMZ.clear1]), c.F.K),
    c.carrier, c.bracket, c.plugs, c.baffle.subtract(T.place(T.box([-80, -80, -10], [80, 80, WZB.rim + 0.5]), c.F.W)), c.filterRing,
    // insertion envelope of the ring + carrier (C1: lowered with the bench; C2: lowered 60 mm to the -x side, then moved across)
    T.hullPts([...meshPts(c.carrier), ...meshPts(c.board)].flatMap(p => { const q = c.i ? V.add(p, V.mul(c.F.K.ex, -60)) : p; return [p, q, V.add(q, [0, 400, 0])]; }))]),
  bench.plates.bench, ctrl,
]);
// optical keep-out in front of each module (no flange rims, no bosses)
const wl = mods.cams.map(c => toL(c.F.W.o));
const viewKeep = T.union(mods.cams.map(c => T.place(rsq(T, 0, 0, P.BEZEL.HALF + P.BEZEL.COLLAR + 2, 12, -5, WZB.rim + 40), c.F.W)));

const bez = mods.cams.map(c => bezelFeatures(T, c.F.W, outer));
const c1L = (() => { const a = toL(V.add(c1.pos, V.mul(c1.f, -P.HATCH.Z0))), b = toL(V.add(c1.pos, V.mul(c1.f, -P.HATCH.Z1))); return { y: (a[1] + b[1]) / 2, z0: a[2], z1: b[2] }; })();
const hat = hatchFeatures(T, c1L);
const rear = rearFeatures(T, BX, mods, CF);
const flo = floorFeatures(T, BX, CF);
const lidf = lidFeatures(T, BX);
const anchors = benchAnchors(T, bench, outer);
const Y_LID = c2.F.W.o[1] + (P.BEZEL.HALF + P.BEZEL.COLLAR) * Math.cos(BX.beta) + WZB.rim * Math.sin(BX.beta) + P.SPLIT.LID_GAP;
shell = T.union([shell, bez[0].add, bez[1].add,
  PB(hat.pad).intersect(outer).subtract(keepFree),
  PB(flo.add).intersect(outer).subtract(keepFree), PB(lidf.add).intersect(outer).subtract(keepFree), anchors.add.subtract(keepFree)]);
shell = shell.subtract(T.union([bez[0].sub, bez[1].sub, PB(hat.sub), PB(rear), PB(flo.sub), PB(lidf.sub), anchors.sub]));
log('shell + features', shell.volume().toFixed(0), 'mm3; lid plane Y =', Y_LID.toFixed(1));

// ---------------------------------------------------------------- split into printable pieces
const BIG = 3000;
const half = (o, n, pos) => T.place(T.box([-BIG, -BIG, pos ? 0 : -BIG], [BIG, BIG, pos ? BIG : 0]), V.frameZ(o, n));
function splitPiece(piece, o, n, negName, posName, spacing = P.FLANGE.BOLT_SPACING) {
  const Hn = half(o, n, false);
  const Hp = T.box([-BIG, -BIG, -BIG], [BIG, BIG, BIG]).subtract(Hn);
  let sp = piece.solid.intersect(Hp), sn = piece.solid.intersect(Hn);
  const bolts = [];
  const F = V.frameZ(o, n); const inv = V.mat4(V.invert(F));
  const cs = inner.transform(inv).slice(0);
  const W = P.FLANGE.W, Tf = P.FLANGE.T;
  const band = cs.offset(1.0, 'Round', 2, 32).subtract(cs.offset(-W, 'Round', 2, 32));
  const rim3 = T.place(band.extrude(2 * Tf).translate([0, 0, -Tf]), F).intersect(outer).subtract(keepFree).subtract(viewKeep);
  const mid = cs.offset(-W / 2, 'Round', 2, 32).toPolygons();
  const cand = [];
  for (const poly of mid) for (let i = 0; i < poly.length; i++) {
    const a = poly[i], b = poly[(i + 1) % poly.length]; const l = Math.hypot(b[0] - a[0], b[1] - a[1]);
    for (let s = 0; s < l; s += 5) cand.push([a[0] + (b[0] - a[0]) * s / l, a[1] + (b[1] - a[1]) * s / l]);
  }
  const test = []; for (const c of cand) for (let a = 0; a < 8; a++) for (const z of [-Tf / 2, Tf / 2]) test.push(V.toWorld(F, [c[0] + 3.6 * Math.cos(a * Math.PI / 4), c[1] + 3.6 * Math.sin(a * Math.PI / 4), z]));
  const wn = cand.length ? rim3.windingNumber(test) : [];
  const ok = cand.filter((c, i) => wn.slice(i * 16, i * 16 + 16).every(v => v > 0.5));
  const chosen = [];
  for (const c of ok) if (chosen.every(q => Math.hypot(q[0] - c[0], q[1] - c[1]) >= spacing)) chosen.push(c);
  const ins = [], clr = [];
  for (const c of chosen) {
    bolts.push(V.toWorld(F, [c[0], c[1], 0]));
    ins.push(T.place(T.cyl(P.FLANGE.INSERT_D / 2, -Tf - 0.5, 0.01, 16, c[0], c[1]), F));
    clr.push(T.place(T.cyl(P.FLANGE.CLEAR_D / 2, -0.01, Tf + 0.5, 16, c[0], c[1]), F));
  }
  sp = sp.add(rim3.intersect(Hp)); sn = sn.add(rim3.intersect(Hn));
  if (ins.length) { sn = sn.subtract(T.union(ins)); sp = sp.subtract(T.union(clr)); }
  return [{ name: negName, solid: sn, bolts }, { name: posName, solid: sp, bolts }];
}
const [body, lid0] = splitPiece({ solid: shell }, [0, Y_LID, 0], [0, 1, 0], 'body', 'lid', P.FLANGE.BOLT_SPACING_LID);
const [lower, upper] = splitPiece(body, [0, P.SPLIT.Y_MID, 0], [0, 1, 0], 'body_lower', 'body_upper');
// lid screws are driven from the top: sleeve + counterbore through the lid skin above each flange bolt
let lid = lid0.solid;
{
  const holes = [];
  for (const b of lid0.bolts) holes.push(T.M.cylinder(P.BOX.Y1 - Y_LID, 3.3, 3.3, 24).rotate([-90, 0, 0]).translate([b[0], Y_LID + P.FLANGE.T, b[2]]));
  const sleeves = T.union(lid0.bolts.map(b => T.M.cylinder(P.BOX.Y1 - Y_LID - P.FLANGE.T + 0.5, 4.8, 4.8, 24).rotate([-90, 0, 0]).translate([b[0], Y_LID + P.FLANGE.T - 0.5, b[2]])));
  if (lid0.bolts.length) lid = lid.add(sleeves.intersect(outer).subtract(keepFree)).subtract(T.union(holes));
}
log('split done: bolts lower|upper', lower.bolts.length, ' body|lid', lid0.bolts.length);

// ---------------------------------------------------------------- printable parts
const m3 = mods.m3;
const parts = [
  { name: 'body_lower', solid: lower.solid, up: [0, 1, 0], color: [226, 228, 230], shell: true },
  { name: 'body_upper', solid: upper.solid, up: [0, 1, 0], color: [226, 228, 230], shell: true },
  { name: 'lid', solid: lid, up: [0, -1, 0], color: [214, 217, 221], shell: true },
  { name: 'bezel_c1', solid: bez[0].plate, up: c1.F.W.ez, color: [48, 50, 54], shell: true },
  { name: 'bezel_c2', solid: bez[1].plate, up: c2.F.W.ez, color: [48, 50, 54], shell: true },
  { name: 'hatch_c1', solid: PB(hat.cover), up: BX.F.ex, color: [205, 208, 212], shell: true },
  { name: 'ring_carrier_c1', solid: c1.carrier, up: V.mul(m3, -1), color: [230, 130, 40] },
  { name: 'ring_carrier_c2', solid: c2.carrier, up: V.mul(m3, -1), color: [230, 130, 40] },
  { name: 'cam_bracket_c1', solid: c1.bracket, up: V.mul(m3, -1), color: [120, 200, 70] },
  { name: 'cam_bracket_c2', solid: c2.bracket, up: V.mul(m3, -1), color: [120, 200, 70] },
  { name: 'baffle_c1', solid: c1.baffle, up: c1.F.W.ez, color: [25, 25, 25] },
  { name: 'baffle_c2', solid: c2.baffle, up: c2.F.W.ez, color: [25, 25, 25] },
];

function overhangArea(mesh) {
  const P_ = mesh.pos, Tr = mesh.tri; let a = 0;
  for (let t = 0; t < Tr.length; t += 3) {
    const i = Tr[t] * 3, j = Tr[t + 1] * 3, k = Tr[t + 2] * 3;
    const u = [P_[j] - P_[i], P_[j + 1] - P_[i + 1], P_[j + 2] - P_[i + 2]], v = [P_[k] - P_[i], P_[k + 1] - P_[i + 1], P_[k + 2] - P_[i + 2]];
    const n = V.cross(u, v); const A = V.len(n) / 2; if (A === 0) continue;
    if (n[2] / (2 * A) < -0.7072 && Math.min(P_[i + 2], P_[j + 2], P_[k + 2]) > 0.3) a += A;
  }
  return a / 100;
}
function printPose(solid, up) {
  const F0 = V.frameZ([0, 0, 0], up, Math.abs(up[1]) > 0.9 ? [1, 0, 0] : [0, 1, 0]);
  const loc = solid.transform(V.mat4(V.invert(F0)));
  const mesh = meshOf(loc); let best = null;
  for (let a = 0; a < 180; a += 1) {
    const t = a * Math.PI / 180, c = Math.cos(t), s = Math.sin(t);
    let x0 = 1e9, x1 = -1e9, y0 = 1e9, y1 = -1e9;
    for (let i = 0; i < mesh.pos.length; i += 3) { const x = c * mesh.pos[i] - s * mesh.pos[i + 1], y = s * mesh.pos[i] + c * mesh.pos[i + 1]; x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); }
    const w = x1 - x0, h = y1 - y0; const fits = Math.max(w, h) <= Math.max(P.BED[0], P.BED[1]) && Math.min(w, h) <= Math.min(P.BED[0], P.BED[1]);
    const score = (fits ? 0 : 1e6) + Math.max(w, h);
    if (!best || score < best.score) best = { score, a, w, h, fits };
  }
  const posed = loc.rotate([0, 0, best.a]); const bb = posed.boundingBox();
  const out = posed.translate([-bb.min[0], -bb.min[1], -bb.min[2]]);
  const size = [bb.max[0] - bb.min[0], bb.max[1] - bb.min[1], bb.max[2] - bb.min[2]];
  return { out, size, fits: best.fits && size[2] <= P.BED[2] };
}
const removedSlivers = [];
for (const p of parts) {
  const bodies = p.solid.decompose(); if (bodies.length < 2) continue;
  const minB = p.shell ? P.MIN_BODY : 20;   // shells: drop slivers / filled micro-voids; small parts: keep everything real
  bodies.filter(b => b.volume() < minB).forEach(b => removedSlivers.push({ part: p.name, volume_mm3: +b.volume().toFixed(0) }));
  p.solid = T.union(bodies.filter(b => b.volume() >= minB));
}
const partReport = [];
for (const p of parts) {
  const comps = p.solid.decompose(); if (process.env.DEBUG_BODIES && comps.length > 1) console.log(p.name, comps.map(c => c.volume().toFixed(0) + '@' + JSON.stringify(V.toLocal(c.boundingBox().min ? BX.F : BX.F, c.boundingBox().min).map(Math.round))));
  const pose = printPose(p.solid, p.up); pose.overhang = overhangArea(meshOf(pose.out));
  const file = path.join(STL, p.name + '.stl');
  writeSTL(file, meshOf(pose.out), p.name);
  const chk = checkSTL(file);
  partReport.push({ name: p.name, bodies: comps.length, printSize: pose.size.map(v => +v.toFixed(1)), fitsBed: pose.fits, printUpWorld: p.up.map(v => +v.toFixed(3)), overhang45_cm2: +pose.overhang.toFixed(1),
    manifold: chk.manifold, badEdgeUse: chk.badEdgeUse, badDirected: chk.badDirected, degenerate: chk.degenerate, triangles: chk.triangles, volume_cm3: +(chk.volume / 1000).toFixed(1), genus: p.solid.genus() });
  log('part', p.name, pose.size.map(v => v.toFixed(0)).join('x'), pose.fits ? 'fits' : 'DOES NOT FIT', chk.manifold ? 'manifold' : 'NOT MANIFOLD', 'bodies=' + comps.length, 'overhang', pose.overhang.toFixed(0));
}

// ---------------------------------------------------------------- reference geometry (not printed)
const ball = M.sphere(P.BALL_R, 64).translate(P.BALL);
const ref = [];
const R = (name, solid, color, alpha) => ref.push({ name, solid, color, alpha });
for (const c of mods.cams) {
  const k = c.i + 1;
  R('lens' + k, c.lens, [55, 55, 60]); R('glass' + k, c.glass, [20, 40, 90]); R('filterRing' + k, c.filterRing, [30, 30, 34]); R('filterGlass' + k, c.filterGlass, [120, 20, 30]);
  R('thumbs' + k, c.thumbs, [210, 160, 20]); R('camera' + k, c.cam, [35, 70, 170]); R('plugs' + k, c.plugs, [70, 130, 230]);
  R('ring' + k, c.board, [235, 235, 235]); R('optics' + k, c.optics, [250, 235, 170]); R('caps' + k, c.caps, [30, 30, 30]); R('j1_' + k, c.j1, [245, 245, 245]);
  R('window' + k, c.window, [150, 200, 255], 0.3);
}
R('plate_bench', bench.plates.bench, [168, 172, 180]);
R('controller', ctrl, [20, 120, 60]);
R('ball', ball, [255, 255, 255]);
writeSTL(path.join(STL, 'assembly_preview.stl'), meshOf(T.union([...parts.map(p => p.solid), ...ref.map(r => r.solid)])), 'assembly_preview');
log('assembly preview written');

// ---------------------------------------------------------------- checks
const report = runChecks({ T, mods, bench, parts, ref, ctrl, keepFree, anchors, BX });
report.box = { frameOrigin: BX.F.o.map(v => +v.toFixed(1)), frontNormalTowardBall: V.mul(BX.F.ez, -1).map(v => +v.toFixed(3)),
  outerSize_WxH: [P.BOX.W, +(P.BOX.Y1 - P.BOX.Y0).toFixed(1)], groundToTop: P.BOX.Y1, underside: P.BOX.Y0,
  lidPlaneY: +Y_LID.toFixed(1), midSplitY: P.SPLIT.Y_MID, windowCentresLocal: wl.map(w => w.map(v => +v.toFixed(1))),
  axialLensToWindowInner: mods.cams.map(c => +c.axialGap.toFixed(1)), windowObliquity_deg: mods.cams.map(c => +c.windowObliquity.toFixed(1)),
  kneeY: +BX.kneeY.toFixed(1), upperFacetLean_deg: P.BOX.BETA, frontTopOverhang: +(-sh.frontTopZ).toFixed(1), overallDepth: +(P.BOX.DEPTH - sh.frontTopZ).toFixed(1) };
report.flangeBolts = { 'body_lower|body_upper': lower.bolts.length, 'body_upper|lid': lid0.bolts.length };

// insertion sweeps: move a sub-assembly along its insertion path (polyline of offsets ending at 0 = final
// pose) and look for any collision with what is already installed
function sweep(name, moving, fixed, path, step = 3) {
  if (!Array.isArray(path[0])) path = [V.mul(path, 1)];               // single direction: straight in
  const pts = [...path, [0, 0, 0]];
  const mv = T.union(moving), fx = T.union(fixed); let worst = 0, first = null, travelled = 0;
  for (let k = 0; k < pts.length - 1; k++) {
    const A = pts[k], Bp = pts[k + 1]; const L = V.len(V.sub(Bp, A)); const n = Math.max(1, Math.ceil(L / step));
    for (let j = 0; j < n; j++) {
      const off = V.add(A, V.mul(V.sub(Bp, A), j / n)); const d = travelled + L * j / n;
      if (V.len(off) < 0.5) continue;
      const v = mv.translate(off).intersect(fx).volume();
      if (v > 0.5 && first === null) { first = +d.toFixed(1);
        if (process.env.DEBUG_SWEEP) moving.forEach((m, i) => fixed.forEach((f, jj) => { const w = m.translate(off).intersect(f).volume(); if (w > 0.1) { const bb = m.translate(off).intersect(f).boundingBox(); console.log('  sweep', name.slice(0, 14), 'at', d.toFixed(0), 'moving#', i, 'fixed#', jj, w.toFixed(1), 'local', JSON.stringify(V.toLocal(BX.F, bb.min).map(Math.round)), JSON.stringify(V.toLocal(BX.F, bb.max).map(Math.round))); } })); }
      worst = Math.max(worst, v);
    }
    travelled += L;
  }
  return { step: name, path: pts.map(p => p.map(v => +v.toFixed(1))), collisionFreeAlongPath: worst <= 0.5, firstCollisionAfter_mm: first, worstOverlap_mm3: +worst.toFixed(1) };
}
const P_ = n => parts.find(p => p.name === n).solid;
const up = h => [0, h, 0];
const sideIn = (c, h) => [V.add(up(h), V.mul(m3, -12)), V.mul(m3, -12)];      // down through the top, last 12 mm sideways onto the plate
const ring = c => [c.board, c.optics, c.caps, c.carrier];
const shellLU = [P_('body_lower'), P_('body_upper')];
report.assemblySweeps = [
  sweep('1 bench plate + C1 ring/carrier + C1 bracket + C1 camera lowered into body_lower (controller fitted)', [bench.plates.bench, ...ring(c1), c1.bracket, c1.cam], [P_('body_lower'), ctrl], up(330)),
  sweep('2 body_upper lowered onto body_lower', [P_('body_upper')], [bench.plates.bench, ...ring(c1), c1.bracket, c1.cam], up(330)),
  sweep('3 C2 ring + carrier: down through the open top 60 mm to the -x side, then horizontally (perpendicular to its axis) into place', ring(c2), [...shellLU, bench.plates.bench, ...ring(c1), c1.bracket, c1.cam], [V.add(up(220), V.mul(c2.F.K.ex, -60)), V.mul(c2.F.K.ex, -60)]),
  sweep('4 C2 camera bracket: down through the open top, last 12 mm onto the plate', [c2.bracket], [...shellLU, bench.plates.bench, ...ring(c2)], sideIn(c2, 220)),
  sweep('5 C2 camera body slid onto its bracket along the axis from behind', [c2.cam], [...shellLU, bench.plates.bench, ...ring(c2), c2.bracket], V.mul(c2.f, -60)),
  sweep('6 C1 lens pushed in from the front through the window opening + ring hole (thumbscrews out; last 5 mm = thread engagement not swept)', [c1.lens.translate(V.mul(c1.f, 5))], [P_('body_lower'), ...ring(c1), c1.bracket, c1.cam, bench.plates.bench], V.mul(c1.f, 90)),
  sweep('6 C2 lens pushed in from the front through the window opening + ring hole (thumbscrews out; last 5 mm = thread engagement not swept)', [c2.lens.translate(V.mul(c2.f, 5))], [...shellLU, ...ring(c2), c2.bracket, c2.cam, bench.plates.bench], V.mul(c2.f, 90)),
  sweep('7 lid lowered', [P_('lid')], [P_('body_upper'), bench.plates.bench, ...ring(c2), c2.lens, c2.cam, c2.bracket, c2.plugs, c2.thumbs], up(150)),
  sweep('8 C1 baffle in from the front along the C1 axis', [c1.baffle], [P_('body_lower'), ...ring(c1), c1.lens, c1.filterRing, c1.thumbs], V.mul(c1.f, 80)),
  sweep('8 C2 baffle in from the front along the C2 axis', [c2.baffle], [P_('body_upper'), ...ring(c2), c2.lens, c2.filterRing, c2.thumbs], V.mul(c2.f, 80)),
  sweep('9 C1 window into the bezel recess', [c1.window], [P_('body_lower'), c1.baffle], V.mul(c1.F.W.ez, -60)),
  sweep('9 C2 window into the bezel recess', [c2.window], [P_('body_upper'), c2.baffle], V.mul(c2.F.W.ez, -60)),
  sweep('10 C1 bezel onto the window', [P_('bezel_c1')], [P_('body_lower'), c1.window], V.mul(c1.F.W.ez, -60)),
  sweep('10 C2 bezel onto the window', [P_('bezel_c2')], [P_('body_upper'), c2.window], V.mul(c2.F.W.ez, -60)),
];
log('assembly sweeps done');

// leak test: random rays from inside the housing
{
  const obs = T.union([...parts.map(p => p.solid), c1.window, c2.window]);
  const bb = inner.boundingBox(); let n = 0, esc = 0; let seed = 7; const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  while (n < 3000) {
    const p = [0, 1, 2].map(i => bb.min[i] + rnd() * (bb.max[i] - bb.min[i]));
    if (inner.windingNumber([p])[0] < 0.5) continue;
    const th = Math.acos(2 * rnd() - 1), ph = 2 * Math.PI * rnd(); const d = [Math.sin(th) * Math.cos(ph), Math.cos(th), Math.sin(th) * Math.sin(ph)];
    n++; if (!obs.rayCast(p, V.add(p, V.mul(d, 2000))).length) esc++;
  }
  report.leakTest = { rays: n, escaped: esc, note: 'escapes expected only via vents, cable exits and screw holes' };
}

// ---------------------------------------------------------------- stereo analysis (estimates)
{
  const cam1 = Object.assign(makeCam(P.C1_POS, P.C1_ROLL), { name: 'C1' }), cam2 = Object.assign(makeCam(P.C2_POS, P.C2_ROLL), { name: 'C2' });
  const v1a = Object.assign(makeCam([225, 78, 390], 12), { name: 'C1' }), v1b = Object.assign(makeCam([225, 338, 194], 0), { name: 'C2' });
  const shots = [{ name: 'wedge', speed: 25, vla: 30 }, { name: 'driver', speed: 70, vla: 12 }];
  const modes = [{ name: 'ROI 640x320', fps: 1180, roi: P.ROI_PX }, { name: 'full 640x480', fps: 791, roi: P.SENSOR_PX }];
  report.frames = { note: 'pinhole model, ROI centred on the sensor, straight ball path (HLA 0), impact-to-exposure phase unknown -> min/mean/max over 100 phases',
    afterImpact: frameCounts([cam1, cam2], shots, modes), clubApproach_45mps_last100mm: clubFrames([cam1, cam2], modes) };
  const prec = (a, b) => ({ driver_vla12: precision(a, b, { vla: 12 }), wedge_vla30: precision(a, b, { vla: 30 }) });
  report.precisionEstimate = { model: 'Monte Carlo, 0.3 px (1 sigma) centroid noise per camera and axis, f = 1250 px, 7 ball positions over the first 150 mm, midpoint triangulation, straight-line fit. ESTIMATE only (no lens distortion, no calibration error).',
    upright: prec(cam1, cam2), v1_tower: prec(v1a, v1b),
    convergence_deg: { upright: +V.angleBetween(cam1.f, cam2.f).toFixed(2), v1_tower: +V.angleBetween(v1a.f, v1b.f).toFixed(2) } };
  report.rollSensitivity = { note: 'systematic launch-angle error when one camera is rolled 0.1 deg about its axis after calibration (driver, VLA 12, HLA 0)',
    upright: [rollSensitivity(cam1, cam2, 1), rollSensitivity(cam1, cam2, 2)], v1_tower: [rollSensitivity(v1a, v1b, 1), rollSensitivity(v1a, v1b, 2)] };
  log('analysis done');
}

report.parts = partReport; report.removedSlivers = removedSlivers;
{ const rw = V.toWorld(BX.F, lidf.refLocal);
  report.lid = { sightRefLocal: lidf.refLocal.map(v => +v.toFixed(1)), sightRefWorld: rw.map(v => +v.toFixed(1)),
    refToBall_horizontal: { alongTarget_X: +rw[0].toFixed(1), awayFromGolfer_Z: +rw[2].toFixed(1), distance: +Math.hypot(rw[0], rw[2]).toFixed(1) },
    note: 'sight groove on the lid is parallel to world X (target line); the short notch points at the point under the ball' }; }
writePlateDrawings(path.join(HERE, 'plates'), bench);
fs.writeFileSync(path.join(HERE, 'report.json'), JSON.stringify(report, null, 2));
log('report.json written');
if (!process.env.NO_RENDER) { renderAll({ dir: PRE, parts, ref, mods, report, bench, BX }); log('previews done'); }
