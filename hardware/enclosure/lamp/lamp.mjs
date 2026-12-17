// Parametric 3D-printable "balanced-arm desk lamp" housing for the two-camera golf launch monitor.
//   npm run build      -> stl/*.stl, preview/*.png, report.json, plates/*.svg
// Parameters: params.mjs. Geometry kernel: manifold-3d (Apache-2.0, manifold booleans).
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import Module from 'manifold-3d';
import * as V from './lib/vec.mjs';
import * as P from './params.mjs';
import { makeTools, WZ, CAMZ, CARRIER } from './lib/parts.mjs';
import { buildModules, buildSkeleton, PF, fromPlane, toPlane } from './lib/skeleton.mjs';
import { buildHeadShell, buildBaseShell, bezelFeatures, hatch, baseFeatures, controllerFrame, controllerSolid, plateAnchors, sleeve, jointCaps, fairing } from './lib/shells.mjs';
import { meshOf, writeSTL, checkSTL } from './lib/stl.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const STL = path.join(HERE, 'stl'), PRE = path.join(HERE, 'preview');
for (const d of [STL, PRE, path.join(HERE, 'plates')]) fs.mkdirSync(d, { recursive: true });
const t0 = Date.now();
const log = (...a) => console.log(`[${((Date.now() - t0) / 1000).toFixed(1)}s]`, ...a);
const QUICK = !!process.env.QUICK || process.argv.includes('--quick');

const wasm = await Module(); wasm.setup();
const T = makeTools(wasm);
const { M } = T;

// ---------------------------------------------------------------- components + skeleton
const mods = buildModules(T);
const [c1, c2] = mods.cams;
const sk = buildSkeleton(T, mods);
const CF = controllerFrame();
const ctrl = controllerSolid(T, CF);
log('modules + skeleton; elbow', sk.G.E.map(v => v.toFixed(0)).join(','), 'angle', sk.G.elbowAngle.toFixed(1), 'arms', sk.G.lower.L.toFixed(0), sk.G.upper.L.toFixed(0));

// ---------------------------------------------------------------- keep-free volume
const metal = T.union([sk.plates.keel, sk.plates.head, sk.plates.gusset, sk.tubes.tube_lower, sk.tubes.tube_upper, sk.boltSolids]);
const metalGrown = T.union([sk.platesGrown.keel, sk.platesGrown.head, sk.platesGrown.gusset, sk.tubes.tube_lower_grown, sk.tubes.tube_upper_grown, sk.boltSolids]);
const camKeep = c => T.union([
  T.place(T.cyl(P.RING.R_OUT + 3, -1, CARRIER.Z1 + 1, 96), c.F.R),
  T.place(T.cyl(P.LENS.D / 2 + P.LENS.THUMB_PROTRUDE + 1.5, -1, CAMZ.seat0 + 1, 64), c.F.R),
  T.place(T.box([-16.5, -16.5, CAMZ.seat0], [16.5, 16.5, CAMZ.clear1]), c.F.K),
  c.carrier, c.bracket, c.plugs]);
const keepFree = T.union([camKeep(c1), camKeep(c2), metalGrown, ctrl]);

// ---------------------------------------------------------------- shells
const hs = buildHeadShell(T, c2);
const bs = buildBaseShell(T, c1);
// fairings around the plate fins (part of the side caps)
{
  const A = P.ARM;
  const yokeB = fairing(T, sk.plates2D.keel, P.SEAM_W, P.PLATE_W0 + P.PLATE_T + 4, T.box([-3000, 150, -3000], [3000, sk.G.B[1] - A.RJ.B - 4, 3000]), sk.G.B, A.RJ.B);
  const hb = c2.F.R; const behind = T.place(T.box([-200, -200, 70], [200, 200, 400]), hb);
  const yokeH = fairing(T, sk.plates2D.head, P.SEAM_W, P.PLATE_W0 + P.PLATE_T + 4, behind, sk.G.H, A.RJ.H).subtract(hs.inner);
  bs.outer = bs.outer.add(yokeB); hs.outer = hs.outer.add(yokeH);
}
let head = hs.outer.subtract(hs.inner), base = bs.outer.subtract(bs.inner);
const bz = [bezelFeatures(T, c1, bs.outer), bezelFeatures(T, c2, hs.outer)];
const ht = [hatch(T, c1, bs.outer), hatch(T, c2, hs.outer)];
const bf = baseFeatures(T, bs.BF, c1, CF);
const holesAnchor = { keel: sk.holes.keel, head: sk.holes.head };
const anK = plateAnchors(T, sk.plates2D.keel, bs.outer, keepFree, sk.holes.keel, 3);
const anH = plateAnchors(T, sk.plates2D.head, hs.outer, keepFree, sk.holes.head, 3);
log('anchors keel', anK.pts.length, 'head', anH.pts.length);
base = T.union([base, bz[0].add, ht[0].pad.subtract(bs.inner), bf.add.intersect(bs.outer).subtract(keepFree), anK.add.subtract(keepFree)])
  .subtract(T.union([bz[0].sub, ht[0].opening, ht[0].inserts, bf.sub, anK.sub, metalGrown]));
head = T.union([head, bz[1].add, ht[1].pad.subtract(hs.inner), anH.add.subtract(keepFree)])
  .subtract(T.union([bz[1].sub, ht[1].opening, ht[1].inserts, anH.sub, hs.cable, metalGrown]));
log('shells', head.volume().toFixed(0), base.volume().toFixed(0));

// ---------------------------------------------------------------- split: bezels, then the seam plane w = SEAM_W
const BIG = 3000;
function seamSplit(solid, inner, regionLimit, negName, posName) {
  const n = P.PLANE_M, o = fromPlane(0, 0, P.SEAM_W);
  const F = V.frameZ(o, n); const inv = V.mat4(V.invert(F));
  const Hn = T.place(T.box([-BIG, -BIG, -BIG], [BIG, BIG, 0]), F), Hp = T.place(T.box([-BIG, -BIG, 0], [BIG, BIG, BIG]), F);
  let sn = solid.intersect(Hn), sp = solid.intersect(Hp);
  const W = P.FLANGE.W, Tf = P.FLANGE.T;
  const cs = inner.transform(inv).slice(0);
  const band = cs.offset(1.0, 'Round', 2, 32).subtract(cs.offset(-W, 'Round', 2, 32));
  let rim = T.place(band.extrude(2 * Tf).translate([0, 0, -Tf]), F).intersect(regionLimit).subtract(keepFree);
  const mid = cs.offset(-W / 2, 'Round', 2, 32).toPolygons();
  const cand = [];
  for (const poly of mid) for (let i = 0; i < poly.length; i++) {
    const a = poly[i], b = poly[(i + 1) % poly.length]; const l = Math.hypot(b[0] - a[0], b[1] - a[1]);
    for (let s = 0; s < l; s += 4) cand.push([a[0] + (b[0] - a[0]) * s / l, a[1] + (b[1] - a[1]) * s / l]);
  }
  const test = []; for (const c of cand) for (let a = 0; a < 8; a++) for (const z of [-Tf / 2, Tf / 2]) test.push(V.toWorld(F, [c[0] + 3.6 * Math.cos(a * Math.PI / 4), c[1] + 3.6 * Math.sin(a * Math.PI / 4), z]));
  const wn = cand.length ? rim.windingNumber(test) : [];
  let ok = cand.filter((c, i) => wn.slice(i * 16, i * 16 + 16).every(v => v > 0.5));
  const chosen = [];
  for (const c of ok) {
    if (!chosen.every(q => Math.hypot(q[0] - c[0], q[1] - c[1]) >= P.FLANGE.BOLT_SPACING)) continue;
    // screw access channel from the rim straight out through the side cap: must not touch components/metal
    const ch = T.place(T.cyl(P.FLANGE.HEAD_D / 2 + 0.5, Tf, 200, 20, c[0], c[1]), F);
    if (ch.intersect(keepFree).volume() > 0.01) continue;
    chosen.push(c);
  }
  const ins = [], clr = [], bolts = [];
  for (const c of chosen) {
    bolts.push(V.toWorld(F, [c[0], c[1], 0]));
    ins.push(T.place(T.cyl(P.FLANGE.INSERT_D / 2, -Tf - 1.5, 0.01, 16, c[0], c[1]), F));
    clr.push(T.place(T.cyl(P.FLANGE.CLEAR_D / 2, -0.01, Tf + 0.5, 16, c[0], c[1]), F), T.place(T.cyl(P.FLANGE.HEAD_D / 2, Tf, 200, 20, c[0], c[1]), F));
  }
  sp = sp.add(rim.intersect(Hp)); sn = sn.add(rim.intersect(Hn));
  if (ins.length) { sn = sn.subtract(T.union(ins)); sp = sp.subtract(T.union(clr)); }
  return [{ name: negName, solid: sn, bolts }, { name: posName, solid: sp, bolts }];
}
const bezel_c1 = base.intersect(bz[0].region), bezel_c2 = head.intersect(bz[1].region);
base = base.subtract(bz[0].region); head = head.subtract(bz[1].region);
const notBezel = (b) => T.box([-BIG, -BIG, -BIG], [BIG, BIG, BIG]).subtract(b.region);
const [baseMain, baseSide] = seamSplit(base, bs.inner, notBezel(bz[0]), 'base_main', 'base_side');
const [shadeMain, shadeSide] = seamSplit(head, hs.inner, notBezel(bz[1]), 'shade_main', 'shade_side');
log('seam bolts: base', baseMain.bolts.length, 'shade', shadeMain.bolts.length);

// ---------------------------------------------------------------- cosmetic arm parts
const A = P.ARM;
const sl = [sleeve(T, sk.tubeDefs[0], A.RJ.B, A.RJ.E, +1), sleeve(T, sk.tubeDefs[1], A.RJ.E, A.RJ.H, -1)];
const tubesGrown = T.union([sk.tubes.tube_lower_grown, sk.tubes.tube_upper_grown]);
const caps = {
  B: jointCaps(T, 'B', sk.G.B, A.RJ.B, tubesGrown, sk.boltSolids, sk.capScrews.B, true),
  E: jointCaps(T, 'E', sk.G.E, A.RJ.E, tubesGrown, sk.boltSolids, sk.capScrews.E, true),
  H: jointCaps(T, 'H', sk.G.H, A.RJ.H, tubesGrown, sk.boltSolids, sk.capScrews.H, false),
};
caps.H.outer = caps.H.outer.subtract(hs.grown);
log('arm parts');

// ---------------------------------------------------------------- printable parts
const m3 = P.PLANE_M;
const CREAM = [236, 230, 214], CREAM2 = [236, 230, 214], GRAPH = [64, 66, 72], ALU = [200, 202, 207];
const parts = [
  { name: 'base_main', solid: baseMain.solid, up: [0, 1, 0], color: CREAM, shell: true },
  { name: 'base_side', solid: baseSide.solid, up: V.mul(m3, -1), color: CREAM2, shell: true },
  { name: 'shade_main', solid: shadeMain.solid, up: m3, color: CREAM, shell: true },
  { name: 'shade_side', solid: shadeSide.solid, up: V.mul(m3, -1), color: CREAM2, shell: true },
  { name: 'bezel_c1', solid: bezel_c1, up: c1.F.W.ez, color: GRAPH, shell: true },
  { name: 'bezel_c2', solid: bezel_c2, up: c2.F.W.ez, color: GRAPH, shell: true },
  { name: 'hatch_c1', solid: ht[0].cover, up: V.mul(m3, 1), color: CREAM, shell: true },
  { name: 'hatch_c2', solid: ht[1].cover, up: V.mul(m3, 1), color: CREAM, shell: true },
  { name: 'sleeve_lower', solid: sl[0].solid, up: sl[0].up, color: CREAM, shell: true, arm: true },
  { name: 'sleeve_upper', solid: sl[1].solid, up: sl[1].up, color: CREAM, shell: true, arm: true },
  { name: 'spring_lower', solid: sl[0].spring, up: sl[0].up, color: [176, 180, 186], shell: true },
  { name: 'spring_upper', solid: sl[1].spring, up: sl[1].up, color: [176, 180, 186], shell: true },
  { name: 'cap_base_out', solid: caps.B.outer, up: V.mul(m3, -1), color: ALU, shell: true },
  { name: 'cap_base_in', solid: caps.B.inner, up: m3, color: ALU, shell: true },
  { name: 'cap_elbow_out', solid: caps.E.outer, up: V.mul(m3, -1), color: ALU, shell: true },
  { name: 'cap_elbow_in', solid: caps.E.inner, up: m3, color: ALU, shell: true },
  { name: 'cap_head_out', solid: caps.H.outer, up: V.mul(m3, -1), color: ALU, shell: true },
  { name: 'ring_carrier_c1', solid: c1.carrier, up: V.mul(m3, -1), color: [230, 130, 40] },
  { name: 'ring_carrier_c2', solid: c2.carrier, up: V.mul(m3, -1), color: [230, 130, 40] },
  { name: 'cam_bracket_c1', solid: c1.bracket, up: V.mul(m3, -1), color: [120, 200, 70] },
  { name: 'cam_bracket_c2', solid: c2.bracket, up: V.mul(m3, -1), color: [120, 200, 70] },
  { name: 'baffle_c1', solid: c1.baffle, up: c1.F.W.ez, color: [25, 25, 25] },
  { name: 'baffle_c2', solid: c2.baffle, up: c2.F.W.ez, color: [25, 25, 25] },
];
for (const p of parts) p.solid = p.solid.subtract(T.M.cube([1, 1, 1]).translate([1e5, 1e5, 1e5]));

// drop tiny slivers left by boolean cuts
const removedSlivers = [];
for (const p of parts) {
  const bodies = p.solid.decompose(); if (bodies.length < 2) continue;
  const big = bodies.filter(b => b.volume() >= P.MIN_BODY || p.name.startsWith('baffle')); bodies.filter(b => !big.includes(b)).forEach(b => removedSlivers.push({ part: p.name, volume_mm3: +b.volume().toFixed(0) }));
  p.solid = T.union(big);
}

// ---------------------------------------------------------------- reference geometry (not printed)
const ball = M.sphere(P.BALL_R, 64).translate(P.BALL);
const ref = [];
const R = (name, solid, color, alpha) => ref.push({ name, solid, color, alpha });
for (const c of mods.cams) {
  const k = c.i + 1;
  R('lens' + k, c.lens, [55, 55, 60]); R('glass' + k, c.glass, [20, 40, 90]); R('thumbs' + k, c.thumbs, [210, 160, 20]);
  R('camera' + k, c.cam, [35, 70, 170]); R('plugs' + k, c.plugs, [70, 130, 230]);
  R('ring' + k, c.board, [235, 235, 235]); R('optics' + k, c.optics, [255, 244, 190]); R('caps' + k, c.caps, [30, 30, 30]); R('j1_' + k, c.j1, [245, 245, 245]);
  R('window' + k, c.window, [150, 200, 255], 0.3);
}
R('plate_keel', sk.plates.keel, [175, 178, 186]); R('plate_head', sk.plates.head, [175, 178, 186]); R('plate_gusset', sk.plates.gusset, [175, 178, 186]);
R('tube_lower', sk.tubes.tube_lower, [160, 165, 172]); R('tube_upper', sk.tubes.tube_upper, [160, 165, 172]);
R('bolts_m5', sk.boltSolids, [90, 90, 95]);
R('controller', ctrl, [20, 120, 60]);
R('ball', ball, [255, 255, 255]);

// ballast pocket: free cavity volume in the rear plinth sector outside the R0 wall, below Y1
let ballastPocket;
{
  const Bl = P.BALLAST; const t0 = V.rad(Bl.ANG[0]), t1 = V.rad(Bl.ANG[1]);
  const sect = [fromPlane(P.BASE_S, 0, 0)];
  for (let k = 0; k <= 32; k++) { const t = t0 + (t1 - t0) * k / 32; sect.push(fromPlane(P.BASE_S - 300 * Math.cos(t), 0, 300 * Math.sin(t))); }
  const prism = T.M.extrude(new T.CS([sect.map(p => [p[0], -p[2]])]), 1).rotate([-90, 0, 0]).scale([1, Bl.Y1 - P.FLOOR_Y - P.FLOOR_T, 1]).translate([0, P.FLOOR_Y + P.FLOOR_T, 0]);
  const BFr = V.frame(fromPlane(P.BASE_S, 0, 0), P.PLANE_D, V.mul(P.PLANE_M, -1), [0, 1, 0]);
  const zone = prism.subtract(T.place(T.cyl(Bl.R0, -10, 300, 96), BFr));
  const free = bs.inner.intersect(zone).subtract(T.union(parts.map(p => p.solid))).subtract(keepFree);
  ballastPocket = { volume_cm3: +(free.volume() / 1000).toFixed(0), controllerInSector_mm3: +ctrl.intersect(zone).volume().toFixed(1),
    leadShot_g: Math.round(free.volume() / 1000 * 6.7), steelShot_g: Math.round(free.volume() / 1000 * 4.6) };
  log('ballast pocket', JSON.stringify(ballastPocket));
}
export const ctx = { ballastPocket, T, mods, sk, parts, ref, ctrl, keepFree, CF, log, HERE, STL, PRE, QUICK, caps, sl, anK, anH, baseMain, shadeMain, bz, ht, hs, bs };

if (process.env.DBGVIEW) { const { debugView } = await import('./lib/previews.mjs'); const e = JSON.parse(process.env.DBGVIEW); debugView(ctx, e.file, fromPlane(...e.eye), fromPlane(...e.target), e.scale); process.exit(0); }
if (QUICK) {
  const { quickRender } = await import('./lib/previews.mjs');
  quickRender(ctx);
  log('quick render done');
} else {
  const { finish } = await import('./lib/finish.mjs');
  await finish(ctx);
}
