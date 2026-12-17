// Parametric 3D-printable housing sketch for the two-camera golf launch monitor.
//   npm run build      -> stl/*.stl, preview/*.png, report.json, plates/*.svg
// Parameters: params.mjs.  Geometry kernel: manifold-3d (Apache-2.0, guaranteed manifold booleans).
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import Module from 'manifold-3d';
import * as V from './lib/vec.mjs';
import * as P from './params.mjs';
import { makeTools, WZ, CAMZ, CARRIER } from './lib/parts.mjs';
import { buildModules, buildBench } from './lib/assembly.mjs';
import { skeletons, buildShellSolids } from './lib/shell.mjs';
import { controllerFrame, controllerSolid, bezelFeatures, hatch, rearCutouts, baseFeatures, benchAnchors } from './lib/features.mjs';
import { meshOf, writeSTL, checkSTL } from './lib/stl.mjs';
import { runChecks } from './lib/checks.mjs';
import { renderAll } from './lib/previews.mjs';
import { writePlateDrawings } from './lib/plates.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const STL = path.join(HERE, 'stl'), PRE = path.join(HERE, 'preview');
for (const d of [STL, PRE, path.join(HERE, 'plates')]) fs.mkdirSync(d, { recursive: true });
const t0 = Date.now();
const log = (...a) => console.log(`[${((Date.now() - t0) / 1000).toFixed(1)}s]`, ...a);

const wasm = await Module(); wasm.setup();
const T = makeTools(wasm);
const { M } = T;

// ---------------------------------------------------------------- components + bench
const mods = buildModules(T);
const bench = buildBench(T, mods);
const CF = controllerFrame(mods);
const ctrl = controllerSolid(T, CF);
log('modules + bench built');

// ---------------------------------------------------------------- shell
const sk = skeletons(T, mods, bench);
let { outer, inner } = buildShellSolids(T, sk, mods);
const above = (y) => T.box([-2000, y, -2000], [2000, 3000, 2000]);
outer = outer.intersect(above(P.FLOOR_Y));
inner = inner.intersect(above(P.FLOOR_Y + P.FLOOR_T));
let shell = outer.subtract(inner);

// keep-free volume: nothing printed may enter it (except parts that are meant to touch)
const keepFree = T.union([
  ...mods.cams.flatMap(c => [
    T.place(T.cyl(P.RING.R_OUT + 3, -1, CARRIER.Z1 + 1, 96), c.F.R),
    T.place(T.cyl(P.LENS.D / 2 + P.LENS.THUMB_PROTRUDE + 1.5, -1, CAMZ.seat0 + 1, 64), c.F.R),
    T.place(T.box([-16.5, -16.5, CAMZ.seat0], [16.5, 16.5, CAMZ.clear1]), c.F.K),
    c.carrier, c.bracket, c.plugs]),
  bench.plates.cam1, bench.plates.cam2, bench.plates.spine, ctrl,
]);

// optical keep-out: module front zone (bezel, window, baffle, light path) - no flange rims here
const viewKeep = T.union(mods.cams.map(c => T.place(T.box([-P.MODULE_HALF - 1, -P.MODULE_HALF - 1, WZ.front - 20], [P.MODULE_HALF + 1, P.MODULE_HALF + 1, CARRIER.Z1 + 2]), c.F.W)));
const bez = mods.cams.map(c => bezelFeatures(T, c, outer));
const hat = mods.cams.map(c => hatch(T, c));
const rear = rearCutouts(T, mods, CF);
const basef = baseFeatures(T, CF);
const anchors = benchAnchors(T, bench, outer);
shell = T.union([shell, bez[0].add, bez[1].add,
  hat[0].bosses.intersect(outer).subtract(keepFree), hat[1].bosses.intersect(outer).subtract(keepFree),
  basef.add.intersect(outer).subtract(keepFree), anchors.add.subtract(keepFree)]);
shell = shell.subtract(T.union([bez[0].sub, bez[1].sub, hat[0].opening, hat[1].opening, hat[0].inserts, hat[1].inserts,
  rear, basef.sub, anchors.sub]));
log('shell + features', shell.volume().toFixed(0), 'mm3');

// ---------------------------------------------------------------- split into printable pieces
const BIG = 3000;
const half = (o, n, pos) => T.place(T.box([-BIG, -BIG, pos ? 0 : -BIG], [BIG, BIG, pos ? BIG : 0]), V.frameZ(o, n));
function splitPiece(piece, o, n, negName, posName, rim = true, limit = null) {
  // limit: optional solid that bounds the negative side (e.g. only the low arm)
  let Hn = half(o, n, false); if (limit) Hn = Hn.intersect(limit);
  const Hp = T.box([-BIG, -BIG, -BIG], [BIG, BIG, BIG]).subtract(Hn);
  let sp = piece.solid.intersect(Hp), sn = piece.solid.intersect(Hn);
  const rp = piece.region.intersect(Hp), rn = piece.region.intersect(Hn);
  const bolts = [];
  if (rim) {
    const F = V.frameZ(o, n); const inv = V.mat4(V.invert(F));
    const cs = inner.transform(inv).slice(0);   // true inner wall only (region limits applied below)
    const W = P.FLANGE.W, Tf = P.FLANGE.T;
    const band = cs.offset(1.0, 'Round', 2, 32).subtract(cs.offset(-W, 'Round', 2, 32));   // +1 mm: fuse into the wall
    let rim3 = T.place(band.extrude(2 * Tf).translate([0, 0, -Tf]), F).intersect(outer).intersect(piece.region).subtract(keepFree).subtract(viewKeep);
    // bolts every BOLT_SPACING along the rim mid-line; only where the rim is intact around the hole
    const mid = cs.offset(-W / 2, 'Round', 2, 32).toPolygons();
    // candidates every 5 mm along the rim mid-line; keep those with an intact rim all around the hole,
    // greedily, at least BOLT_SPACING apart
    const cand = [];
    for (const poly of mid) for (let i = 0; i < poly.length; i++) {
      const a = poly[i], b = poly[(i + 1) % poly.length]; const l = Math.hypot(b[0] - a[0], b[1] - a[1]);
      for (let s = 0; s < l; s += 5) cand.push([a[0] + (b[0] - a[0]) * s / l, a[1] + (b[1] - a[1]) * s / l]);
    }
    const test = []; for (const c of cand) for (let a = 0; a < 8; a++) for (const z of [-Tf / 2, Tf / 2]) test.push(V.toWorld(F, [c[0] + 3.6 * Math.cos(a * Math.PI / 4), c[1] + 3.6 * Math.sin(a * Math.PI / 4), z]));
    const wn = cand.length ? rim3.windingNumber(test) : [];
    const ok = cand.filter((c, i) => wn.slice(i * 16, i * 16 + 16).every(v => v > 0.5));
    const chosen = [];
    for (const c of ok) if (chosen.every(q => Math.hypot(q[0] - c[0], q[1] - c[1]) >= P.FLANGE.BOLT_SPACING)) chosen.push(c);
    const ins = [], clr = [];
    for (const c of chosen) {
      bolts.push(V.toWorld(F, [c[0], c[1], 0]));
      ins.push(T.place(T.cyl(P.FLANGE.INSERT_D / 2, -Tf - 0.5, 0.01, 16, c[0], c[1]), F));
      clr.push(T.place(T.cyl(P.FLANGE.CLEAR_D / 2, -0.01, Tf + 0.5, 16, c[0], c[1]), F));
    }
    sp = sp.add(rim3.intersect(Hp)); sn = sn.add(rim3.intersect(Hn));
    if (ins.length) { sn = sn.subtract(T.union(ins)); sp = sp.subtract(T.union(clr)); }
  }
  return [{ name: negName, solid: sn, region: rn, bolts }, { name: posName, solid: sp, region: rp, bolts }];
}

let rest = { name: 'shell', solid: shell, region: T.box([-BIG, -BIG, -BIG], [BIG, BIG, BIG]) };
const pieces = {};
const c1 = mods.cams[0], c2 = mods.cams[1];
for (const [c, nm] of [[c1, 'bezel_c1'], [c2, 'bezel_c2']]) {
  // the bezel is the module front in front of the window-clamp plane (limited box, not a half-space)
  const box = T.place(T.box([-P.MODULE_HALF - 1, -P.MODULE_HALF - 1, WZ.front - 20], [P.MODULE_HALF + 1, P.MODULE_HALF + 1, WZ.cut]), c.F.W);
  pieces[nm] = { name: nm, solid: rest.solid.intersect(box), region: rest.region.intersect(box), bolts: [] };
  rest = { name: 'rest', solid: rest.solid.subtract(box), region: rest.region.subtract(box) };
}
const [lower, upper] = splitPiece(rest, [0, P.SPLIT.Y1, 0], [0, 1, 0], 'lower', 'upper');
const [ba, lower2] = splitPiece(lower, [0, 0, P.SPLIT.ARM_Z], [0, 0, 1], 'base_arm', 'lower2', true, T.box([-BIG, -BIG, -BIG], [BIG, P.PLATFORM_Y + 20, BIG]));
const u1h = V.norm([-c1.f[0], 0, -c1.f[2]]);
const [bf, br] = splitPiece(lower2, V.add([c1.pos[0], 0, c1.pos[2]], V.mul(u1h, P.SPLIT.C1_AX)), u1h, 'base_front', 'base_rear');
const e1 = bench.BF.ex;
const [neck, head] = splitPiece(upper, V.toWorld(bench.BF, [P.SPLIT.NECK_E1, 0, 0]), e1, 'neck', 'head');
Object.assign(pieces, { base_arm: ba, base_front: bf, base_rear: br, neck, head });
const cutBolts = { ['lower|upper (y=' + P.SPLIT.Y1 + ')']: lower.bolts.length, 'base_arm|base_front': ba.bolts.length, 'base_front|base_rear': bf.bolts.length, 'neck|head': neck.bolts.length };
log("split done"); for (const [k, v] of Object.entries(pieces)) console.log(k, v.solid.volume().toFixed(0), v.region.volume().toExponential(2)); console.log("lower", lower.solid.volume(), "upper", upper.solid.volume(), "rest", rest.solid.volume());

// ---------------------------------------------------------------- printable parts list (world pose + print "up")
const m3 = mods.m3;
const parts = [
  { name: 'base_arm', solid: ba.solid, up: [0, 1, 0], color: [205, 212, 220] },
  { name: 'base_front', solid: bf.solid, up: [0, 1, 0], color: [214, 218, 210] },
  { name: 'base_rear', solid: br.solid, up: [0, 1, 0], color: [200, 206, 214] },
  { name: 'neck', solid: neck.solid, up: [0, 1, 0], color: [214, 210, 200] },
  { name: 'head', solid: head.solid, up: e1, color: [205, 214, 205] },
  { name: 'bezel_c1', solid: pieces.bezel_c1.solid, up: c1.F.W.ez, color: [70, 74, 80] },
  { name: 'bezel_c2', solid: pieces.bezel_c2.solid, up: c2.F.W.ez, color: [70, 74, 80] },
  { name: 'hatch_c1', solid: hat[0].cover, up: c1.F.R.ex, color: [90, 140, 200] },
  { name: 'hatch_c2', solid: hat[1].cover, up: c2.F.R.ex, color: [90, 140, 200] },
  { name: 'ring_carrier_c1', solid: c1.carrier, up: V.mul(m3, -1), color: [230, 130, 40] },
  { name: 'ring_carrier_c2', solid: c2.carrier, up: V.mul(m3, -1), color: [230, 130, 40] },
  { name: 'cam_bracket_c1', solid: c1.bracket, up: V.mul(m3, -1), color: [120, 200, 70] },
  { name: 'cam_bracket_c2', solid: c2.bracket, up: V.mul(m3, -1), color: [120, 200, 70] },
  { name: 'baffle_c1', solid: c1.baffle, up: c1.F.W.ez, color: [25, 25, 25] },
  { name: 'baffle_c2', solid: c2.baffle, up: c2.F.W.ez, color: [25, 25, 25] },
];

// print pose: 'up' -> +Z, best rotation about Z to fit the bed, min corner at the origin
// area (cm2) of faces steeper than 45 deg overhang that are not on the bed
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
    let w = x1 - x0, h = y1 - y0; const fits = Math.max(w, h) <= Math.max(P.BED[0], P.BED[1]) && Math.min(w, h) <= Math.min(P.BED[0], P.BED[1]);
    const score = (fits ? 0 : 1e6) + Math.max(w, h);
    if (!best || score < best.score) best = { score, a, w, h, fits };
  }
  const posed = loc.rotate([0, 0, best.a]); const bb = posed.boundingBox();
  const out = posed.translate([-bb.min[0], -bb.min[1], -bb.min[2]]);
  const size = [bb.max[0] - bb.min[0], bb.max[1] - bb.min[1], bb.max[2] - bb.min[2]];
  return { out, size, fits: best.fits && size[2] <= P.BED[2] };
}

const partReport = []; const removedSlivers = [];
for (const p of parts) {
  const bodies = p.solid.decompose(); if (bodies.length < 2) continue;
  const big = bodies.filter(b => b.volume() >= P.MIN_BODY); bodies.filter(b => b.volume() < P.MIN_BODY).forEach(b => removedSlivers.push({ part: p.name, volume_mm3: +b.volume().toFixed(0) }));
  p.solid = T.union(big);
}
for (const p of parts) { console.log(p.name, p.solid.volume().toFixed(0), JSON.stringify(p.solid.boundingBox()));
  const comps = p.solid.decompose();
  // print orientation is chosen per part (see the list above); overhang area is reported for it
  const pose = printPose(p.solid, p.up); pose.overhang = overhangArea(meshOf(pose.out)); pose.upWorld = p.up;
  const file = path.join(STL, p.name + '.stl');
  writeSTL(file, meshOf(pose.out), p.name);
  const chk = checkSTL(file);
  partReport.push({ name: p.name, bodies: comps.length, printSize: pose.size.map(v => +v.toFixed(1)), fitsBed: pose.fits, printUpWorld: pose.upWorld.map(v => +v.toFixed(3)), overhang45_cm2: +pose.overhang.toFixed(1),
    manifold: chk.manifold, badEdgeUse: chk.badEdgeUse, badDirected: chk.badDirected, triangles: chk.triangles,
    volume_cm3: +(chk.volume / 1000).toFixed(1), genus: p.solid.genus() });
  log('chk', JSON.stringify({bu: chk.badEdgeUse, bd: chk.badDirected, dg: chk.degenerate, vols: comps.map(c => +c.volume().toFixed(1))}));
  log('part', p.name, 'up', pose.upWorld.map(v => v.toFixed(2)).join(','), 'overhang', pose.overhang.toFixed(1), pose.size.map(v => v.toFixed(0)).join('x'), pose.fits ? 'fits' : 'DOES NOT FIT', chk.manifold ? 'manifold' : 'NOT MANIFOLD', 'bodies=' + comps.length);
}

// ---------------------------------------------------------------- reference geometry (not printed)
const ball = M.sphere(P.BALL_R, 64).translate(P.BALL);
const ref = [];
const R = (name, solid, color, alpha) => ref.push({ name, solid, color, alpha });
for (const c of mods.cams) {
  const k = c.i + 1;
  R('lens' + k, c.lens, [55, 55, 60]); R('glass' + k, c.glass, [20, 40, 90]); R('thumbs' + k, c.thumbs, [210, 160, 20]);
  R('camera' + k, c.cam, [35, 70, 170]); R('plugs' + k, c.plugs, [70, 130, 230]);
  R('ring' + k, c.board, [235, 235, 235]); R('optics' + k, c.optics, [250, 235, 170]); R('caps' + k, c.caps, [30, 30, 30]); R('j1_' + k, c.j1, [245, 245, 245]);
  R('window' + k, c.window, [150, 200, 255], 0.3);
}
R('plate_cam1', bench.plates.cam1, [168, 172, 180]); R('plate_cam2', bench.plates.cam2, [168, 172, 180]); R('plate_spine', bench.plates.spine, [150, 155, 165]);
R('controller', ctrl, [20, 120, 60]);
R('ball', ball, [255, 255, 255]);

// assembly preview STL (viewing only, world coordinates)
const assembly = T.union([...parts.map(p => p.solid), ...ref.map(r => r.solid)]);
writeSTL(path.join(STL, 'assembly_preview.stl'), meshOf(assembly), 'assembly_preview');
log('assembly preview written');

// ---------------------------------------------------------------- checks + previews + drawings
const report = runChecks({ T, mods, bench, parts, ref, ctrl, keepFree, anchors, pieces, CF });
// leak test: random rays from inside the housing; fraction that escapes without hitting a printed part or
// window (expected: only through vents / cable exits / screw holes)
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
report.parts = partReport; report.removedSlivers = removedSlivers;
report.flangeBoltsPerCut = cutBolts;
writePlateDrawings(path.join(HERE, 'plates'), bench);
fs.writeFileSync(path.join(HERE, 'report.json'), JSON.stringify(report, null, 2));
log('checks written to report.json');
renderAll({ dir: PRE, parts, ref, mods, report, bench });
log('previews done');
