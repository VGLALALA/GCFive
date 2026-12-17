// The printed box: rounded cuboid shell, flat front with two recessed bezels, lens hatch, rear panel,
// feet, controller standoffs, bench anchors, lid features. All built in BOX-local coordinates
// (x right, y up, z backwards from the outer front face) and placed with the box frame.
import * as V from './vec.mjs';
import * as P from '../params.mjs';
import { WZB, chamferSquare } from './assembly.mjs';

const B = P.BOX;
// fine sphere point set for smooth rounded edges
const SPH = (() => { const pts = []; const nl = 10, nm = 32;
  for (let i = 0; i <= nl; i++) { const th = Math.PI * i / nl; const n = (i === 0 || i === nl) ? 1 : nm;
    for (let j = 0; j < n; j++) { const ph = 2 * Math.PI * j / nm; pts.push([Math.sin(th) * Math.cos(ph), Math.cos(th), Math.sin(th) * Math.sin(ph)]); } }
  return pts; })();
// sphere-swept prism: convex (z, y) profile, inset by r (exact), swept with a sphere of radius rs
function roundedPrism(T, profileZY, xHalf, r, rs) {
  const inset = new T.CS([profileZY]).offset(-r, 'Miter', 10).toPolygons()[0];
  const pts = [];
  for (const [z, y] of inset) for (const x of [-xHalf + r, xHalf - r]) for (const s of SPH) pts.push([x + s[0] * rs, y + s[1] * rs, z + s[2] * rs]);
  return T.M.hull(pts);
}
// two convex pieces: lower (vertical front at z = 0) and upper (front leaning forward by BETA); they
// overlap by 2 x OVL around the knee so the union is closed and the inner offsets merge
export function shellLocal(T, BX) {
  const hw = B.W / 2, r = B.ROUND, OVL = 40, k = BX.kneeY;
  const lowerP = [[0, B.Y0], [B.DEPTH, B.Y0], [B.DEPTH, k + OVL], [0, k + OVL]];
  const upperP = [[BX.zU(k - OVL), k - OVL], [B.DEPTH, k - OVL], [B.DEPTH, B.Y1], [BX.zU(B.Y1), B.Y1]];
  const outer = roundedPrism(T, lowerP, hw, r, r).add(roundedPrism(T, upperP, hw, r, r));
  const inner = roundedPrism(T, lowerP, hw, r, r - P.WALL).add(roundedPrism(T, upperP, hw, r, r - P.WALL));
  return { outer, inner, frontTopZ: BX.zU(B.Y1) };
}
// rounded-square prism (box-local, axis along z)
export const rsq = (T, cx, cy, h, rc, z0, z1) => T.CS.square([2 * (h - rc), 2 * (h - rc)], true).offset(rc, 'Round', 2, 48).extrude(z1 - z0).translate([cx, cy, z0]);

// bezel: separate dark plate in a recess of the front facet, window + spider clamped behind it.
// Built in the window frame W (origin on the facet's outer surface, z backwards) and placed in the world.
export function bezelFeatures(T, W, outerW) {
  const pw = m => T.place(m, W);
  const h = P.BEZEL.HALF, rc = P.BEZEL.CORNER_R;
  const collar = outerW.intersect(pw(rsq(T, 0, 0, h + P.BEZEL.COLLAR, rc + P.BEZEL.COLLAR, -1, WZB.rim)));
  const recess = rsq(T, 0, 0, h + 0.25, rc + 0.25, -20, WZB.cut);
  const lip = P.WIN.SIZE / 2 - 3;
  const opening = T.box([-lip, -lip, WZB.cut - 0.01], [lip, lip, WZB.rim + 2]);
  const inserts = [], bolts = [], heads = [];
  for (const sx of [-1, 1]) for (const sy of [-1, 1]) {
    const x = sx * P.BEZEL.BOLT, y = sy * P.BEZEL.BOLT;
    inserts.push(T.cyl(P.FLANGE.INSERT_D / 2, WZB.cut - 0.01, WZB.rim - 0.6, 16, x, y));
    bolts.push(T.cyl(P.FLANGE.CLEAR_D / 2, -1, WZB.cut + 1, 16, x, y));
    heads.push(T.cyl(P.FLANGE.HEAD_D / 2, -1, 2.4, 24, x, y));
  }
  const pocket = new T.CS([chamferSquare(P.WIN.SIZE / 2 + P.WIN.POCKET_CLR, P.WIN.CHAMFER)]).extrude(WZB.cut - WZB.outer + 0.2).translate([0, 0, WZB.outer - 0.1]);
  const aperture = T.cyl(P.WIN.APERTURE_D / 2, -2, WZB.outer + 0.5, 128);
  const cone = T.M.cylinder(2.0, P.WIN.APERTURE_D / 2 + 2.2, P.WIN.APERTURE_D / 2 + 0.2, 128).translate([0, 0, -0.01]);
  const plate = rsq(T, 0, 0, h, rc, WZB.front, WZB.cut).subtract(T.union([pocket, aperture, cone, ...bolts, ...heads]));
  return { add: collar, sub: pw(T.union([recess, opening, ...inserts])), plate: pw(plate) };
}

// lens access hatch on the -x side wall, over the C1 lens thumbscrews (flush cover)
export function hatchFeatures(T, c1L) {
  const { y, z0, z1 } = c1L; const hy = P.HATCH.HALF_Y; const hw = B.W / 2;
  const opening = T.box([-hw - 5, y - hy, z0], [-hw + P.WALL + 6, y + hy, z1]);
  const recess = T.box([-hw - 5, y - hy - 9, z0 - 9], [-hw + 2.5, y + hy + 9, z1 + 9]);     // 2.5 deep seat for the cover
  const pad = T.box([-hw + 1, y - hy - 9, z0 - 9], [-hw + 8, y + hy + 9, z1 + 9]);
  const pts = [[y - hy - 4.5, z0 - 4.5], [y + hy + 4.5, z0 - 4.5], [y - hy - 4.5, z1 + 4.5], [y + hy + 4.5, z1 + 4.5]];
  const xcyl = (r, x0, x1, yy, zz) => T.M.cylinder(x1 - x0, r, r, 16).rotate([0, 90, 0]).translate([x0, yy, zz]);
  const inserts = pts.map(([yy, zz]) => xcyl(P.FLANGE.INSERT_D / 2, -hw + 2.4, -hw + 8.5, yy, zz));
  const coverHoles = pts.map(([yy, zz]) => xcyl(P.FLANGE.CLEAR_D / 2, -hw - 5, -hw + 5, yy, zz));
  const coverHeads = pts.map(([yy, zz]) => xcyl(3.1, -hw - 5, -hw + 1.0, yy, zz));
  const cover = T.box([-hw + 0.25, y - hy - 8.75, z0 - 8.75], [-hw + 2.5, y + hy + 8.75, z1 + 8.75])
    .add(T.box([-hw + 2.4, y - hy + 0.3, z0 + 0.3], [-hw + 4.4, y + hy - 0.3, z1 - 0.3]))
    .subtract(T.union([...coverHoles, ...coverHeads]));
  return { pad, sub: T.union([opening, recess, ...inserts]), cover };
}

// controller frame (world): board x (bx, 0..100) runs backwards along the box z, board y (by, 0..70)
// runs toward -x; component side up. Pico USB (bx = 92) faces the rear wall.
export function controllerFrame(BX) {
  const yb = B.Y0 + P.FLOOR_T + P.CTRL.STANDOFF;
  const o = V.toWorld(BX.F, [P.CTRL_LOCAL.X0, yb, P.CTRL_LOCAL.Z1 - P.CTRL.W]);
  return V.frame(o, BX.F.ez, [0, 1, 0], V.mul(BX.F.ex, -1));
}
export function controllerSolid(T, CF) {
  const C = P.CTRL;
  const board = T.box([0, 0, 0], [C.W, 1.6, C.H]);
  const pico = T.box([39.5, 1.6, 15.4 - 10.5], [90.5, 1.6 + 10.5, 15.4 + 10.5]);
  const usb = T.box([88, 10, 15.4 - 4], [92.5, 13, 15.4 + 4]);
  const jst = T.box([5, 1.6, 58], [92, 1.6 + 9, 70]);
  const xt30 = T.box([3, 1.6, 27], [14, 1.6 + 8, 39]);
  return T.place(T.union([board, pico, usb, jst, xt30]), CF);
}

// rear panel: USB3 exits (C1 lower body, C2 upper body), XT30 panel mount, Pico USB, vents
export function rearFeatures(T, BX, mods, CF) {
  const zr = B.DEPTH; const subs = [];
  const thru = (x, y, w, h) => subs.push(T.CS.square([w, h], true).offset(0).extrude(14).translate([x, y, zr - 10]));
  const loc = p => V.toLocal(BX.F, p);
  const u1 = loc(mods.cams[0].usbExit);
  thru(u1[0], u1[1], 22, 14);
  const u2 = loc(mods.cams[1].usbExit);
  thru(u2[0], Math.min(u2[1], P.SPLIT.Y_MID + 90), 22, 14);
  // XT30 panel mount (15.5 x 8.5 body, 2x M2.5 at 22 mm) and Pico micro-USB
  const xt = [-62, 33];
  thru(xt[0], xt[1], 15.5, 8.5);
  for (const dx of [-11, 11]) subs.push(T.cyl(1.4, zr - 10, zr + 4, 16, xt[0] + dx, xt[1]));
  const pu = loc(V.toWorld(CF, [95, 12, 15.4]));
  if (process.env.DEBUG_REAR) console.log('rear locals u1', u1.map(Math.round), 'u2', u2.map(Math.round), 'pico', pu.map(Math.round));
  thru(pu[0], pu[1], 13, 9);
  // vent slots: lower rear (controller) and upper rear (C2 camera)
  for (let k = 0; k < 6; k++) thru(22 + 9 * k, 45, 4, 40);
  for (let k = 0; k < 6; k++) thru(22 + 9 * k, 205, 4, 40);
  return T.union(subs);
}

// floor: feet bosses with M6 inserts (from below), controller standoffs with M3 inserts
export function floorFeatures(T, BX, CF) {
  const add = [], sub = []; const y0 = B.Y0;
  for (const [x, z] of P.FOOT.LOCAL) {
    add.push(T.M.cylinder(P.FOOT.BOSS_H + P.FLOOR_T, P.FOOT.BOSS_D / 2, P.FOOT.BOSS_D / 2, 40).rotate([-90, 0, 0]).translate([x, y0, z]));
    sub.push(T.M.cylinder(P.FOOT.INSERT_L + 1, P.FOOT.INSERT_D / 2, P.FOOT.INSERT_D / 2, 32).rotate([-90, 0, 0]).translate([x, y0 - 1, z]));
    // shallow ring groove around the foot (the rubber pad seats in it, also reads as a detail)
  }
  for (const [hx, hy] of P.CTRL.HOLES) {
    const p = V.toLocal(BX.F, V.toWorld(CF, [hx, 0, hy]));
    add.push(T.M.cylinder(p[1] - y0 - 0.5, 3.6, 3.6, 24).rotate([-90, 0, 0]).translate([p[0], y0 + 0.5, p[2]]));
    sub.push(T.M.cylinder(6, P.FLANGE.INSERT_D / 2, P.FLANGE.INSERT_D / 2, 16).rotate([-90, 0, 0]).translate([p[0], p[1] - 5.5, p[2]]));
  }
  return { add: T.union(add), sub: T.union(sub) };
}

// lid top: bubble-level pocket, V-groove parallel to the target line + notch pointing at the ball,
// vent slots, lid screw sleeves
export function lidFeatures(T, BX) {
  const add = [], sub = []; const yt = B.Y1;
  const [bx, bz] = P.BUBBLE.LOCAL;
  add.push(T.M.cylinder(P.BUBBLE.DEPTH + 3, P.BUBBLE.D / 2 + 3.5, P.BUBBLE.D / 2 + 3.5, 40).rotate([-90, 0, 0]).translate([bx, yt - P.BUBBLE.DEPTH - 3, bz]));
  sub.push(T.M.cylinder(P.BUBBLE.DEPTH + 1, P.BUBBLE.D / 2, P.BUBBLE.D / 2, 40).rotate([-90, 0, 0]).translate([bx, yt - P.BUBBLE.DEPTH, bz]));
  // target-line groove: world X direction expressed in box-local xz
  const dX = V.dirToLocal(BX.F, [1, 0, 0]); const ref = P.SIGHT.REF_LOCAL;
  const groove = (a, b) => { const d = V.sub(b, a); const L = V.len(d); const ang = V.deg(Math.atan2(d[0], d[2]));
    return T.box([-1.0, -1.0, 0], [1.0, 1.0, L]).rotate([0, 0, 45]).rotate([0, ang, 0]).translate(a); };
  const a = [ref[0] - dX[0] * P.SIGHT.HALF_L, yt, ref[1] - dX[2] * P.SIGHT.HALF_L], b = [ref[0] + dX[0] * P.SIGHT.HALF_L, yt, ref[1] + dX[2] * P.SIGHT.HALF_L];
  sub.push(groove(a, b));
  const ballL = V.toLocal(BX.F, [0, 0, 0]); const toBall = V.norm([ballL[0] - ref[0], 0, ballL[2] - ref[1]]);
  const r0 = [ref[0], yt, ref[1]];
  sub.push(groove(r0, V.add(r0, V.mul(toBall, P.SIGHT.NOTCH_L))));
  // small conical dimple at the reference point (the point the 'distance to ball' is measured from)
  sub.push(T.M.cylinder(1.6, 0.01, 2.2, 24).rotate([-90, 0, 0]).translate([ref[0], yt - 1.6, ref[1]]));
  // vent slots in the lid top, over the C2 camera
  for (let k = 0; k < 7; k++) sub.push(T.box([8 + 8 * k, yt - 10, 96], [11 + 8 * k, yt + 1, 128]));
  return { add: T.union(add), sub: T.union(sub), refLocal: r0, toBallLocal: toBall, targetDirLocal: dX };
}

// bench anchors: boss from the plate's outer face to the shell skin, M4 from outside into the plate
export function benchAnchors(T, bench, outer) {
  const add = [], sub = [], pts = [];
  const BF = bench.BF; const out = V.mul(BF.ez, -1);
  for (const a of bench.anchors) {
    const p = V.toWorld(BF, [a.p[0], a.p[1], bench.zPlate]);
    const hits = outer.rayCast(p, V.add(p, V.mul(out, 200)));
    const d = hits.length ? hits[0].distance * 200 : 200;
    const F = V.frameZ(p, out);
    add.push(T.place(T.cyl(7, 0, d + 0.5, 32), F).intersect(outer));
    // M4 x 16 from outside: head seats 10 mm from the plate face, reached through a D8.8 tunnel with a long hex key
    sub.push(T.place(T.cyl(2.25, -1, d + 5, 16), F), T.place(T.cyl(4.4, 10, d + 5, 24), F));
    pts.push({ ...a, world: p, wallDepth: d });
  }
  return { add: T.union(add), sub: T.union(sub), pts };
}
