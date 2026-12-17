// Bought components (lens + filter, camera, LED ring) - same models as v1 - and the small printed parts
// that hold them: the cradle (camera + ring on the aluminium plate) and the baffle/window clamp.
import * as V from './vec.mjs';
import * as P from '../params.mjs';

export function makeTools(wasm) {
  const { Manifold: M, CrossSection: CS } = wasm;
  const T = { M, CS };
  T.box = (mn, mx) => M.cube([mx[0] - mn[0], mx[1] - mn[1], mx[2] - mn[2]]).translate(mn);
  T.cyl = (r, z0, z1, seg = 48, x = 0, y = 0) => M.cylinder(z1 - z0, r, r, seg).translate([x, y, z0]);
  T.cone = (r0, r1, z0, z1, seg = 48, x = 0, y = 0) => M.cylinder(z1 - z0, r0, r1, seg).translate([x, y, z0]);
  T.tube = (ri, ro, z0, z1, seg = 64) => T.cyl(ro, z0, z1, seg).subtract(T.cyl(ri, z0 - 1, z1 + 1, seg));
  T.place = (m, F) => m.transform(V.mat4(F));
  T.rod = (a, b, r, seg = 24) => T.place(T.cyl(r, 0, V.len(V.sub(b, a)), seg), V.frameZ(a, V.sub(b, a)));
  T.hullPts = pts => M.hull(pts);
  T.union = arr => M.union(arr.filter(Boolean));
  // rounded rectangle prism: x/y half sizes, corner radius, z range
  T.rrect = (hx, hy, r, z0, z1, seg = 12) => { const pts = []; r = Math.min(r, hx - 0.01, hy - 0.01);
    for (const [cx, cy, a0] of [[hx - r, hy - r, 0], [-hx + r, hy - r, 90], [-hx + r, -hy + r, 180], [hx - r, -hy + r, 270]])
      for (let i = 0; i <= seg; i++) { const a = V.rad(a0 + 90 * i / seg); pts.push([cx + r * Math.cos(a), cy + r * Math.sin(a)]); }
    return new CS([pts]).extrude(z1 - z0).translate([0, 0, z0]); };
  return T;
}

export const ringDir = (th) => { const t = V.rad(th); return [-Math.sin(t), Math.cos(t)]; };

// z levels along the optical axis (R / K frames: z backwards from the lens front)
export const RING_Z = { front: P.LENS_PROUD + P.RING.OPTIC_H, back: P.LENS_PROUD + P.RING.OPTIC_H + P.RING.T };
export const CAMZ = (() => { const seat0 = P.LENS.L; const body0 = seat0 + P.CAM.SEAT_L; const body1 = body0 + P.CAM.BODY_L;
  const rear1 = seat0 + P.CAM.TOTAL_L; return { seat0, body0, body1, rear1, clear1: rear1 + P.CAM.REAR_CLEAR, mid: (body0 + body1) / 2 }; })();
export const CR = { Z0: RING_Z.back + P.CRADLE.STANDOFF }; CR.Z1 = CR.Z0 + P.CRADLE.T;
// W frame (box-aligned, origin = lens front) z levels: outer face, front wall inner face, window, spider
export const WZ = (() => { const face = -P.W_LENS; const wallIn = face + P.FRONT_WALL; const winBack = wallIn + P.WIN.T;
  const blk = wallIn + P.BLOCK.T; return { face, wallIn, winBack, blk, flange1: blk + P.SPIDER.T }; })();

export function lensLocal(T) {
  const L = P.LENS;
  const body = T.cyl(L.D / 2, 0.6, L.L).add(T.cyl(L.D / 2 - 1.5, 0, 0.6));
  const thread = T.cyl(L.THREAD_D / 2, L.L, L.L + L.THREAD_L);
  const filter = T.cyl(P.FILTER.D / 2, -P.FILTER.L, 0.01);
  const glass = T.cyl(L.GLASS_D / 2 - 1, -P.FILTER.L - 0.05, -P.FILTER.L + 0.6);
  const screws = [];
  L.THUMB_FROM_REAR.forEach((d, i) => {
    const z = L.L - d; const [dx, dy] = ringDir(L.THUMB_ANG[i]);
    const a = [dx * L.D / 2, dy * L.D / 2, z], b = [dx * (L.D / 2 + L.THUMB_PROTRUDE - 2.5), dy * (L.D / 2 + L.THUMB_PROTRUDE - 2.5), z];
    const c = [dx * (L.D / 2 + L.THUMB_PROTRUDE), dy * (L.D / 2 + L.THUMB_PROTRUDE), z];
    screws.push(T.rod(a, b, 1.0, 12), T.rod(b, c, L.THUMB_HEAD_D / 2, 16));
  });
  const sweep = T.union(L.THUMB_FROM_REAR.map(d => T.cyl(L.D / 2 + L.THUMB_PROTRUDE, L.L - d - L.THUMB_HEAD_D / 2, L.L - d + L.THUMB_HEAD_D / 2, 64)));
  return { body: body.add(thread), filter, glass, screws: T.union(screws), sweep };
}

export function cameraLocal(T) {
  const C = P.CAM, z = CAMZ, h = C.W / 2;
  const seat = T.cyl(C.SEAT_D / 2, z.seat0, z.body0);
  const body = T.box([-h, -h, z.body0], [h, h, z.body1]);
  const gpio = T.cyl(5, z.body1, z.rear1, 24, -7, 7);
  const usbSock = T.box([-3, -12, z.body1], [9, -1, z.rear1]);
  const usbPlug = T.box([-5, -13.5, z.rear1], [11, 0.5, z.rear1 + 28]);
  const gpioPlug = T.cyl(6, z.rear1, z.rear1 + 30, 24, -7, 7);
  const clear = T.box([-h, -h, z.rear1], [h, h, z.clear1]);
  return { body: seat.add(body).add(gpio).add(usbSock), plugs: usbPlug.add(gpioPlug), clear };
}

export function ringLocal(T) {
  const R = P.RING, z0 = RING_Z.front, z1 = RING_Z.back;
  const board = T.tube(R.R_HOLE, R.R_OUT, z0, z1, 96);
  const holes = R.HOLE_ANG.map(a => { const [x, y] = ringDir(a); return T.cyl(1.6, z0 - 1, z1 + 1, 16, x * R.HOLE_R, y * R.HOLE_R); });
  const optics = T.union(R.LED_ANG.map(a => { const [x, y] = ringDir(a); return T.cyl(R.OPTIC_D / 2, z0 - R.OPTIC_H, z0, 32, x * R.R_LED, y * R.R_LED); }));
  const caps = T.union(R.CAP_R.map(r => { const [x, y] = ringDir(R.CAP_ANG); return T.cyl(5, z0 - R.CAP_H, z0, 24, x * r, y * r)
    .add(T.box([x * r - 5, y * r - 5, z0 - 1.5], [x * r + 5, y * r + 5, z0])); }));
  const [jx, jy] = ringDir(R.J1_ANG); const ang = Math.atan2(jy, jx) * 180 / Math.PI;
  // J1 (JST-XH, LED side, as in v1) + mating plug pointing radially outwards
  const j1 = T.box([-R.J1_SIZE[1] / 2, -R.J1_SIZE[0] / 2, z0 - R.J1_SIZE[2]], [R.J1_SIZE[1] / 2, R.J1_SIZE[0] / 2, z0])
    .add(T.box([R.J1_SIZE[1] / 2, -7.5, z0 - 6.5], [R.J1_SIZE[1] / 2 + 14, 7.5, z0 - 0.5]))
    .rotate([0, 0, ang]).translate([jx * R.J1_R, jy * R.J1_R, 0]);
  return { board: board.subtract(T.union(holes)), optics, caps, j1 };
}

// ---------------------------------------------------------------- cradle
// One printed part per camera: ring annulus (3 standoffs with M3 inserts for the LED board) + camera
// saddle (4x M3 into the camera's 20x20 bottom holes, reached from below through channels) + a web
// down to a flat pad on the plate (4x M3 inserts, screws from below through the plate).
export function cradle(T, c, plateTop) {
  const R = P.RING, Cd = P.CRADLE, h = P.CAM.W / 2;
  const { R: FR, K: FK } = c.F;
  const parts = [];
  parts.push(T.place(T.tube(Cd.R_IN, Cd.R_OUT, CR.Z0, CR.Z1, 96), FR));
  const ins = [];
  for (const a of R.HOLE_ANG) { const [x, y] = ringDir(a);
    parts.push(T.place(T.cyl(4.2, RING_Z.back, CR.Z0 + 0.01, 24, x * R.HOLE_R, y * R.HOLE_R), FR));
    ins.push(T.place(T.cyl(Cd.INSERT_D / 2, RING_Z.back - 1, RING_Z.back + Cd.INSERT_L, 16, x * R.HOLE_R, y * R.HOLE_R), FR)); }
  const zs0 = CAMZ.body0 + 1, zs1 = CAMZ.body1 - 1, yb = -h - Cd.SADDLE_T;
  parts.push(T.place(T.box([-h - 1, yb, zs0], [h + 1, -h, zs1]), FK));
  // web: hull of the lower annulus arc, the saddle underside and their projections onto the plate
  const pts = [];
  const down = p => [p[0], plateTop - 1, p[2]];
  for (let a = 140; a <= 220; a += 10) { const [x, y] = ringDir(a); for (const z of [CR.Z0, CR.Z1]) { const p = V.toWorld(FR, [x * Cd.R_OUT, y * Cd.R_OUT, z]); pts.push(p, down(p)); } }
  for (const x of [-h - 1, h + 1]) for (const z of [zs0, zs1 + 16]) { const p = V.toWorld(FK, [x, yb, Math.min(z, zs1)]); const q = V.toWorld(FK, [x * 1.4, yb, z]); pts.push(p, down(q)); }
  parts.push(T.hullPts(pts));
  let solid = T.union(parts);
  // keep-outs: lens + thumbscrew sweep (+1.5), camera body, plugs zone, ring board + optics (+1)
  solid = solid.subtract(T.place(T.cyl(P.LENS.D / 2 + P.LENS.THUMB_PROTRUDE + 1.5, -10, CAMZ.seat0 + 0.5, 96), FR));
  solid = solid.subtract(T.place(T.cyl(P.LENS.D / 2 + 1, -10, CAMZ.body0, 64), FK));
  solid = solid.subtract(T.place(T.box([-h - 0.3, -h - 0.3, CAMZ.body0 - 0.5], [h + 0.3, h + 0.3, CAMZ.clear1]), FK));
  solid = solid.subtract(T.place(T.cyl(R.R_OUT + 1.5, -20, RING_Z.back + 0.3, 96), FR).subtract(T.union(R.HOLE_ANG.map(a => { const [x, y] = ringDir(a); return T.place(T.cyl(4.2, -20, 40, 24, x * R.HOLE_R, y * R.HOLE_R), FR); }))));
  solid = solid.intersect(T.box([-3000, plateTop, -3000], [3000, 3000, 3000]));
  // camera screws: M3 clearance through the saddle, 7 mm channel from below up to the saddle
  const camScrews = [];
  for (const dx of [-P.CAM.HOLE_PITCH / 2, P.CAM.HOLE_PITCH / 2]) for (const dz of [-P.CAM.HOLE_PITCH / 2, P.CAM.HOLE_PITCH / 2]) {
    const top = V.toWorld(FK, [dx, -h, CAMZ.mid + dz]); const dn = V.mul(FK.ey, -1);
    const mid = V.add(top, V.mul(dn, Cd.SADDLE_T)); const bot = V.add(top, V.mul(dn, 200));
    solid = solid.subtract(T.rod(V.add(top, V.mul(dn, -1)), mid, 1.7, 16)).subtract(T.rod(mid, bot, 3.5, 20));
    camScrews.push({ top, dir: dn });
  }
  // pad screws (M3 inserts from the bottom): two at the front (under the annulus), two at the rear
  const hz = V.norm([-c.f[0], 0, -c.f[2]]), hx = V.norm(V.cross([0, 1, 0], hz));   // backwards, sideways (horizontal)
  const base = [c.pos[0], plateTop, c.pos[2]];
  const padPts = [[-17, CR.Z1 + 5], [17, CR.Z1 + 5], [-15, CAMZ.body1 + 10], [15, CAMZ.body1 + 10]].map(([s, a]) => V.add(base, V.add(V.mul(hx, s), V.mul(hz, a * Math.cos(Math.asin(c.f[1]))))));
  for (const p of padPts) solid = solid.subtract(T.place(T.cyl(Cd.INSERT_D / 2, -1, Cd.INSERT_L, 16), V.frame(p, [1, 0, 0], [0, 0, -1], [0, 1, 0])));
  return { solid: solid.subtract(T.union(ins)), camScrews, padPts };
}

// ---------------------------------------------------------------- baffle + window clamp (W frame)
// Square press ring (inside the window pocket) + flange (behind the window block, 4x M3 into inserts)
// + 3 spokes + light tube (R frame) from the window to 0.5 mm in front of the LED board.
export function baffle(T, c) {
  const B = P.BAFFLE, S = P.SPIDER, s = P.WIN.SIZE / 2 - 0.2, [cx, cy] = c.winC;
  const pw = m => T.place(m.translate([cx, cy, 0]), c.F.W);
  const press = T.box([-s, -s, WZ.winBack], [s, s, WZ.blk]).subtract(T.box([-s + 3.5, -s + 3.5, WZ.winBack - 1], [s - 3.5, s - 3.5, WZ.blk + 1]));
  const [fx, fy] = S.FLANGE_HALF;
  let flange = T.rrect(fx, fy, 6, WZ.blk, WZ.flange1).subtract(T.rrect(s - 3.5, s - 3.5, 3, WZ.blk - 1, WZ.flange1 + 1));
  for (const [x, y] of S.SCREWS) flange = flange.subtract(T.cyl(1.7, WZ.blk - 1, WZ.flange1 + 1, 16, x, y));
  const r0 = B.ID / 2 + B.WALL / 2;
  const spokes = B.SPOKE_ANG.map(a => { const [x, y] = ringDir(a); const ang = Math.atan2(y, x) * 180 / Math.PI;
    return T.box([r0, -B.SPOKE_W / 2, WZ.blk], [s - 1, B.SPOKE_W / 2, WZ.flange1]).rotate([0, 0, ang]); });
  // light tube: straight around the filter, flared (FLARE deg half-angle) in front of it up to the window
  const zf = -P.FILTER.L - 1, tf = Math.tan(V.rad(B.FLARE)), ri = B.ID / 2, ro = ri + B.WALL, L = 40;
  const bore = T.place(T.cyl(ri, zf - 0.01, 80, 64).add(T.cone(ri + L * tf, ri, zf - L, zf, 64)), c.F.R);
  const tubeOut = T.place(T.cyl(ro, zf, RING_Z.front - B.GAP_TO_RING, 64).add(T.cone(ro + L * tf + 0.3, ro + 0.3, zf - L, zf, 64)), c.F.R);
  const frame = pw(T.union([press, flange, ...spokes])).subtract(bore);
  const tube = tubeOut.subtract(bore)
    .intersect(T.place(T.box([-200, -200, WZ.winBack], [200, 200, 200]), c.F.W));
  return T.union([frame, tube]);
}
