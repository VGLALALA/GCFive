// Geometry of the bought / existing components (lens, camera, LED ring, PCB, plates)
// and the small printed parts that hold them (ring carrier, camera bracket, baffle).
// Everything is built in a local frame and placed with V.mat4(frame).
import * as V from './vec.mjs';
import * as P from '../params.mjs';

export function makeTools(wasm) {
  const { Manifold: M, CrossSection: CS } = wasm;
  const T = {};
  T.M = M; T.CS = CS;
  T.box = (mn, mx) => M.cube([mx[0] - mn[0], mx[1] - mn[1], mx[2] - mn[2]]).translate(mn);
  // cylinder along local z from z0 to z1 (optionally offset in xy)
  T.cyl = (r, z0, z1, seg = 48, x = 0, y = 0) => M.cylinder(z1 - z0, r, r, seg).translate([x, y, z0]);
  T.tube = (ri, ro, z0, z1, seg = 64) => T.cyl(ro, z0, z1, seg).subtract(T.cyl(ri, z0 - 1, z1 + 1, seg));
  T.place = (m, F) => m.transform(V.mat4(F));
  // cylinder between two world points
  T.rod = (a, b, r, seg = 24) => T.place(T.cyl(r, 0, V.len(V.sub(b, a)), seg), V.frameZ(a, V.sub(b, a)));
  // sphere-swept convex hull: hull(points) (+) ball(r) -- inward offset is exact by shrinking r
  const SPH = (() => { const pts = []; const nl = 5, nm = 12;
    for (let i = 0; i <= nl; i++) { const th = Math.PI * i / nl; const n = (i === 0 || i === nl) ? 1 : nm;
      for (let j = 0; j < n; j++) { const ph = 2 * Math.PI * (j + (i % 2) * 0.5) / nm; pts.push([Math.sin(th) * Math.cos(ph), Math.cos(th), Math.sin(th) * Math.sin(ph)]); } }
    return pts; })();
  T.swept = (points, r) => { const all = []; for (const p of points) for (const s of SPH) all.push([p[0] + s[0] * r, p[1] + s[1] * r, p[2] + s[2] * r]); return M.hull(all); };
  T.hullPts = pts => M.hull(pts);
  T.union = arr => M.union(arr.filter(Boolean));
  return T;
}

// ring-board angle (deg, clockwise from board top, seen from the LED side) -> local xy (x right, y up
// as seen from BEHIND the camera; the LED side faces forward = -z)
export const ringDir = (th) => { const t = V.rad(th); return [-Math.sin(t), Math.cos(t)]; };

// ---- frames ----------------------------------------------------------------------------
// R = ring frame (un-rolled), K = camera frame (rolled), W = window frame (tilted about x).
// All: origin = lens front centre, z = backwards along the optical axis, x right, y up.
export function cameraFrames(pos, roll, clock = 0) {
  const f = V.norm(V.sub(P.AIM, pos));
  const r0 = V.norm(V.cross(f, [0, 1, 0])); const u0 = V.cross(r0, f);
  const rot = (a) => { const t = V.rad(a); return [V.add(V.mul(r0, Math.cos(t)), V.mul(u0, Math.sin(t))), V.sub(V.mul(u0, Math.cos(t)), V.mul(r0, Math.sin(t)))]; };
  const [kx, ky] = rot(roll); const [rx, ry] = rot(clock);
  const R = V.frame(pos, rx, ry, V.mul(f, -1));
  const K = V.frame(pos, kx, ky, V.mul(f, -1));
  const tau = V.rad(P.WIN.TILT);
  // window frame expressed in R: z' = (0, sin, cos), y' = (0, cos, -sin)
  const Wl = V.frame([0, 0, 0], [1, 0, 0], [0, Math.cos(tau), -Math.sin(tau)], [0, Math.sin(tau), Math.cos(tau)]);
  const W = V.compose(V.frame(pos, r0, u0, V.mul(f, -1)), Wl);   // tilt about the un-clocked horizontal axis
  return { f, R, K, W };
}

// window-frame z levels (W frame, +z backwards)
export const WZ = (() => {
  const inner = -P.WIN.GAP; const outer = inner - P.WIN.T; const front = outer - P.WIN.FRONT_WALL;
  const cut = inner + P.WIN.SPIDER_T;      // bezel / body split plane = back of the spider frame
  return { front, outer, inner, cut, rim: cut + 6 };
})();
export const RING_Z = { front: P.LENS_PROUD + P.RING.OPTIC_H, back: P.LENS_PROUD + P.RING.OPTIC_H + P.RING.T };
export const CARRIER = { STANDOFF: 6, T: 5, R_IN: 30, R_OUT: 52, FOOT_Z1: 46, FOOT_HALF: 22, FOOT_T: 6 };
CARRIER.Z0 = RING_Z.back + CARRIER.STANDOFF; CARRIER.Z1 = CARRIER.Z0 + CARRIER.T;
export const CAMZ = (() => { const seat0 = P.LENS.L + P.LENS.FILTER_L; const body0 = seat0 + P.CAM.SEAT_L; const body1 = body0 + P.CAM.BODY_L;
  const rear1 = seat0 + P.CAM.TOTAL_L; return { seat0, body0, body1, rear1, clear1: rear1 + P.CAM.REAR_CLEAR, mid: (body0 + body1) / 2 }; })();

// ---- component solids (local frames) -----------------------------------------------------
export function lensLocal(T) {
  const L = P.LENS;
  const F = L.FILTER_L;
  const body = T.cyl(L.D / 2, F, F + L.L).add(T.cyl(L.FILTER_D / 2 - 0.6, 0.6, F + 0.01)).add(T.cyl(L.FILTER_D / 2 - 1.6, 0, 0.6));
  const thread = T.cyl(L.THREAD_D / 2, F + L.L, F + L.L + L.THREAD_L);
  const glass = T.cyl(L.GLASS_D / 2, -0.05, 0.7);
  const screws = [];
  L.THUMB_FROM_REAR.forEach((d, i) => {
    const z = F + L.L - d; const [dx, dy] = ringDir(L.THUMB_ANG[i]);
    const a = [dx * L.D / 2, dy * L.D / 2, z], b = [dx * (L.D / 2 + L.THUMB_PROTRUDE - 2.5), dy * (L.D / 2 + L.THUMB_PROTRUDE - 2.5), z];
    const c = [dx * (L.D / 2 + L.THUMB_PROTRUDE), dy * (L.D / 2 + L.THUMB_PROTRUDE), z];
    screws.push(T.rod(a, b, 1.0, 12), T.rod(b, c, L.THUMB_HEAD_D / 2, 16));
  });
  // swept envelope of the thumbscrews (rings rotate): annuli
  const sweep = T.union(L.THUMB_FROM_REAR.map(d => T.cyl(L.D / 2 + L.THUMB_PROTRUDE, F + L.L - d - L.THUMB_HEAD_D / 2, F + L.L - d + L.THUMB_HEAD_D / 2, 64)));
  return { body: body.add(thread), glass, screws: T.union(screws), sweep };
}

export function cameraLocal(T) {
  const C = P.CAM, z = CAMZ, h = C.W / 2;
  const seat = T.cyl(C.SEAT_D / 2, z.seat0, z.body0);
  const body = T.box([-h, -h, z.body0], [h, h, z.body1]);
  // rear: round 6-pin GPIO (top-left seen from behind) + USB3 Type-B socket, then plugs
  const gpio = T.cyl(5, z.body1, z.rear1, 24, -7, 7);
  const usbSock = T.box([-6 + 3, -12, z.body1], [6 + 3, -1, z.rear1]);
  const usbPlug = T.box([-8 + 3, -13.5, z.rear1], [8 + 3, 0.5, z.rear1 + 28]);
  const gpioPlug = T.cyl(6, z.rear1, z.rear1 + 30, 24, -7, 7);
  const clear = T.box([-h, -h, z.rear1], [h, h, z.clear1]);   // keep-free zone for plugs + bend
  return { body: seat.add(body).add(gpio).add(usbSock), plugs: usbPlug, gpioPlug, clear };
}

export function ringLocal(T) {
  const R = P.RING, z0 = RING_Z.front, z1 = RING_Z.back;
  const board = T.tube(R.R_HOLE, R.R_OUT, z0, z1, 96);
  const holes = R.HOLE_ANG.map(a => { const [x, y] = ringDir(a); return T.cyl(1.6, z0 - 1, z1 + 1, 16, x * R.HOLE_R, y * R.HOLE_R); });
  const optics = T.union(R.LED_ANG.map(a => { const [x, y] = ringDir(a); return T.cyl(R.OPTIC_D / 2, z0 - R.OPTIC_H, z0, 32, x * R.R_LED, y * R.R_LED); }));
  const caps = T.union(R.CAP_R.map(r => { const [x, y] = ringDir(R.CAP_ANG); return T.cyl(5, z0 - R.CAP_H, z0, 24, x * r, y * r)
    .add(T.box([x * r - 5, y * r - 5, z0 - 1.5], [x * r + 5, y * r + 5, z0])); }));
  const [jx, jy] = ringDir(R.J1_ANG); const ang = Math.atan2(jy, jx) * 180 / Math.PI;
  const j1 = T.box([-R.J1_SIZE[1] / 2, -R.J1_SIZE[0] / 2, z0 - R.J1_SIZE[2]], [R.J1_SIZE[1] / 2, R.J1_SIZE[0] / 2, z0])
    .rotate([0, 0, ang]).translate([jx * R.J1_R, jy * R.J1_R, 0]);
  const plug = T.box([R.J1_SIZE[1] / 2, -7.5, z0 - 6.5], [R.J1_SIZE[1] / 2 + 14, 7.5, z0 - 0.5])
    .rotate([0, 0, ang]).translate([jx * R.J1_R, jy * R.J1_R, 0]);
  return { board: board.subtract(T.union(holes)), optics, caps, j1, plug };
}

// printed ring carrier: 3 standoffs + annulus + foot onto the camera plate (dir m, local)
export function carrierLocal(T, m) {
  const R = P.RING, C = CARRIER;
  const q = [-m[1], m[0]];
  const parts = [T.tube(C.R_IN, C.R_OUT, C.Z0, C.Z1, 96)];
  const inserts = [];
  for (const a of R.HOLE_ANG) { const [x, y] = ringDir(a);
    parts.push(T.cyl(4.0, RING_Z.back, C.Z0 + 0.01, 24, x * R.HOLE_R, y * R.HOLE_R));
    inserts.push(T.cyl(2.05, RING_Z.back - 1, RING_Z.back + 6, 16, x * R.HOLE_R, y * R.HOLE_R)); }
  const s0 = P.BENCH_OFFSET - C.FOOT_T, s1 = P.BENCH_OFFSET;
  const pt = (s, l, z) => [m[0] * s + q[0] * l, m[1] * s + q[1] * l, z];
  const corners = []; for (const s of [s0, s1]) for (const l of [-C.FOOT_HALF, C.FOOT_HALF]) for (const z of [C.Z0, C.FOOT_Z1]) corners.push(pt(s, l, z));
  parts.push(T.hullPts(corners));
  // web between annulus and foot
  const web = []; for (const s of [s0, s1]) for (const l of [-C.FOOT_HALF, C.FOOT_HALF]) web.push(pt(s, l, C.Z0), pt(s, l, C.Z1 + 8));
  for (const l of [-C.FOOT_HALF, C.FOOT_HALF]) web.push(pt(C.R_IN + 1, l, C.Z0));
  parts.push(T.hullPts(web));
  let solid = T.union(parts);
  const screws = [];
  for (const z of [C.Z1 + 6, C.FOOT_Z1 - 7]) {
    const a = pt(s0 - 10, 0, z), b = pt(s1 + 1, 0, z);
    solid = solid.subtract(T.rod(a, b, 1.7, 16)).subtract(T.rod(pt(s0 - 10, 0, z), pt(s0 + 2.5, 0, z), 3.2, 20));
    screws.push(pt(s1, 0, z));
  }
  solid = solid.subtract(T.union(inserts));
  // never touch the lens thumbscrew sweep
  return { solid: solid.subtract(T.cyl(P.LENS.D / 2 + P.LENS.THUMB_PROTRUDE + 1.0, -5, CAMZ.seat0, 96)), screws };
}

// printed camera bracket: bottom pad (4x M3 slots into the 20x20 pattern) + wedge to the plate (dir m, camera-local)
export function bracketLocal(T, m) {
  const C = P.CAM, h = C.W / 2, zc = CAMZ.mid, half = 16, padT = 6;
  const q = [-m[1], m[0]];
  const bottom = [];
  for (const x of [-h, h]) for (const y of [-h - padT, -h]) for (const z of [zc - half, zc + half]) bottom.push([x, y, z]);
  const l0 = (-h - padT / 2) * q[1];  // plate pad centred on the bottom pad (along q)
  const s0 = P.BENCH_OFFSET - 8, s1 = P.BENCH_OFFSET;
  const pt = (s, l, z) => [m[0] * s + q[0] * l, m[1] * s + q[1] * l, z];
  const plate = []; for (const s of [s0, s1]) for (const l of [l0 - 16, l0 + 16]) for (const z of [zc - half, zc + half]) plate.push(pt(s, l, z));
  let solid = T.hullPts([...bottom, ...plate]);
  solid = solid.subtract(T.box([-h - 0.3, -h - 0.3, CAMZ.seat0 - 5], [h + 0.3, h + 0.3, CAMZ.clear1]));
  // bottom screws: slots +/-SLOT along z, with head channels downwards
  for (const x of [-C.HOLE_PITCH / 2, C.HOLE_PITCH / 2]) for (const dz of [-C.HOLE_PITCH / 2, C.HOLE_PITCH / 2]) {
    const z = zc + dz;
    const slot = (r, y0, y1) => T.hullPts([...circleRing(x, z - C.SLOT, r), ...circleRing(x, z + C.SLOT, r)].flatMap(([a, b]) => [[a, y0, b], [a, y1, b]]));
    solid = solid.subtract(slot(1.7, -h - padT - 1, -h + 0.1)).subtract(slot(3.3, -h - 200, -h - padT + 0.01));
  }
  const screws = [];
  for (const dz of [-9, 9]) {
    const z = zc + dz;
    solid = solid.subtract(T.rod(pt(s0 - 1, l0, z), pt(s1 + 1, l0, z), 1.7, 16)).subtract(T.rod(pt(-60, l0, z), pt(s0 + 3, l0, z), 3.3, 20));
    screws.push(pt(s1, l0, z));
  }
  return { solid, screws };
}
function circleRing(x, z, r, n = 16) { const o = []; for (let i = 0; i < n; i++) { const t = 2 * Math.PI * i / n; o.push([x + r * Math.cos(t), z + r * Math.sin(t)]); } return o; }

// baffle: black spider frame (clamped behind the window) + 3 spokes + light tube to the ring (W frame + R frame)
export function baffleLocalW(T) {
  const B = P.BAFFLE, s = P.WIN.D / 2 - 0.4, z0 = WZ.inner, z1 = WZ.cut;
  let frame = T.tube(s - 4.0, s, z0, z1, 128);
  const spokes = B.SPOKE_ANG.map(a => { const [x, y] = ringDir(a); const ang = Math.atan2(y, x) * 180 / Math.PI;
    return T.box([B.ID / 2 + 0.5, -B.SPOKE_W / 2, z0], [s - 1, B.SPOKE_W / 2, z1]).rotate([0, 0, ang]); });
  return T.union([frame, ...spokes]);
}
