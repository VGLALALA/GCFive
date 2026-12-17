// Printed shell: union of sphere-swept convex hulls (C1 module+base, C2 head, bench neck),
// hollowed with an exact inward offset, then features, then split into printable parts.
import * as V from './vec.mjs';
import * as P from '../params.mjs';
import { WZ, CAMZ, CARRIER, ringDir } from './parts.mjs';

// world-space point clouds that define the hull "skeletons" (the outer skin lies ROUND mm outside them)
export function skeletons(T, mods, bench) {
  const r = P.ROUND, H = P.MODULE_HALF - r;
  const cams = mods.cams;
  const bbPts = (m, grow = 0) => { const b = m.boundingBox(); const o = [];
    for (const x of [b.min[0] - grow, b.max[0] + grow]) for (const y of [b.min[1] - grow, b.max[1] + grow]) for (const z of [b.min[2] - grow, b.max[2] + grow]) o.push([x, y, z]); return o; };
  const modulePts = (c, fullRear) => {
    const pts = [];
    for (const x of [-H, H]) for (const y of [-H, H]) pts.push(V.toWorld(c.F.W, [x, y, WZ.front + r]));
    for (const x of [-H, H]) for (const y of [-H, H]) pts.push(V.toWorld(c.F.R, [x, y, CARRIER.FOOT_Z1 + 4]));
    const rh = fullRear ? H : 24;
    for (const x of [-rh, rh]) for (const y of [-rh, rh]) pts.push(V.toWorld(fullRear ? c.F.R : c.F.K, [x, y, P.MODULE_REAR - r]));
    return pts;
  };
  const m1 = modulePts(cams[0], true);
  const m2 = modulePts(cams[1], false).concat(bbPts(cams[1].bracket, -r + 3)).concat(bbPts(cams[1].plugs, -r + 3));
  // neck: all bench plate outline vertices, on both faces, plus a cable duct on the inner side of the spine
  const neck = [];
  const BF = bench.BF;
  for (const k of ['cam1', 'cam2', 'spine']) {
    const z0 = k === 'spine' ? bench.zSpine : bench.zCam, z1 = z0 + P.PLATE_T;
    for (const poly of bench.plates2D[k].toPolygons()) for (const p of poly) {
      neck.push(V.toWorld(BF, [p[0], p[1], z0]), V.toWorld(BF, [p[0], p[1], z1]));
      if (k === 'spine') neck.push(V.toWorld(BF, [p[0], p[1], -P.BENCH_OFFSET + 14]));
    }
  }
  // base platform: feet pads + C1 module footprint, between floor and platform top
  const y0 = P.FLOOR_Y + r, y1 = P.PLATFORM_Y - r;
  const base = [];
  const pad = (f, ytop, out) => { for (let k = 0; k < 8; k++) { const t = 2 * Math.PI * k / 8; const rr = P.FOOT.BOSS_D / 2 + P.WALL + 3 - r;
    for (const y of [y0, ytop]) out.push([f[0] + rr * Math.cos(t), y, f[1] + rr * Math.sin(t)]); } };
  pad(P.FEET[1], y1, base); pad(P.FEET[2], y1, base);
  // low arm: front foot (under the C2 head) -> rear-right foot, carries bubble level + sight groove
  const arm = []; const ya = P.ARM_Y - r;
  pad(P.FEET[0], ya, arm); pad(P.FEET[2], ya, arm);
  for (const p of P.BASE_EXTRA) for (const y of [y0, ya]) arm.push([p[0], y, p[1]]);
  // C1 module skeleton clipped to floor level too (so the module stands on the floor)
  for (const p of m1) base.push([p[0], y0, p[2]], [p[0], y1, p[2]]);
  return { m1, m2, neck, base, arm };
}

// The neck and base hulls must not reach in front of a module's window-clamp plane inside the
// module's footprint (otherwise the bezel could not be removed and parts would sit in front of the
// window). They are clipped there; the inner hull is clipped by a box grown by WALL so the clipped
// face gets a closed wall.
export function buildShellSolids(T, sk, mods) {
  const r = P.ROUND, t = P.WALL, H = P.MODULE_HALF + 1;
  const excl = g => T.union(mods.cams.map(c => T.place(T.box([-H - g, -H - g, WZ.front - 80], [H + g, H + g, WZ.cut + g]), c.F.W)));
  const E = excl(0), Eg = excl(t);
  const hullsOuter = [T.swept(sk.m1, r), T.swept(sk.m2, r), T.swept(sk.neck, r).subtract(E), T.swept(sk.base, r).subtract(E), T.swept(sk.arm, r).subtract(E)];
  const hullsInner = [T.swept(sk.m1, r - t), T.swept(sk.m2, r - t), T.swept(sk.neck, r - t).subtract(Eg), T.swept(sk.base, r - t).subtract(Eg), T.swept(sk.arm, r - t).subtract(Eg)];
  const outer = T.union(hullsOuter), inner = T.union(hullsInner);
  return { outer, inner, hullsOuter };
}
