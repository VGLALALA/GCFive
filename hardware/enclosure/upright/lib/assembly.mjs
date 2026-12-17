// Box frame, the two camera modules (windows parallel to the flat box front) and the single-plate
// aluminium optical bench.
import * as V from './vec.mjs';
import * as P from '../params.mjs';
import { cameraFrames, lensLocal, cameraLocal, ringLocal, carrierLocal, bracketLocal, RING_Z, CAMZ } from './parts.mjs';

// window / bezel z levels in the BOX frame (z = 0 is the flat outer front face, +z backwards)
export const WZB = (() => {
  const front = 0, outer = P.WIN.FRONT_WALL, inner = outer + P.WIN.T, cut = inner + P.WIN.SPIDER_T, rim = cut + P.BEZEL.RIM;
  return { front, outer, inner, cut, rim };
})();

// BOX frame: ex = right (seen from the box looking at the ball), ey = up, ez = backwards (away from the
// ball). Origin on the ground, on the outer face of the VERTICAL lower front, laterally centred between
// the two cameras. The lower front is placed so that the C1 window's inner face is WIN.GAP[0] in front of
// lens 1 (along its axis). The UPPER front facet leans forward by BOX.BETA; it is placed so that the C2
// window's inner face is WIN.GAP[1] in front of lens 2. The two facets meet in a concave knee at kneeY.
export function boxFrame() {
  const mid = V.mul(V.add(P.C1_POS, P.C2_POS), 0.5);
  const ez = V.norm([mid[0] - P.AIM[0], 0, mid[2] - P.AIM[2]]);
  const ex = V.cross([0, 1, 0], ez), ey = [0, 1, 0];
  const f1 = V.norm(V.sub(P.AIM, P.C1_POS));
  const zw = V.dot(P.C1_POS, ez) - P.WIN.GAP[0] * -V.dot(f1, ez);
  const o = V.add(V.mul(ez, zw - WZB.inner), V.mul(ex, V.dot(mid, ex)));
  const F = V.frame([o[0], 0, o[2]], ex, ey, ez);
  // upper facet (box-local): outer plane  y sin(b) + z cos(b) = dU ; outward normal -(0, sin b, cos b)
  const be = V.rad(P.BOX.BETA), N = [0, Math.sin(be), Math.cos(be)];
  const f2 = V.norm(V.sub(P.AIM, P.C2_POS));
  const q = V.toLocal(F, V.add(P.C2_POS, V.mul(f2, P.WIN.GAP[1])));            // window inner face on the C2 axis
  const dU = V.dot(q, N) - WZB.inner;
  const kneeY = dU / Math.sin(be);
  const zU = y => (dU - y * Math.sin(be)) / Math.cos(be);                        // outer upper facet z at height y
  const FU = V.frame([0, 0, 0], [1, 0, 0], [0, Math.cos(be), -Math.sin(be)], N);  // facet orientation (box-local)
  return { F, ez, ex, beta: be, N, dU, kneeY, zU, FU };
}

// polygon helpers (2D)
export const chamferSquare = (s, c) => [[s, -s + c], [s, s - c], [s - c, s], [-s + c, s], [-s, s - c], [-s, -s + c], [-s + c, -s], [s - c, -s]];

export function buildModules(T, BX) {
  let n = V.norm(V.cross(V.sub(P.C1_POS, P.AIM), V.sub(P.C2_POS, P.AIM)));   // normal of the plane of both axes
  if (V.dot(n, BX.ex) > 0) n = V.mul(n, -1);                                    // bench on the +x (right) side
  const m3 = V.mul(n, -1);
  const cams = [[P.C1_POS, P.C1_ROLL, P.RING.CLOCK[0]], [P.C2_POS, P.C2_ROLL, P.RING.CLOCK[1]]].map(([pos, roll, clock], i) => {
    const F = cameraFrames(pos, roll, clock);
    // window frame: parallel to its front facet (C1: vertical lower front, C2: leaning upper facet),
    // origin where the optical axis pierces the facet's outer surface
    const nL = i === 0 ? [0, 0, 1] : BX.N, dL = i === 0 ? 0 : BX.dU;
    const pl = V.toLocal(BX.F, pos), fl = V.dirToLocal(BX.F, F.f);
    const tt = (dL - V.dot(pl, nL)) / V.dot(fl, nL);
    const woL = V.add(pl, V.mul(fl, tt));
    const FL = i === 0 ? V.frame(woL, [1, 0, 0], [0, 1, 0], [0, 0, 1]) : V.frame(woL, BX.FU.ex, BX.FU.ey, BX.FU.ez);
    F.W = V.compose(BX.F, FL); F.WL = FL;
    const fz = V.dot(fl, nL);
    const mR = V.dirToLocal(F.R, m3).slice(0, 2), mK = V.dirToLocal(F.K, m3).slice(0, 2);
    const lens = lensLocal(T), cam = cameraLocal(T), ring = ringLocal(T);
    const carrier = carrierLocal(T, mR), bracket = bracketLocal(T, mK);
    const pk = (m) => T.place(m, F.K), pr = (m) => T.place(m, F.R), pw = (m) => T.place(m, F.W);
    // baffle: black spider frame clamped behind the window (W) + light tube to the LED ring (R),
    // the tube is cut obliquely by the window plane
    const B = P.BAFFLE, s = P.WIN.SIZE / 2 - 0.4, c = P.WIN.CHAMFER;
    const frame2 = new T.CS([chamferSquare(s, c)]).subtract(new T.CS([chamferSquare(s - 3.5, c)]));
    const spokes = T.union(B.SPOKE_ANG.map(a => { const t = V.rad(a); const ang = V.deg(Math.atan2(Math.cos(t), -Math.sin(t)));
      return T.box([0, -B.SPOKE_W / 2, WZB.inner], [s + 20, B.SPOKE_W / 2, WZB.cut]).rotate([0, 0, ang]); }))
      .intersect(new T.CS([chamferSquare(s - 1, c)]).extrude(WZB.cut - WZB.inner + 2).translate([0, 0, WZB.inner - 1]));
    const innerCyl = pr(T.cyl(B.ID / 2, -300, 300, 96));
    const tube = pr(T.tube(B.ID / 2, B.ID / 2 + B.WALL, -150, RING_Z.front - B.GAP_TO_RING, 96))
      .intersect(pw(T.box([-80, -80, WZB.inner], [80, 80, 400])));
    const baffle = T.union([pw(frame2.extrude(WZB.cut - WZB.inner).translate([0, 0, WZB.inner])), pw(spokes).subtract(innerCyl), tube]);
    const window = pw(new T.CS([chamferSquare(P.WIN.SIZE / 2, c)]).extrude(P.WIN.T).translate([0, 0, WZB.outer]));
    return {
      i, pos, F, f: F.f, axialGap: tt - WZB.inner / -fz, windowObliquity: V.angleBetween(V.mul(fl, -1), nL),
      lens: pk(lens.body), glass: pk(lens.glass), filterRing: pk(lens.filterRing), filterGlass: pk(lens.filterGlass),
      thumbs: pk(lens.screws), thumbSweep: pk(lens.sweep),
      cam: pk(cam.body), plugs: pk(cam.plugs.add(cam.gpioPlug)), camClear: pk(cam.clear),
      board: pr(ring.board), optics: pr(ring.optics), caps: pr(ring.caps), j1: pr(ring.j1.add(ring.plug)),
      carrier: pr(carrier.solid), carrierScrews: carrier.screws.map(p => V.toWorld(F.R, p)),
      bracket: pk(bracket.solid), bracketScrews: bracket.screws.map(p => V.toWorld(F.K, p)),
      baffle, window,
      ledTops: P.RING.LED_ANG.map(a => { const t = V.rad(a); return V.toWorld(F.R, [-Math.sin(t) * P.RING.R_LED, Math.cos(t) * P.RING.R_LED, RING_Z.front - P.RING.OPTIC_H - 0.1]); }),
      usbExit: V.toWorld(F.K, [3, -6, CAMZ.clear1]), gpioExit: V.toWorld(F.K, [-7, 7, CAMZ.clear1]),
    };
  });
  return { n, m3, cams };
}

// ---- optical bench: ONE plate parallel to the plane of both optical axes, BENCH_OFFSET to the +x side ----
// BF frame: origin = C1 lens front, x = e1 (towards C2), y = e2, z = n. The plate sits at z in [-off-T, -off].
export function buildBench(T, mods, BX) {
  const { n, cams } = mods;
  const e1 = V.norm(V.sub(P.C2_POS, P.C1_POS)); const e2 = V.cross(n, e1);
  const BF = V.frame(P.C1_POS, e1, e2, n);
  const to2 = p => { const l = V.toLocal(BF, p); return [l[0], l[1]]; };
  const zone = cams.flatMap(c => [...c.carrierScrews, ...c.bracketScrews]).map(to2);
  const xs = zone.map(p => p[0]), ys = zone.map(p => p[1]);
  const M = P.PLATE_MARGIN;
  let x0 = Math.min(...xs) - M, x1 = Math.max(...xs) + M;
  const yc = (Math.min(...ys) + Math.max(...ys)) / 2, W2 = P.PLATE_STOCK[1] / 2;
  const { CS } = T;
  let plate = CS.square([x1 - x0, 2 * W2]).translate([x0, yc - W2]);
  const keep = [];
  // LED ring / carrier keep-out (in-plane quadrilateral around each ring)
  for (const c of cams) {
    const u = V.norm(V.dirToLocal(BF, V.mul(c.f, -1)).slice(0, 2).concat([0])).slice(0, 2);
    const w = [-u[1], u[0]]; const o = to2(c.pos); const K = P.RING_KEEPOUT;
    keep.push(new CS([[[K.AX0, -K.LAT], [K.AX1, -K.LAT], [K.AX1, K.LAT], [K.AX0, K.LAT]].map(([a, l]) => [o[0] + u[0] * a + w[0] * l, o[1] + u[1] * a + w[1] * l])]));
  }
  // stay behind the front collar (box z >= rim + 2) on the plate's camera-side face and outer face
  for (const [nn, dd] of [[[0, 0, 1], WZB.rim + 2], [BX.N, BX.dU + WZB.rim + 2]]) for (const zc of [-P.BENCH_OFFSET, -P.BENCH_OFFSET - P.PLATE_T]) {
    const zr = dd;
    const zb = (x, y) => V.dot(V.toLocal(BX.F, V.toWorld(BF, [x, y, zc])), nn);
    const c0 = zb(0, 0), a = zb(1, 0) - c0, b = zb(0, 1) - c0;   // linear: z = a x + b y + c0
    const g = V.norm([a, b, 0]); const t = [-g[1], g[0]]; const p0 = [g[0] * (zr - c0) / Math.hypot(a, b), g[1] * (zr - c0) / Math.hypot(a, b)];
    const L = 2000; const q = (s, d) => [p0[0] + t[0] * s - g[0] * d, p0[1] + t[1] * s - g[1] * d];
    keep.push(new CS([[q(-L, 0), q(L, 0), q(L, L), q(-L, L)]]));
  }
  for (const k of keep) plate = plate.subtract(k);
  const zPlate = -P.BENCH_OFFSET - P.PLATE_T;
  const holes = [];
  for (const p of zone) holes.push({ p, d: 2.5, what: 'M3 tapped (ring carrier / camera bracket)' });
  // shell anchors (M4 tapped): near the lower end of the plate, inside the lower body
  const b = plate.bounds();
  const anchors = [];
  const inside = (p, m) => pointIn(plate.offset(-m, 'Miter'), p);
  const busy = p => holes.every(h => Math.hypot(h.p[0] - p[0], h.p[1] - p[1]) >= 11);
  for (const target of [[b.min[0] + 10, b.min[1] + 10], [b.min[0] + 10, b.max[1] - 10], [b.min[0] + 70, b.max[1] - 10]]) {
    let best = null;
    for (let r = 0; r <= 30 && !best; r += 2) for (let k = 0; k < (r ? 24 : 1) && !best; k++) {
      const p = [target[0] + r * Math.cos(k * Math.PI / 12), target[1] + r * Math.sin(k * Math.PI / 12)];
      if (inside(p, 7) && busy(p) && V.toWorld(BF, [p[0], p[1], 0])[1] < P.SPLIT.Y_MID - 20) best = p;
    }
    if (best) { holes.push({ p: best, d: 3.3, what: 'M4 tapped (shell anchor)' }); anchors.push({ plate: 'bench', p: best.map(v => +v.toFixed(1)) }); }
  }
  let m = plate.extrude(P.PLATE_T).translate([0, 0, zPlate]);
  for (const h of holes) m = m.subtract(T.cyl(h.d / 2, zPlate - 1, zPlate + P.PLATE_T + 1, 20, h.p[0], h.p[1]));
  const solid = T.place(m, BF);
  return { BF, to2, plates2D: { bench: plate }, plates: { bench: solid }, holes: { bench: holes }, zPlate, anchors };
}

export function pointIn(cs, p) {
  let inside = false;
  for (const poly of cs.toPolygons()) for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const a = poly[j], b = poly[i];
    if ((a[1] > p[1]) !== (b[1] > p[1]) && p[0] < (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1]) + a[0]) inside = !inside;
  }
  return inside;
}
