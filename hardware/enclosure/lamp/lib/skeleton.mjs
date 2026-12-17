// Camera modules (reused v1 component models) + the aluminium skeleton of the lamp:
// keel plate (base), elbow gusset, head plate, two square arm tubes, bolts.
import * as V from './vec.mjs';
import * as P from '../params.mjs';
import { cameraFrames, lensLocal, cameraLocal, ringLocal, carrierLocal, bracketLocal, baffleLocalW, WZ, RING_Z, CAMZ } from './parts.mjs';

// lamp-plane frame: local x = s, y = height, z = w
export const PF = V.frame(P.plane(0, 0, 0), P.PLANE_D, [0, 1, 0], P.PLANE_M);
export const toPlane = p => { const l = V.toLocal(PF, p); return [l[0], l[1], l[2]]; };
export const fromPlane = (s, y, w = 0) => V.toWorld(PF, [s, y, w]);

export function buildModules(T) {
  const m3 = P.PLANE_M;
  const cams = [[P.C1_POS, P.C1_ROLL, P.RING.CLOCK[0]], [P.C2_POS, P.C2_ROLL, P.RING.CLOCK[1]]].map(([pos, roll, clock], i) => {
    const F = cameraFrames(pos, roll, clock);
    const mR = V.dirToLocal(F.R, m3).slice(0, 2), mK = V.dirToLocal(F.K, m3).slice(0, 2);
    const lens = lensLocal(T), cam = cameraLocal(T), ring = ringLocal(T);
    const carrier = carrierLocal(T, mR), bracket = bracketLocal(T, mK);
    const pk = (m) => T.place(m, F.K), pr = (m) => T.place(m, F.R), pw = (m) => T.place(m, F.W);
    const tube = pr(T.tube(P.BAFFLE.ID / 2, P.BAFFLE.ID / 2 + P.BAFFLE.WALL, -30, RING_Z.front - P.BAFFLE.GAP_TO_RING, 96))
      .intersect(pw(T.box([-80, -80, WZ.inner], [80, 80, 200])));
    const baffle = pw(baffleLocalW(T)).add(tube);
    const window = pw(T.cyl(P.WIN.D / 2, WZ.outer, WZ.inner, 128));
    return {
      i, pos, F, f: F.f,
      lens: pk(lens.body), glass: pk(lens.glass), thumbs: pk(lens.screws), thumbSweep: pk(lens.sweep),
      cam: pk(cam.body), plugs: pk(cam.plugs.add(cam.gpioPlug)), camClear: pk(cam.clear),
      board: pr(ring.board), optics: pr(ring.optics), caps: pr(ring.caps), j1: pr(ring.j1.add(ring.plug)),
      carrier: pr(carrier.solid), carrierScrews: carrier.screws.map(p => V.toWorld(F.R, p)),
      bracket: pk(bracket.solid), bracketScrews: bracket.screws.map(p => V.toWorld(F.K, p)),
      baffle, window,
    };
  });
  return { m3, cams };
}

// head frame helpers (C2): b = backwards along the axis, v = "up" perpendicular to it, both in the plane (s, y)
export function headAxes() {
  const b = V.norm([P.C2_SY[0] - 0, P.C2_SY[1] - P.AIM[1], 0]).slice(0, 2);
  const v = [-b[1], b[0]];
  const at = (z, vv) => [P.C2_SY[0] + b[0] * z + v[0] * vv, P.C2_SY[1] + b[1] * z + v[1] * vv];
  return { b, v, at };
}

// arm joint geometry in plane coordinates
export function armGeometry() {
  const A = P.ARM, { at } = headAxes();
  const B = A.B, H = at(...A.H_HEAD);
  let E = A.E;
  if (A.L) {   // elbow from two arm lengths: circle intersection on the back/upper side
    const d = Math.hypot(H[0] - B[0], H[1] - B[1]); const a = (A.L[0] ** 2 - A.L[1] ** 2 + d * d) / (2 * d);
    const h = Math.sqrt(Math.max(0, A.L[0] ** 2 - a * a)); const u = [(H[0] - B[0]) / d, (H[1] - B[1]) / d]; let n = [-u[1], u[0]];
    if (n[0] < 0) n = [-n[0], -n[1]];
    E = [B[0] + u[0] * a + n[0] * h, B[1] + u[1] * a + n[1] * h];
  }
  const seg = (p, q) => { const L = Math.hypot(q[0] - p[0], q[1] - p[1]); return { p, q, L, u: [(q[0] - p[0]) / L, (q[1] - p[1]) / L] }; };
  const lower = seg(B, E), upper = seg(E, H);
  const elbowAngle = V.deg(Math.acos(-(lower.u[0] * upper.u[0] + lower.u[1] * upper.u[1])));
  return { B, E, H, lower, upper, elbowAngle };
}

const disc2 = (CS, c, r, n = 72) => CS.circle(r, n).translate(c);
const along = (seg, r, end = 'p') => end === 'p' ? [seg.p[0] + seg.u[0] * r, seg.p[1] + seg.u[1] * r] : [seg.q[0] - seg.u[0] * r, seg.q[1] - seg.u[1] * r];

export function buildSkeleton(T, mods) {
  const { CS } = T; const A = P.ARM; const G = armGeometry();
  // elbow: both tubes are mitred on the bisector (half the elbow angle); bolt stations keep a 4 mm
  // ligament to the mitre, disc radius keeps 6.5 mm edge distance
  const half = V.rad(G.elbowAngle / 2);
  if (A.TUBE_END.E === 'auto') A.TUBE_END.E = -(P.TUBE / 2) / Math.tan(half) - 1;
  if (A.BOLTS.E === 'auto') { const b1 = (P.BOLT.HOLE / 2 + 4) / Math.sin(half); A.BOLTS.E = [b1, b1 + 13]; }
  if (A.RJ.E === 'auto') A.RJ.E = Math.ceil(A.BOLTS.E[1] + 6.5);
  const [c1, c2] = mods.cams;
  const to2 = p => { const l = toPlane(p); return [l[0], l[1]]; };
  const zone = c => [...c.carrierScrews, ...c.bracketScrews].map(to2);
  // keep-out around ring/carrier (in-plane quadrilateral) and the bezel / window zone
  const keep = c => {
    const fx = to2(V.add(c.pos, c.f)); const o = to2(c.pos); const u = V.norm([o[0] - fx[0], o[1] - fx[1], 0]); const w = [-u[1], u[0]];
    const K = P.RING_KEEPOUT;
    return new CS([[[K.AX0, -K.LAT], [K.AX1, -K.LAT], [K.AX1, K.LAT], [K.AX0, K.LAT]].map(([a, l]) => [o[0] + u[0] * a + w[0] * l, o[1] + u[1] * a + w[1] * l])]);
  };
  const hullPts = (pts, r) => CS.hull(pts.map(p => disc2(CS, p, r, 24)));
  const zoneShape = c => hullPts(zone(c), 10);
  // camera plates
  const keel2 = CS.hull([zoneShape(c1), disc2(CS, G.B, A.RJ.B)]).subtract(keep(c1));
  const head2 = CS.hull([zoneShape(c2), disc2(CS, G.H, A.RJ.H)]).subtract(keep(c2));
  const gusset2 = disc2(CS, G.E, A.RJ.E, 96);
  // holes
  const holes = { keel: [], head: [], gusset: [] };
  zone(c1).forEach(p => holes.keel.push({ p, d: 2.5, what: 'M3 tapped (C1 ring carrier / camera bracket)' }));
  zone(c2).forEach(p => holes.head.push({ p, d: 2.5, what: 'M3 tapped (C2 ring carrier / camera bracket)' }));
  // tubes: [segment, joint at p, joint at q]
  const tubeDefs = [
    { name: 'tube_lower', seg: G.lower, j0: 'B', j1: 'E', plate0: 'keel', plate1: 'gusset' },
    { name: 'tube_upper', seg: G.upper, j0: 'E', j1: 'H', plate0: 'gusset', plate1: 'head' },
  ];
  const bolts = [];   // {p (2D), joint}
  const tubes = {};
  const TE = A.TUBE_END;
  for (const t of tubeDefs) {
    const s0 = TE[t.j0], s1 = TE[t.j1];
    const a = along(t.seg, s0, 'p'), b = along(t.seg, s1, 'q');
    t.a = a; t.b = b; t.len = Math.hypot(b[0] - a[0], b[1] - a[1]);
    for (const r of A.BOLTS[t.j0]) { const p = along(t.seg, r + (t.j0 === 'E' ? 0 : 0), 'p'); bolts.push({ p, joint: t.j0 }); holes[t.plate0].push({ p, d: 4.5, what: 'M4 arm-tube bolt (clearance)' }); }
    for (const r of A.BOLTS[t.j1]) { const p = along(t.seg, r, 'q'); bolts.push({ p, joint: t.j1 }); holes[t.plate1].push({ p, d: 4.5, what: 'M4 arm-tube bolt (clearance)' }); }
  }
  // cosmetic-cap screws: 3x M3 per joint, on the disc, away from the tubes
  const jointC = { B: G.B, E: G.E, H: G.H }, plateOf = { B: 'keel', E: 'gusset', H: 'head' };
  const capScrews = { B: [], E: [], H: [] };
  for (const j of ['B', 'E', 'H']) {
    const c = jointC[j], R = A.RJ[j] - 6; const dirs = tubeDefs.flatMap(t => t.j0 === j ? [t.seg.u] : t.j1 === j ? [[-t.seg.u[0], -t.seg.u[1]]] : []);
    const cand = []; for (let k = 0; k < 72; k++) { const th = 2 * Math.PI * k / 72; const p = [c[0] + R * Math.cos(th), c[1] + R * Math.sin(th)];
      const dTube = Math.min(...dirs.map(u => { const r = [p[0] - c[0], p[1] - c[1]]; const al = r[0] * u[0] + r[1] * u[1]; return al < TE[j] - 2 ? 99 : Math.abs(r[0] * u[1] - r[1] * u[0]); }));
      if (dTube > P.TUBE / 2 + 4.5) cand.push({ p, th }); }
    // farthest-point pick of 3
    const chosen = [];
    while (chosen.length < 3 && cand.length) {
      let best = null, bd = -Infinity; for (const q of cand) { const d = chosen.length ? Math.min(...chosen.map(x => Math.hypot(x.p[0] - q.p[0], x.p[1] - q.p[1]))) : -q.th; if (d > bd) { bd = d; best = q; } }
      chosen.push(best);
    }
    capScrews[j] = chosen.map(q => q.p);
    for (const p of capScrews[j]) holes[plateOf[j]].push({ p, d: j === 'H' ? 2.5 : 3.4, what: j === 'H' ? 'M3 tapped (knuckle cap)' : 'M3 clearance (joint caps)' });
  }
  const plates2D = { keel: keel2, head: head2, gusset: gusset2 };
  const w0 = P.PLATE_W0, w1 = w0 + P.PLATE_T;
  const plate3 = (cs, hl, grow = 0) => {
    let m = (grow ? cs.offset(grow, 'Round', 2, 32) : cs).extrude(w1 - w0 + 2 * grow).translate([0, 0, w0 - grow]);
    if (!grow) for (const h of hl) m = m.subtract(T.cyl(h.d / 2, w0 - 1, w1 + 1, 20, h.p[0], h.p[1]));
    return T.place(m, PF);
  };
  const plates = {}, platesGrown = {};
  for (const k of ['keel', 'head', 'gusset']) { plates[k] = plate3(plates2D[k], holes[k]); platesGrown[k] = plate3(plates2D[k], [], 0.5); }
  // square tubes (w = w1 .. w1 + TUBE), hollow
  const tubeSolid = (t, grow = 0, hollow = true) => {
    const u3 = V.dirToWorld(PF, [t.seg.u[0], t.seg.u[1], 0]); const ex = P.PLANE_M; const ey = V.cross(u3, ex);
    const F = V.frame(fromPlane(t.a[0], t.a[1], P.TUBE_W), ex, ey, u3);
    const h = P.TUBE / 2 + grow; let m = T.box([-h, -h, -grow], [h, h, t.len + grow]);
    if (hollow) { const g = h - P.TUBE_WALL; m = m.subtract(T.box([-g, -g, -1], [g, g, t.len + 1])); }
    m = T.place(m, F);
    // mitre at the elbow end
    const atE = t.j0 === 'E' ? 'p' : t.j1 === 'E' ? 'q' : null;
    if (atE) {
      const other = tubeDefs.find(o => o !== t);
      const ut = atE === 'p' ? t.seg.u : [-t.seg.u[0], -t.seg.u[1]];
      const uo = other.j0 === 'E' ? other.seg.u : [-other.seg.u[0], -other.seg.u[1]];
      const b = V.norm([ut[0] + uo[0], ut[1] + uo[1], 0]); let n = [ut[0] - b[0] * (ut[0] * b[0] + ut[1] * b[1]), ut[1] - b[1] * (ut[0] * b[0] + ut[1] * b[1]), 0]; n = V.norm(n);
      const n3 = V.dirToWorld(PF, n), b3 = V.dirToWorld(PF, b);
      const Fm = V.frame(fromPlane(G.E[0], G.E[1], 0), n3, b3, V.cross(n3, b3));
      m = m.intersect(T.place(T.box([0.25 - grow, -1000, -1000], [1000, 1000, 1000]), Fm));
    }
    m = m.transform(V.mat4(V.invert(F)));
    for (const b of bolts) {   // bolt holes
      const r = [b.p[0] - t.a[0], b.p[1] - t.a[1]]; const al = r[0] * t.seg.u[0] + r[1] * t.seg.u[1];
      if (al > 0 && al < t.len && Math.abs(r[0] * t.seg.u[1] - r[1] * t.seg.u[0]) < 1 && hollow) m = m.subtract(T.place(T.cyl(P.BOLT.HOLE / 2, -30, 30, 20), V.frame([0, 0, al], [0, 1, 0], [0, 0, 1], [1, 0, 0])));
    }
    return { solid: T.place(m, F), F };
  };
  for (const t of tubeDefs) { tubes[t.name] = tubeSolid(t).solid; tubes[t.name + '_grown'] = tubeSolid(t, 0.4, false).solid; t.F = tubeSolid(t).F; }
  // M5 bolts (shank + button head on the tube face + nut on the plate inner face), for preview / clash checks
  const boltSolids = bolts.map(b => {
    const F = V.frame(fromPlane(b.p[0], b.p[1], 0), P.PLANE_D, [0, 1, 0], P.PLANE_M);
    const B = P.BOLT; return T.place(T.cyl(B.D / 2, w0 - B.NUT_H - 1, w1 + P.TUBE + 0.01, 16).add(T.cyl(B.HEAD_R, w1 + P.TUBE, w1 + P.TUBE + B.HEAD_H, 20)).add(T.cyl(B.NUT_R, w0 - B.NUT_H, w0, 6)), F);
  });
  return { G, plates2D, plates, platesGrown, holes, tubes, tubeDefs, bolts, boltSolids: T.union(boltSolids), capScrews, jointC };
}
