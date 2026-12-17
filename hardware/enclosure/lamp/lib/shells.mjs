// Printed lamp shells (revolved): conical shade (head, C2) and round weighted base (C1 + controller),
// plus their features, and the cosmetic arm parts (sleeves with springs, joint caps).
import * as V from './vec.mjs';
import * as P from '../params.mjs';
import { WZ, CAMZ } from './parts.mjs';
import { PF, fromPlane, toPlane } from './skeleton.mjs';

// revolve a profile [[r, z]...] (open curve from the axis side) about local z; closed with the axis
function revolveProfile(T, prof, seg = 128) {
  const pts = [[0, prof[0][1]], ...prof, [0, prof[prof.length - 1][1]]];
  return T.M.revolve(new T.CS([pts.map(([r, z]) => [r, z])]), seg);
}
// solid + exact inward offset (2D offset of the mirrored section, then revolve)
function revolveShell(T, prof, wall, seg = 128) {
  const pts = [...prof.map(([r, z]) => [r, z]), ...prof.slice().reverse().map(([r, z]) => [-r, z])];
  const cs = new T.CS([pts], 'NonZero');
  const outer = T.M.revolve(cs, seg);
  const inner = T.M.revolve(cs.offset(-wall, 'Round', 2, 48), seg);
  const grown = T.M.revolve(cs.offset(0.6, 'Round', 2, 48), seg);
  return { outer, inner, cs, grown };
}
// frame whose local z = axis (for revolve results)
const axisFrame = (o, z) => V.frameZ(o, z, Math.abs(z[1]) > 0.9 ? [1, 0, 0] : [0, 1, 0]);

export function buildHeadShell(T, c2) {
  const { outer: o1, inner: i1, grown: g1 } = revolveShell(T, P.SHADE.map(([z, r]) => [r, z]), P.WALL);
  const F = c2.F.R;   // z backwards along the C2 axis
  let outer = T.place(o1, F), inner = T.place(i1, F);
  // mouth ring in the (tilted) window frame, chamfered front edge
  const R = P.BEZEL_R, zf = WZ.front, zb = 4;
  const mouth = revolveProfile(T, [[R - 3, zf], [R, zf + 3], [R, zb]]);
  outer = outer.add(T.place(mouth, c2.F.W));
  inner = inner.add(T.place(T.cyl(R - P.WALL, zf + P.WALL, zb + 0.5, 128), c2.F.W));
  // cable exit through the rear "socket" (USB3 + I/O + LED cables, rubber grommet)
  const cable = T.place(T.cyl(9.5, 150, 200, 48), F);
  return { outer, inner, cable, grown: T.place(g1, F) };
}

export function buildBaseShell(T, c1) {
  const prof = P.BASE_PROFILE.slice().reverse().map(([r, y]) => [r, y]);   // from top to bottom
  const { outer: o1, inner: i1 } = revolveShell(T, P.BASE_PROFILE.map(([r, y]) => [r, y]), P.WALL);
  // revolve: section x = radius, y = height -> local z = height; place with z = world up
  const BF = V.frame(fromPlane(P.BASE_S, 0, 0), P.PLANE_D, V.mul(P.PLANE_M, -1), [0, 1, 0]);
  let outer = T.place(o1, BF), inner = T.place(i1, BF);
  // C1 porthole boss along the C1 axis (window frame)
  const R = P.BEZEL_R, zf = WZ.front, zb = P.BASE_BOSS_LEN;
  // round bite out of the plinth in front of the window-clamp plane, so the bezel ring stands free
  outer = outer.subtract(T.place(T.cyl(R + 3.5, zf - 60, WZ.cut, 128), c1.F.W));
  outer = outer.add(T.place(revolveProfile(T, [[R - 3, zf], [R, zf + 3], [R, zb]]), c1.F.W));
  inner = inner.add(T.place(T.cyl(R - P.WALL, zf + P.WALL, zb, 128), c1.F.W));
  // arm turret on the crown (vertical cylinder with a rounded top edge)
  const Tu = P.TURRET;
  outer = outer.add(T.place(revolveProfile(T, [[Tu.R, 140], [Tu.R_TOP, Tu.TOP - Tu.FILLET], [Tu.R_TOP - Tu.FILLET, Tu.TOP]], 96), BF));
  inner = inner.add(T.place(T.M.cylinder(Tu.TOP - P.WALL - 139, Tu.R - P.WALL, Tu.R_TOP - P.WALL - 0.5, 96).translate([0, 0, 139]), BF));
  const above = y => T.box([-3000, y, -3000], [3000, 3000, 3000]);
  outer = outer.intersect(above(P.FLOOR_Y));
  inner = inner.intersect(above(P.FLOOR_Y + P.FLOOR_T));
  return { outer, inner, BF };
}

// bezel: window pocket, spider pocket, aperture, clamping rim, 4 bolts (round version of v1)
export function bezelFeatures(T, c, outer) {
  const W = c.F.W, pw = m => T.place(m, W);
  const hb = P.BEZEL_R + 1;
  const block = outer.intersect(pw(T.cyl(hb, WZ.front - 5, WZ.rim, 128)));
  const pocket = pw(T.cyl(P.WIN.D / 2 + P.WIN.POCKET_CLR, WZ.outer - 0.1, WZ.cut + 0.01, 128));
  const aperture = pw(T.cyl(P.WIN.APERTURE_D / 2, WZ.front - 10, WZ.outer + 0.5, 128));
  const opening = pw(T.cyl(P.WIN.D / 2 - 3, WZ.cut - 0.01, WZ.rim + 1, 128));
  const subs = [pocket, aperture, opening];
  for (let k = 0; k < 4; k++) {
    const t = V.rad(45 + 90 * k), x = P.BEZEL_BOLT_R * Math.cos(t), y = P.BEZEL_BOLT_R * Math.sin(t);
    subs.push(pw(T.cyl(P.FLANGE.CLEAR_D / 2, WZ.front - 5, WZ.cut, 16, x, y)));
    subs.push(pw(T.cyl(P.FLANGE.HEAD_D / 2 - 0.4, WZ.front - 5, WZ.front + 2.6, 20, x, y)));
    subs.push(pw(T.cyl(P.FLANGE.INSERT_D / 2, WZ.cut - 0.01, WZ.rim - 0.5, 16, x, y)));
  }
  const region = pw(T.cyl(hb + 2, WZ.front - 20, WZ.cut, 128));   // what becomes the separate bezel part
  return { add: block, sub: T.union(subs), region };
}

// lens access: round port on the -w side, at the lens thumbscrews, with a flat pad and a screwed cover
export function hatch(T, c, outer) {
  const H = P.HATCH; const axisPt = V.toWorld(c.F.R, [0, 0, H.Z]);
  const dir = V.mul(P.PLANE_M, -1);
  // pad face: just outside the farthest skin point inside the pad footprint
  let far = 0; for (let k = 0; k < 24; k++) for (const rr of [0, H.PAD_R * 0.5, H.PAD_R]) {
    const t = 2 * Math.PI * k / 24; const F0 = V.frameZ(axisPt, dir);
    const p = V.toWorld(F0, [rr * Math.cos(t), rr * Math.sin(t), 0]);
    const hits = outer.rayCast(V.add(p, V.mul(dir, 200)), p); if (hits.length) far = Math.max(far, 200 - hits[0].distance * 200);
  }
  const face = far + 1.5;
  const F = V.frameZ(axisPt, dir);
  const pad = T.place(T.cyl(H.PAD_R, face - 22, face, 72), F);
  const opening = T.place(T.cyl(H.R, face - 40, face + 5, 72), F);
  const screwAng = [90, 270];
  const ins = [], clr = [];
  for (const a of screwAng) { const x = (H.R + 3.6) * Math.cos(V.rad(a)), y = (H.R + 3.6) * Math.sin(V.rad(a));
    ins.push(T.place(T.cyl(P.FLANGE.INSERT_D / 2, face - 6, face + 0.1, 16, x, y), F));
    clr.push(T.place(T.cyl(P.FLANGE.CLEAR_D / 2, face - 1, face + H.COVER_T + 1, 16, x, y), F)); }
  let cover = T.place(revolveProfile(T, [[H.PAD_R - 0.5, face], [H.PAD_R - 0.5, face + H.COVER_T - 1], [H.PAD_R - 1.5, face + H.COVER_T]], 72), F)
    .add(T.place(T.cyl(H.R - 0.3, face - 2.5, face + 0.01, 72), F));
  cover = cover.subtract(T.union(clr));
  return { pad, opening, inserts: T.union(ins), cover, face, F };
}

// base features: feet bosses + M6 inserts, bubble level, target notch, ballast pockets, controller standoffs, cable exits
export function baseFeatures(T, BF, c1, CF) {
  const add = [], sub = [];
  const yF = P.FLOOR_Y, yT = P.FLOOR_Y + P.FLOOR_T;
  const up = (x, z) => V.frame([x, yF, z], [1, 0, 0], [0, 0, -1], [0, 1, 0]);
  const feet = P.FEET.map(([s, w]) => fromPlane(s, 0, w));
  for (const f of feet) {
    add.push(T.place(T.cyl(P.FOOT.BOSS_D / 2, 0, P.FOOT.BOSS_H, 32), up(f[0], f[2])));
    sub.push(T.place(T.cyl(P.FOOT.INSERT_D / 2, -1, P.FOOT.INSERT_L, 32), up(f[0], f[2])));
  }
  // bubble level pocket on the plinth top (rear-left)
  const bb = fromPlane(P.BUBBLE.SW[0], 0, P.BUBBLE.SW[1]);
  const plinthTop = 31;
  add.push(T.place(T.cyl(P.BUBBLE.D / 2 + 3, 0, plinthTop - yF, 32), up(bb[0], bb[2])));
  sub.push(T.place(T.cyl(P.BUBBLE.D / 2, plinthTop - yF - P.BUBBLE.DEPTH, plinthTop - yF + 5, 32), up(bb[0], bb[2])));
  // aiming marks on the plinth rim top: V-groove pointing at the ball (along -s) + groove parallel to the target line
  const vg = (a, b) => { const d = V.sub(b, a); const F = V.frameZ(a, d, [0, 1, 0]);
    return T.place(T.box([-1.2, -1.2, 0], [1.2, 1.2, V.len(d)]).rotate([0, 0, 45]), F); };
  // rear sight notch: vertical V groove on the plinth rim, exactly in the lamp (camera) plane w = 0
  const nA = fromPlane(P.BASE_S + 108 + 1.5, 13, 0), nB = fromPlane(P.BASE_S + 108 + 1.5, 40, 0);
  // target-line groove: a chord on the plinth top parallel to world X, on the -w side of the porthole
  const g0 = fromPlane(P.BASE_S - 60, 0, -78), gdir = [1, 0, 0];
  const gA = [g0[0] - 22, 31.4, g0[2]], gB = [g0[0] + 22, 31.4, g0[2]];
  sub.push(T.place(T.box([-2.2, -2.2, 0], [2.2, 2.2, V.len(V.sub(nB, nA))]).rotate([0, 0, 45]), V.frameZ(nA, [0, 1, 0], P.PLANE_D)), vg(gA, gB));
  // ballast pockets: rear sector of the plinth ring cavity is closed off by two ribs -> fill with steel shot
  for (const a of P.BALLAST.ANG) {
    const t = V.rad(a); const pA = fromPlane(P.BASE_S - P.BALLAST.R0 * Math.cos(t), yT, P.BALLAST.R0 * Math.sin(t)), pB = fromPlane(P.BASE_S - (P.BALLAST.R1 + 4) * Math.cos(t), yT, (P.BALLAST.R1 + 4) * Math.sin(t));
    const d = V.sub(pB, pA); const F = V.frame(pA, V.norm(d), [0, 1, 0], V.cross(V.norm(d), [0, 1, 0]));
    add.push(T.place(T.box([0, -1, -1.5], [V.len(d), P.BALLAST.Y1 - yT, 1.5]), F));
  }
  // inner ballast wall (cylinder segment) separating the ballast sector from the cavity
  {
    const ring = T.place(T.tube(P.BALLAST.R0 - 3, P.BALLAST.R0, P.FLOOR_Y + 1, P.BALLAST.Y1, 96), V.frame(fromPlane(P.BASE_S, 0, 0), P.PLANE_D, V.mul(P.PLANE_M, -1), [0, 1, 0]));
    // keep only the rear sector between the two ribs
    const t0 = V.rad(P.BALLAST.ANG[0]), t1 = V.rad(P.BALLAST.ANG[1]);
    const sect = [fromPlane(P.BASE_S, 0, 0)];
    for (let k = 0; k <= 16; k++) { const t = t0 + (t1 - t0) * k / 16; sect.push(fromPlane(P.BASE_S - 200 * Math.cos(t), 0, 200 * Math.sin(t))); }
    const prism = T.M.extrude(new T.CS([sect.map(p => [p[0], -p[2]])]), 100).rotate([-90, 0, 0]);
    add.push(ring.intersect(prism));
  }
  // controller standoffs with M3 inserts
  for (const [hx, hy] of P.CTRL.HOLES) {
    const p = V.toWorld(CF, [hx, 0, hy]);
    add.push(T.place(T.cyl(3.6, 0, p[1] - yF, 24), up(p[0], p[2])));
    sub.push(T.place(T.cyl(P.FLANGE.INSERT_D / 2, p[1] - yF - 5.5, p[1] - yF + 0.1, 16), up(p[0], p[2])));
  }
  // rear cable exits: C1 USB3 + Pico USB (slot), XT30 panel cut-out, C2 cable bundle; vents
  const rear = (s, y, w, ww, hh, depth = 30) => { const c = fromPlane(s, y, w); const F = V.frame(c, V.mul(P.PLANE_M, -1), [0, 1, 0], P.PLANE_D);
    return T.place(T.box([-ww / 2, -hh / 2, -depth / 2], [ww / 2, hh / 2, depth / 2]), F); };
  const rs = P.BASE_S + 86;
  // cable entry for the C2 I/O + LED-ring cables coming down the arm: through the rear of the turret
  sub.push(T.place(T.cyl(6, -20, 20, 32), V.frameZ(fromPlane(P.BASE_S + P.TURRET.R - 4, P.TURRET.TOP - 16, -14), P.PLANE_D)));
  sub.push(rear(rs, 80, 0, 22, 14, 40));                 // C1 USB3 cable
  sub.push(rear(rs + 4, 50, -20, 15.5, 8.5, 30));         // XT30 panel mount (PMXT30 style)
  sub.push(rear(rs + 4, 50, 16, 14, 10, 30));             // Pico USB cable
  for (let k = 0; k < 5; k++) sub.push(rear(rs - 30, 118 + 0 * k, -36 + 18 * k, 4, 26, 80).intersect(T.box([-3000, 100, -3000], [3000, 3000, 3000])));
  return { add: T.union(add), sub: T.union(sub) };
}

export function controllerFrame() {
  const o = fromPlane(P.CTRL.S0, P.FLOOR_Y + P.FLOOR_T + P.CTRL.STANDOFF, P.CTRL.W0);
  return V.frame(o, P.PLANE_D, [0, 1, 0], P.PLANE_M);   // local x = bx (along s), z = by (along w), y up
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

// shell anchors: boss from a plate's outer (+w) face to the skin, M4 screw from outside into a tapped hole
export function plateAnchors(T, plate2D, outer, keepOut, holes, n = 3, region = null) {
  const add = [], sub = [], pts = [];
  const out = P.PLANE_M; const w1 = P.PLATE_W0 + P.PLATE_T;
  const ins = plate2D.offset(-8, 'Miter'); const b = ins.bounds(); const cand = [];
  for (let x = b.min[0]; x <= b.max[0]; x += 4) for (let y = b.min[1]; y <= b.max[1]; y += 4) {
    if (!pointIn(ins, [x, y])) continue; if (!holes.every(h => Math.hypot(h.p[0] - x, h.p[1] - y) >= 12)) continue;
    const p = fromPlane(x, y, w1); const hits = outer.rayCast(p, V.add(p, V.mul(out, 60)));
    if (!hits.length) continue; const d = hits[0].distance * 60; if (d < 4 || d > 40) continue;
    cand.push({ p2: [x, y], p, d });
  }
  // the boss must not hit components
  const ok = cand.filter(c => { const F = V.frameZ(c.p, out); const boss = T.place(T.cyl(6.5, 0.8, c.d - 0.5, 20), F); return boss.intersect(keepOut).volume() < 0.01; });
  const chosen = [];
  while (chosen.length < n && ok.length) {
    let best = null, bd = -1; for (const c of ok) { const d = chosen.length ? Math.min(...chosen.map(q => Math.hypot(q.p2[0] - c.p2[0], q.p2[1] - c.p2[1]))) : c.p2[1]; if (d > bd) { bd = d; best = c; } }
    if (chosen.length && bd < 25) break; chosen.push(best);
  }
  for (const c of chosen) {
    const F = V.frameZ(c.p, out);
    add.push(T.place(T.cyl(6.5, 0, c.d + 0.5, 28), F).intersect(outer));
    sub.push(T.place(T.cyl(2.25, -1, c.d + 5, 16), F), T.place(T.cyl(4.4, c.d - 3, c.d + 5, 20), F));
    holes.push({ p: c.p2, d: 3.3, what: 'M4 tapped (shell anchor)' });
    pts.push({ p: c.p2.map(v => +v.toFixed(1)), world: c.p, skinDepth: c.d });
  }
  return { add: T.union(add), sub: T.union(sub), pts };
}
export function pointIn(cs, p) {
  let inside = false;
  for (const poly of cs.toPolygons()) for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const a = poly[j], b = poly[i];
    if ((a[1] > p[1]) !== (b[1] > p[1]) && p[0] < (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1]) + a[0]) inside = !inside;
  }
  return inside;
}

// ---------------------------------------------------------------- cosmetic arm parts
// sleeve: rounded square tube over the aluminium tube between the joint caps, with a decorative
// coil "spring" (stack of 45-degree rings, prints without support) on two lugs.
export function sleeve(T, t, Rj0, Rj1, springSide) {
  const A = P.ARM; const half = A.SLEEVE / 2, rr = A.SLEEVE_R;
  const s0 = Rj0 + 2.5 + A.SLEEVE_GAP - (t.a ? 0 : 0), s1 = t.seg.L - (Rj1 + 2.5 + A.SLEEVE_GAP);
  // positions along the segment from its first joint
  const sec = T.CS.square([2 * (half - rr), 2 * (half - rr)], true).offset(rr, 'Round', 2, 48);
  const hole = T.CS.square([P.TUBE + 2 * A.SLEEVE_CLR, P.TUBE + 2 * A.SLEEVE_CLR], true);
  const u3 = V.dirToWorld(PF, [t.seg.u[0], t.seg.u[1], 0]); const ex = P.PLANE_M; const ey = V.cross(u3, ex);
  const F = V.frame(fromPlane(t.seg.p[0], t.seg.p[1], P.TUBE_W), ex, ey, u3);
  const L = s1 - s0;
  let body = T.M.extrude(sec.subtract(hole), L).translate([0, 0, s0]);
  // shallow decorative grooves (ferrules) 12 mm from each end
  for (const z of [s0 + 12, s1 - 12]) body = body.subtract(T.M.extrude(sec.subtract(sec.offset(-0.8, 'Round', 2, 48)), 1.6).translate([0, 0, z - 0.8]));
  // spring: in-plane offset (local y = ey direction sign), centred on the sleeve length
  const off = A.SPRING_OFF * springSide; const sl = Math.min(L - 70, 150); const z0 = s0 + (L - sl) / 2, z1 = z0 + sl;
  const R = A.SPRING_D / 2, wr = A.SPRING_WIRE / 2, pitch = A.SPRING_PITCH;
  const prof = []; const n = Math.floor(sl / pitch);
  prof.push([0, 0]); prof.push([R - wr * 1.2, 0]);
  for (let k = 0; k < n; k++) { const z = k * pitch; prof.push([R + wr, z + pitch * 0.5]); prof.push([R - wr * 1.2, z + pitch]); }
  prof.push([0, n * pitch]);
  const spring = T.M.revolve(new T.CS([prof]), 32).translate([0, off, z0]);
  // lugs (end hooks): bars from the sleeve to the spring ends
  // lugs (end hooks): from the sleeve face to the spring ends, 45-degree underside so they print upright
  const sgn = Math.sign(off), y0 = sgn * half, y1 = off;
  const lug = z => { const pts = []; for (const x of [-2.5, 2.5]) for (const [y, zz] of [[y0, z - Math.abs(y1 - y0)], [y0, z + 5], [y1, z], [y1, z + 5]]) pts.push([x, y, zz]); return T.M.hull(pts); };
  const lugs = [lug(z0 - 2.5), lug(z0 + n * pitch - 2.5)];
  const springPart = T.union([spring, ...lugs]);
  return { solid: T.place(body, F), spring: T.place(springPart, F), F, L, up: u3 };
}

// outer joint cap (cup over the joint, slotted for the tubes) and inner cap
export function jointCaps(T, j, c2d, Rj, tubesGrown, boltSolids, capScrews, withInner) {
  const A = P.ARM; const R = Rj + 2.5;
  const F = V.frame(fromPlane(c2d[0], c2d[1], 0), P.PLANE_D, [0, 1, 0], P.PLANE_M);
  const [w0, w1] = A.CAP_W;
  const prof = [[R, w0], [R, w1 - 3], [R - 3, w1], [A.HUB_R + 2, w1], [A.HUB_R, w1 + A.HUB_H - 1.2], [A.HUB_R - 1.2, w1 + A.HUB_H]];
  let outer = T.place(revolveProfile(T, prof, 96), F);
  outer = outer.subtract(tubesGrown);
  // pockets for the M5 bolt heads
  outer = outer.subtract(boltSolids);
  for (const p of capScrews) { const Fp = V.frame(fromPlane(p[0], p[1], 0), P.PLANE_D, [0, 1, 0], P.PLANE_M);
    outer = outer.subtract(T.place(T.cyl(1.7, w0 - 1, w1 + 1, 16).add(T.cyl(3.1, w1 - 3.2, w1 + 5, 20)), Fp)); }
  let inner = null;
  if (withInner) {
    const [v0, v1] = A.INNER_CAP_W;
    const pi = [[A.HUB_R - 1.2, v0 - A.HUB_H + 1.2], [A.HUB_R, v0 - A.HUB_H], [A.HUB_R + 2, v0], [R - 3, v0], [R, v0 + 3], [R, v1]].map(([r, z]) => [r, z]);
    inner = T.place(T.M.revolve(new T.CS([[[0, pi[0][1]], ...pi, [0, v1]]]), 96), F);
    inner = inner.subtract(boltSolids);
    for (const p of capScrews) { const Fp = V.frame(fromPlane(p[0], p[1], 0), P.PLANE_D, [0, 1, 0], P.PLANE_M);
      inner = inner.subtract(T.place(T.cyl(P.FLANGE.INSERT_D / 2, v1 - 5.5, v1 + 1, 16), Fp)); }
  }
  return { outer, inner, F };
}

// fairing that hides an aluminium plate where it leaves a shell (keel -> base joint, head plate -> knuckle)
export function fairing(T, plate2D, w0, w1, clip, jointC, Rj) {
  const cs = plate2D.offset(3.5, 'Round', 2, 32).subtract(T.CS.circle(Rj + 4, 64).translate(jointC));
  const m = T.place(cs.extrude(w1 - w0).translate([0, 0, w0]), PF);
  return m.intersect(clip);
}
