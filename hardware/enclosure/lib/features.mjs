// Shell features: bezels + window pockets, hatches, feet, bubble level, sight groove, controller
// standoffs, bench anchors, rear panel cut-outs, vents. Also the controller board placement.
import * as V from './vec.mjs';
import * as P from '../params.mjs';
import { WZ, CAMZ, CARRIER, RING_Z } from './parts.mjs';

// controller board frame: board (bx, by) in KiCad coordinates (x right, y down, origin top-left).
// Lies flat on the floor of the C1 module, long edge along the C1 axis, Pico USB at the rear wall,
// JST row on the left long edge (away from the bench plate).
export function controllerFrame(mods) {
  const c = mods.cams[0];
  const u = V.norm([-c.f[0], 0, -c.f[2]]);                      // backwards along C1, horizontal
  const L = V.norm(V.cross(u, [0, 1, 0]));                      // left of C1 (seen from behind)
  const axisFoot = [c.pos[0], 0, c.pos[2]];
  const y = P.FLOOR_Y + P.FLOOR_T + P.CTRL.STANDOFF;
  // by axis = left, so by=0 is the right edge: put it CTRL_RIGHT mm right of the axis
  const o = V.add(V.add(axisFoot, V.mul(u, P.CTRL_AXIAL0)), V.mul(L, -P.CTRL_RIGHT));
  return V.frame([o[0], y, o[2]], u, [0, 1, 0], L);   // local: x = bx, z = by, y = up (component side)
}
export function controllerSolid(T, CF) {
  const C = P.CTRL;
  const board = T.box([0, 0, 0], [C.W, 1.6, C.H]);
  const pico = T.box([39.5, 1.6, 15.4 - 10.5], [90.5, 1.6 + 10.5, 15.4 + 10.5]);           // Pico 2 on sockets
  const usb = T.box([88, 10, 15.4 - 4], [92.5, 13, 15.4 + 4]);
  const jst = T.box([5, 1.6, 58], [92, 1.6 + 9, 70]);                                   // JST-XH row (vertical)
  const xt30 = T.box([3, 1.6, 27], [14, 1.6 + 8, 39]);
  const parts = T.union([board, pico, usb, jst, xt30]);
  return T.place(parts, CF);
}
export const ctrlPt = (CF, bx, by, h = 0) => V.toWorld(CF, [bx, h, by]);

export function bezelFeatures(T, c, outer) {
  // solid block between bezel front and the rim plane; window pocket, spider pocket, aperture, body opening
  const W = c.F.W, s = P.WIN.SIZE / 2 + P.WIN.POCKET_CLR;
  const pw = m => T.place(m, W);
  const hb = P.MODULE_HALF + 1;
  const block = outer.intersect(pw(T.box([-hb, -hb, WZ.front - 5], [hb, hb, WZ.rim])));
  const pocket = pw(T.box([-s, -s, WZ.outer - 0.1], [s, s, WZ.cut + 0.01]));
  const aperture = pw(T.cyl(P.WIN.APERTURE_D / 2, WZ.front - 10, WZ.outer + 0.5, 96));
  const lip = P.WIN.SIZE / 2 - 3;                                  // body-side rim clamps the spider/window edge
  const opening = pw(T.box([-lip, -lip, WZ.cut - 0.01], [lip, lip, WZ.rim + 1]));
  // 4 bolts on the diagonals: counterbored from the front, inserts in the body-side rim
  const bolts = [], inserts = [], heads = [];
  const bp = P.MODULE_HALF - 8.5;
  for (const x of [-bp, bp]) for (const y of [-bp, bp]) {
    bolts.push(pw(T.cyl(P.FLANGE.CLEAR_D / 2, WZ.front - 5, WZ.cut, 16, x, y)));
    heads.push(pw(T.cyl(P.FLANGE.HEAD_D / 2, WZ.front - 5, WZ.front + 3, 20, x, y)));
    inserts.push(pw(T.cyl(P.FLANGE.INSERT_D / 2, WZ.cut - 0.01, WZ.rim - 0.5, 16, x, y)));
  }
  return { add: block, sub: T.union([pocket, aperture, opening, ...bolts, ...heads, ...inserts]) };
}

export function hatch(T, c) {
  // access window on the module's left side wall (thumbscrews of the lens), with a screwed cover
  const R = c.F.R, H = P.MODULE_HALF, pr = m => T.place(m, R);
  const z0 = P.HATCH.Z0, z1 = P.HATCH.Z1, hy = P.HATCH.HALF_Y;
  const opening = pr(T.box([-H - 5, -hy, z0], [-H + P.WALL + 2, hy, z1]));
  const holes = []; const bosses = []; const ins = [];
  const hp = [[-hy - 6, z0 - 1], [hy + 6, z0 - 1], [-hy - 6, z1 + 1], [hy + 6, z1 + 1]];
  for (const [y, z] of hp) {
    bosses.push(pr(T.place(T.cyl(4.2, 0, 9, 20), V.frame([-H + 0.5, y, z], [0, 1, 0], [0, 0, 1], [1, 0, 0]))));
    ins.push(pr(T.place(T.cyl(P.FLANGE.INSERT_D / 2, -1, 7, 16), V.frame([-H, y, z], [0, 1, 0], [0, 0, 1], [1, 0, 0]))));
    holes.push(pr(T.place(T.cyl(P.FLANGE.CLEAR_D / 2, -5, 5, 16), V.frame([-H, y, z], [0, 1, 0], [0, 0, 1], [1, 0, 0]))));
  }
  // cover: 2.5 mm plate on the outside, with a locating lip into the opening
  let cover = pr(T.box([-H - 2.5, -hy - 11, z0 - 7], [-H, hy + 11, z1 + 7]))
    .add(pr(T.box([-H - 0.1, -hy + 0.4, z0 + 0.4], [-H + P.WALL - 0.2, hy - 0.4, z1 - 0.4])));
  cover = cover.subtract(T.union(holes));
  return { opening, bosses: T.union(bosses), inserts: T.union(ins), cover };
}

export function rearCutouts(T, mods, CF) {
  const c1 = mods.cams[0], c2 = mods.cams[1];
  const subs = [];
  const thru = (F, x, y, w, h, zc, depth = 14, rr = 0) => subs.push(T.place(T.box([x - w / 2, y - h / 2, zc - depth / 2], [x + w / 2, y + h / 2, zc + depth / 2]), F));
  const zr = P.MODULE_REAR;
  // C1 rear wall (R frame of C1): USB3 exit of C1, XT30 panel mount, Pico USB, vents
  const R1 = c1.F.R;
  const usb1 = V.toLocal(R1, V.toWorld(c1.F.K, [3, -6, zr]));
  thru(R1, usb1[0], usb1[1], 22, 13, zr - 2);
  thru(R1, -38, -26, 15.5, 8.5, zr - 2);                              // XT30 panel-mount body
  for (const dx of [-11, 11]) subs.push(T.place(T.cyl(1.4, zr - 10, zr + 6, 12, -38 + dx, -26), R1));
  const picoUsb = V.toLocal(R1, ctrlPt(CF, 95, 15.4, 12.0));
  thru(R1, picoUsb[0], picoUsb[1], 13, 9, zr - 2, 30);
  for (let k = 0; k < 7; k++) thru(R1, -36 + 12 * k, 40, 4, 22, zr - 2);   // vents (upper rear)
  // C2 rear (K frame of C2): USB3 exit + vents
  const usb2 = [3, -6];
  thru(c2.F.K, usb2[0], usb2[1], 22, 13, zr - 2);
  for (let k = 0; k < 3; k++) thru(c2.F.K, -16 + 8 * k, 12, 3.5, 14, zr - 2);
  return T.union(subs);
}

export function baseFeatures(T, CF) {
  const add = [], sub = [];
  const yF = P.FLOOR_Y, yT = P.FLOOR_Y + P.FLOOR_T;
  // feet: boss + M6 heat-set insert from below
  for (const [x, z] of P.FEET) {
    add.push(T.place(T.cyl(P.FOOT.BOSS_D / 2, 0, P.FOOT.BOSS_H, 32), V.frame([x, yF, z], [1, 0, 0], [0, 0, -1], [0, 1, 0])));
    sub.push(T.place(T.cyl(P.FOOT.INSERT_D / 2, -1, P.FOOT.INSERT_L, 32), V.frame([x, yF, z], [1, 0, 0], [0, 0, -1], [0, 1, 0])));
  }
  // bubble level pocket on the platform top
  const [bx, bz] = P.BUBBLE.XZ;
  add.push(T.place(T.cyl(P.BUBBLE.D / 2 + 4, 0, P.ARM_Y - yF, 32), V.frame([bx, yF, bz], [1, 0, 0], [0, 0, -1], [0, 1, 0])));
  sub.push(T.place(T.cyl(P.BUBBLE.D / 2, P.ARM_Y - yF - P.BUBBLE.DEPTH, P.ARM_Y - yF + 5, 32), V.frame([bx, yF, bz], [1, 0, 0], [0, 0, -1], [0, 1, 0])));
  // target-line sight groove (V, 1.5 deep) parallel to X, and a notch pointing at the ball
  const g = P.SIGHT;
  const vgroove = (a, b) => { const d = V.sub(b, a); const F = V.frameZ(a, d, [0, 1, 0]);
    return T.place(T.box([-1.5, -1.5, 0], [1.5, 1.5, V.len(d)]).rotate([0, 0, 45]), F); };
  sub.push(vgroove([g.X0, P.ARM_Y, g.Z], [g.X1, P.ARM_Y, g.Z]));
  const ref = [g.REF_X, P.ARM_Y, g.Z];
  const toBall = V.norm([P.BALL[0] - ref[0], 0, P.BALL[2] - ref[2]]);
  sub.push(vgroove(ref, V.add(ref, V.mul(toBall, g.NOTCH_L))));
  // controller standoffs with M3 inserts
  for (const [hx, hy] of P.CTRL.HOLES) {
    const p = ctrlPt(CF, hx, hy, 0); const base = [p[0], yF + 1, p[2]];
    add.push(T.place(T.cyl(3.6, 0, p[1] - yF - 1, 24), V.frame(base, [1, 0, 0], [0, 0, -1], [0, 1, 0])));
    sub.push(T.place(T.cyl(P.FLANGE.INSERT_D / 2, p[1] - yF - 1 - 5.5, p[1] - yF, 16), V.frame(base, [1, 0, 0], [0, 0, -1], [0, 1, 0])));
  }
  return { add: T.union(add), sub: T.union(sub) };
}

// bench anchors: boss from a plate's outer face to the shell skin, M4 screw from outside into a
// tapped hole in the aluminium plate
export function benchAnchors(T, bench, outer) {
  const add = [], sub = [], pts = [];
  const BF = bench.BF; const out = V.mul(BF.ez, -1);
  for (const a of bench.anchors) {
    const zFace = (a.plate === 'spine' ? bench.zSpine : bench.zCam);
    const p = V.toWorld(BF, [a.p[0], a.p[1], zFace]);
    const hits = outer.rayCast(p, V.add(p, V.mul(out, 80)));
    const d = hits.length ? hits[0].distance * 80 : 80;
    const F = V.frameZ(p, out);
    add.push(T.place(T.cyl(6.5, 0, d + 0.5, 28), F).intersect(outer));
    sub.push(T.place(T.cyl(2.25, -1, d + 5, 16), F), T.place(T.cyl(4.4, d - 3, d + 5, 20), F));
    pts.push({ ...a, world: p, wallDepth: d });
  }
  return { add: T.union(add), sub: T.union(sub), pts };
}
