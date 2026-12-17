// The printed box, built in BOX-LOCAL coordinates (x = u along the box, y = up, z = w toward the rear,
// z = 0 = outer front face). Rounded box = hull of (rectangle core (+) horizontal disc (+) sphere), so the
// inner cavity is an exact inward offset on the sides and edges.
import * as V from './vec.mjs';
import * as P from '../params.mjs';
import { WZ } from './parts.mjs';
import { PLATE_TOP } from './assembly.mjs';

const SPH = (() => { const o = []; for (let i = 0; i <= 6; i++) { const th = Math.PI * i / 6; const n = (i === 0 || i === 6) ? 1 : 12;
  for (let j = 0; j < n; j++) { const ph = 2 * Math.PI * j / 12; o.push([Math.sin(th) * Math.cos(ph), Math.cos(th), Math.sin(th) * Math.sin(ph)]); } } return o; })();
export function roundedBox(T, x0, x1, y0, y1, z0, z1, rv, re) {
  const pts = []; const d = rv - re;
  for (const cx of [x0 + rv, x1 - rv]) for (const cz of [z0 + rv, z1 - rv]) for (const cy of [y0 + re, y1 - re])
    for (let k = 0; k < 24; k++) { const a = 2 * Math.PI * k / 24; const bx = cx + d * Math.cos(a), bz = cz + d * Math.sin(a);
      for (const s of SPH) pts.push([bx + re * s[0], cy + re * s[1], bz + re * s[2]]); }
  return T.hullPts(pts);
}
// vertical cylinder at (x, z) from y0 to y1 (box-local)
const vcyl = (T, r, x, z, y0, y1, seg = 32) => T.cyl(r, 0, y1 - y0, seg).rotate([-90, 0, 0]).translate([x, y0, z]);
// cylinder along +z (w) at (x, y) from z0 to z1
const zcyl = (T, r, x, y, z0, z1, seg = 48) => T.cyl(r, z0, z1, seg, x, y);

export function dims(kfLocalBB) {
  const U0 = Math.floor(kfLocalBB.min[0] - P.CLEAR), U1 = Math.ceil(kfLocalBB.max[0] + P.CLEAR);
  const WR = Math.ceil(kfLocalBB.max[2] + P.CLEAR);
  return { U0, U1, WR };
}

export function buildBox(T, { U0, U1, WR, TOP, mods, plate, ctrl }) {
  const t = P.WALL, yL = TOP - P.LID_H;
  const outer = roundedBox(T, U0 - t, U1 + t, P.FLOOR_Y, TOP, 0, WR + t, P.R_VERT, P.R_EDGE);
  const inner = roundedBox(T, U0, U1, P.FLOOR_Y + P.FLOOR_T, TOP - t, P.FRONT_WALL, WR, P.R_VERT - t, P.R_EDGE - t);
  const add = [], sub = [], lidSub = [], posts = [];
  const wl = z => P.W_LENS + z;                      // W-frame z -> box-local z
  // ---- windows
  const win = mods.map(c => { const uc = (c.i ? 1 : -1) * P.BASE / 2; return { x: uc + c.winC[0], y: P.CAM_Y + c.winC[1] }; });
  const blocks = [];
  for (const wv of win) {
    const B = P.BLOCK;
    blocks.push(T.rrect(B.HALF_U, B.HALF_Y, B.R, wl(WZ.wallIn) - 1, wl(WZ.blk)).translate([wv.x, wv.y, 0]));
    sub.push(zcyl(T, P.APERTURE_D / 2, wv.x, wv.y, -1, P.FRONT_WALL + 0.5, 96));
    sub.push(zcyl(T, P.TRIM.OD / 2 + 0.15, wv.x, wv.y, -1, P.TRIM.DEPTH, 96));
    const s = P.WIN.SIZE / 2 + P.WIN.POCKET_CLR;
    sub.push(T.box([wv.x - s, wv.y - s, P.FRONT_WALL - 0.01], [wv.x + s, wv.y + s, wl(WZ.blk) + 0.01]));
    for (const [sx, sy] of P.SPIDER.SCREWS) sub.push(zcyl(T, P.FLANGE.INSERT_D / 2, wv.x + sx, wv.y + sy, wl(WZ.blk) - 6, wl(WZ.blk) + 0.1, 16));
  }
  add.push(T.union(blocks).intersect(outer));
  // ---- lid screw posts (hang from the walls, cone underneath for printing)
  const ri = P.R_VERT - t;
  // [x, z, r]: countersinks stay on the flat part of the lid; every post is fused into a wall
  const postXZ = [[U0 + 11, WR - 11, 8.5], [U1 - 11, WR - 11, 8.5], [-25, WR - 7.5, 8], [25, WR - 7.5, 8], [-30, P.FRONT_WALL + 7.5, 8], [30, P.FRONT_WALL + 7.5, 8]];
  for (const [x, z, pr] of postXZ) {
    const ch = pr * 1.2;
    const p = vcyl(T, pr, x, z, yL - 12, yL).add(T.cone(0.6, pr, 0, ch, 32).rotate([-90, 0, 0]).translate([x, yL - 12 - ch, z]));
    posts.push({ x, z, r: pr }); add.push(p.intersect(outer));
    sub.push(vcyl(T, P.FLANGE.INSERT_D / 2, x, z, yL - 7, yL + 0.01, 16));
    lidSub.push(vcyl(T, P.FLANGE.CLEAR_D / 2, x, z, yL - 1, TOP + 1, 16), T.cone(P.FLANGE.CLEAR_D / 2, 3.4, 0, 1.8, 24).rotate([-90, 0, 0]).translate([x, TOP - 1.8, z]),
      vcyl(T, 3.4, x, z, TOP - 0.01, TOP + 1, 24));
  }
  // ---- floor: pads + screws to the plate, feet clearance, controller rear standoffs
  const yF = P.FLOOR_Y, yFt = P.FLOOR_Y + P.FLOOR_T;
  for (const [x, z] of plate.shellScrews) { add.push(vcyl(T, 7, x, z, yFt - 0.5, P.PLATE_Y0)); sub.push(vcyl(T, 2.25, x, z, yF - 1, P.PLATE_Y0 + 1, 16)); }
  for (const [x, z] of plate.feet) sub.push(vcyl(T, P.FOOT.FLOOR_HOLE / 2, x, z, yF - 1, yFt + 1));
  for (const [x, z] of ctrl.holes) if (z > plate.w1 + 4) { add.push(vcyl(T, 3.8, x, z, yFt - 0.5, P.CTRL.STANDOFF_Y)); sub.push(vcyl(T, 2.0, x, z, P.CTRL.STANDOFF_Y - 6, P.CTRL.STANDOFF_Y + 0.1, 16)); }
  // ---- rear wall cut-outs (rounded slots through the rear wall)
  const thruRear = (x, y, w, h, r = 2) => sub.push(T.rrect(w / 2, h / 2, r, WR - 3, WR + t + 3).translate([x, y, 0]));
  const usb = [];
  for (const c of mods) { const [o, d] = c.usbAxis; const ol = V.toLocal(mods.BX, o), dl = V.dirToLocal(mods.BX, d);
    const k = (WR - ol[2]) / dl[2]; const hit = V.add(ol, V.mul(dl, k)); usb.push(hit); thruRear(hit[0], hit[1], 20, 16, 4); }
  const pu = ctrl.usb; thruRear(pu[0], pu[1], 14, 10, 3);
  const xt = [-55, 52]; thruRear(xt[0], xt[1], 15.8, 8.8, 1);
  for (const dx of [-11, 11]) sub.push(zcyl(T, 1.45, xt[0] + dx, xt[1], WR - 3, WR + t + 3, 16));
  for (let k = 0; k < 9; k++) thruRear(-48 + 12 * k, 100, 4, 26, 2);
  // ---- lid: bubble vial pocket (+ boss), target-line V-groove and ball-direction notch
  const [bu, bw] = P.BUBBLE.UW;
  add.push(vcyl(T, P.BUBBLE.D / 2 + 3.5, bu, bw, TOP - t - P.BUBBLE.DEPTH + 1.5, TOP - 1).intersect(outer));
  lidSub.push(vcyl(T, P.BUBBLE.D / 2, bu, bw, TOP - P.BUBBLE.DEPTH, TOP + 1));
  const groove = (a, b) => { const d = V.sub(b, a); const F = V.frameZ(a, d, [0, 1, 0]);
    return T.place(T.box([-1.3, -1.3, 0], [1.3, 1.3, V.len(d)]).rotate([0, 0, 45]), F); };
  const ref = [P.SIGHT.REF_UW[0], TOP, P.SIGHT.REF_UW[1]];
  const X = V.dirToLocal(mods.BX, [1, 0, 0]); const X0 = V.norm([X[0], 0, X[2]]);
  lidSub.push(groove(V.add(ref, V.mul(X0, -P.SIGHT.L / 2)), V.add(ref, V.mul(X0, P.SIGHT.L / 2))));
  const refW = V.toWorld(mods.BX, ref); const tb = V.dirToLocal(mods.BX, V.norm([P.BALL[0] - refW[0], 0, P.BALL[2] - refW[2]]));
  lidSub.push(groove(ref, V.add(ref, V.mul(tb, P.SIGHT.NOTCH_L))));
  // small cross at the reference point
  // ---- assemble
  let shell = outer.subtract(inner);
  shell = T.union([shell, ...add]);
  shell = shell.subtract(T.union(sub));
  const above = T.box([-3000, yL, -3000], [3000, 3000, 3000]);
  let lid = shell.intersect(above).subtract(T.union(lidSub));
  const tray = shell.subtract(above);
  // locating lip under the lid (inside the tray wall, 0.3 clearance), clear of posts and window blocks
  const lipO = roundedBox(T, U0 + 0.3, U1 - 0.3, yL - 30, TOP, P.FRONT_WALL + 0.3, WR - 0.3, ri - 0.3, 1);
  const lipI = roundedBox(T, U0 + 2.3, U1 - 2.3, yL - 31, TOP + 1, P.FRONT_WALL + 2.3, WR - 2.3, ri - 2.3, 0.5);
  let lip = lipO.subtract(lipI).intersect(T.box([-3000, yL - 4, -3000], [3000, TOP - t + 0.5, 3000]));
  lip = lip.subtract(T.union(posts.map(p => vcyl(T, p.r + 0.8, p.x, p.z, yL - 30, yL + 1))))
    .subtract(T.union(win.map(wv => T.rrect(P.BLOCK.HALF_U + 1, P.BLOCK.HALF_Y + 1, P.BLOCK.R, -1, wl(WZ.flange1) + 1).translate([wv.x, wv.y, 0]))));
  lid = lid.add(lip);
  // trim rings (black) in the counterbores
  const trims = win.map(wv => T.cyl(P.TRIM.OD / 2 - 0.1, 0, P.TRIM.H, 96).subtract(T.cyl(P.TRIM.ID / 2, -1, P.TRIM.H + 1, 96)).translate([wv.x, wv.y, 0]));
  return { outer, inner, shell, tray, lid, trims, yL, win, usb, posts };
}
