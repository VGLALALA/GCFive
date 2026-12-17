// Camera modules (components + cradle + baffle + window), box frame, aluminium plate, controller.
import * as V from './vec.mjs';
import * as P from '../params.mjs';
import { poseFrames, lensPositions, boxAxes } from './optics.mjs';
import { lensLocal, cameraLocal, ringLocal, cradle, baffle, WZ, CAMZ, RING_Z } from './parts.mjs';

export const PLATE_TOP = P.PLATE_Y0 + P.PLATE_T;

export function boxFrame() {
  const { u, y, w } = boxAxes(); const [c1] = lensPositions();
  const o = V.sub(V.add(c1, V.mul(u, P.BASE / 2)), V.add(V.mul(y, P.CAM_Y), V.mul(w, P.W_LENS)));
  return V.frame(o, u, y, w);
}

export function buildModules(T, BX) {
  const pos = lensPositions();
  return pos.map((p, i) => {
    const F = poseFrames(p, P.TILT, P.ROLL[i], P.RING.CLOCK[i]);
    F.W = V.frame(p, BX.ex, BX.ey, BX.ez);
    // window centre: where the optical axis crosses the spoke plane (W frame x, y)
    const zc = WZ.blk + 1; const t = zc / V.dot(F.f, BX.ez);   // both negative -> t > 0 (in front of the lens)
    const pc = V.add(p, V.mul(F.f, t)); const lc = V.toLocal(F.W, pc);
    const c = { i, pos: p, F, f: F.f, winC: [lc[0], lc[1]] };
    const lens = lensLocal(T), cam = cameraLocal(T), ring = ringLocal(T);
    const pk = m => T.place(m, F.K), pr = m => T.place(m, F.R), pw = m => T.place(m.translate([c.winC[0], c.winC[1], 0]), F.W);
    Object.assign(c, {
      lens: pk(lens.body), filter: pk(lens.filter), glass: pk(lens.glass), thumbs: pk(lens.screws), thumbSweep: pk(lens.sweep),
      cam: pk(cam.body), plugs: pk(cam.plugs), camClear: pk(cam.clear),
      board: pr(ring.board), optics: pr(ring.optics), caps: pr(ring.caps), j1: pr(ring.j1),
      window: pw(T.box([-P.WIN.SIZE / 2, -P.WIN.SIZE / 2, WZ.wallIn], [P.WIN.SIZE / 2, P.WIN.SIZE / 2, WZ.winBack])),
      usbAxis: [V.toWorld(F.K, [3, -6.5, CAMZ.rear1]), V.mul(F.K.ez, 1)],
    });
    const cr = cradle(T, c, PLATE_TOP); c.cradle = cr.solid; c.camScrews = cr.camScrews; c.padPts = cr.padPts;
    c.baffle = baffle(T, c);
    return c;
  });
}

// local (box) coordinates of a world point / solid
export const toBX = (BX, p) => V.toLocal(BX, p);
export const solidToBX = (BX, m) => m.transform(V.mat4(V.invert(BX)));

// aluminium plate (box-local solid + 2D hole list in plate coordinates u, w)
export function buildPlate(T, BX, mods, ctrlHoles) {
  let u0 = 1e9, u1 = -1e9;
  for (const c of mods) { const b = solidToBX(BX, c.cradle).boundingBox(); u0 = Math.min(u0, b.min[0]); u1 = Math.max(u1, b.max[0]); }
  u0 -= P.PLATE_MARGIN_U; u1 += P.PLATE_MARGIN_U;
  u0 = Math.floor(u0); u1 = Math.ceil(u1);
  const [w0, w1] = P.PLATE_W; const holes = [];
  // cradle pad screws (countersunk from below), camera screw access channels
  for (const c of mods) {
    for (const p of c.padPts) { const l = toBX(BX, p); holes.push({ p: [l[0], l[2]], d: 3.4, what: 'M3 countersunk from below (cradle)' }); }
    for (const s of c.camScrews) { const t = (PLATE_TOP - s.top[1]) / s.dir[1]; const l = toBX(BX, V.add(s.top, V.mul(s.dir, t))); holes.push({ p: [l[0], l[2]], d: 7.0, what: 'access 7 (camera screw)' }); }
  }
  // feet (M6 tapped), shell screws (M4 tapped), controller standoffs (M3 tapped)
  const feet = P.FEET.map(([a, b]) => [a === 'left' ? u0 + P.FEET_INSET : a === 'right' ? u1 - P.FEET_INSET : a, b === 'front' ? w0 + P.FEET_INSET : w1 - P.FEET_INSET]);
  for (const f of feet) holes.push({ p: f, d: 5.0, what: 'M6 tapped (levelling foot)' });
  const shellScrews = []; for (const u of P.PLATE_SCREWS_U) for (const w of [w0 + 7, w1 - 7]) { shellScrews.push([u, w]); holes.push({ p: [u, w], d: 3.3, what: 'M4 tapped (shell, from below)' }); }
  for (const h of ctrlHoles) if (h[1] > w0 + 5 && h[1] < w1 - 5) holes.push({ p: h, d: 2.5, what: 'M3 tapped (controller standoff)' });
  let solid = T.box([u0, P.PLATE_Y0, w0], [u1, PLATE_TOP, w1]);
  for (const h of holes) solid = solid.subtract(T.place(T.cyl(h.d / 2, -1, P.PLATE_T + 1, 24), V.frame([h.p[0], P.PLATE_Y0, h.p[1]], [1, 0, 0], [0, 0, -1], [0, 1, 0])));
  return { local: solid, world: T.place(solid, BX), u0, u1, w0, w1, holes, feet, shellScrews };
}

// controller board frame (box-local): board x (100) runs toward the rear, board y (70) along -u
export function controllerLocal(T, w0) {
  const C = P.CTRL; const y = C.STANDOFF_Y;
  const F = V.frame([C.H / 2, y, w0], [0, 0, 1], [0, 1, 0], [-1, 0, 0]);   // local x->w, y up, z(by)->-u
  const board = T.box([0, 0, 0], [C.W, 1.6, C.H]);
  const pico = T.box([39.5, 1.6, 15.4 - 10.5], [90.5, 1.6 + 10.5, 15.4 + 10.5]);
  const usb = T.box([88, 10, 15.4 - 4], [92.5, 13, 15.4 + 4]);
  const jst = T.box([5, 1.6, 58], [92, 1.6 + 9, 70]);
  const xt30 = T.box([3, 1.6, 27], [14, 1.6 + 8, 39]);
  const solid = T.place(T.union([board, pico, usb, jst, xt30]), F);
  const holes = C.HOLES.map(([bx, by]) => { const p = V.toWorld(F, [bx, 0, by]); return [p[0], p[2]]; });
  return { solid, F, holes, usb: V.toWorld(F, [92.5, 11.5, 15.4]) };
}
