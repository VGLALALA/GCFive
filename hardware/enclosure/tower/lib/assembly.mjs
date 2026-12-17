// Places the two camera modules and builds the aluminium optical bench.
import * as V from './vec.mjs';
import * as P from '../params.mjs';
import { cameraFrames, lensLocal, cameraLocal, ringLocal, carrierLocal, bracketLocal, baffleLocalW, WZ, RING_Z, CAMZ, CARRIER } from './parts.mjs';

export function buildModules(T) {
  const n = V.norm(V.cross(V.sub(P.C1_POS, P.AIM), V.sub(P.C2_POS, P.AIM)));   // normal of the plane of both axes
  const m3 = V.mul(n, -1);                                                       // bench side (towards +X)
  const cams = [[P.C1_POS, P.C1_ROLL, P.RING.CLOCK[0]], [P.C2_POS, P.C2_ROLL, P.RING.CLOCK[1]]].map(([pos, roll, clock], i) => {
    const F = cameraFrames(pos, roll, clock);
    const mR = V.dirToLocal(F.R, m3).slice(0, 2), mK = V.dirToLocal(F.K, m3).slice(0, 2);
    const lens = lensLocal(T), cam = cameraLocal(T), ring = ringLocal(T);
    const carrier = carrierLocal(T, mR), bracket = bracketLocal(T, mK);
    const pk = (m) => T.place(m, F.K), pr = (m) => T.place(m, F.R), pw = (m) => T.place(m, F.W);
    // baffle: spider (W frame) + tube (R frame) trimmed by the window inner plane
    const tube = pr(T.tube(P.BAFFLE.ID / 2, P.BAFFLE.ID / 2 + P.BAFFLE.WALL, -30, RING_Z.front - P.BAFFLE.GAP_TO_RING))
      .intersect(pw(T.box([-80, -80, WZ.inner], [80, 80, 200])));
    const baffle = pw(baffleLocalW(T)).add(tube);
    const s = P.WIN.SIZE / 2;
    const window = pw(T.box([-s, -s, WZ.outer], [s, s, WZ.inner]));
    return {
      i, pos, F, f: F.f,
      lens: pk(lens.body), glass: pk(lens.glass), thumbs: pk(lens.screws), thumbSweep: pk(lens.sweep),
      cam: pk(cam.body), plugs: pk(cam.plugs.add(cam.gpioPlug)), camClear: pk(cam.clear),
      board: pr(ring.board), optics: pr(ring.optics), caps: pr(ring.caps), j1: pr(ring.j1.add(ring.plug)),
      carrier: pr(carrier.solid), carrierScrews: carrier.screws.map(p => V.toWorld(F.R, p)),
      bracket: pk(bracket.solid), bracketScrews: bracket.screws.map(p => V.toWorld(F.K, p)),
      baffle, window,
      usbExit: V.toWorld(F.K, [3, -6, CAMZ.clear1]), gpioExit: V.toWorld(F.K, [-7, 7, CAMZ.clear1]),
    };
  });
  return { n, m3, cams };
}

// ---- optical bench: everything lies in planes parallel to the plane of both optical axes -----------
// BF frame: origin = C1 lens front, x = e1 (towards C2), y = e2, z = n. Plates sit at z < 0 (towards +X world).
export function buildBench(T, mods) {
  const { n, cams } = mods;
  const e1 = V.norm(V.sub(P.C2_POS, P.C1_POS)); const e2 = V.cross(n, e1);
  const BF = V.frame(P.C1_POS, e1, e2, n);
  const to2 = p => { const l = V.toLocal(BF, p); return [l[0], l[1]]; };
  // zones that must lie on a camera plate (carrier foot + bracket pad screws, +margin)
  const zones = cams.map(c => [...c.carrierScrews, ...c.bracketScrews].map(to2));
  const bb = pts => { const xs = pts.map(p => p[0]), ys = pts.map(p => p[1]); return [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)]; };
  const zb = zones.map(bb);
  const yc = (zb[0][2] + zb[0][3] + zb[1][2] + zb[1][3]) / 4;
  const W2 = P.PLATE_STOCK[1] / 2;
  // camera plates: cover their zone +/-18 mm along e1
  const cp = zb.map(z => [z[0] - 18, z[1] + 18]);
  // spine: full 300 mm stock, centred between the two camera plates
  const mid = (cp[0][0] + cp[0][1] + cp[1][0] + cp[1][1]) / 4;
  const sp = [mid - P.PLATE_STOCK[0] / 2, mid + P.PLATE_STOCK[0] / 2];
  // camera plates extend inwards so that each overlaps the spine by BENCH_OVERLAP (bolted lap joint)
  cp[0][1] = Math.max(cp[0][1], sp[0] + P.BENCH_OVERLAP); cp[1][0] = Math.min(cp[1][0], sp[1] - P.BENCH_OVERLAP);
  const { CS } = T;
  const rect = (x0, x1) => CS.square([x1 - x0, 2 * W2]).translate([x0, yc - W2]);
  // keep-out around each ring/carrier (in-plane quadrilateral)
  const keep = cams.map(c => {
    const u = V.norm(V.dirToLocal(BF, V.mul(c.f, -1)).slice(0, 2).concat([0])).slice(0, 2);
    const w = [-u[1], u[0]]; const o = to2(c.pos); const K = P.RING_KEEPOUT;
    const pts = [[K.AX0, -K.LAT], [K.AX1, -K.LAT], [K.AX1, K.LAT], [K.AX0, K.LAT]].map(([a, l]) => [o[0] + u[0] * a + w[0] * l, o[1] + u[1] * a + w[1] * l]);
    return new CS([pts]);
  });
  // plates must also stay out of the zone in front of each window-clamp plane (bezel zone, grown by
  // wall + 2 mm clearance): project that 3D box, cut to each plate layer, onto the bench plane
  const g = P.WALL + 2, Hm = P.MODULE_HALF + 1 + g;
  const zLayers = [-P.BENCH_OFFSET - 2 * P.PLATE_T, -P.BENCH_OFFSET];
  const invBF = V.mat4(V.invert(BF));
  for (const c of cams) {
    const ez = T.place(T.box([-Hm, -Hm, WZ.front - 80], [Hm, Hm, WZ.cut + g]), c.F.W).transform(invBF)
      .intersect(T.box([-2000, -2000, zLayers[0] - 0.5], [2000, 2000, zLayers[1] + 0.5]));
    if (!ez.isEmpty()) keep.push(ez.project().hull());
  }
  const cut = cs => keep.reduce((acc, k) => acc.subtract(k), cs);
  const plates2D = { cam1: cut(rect(...cp[0])), cam2: cut(rect(...cp[1])), spine: cut(rect(...sp)) };
  const zCam = -P.BENCH_OFFSET - P.PLATE_T, zSpine = zCam - P.PLATE_T;
  // holes (2D, BF): carrier + bracket screws (M3), plate-to-spine (4x M4 in each overlap), tie holes
  const holes = { cam1: [], cam2: [], spine: [] };
  cams.forEach((c, i) => { for (const p of zones[i]) holes[i ? 'cam2' : 'cam1'].push({ p, d: 2.5, what: 'M3 tapped (ring carrier / camera bracket)' }); });
  // lap joints: 4x M4 spread over the real overlap (camera plate AND spine), >= 8 mm from edges and
  // >= 11 mm from other holes (farthest-point sampling on a 3 mm grid)
  const overlapArea = [];
  const busy = (p, list) => list.every(h => Math.hypot(h.p[0] - p[0], h.p[1] - p[1]) >= 11);
  ['cam1', 'cam2'].forEach((k) => {
    const ov = plates2D[k].intersect(plates2D.spine); overlapArea.push(+ov.area().toFixed(0));
    const ins = ov.offset(-8, 'Miter'); const b = ins.bounds(); const cand = [];
    for (let x = b.min[0]; x <= b.max[0]; x += 3) for (let y = b.min[1]; y <= b.max[1]; y += 3) cand.push([x, y]);
    const inside = cand.filter(p => pointIn(ins, p) && busy(p, holes[k]));
    const chosen = [];
    while (chosen.length < 4 && inside.length) {
      let best = null, bd = -1;
      for (const p of inside) { const d = chosen.length ? Math.min(...chosen.map(q => Math.hypot(q[0] - p[0], q[1] - p[1]))) : -Math.hypot(p[0] - b.min[0], p[1] - b.min[1]); if (d > bd) { bd = d; best = p; } }
      if (chosen.length && bd < 15) break;
      chosen.push(best);
    }
    for (const p of chosen) { holes[k].push({ p, d: 4.5, what: 'M4 bench joint (clearance)' }); holes.spine.push({ p, d: 3.3, what: 'M4 bench joint (tapped)' }); }
  });
  const inSpine = (p, m) => pointIn(plates2D.spine.offset(-m, 'Miter'), p);
  // shell anchors: nominal positions from params, nudged (<= 24 mm) to the nearest free spot
  const anchors = [];
  for (const a of P.ANCHORS) {
    let best = null;
    for (let r = 0; r <= 24 && !best; r += 3) for (let k = 0; k < (r ? 16 : 1) && !best; k++) {
      const p = [a.p[0] + r * Math.cos(k * Math.PI / 8), a.p[1] + r * Math.sin(k * Math.PI / 8)];
      if (inSpine(p, 7) && busy(p, holes[a.plate])) best = p;
    }
    if (best) { holes[a.plate].push({ p: best, d: 3.3, what: 'M4 tapped (shell anchor)' }); anchors.push({ plate: a.plate, p: best.map(v => +v.toFixed(1)) }); }
  }
  for (let x = sp[0] + 70; x < sp[1] - 60; x += 50) for (const dy of [-6, 6]) { const p = [x + dy, yc - W2 + 12]; if (inSpine(p, 6) && busy(p, holes.spine.filter(h => !h.what.startsWith('cable')))) holes.spine.push({ p, d: 4.0, what: 'cable tie' }); }
  const overl = overlapArea;
  const solid3 = (cs, z0, hl) => {
    let m = cs.extrude(P.PLATE_T).translate([0, 0, z0]);
    for (const h of hl) m = m.subtract(T.cyl(h.d / 2, z0 - 1, z0 + P.PLATE_T + 1, 20, h.p[0], h.p[1]));
    return T.place(m, BF);
  };
  const plates = {
    cam1: solid3(plates2D.cam1, zCam, holes.cam1),
    cam2: solid3(plates2D.cam2, zCam, holes.cam2),
    spine: solid3(plates2D.spine, zSpine, holes.spine),
  };
  return { BF, to2, plates2D, plates, holes, zCam, zSpine, yc, cp, sp, overl, zones, anchors };
}

// point-in-polygon for a CrossSection (even-odd over its contours)
export function pointIn(cs, p) {
  let inside = false;
  for (const poly of cs.toPolygons()) for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const a = poly[j], b = poly[i];
    if ((a[1] > p[1]) !== (b[1] > p[1]) && p[0] < (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1]) + a[0]) inside = !inside;
  }
  return inside;
}
