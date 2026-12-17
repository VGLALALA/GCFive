// Pure optics / layout maths (no solids): camera poses, layout trade-off scan, high-launch frame
// counts, club-approach frames, and a simple stereo triangulation error model (v1 vs this box).
import * as V from './vec.mjs';
import * as P from '../params.mjs';

export const FPX = P.F_MM * 1000 / P.PIX_UM;          // focal length in pixels (1250)
export const boxAxes = (psi = P.PSI) => { const t = V.rad(psi); return { u: [Math.cos(t), 0, -Math.sin(t)], y: [0, 1, 0], w: [Math.sin(t), 0, Math.cos(t)] }; };
export function lensPositions(psi = P.PSI, base = P.BASE, c1xz = P.C1_XZ, y = P.CAM_Y) {
  const { u } = boxAxes(psi); const c1 = [c1xz[0], y, c1xz[1]];
  return [c1, V.add(c1, V.mul(u, base))];
}

// Camera frames. f = viewing direction: the line to AIM, pitched up by `tilt` deg.
// R = ring frame (un-rolled, optionally clocked), K = camera/sensor frame (rolled).
// All: origin = lens front centre, x right, y up (as seen from behind), z BACKWARDS (= -f).
export function poseFrames(pos, tilt, roll, clock = 0, aim = P.AIM) {
  const f0 = V.norm(V.sub(aim, pos)); const r0 = V.norm(V.cross(f0, [0, 1, 0])); const u0 = V.cross(r0, f0);
  const t = V.rad(tilt); const f = V.norm(V.add(V.mul(f0, Math.cos(t)), V.mul(u0, Math.sin(t))));
  const r = V.norm(V.cross(f, [0, 1, 0])); const up = V.cross(r, f);
  const rot = a => { const q = V.rad(a); return [V.add(V.mul(r, Math.cos(q)), V.mul(up, Math.sin(q))), V.sub(V.mul(up, Math.cos(q)), V.mul(r, Math.sin(q)))]; };
  const [kx, ky] = rot(roll), [rx, ry] = rot(clock);
  return { f, R: V.frame(pos, rx, ry, V.mul(f, -1)), K: V.frame(pos, kx, ky, V.mul(f, -1)) };
}

// pixel coordinates (x right, y up, origin = image centre) of a world point, or null if behind
export function project(K, p) { const q = V.toLocal(K, p); if (q[2] > -1) return null; return [FPX * q[0] / -q[2], FPX * q[1] / -q[2], -q[2]]; }
function inView(K, p, rows, rWorld = 0, roiShift = 0) {
  const q = project(K, p); if (!q) return false; const m = FPX * rWorld / q[2];
  return Math.abs(q[0]) <= P.SENSOR_PX[0] / 2 - m && Math.abs(q[1] - roiShift) <= rows / 2 - m;
}

// ---------- shots
const G = [0, -9810, 0];
const ballAt = (v, vla, hla, t) => { const d = [Math.cos(V.rad(vla)) * Math.cos(V.rad(hla)), Math.sin(V.rad(vla)), Math.cos(V.rad(vla)) * Math.sin(V.rad(hla))];
  return V.add(V.add(P.BALL, V.mul(d, v * 1000 * t)), V.mul(G, 0.5 * t * t)); };
// time (s) the whole ball stays in view after impact (null if not even visible at rest)
function ballVisibleTime(K, rows, shot, roiShift = 0) {
  if (!inView(K, P.BALL, rows, P.BALL_R, roiShift)) return null;
  const dt = 2e-6; let t = 0;
  while (t < 0.1 && inView(K, ballAt(shot.v, shot.vla, shot.hla || 0, t + dt), rows, P.BALL_R, roiShift)) t += dt;
  return t;
}
// club approach: face reference points travelling +X at v over the last 100 mm before contact
// (face plane from X = -121.35 to X = -21.35). Returns visible travel (mm) for the worst point.
export const CLUB_PTS = [[0, 21.3, 0], [0, 45, 0], [0, 21.3, -30], [0, 21.3, 30], [0, 8, 0]];
function clubVisible(K, rows, roiShift = 0) {
  let worst = 1e9;
  for (const q of CLUB_PTS) { let vis = 0; for (let s = 0; s <= 100; s += 0.5) if (inView(K, [q[0] - 21.35 - s, q[1], q[2]], rows, 0, roiShift)) vis += 0.5; worst = Math.min(worst, vis); }
  return worst;
}
export const SHOTS = [{ name: 'wedge 25 m/s VLA 30', v: 25, vla: 30 }, { name: 'driver 70 m/s VLA 12', v: 70, vla: 12 }];

export function frameStudy(cams, { hlas = [-5, 0, 5], clubV = 45 } = {}) {
  // cams: [{name, K}] ; returns per mode (ROI / full) per camera: frames after impact per shot, club frames
  const out = {};
  for (const [mode, rows, fps] of [['ROI 640x320 @1180', P.ROI_PX[1], P.FPS.roi], ['full 640x480 @791', P.SENSOR_PX[1], P.FPS.full]]) {
    out[mode] = cams.map(c => {
      const r = { camera: c.name };
      for (const s of SHOTS) {
        let worst = null;
        for (const h of hlas) { const t = ballVisibleTime(c.K, rows, { ...s, hla: h }); if (t === null) { worst = null; break; } worst = worst === null ? t : Math.min(worst, t); }
        r[s.name] = worst === null ? 'ball at rest NOT fully in view' : { framesAfterImpact: Math.floor(worst * fps), avg: +(worst * fps).toFixed(1), visibleTravel_mm: +(worst * s.v * 1000).toFixed(0) };
      }
      const cv = clubVisible(c.K, rows);
      r['club 45 m/s, last 100 mm'] = { visibleTravel_mm: cv, frames: +(cv / (clubV * 1000 / fps)).toFixed(2), maxPossible: +(100 / (clubV * 1000 / fps)).toFixed(2) };
      const q = project(c.K, P.BALL); r.ballAtRest_px = [+q[0].toFixed(0), +q[1].toFixed(0)];
      return r;
    });
  }
  return out;
}

// ---------- triangulation error model (ESTIMATE): each camera measures the 2 angles perpendicular to its
// line of sight with sigma = noisePx / FPX rad; information matrix sum (I - d d^T) / (sigma*dist)^2.
export function triCov(camPos, p, noisePx = 0.3) {
  const I = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  for (const c of camPos) {
    const d = V.norm(V.sub(p, c)); const s = V.len(V.sub(p, c)) * noisePx / FPX;
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) I[i][j] += ((i === j ? 1 : 0) - d[i] * d[j]) / (s * s);
  }
  return inv3(I);
}
function inv3(m) {
  const [a, b, c] = m[0], [d, e, f] = m[1], [g, h, i] = m[2];
  const A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g; const det = a * A + b * B + c * C;
  return [[A / det, -(b * i - c * h) / det, (b * f - c * e) / det], [B / det, (a * i - c * g) / det, -(a * f - c * d) / det], [C / det, -(a * h - b * g) / det, (a * e - b * d) / det]];
}
const quad = (S, n) => { let s = 0; for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) s += n[i] * S[i][j] * n[j]; return s; };
// launch-angle precision: straight-line fit through N points spaced `step` mm along the flight
export function anglePrecision(camPos, shot, N, step, noisePx = 0.3) {
  const S = triCov(camPos, P.BALL, noisePx);
  const vla = V.rad(shot.vla); const nV = [-Math.sin(vla), Math.cos(vla), 0], nH = [0, 0, 1];
  const sV = Math.sqrt(quad(S, nV)), sH = Math.sqrt(quad(S, nH));
  const sxx = step * step * N * (N * N - 1) / 12;     // sum (x - mean)^2 for N points spaced `step`
  return { sigmaPerp_mm: { vertical: +sV.toFixed(3), lateralZ: +sH.toFixed(3) },
    HLA_deg: N >= 2 ? +V.deg(sH / Math.sqrt(sxx)).toFixed(3) : null, VLA_deg: N >= 2 ? +V.deg(sV / Math.sqrt(sxx)).toFixed(3) : null };
}
export function pointSigma(camPos, p = P.BALL, noisePx = 0.3) {
  const S = triCov(camPos, p, noisePx);
  return { X: +Math.sqrt(S[0][0]).toFixed(3), Y: +Math.sqrt(S[1][1]).toFixed(3), Z: +Math.sqrt(S[2][2]).toFixed(3) };
}

// ---------- layout trade-off: for each box yaw and baseline, the best C1 position (X >= 50) keeping
// both lenses 420-480 mm from the ball centre; convergence = angle between the two lines to AIM.
export function layoutScan() {
  const rows = [];
  for (const psi of [0, 5, 10, 12.5, 15, 17.5, 20, 25]) for (const base of [200, 230, 255, 280]) {
    const { u, w } = boxAxes(psi); let best = null;
    for (let x1 = 50; x1 <= 200; x1 += 1) for (let z1 = 250; z1 <= 520; z1 += 1) {
      const c1 = [x1, P.CAM_Y, z1], c2 = V.add(c1, V.mul(u, base));
      const d1 = V.len(V.sub(c1, P.BALL)), d2 = V.len(V.sub(c2, P.BALL));
      if (d1 < 420 || d1 > 480 || d2 < 420 || d2 > 480) continue;
      const a1 = V.sub(P.AIM, c1), a2 = V.sub(P.AIM, c2); const conv = V.angleBetween(a1, a2);
      if (!best || conv > best.conv) {
        const toe = a => V.angleBetween([a[0], 0, a[2]], V.mul(w, -1));
        best = { conv, c1, c2, d1, d2, toe: [toe(a1), toe(a2)] };
      }
    }
    rows.push(best ? { psi, base, convergenceDeg: +best.conv.toFixed(1), C1: best.c1.map(v => +v.toFixed(0)), C2: best.c2.map(v => +v.toFixed(0)),
      dist: [+best.d1.toFixed(0), +best.d2.toFixed(0)], toeInDeg: best.toe.map(v => +v.toFixed(1)) } : { psi, base, feasible: false });
  }
  // reference: box exactly parallel to the target line at Z = 400 (distance band violated)
  const par = [[75, 325], [60, 315]].map(([a, b]) => { const c1 = [a, P.CAM_Y, 400], c2 = [b, P.CAM_Y, 400];
    return { psi: 0, C1: c1, C2: c2, convergenceDeg: +V.angleBetween(V.sub(P.AIM, c1), V.sub(P.AIM, c2)).toFixed(1), dist: [+V.len(V.sub(c1, P.BALL)).toFixed(0), +V.len(V.sub(c2, P.BALL)).toFixed(0)], note: 'violates 420-480 mm' }; });
  return { rows, parallelReference: par };
}
