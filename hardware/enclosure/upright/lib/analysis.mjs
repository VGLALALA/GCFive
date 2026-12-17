// Pure-math stereo analysis (no geometry kernel): pinhole projection, frame counts, roll sensitivity,
// Monte-Carlo triangulation precision. Everything here is an ESTIMATE from an ideal pinhole model.
import * as V from './vec.mjs';
import * as P from '../params.mjs';
import { cameraFrames } from './parts.mjs';

const FPX = P.F_MM * 1000 / P.PIX_UM;   // focal length in pixels (5 mm / 4 um = 1250 px)

export function makeCam(pos, roll) {
  const F = cameraFrames(pos, roll, 0);
  return { pos, roll, K: F.K, f: F.f };
}
// rotate a camera about its own optical axis by d degrees (simulated mounting error)
function rolled(cam, d) { return makeCam(cam.pos, cam.roll + d); }

// world point -> pixel (u right, v up, origin at sensor centre); null if behind
export function project(cam, p) {
  const l = V.toLocal(cam.K, p); if (l[2] >= -1) return null;
  return [FPX * l[0] / -l[2], FPX * l[1] / -l[2]];
}
// pixel -> world ray direction
function ray(cam, uv) { return V.norm(V.dirToWorld(cam.K, [uv[0], uv[1], -FPX])); }
// midpoint triangulation of two rays
function tri(c1, d1, c2, d2) {
  const w0 = V.sub(c1, c2); const a = V.dot(d1, d1), b = V.dot(d1, d2), c = V.dot(d2, d2), d = V.dot(d1, w0), e = V.dot(d2, w0);
  const den = a * c - b * b; const s = (b * e - c * d) / den, t = (a * e - b * d) / den;
  return V.mul(V.add(V.add(c1, V.mul(d1, s)), V.add(c2, V.mul(d2, t))), 0.5);
}
function inView(cam, p, roi, marginPx = 0) {
  const uv = project(cam, p); if (!uv) return false;
  return Math.abs(uv[0]) <= roi[0] / 2 - marginPx && Math.abs(uv[1]) <= roi[1] / 2 - marginPx;
}
const ballRadiusPx = (cam, p) => FPX * P.BALL_R / V.len(V.sub(p, cam.pos));

// ball centre position t seconds after impact (straight line, gravity/drag negligible over a few ms)
const ballAt = (speed, vla, hla, t) => V.add(P.BALL, V.mul([Math.cos(V.rad(vla)) * Math.cos(V.rad(hla)), Math.sin(V.rad(vla)), Math.cos(V.rad(vla)) * Math.sin(V.rad(hla))], speed * 1000 * t));

// frames after impact in which the ball is (a) fully inside the image, (b) at least its centre inside.
// The exposure phase relative to impact is unknown: report min / mean / max over 100 phases.
export function frameCounts(cams, shots, modes) {
  const out = [];
  for (const sh of shots) for (const md of modes) {
    const row = { shot: sh.name, speed_mps: sh.speed, vla: sh.vla, mode: md.name, fps: md.fps };
    for (const cam of cams) {
      const stats = { full: [], centre: [] };
      for (let ph = 0; ph < 100; ph++) {
        let nf = 0, nc = 0;
        for (let k = 0; k < 200; k++) {
          const t = (k + ph / 100) / md.fps; const p = ballAt(sh.speed, sh.vla, 0, t);
          if (inView(cam, p, md.roi, ballRadiusPx(cam, p))) nf++;
          if (inView(cam, p, md.roi)) nc++;
        }
        stats.full.push(nf); stats.centre.push(nc);
      }
      const s = a => ({ min: Math.min(...a), mean: +(a.reduce((x, y) => x + y, 0) / a.length).toFixed(2), max: Math.max(...a) });
      row[cam.name] = { ballFullyInView: s(stats.full), ballCentreInView: s(stats.centre) };
    }
    out.push(row);
  }
  return out;
}

// club approach: head (reference point at ball-centre height) moving along +X at clubSpeed,
// last 100 mm before contact; frames in which that point is inside each camera's image
export function clubFrames(cams, modes, speed = 45, approach = 100) {
  const dur = approach / (speed * 1000);
  return modes.map(md => {
    const row = { mode: md.name, fps: md.fps, approachWindow_ms: +(dur * 1000).toFixed(2), idealFrames: +(dur * md.fps).toFixed(2) };
    for (const cam of cams) {
      const counts = [];
      for (let ph = 0; ph < 100; ph++) {
        let n = 0;
        for (let k = 0; k < 50; k++) {
          const t = (k + ph / 100) / md.fps; if (t > dur) break;
          const p = [-approach + speed * 1000 * t - P.BALL_R, P.BALL[1], 0];   // club face leading edge reaches the ball's back at t = dur
          if (inView(cam, p, md.roi)) n++;
        }
        counts.push(n);
      }
      row[cam.name] = { min: Math.min(...counts), max: Math.max(...counts), mean: +(counts.reduce((a, b) => a + b, 0) / counts.length).toFixed(2) };
      // is the whole approach segment (x = -100-R .. -R) inside the image?
      row[cam.name].segmentFullyInView = [0, 0.25, 0.5, 0.75, 1].every(s => inView(cam, [-approach - P.BALL_R + s * approach, P.BALL[1], 0], md.roi));
    }
    return row;
  });
}

// HLA / VLA from a straight-line fit through triangulated points
function launchAngles(pts) {
  const n = pts.length; const m = [0, 1, 2].map(i => pts.reduce((s, p) => s + p[i], 0) / n);
  // principal direction (power iteration on the scatter matrix)
  const S = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  for (const p of pts) { const d = V.sub(p, m); for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) S[i][j] += d[i] * d[j]; }
  let v = V.sub(pts[n - 1], pts[0]);
  for (let k = 0; k < 50; k++) v = V.norm([0, 1, 2].map(i => S[i][0] * v[0] + S[i][1] * v[1] + S[i][2] * v[2]));
  if (v[0] < 0) v = V.mul(v, -1);
  return { hla: V.deg(Math.atan2(v[2], v[0])), vla: V.deg(Math.asin(v[1])) };
}
function gauss(rnd) { let u = 0, v = 0; while (u === 0) u = rnd(); v = rnd(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }

// trajectory sample points: ball positions every `step` mm over the first `len` mm of flight
const samplePath = (vla, hla, len = 150, step = 25) => { const o = []; for (let s = 0; s <= len + 1e-6; s += step) o.push(ballAt(1, vla, hla, s / 1000)); return o; };

// Monte-Carlo: 0.3 px (1 sigma) centroid noise in both cameras -> std of HLA, VLA and single-point 3D error
export function precision(c1, c2, { sigma = 0.3, vla = 12, trials = 4000, seed = 12345 } = {}) {
  let s = seed; const rnd = () => (s = (s * 16807) % 2147483647) / 2147483647;
  const pts = samplePath(vla, 0);
  const hl = [], vl = [], e3 = [[], [], []];
  for (let k = 0; k < trials; k++) {
    const est = pts.map(p => {
      const a = project(c1, p), b = project(c2, p);
      const an = [a[0] + sigma * gauss(rnd), a[1] + sigma * gauss(rnd)], bn = [b[0] + sigma * gauss(rnd), b[1] + sigma * gauss(rnd)];
      return tri(c1.pos, ray(c1, an), c2.pos, ray(c2, bn));
    });
    const la = launchAngles(est); hl.push(la.hla); vl.push(la.vla - vla);
    const d = V.sub(est[0], pts[0]); for (let i = 0; i < 3; i++) e3[i].push(d[i]);
  }
  const sd = a => { const m = a.reduce((x, y) => x + y, 0) / a.length; return Math.sqrt(a.reduce((x, y) => x + (y - m) ** 2, 0) / a.length); };
  return { sigmaPx: sigma, pathPoints: pts.length, pathLength_mm: 150, hlaStd_deg: +sd(hl).toFixed(3), vlaStd_deg: +sd(vl).toFixed(3),
    pointStd_mm: { x: +sd(e3[0]).toFixed(3), y: +sd(e3[1]).toFixed(3), z: +sd(e3[2]).toFixed(3) } };
}

// systematic error from an un-modelled roll of one camera (calibrated nominal, real camera rolled by d)
export function rollSensitivity(c1, c2, which, d = 0.1, vla = 12) {
  const real1 = which === 1 ? rolled(c1, d) : c1, real2 = which === 2 ? rolled(c2, d) : c2;
  const pts = samplePath(vla, 0);
  const est = pts.map(p => tri(c1.pos, ray(c1, project(real1, p)), c2.pos, ray(c2, project(real2, p))));
  const la = launchAngles(est);
  return { camera: 'C' + which, rollError_deg: d, hlaError_deg: +la.hla.toFixed(3), vlaError_deg: +(la.vla - vla).toFixed(3) };
}
