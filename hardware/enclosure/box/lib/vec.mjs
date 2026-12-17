// Small 3-vector / frame helpers (plain arrays, mm).
export const add = (a, b) => a.map((v, i) => v + b[i]);
export const sub = (a, b) => a.map((v, i) => v - b[i]);
export const mul = (a, s) => a.map(v => v * s);
export const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
export const len = a => Math.hypot(a[0], a[1], a[2]);
export const norm = a => mul(a, 1 / len(a));
export const deg = r => r * 180 / Math.PI;
export const rad = d => d * Math.PI / 180;
export const angleBetween = (a, b) => deg(Math.acos(Math.max(-1, Math.min(1, dot(norm(a), norm(b))))));
// Frame: origin o and orthonormal axes ex, ey, ez. Local point -> world.
export const frame = (o, ex, ey, ez) => ({ o, ex, ey, ez });
export const toWorld = (F, p) => add(F.o, add(add(mul(F.ex, p[0]), mul(F.ey, p[1])), mul(F.ez, p[2])));
export const dirToWorld = (F, d) => add(add(mul(F.ex, d[0]), mul(F.ey, d[1])), mul(F.ez, d[2]));
export const toLocal = (F, p) => { const r = sub(p, F.o); return [dot(r, F.ex), dot(r, F.ey), dot(r, F.ez)]; };
export const dirToLocal = (F, d) => [dot(d, F.ex), dot(d, F.ey), dot(d, F.ez)];
// column-major 4x4 for manifold-3d (local -> world)
export const mat4 = F => [...F.ex, 0, ...F.ey, 0, ...F.ez, 0, ...F.o, 1];
// compose: frame G expressed in frame F's local coordinates -> world frame
export const compose = (F, G) => frame(toWorld(F, G.o), dirToWorld(F, G.ex), dirToWorld(F, G.ey), dirToWorld(F, G.ez));
export const invert = F => frame(mul([dot(F.o, F.ex), dot(F.o, F.ey), dot(F.o, F.ez)], -1),
  [F.ex[0], F.ey[0], F.ez[0]], [F.ex[1], F.ey[1], F.ez[1]], [F.ex[2], F.ey[2], F.ez[2]]);
// frame whose +z is the given direction (x chosen perpendicular, stable)
export function frameZ(o, z, hint = [0, 1, 0]) {
  const ez = norm(z);
  let h = Math.abs(dot(hint, ez)) > 0.95 ? [1, 0, 0] : hint;
  const ex = norm(cross(h, ez)); const ey = cross(ez, ex);
  return frame(o, ex, ey, ez);
}
