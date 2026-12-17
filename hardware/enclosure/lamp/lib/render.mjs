// Tiny offline software rasterizer: orthographic camera, z-buffer, flat Lambert shading,
// optional alpha (blended after opaque pass), depth-tested 3D lines, 2x supersampling, PNG via pngjs.
import fs from 'node:fs';
import { PNG } from 'pngjs';
import { sub, cross, norm, dot } from './vec.mjs';

export function render({ items, lines = [], labels = [], eye, target, up = [0, 1, 0], width = 1200, height = 900,
  scale, file, bg = [250, 250, 252], light = [0.4, 0.8, 0.45], title = '' }) {
  const SS = 2, W = width * SS, H = height * SS;
  const fwd = norm(sub(target, eye)); const rx = norm(cross(fwd, up)); const uy = cross(rx, fwd);
  const L = norm(light);
  // auto scale: fit all opaque geometry
  if (!scale) {
    let mx = 0;
    for (const it of items) { const P = it.mesh.pos; for (let i = 0; i < P.length; i += 3) {
      const r = [P[i] - target[0], P[i + 1] - target[1], P[i + 2] - target[2]];
      mx = Math.max(mx, Math.abs(dot(r, rx)) / (width / height), Math.abs(dot(r, uy))); } }
    scale = (H / 2) / (mx * 1.08);
  } else scale *= SS;
  const proj = p => { const r = [p[0] - target[0], p[1] - target[1], p[2] - target[2]];
    return [W / 2 + dot(r, rx) * scale, H / 2 - dot(r, uy) * scale, dot(r, fwd)]; };
  const zb = new Float32Array(W * H).fill(Infinity);
  const col = new Float32Array(W * H * 3);
  for (let i = 0; i < W * H; i++) { col[3 * i] = bg[0]; col[3 * i + 1] = bg[1]; col[3 * i + 2] = bg[2]; }
  const raster = (it, pass) => {
    const P = it.mesh.pos, T = it.mesh.tri; const a = it.alpha ?? 1;
    if ((pass === 0) !== (a >= 1)) return;
    const pp = new Float32Array(P.length);
    for (let i = 0; i < P.length; i += 3) { const q = proj([P[i], P[i + 1], P[i + 2]]); pp[i] = q[0]; pp[i + 1] = q[1]; pp[i + 2] = q[2]; }
    for (let t = 0; t < T.length; t += 3) {
      const i0 = T[t] * 3, i1 = T[t + 1] * 3, i2 = T[t + 2] * 3;
      const n = norm(cross(sub([P[i1], P[i1 + 1], P[i1 + 2]], [P[i0], P[i0 + 1], P[i0 + 2]]), sub([P[i2], P[i2 + 1], P[i2 + 2]], [P[i0], P[i0 + 1], P[i0 + 2]])));
      if (!isFinite(n[0])) continue;
      const facing = dot(n, fwd); const nf = facing > 0 ? n.map(v => -v) : n;   // normal toward the viewer
      const key = Math.max(0, dot(nf, L)), head = Math.abs(facing);
      const sh = Math.min(1.08, 0.22 + 0.5 * key + 0.38 * head);
      const c = [it.color[0] * sh, it.color[1] * sh, it.color[2] * sh];
      const x0 = pp[i0], y0 = pp[i0 + 1], z0 = pp[i0 + 2], x1 = pp[i1], y1 = pp[i1 + 1], z1 = pp[i1 + 2], x2 = pp[i2], y2 = pp[i2 + 1], z2 = pp[i2 + 2];
      const minx = Math.max(0, Math.floor(Math.min(x0, x1, x2))), maxx = Math.min(W - 1, Math.ceil(Math.max(x0, x1, x2)));
      const miny = Math.max(0, Math.floor(Math.min(y0, y1, y2))), maxy = Math.min(H - 1, Math.ceil(Math.max(y0, y1, y2)));
      const area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0); if (Math.abs(area) < 1e-9) continue;
      for (let y = miny; y <= maxy; y++) for (let x = minx; x <= maxx; x++) {
        const px = x + 0.5, py = y + 0.5;
        const w0 = ((x1 - px) * (y2 - py) - (x2 - px) * (y1 - py)) / area;
        const w1 = ((x2 - px) * (y0 - py) - (x0 - px) * (y2 - py)) / area;
        const w2 = 1 - w0 - w1; if (w0 < 0 || w1 < 0 || w2 < 0) continue;
        const z = w0 * z0 + w1 * z1 + w2 * z2; const k = y * W + x;
        if (z >= zb[k]) continue;
        if (pass === 0) { zb[k] = z; col[3 * k] = c[0]; col[3 * k + 1] = c[1]; col[3 * k + 2] = c[2]; }
        else { col[3 * k] = col[3 * k] * (1 - a) + c[0] * a; col[3 * k + 1] = col[3 * k + 1] * (1 - a) + c[1] * a; col[3 * k + 2] = col[3 * k + 2] * (1 - a) + c[2] * a; }
      }
    }
  };
  for (const it of items) raster(it, 0);
  for (const it of items) raster(it, 1);
  // lines: depth tested against opaque, dashed where hidden
  for (const ln of lines) {
    const a = proj(ln.a), b = proj(ln.b); const n = Math.ceil(Math.hypot(b[0] - a[0], b[1] - a[1])) + 1;
    const wpx = (ln.width ?? 2) * SS;
    for (let i = 0; i <= n; i++) {
      const t = i / n; const x = a[0] + (b[0] - a[0]) * t, y = a[1] + (b[1] - a[1]) * t, z = a[2] + (b[2] - a[2]) * t;
      for (let dy = -wpx / 2; dy <= wpx / 2; dy++) for (let dx = -wpx / 2; dx <= wpx / 2; dx++) {
        const X = Math.round(x + dx), Y = Math.round(y + dy); if (X < 0 || Y < 0 || X >= W || Y >= H) continue;
        const k = Y * W + X; const hidden = z > zb[k] + 0.5;
        if (hidden && (Math.floor(i / (6 * SS)) % 2)) continue;
        const al = hidden ? 0.45 : 1;
        for (let c = 0; c < 3; c++) col[3 * k + c] = col[3 * k + c] * (1 - al) + ln.color[c] * al;
      }
    }
  }
  const png = new PNG({ width, height });
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    let r = 0, g = 0, bb = 0;
    for (let sy = 0; sy < SS; sy++) for (let sx = 0; sx < SS; sx++) { const k = (y * SS + sy) * W + x * SS + sx; r += col[3 * k]; g += col[3 * k + 1]; bb += col[3 * k + 2]; }
    const o = (y * width + x) * 4; const d = SS * SS;
    png.data[o] = r / d; png.data[o + 1] = g / d; png.data[o + 2] = bb / d; png.data[o + 3] = 255;
  }
  drawText(png, 10, 10, title, [20, 20, 20], 2);
  for (const lb of labels) { const q = proj(lb.p); drawText(png, Math.round(q[0] / SS) + 4, Math.round(q[1] / SS) - 4, lb.text, lb.color || [0, 0, 0], 2); }
  fs.writeFileSync(file, PNG.sync.write(png));
}

// 5x7 bitmap font (ASCII subset) so the previews can carry captions without extra deps.
const FONT = {
  'A': '0111010001100011111110001100011000110001', 'B': '1111010001100011111010001100011000111110', 'C': '0111010001100001000010000100001000101110',
  'D': '1111010001100011000110001100011000111110', 'E': '1111110000100001111010000100001000011111', 'F': '1111110000100001111010000100001000010000',
  'G': '0111010001100001011110001100011000101111', 'H': '1000110001100011111110001100011000110001', 'I': '0111000100001000010000100001000010001110',
  'J': '0011100010000100001000010100101001001100', 'K': '1000110010101001100010100100101000110001', 'L': '1000010000100001000010000100001000011111',
  'M': '1000111011101011010110001100011000110001', 'N': '1000110001110011010110011100011000110001', 'O': '0111010001100011000110001100011000101110',
  'P': '1111010001100011111010000100001000010000', 'Q': '0111010001100011000110101100100110101101', 'R': '1111010001100011111010100100101000110001',
  'S': '0111110000100000111000001000010000111110', 'T': '1111100100001000010000100001000010000100', 'U': '1000110001100011000110001100011000101110',
  'V': '1000110001100011000110001100010101000100', 'W': '1000110001100011010110101101011101110001', 'X': '1000110001010100010001010100011000110001',
  'Y': '1000110001010100010000100001000010000100', 'Z': '1111100001000100010001000100001000011111',
  '0': '0111010001100111010111001100011000101110', '1': '0010001100001000010000100001000010001110', '2': '0111010001000010001000100010001000011111',
  '3': '1111100010001000001000001000011000101110', '4': '0001000110010101001011111000100001000010', '5': '1111110000111100000100001000011000101110',
  '6': '0011001000100001111010001100011000101110', '7': '1111100001000100010001000010000100001000', '8': '0111010001100010111010001100011000101110',
  '9': '0111010001100010111100001000010001001100', '-': '0000000000000001111100000000000000000000', '.': '0000000000000000000000000000000110001100',
  ':': '0000001100011000000000000011000110000000', '(': '0001000100010000100001000010000010000010', ')': '0100000100000100001000010000100010001000',
  '/': '0000000001000100010001000100010000000000', '+': '0000000100001001111100100001000000000000', '=': '0000000000111110000011111000000000000000',
  ',': '0000000000000000000000000011000010001000', ' ': '0000000000000000000000000000000000000000', '>': '1000001000001000001000100010001000000000',
};
function drawText(png, x0, y0, s, c, k = 1) {
  let x = x0;
  for (const ch of String(s).toUpperCase()) {
    const g = FONT[ch] || FONT[' '];
    for (let r = 0; r < 8; r++) for (let q = 0; q < 5; q++) if (g[r * 5 + q] === '1')
      for (let a = 0; a < k; a++) for (let b = 0; b < k; b++) {
        const X = x + q * k + b, Y = y0 + r * k + a; if (X < 0 || Y < 0 || X >= png.width || Y >= png.height) continue;
        const o = (Y * png.width + X) * 4; png.data[o] = c[0]; png.data[o + 1] = c[1]; png.data[o + 2] = c[2];
      }
    x += 6 * k;
  }
}
