// Binary STL write + read-back manifold check (edge-use count) for manifold-3d meshes.
import fs from 'node:fs';
export function meshOf(m) {
  const mesh = m.getMesh();
  const np = mesh.numProp, vp = mesh.vertProperties, tv = mesh.triVerts;
  const nv = vp.length / np; const pos = new Float32Array(nv * 3);
  for (let i = 0; i < nv; i++) { pos[3 * i] = vp[np * i]; pos[3 * i + 1] = vp[np * i + 1]; pos[3 * i + 2] = vp[np * i + 2]; }
  return { pos, tri: new Uint32Array(tv) };
}
export function writeSTL(file, mesh, name = 'part') {
  const nt = mesh.tri.length / 3; const buf = Buffer.alloc(84 + 50 * nt);
  buf.write(('golf-lm enclosure ' + name).slice(0, 79), 0, 'ascii'); buf.writeUInt32LE(nt, 80);
  const P = mesh.pos, T = mesh.tri; let o = 84;
  for (let t = 0; t < nt; t++) {
    const a = T[3 * t] * 3, b = T[3 * t + 1] * 3, c = T[3 * t + 2] * 3;
    const ux = P[b] - P[a], uy = P[b + 1] - P[a + 1], uz = P[b + 2] - P[a + 2];
    const vx = P[c] - P[a], vy = P[c + 1] - P[a + 1], vz = P[c + 2] - P[a + 2];
    let nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx; const l = Math.hypot(nx, ny, nz) || 1;
    buf.writeFloatLE(nx / l, o); buf.writeFloatLE(ny / l, o + 4); buf.writeFloatLE(nz / l, o + 8); o += 12;
    for (const i of [a, b, c]) { buf.writeFloatLE(P[i], o); buf.writeFloatLE(P[i + 1], o + 4); buf.writeFloatLE(P[i + 2], o + 8); o += 12; }
    buf.writeUInt16LE(0, o); o += 2;
  }
  fs.writeFileSync(file, buf);
}
// Re-read an STL file, weld identical vertices, and check: every undirected edge used by exactly 2
// triangles, every directed edge exactly once (consistent orientation), signed volume > 0.
export function checkSTL(file) {
  const b = fs.readFileSync(file); const nt = b.readUInt32LE(80);
  const key = new Map(); const ids = new Uint32Array(nt * 3); const pts = [];
  let o = 84; let vol = 0; const mn = [1e9, 1e9, 1e9], mx = [-1e9, -1e9, -1e9];
  for (let t = 0; t < nt; t++) {
    o += 12; const tri = [];
    for (let k = 0; k < 3; k++) {
      const x = b.readFloatLE(o), y = b.readFloatLE(o + 4), z = b.readFloatLE(o + 8); o += 12;
      const s = x + ',' + y + ',' + z; let id = key.get(s);
      if (id === undefined) { id = pts.length; key.set(s, id); pts.push([x, y, z]); }
      ids[3 * t + k] = id; tri.push([x, y, z]);
      mn[0] = Math.min(mn[0], x); mn[1] = Math.min(mn[1], y); mn[2] = Math.min(mn[2], z);
      mx[0] = Math.max(mx[0], x); mx[1] = Math.max(mx[1], y); mx[2] = Math.max(mx[2], z);
    }
    o += 2;
    const [p, q, r] = tri;
    vol += (p[0] * (q[1] * r[2] - q[2] * r[1]) - p[1] * (q[0] * r[2] - q[2] * r[0]) + p[2] * (q[0] * r[1] - q[1] * r[0])) / 6;
  }
  const und = new Map(), dir = new Map();
  for (let t = 0; t < nt; t++) for (let k = 0; k < 3; k++) {
    const a = ids[3 * t + k], c = ids[3 * t + (k + 1) % 3];
    const u = a < c ? a + '_' + c : c + '_' + a; und.set(u, (und.get(u) || 0) + 1);
    const d = a + '_' + c; dir.set(d, (dir.get(d) || 0) + 1);
  }
  let badU = 0, badD = 0, degenerate = 0;
  for (const v of und.values()) if (v !== 2) badU++;
  for (const v of dir.values()) if (v !== 1) badD++;
  for (let t = 0; t < nt; t++) { const a = ids[3 * t], c = ids[3 * t + 1], d = ids[3 * t + 2]; if (a === c || c === d || a === d) degenerate++; }
  return { triangles: nt, vertices: pts.length, edges: und.size, badEdgeUse: badU, badDirected: badD, degenerate,
    volume: vol, euler: pts.length - und.size + nt, size: mx.map((v, i) => v - mn[i]), min: mn, max: mx,
    manifold: badU === 0 && badD === 0 && degenerate === 0 && vol > 0 };
}
