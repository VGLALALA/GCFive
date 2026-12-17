// 1:1 SVG drawings of the aluminium bench plates (outline + holes) for cutting/drilling templates.
import fs from 'node:fs';
import path from 'node:path';

export function writePlateDrawings(dir, bench) {   // bench = { plates2D, holes }
  const summary = {};
  for (const k of Object.keys(bench.plates2D)) {
    // rotate so the plate's narrowest width is vertical (fits the 80 mm stock width)
    const raw = bench.plates2D[k].toPolygons().flat(); let best = { w: 1e9, a: 0 };
    for (let a = 0; a < 180; a += 0.5) { const t = a * Math.PI / 180, c = Math.cos(t), sn = Math.sin(t); let v0 = 1e9, v1 = -1e9;
      for (const [x, y] of raw) { const v = sn * x + c * y; v0 = Math.min(v0, v); v1 = Math.max(v1, v); } if (v1 - v0 < best.w) best = { w: v1 - v0, a }; }
    const t = best.a * Math.PI / 180, c = Math.cos(t), sn = Math.sin(t); const rot = p => [c * p[0] - sn * p[1], sn * p[0] + c * p[1]];
    const polys = bench.plates2D[k].toPolygons().map(poly => poly.map(rot));
    bench = { ...bench, holes: { ...bench.holes, [k]: bench.holes[k].map(h => ({ ...h, p: rot(h.p) })) } };
    const pts = polys.flat(); const x0 = Math.min(...pts.map(p => p[0])), y0 = Math.min(...pts.map(p => p[1]));
    const x1 = Math.max(...pts.map(p => p[0])), y1 = Math.max(...pts.map(p => p[1]));
    const m = 10, W = x1 - x0 + 2 * m, H = y1 - y0 + 2 * m + 20;
    const tx = p => (p[0] - x0 + m).toFixed(2), ty = p => (y1 - p[1] + m).toFixed(2);   // flip y (SVG down)
    let s = `<svg xmlns="http://www.w3.org/2000/svg" width="${W}mm" height="${H}mm" viewBox="0 0 ${W} ${H}">\n`;
    s += `<rect x="0" y="0" width="${W}" height="${H}" fill="white"/>\n`;
    for (const poly of polys) s += `<polygon points="${poly.map(p => tx(p) + ',' + ty(p)).join(' ')}" fill="none" stroke="black" stroke-width="0.3"/>\n`;
    const holes = bench.holes[k].map(h => ({ x: +(h.p[0] - x0).toFixed(1), y: +(h.p[1] - y0).toFixed(1), d: h.d, what: h.what, edgeDist: +edgeDist(polys, h.p).toFixed(1) }));
    for (const h of bench.holes[k]) {
      s += `<circle cx="${tx(h.p)}" cy="${ty(h.p)}" r="${h.d / 2}" fill="none" stroke="red" stroke-width="0.25"/>`;
      s += `<path d="M${+tx(h.p) - 2},${ty(h.p)} h4 M${tx(h.p)},${+ty(h.p) - 2} v4" stroke="red" stroke-width="0.15"/>`;
      s += `<text x="${+tx(h.p) + 2.5}" y="${+ty(h.p) - 2}" font-size="2.2" fill="red" font-family="sans-serif">${h.what.includes("tapped") ? (h.what.startsWith("M3") ? "M3 tap" : "M4 tap") : ("D" + h.d)}</text>\n`;
    }
    s += `<text x="${m}" y="${H - 6}" font-size="4" font-family="sans-serif">${k} plate, 6 mm Al, 1:1 (print at 100%), seen from the tube side (+w). Outline ${(x1 - x0).toFixed(1)} x ${(y1 - y0).toFixed(1)} mm. Red = holes (see README).</text>\n</svg>\n`;
    fs.writeFileSync(path.join(dir, `plate_${k}.svg`), s);
    summary[k] = { rotationDeg: best.a, bbox: [+(x1 - x0).toFixed(1), +(y1 - y0).toFixed(1)], outline: polys.map(poly => poly.map(p => [+(p[0] - x0).toFixed(1), +(p[1] - y0).toFixed(1)])), holes };
  }
  fs.writeFileSync(path.join(dir, 'plates.json'), JSON.stringify(summary, null, 1));
}

// signed distance from point to the polygon set boundary (+ inside, - outside)
function edgeDist(polys, p) {
  let inside = false, dmin = 1e9;
  for (const poly of polys) for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const a = poly[j], b = poly[i];
    if ((a[1] > p[1]) !== (b[1] > p[1]) && p[0] < (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1]) + a[0]) inside = !inside;
    const dx = b[0] - a[0], dy = b[1] - a[1]; const t = Math.max(0, Math.min(1, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / (dx * dx + dy * dy)));
    dmin = Math.min(dmin, Math.hypot(p[0] - a[0] - t * dx, p[1] - a[1] - t * dy));
  }
  return inside ? dmin : -dmin;
}
