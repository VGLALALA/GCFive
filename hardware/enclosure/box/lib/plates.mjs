// 1:1 SVG drawing of the aluminium bench plate (outline + holes), coordinates in plate frame
// (x along the box from the C1 end, y = depth from the front edge), plus plates.json.
import fs from 'node:fs';
import path from 'node:path';

export function writePlateDrawing(dir, plate) {
  const Lx = plate.u1 - plate.u0, Ly = plate.w1 - plate.w0, m = 10, W = Lx + 2 * m, H = Ly + 2 * m + 26;
  const tx = u => (u - plate.u0 + m), ty = w => (w - plate.w0 + m);      // y down = toward the rear (seen from ABOVE)
  let s = `<svg xmlns="http://www.w3.org/2000/svg" width="${W}mm" height="${H}mm" viewBox="0 0 ${W} ${H}">\n<rect x="0" y="0" width="${W}" height="${H}" fill="white"/>\n`;
  s += `<rect x="${m}" y="${m}" width="${Lx}" height="${Ly}" fill="none" stroke="black" stroke-width="0.3"/>\n`;
  const holes = plate.holes.map(h => ({ x: +(h.p[0] - plate.u0).toFixed(1), y: +(h.p[1] - plate.w0).toFixed(1), d: h.d, what: h.what }));
  for (const h of holes) {
    const cx = (h.x + m).toFixed(2), cy = (h.y + m).toFixed(2);
    const col = h.what.startsWith('access') ? 'blue' : 'red';
    s += `<circle cx="${cx}" cy="${cy}" r="${h.d / 2}" fill="none" stroke="${col}" stroke-width="0.25"/><path d="M${+cx - 2},${cy} h4 M${cx},${+cy - 2} v4" stroke="${col}" stroke-width="0.15"/>`;
    const lab = h.what.startsWith('M6') ? 'M6' : h.what.startsWith('M4') ? 'M4' : h.what.startsWith('access') ? '7' : h.what.includes('countersunk') ? 'M3 csk' : 'M3';
    s += `<text x="${+cx + h.d / 2 + 0.8}" y="${+cy - 1.2}" font-size="2.2" fill="${col}" font-family="sans-serif">${lab}</text>\n`;
  }
  s += `<text x="${m}" y="${H - 14}" font-size="3.6" font-family="sans-serif">Bench plate, 6 mm aluminium (6061/5083), ${Lx} x ${Ly} mm, seen from ABOVE, front edge (window side) at the top. Print at 100 %.</text>\n`;
  s += `<text x="${m}" y="${H - 8}" font-size="3.2" font-family="sans-serif">M6/M4/M3 = drill tap size and tap; M3 csk = 3.4 through, 90 deg countersink from BELOW; blue 7 = 7 mm access hole (camera screws).</text>\n</svg>\n`;
  fs.writeFileSync(path.join(dir, 'plate_bench.svg'), s);
  fs.writeFileSync(path.join(dir, 'plates.json'), JSON.stringify({ size: [Lx, Ly, 6], origin: 'front-left corner seen from above (C1 end)', holes }, null, 1));
}
