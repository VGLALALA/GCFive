// Export (print poses, STL + read-back manifold check), numeric checks, plate drawings, previews, report.
import fs from 'node:fs';
import path from 'node:path';
import * as V from './vec.mjs';
import * as P from '../params.mjs';
import { meshOf, writeSTL, checkSTL } from './stl.mjs';
import { runChecks } from './checks.mjs';
import { renderAll } from './previews.mjs';
import { writePlateDrawings } from './plates.mjs';
import { toPlane } from './skeleton.mjs';

function overhangArea(mesh) {
  const P_ = mesh.pos, Tr = mesh.tri; let a = 0;
  for (let t = 0; t < Tr.length; t += 3) {
    const i = Tr[t] * 3, j = Tr[t + 1] * 3, k = Tr[t + 2] * 3;
    const u = [P_[j] - P_[i], P_[j + 1] - P_[i + 1], P_[j + 2] - P_[i + 2]], v = [P_[k] - P_[i], P_[k + 1] - P_[i + 1], P_[k + 2] - P_[i + 2]];
    const n = V.cross(u, v); const A = V.len(n) / 2; if (A === 0) continue;
    if (n[2] / (2 * A) < -0.7072 && Math.min(P_[i + 2], P_[j + 2], P_[k + 2]) > 0.3) a += A;
  }
  return a / 100;
}
function printPose(solid, up) {
  const F0 = V.frameZ([0, 0, 0], up, Math.abs(up[1]) > 0.9 ? [1, 0, 0] : [0, 1, 0]);
  const loc = solid.transform(V.mat4(V.invert(F0)));
  const mesh = meshOf(loc); let best = null;
  for (let a = 0; a < 180; a += 1) {
    const t = a * Math.PI / 180, c = Math.cos(t), s = Math.sin(t);
    let x0 = 1e9, x1 = -1e9, y0 = 1e9, y1 = -1e9;
    for (let i = 0; i < mesh.pos.length; i += 3) { const x = c * mesh.pos[i] - s * mesh.pos[i + 1], y = s * mesh.pos[i] + c * mesh.pos[i + 1]; x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); }
    const w = x1 - x0, h = y1 - y0; const fits = Math.max(w, h) <= Math.max(P.BED[0], P.BED[1]) && Math.min(w, h) <= Math.min(P.BED[0], P.BED[1]);
    const score = (fits ? 0 : 1e6) + Math.max(w, h);
    if (!best || score < best.score) best = { score, a, fits };
  }
  const posed = loc.rotate([0, 0, best.a]); const bb = posed.boundingBox();
  const out = posed.translate([-bb.min[0], -bb.min[1], -bb.min[2]]);
  const size = [bb.max[0] - bb.min[0], bb.max[1] - bb.min[1], bb.max[2] - bb.min[2]];
  return { out, size, fits: best.fits && size[2] <= P.BED[2] };
}

export async function finish(ctx) {
  const { T, mods, sk, parts, ref, ctrl, log, HERE, STL, PRE } = ctx;
  const partReport = [];
  for (const p of parts) {
    const comps = p.solid.decompose();
    const pose = printPose(p.solid, p.up); pose.overhang = overhangArea(meshOf(pose.out));
    const file = path.join(STL, p.name + '.stl');
    writeSTL(file, meshOf(pose.out), p.name);
    const chk = checkSTL(file);
    partReport.push({ name: p.name, bodies: comps.length, printSize: pose.size.map(v => +v.toFixed(1)), fitsBed: pose.fits, printUpWorld: p.up.map(v => +v.toFixed(3)), overhang45_cm2: +pose.overhang.toFixed(1),
      manifold: chk.manifold, badEdgeUse: chk.badEdgeUse, badDirected: chk.badDirected, degenerate: chk.degenerate, triangles: chk.triangles,
      volume_cm3: +(chk.volume / 1000).toFixed(1), estMassPETG_g: Math.round(chk.volume / 1000 * 1.27 * 0.85), genus: p.solid.genus() });
    log('part', p.name, pose.size.map(v => v.toFixed(0)).join('x'), pose.fits ? 'fits' : 'DOES NOT FIT', chk.manifold ? 'manifold' : 'NOT MANIFOLD', 'bodies=' + comps.length);
  }
  // assembly preview STL (viewing only, world coordinates)
  const assembly = T.union([...parts.map(p => p.solid), ...ref.map(r => r.solid)]);
  writeSTL(path.join(STL, 'assembly_preview.stl'), meshOf(assembly), 'assembly_preview');
  const asmChk = checkSTL(path.join(STL, 'assembly_preview.stl'));
  log('assembly preview written');

  const report = { version: 'lamp v1', units: 'mm, deg, g' };
  Object.assign(report, runChecks({ T, mods, sk, parts, ref, ctrl }));
  delete report.units;
  const G = sk.G;
  report.lampGeometry = {
    planeDirection_s: P.PLANE_D.map(v => +v.toFixed(4)), planeLateral_w: P.PLANE_M.map(v => +v.toFixed(4)),
    joints_s_y: { base: G.B.map(v => +v.toFixed(1)), elbow: G.E.map(v => +v.toFixed(1)), headKnuckle: G.H.map(v => +v.toFixed(1)) },
    armLengths: [+G.lower.L.toFixed(1), +G.upper.L.toFixed(1)], elbowAngleDeg: +G.elbowAngle.toFixed(1),
    tubeCutLengths: sk.tubeDefs.map(t => ({ tube: t.name, length: +t.len.toFixed(1) })),
    overallHeight: +Math.max(...parts.map(p => p.solid.boundingBox().max[1])).toFixed(0),
    footprint: 'plinth D216',
  };
  report.ballastPocket = ctx.ballastPocket;
  report.seamBolts = { base: ctx.baseMain.bolts.length, shade: ctx.shadeMain.bolts.length };
  report.anchors = { keel: ctx.anK.pts.map(a => ({ p: a.p, skinDepth: +a.skinDepth.toFixed(1) })), head: ctx.anH.pts.map(a => ({ p: a.p, skinDepth: +a.skinDepth.toFixed(1) })) };
  report.parts = partReport;
  report.assemblyPreview = { manifold: asmChk.manifold, triangles: asmChk.triangles };
  report.summary = {
    allPartsManifold: partReport.every(p => p.manifold), allPartsSingleBody: partReport.every(p => p.bodies === 1), allFitBed: partReport.every(p => p.fitsBed),
    lineOfSightBlocked: report.lineOfSight.reduce((s, l) => s + l.blocked, 0), lineOfSightRays: report.lineOfSight.reduce((s, l) => s + l.rays, 0),
    clashes: report.clashes.length,
    tipAngleDeg_withBallast: report.stability.withBallast.tipAngleDeg, tipAngleDeg_withoutBallast: report.stability.withoutBallast.tipAngleDeg,
  };
  writePlateDrawings(path.join(HERE, 'plates'), { plates2D: sk.plates2D, holes: sk.holes });
  fs.writeFileSync(path.join(HERE, 'report.json'), JSON.stringify(report, null, 2));
  log('report written', JSON.stringify(report.summary));
  renderAll(ctx, report);
  log('previews done');
}
