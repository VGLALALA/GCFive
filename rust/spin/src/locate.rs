//! Ball centre in 3D from its outline in one image.
//!
//! The outline of a sphere is the set of rays at a fixed angle `asin(R / range)` from the ray
//! through its centre. Fitting that cone directly avoids the bias of fitting a circle or an
//! ellipse centre away from the optical axis.

use golf_trajectory::vec3::{add, dot, norm, normalize, scale, sub, V3};

use crate::rot::basis;
use crate::{Camera, Gray};

/// Rough ball circle in the image, px.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Seed {
    pub x: f64,
    pub y: f64,
    pub r: f64,
}

#[derive(Debug, Clone, Copy)]
pub struct Located {
    pub center: V3,
    /// RMS distance of the outline points from the fit, px.
    pub rms_px: f64,
    /// Share of the outline that gave a usable edge point.
    pub coverage: f64,
}

/// Largest bright blob on a dark background. Enough for one lit ball in an otherwise dark
/// frame; pass your own [`Seed`] when a club or a second ball is in view.
pub fn find_seed(img: &Gray) -> Option<Seed> {
    let mut hist = [0usize; 256];
    for &v in &img.data {
        hist[v.clamp(0.0, 255.0) as usize] += 1;
    }
    let threshold = otsu(&hist) as f32;
    let mut seen = vec![false; img.data.len()];
    let mut best: Option<(usize, Seed)> = None;
    let mut stack = Vec::new();
    for start in 0..img.data.len() {
        if seen[start] || img.data[start] <= threshold {
            continue;
        }
        seen[start] = true;
        stack.push(start);
        let (mut n, mut x0, mut x1, mut y0, mut y1) = (0, usize::MAX, 0, usize::MAX, 0);
        while let Some(i) = stack.pop() {
            let (x, y) = (i % img.w, i / img.w);
            n += 1;
            x0 = x0.min(x);
            x1 = x1.max(x);
            y0 = y0.min(y);
            y1 = y1.max(y);
            let mut push = |j: usize| {
                if !seen[j] && img.data[j] > threshold {
                    seen[j] = true;
                    stack.push(j);
                }
            };
            if x > 0 {
                push(i - 1);
            }
            if x + 1 < img.w {
                push(i + 1);
            }
            if y > 0 {
                push(i - img.w);
            }
            if y + 1 < img.h {
                push(i + img.w);
            }
        }
        let (bw, bh) = ((x1 - x0 + 1) as f64, (y1 - y0 + 1) as f64);
        let round = bw.min(bh) / bw.max(bh) > 0.75;
        if round && bw > 12.0 && best.is_none_or(|(m, _)| n > m) {
            let seed = Seed {
                x: (x0 + x1) as f64 / 2.0,
                y: (y0 + y1) as f64 / 2.0,
                r: (bw + bh) / 4.0,
            };
            best = Some((n, seed));
        }
    }
    best.map(|(_, s)| s)
}

fn otsu(hist: &[usize; 256]) -> usize {
    let total: f64 = hist.iter().sum::<usize>() as f64;
    let sum: f64 = hist.iter().enumerate().map(|(i, &n)| (i * n) as f64).sum();
    let (mut n0, mut s0, mut best) = (0.0, 0.0, (0.0, 0));
    for (i, &n) in hist.iter().enumerate() {
        n0 += n as f64;
        s0 += (i * n) as f64;
        let n1 = total - n0;
        if n0 == 0.0 || n1 == 0.0 {
            continue;
        }
        let d = s0 / n0 - (sum - s0) / n1;
        let between = n0 * n1 * d * d;
        if between > best.0 {
            best = (between, i);
        }
    }
    best.1
}

const RAYS: usize = 240;

/// Fit the ball centre to the outline near `seed`.
pub fn locate(cam: &Camera, img: &Gray, seed: Seed, radius_m: f64) -> Result<Located, String> {
    if !(seed.r > 6.0 && seed.x.is_finite() && seed.y.is_finite()) {
        return Err(format!("unusable starting circle {seed:?}"));
    }
    let f = (cam.fx * cam.fy).sqrt();
    let mut circle = seed;
    let mut fit = None;
    // The second pass re-samples around the first fit, so a poor seed does no harm.
    for (inner, outer) in [(0.7, 1.35), (0.88, 1.12), (0.9, 1.1)] {
        let pts = edge_points(img, circle, inner, outer);
        let coverage = pts.len() as f64 / RAYS as f64;
        if coverage < 0.6 {
            return Err(format!(
                "only {:.0}% of the outline is visible",
                coverage * 100.0
            ));
        }
        let rays: Vec<V3> = pts.iter().map(|&(x, y)| cam.ray(x, y)).collect();
        let range0 = radius_m * f / circle.r;
        let c0 = scale(cam.ray(circle.x, circle.y), range0);
        let (c, rms, kept) = fit_cone(&rays, c0, radius_m, f);
        if kept < 0.5 {
            return Err("the outline is not round".into());
        }
        let center = add(cam.position, c);
        let (x, y) = cam.project(center).ok_or("fit went behind the camera")?;
        circle = Seed {
            x,
            y,
            r: f * (radius_m / norm(c)).asin().tan(),
        };
        fit = Some(Located {
            center,
            rms_px: rms,
            coverage,
        });
    }
    let mut fit = fit.ok_or("no outline")?;
    let to_ball = sub(fit.center, cam.position);
    let limb = limb_offset(cam, img, to_ball, radius_m);
    let half_angle = (radius_m / norm(to_ball)).asin() + limb / f;
    let range = radius_m / half_angle.sin();
    fit.center = add(cam.position, scale(normalize(to_ball), range));
    if fit.rms_px > 0.05 * circle.r {
        return Err(format!("outline fit is poor ({:.1} px rms)", fit.rms_px));
    }
    Ok(fit)
}

/// Strongest bright-to-dark step along rays from the circle centre, sub-pixel.
fn edge_points(img: &Gray, c: Seed, inner: f64, outer: f64) -> Vec<(f64, f64)> {
    const STEP: f64 = 0.5;
    let n = ((outer - inner) * c.r / STEP).ceil() as usize + 1;
    let mut out = Vec::with_capacity(RAYS);
    let mut profile = vec![0.0; n];
    for k in 0..RAYS {
        let (s, co) = (k as f64 / RAYS as f64 * std::f64::consts::TAU).sin_cos();
        let at = |i: f64| {
            let r = inner * c.r + i * STEP;
            (c.x + r * co, c.y + r * s)
        };
        let complete = profile.iter_mut().enumerate().all(|(i, p)| {
            let (x, y) = at(i as f64);
            img.sample(x, y).map(|v| *p = v).is_some()
        });
        if !complete {
            continue;
        }
        // Central difference over +-1 px.
        let drop = |i: usize| profile[i - 2] - profile[i + 2];
        let Some(i) = (3..n - 3).max_by(|&a, &b| drop(a).total_cmp(&drop(b))) else {
            continue;
        };
        if drop(i) < 4.0 || i == 3 || i == n - 4 {
            continue;
        }
        let (a, b, d) = (drop(i - 1), drop(i), drop(i + 1));
        let curve = a - 2.0 * b + d;
        let shift = if curve < 0.0 {
            (0.5 * (a - d) / curve).clamp(-1.0, 1.0)
        } else {
            0.0
        };
        out.push(at(i as f64 + shift));
    }
    out
}

/// How far, in px, the true outline lies outside the steepest brightness step.
///
/// A ball lit from the camera fades to black at its edge as `sqrt(distance inside)`, so after
/// blur the steepest step sits inside the true outline by a pixel or so. Left alone this makes
/// the ball look about 2% too far away. Dimple walls leaning towards the camera brighten the
/// edge and are allowed for, otherwise the correction overshoots. The profile averaged around the ball is fitted with
/// that fade, blurred by an unknown amount. Sampling follows the cone of sight rather than a
/// circle, because away from the image centre the outline is an ellipse.
fn limb_offset(cam: &Camera, img: &Gray, to_ball: V3, radius_m: f64) -> f64 {
    const STEP: f64 = 0.25;
    let f = (cam.fx * cam.fy).sqrt();
    let half_angle = (radius_m / norm(to_ball)).asin();
    let radius_px = f * half_angle;
    let axis = normalize(to_ball);
    let (ex, ey) = basis(axis);
    let (inside, outside) = ((0.2 * radius_px).max(5.0), 6.0);
    let n = ((inside + outside) / STEP) as usize;
    let mut mean = vec![(0.0, 0.0); n];
    for k in 0..RAYS {
        let (s, co) = (k as f64 / RAYS as f64 * std::f64::consts::TAU).sin_cos();
        for (i, m) in mean.iter_mut().enumerate() {
            let (sa, ca) = (half_angle + (i as f64 * STEP - inside) / f).sin_cos();
            let side = add(scale(ex, sa * co), scale(ey, sa * s));
            let p = add(cam.position, add(scale(axis, ca), side));
            if let Some(v) = cam.project(p).and_then(|(x, y)| img.sample(x, y)) {
                m.0 += v;
                m.1 += 1.0;
            }
        }
    }
    if mean.iter().any(|m| m.1 < RAYS as f64 / 3.0) {
        return 0.0;
    }
    let data: Vec<f64> = mean.iter().map(|m| m.0 / m.1).collect();
    let mut best = (f64::INFINITY, 0.0);
    for si in 0..16 {
        let sigma = 0.4 + 0.15 * f64::from(si);
        // Blurred fade at distance `d` inside the outline.
        let fade = |d: f64| {
            let (mut sum, mut total) = (0.0, 0.0);
            for j in -12..=12 {
                let u = f64::from(j) / 4.0;
                let w = (-0.5 * u * u).exp();
                let e = (d + u * sigma) / radius_px;
                if e > 0.0 {
                    sum += w * rough_shade((2.0 * e - e * e).max(0.0).sqrt());
                }
                total += w;
            }
            sum / total
        };
        for oi in 0..=40 {
            let offset = -1.0 + 0.1 * f64::from(oi);
            let m: Vec<f64> = (0..n)
                .map(|i| fade(inside - i as f64 * STEP + offset))
                .collect();
            // Brightness and background follow from a straight-line fit.
            let k = n as f64;
            let (mm, md) = (m.iter().sum::<f64>() / k, data.iter().sum::<f64>() / k);
            let (mut a, mut b, mut d2) = (0.0, 0.0, 0.0);
            for (x, y) in m.iter().zip(&data) {
                a += (x - mm) * (y - md);
                b += (x - mm).powi(2);
                d2 += (y - md).powi(2);
            }
            let residual = d2 - a * a / b.max(1e-12);
            if a > 0.0 && residual < best.0 {
                best = (residual, offset);
            }
        }
    }
    best.1
}

/// Mean brightness of dimpled surface whose smooth normal makes angle `acos(c)` with the light:
/// 20% flat land, 80% bowls with a rim slope of about 0.2.
fn rough_shade(c: f64) -> f64 {
    const RIM_SLOPE: f64 = 0.2;
    let s = (1.0 - c * c).max(0.0).sqrt();
    let mut bowls = 0.0;
    for rho in [0.35, 0.61, 0.79, 0.94] {
        // Four rings of equal area, eight directions each.
        for k in 0..8 {
            let tilt = RIM_SLOPE * rho * (f64::from(k) * std::f64::consts::FRAC_PI_4).cos();
            bowls += (c + s * tilt).max(0.0) / 32.0;
        }
    }
    0.2 * c + 0.8 * bowls
}

/// Point closest to all lines of sight `(origin, unit direction)`.
pub fn intersect(rays: &[(V3, V3)]) -> Option<V3> {
    let (mut a, mut b) = ([[0.0; 3]; 3], [0.0; 3]);
    for (p, d) in rays {
        for r in 0..3 {
            for c in 0..3 {
                let m = if r == c { 1.0 } else { 0.0 } - d[r] * d[c];
                a[r][c] += m;
                b[r] += m * p[c];
            }
        }
    }
    solve3(a, b)
}

/// Robust Gauss-Newton fit of a centre `c` (relative to the camera). Returns the centre, the
/// RMS residual in px and the share of points kept as inliers.
fn fit_cone(rays: &[V3], c0: V3, radius: f64, f: f64) -> (V3, f64, f64) {
    let residual = |c: V3, d: V3| {
        let u = normalize(c);
        let off = dot(d, u).clamp(-1.0, 1.0).acos();
        f * (off - (radius / norm(c)).clamp(0.0, 1.0).asin())
    };
    let mut c = c0;
    let mut gate = f64::INFINITY;
    let mut abs = Vec::with_capacity(rays.len());
    for _ in 0..12 {
        abs.clear();
        abs.extend(rays.iter().map(|&d| residual(c, d).abs()));
        abs.sort_by(f64::total_cmp);
        gate = (3.0 * 1.4826 * abs[abs.len() / 2]).max(0.6);
        // Unknowns: two sideways moves and one along the line of sight.
        let z = normalize(c);
        let (x, y) = basis(z);
        let h = 1e-6;
        let (mut a, mut b) = ([[0.0; 3]; 3], [0.0; 3]);
        for &d in rays {
            let r = residual(c, d);
            if r.abs() > gate {
                continue;
            }
            let j = [x, y, z].map(|e| (residual(add(c, scale(e, h)), d) - r) / h);
            for p in 0..3 {
                b[p] -= j[p] * r;
                for q in 0..3 {
                    a[p][q] += j[p] * j[q];
                }
            }
        }
        let Some(s) = solve3(a, b) else { break };
        let step = add(add(scale(x, s[0]), scale(y, s[1])), scale(z, s[2]));
        c = add(c, step);
        if norm(step) < 1e-9 {
            break;
        }
    }
    let kept: Vec<f64> = rays
        .iter()
        .map(|&d| residual(c, d))
        .filter(|r| r.abs() <= gate)
        .collect();
    let rms = (kept.iter().map(|r| r * r).sum::<f64>() / kept.len().max(1) as f64).sqrt();
    (c, rms, kept.len() as f64 / rays.len() as f64)
}

fn solve3(a: [V3; 3], b: V3) -> Option<V3> {
    use golf_trajectory::vec3::cross;
    let det = dot(a[0], cross(a[1], a[2]));
    if det.abs() < 1e-12 {
        return None;
    }
    // `a` is symmetric, so its rows are also its columns.
    Some([
        dot(b, cross(a[1], a[2])) / det,
        dot(a[0], cross(b, a[2])) / det,
        dot(a[0], cross(a[1], b)) / det,
    ])
}

/// Least-squares straight line through timed positions: `(position at t = 0, velocity)`.
pub fn fit_line(points: &[(f64, V3)]) -> Option<(V3, V3)> {
    let n = points.len() as f64;
    let tm = points.iter().map(|p| p.0).sum::<f64>() / n;
    let pm = scale(points.iter().fold([0.0; 3], |a, p| add(a, p.1)), 1.0 / n);
    let var: f64 = points.iter().map(|p| (p.0 - tm).powi(2)).sum();
    if var <= 0.0 || points.len() < 2 {
        return None;
    }
    let cov = points
        .iter()
        .fold([0.0; 3], |a, p| add(a, scale(sub(p.1, pm), p.0 - tm)));
    let v = scale(cov, 1.0 / var);
    Some((sub(pm, scale(v, tm)), v))
}
