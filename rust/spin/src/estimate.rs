//! One angular velocity that aligns the dimple maps of all frames.

use golf_trajectory::vec3::{add, norm, scale, sub, V3};
use rayon::prelude::*;

use crate::feature::DimpleMap;
use crate::rot::exp;

pub struct TimedMap {
    pub camera: usize,
    pub time_s: f64,
    pub map: DimpleMap,
}

#[derive(Debug, Clone, Copy)]
pub struct Estimate {
    /// Angular velocity in world axes, rad/s.
    pub omega: V3,
    /// Alignment score of the best solution (1 = identical maps).
    pub score: f64,
    /// Score of the best clearly different solution.
    pub runner_up: f64,
}

/// Correlation, summed over the given frame pairs, under angular velocity `omega`.
/// `stride` skips surface points for speed.
fn score(frames: &[TimedMap], pairs: &[(usize, usize)], omega: V3, stride: usize) -> f64 {
    let (mut num, mut den) = (0.0f64, 0.0f64);
    for &(i, j) in pairs {
        let r = exp(scale(omega, frames[j].time_s - frames[i].time_s));
        let r = r.map(|row| row.map(|v| v as f32));
        let target = &frames[j].map;
        let (mut ab, mut aa, mut bb, mut all) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for &(d, a, wa) in frames[i].map.points.iter().step_by(stride) {
            all += wa * a * a;
            let q = [
                r[0][0] * d[0] + r[0][1] * d[1] + r[0][2] * d[2],
                r[1][0] * d[0] + r[1][1] * d[1] + r[1][2] * d[2],
                r[2][0] * d[0] + r[2][1] * d[1] + r[2][2] * d[2],
            ];
            if let Some((b, wb)) = target.lookup(q) {
                let w = wa.min(wb);
                ab += w * a * b;
                aa += w * a * a;
                bb += w * b * b;
            }
        }
        num += f64::from(ab);
        // The extra term keeps a small chance overlap from scoring high.
        den += f64::from((aa * bb).sqrt() + 0.15 * all);
    }
    num / den.max(1e-9)
}

/// Maximise `f` from `x0` with the Nelder-Mead simplex method.
fn climb(f: impl Fn(V3) -> f64, x0: V3, step: f64, tol: f64, max_eval: usize) -> (V3, f64) {
    let mut s: Vec<(V3, f64)> = vec![(x0, f(x0))];
    for k in 0..3 {
        let mut x = x0;
        x[k] += step;
        s.push((x, f(x)));
    }
    let mut evals = 4;
    loop {
        s.sort_by(|a, b| b.1.total_cmp(&a.1));
        if evals >= max_eval || norm(sub(s[3].0, s[0].0)) < tol {
            return s[0];
        }
        let mid = scale(add(add(s[0].0, s[1].0), s[2].0), 1.0 / 3.0);
        let along = |k: f64| add(mid, scale(sub(s[3].0, mid), k));
        let x = along(-1.0);
        let reflected = (x, f(x));
        evals += 1;
        if reflected.1 > s[0].1 {
            let x = along(-2.0);
            let expanded = (x, f(x));
            evals += 1;
            s[3] = if expanded.1 > reflected.1 {
                expanded
            } else {
                reflected
            };
        } else if reflected.1 > s[2].1 {
            s[3] = reflected;
        } else {
            let x = along(if reflected.1 > s[3].1 { -0.5 } else { 0.5 });
            let contracted = (x, f(x));
            evals += 1;
            if contracted.1 > s[3].1.max(reflected.1) {
                s[3] = contracted;
            } else {
                for k in 1..4 {
                    let x = scale(add(s[0].0, s[k].0), 0.5);
                    s[k] = (x, f(x));
                }
                evals += 3;
            }
        }
    }
}

/// All frame pairs at different times, earlier frame first.
fn all_pairs(frames: &[TimedMap], min_dt: f64) -> Vec<(usize, usize)> {
    let mut p = Vec::new();
    for i in 0..frames.len() {
        for j in 0..frames.len() {
            if frames[j].time_s - frames[i].time_s > min_dt {
                p.push((i, j));
            }
        }
    }
    p
}

/// Time differences shorter than this count as simultaneous, s.
pub const SAME_TIME_S: f64 = 20e-6;

const DEG: f64 = std::f64::consts::PI / 180.0;

/// Search every angular velocity up to `max_omega` (rad/s). `None` if no two frames differ in
/// time.
pub fn estimate(frames: &[TimedMap], max_omega: f64) -> Option<Estimate> {
    let pairs = all_pairs(frames, SAME_TIME_S);
    let gap = |&(i, j): &(usize, usize)| frames[j].time_s - frames[i].time_s;
    let dt = pairs.iter().map(gap).min_by(f64::total_cmp)?;
    // The shortest gaps have the widest capture range and the fewest wrap-arounds.
    // Views from one camera look most alike, so prefer them for the search.
    let same: Vec<_> = pairs
        .iter()
        .copied()
        .filter(|&(i, j)| frames[i].camera == frames[j].camera)
        .collect();
    let dt = same.iter().map(gap).min_by(f64::total_cmp).unwrap_or(dt);
    let pool = if same.is_empty() { &pairs } else { &same };
    let near: Vec<_> = pool.iter().copied().filter(|p| gap(p) < 1.5 * dt).collect();

    // 1. Grid over rotation vectors, body-centred so that 3 deg spacing covers evenly.
    let step = 3.2 * DEG / dt;
    let m = (max_omega / step).ceil() as i32;
    let mut grid = Vec::new();
    for a in -m..=m {
        for b in -m..=m {
            for c in -m..=m {
                for h in [0.0, 0.5] {
                    let w = [a, b, c].map(|v| (f64::from(v) + h) * step);
                    if norm(w) <= max_omega + step {
                        grid.push(w);
                    }
                }
            }
        }
    }
    let mut ranked: Vec<(V3, f64)> = grid
        .par_iter()
        .map(|&w| (w, score(frames, &near, w, 3)))
        .collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));

    // 2. Climb from the best 400 on the short gaps.
    ranked.truncate(400);
    let mut hills: Vec<(V3, f64)> = ranked
        .par_iter()
        .map(|&(w, _)| {
            climb(
                |w| score(frames, &near, w, 3),
                w,
                1.2 * DEG / dt,
                0.15 * DEG / dt,
                35,
            )
        })
        .collect();
    hills.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut distinct: Vec<V3> = Vec::new();
    for (w, _) in hills {
        if distinct.len() < 60 && distinct.iter().all(|d| norm(sub(*d, w)) * dt > DEG) {
            distinct.push(w);
        }
    }

    // 3. Judge the distinct candidates on all pairs: long gaps expose the impostors.
    let mut peaks: Vec<(V3, f64)> = distinct
        .par_iter()
        .map(|&w| {
            climb(
                |w| score(frames, &pairs, w, 2),
                w,
                0.4 * DEG / dt,
                0.03 * DEG / dt,
                50,
            )
        })
        .filter(|(w, _)| norm(*w) <= max_omega * 1.02)
        .collect();
    peaks.sort_by(|a, b| b.1.total_cmp(&a.1));
    let best = *peaks.first()?;
    let (omega, top) = climb(
        |w| score(frames, &pairs, w, 1),
        best.0,
        0.1 * DEG / dt,
        0.002 * DEG / dt,
        120,
    );
    let runner_up = peaks
        .iter()
        .find(|(w, _)| norm(sub(*w, omega)) * dt > 4.0 * DEG)
        .map_or(0.0, |p| p.1);
    Some(Estimate {
        omega,
        score: top,
        runner_up,
    })
}

/// Re-fit near `omega` with each frame time left out in turn. The spread shows how much the
/// answer depends on any single frame. Empty when fewer than three times are available.
pub fn leave_one_out(frames: &[TimedMap], omega: V3) -> Vec<V3> {
    let pairs = all_pairs(frames, SAME_TIME_S);
    (0..frames.len())
        .into_par_iter()
        .filter_map(|out| {
            let kept: Vec<_> = pairs
                .iter()
                .copied()
                .filter(|&(i, j)| i != out && j != out)
                .collect();
            let gap = |&(i, j): &(usize, usize)| frames[j].time_s - frames[i].time_s;
            let dt = kept.iter().map(gap).min_by(f64::total_cmp)?;
            let f = |w| score(frames, &kept, w, 1);
            Some(climb(f, omega, 0.4 * DEG / dt, 0.01 * DEG / dt, 120).0)
        })
        .collect()
}
