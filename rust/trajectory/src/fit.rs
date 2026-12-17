//! Fitting the free aerodynamic parameters (RESEARCH.md 5.5) and validation tables.
//!
//! Objective: sum over the **fit rows only** of squared relative errors of carry, apex and
//! landing angle, equally weighted. Held-out rows are never evaluated inside the objective.

use crate::aero::{AeroParams, DragModel};
use crate::reference::{rows, trackman_atmosphere, RefShot, Set};
use crate::shot::{simulate, ShotInput, SimOptions};
use crate::units::YARD;

/// Flight-only prediction for a reference row.
#[derive(Debug, Clone, Copy)]
pub struct Prediction {
    pub carry_yd: f64,
    pub apex_yd: f64,
    pub land_deg: f64,
}

pub fn predict(row: &RefShot, aero: AeroParams) -> Prediction {
    let mut input = ShotInput::new(row.launch());
    input.atmosphere = trackman_atmosphere();
    input.aero = aero;
    input.options = SimOptions::flight_only();
    let r = simulate(&input).expect("reference rows are valid inputs");
    Prediction {
        carry_yd: r.metrics.carry_m / YARD,
        apex_yd: r.metrics.apex_m / YARD,
        land_deg: r.metrics.landing_angle_deg,
    }
}

/// Equal-weight squared relative error of carry, apex and landing angle.
pub fn objective(rows: &[RefShot], aero: AeroParams) -> f64 {
    rows.iter()
        .map(|r| {
            let p = predict(r, aero);
            ((p.carry_yd - r.carry_yd) / r.carry_yd).powi(2)
                + ((p.apex_yd - r.apex_yd) / r.apex_yd).powi(2)
                + ((p.land_deg - r.land_deg) / r.land_deg).powi(2)
        })
        .sum()
}

/// Allowed gap between the model lift and the measured CL at the 8 table points of
/// RESEARCH.md 5.2 (band about +-0.015 plus the 0.014 Lyu-vs-table gap). Uses no reference rows.
pub const LIFT_ANCHOR_TOL: f64 = 0.02;

/// Largest |CL_model - CL_table| over the measured table points.
pub fn lift_anchor_gap(aero: AeroParams) -> f64 {
    crate::aero::reference_points()
        .iter()
        .map(|&(_, s, _, cl)| {
            (crate::aero::lift_coefficient_s0(s, aero.cl_max, aero.lift_s0) - cl).abs()
        })
        .fold(0.0, f64::max)
}

fn anchor_penalty(aero: AeroParams) -> f64 {
    let excess = (lift_anchor_gap(aero) - LIFT_ANCHOR_TOL).max(0.0);
    1e4 * excess * excess
}

/// Which drag form to fit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Form {
    /// Linear drag slope `b`, `cl_max`.
    A,
    /// Split drag slope `b_lo`, `b_hi`, `s_sat`, `cl_max`.
    B,
    /// Split drag with `b_lo` fixed at its 0.18 prior; `b_hi`, `s_sat`, `cl_max`, lift onset `s0`.
    C,
}

/// Smits / Bearman fixed-Re spin slope [S2], used as the fixed `b_lo` of form C.
pub const B_LO_PRIOR: f64 = 0.18;

/// Parameter vector <-> AeroParams with box bounds.
fn bounds(form: Form) -> Vec<(f64, f64)> {
    match form {
        // b, cl_max
        Form::A => vec![(0.0, 2.0), (0.31, 0.6)],
        // b_lo, b_hi, s_sat, cl_max
        Form::B => vec![(0.0, 2.0), (0.0, 6.0), (0.01, 0.5), (0.31, 0.6)],
        // b_hi, s_sat, cl_max, s0
        Form::C => vec![(0.0, 6.0), (0.01, 0.5), (0.31, 0.6), (0.12, 0.30)],
    }
}

pub fn to_params(form: Form, x: &[f64]) -> AeroParams {
    let base = AeroParams::default();
    match form {
        Form::A => AeroParams {
            drag: DragModel::Linear { b: x[0] },
            cl_max: x[1],
            lift_s0: crate::aero::S0_LIFT,
            ..base
        },
        Form::B => AeroParams {
            drag: DragModel::Split {
                b_lo: x[0],
                b_hi: x[1],
                s_sat: x[2],
            },
            cl_max: x[3],
            lift_s0: crate::aero::S0_LIFT,
            ..base
        },
        Form::C => AeroParams {
            drag: DragModel::Split {
                b_lo: B_LO_PRIOR,
                b_hi: x[0],
                s_sat: x[1],
            },
            cl_max: x[2],
            lift_s0: x[3],
            ..base
        },
    }
}

/// Nelder-Mead minimiser with clamping to box bounds.
pub fn nelder_mead<F: Fn(&[f64]) -> f64>(
    f: F,
    x0: &[f64],
    step: &[f64],
    b: &[(f64, f64)],
    iters: usize,
) -> (Vec<f64>, f64) {
    let n = x0.len();
    let clamp = |x: &mut Vec<f64>| {
        for (v, (lo, hi)) in x.iter_mut().zip(b) {
            *v = v.clamp(*lo, *hi);
        }
    };
    let mut simplex: Vec<(Vec<f64>, f64)> = Vec::with_capacity(n + 1);
    let mut p0 = x0.to_vec();
    clamp(&mut p0);
    let f0 = f(&p0);
    simplex.push((p0.clone(), f0));
    for i in 0..n {
        let mut p = p0.clone();
        p[i] += step[i];
        clamp(&mut p);
        if (p[i] - p0[i]).abs() < 1e-12 {
            p[i] -= step[i];
            clamp(&mut p);
        }
        let fp = f(&p);
        simplex.push((p, fp));
    }
    for _ in 0..iters {
        simplex.sort_by(|a, b| a.1.total_cmp(&b.1));
        let spread = simplex[n].1 - simplex[0].1;
        if spread.abs() < 1e-10 * (1.0 + simplex[0].1.abs()) {
            break;
        }
        let mut c = vec![0.0; n];
        for (p, _) in simplex.iter().take(n) {
            for (ci, pi) in c.iter_mut().zip(p) {
                *ci += pi / n as f64;
            }
        }
        let worst = simplex[n].clone();
        let lerp = |t: f64| {
            let mut x: Vec<f64> = c
                .iter()
                .zip(&worst.0)
                .map(|(ci, wi)| ci + t * (wi - ci))
                .collect();
            clamp(&mut x);
            x
        };
        let xr = lerp(-1.0);
        let fr = f(&xr);
        if fr < simplex[0].1 {
            let xe = lerp(-2.0);
            let fe = f(&xe);
            simplex[n] = if fe < fr { (xe, fe) } else { (xr, fr) };
        } else if fr < simplex[n - 1].1 {
            simplex[n] = (xr, fr);
        } else {
            let xc = if fr < worst.1 { lerp(-0.5) } else { lerp(0.5) };
            let fc = f(&xc);
            if fc < worst.1.min(fr) {
                simplex[n] = (xc, fc);
            } else {
                let best = simplex[0].0.clone();
                for item in simplex.iter_mut().skip(1) {
                    let mut x: Vec<f64> = best
                        .iter()
                        .zip(&item.0)
                        .map(|(b, p)| b + 0.5 * (p - b))
                        .collect();
                    clamp(&mut x);
                    let fx = f(&x);
                    *item = (x, fx);
                }
            }
        }
    }
    simplex.sort_by(|a, b| a.1.total_cmp(&b.1));
    simplex.swap_remove(0)
}

#[derive(Debug, Clone)]
pub struct FitResult {
    pub form: Form,
    pub params: AeroParams,
    pub x: Vec<f64>,
    pub objective: f64,
    /// Largest lift gap to the measured table (must be <= LIFT_ANCHOR_TOL).
    pub lift_anchor_gap: f64,
    pub at_bound: Vec<bool>,
}

/// Fit a drag form on the fit rows, from several starting points.
pub fn fit(form: Form) -> FitResult {
    let fit_rows = rows(Set::Fit);
    let b = bounds(form);
    let starts: Vec<Vec<f64>> = match form {
        Form::A => vec![vec![0.35, 0.34], vec![0.18, 0.38], vec![0.55, 0.34]],
        Form::B => vec![
            vec![0.18, 1.0, 0.10, 0.34],
            vec![0.35, 2.0, 0.05, 0.36],
            vec![0.10, 0.6, 0.20, 0.34],
            vec![0.30, 3.0, 0.03, 0.40],
        ],
        Form::C => vec![
            vec![1.0, 0.10, 0.34, 0.28],
            vec![2.3, 0.03, 0.34, 0.22],
            vec![1.5, 0.05, 0.36, 0.18],
            vec![3.0, 0.02, 0.32, 0.25],
        ],
    };
    let steps: Vec<f64> = match form {
        Form::A => vec![0.1, 0.03],
        Form::B => vec![0.1, 0.5, 0.05, 0.03],
        Form::C => vec![0.5, 0.05, 0.03, 0.04],
    };
    let obj = |x: &[f64]| {
        let p = to_params(form, x);
        objective(&fit_rows, p) + anchor_penalty(p)
    };
    let mut best: Option<(Vec<f64>, f64)> = None;
    for s in &starts {
        let (x, fx) = nelder_mead(obj, s, &steps, &b, 400);
        // Restart once from the result to escape a collapsed simplex.
        let (x, fx) = nelder_mead(
            obj,
            &x,
            &steps.iter().map(|v| v * 0.3).collect::<Vec<_>>(),
            &b,
            300,
        )
        .min_by_obj((x, fx));
        if best.as_ref().is_none_or(|(_, bf)| fx < *bf) {
            best = Some((x, fx));
        }
    }
    let (x, objective) = best.expect("at least one start");
    let at_bound = x
        .iter()
        .zip(&b)
        .map(|(v, (lo, hi))| (v - lo).abs() < 1e-6 || (v - hi).abs() < 1e-6)
        .collect();
    FitResult {
        form,
        params: to_params(form, &x),
        lift_anchor_gap: lift_anchor_gap(to_params(form, &x)),
        x,
        objective,
        at_bound,
    }
}

trait MinByObj {
    fn min_by_obj(self, other: (Vec<f64>, f64)) -> (Vec<f64>, f64);
}

impl MinByObj for (Vec<f64>, f64) {
    fn min_by_obj(self, other: (Vec<f64>, f64)) -> (Vec<f64>, f64) {
        if self.1 <= other.1 {
            self
        } else {
            other
        }
    }
}

/// Error summary over a set of rows.
#[derive(Debug, Clone, Copy, Default)]
pub struct Summary {
    pub n: usize,
    pub carry_rms_pct: f64,
    pub carry_bias_pct: f64,
    pub carry_max_abs_pct: f64,
    pub apex_rms_yd: f64,
    pub land_rms_deg: f64,
}

pub fn summarize(rows: &[(RefShot, Prediction)]) -> Summary {
    let n = rows.len();
    if n == 0 {
        return Summary::default();
    }
    let mut s = Summary {
        n,
        ..Summary::default()
    };
    for (r, p) in rows {
        let ce = 100.0 * (p.carry_yd - r.carry_yd) / r.carry_yd;
        s.carry_rms_pct += ce * ce;
        s.carry_bias_pct += ce;
        s.carry_max_abs_pct = s.carry_max_abs_pct.max(ce.abs());
        s.apex_rms_yd += (p.apex_yd - r.apex_yd).powi(2);
        s.land_rms_deg += (p.land_deg - r.land_deg).powi(2);
    }
    let nf = n as f64;
    s.carry_rms_pct = (s.carry_rms_pct / nf).sqrt();
    s.carry_bias_pct /= nf;
    s.apex_rms_yd = (s.apex_rms_yd / nf).sqrt();
    s.land_rms_deg = (s.land_rms_deg / nf).sqrt();
    s
}

/// Markdown table of every reference row for the given parameters.
pub fn validation_table(aero: AeroParams) -> (String, Vec<(Set, Summary)>) {
    use std::fmt::Write;
    let mut md = String::new();
    let _ = writeln!(
        md,
        "| Tour | Club | Set | Carry ref | Carry pred | Err % | Apex ref yd | Apex pred | Err yd | Land ref deg | Land pred | Err deg |"
    );
    let _ = writeln!(md, "|---|---|---|---|---|---|---|---|---|---|---|---|");
    let mut by_set: Vec<(Set, Vec<(RefShot, Prediction)>)> = vec![
        (Set::Fit, vec![]),
        (Set::HeldOut, vec![]),
        (Set::HeldOut2019, vec![]),
    ];
    for r in crate::reference::TRACKMAN.iter() {
        let p = predict(r, aero);
        let set = match r.set {
            Set::Fit => "fit",
            Set::HeldOut => "held-out",
            Set::HeldOut2019 => "held-out 2019",
        };
        let _ = writeln!(
            md,
            "| {} | {} | {} | {:.0} | {:.1} | {:+.1} | {:.0} | {:.1} | {:+.1} | {:.0} | {:.1} | {:+.1} |",
            r.tour,
            r.club,
            set,
            r.carry_yd,
            p.carry_yd,
            100.0 * (p.carry_yd - r.carry_yd) / r.carry_yd,
            r.apex_yd,
            p.apex_yd,
            p.apex_yd - r.apex_yd,
            r.land_deg,
            p.land_deg,
            p.land_deg - r.land_deg
        );
        if let Some(slot) = by_set.iter_mut().find(|(s, _)| *s == r.set) {
            slot.1.push((*r, p));
        }
    }
    let sums = by_set.iter().map(|(s, v)| (*s, summarize(v))).collect();
    (md, sums)
}

/// Per-tour summary lines for a set.
pub fn per_tour_summary(aero: AeroParams, set: Set) -> Vec<(String, Summary)> {
    let rs = rows(set);
    let mut tours: Vec<&str> = rs.iter().map(|r| r.tour).collect();
    tours.dedup();
    tours
        .into_iter()
        .map(|t| {
            let v: Vec<(RefShot, Prediction)> = rs
                .iter()
                .filter(|r| r.tour == t)
                .map(|r| (*r, predict(r, aero)))
                .collect();
            (t.to_string(), summarize(&v))
        })
        .collect()
}
