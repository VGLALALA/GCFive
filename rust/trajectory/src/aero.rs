//! Drag and lift coefficients (RESEARCH.md section 5) and supported-range flags.

use serde::{Deserialize, Serialize};

use crate::error::{check_range, InputError};

/// Measured (Re, S, Cmag, angle_deg) median column of US 7,594,867 Table 3 [S].
/// CD = Cmag cos(angle), CL = Cmag sin(angle) [C]. Sorted by ascending Re.
const REF_TABLE: [(f64, f64, f64, f64); 8] = [
    (69_000.0, 0.284, 0.440, 42.0),
    (92_000.0, 0.213, 0.390, 43.0),
    (115_000.0, 0.170, 0.344, 42.0),
    (138_000.0, 0.142, 0.311, 41.0),
    (161_000.0, 0.122, 0.291, 40.0),
    (184_000.0, 0.106, 0.280, 38.0),
    (207_000.0, 0.095, 0.271, 36.0),
    (230_000.0, 0.085, 0.265, 33.0),
];

/// Lower edge of the supported Reynolds range (drag crisis below) [A].
pub const RE_MIN_SUPPORTED: f64 = 60_000.0;
/// Upper edge (end of the measured table; clamped above) [S].
pub const RE_MAX_SUPPORTED: f64 = 230_000.0;
/// Largest spin ratio with modern-ball lift data [S/C].
pub const S_MAX_SUPPORTED: f64 = 0.31;
/// Lowest launch spin ratio among the reference (fit and held-out) rows, the PGA 2023 driver
/// (171 mph, 2545 rpm): S = 0.0744 [C]. Below it carry has not been checked against data.
pub const S_MIN_SUPPORTED: f64 = 0.074;
/// Spin ratio below which reverse Magnus is possible at low Re [A].
pub const S_REVERSE_MAGNUS: f64 = 0.05;
pub const RE_REVERSE_MAGNUS: f64 = 100_000.0;

/// Lyu polynomial is used up to this spin ratio, saturating lift above it [A].
pub const S0_LIFT: f64 = 0.28;
/// Lower bound applied to CD [A]; only reached far below the reference curve.
pub const CD_FLOOR: f64 = 0.10;

/// Drag spin-slope model away from the measured reference curve.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "form", rename_all = "snake_case")]
pub enum DragModel {
    /// Form A: `CD = CD_ref(Re) + b (S - S_ref(Re))`.
    Linear { b: f64 },
    /// Form B: slope `b_lo` below the curve, saturating `b_hi s_sat tanh((S - S_ref)/s_sat)` above.
    Split { b_lo: f64, b_hi: f64, s_sat: f64 },
}

/// Aerodynamic model parameters. Defaults are the values fitted on the fit rows of
/// RESEARCH.md section 11.1 (see VALIDATION.md).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AeroParams {
    pub drag: DragModel,
    /// Lift saturation level above S0 = 0.28 (fit parameter, must exceed 0.31).
    pub cl_max: f64,
    /// Spin ratio where the Lyu quadratic hands over to the saturating branch (default 0.28).
    pub lift_s0: f64,
    /// Exponent of the low-spin lift continuation below S = 0.085 (0 = Lyu quadratic).
    pub low_spin_lift_exponent: f64,
    /// User calibration (default true, no measured basis): hold lift constant at its S = 0.085
    /// value below S = 0.085. False = evidence-based power law with `low_spin_lift_exponent`.
    pub user_low_spin_calibration: bool,
    /// Spin-decay constant `c` in `dw/dt = -c (rho/rho_ref) |u| w / R` [S], not fitted.
    pub spin_decay_c: f64,
}

/// Fitted defaults: form C (split drag slope with b_lo fixed at 0.18, lift onset s0 free),
/// produced by `golf-traj fit` on the 11 fit rows with the lift-anchor constraint.
pub const FITTED: AeroParams = AeroParams {
    drag: DragModel::Split {
        b_lo: FIT_B_LO,
        b_hi: FIT_B_HI,
        s_sat: FIT_S_SAT,
    },
    cl_max: FIT_CL_MAX,
    lift_s0: FIT_LIFT_S0,
    low_spin_lift_exponent: LOW_SPIN_LIFT_EXPONENT,
    user_low_spin_calibration: true,
    spin_decay_c: 2.0e-5,
};
pub const FIT_B_LO: f64 = 0.18; // fixed prior (form C), not fitted
pub const FIT_B_HI: f64 = 1.464_717_906_393_768_3;
pub const FIT_S_SAT: f64 = 0.058_643_688_778_271_6;
pub const FIT_CL_MAX: f64 = 0.373_522_640_420_885_2;
pub const FIT_LIFT_S0: f64 = 0.160_590_533_617_862_35;

impl Default for AeroParams {
    fn default() -> Self {
        FITTED
    }
}

/// Reference density for the spin-decay scaling [S, Nathan's note].
pub const RHO_REF_SPIN: f64 = 1.18;

impl AeroParams {
    pub fn validate(&self) -> Result<(), InputError> {
        check_range("aero.cl_max", self.cl_max, 0.31, 0.8, "")?;
        check_range("aero.lift_s0", self.lift_s0, 0.1, 0.3, "")?;
        check_range(
            "aero.low_spin_lift_exponent",
            self.low_spin_lift_exponent,
            0.0,
            1.0,
            "",
        )?;
        check_range("aero.spin_decay_c", self.spin_decay_c, 0.0, 1e-4, "")?;
        match self.drag {
            DragModel::Linear { b } => check_range("aero.drag.b", b, -1.0, 5.0, ""),
            DragModel::Split { b_lo, b_hi, s_sat } => {
                check_range("aero.drag.b_lo", b_lo, -1.0, 5.0, "")?;
                check_range("aero.drag.b_hi", b_hi, -1.0, 10.0, "")?;
                check_range("aero.drag.s_sat", s_sat, 1e-3, 5.0, "")
            }
        }
    }
}

/// Reference curve `(S_ref(Re), CD_ref(Re))`, linear interpolation in Re, clamped
/// to the end values outside 69 000..230 000.
pub fn reference_curve(re: f64) -> (f64, f64) {
    let cd_of = |i: usize| REF_TABLE[i].2 * REF_TABLE[i].3.to_radians().cos();
    let first = REF_TABLE[0];
    let last = REF_TABLE[REF_TABLE.len() - 1];
    if re <= first.0 {
        return (first.1, cd_of(0));
    }
    if re >= last.0 {
        return (last.1, cd_of(REF_TABLE.len() - 1));
    }
    let i = REF_TABLE
        .iter()
        .position(|r| r.0 > re)
        .unwrap_or(REF_TABLE.len() - 1);
    let (a, b) = (REF_TABLE[i - 1], REF_TABLE[i]);
    let f = (re - a.0) / (b.0 - a.0);
    (
        a.1 + f * (b.1 - a.1),
        cd_of(i - 1) + f * (cd_of(i) - cd_of(i - 1)),
    )
}

/// Reference-table lift values, for tests.
pub fn reference_points() -> Vec<(f64, f64, f64, f64)> {
    REF_TABLE
        .iter()
        .map(|&(re, s, c, a)| (re, s, c * a.to_radians().cos(), c * a.to_radians().sin()))
        .collect()
}

/// Lift coefficient: Lyu et al. 2018 quadratic [S2] up to S0, exponential saturation
/// toward `cl_max` above (C1-continuous) [A].
pub fn lift_coefficient(s: f64, cl_max: f64) -> f64 {
    lift_coefficient_s0(s, cl_max, S0_LIFT)
}

/// Same with the saturation onset `s0` as a parameter (the optional lift-shape parameter of
/// RESEARCH.md 5.5). `CL0` and the slope at `s0` follow from the Lyu polynomial.
pub fn lift_coefficient_s0(s: f64, cl_max: f64, s0: f64) -> f64 {
    let s = s.max(0.0);
    if s <= s0 {
        1.99 * s - 3.25 * s * s
    } else {
        let cl0 = 1.99 * s0 - 3.25 * s0 * s0;
        let k0 = 1.99 - 6.5 * s0;
        let span = (cl_max - cl0).max(1e-6);
        cl0 + span * (1.0 - (-(s - s0) * k0 / span).exp())
    }
}

/// Lowest spin ratio of the measured modern-ball table (US 7,594,867) [S].
pub const S_LOW_ANCHOR: f64 = 0.085;
/// Default exponent of the low-spin lift continuation `CL ~ S^p` below [`S_LOW_ANCHOR`]:
/// Smits & Smith 1994 `CL = 0.54 S^0.4` [S2]; Bearman & Harvey 1976 CL 0.08 at S 0.02 to
/// 0.25 at S 0.3 gives p = ln(0.25/0.08)/ln(15) = 0.42 [C from S2]. Both are older balls:
/// shape only, the level is anchored on the modern table.
pub const LOW_SPIN_LIFT_EXPONENT: f64 = 0.4;

/// Full lift law: [`lift_coefficient_s0`] above [`S_LOW_ANCHOR`], and below it (when
/// `low_spin_exponent > 0`) the power-law continuation `CL(S_LOW_ANCHOR) (S / S_LOW_ANCHOR)^p`
/// instead of the Lyu quadratic, which is unverified there. `low_spin_exponent = 0` keeps
/// the quadratic (the behaviour before 2026-12-16 revision).
///
/// When `user_low_spin_calibration` is true (the default) the lift below [`S_LOW_ANCHOR`] is
/// instead held constant at `CL(S_LOW_ANCHOR)`: a calibration chosen by the user from playing
/// experience (low-spin drives carry farther than the evidence-based law gives), with **no
/// measured basis**. It is the most lift that stays monotonic in S. Set it to false for the
/// evidence-based power law.
pub fn lift_coefficient_params(s: f64, a: &AeroParams) -> f64 {
    let s = s.max(0.0);
    let low = s < S_LOW_ANCHOR && a.lift_s0 > S_LOW_ANCHOR;
    let anchor = || lift_coefficient_s0(S_LOW_ANCHOR, a.cl_max, a.lift_s0);
    if low && a.user_low_spin_calibration {
        // User calibration: lift held at its S = 0.085 value (no measured basis).
        anchor()
    } else if low && a.low_spin_lift_exponent > 0.0 {
        anchor() * (s / S_LOW_ANCHOR).powf(a.low_spin_lift_exponent)
    } else {
        lift_coefficient_s0(s, a.cl_max, a.lift_s0)
    }
}

/// Drag coefficient for Reynolds number `re` and spin ratio `s`.
pub fn drag_coefficient(re: f64, s: f64, model: DragModel) -> f64 {
    let (s_ref, cd_ref) = reference_curve(re);
    let ds = s - s_ref;
    let extra = match model {
        DragModel::Linear { b } => b * ds,
        DragModel::Split { b_lo, b_hi, s_sat } => {
            if ds < 0.0 {
                b_lo * ds
            } else {
                b_hi * s_sat * (ds / s_sat).tanh()
            }
        }
    };
    (cd_ref + extra).max(CD_FLOOR)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FlagKind {
    ReynoldsBelowRange,
    ReynoldsAboveRange,
    SpinRatioAboveRange,
    SpinRatioBelowRange,
    ReverseMagnusRisk,
}

/// A warning that the flight left the range the coefficient model is supported on.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RangeFlag {
    pub kind: FlagKind,
    pub message: String,
    /// First time in flight the condition held, s.
    pub first_time_s: f64,
    /// Most extreme value reached (min Re, max Re, max S, or min S).
    pub extreme_value: f64,
}

/// Collects range flags during flight.
#[derive(Debug, Default, Clone)]
pub struct RangeMonitor {
    low_re: Option<(f64, f64)>,
    high_re: Option<(f64, f64)>,
    high_s: Option<(f64, f64)>,
    low_s: Option<(f64, f64)>,
    reverse: Option<(f64, f64)>,
}

fn upd(slot: &mut Option<(f64, f64)>, t: f64, v: f64, more_extreme: impl Fn(f64, f64) -> bool) {
    match slot {
        None => *slot = Some((t, v)),
        Some((_, e)) => {
            if more_extreme(v, *e) {
                *e = v;
            }
        }
    }
}

impl RangeMonitor {
    pub fn observe(&mut self, t: f64, re: f64, s: f64) {
        if re < RE_MIN_SUPPORTED {
            upd(&mut self.low_re, t, re, |a, b| a < b);
        }
        if re > RE_MAX_SUPPORTED {
            upd(&mut self.high_re, t, re, |a, b| a > b);
        }
        if s > S_MAX_SUPPORTED {
            upd(&mut self.high_s, t, s, |a, b| a > b);
        }
        if s < S_MIN_SUPPORTED && re > 0.0 {
            upd(&mut self.low_s, t, s, |a, b| a < b);
        }
        if s < S_REVERSE_MAGNUS && re < RE_REVERSE_MAGNUS {
            upd(&mut self.reverse, t, s, |a, b| a < b);
        }
    }

    pub fn finish(&self) -> Vec<RangeFlag> {
        let mut out = Vec::new();
        if let Some((t, v)) = self.low_re {
            out.push(RangeFlag {
                kind: FlagKind::ReynoldsBelowRange,
                message: format!(
                    "Reynolds number fell to {v:.0} (< {RE_MIN_SUPPORTED:.0}): drag-crisis region, CD is clamped at its Re 69 000 value and is likely underestimated"
                ),
                first_time_s: t,
                extreme_value: v,
            });
        }
        if let Some((t, v)) = self.high_re {
            out.push(RangeFlag {
                kind: FlagKind::ReynoldsAboveRange,
                message: format!(
                    "Reynolds number reached {v:.0} (> {RE_MAX_SUPPORTED:.0}): beyond the measured table, coefficients clamped"
                ),
                first_time_s: t,
                extreme_value: v,
            });
        }
        if let Some((t, v)) = self.high_s {
            out.push(RangeFlag {
                kind: FlagKind::SpinRatioAboveRange,
                message: format!(
                    "spin ratio reached {v:.3} (> {S_MAX_SUPPORTED}): beyond measured lift and drag data for modern balls; extrapolated"
                ),
                first_time_s: t,
                extreme_value: v,
            });
        }
        if let Some((t, v)) = self.low_s {
            out.push(RangeFlag {
                kind: FlagKind::SpinRatioBelowRange,
                message: format!(
                    "spin ratio fell to {v:.3} (< {S_MIN_SUPPORTED}, the lowest launch spin ratio in the reference data; lowest measured coefficient point 0.085): lift is extrapolated, carry is uncertain (low-spin drives differ by up to ~30 yd between models)"
                ),
                first_time_s: t,
                extreme_value: v,
            });
        }
        if let Some((t, v)) = self.reverse {
            out.push(RangeFlag {
                kind: FlagKind::ReverseMagnusRisk,
                message: format!(
                    "spin ratio {v:.3} below {S_REVERSE_MAGNUS} at Re below {RE_REVERSE_MAGNUS:.0}: lift may reverse (not modelled)"
                ),
                first_time_s: t,
                extreme_value: v,
            });
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_curve_hits_table() {
        for (re, s, cd, _) in reference_points() {
            let (sr, cdr) = reference_curve(re);
            assert!((sr - s).abs() < 1e-12 && (cdr - cd).abs() < 1e-12);
        }
        // Table values quoted in RESEARCH.md 5.2.
        let (_, cd) = reference_curve(184_000.0);
        assert!((cd - 0.2206).abs() < 1e-3);
        // Clamping.
        assert_eq!(reference_curve(10_000.0), reference_curve(69_000.0));
        assert_eq!(reference_curve(400_000.0), reference_curve(230_000.0));
    }

    #[test]
    fn lyu_lift_matches_table() {
        for (_, s, _, cl) in reference_points() {
            // RESEARCH.md says "within 0.01"; the largest gap is 0.014 at S = 0.17.
            assert!((lift_coefficient(s, 0.34) - cl).abs() < 0.015, "S {s}");
        }
    }

    #[test]
    fn lift_is_c1_and_saturates() {
        let e = 1e-7;
        let below = lift_coefficient(S0_LIFT - e, 0.34);
        let above = lift_coefficient(S0_LIFT + e, 0.34);
        assert!((above - below).abs() < 1e-6);
        let d_below =
            (lift_coefficient(S0_LIFT, 0.34) - lift_coefficient(S0_LIFT - 1e-5, 0.34)) / 1e-5;
        let d_above =
            (lift_coefficient(S0_LIFT + 1e-5, 0.34) - lift_coefficient(S0_LIFT, 0.34)) / 1e-5;
        assert!((d_below - d_above).abs() < 1e-3);
        assert!(lift_coefficient(2.0, 0.34) < 0.34 && lift_coefficient(2.0, 0.34) > 0.339);
        assert!(
            lift_coefficient(0.6, 0.34) > 0.30,
            "no negative lift at high S"
        );
    }

    #[test]
    fn drag_on_reference_curve_is_table() {
        for (re, s, cd, _) in reference_points() {
            for m in [DragModel::Linear { b: 0.4 }, FITTED.drag] {
                assert!((drag_coefficient(re, s, m) - cd).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn low_spin_lift_continuation() {
        let a = AeroParams {
            user_low_spin_calibration: false,
            ..FITTED
        };
        // Continuous at the anchor, unchanged at and above it.
        let at = lift_coefficient_params(S_LOW_ANCHOR, &a);
        let below = lift_coefficient_params(S_LOW_ANCHOR - 1e-9, &a);
        assert!((at - below).abs() < 1e-8);
        assert_eq!(
            lift_coefficient_params(0.1, &a),
            lift_coefficient_s0(0.1, a.cl_max, a.lift_s0)
        );
        // Power law below: more lift than the quadratic, still zero at zero spin.
        let q = lift_coefficient_s0(0.054, a.cl_max, a.lift_s0);
        let p = lift_coefficient_params(0.054, &a);
        assert!(p > q * 1.15 && p < q * 1.3, "{p} {q}");
        assert_eq!(lift_coefficient_params(0.0, &a), 0.0);
        // Exponent 0 restores the quadratic.
        let old = AeroParams {
            low_spin_lift_exponent: 0.0,
            ..a
        };
        assert_eq!(lift_coefficient_params(0.054, &old), q);
    }

    #[test]
    fn user_low_spin_calibration_holds_lift() {
        let a = FITTED;
        assert!(a.user_low_spin_calibration, "on by default");
        let anchor = lift_coefficient_s0(S_LOW_ANCHOR, a.cl_max, a.lift_s0);
        for s in [0.01, 0.03, 0.054, 0.07, 0.0849] {
            assert_eq!(lift_coefficient_params(s, &a), anchor);
        }
        // Unchanged at and above the anchor, and monotonic non-decreasing in S overall.
        for s in [0.085, 0.1, 0.2, 0.3, 0.5] {
            assert_eq!(
                lift_coefficient_params(s, &a),
                lift_coefficient_s0(s, a.cl_max, a.lift_s0)
            );
        }
        let mut prev = 0.0;
        for i in 0..200 {
            let cl = lift_coefficient_params(i as f64 * 0.005, &a);
            assert!(cl >= prev - 1e-15, "monotonic at S {}", i as f64 * 0.005);
            prev = cl;
        }
    }

    #[test]
    fn flags_raised() {
        let mut m = RangeMonitor::default();
        m.observe(0.0, 150_000.0, 0.2);
        assert!(m.finish().is_empty());
        m.observe(1.0, 50_000.0, 0.4);
        m.observe(2.0, 45_000.0, 0.5);
        let f = m.finish();
        assert!(f
            .iter()
            .any(|x| x.kind == FlagKind::ReynoldsBelowRange && x.extreme_value == 45_000.0));
        assert!(f
            .iter()
            .any(|x| x.kind == FlagKind::SpinRatioAboveRange && x.first_time_s == 1.0));
    }
}
