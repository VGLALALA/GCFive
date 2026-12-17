//! Equations of motion in the air (RESEARCH.md 5.1, 6).

use crate::aero::{
    drag_coefficient, lift_coefficient_params, AeroParams, RangeMonitor, RHO_REF_SPIN,
};
use crate::atmosphere::{AirState, Wind};
use crate::ball::Ball;
use crate::ode::State;
use crate::units::G;
use crate::vec3::{cross, dot, norm, sub, V3};

/// Everything the flight derivative needs.
#[derive(Debug, Clone, Copy)]
pub struct FlightModel {
    pub rho: f64,
    pub mu: f64,
    pub wind: Wind,
    pub mass: f64,
    pub radius: f64,
    pub area: f64,
    pub kd: f64,
    pub kl: f64,
    pub aero: AeroParams,
}

impl FlightModel {
    pub fn new(air: &AirState, wind: Wind, ball: &Ball, aero: AeroParams) -> Self {
        Self {
            rho: air.density_kg_m3,
            mu: air.viscosity_pa_s,
            wind,
            mass: ball.mass_kg,
            radius: ball.radius(),
            area: ball.area(),
            kd: ball.drag_multiplier,
            kl: ball.lift_multiplier,
            aero,
        }
    }

    fn air_velocity(&self, y: &State) -> V3 {
        sub([y[3], y[4], y[5]], self.wind.velocity_at(y[2]))
    }

    /// `(Re, S)` at a state.
    pub fn re_s(&self, y: &State) -> (f64, f64) {
        let u = self.air_velocity(y);
        let un = norm(u);
        if un < 1e-9 {
            return (0.0, 0.0);
        }
        let w = [y[6], y[7], y[8]];
        let w_par = dot(w, u) / un;
        let w_perp = (dot(w, w) - w_par * w_par).max(0.0).sqrt();
        (
            self.rho * un * 2.0 * self.radius / self.mu,
            w_perp * self.radius / un,
        )
    }

    /// `(CD, CL)` at a state (multipliers included).
    pub fn coefficients(&self, y: &State) -> (f64, f64) {
        let (re, s) = self.re_s(y);
        (
            self.kd * drag_coefficient(re, s, self.aero.drag),
            self.kl * lift_coefficient_params(s, &self.aero),
        )
    }

    pub fn deriv(&self, y: &State) -> State {
        let mut d = [0.0; 9];
        d[0] = y[3];
        d[1] = y[4];
        d[2] = y[5];
        d[5] = -G;
        if self.rho <= 0.0 {
            return d;
        }
        let u = self.air_velocity(y);
        let un = norm(u);
        if un < 1e-9 {
            return d;
        }
        let w = [y[6], y[7], y[8]];
        let (cd, cl) = self.coefficients(y);
        let q_over_m = 0.5 * self.rho * self.area * un * un / self.mass;
        // Drag along -u_hat.
        for i in 0..3 {
            d[3 + i] -= q_over_m * cd * u[i] / un;
        }
        // Lift along (w x u)/|w x u|.
        let l = cross(w, u);
        let ln = norm(l);
        if ln > 1e-12 * un {
            for i in 0..3 {
                d[3 + i] += q_over_m * cl * l[i] / ln;
            }
        }
        // Spin decay [S]: dw/dt = -c (rho/rho_ref) |u| w / R.
        let k = self.aero.spin_decay_c * (self.rho / RHO_REF_SPIN) * un / self.radius;
        for i in 0..3 {
            d[6 + i] = -k * w[i];
        }
        d
    }

    /// Observe every accepted point of a flight for range flags.
    pub fn monitor(&self, ts: &[f64], ys: &[State]) -> RangeMonitor {
        let mut m = RangeMonitor::default();
        for (t, y) in ts.iter().zip(ys) {
            let (re, s) = self.re_s(y);
            m.observe(*t, re, s);
        }
        m
    }
}
