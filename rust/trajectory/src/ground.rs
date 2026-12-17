//! Bounce (Penner's rotated rigid surface, RESEARCH.md 8.2) and roll (section 9).
//!
//! Penner's equations and constants (15.4 deg, 18.6 m/s, 44.4 deg, the restitution
//! polynomial) are from memory in RESEARCH.md [M]; the sidespin/3D handling, bounce-to-roll
//! thresholds and the firmness mapping are assumptions [A].

use serde::Serialize;

use crate::course::{GroundParams, Plane};
use crate::flight::FlightModel;
use crate::ode::{integrate, Event, Method, State, Trajectory};
use crate::units::G;
use crate::vec3::{add, cross, dot, norm, normalize, reject, scale, V3};

/// Rebound normal speed below which bouncing ends (also = hop apex below ~5 mm) [A].
pub const MIN_REBOUND_MPS: f64 = 0.313;
const MAX_BOUNCES: usize = 40;
const ROLL_DT: f64 = 0.002;
const SLIDE_DT: f64 = 0.0005;
const MAX_ROLL_TIME: f64 = 60.0;

/// One impact.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct BounceRecord {
    pub t_s: f64,
    pub position: V3,
    pub v_in: V3,
    pub v_out: V3,
    pub w_in: V3,
    pub w_out: V3,
    /// Restitution applied in the rotated frame.
    pub restitution: f64,
    /// True if the ball reached rolling during contact.
    pub gripped: bool,
}

/// Result of a single impact.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Impact {
    pub v_out: V3,
    pub w_out: V3,
    /// Rebound speed along the surface normal (upward positive).
    pub vn_out: f64,
    pub restitution: f64,
    pub gripped: bool,
}

/// Penner bounce on a surface with upward normal `n`. `k` = I/(m R^2).
pub fn bounce(v: V3, w: V3, n: V3, radius: f64, k: f64, gp: &GroundParams) -> Impact {
    let vn = -dot(v, n); // into the ground, positive
    let vt_vec = reject(v, n);
    let vt = norm(vt_vec);
    let t_hat = if vt > 1e-9 {
        scale(vt_vec, 1.0 / vt)
    } else {
        // Vertical impact: pick any tangent (projection of x, else y).
        let c = reject([1.0, 0.0, 0.0], n);
        if norm(c) > 1e-6 {
            normalize(c)
        } else {
            normalize(reject([0.0, 1.0, 0.0], n))
        }
    };
    let s_hat = cross(n, t_hat); // left of travel
    let vi = vt.hypot(vn);
    let phi_deg = vn.atan2(vt).to_degrees();
    let theta_c = (gp.k_theta * 15.4 * (vi / 18.6) * (phi_deg / 44.4))
        .clamp(0.0, 45.0)
        .to_radians();
    let (st, ct) = theta_c.sin_cos();
    let vt_r = vt * ct - vn * st;
    let vn_r = vt * st + vn * ct;
    let e_raw = if vn_r <= 20.0 {
        0.510 - 0.0375 * vn_r + 0.000903 * vn_r * vn_r
    } else {
        0.120
    };
    let e = (gp.k_e * e_raw).clamp(0.0, gp.e_cap);
    let impulse = (1.0 + e) * vn_r.max(0.0); // normal impulse per unit mass
    let w_back = -dot(w, s_hat); // backspin positive
    let w_t = dot(w, t_hat);
    let w_n = dot(w, n);
    let grip_frac = k / (1.0 + k); // 2/7 for a uniform sphere

    // In the incident plane.
    let slip = vt_r + radius * w_back;
    let gripped = gp.mu * impulse >= grip_frac * slip.abs();
    let (vt_r_out, w_back_out) = if gripped {
        let vo = (vt_r - k * radius * w_back) / (1.0 + k);
        (vo, -vo / radius)
    } else {
        let sg = slip.signum();
        (
            vt_r - sg * gp.mu * impulse,
            w_back - sg * gp.mu * impulse / (k * radius),
        )
    };
    // Lateral: spin about the travel direction gives a small sideways kick [A].
    let slip_s = radius * w_t;
    let (vs_out, w_t_out) = if gp.mu * impulse >= grip_frac * slip_s.abs() {
        let vo = -k * radius * w_t / (1.0 + k);
        (vo, -vo / radius)
    } else {
        let sg = slip_s.signum();
        (
            -sg * gp.mu * impulse,
            w_t - sg * gp.mu * impulse / (k * radius),
        )
    };
    let vn_r_out = e * vn_r;
    let vt_out = vt_r_out * ct - vn_r_out * st;
    let vn_out = vt_r_out * st + vn_r_out * ct;
    let v_out = add(
        add(scale(t_hat, vt_out), scale(n, vn_out)),
        scale(s_hat, vs_out),
    );
    let w_out = add(
        add(scale(s_hat, -w_back_out), scale(t_hat, w_t_out)),
        scale(n, 0.5 * w_n),
    );
    Impact {
        v_out,
        w_out,
        vn_out,
        restitution: e,
        gripped,
    }
}

/// Everything after first ground contact.
#[derive(Debug, Clone)]
pub struct GroundOutcome {
    /// Airborne hops between bounces (each starts at a bounce).
    pub hops: Vec<Trajectory>,
    pub bounces: Vec<BounceRecord>,
    /// Sliding and rolling samples `(t, state)`, first sample at the end of bouncing.
    pub roll: Vec<(f64, State)>,
    pub rest_t: f64,
    pub rest: State,
    /// True if the ball was still moving downhill when the roll time limit was reached.
    pub still_rolling: bool,
}

fn pack(r: V3, v: V3, w: V3) -> State {
    [r[0], r[1], r[2], v[0], v[1], v[2], w[0], w[1], w[2]]
}

fn unpack(y: &State) -> (V3, V3, V3) {
    ([y[0], y[1], y[2]], [y[3], y[4], y[5]], [y[6], y[7], y[8]])
}

/// Simulate bounces and roll from the first-contact state at time `t0`.
pub fn run(
    model: &FlightModel,
    plane: &Plane,
    gp: &GroundParams,
    k: f64,
    t0: f64,
    y0: State,
    rtol: f64,
) -> GroundOutcome {
    let n = plane.normal();
    let radius = model.radius;
    let (mut t, mut y) = (t0, y0);
    let mut hops = Vec::new();
    let mut bounces = Vec::new();
    let f = |s: &State| model.deriv(s);
    let gfun = |s: &State| s[2] - plane.height(s[0], s[1]);
    let events = [Event {
        g: &gfun,
        terminal: true,
    }];
    let method = Method::adaptive(rtol, 0.01);
    loop {
        let (r, v, w) = unpack(&y);
        let imp = bounce(v, w, n, radius, k, gp);
        bounces.push(BounceRecord {
            t_s: t,
            position: r,
            v_in: v,
            v_out: imp.v_out,
            w_in: w,
            w_out: imp.w_out,
            restitution: imp.restitution,
            gripped: imp.gripped,
        });
        // Put the ball exactly on the plane.
        let r_on = [r[0], r[1], plane.height(r[0], r[1])];
        y = pack(r_on, imp.v_out, imp.w_out);
        let hop_min = MIN_REBOUND_MPS.max((2.0 * G * n[2] * 0.005).sqrt());
        if imp.vn_out < hop_min || bounces.len() >= MAX_BOUNCES {
            // Remove the normal component and start rolling.
            let v_t = reject(imp.v_out, n);
            y = pack(r_on, v_t, imp.w_out);
            break;
        }
        let (traj, hits) = integrate(&f, y, t, method, 1e-3, t + 20.0, &events);
        match hits.last() {
            Some(h) => {
                t = h.t;
                y = h.y;
                hops.push(traj);
            }
            None => {
                // No re-contact within 20 s (should not happen): stop here.
                t = traj.t_end();
                y = traj.y_end();
                hops.push(traj);
                break;
            }
        }
    }
    let (roll, rest_t, rest, still_rolling) = roll_out(plane, gp, radius, k, t, y);
    GroundOutcome {
        hops,
        bounces,
        roll,
        rest_t,
        rest,
        still_rolling,
    }
}

/// Slide (if the spin does not match rolling) then roll on the plane until rest.
fn roll_out(
    plane: &Plane,
    gp: &GroundParams,
    radius: f64,
    k: f64,
    t0: f64,
    y0: State,
) -> (Vec<(f64, State)>, f64, State, bool) {
    let n = plane.normal();
    let cos_a = n[2];
    let g_vec = [0.0, 0.0, -G];
    let g_t = reject(g_vec, n);
    let (mut r, v0, mut w) = unpack(&y0);
    let mut v = reject(v0, n);
    let mut t = t0;
    let mut out = vec![(t, pack(r, v, w))];
    let contact_vel = |v: V3, w: V3| reject(add(v, cross(w, scale(n, -radius))), n);

    // Sliding phase [A, standard]: kinetic friction mu g cos(a) against the slip.
    let mut slip = contact_vel(v, w);
    let mut guard = 0;
    while norm(slip) > 1e-3 && guard < 200_000 {
        guard += 1;
        let s_hat = normalize(slip);
        let a = add(scale(s_hat, -gp.mu * G * cos_a), g_t);
        let dw = scale(cross(n, s_hat), gp.mu * G * cos_a / (k * radius));
        let v_new = add(v, scale(a, SLIDE_DT));
        r = add(r, scale(add(v, v_new), 0.5 * SLIDE_DT));
        v = v_new;
        w = add(w, scale(dw, SLIDE_DT));
        t += SLIDE_DT;
        let slip_new = contact_vel(v, w);
        out.push((t, pack(r, v, w)));
        if dot(slip_new, slip) <= 0.0 {
            break;
        }
        slip = slip_new;
    }
    // Rolling without slipping.
    let a_rr = (5.0 / 7.0) * G * gp.rho_g * cos_a;
    let g_eff = scale(g_t, 1.0 / (1.0 + k));
    let roll_w = |v: V3| scale(cross(n, v), 1.0 / radius);
    w = roll_w(v);
    let t_start = t;
    loop {
        if t - t_start > MAX_ROLL_TIME {
            return (out, t, pack(r, v, w), true);
        }
        let speed = norm(v);
        let dir = if speed > 1e-9 {
            scale(v, 1.0 / speed)
        } else {
            if norm(g_eff) <= a_rr {
                let rest = pack(r, [0.0; 3], [0.0; 3]);
                out.push((t, rest));
                return (out, t, rest, false);
            }
            normalize(g_eff)
        };
        let a = add(scale(dir, -a_rr), g_eff);
        let v_new = add(v, scale(a, ROLL_DT));
        if speed > 1e-9 && dot(v_new, v) <= 0.0 {
            // Stops within this step: exact partial step.
            let a_along = -dot(a, dir);
            let ts = if a_along > 0.0 {
                (speed / a_along).min(ROLL_DT)
            } else {
                ROLL_DT
            };
            r = add(r, add(scale(v, ts), scale(a, 0.5 * ts * ts)));
            t += ts;
            v = [0.0; 3];
            w = [0.0; 3];
            out.push((t, pack(r, v, w)));
            continue;
        }
        r = add(r, scale(add(v, v_new), 0.5 * ROLL_DT));
        v = v_new;
        w = roll_w(v);
        t += ROLL_DT;
        out.push((t, pack(r, v, w)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::course::Course;

    fn gp() -> GroundParams {
        // Penner's own constants.
        Course {
            firmness: crate::course::PENNER_FIRMNESS,
            ..Course::default()
        }
        .ground_params(0.0, 1.0)
    }

    #[test]
    fn penner_driver_cross_check() {
        // RESEARCH.md 8.2: 28.6 m/s, 36 deg, 2250 rpm -> ~10.6 m/s at ~34.6 deg, e ~0.36 vertical,
        // ~4580 rpm topspin.
        let phi = 36f64.to_radians();
        let v = [28.6 * phi.cos(), 0.0, -28.6 * phi.sin()];
        let w = [0.0, -crate::units::rpm_to_rad_s(2250.0), 0.0];
        let imp = bounce(v, w, [0.0, 0.0, 1.0], 0.021335, 0.4, &gp());
        let speed = norm(imp.v_out);
        let ang = imp.v_out[2].atan2(imp.v_out[0]).to_degrees();
        assert!(imp.gripped);
        assert!((speed - 10.6).abs() < 0.3, "speed {speed}");
        assert!((ang - 34.6).abs() < 1.0, "angle {ang}");
        assert!((imp.v_out[2] / (28.6 * phi.sin()) - 0.36).abs() < 0.03);
        let topspin = crate::units::rad_s_to_rpm(imp.w_out[1]);
        assert!((topspin - 4580.0).abs() < 150.0, "topspin {topspin}");
    }

    #[test]
    fn wedge_backspin_checks() {
        // Steep, high-backspin wedge on a green: forward speed strongly reduced.
        let c = Course {
            surface: crate::course::Surface::Green,
            ..Course::default()
        };
        let phi = 51f64.to_radians();
        let sp = 49.0 * crate::units::MPH;
        let v = [sp * phi.cos(), 0.0, -sp * phi.sin()];
        let w = [0.0, -crate::units::rpm_to_rad_s(9000.0), 0.0];
        let imp = bounce(
            v,
            w,
            [0.0, 0.0, 1.0],
            0.021335,
            0.4,
            &c.ground_params(0.0, 1.0),
        );
        assert!(imp.v_out[0] < 0.5 * sp * phi.cos());
    }
}
