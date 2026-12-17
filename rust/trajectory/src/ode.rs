//! Dormand-Prince RK5(4) with adaptive step and event location; fixed-step RK4 for
//! convergence checks (RESEARCH.md section 7).
//!
//! The system is autonomous (`dy/dt = f(y)`), with a 9-component state
//! `[x, y, z, vx, vy, vz, wx, wy, wz]`.
//!
//! Dense output and events: the solution at any time inside an accepted step is obtained
//! by re-integrating a single step of the same method from the step start. Events are located
//! by Illinois-method root finding on that re-integrated step, so event times are as accurate
//! as the integrator itself.

pub type State = [f64; 9];

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Method {
    DormandPrince { rtol: f64, atol: f64, h_max: f64 },
    Rk4 { dt: f64 },
}

impl Method {
    pub fn adaptive(rtol: f64, h_max: f64) -> Self {
        Method::DormandPrince {
            rtol,
            atol: rtol,
            h_max,
        }
    }
}

fn axpy(y: &State, h: f64, ks: &[(&State, f64)]) -> State {
    let mut out = *y;
    for (k, c) in ks {
        if *c != 0.0 {
            for (o, ki) in out.iter_mut().zip(k.iter()) {
                *o += h * c * ki;
            }
        }
    }
    out
}

/// One step of size `h`. Returns the new state and (for DP) the scaled error norm.
pub fn step<F: Fn(&State) -> State>(f: &F, y: &State, h: f64, method: Method) -> (State, f64) {
    match method {
        Method::Rk4 { .. } => {
            let k1 = f(y);
            let k2 = f(&axpy(y, h, &[(&k1, 0.5)]));
            let k3 = f(&axpy(y, h, &[(&k2, 0.5)]));
            let k4 = f(&axpy(y, h, &[(&k3, 1.0)]));
            (
                axpy(
                    y,
                    h,
                    &[
                        (&k1, 1.0 / 6.0),
                        (&k2, 1.0 / 3.0),
                        (&k3, 1.0 / 3.0),
                        (&k4, 1.0 / 6.0),
                    ],
                ),
                0.0,
            )
        }
        Method::DormandPrince { rtol, atol, .. } => {
            let k1 = f(y);
            let k2 = f(&axpy(y, h, &[(&k1, 1.0 / 5.0)]));
            let k3 = f(&axpy(y, h, &[(&k1, 3.0 / 40.0), (&k2, 9.0 / 40.0)]));
            let k4 = f(&axpy(
                y,
                h,
                &[(&k1, 44.0 / 45.0), (&k2, -56.0 / 15.0), (&k3, 32.0 / 9.0)],
            ));
            let k5 = f(&axpy(
                y,
                h,
                &[
                    (&k1, 19372.0 / 6561.0),
                    (&k2, -25360.0 / 2187.0),
                    (&k3, 64448.0 / 6561.0),
                    (&k4, -212.0 / 729.0),
                ],
            ));
            let k6 = f(&axpy(
                y,
                h,
                &[
                    (&k1, 9017.0 / 3168.0),
                    (&k2, -355.0 / 33.0),
                    (&k3, 46732.0 / 5247.0),
                    (&k4, 49.0 / 176.0),
                    (&k5, -5103.0 / 18656.0),
                ],
            ));
            let y5 = axpy(
                y,
                h,
                &[
                    (&k1, 35.0 / 384.0),
                    (&k3, 500.0 / 1113.0),
                    (&k4, 125.0 / 192.0),
                    (&k5, -2187.0 / 6784.0),
                    (&k6, 11.0 / 84.0),
                ],
            );
            let k7 = f(&y5);
            // Error coefficients b5 - b4.
            let e = [
                71.0 / 57600.0,
                0.0,
                -71.0 / 16695.0,
                71.0 / 1920.0,
                -17253.0 / 339200.0,
                22.0 / 525.0,
                -1.0 / 40.0,
            ];
            let ks = [&k1, &k2, &k3, &k4, &k5, &k6, &k7];
            let mut acc = 0.0;
            for i in 0..9 {
                let mut err = 0.0;
                for (k, c) in ks.iter().zip(e.iter()) {
                    err += c * k[i];
                }
                err *= h;
                let sc = atol + rtol * y[i].abs().max(y5[i].abs());
                acc += (err / sc).powi(2);
            }
            (y5, (acc / 9.0).sqrt())
        }
    }
}

/// An event function: detected when `g` goes from > 0 to <= 0 across a step.
pub struct Event<'a> {
    pub g: &'a dyn Fn(&State) -> f64,
    pub terminal: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EventHit {
    pub index: usize,
    pub t: f64,
    pub y: State,
}

/// Accepted steps of an integration.
#[derive(Debug, Clone)]
pub struct Trajectory {
    pub t: Vec<f64>,
    pub y: Vec<State>,
    pub method: Method,
}

impl Trajectory {
    pub fn t_end(&self) -> f64 {
        *self.t.last().unwrap_or(&0.0)
    }
    pub fn y_end(&self) -> State {
        *self.y.last().expect("non-empty trajectory")
    }

    /// State at time `t` (clamped to the covered interval), by re-integrating one step
    /// from the start of the containing accepted step.
    pub fn sample<F: Fn(&State) -> State>(&self, f: &F, t: f64) -> State {
        let t0 = self.t[0];
        if t <= t0 {
            return self.y[0];
        }
        if t >= self.t_end() {
            return self.y_end();
        }
        let k = self.t.partition_point(|&tk| tk <= t) - 1;
        let h = t - self.t[k];
        if h == 0.0 {
            return self.y[k];
        }
        step(f, &self.y[k], h, self.method).0
    }
}

fn locate<F: Fn(&State) -> State>(
    f: &F,
    g: &dyn Fn(&State) -> f64,
    y0: &State,
    h: f64,
    g0: f64,
    g1: f64,
    method: Method,
) -> (f64, State) {
    // Illinois (modified regula falsi) on tau in [0, h].
    let (mut a, mut b, mut ga, mut gb) = (0.0_f64, h, g0, g1);
    let mut side = 0;
    let mut best = (b, step(f, y0, b, method).0);
    for _ in 0..200 {
        if (b - a).abs() < 1e-13 * (1.0 + h) {
            break;
        }
        let c = if (ga - gb).abs() > 0.0 {
            (a * gb - b * ga) / (gb - ga)
        } else {
            0.5 * (a + b)
        };
        let c = c.clamp(a.min(b), a.max(b));
        let yc = step(f, y0, c, method).0;
        let gc = g(&yc);
        if gc > 0.0 {
            a = c;
            ga = gc;
            if side == -1 {
                gb *= 0.5;
            }
            side = -1;
        } else {
            b = c;
            gb = gc;
            best = (c, yc);
            if side == 1 {
                ga *= 0.5;
            }
            side = 1;
        }
        if gc == 0.0 {
            break;
        }
    }
    best
}

/// Integrate from `(t0, y0)` until a terminal event or `t_max`.
/// Returns the trajectory (truncated at the terminal event) and all events found.
pub fn integrate<F: Fn(&State) -> State>(
    f: &F,
    y0: State,
    t0: f64,
    method: Method,
    h_init: f64,
    t_max: f64,
    events: &[Event<'_>],
) -> (Trajectory, Vec<EventHit>) {
    let mut traj = Trajectory {
        t: vec![t0],
        y: vec![y0],
        method,
    };
    let mut hits = Vec::new();
    let (mut t, mut y) = (t0, y0);
    let mut h = match method {
        Method::Rk4 { dt } => dt,
        Method::DormandPrince { h_max, .. } => h_init.min(h_max),
    };
    let mut g_prev: Vec<f64> = events.iter().map(|e| (e.g)(&y)).collect();
    while t < t_max {
        let h_try = h.min(t_max - t);
        let (yn, err) = step(f, &y, h_try, method);
        if let Method::DormandPrince { .. } = method {
            if err > 1.0 || !err.is_finite() {
                h = h_try * (0.9 * err.powf(-0.2)).clamp(0.1, 0.9);
                if h < 1e-12 {
                    break;
                }
                continue;
            }
        }
        // Accepted step: look for events.
        let mut terminal: Option<EventHit> = None;
        let mut step_hits = Vec::new();
        let g_new: Vec<f64> = events.iter().map(|e| (e.g)(&yn)).collect();
        for (i, ev) in events.iter().enumerate() {
            if g_prev[i] > 0.0 && g_new[i] <= 0.0 {
                let (tau, ye) = locate(f, ev.g, &y, h_try, g_prev[i], g_new[i], method);
                let hit = EventHit {
                    index: i,
                    t: t + tau,
                    y: ye,
                };
                if ev.terminal {
                    if terminal.is_none_or(|th| hit.t < th.t) {
                        terminal = Some(hit);
                    }
                } else {
                    step_hits.push(hit);
                }
            }
        }
        if let Some(th) = terminal {
            hits.extend(step_hits.into_iter().filter(|e| e.t <= th.t));
            hits.push(th);
            traj.t.push(th.t);
            traj.y.push(th.y);
            return (traj, hits);
        }
        hits.extend(step_hits);
        t += h_try;
        y = yn;
        traj.t.push(t);
        traj.y.push(y);
        g_prev = g_new;
        if let Method::DormandPrince { h_max, .. } = method {
            let fac = if err == 0.0 {
                5.0
            } else {
                (0.9 * err.powf(-0.2)).clamp(0.2, 5.0)
            };
            h = (h_try * fac).min(h_max);
        }
    }
    (traj, hits)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exponential_decay_accuracy() {
        let f = |y: &State| {
            let mut d = [0.0; 9];
            d[0] = -y[0];
            d
        };
        let mut y0 = [0.0; 9];
        y0[0] = 1.0;
        let (tr, _) = integrate(&f, y0, 0.0, Method::adaptive(1e-10, 0.5), 1e-3, 5.0, &[]);
        assert!((tr.y_end()[0] - (-5.0f64).exp()).abs() < 1e-9);
        let mid = tr.sample(&f, 2.345);
        assert!((mid[0] - (-2.345f64).exp()).abs() < 1e-9);
    }

    #[test]
    fn event_location() {
        // Falling object z = 10 - t^2/2 crosses 0 at t = sqrt(20).
        let f = |y: &State| {
            let mut d = [0.0; 9];
            d[2] = y[5];
            d[5] = -1.0;
            d
        };
        let mut y0 = [0.0; 9];
        y0[2] = 10.0;
        let g = |y: &State| y[2];
        let ev = [Event {
            g: &g,
            terminal: true,
        }];
        for m in [Method::adaptive(1e-9, 0.05), Method::Rk4 { dt: 0.01 }] {
            let (_, hits) = integrate(&f, y0, 0.0, m, 1e-3, 100.0, &ev);
            assert!(
                (hits[0].t - 20f64.sqrt()).abs() < 1e-10,
                "{m:?} {}",
                hits[0].t
            );
        }
    }
}
