//! TEST-ONLY literal port of the old Python model (`trajectory_simulation/ball.py`
//! `Ball.hit_from_data/update/bounce` and `flightDataCalculation.py`
//! `simulate_shot/get_trajectory_metrics`), bugs included, as a comparison baseline.
//! Python is not installed, so the port could not be checked against a Python run.
//! Frame of the old code: x forward, y up, z lateral.
//!
//! Run `cargo test --test legacy_baseline -- --nocapture` to print the comparison table.

use golf_trajectory::fit::predict;
use golf_trajectory::reference::TRACKMAN;
use golf_trajectory::AeroParams;

type V = [f64; 3];

fn add(a: V, b: V) -> V {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn sub(a: V, b: V) -> V {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn mul(a: V, s: f64) -> V {
    [a[0] * s, a[1] * s, a[2] * s]
}
fn dot(a: V, b: V) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: V, b: V) -> V {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn length(a: V) -> f64 {
    dot(a, a).sqrt()
}
fn normalized(a: V) -> V {
    let l = length(a);
    if l == 0.0 {
        [0.0; 3]
    } else {
        mul(a, 1.0 / l)
    }
}
fn project(v: V, n: V) -> V {
    let nn = normalized(n);
    mul(nn, dot(v, nn))
}
fn angle_between(a: V, b: V) -> f64 {
    dot(normalized(a), normalized(b)).clamp(-1.0, 1.0).acos()
}
fn limit_length(v: V, l: f64) -> V {
    let cur = length(v);
    if cur == 0.0 {
        return v;
    }
    if cur > l.abs() {
        return mul(normalized(v), l);
    }
    v
}
fn rotate(axis: V, angle: f64, v: V) -> V {
    let a = normalized(axis);
    let (x, y, z) = (a[0], a[1], a[2]);
    let (c, s) = (angle.cos(), angle.sin());
    let cc = 1.0 - c;
    let m = [
        [x * x * cc + c, x * y * cc - z * s, x * z * cc + y * s],
        [y * x * cc + z * s, y * y * cc + c, y * z * cc - x * s],
        [z * x * cc - y * s, z * y * cc + x * s, z * z * cc + c],
    ];
    [dot(m[0], v), dot(m[1], v), dot(m[2], v)]
}

struct OldBall {
    position: V,
    velocity: V,
    omega: V,
}

const MASS: f64 = 0.04592623;
const RADIUS: f64 = 0.021335;
const U_K: f64 = 0.4;
const RHO: f64 = 1.225;
const MU: f64 = 0.00001802;
const NU_G: f64 = 0.0012;

impl OldBall {
    fn area() -> f64 {
        std::f64::consts::PI * RADIUS * RADIUS
    }
    fn inertia() -> f64 {
        0.4 * MASS * RADIUS * RADIUS
    }

    fn hit_from_data(speed_mph: f64, vla: f64, hla: f64, total_spin: f64, spin_axis: f64) -> Self {
        let v = [speed_mph * 0.44704, 0.0, 0.0];
        let rz = |p: V| rotate([0.0, 0.0, 1.0], vla.to_radians(), p);
        let rx = |p: V| rotate([1.0, 0.0, 0.0], hla.to_radians(), p);
        let velocity = rx(rz(v));
        let spin = [0.0, 0.0, total_spin * 0.10472];
        let omega = rotate([1.0, 0.0, 0.0], -spin_axis.to_radians(), spin);
        Self {
            position: [0.0, 0.05, 0.0],
            velocity,
            omega,
        }
    }

    fn update(&mut self, delta: f64) {
        let on_ground = self.position[1] < 0.022;
        let f_g = [0.0, -9.81 * MASS, 0.0];
        let (mut f_m, mut f_d, mut f_f, mut f_gd) = ([0.0; 3], [0.0; 3], [0.0; 3], [0.0; 3]);
        let (mut t_d, mut t_f, mut t_g) = ([0.0; 3], [0.0; 3], [0.0; 3]);
        if on_ground {
            f_gd = mul(self.velocity, -6.0 * std::f64::consts::PI * RADIUS * NU_G);
            f_gd[1] = 0.0;
            let b_vel = add(
                mul(cross([0.0, 1.0, 0.0], self.omega), RADIUS),
                self.velocity,
            );
            if length(b_vel) < 0.05 {
                let b_dir = normalized(self.velocity);
                f_f = mul(b_dir, -U_K * MASS * 9.81);
            } else {
                let b_dir = normalized(b_vel);
                f_f = mul(b_dir, -U_K * MASS * 9.81);
                t_f = cross([0.0, -RADIUS, 0.0], f_f);
            }
            if length(self.omega) != 0.0 {
                t_g = mul(
                    normalized(self.omega),
                    -6.0 * std::f64::consts::PI * RADIUS * NU_G,
                );
            }
        } else {
            let speed = length(self.velocity);
            let spin = if speed > 0.5 {
                length(self.omega) * RADIUS / speed
            } else {
                0.0
            };
            let re = RHO * speed * RADIUS * 2.0 / MU;
            let s = 0.5 * RHO * Self::area() * RADIUS * (-3.25 * spin + 1.99);
            let cd = if re < 50000.0 {
                0.6
            } else if re < 87500.0 {
                0.000000000129 * re * re - 0.0000225 * re + 1.50
            } else {
                0.00000000001925 * re * re - 0.0000052 * re + 0.56
            };
            f_m = mul(cross(self.omega, self.velocity), s);
            t_d = mul(
                self.omega,
                -8.0 * std::f64::consts::PI * MU * RADIUS.powi(3),
            );
            f_d = mul(self.velocity, -speed * cd * RHO * Self::area() / 2.0);
        }
        let f = add(add(add(add(f_g, f_d), f_m), f_f), f_gd);
        let t = add(add(t_d, t_f), t_g);
        self.velocity = add(self.velocity, mul(f, delta / MASS));
        self.omega = add(self.omega, mul(t, delta / Self::inertia()));
        let mut next = add(self.position, mul(self.velocity, delta));
        if next[1] < 0.0 && self.velocity[1] < 0.0 {
            self.velocity = self.bounce(self.velocity, [0.0, 1.0, 0.0]);
            next[1] = 0.0;
            if self.velocity[1].abs() < 0.05 {
                self.velocity[1] = 0.0;
                if length(self.velocity) < 0.1 {
                    self.velocity = [0.0; 3];
                }
            }
        }
        self.position = next;
    }

    fn bounce(&mut self, vel: V, normal: V) -> V {
        let vel_norm = project(vel, normal);
        let speed_norm = length(vel_norm);
        let mut vel_orth = sub(vel, vel_norm);
        let speed_orth = length(vel_orth);
        let omg_norm = project(self.omega, normal);
        let mut omg_orth = sub(self.omega, omg_norm);
        let speed = length(self.velocity);
        let theta_1 = angle_between(self.velocity, normal);
        let theta_c = 15.4 * speed * theta_1 / 18.6 / 44.4;
        let v2_orth =
            5.0 / 7.0 * speed * (theta_1 - theta_c).sin() - 2.0 * RADIUS * length(omg_norm) / 7.0;
        if speed_orth < 0.01 {
            vel_orth = [0.0; 3];
        } else {
            vel_orth = limit_length(vel_orth, v2_orth);
        }
        let w2h = v2_orth / RADIUS;
        if length(omg_orth) < 0.1 {
            omg_orth = [0.0; 3];
        } else {
            omg_orth = limit_length(omg_orth, w2h);
        }
        let e = if speed_norm < 20.0 {
            0.12
        } else {
            0.510 - 0.0375 * speed_norm + 0.000903 * speed_norm * speed_norm
        };
        let vel_norm = mul(vel_norm, -e);
        self.omega = add(omg_norm, omg_orth);
        add(vel_norm, vel_orth)
    }
}

/// `get_trajectory_metrics`: (carry yd, total yd, apex ft, descending angle deg).
fn old_metrics(speed_mph: f64, vla: f64, hla: f64, spin: f64, axis: f64) -> (f64, f64, f64, f64) {
    let mut ball = OldBall::hit_from_data(speed_mph, vla, hla, spin, axis);
    let delta = 0.01;
    let mut positions = vec![ball.position];
    let mut time = 0.0;
    while time < 20.0 {
        ball.update(delta);
        positions.push(ball.position);
        time += delta;
        if ball.position[1] <= 0.0 && length(ball.velocity) < 0.01 {
            break;
        }
    }
    let idx = positions
        .iter()
        .enumerate()
        .position(|(i, p)| p[1] <= 0.0 && i > 0)
        .expect("lands");
    let hz = |p: V| p[0].hypot(p[2]);
    let carry = hz(positions[idx]) * 1.09361;
    let total = hz(*positions.last().unwrap()) * 1.09361;
    let apex = positions.iter().map(|p| p[1]).fold(f64::MIN, f64::max) * 3.28084;
    let angle = if idx < 2 {
        0.0
    } else {
        let (a, b) = (positions[idx - 1], positions[idx - 2]);
        let dxz = (a[0] - b[0]).hypot(a[2] - b[2]);
        (-(a[1] - b[1])).atan2(dxz).to_degrees()
    };
    (carry, total, apex, angle)
}

#[test]
fn old_hla_bug_reproduced() {
    // RESEARCH.md 2: VLA 10.4, HLA 2 starts 0.37 deg offline instead of 2 deg.
    let b = OldBall::hit_from_data(171.0, 10.4, 2.0, 2545.0, 0.0);
    let dir = b.velocity[2].atan2(b.velocity[0]).to_degrees();
    assert!((dir.abs() - 0.37).abs() < 0.02, "{dir}");
}

#[test]
fn old_vs_new_on_reference_shots() {
    let new_params = AeroParams::default();
    println!("| Tour | Club | Set | TrackMan carry | Old carry | Old err % | New carry | New err % | TrackMan apex yd | Old apex yd | New apex yd | TrackMan land | Old land | New land |");
    println!("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|");
    let (mut se_old, mut se_new, mut n) = (0.0, 0.0, 0.0);
    for r in TRACKMAN.iter() {
        let (oc, _, oa_ft, ol) = old_metrics(r.ball_mph, r.launch_deg, 0.0, r.spin_rpm, 0.0);
        let p = predict(r, new_params);
        let eo = 100.0 * (oc - r.carry_yd) / r.carry_yd;
        let en = 100.0 * (p.carry_yd - r.carry_yd) / r.carry_yd;
        se_old += eo * eo;
        se_new += en * en;
        n += 1.0;
        println!(
            "| {} | {} | {:?} | {:.0} | {:.1} | {:+.1} | {:.1} | {:+.1} | {:.0} | {:.1} | {:.1} | {:.0} | {:.1} | {:.1} |",
            r.tour, r.club, r.set, r.carry_yd, oc, eo, p.carry_yd, en, r.apex_yd, oa_ft / 3.0, p.apex_yd, r.land_deg, ol, p.land_deg
        );
        assert!(oc.is_finite() && oc > 50.0);
    }
    let (rms_old, rms_new) = ((se_old / n).sqrt(), (se_new / n).sqrt());
    println!("\nCarry RMS error over all 32 rows: old {rms_old:.2}%, new {rms_new:.2}%");
    assert!(
        rms_new < rms_old,
        "new model should beat the old one on carry"
    );
}
