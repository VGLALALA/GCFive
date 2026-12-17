//! Whole-shot simulation: flight, bounce, roll, metrics and waypoints.

use serde::{Deserialize, Serialize};

use crate::aero::{AeroParams, RangeFlag};
use crate::atmosphere::{AirState, Atmosphere};
use crate::ball::Ball;
use crate::course::Course;
use crate::error::{check_range, InputError};
use crate::flight::FlightModel;
use crate::ground::{self, BounceRecord, GroundOutcome};
use crate::launch::Launch;
use crate::ode::{integrate, Event, Method, State, Trajectory};
use crate::units::rad_s_to_rpm;
use crate::vec3::norm;

/// Waypoint spacing.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Spacing {
    /// Every `dt_s` seconds (from t = 0).
    Time { dt_s: f64 },
    /// Every `ds_m` metres of path length.
    Distance { ds_m: f64 },
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SimOptions {
    pub spacing: Spacing,
    /// Relative (and absolute) tolerance of the adaptive integrator.
    pub rtol: f64,
    pub max_step_s: f64,
    /// Fixed-step RK4 instead of the adaptive integrator (convergence checks only).
    pub fixed_rk4_dt_s: Option<f64>,
    /// Simulate bounce and roll (false: flight only, total = carry).
    pub ground: bool,
    /// Compute the min/max total band (9 extra ground runs).
    pub uncertainty: bool,
    /// Produce waypoints.
    pub waypoints: bool,
}

impl Default for SimOptions {
    fn default() -> Self {
        Self {
            spacing: Spacing::Time { dt_s: 0.01 },
            rtol: 1e-9,
            max_step_s: 0.05,
            fixed_rk4_dt_s: None,
            ground: true,
            uncertainty: true,
            waypoints: true,
        }
    }
}

impl SimOptions {
    pub fn flight_only() -> Self {
        Self {
            ground: false,
            uncertainty: false,
            waypoints: false,
            ..Self::default()
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ShotInput {
    pub launch: Launch,
    #[serde(default)]
    pub atmosphere: Atmosphere,
    #[serde(default)]
    pub ball: Ball,
    #[serde(default)]
    pub course: Course,
    #[serde(default)]
    pub aero: AeroParams,
    #[serde(default)]
    pub options: SimOptions,
}

impl ShotInput {
    pub fn new(launch: Launch) -> Self {
        Self {
            launch,
            atmosphere: Atmosphere::default(),
            ball: Ball::default(),
            course: Course::default(),
            aero: AeroParams::default(),
            options: SimOptions::default(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Phase {
    Flight,
    Bounce,
    Roll,
    Rest,
}

/// A time-stamped point. Public frame: downrange, lateral **right positive**, height
/// above the tee. SI units.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Waypoint {
    pub t_s: f64,
    pub phase: Phase,
    /// "launch", "apex", "landing", "bounce", "roll_start", "rest", or empty.
    pub event: String,
    pub downrange_m: f64,
    pub lateral_right_m: f64,
    pub height_m: f64,
    pub vx_mps: f64,
    pub v_right_mps: f64,
    pub vz_mps: f64,
    pub speed_mps: f64,
    pub spin_rpm: f64,
    pub spin_x_rpm: f64,
    pub spin_right_rpm: f64,
    pub spin_z_rpm: f64,
}

fn waypoint(t: f64, phase: Phase, event: &str, y: &State) -> Waypoint {
    Waypoint {
        t_s: t,
        phase,
        event: event.to_string(),
        downrange_m: y[0],
        lateral_right_m: -y[1],
        height_m: y[2],
        vx_mps: y[3],
        v_right_mps: -y[4],
        vz_mps: y[5],
        speed_mps: norm([y[3], y[4], y[5]]),
        spin_rpm: rad_s_to_rpm(norm([y[6], y[7], y[8]])),
        spin_x_rpm: rad_s_to_rpm(y[6]),
        spin_right_rpm: rad_s_to_rpm(-y[7]),
        spin_z_rpm: rad_s_to_rpm(y[8]),
    }
}

/// Shot metrics, SI units. Lateral values right positive.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Metrics {
    /// Horizontal straight-line distance from the tee to first contact.
    pub carry_m: f64,
    pub carry_downrange_m: f64,
    pub carry_lateral_m: f64,
    /// Horizontal straight-line distance from the tee to rest (nominal ground parameters).
    pub total_m: f64,
    pub total_downrange_m: f64,
    pub total_lateral_m: f64,
    /// `total - carry` (negative if the ball spins back).
    pub roll_m: f64,
    /// Min and max total over firmness +-0.25 and rolling resistance x{0.7, 1.4}.
    pub total_min_m: f64,
    pub total_max_m: f64,
    /// Maximum height above the launch point.
    pub apex_m: f64,
    pub apex_time_s: f64,
    pub apex_downrange_m: f64,
    /// Time to first contact (flight only).
    pub hang_time_s: f64,
    /// Angle below horizontal of the velocity at first contact.
    pub landing_angle_deg: f64,
    pub landing_speed_mps: f64,
    pub landing_spin_rpm: f64,
    /// Lateral offset at landing minus `carry_downrange * tan(HLA)`.
    pub curve_m: f64,
    pub bounce_count: usize,
    /// Time at rest.
    pub rest_time_s: f64,
    /// True if the ball was still rolling downhill when the roll limit (60 s) was reached.
    pub still_rolling: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct ShotResult {
    pub metrics: Metrics,
    pub flags: Vec<RangeFlag>,
    pub air: AirState,
    pub waypoints: Vec<Waypoint>,
    pub bounces: Vec<BounceRecord>,
}

fn horiz(y: &State) -> f64 {
    y[0].hypot(y[1])
}

/// Validate every input block.
pub fn validate(input: &ShotInput) -> Result<AirState, InputError> {
    input.launch.validate()?;
    input.ball.validate()?;
    input.course.validate()?;
    input.aero.validate()?;
    let o = &input.options;
    check_range("options.rtol", o.rtol, 1e-14, 1e-3, "")?;
    check_range("options.max_step", o.max_step_s, 1e-4, 1.0, "s")?;
    if let Some(dt) = o.fixed_rk4_dt_s {
        check_range("options.fixed_rk4_dt", dt, 1e-5, 0.1, "s")?;
    }
    match o.spacing {
        Spacing::Time { dt_s } => check_range("options.spacing.dt", dt_s, 1e-4, 5.0, "s")?,
        Spacing::Distance { ds_m } => check_range("options.spacing.ds", ds_m, 0.01, 100.0, "m")?,
    }
    input.atmosphere.resolve()
}

/// Run the whole shot.
pub fn simulate(input: &ShotInput) -> Result<ShotResult, InputError> {
    let air = validate(input)?;
    simulate_with_air(input, air)
}

/// Run the shot with explicitly given air properties (e.g. density 0 for the vacuum test).
/// The atmosphere block still supplies the wind.
pub fn simulate_with_air(input: &ShotInput, air: AirState) -> Result<ShotResult, InputError> {
    let model = FlightModel::new(&air, input.atmosphere.wind, &input.ball, input.aero);
    let f = |y: &State| model.deriv(y);
    let method = match input.options.fixed_rk4_dt_s {
        Some(dt) => Method::Rk4 { dt },
        None => Method::adaptive(input.options.rtol, input.options.max_step_s),
    };
    let v0 = input.launch.initial_velocity();
    let w0 = input.launch.initial_spin();
    let y0: State = [0.0, 0.0, 0.0, v0[0], v0[1], v0[2], w0[0], w0[1], w0[2]];
    let z_land = input.course.landing_elevation_m;
    let g_apex = |y: &State| y[5];
    let g_ground = |y: &State| y[2] - z_land;
    let events = [
        Event {
            g: &g_apex,
            terminal: false,
        },
        Event {
            g: &g_ground,
            terminal: true,
        },
    ];
    let (traj, hits) = integrate(&f, y0, 0.0, method, 1e-3, 60.0, &events);
    let landing = hits.iter().find(|h| h.index == 1).copied().ok_or_else(|| {
        InputError::new(
            "course.landing_elevation",
            "the ball never descends to the landing elevation (landing area above the apex, or flight longer than 60 s)",
        )
    })?;
    let apex = hits.iter().find(|h| h.index == 0).copied();
    let (apex_t, apex_y) = match apex {
        Some(a) => (a.t, a.y),
        None => (0.0, y0), // launched downward or level
    };
    let flags = model.monitor(&traj.t, &traj.y).finish();

    let ly = landing.y;
    let lv = [ly[3], ly[4], ly[5]];
    let lspeed = norm(lv);
    let landing_angle = (-ly[5]).atan2(ly[3].hypot(ly[4])).to_degrees();
    let carry_lat = -ly[1];
    let curve = carry_lat - ly[0] * input.launch.hla_deg.to_radians().tan();

    let k = input.ball.inertia_ratio();
    let plane = input.course.plane_at(ly[0], ly[1]);
    let ground_rtol = input.options.rtol.max(1e-9);
    let nominal: Option<GroundOutcome> = if input.options.ground {
        let gp = input.course.ground_params(0.0, 1.0);
        Some(ground::run(
            &model,
            &plane,
            &gp,
            k,
            landing.t,
            ly,
            ground_rtol,
        ))
    } else {
        None
    };
    let (rest_t, rest_y, still_rolling, bounce_count) = match &nominal {
        Some(g) => (g.rest_t, g.rest, g.still_rolling, g.bounces.len()),
        None => (landing.t, ly, false, 0),
    };
    let total = horiz(&rest_y);
    let (mut tmin, mut tmax) = (total, total);
    // RESEARCH.md 8.4: rolling resistance x{0.7, 1.4}. With a measured Stimpmeter reading the
    // resistance is known much better; use +-10% (Stimp repeatability) [A].
    let rho_mults = if input.course.stimp_ft.is_some() {
        [0.9, 1.0, 1.1]
    } else {
        [0.7, 1.0, 1.4]
    };
    if input.options.ground && input.options.uncertainty {
        for df in [-0.25, 0.0, 0.25] {
            for rm in rho_mults {
                let gp = input.course.ground_params(df, rm);
                let o = ground::run(&model, &plane, &gp, k, landing.t, ly, ground_rtol);
                let d = horiz(&o.rest);
                tmin = tmin.min(d);
                tmax = tmax.max(d);
            }
        }
    }
    let carry = horiz(&ly);
    let metrics = Metrics {
        carry_m: carry,
        carry_downrange_m: ly[0],
        carry_lateral_m: carry_lat,
        total_m: total,
        total_downrange_m: rest_y[0],
        total_lateral_m: -rest_y[1],
        roll_m: total - carry,
        total_min_m: tmin,
        total_max_m: tmax,
        apex_m: apex_y[2].max(0.0),
        apex_time_s: apex_t,
        apex_downrange_m: apex_y[0],
        hang_time_s: landing.t,
        landing_angle_deg: landing_angle,
        landing_speed_mps: lspeed,
        landing_spin_rpm: rad_s_to_rpm(norm([ly[6], ly[7], ly[8]])),
        curve_m: curve,
        bounce_count,
        rest_time_s: rest_t,
        still_rolling,
    };
    let waypoints = if input.options.waypoints {
        build_waypoints(
            &f,
            &traj,
            apex,
            landing.t,
            nominal.as_ref(),
            input.options.spacing,
        )
    } else {
        Vec::new()
    };
    Ok(ShotResult {
        metrics,
        flags,
        air,
        waypoints,
        bounces: nominal.map(|g| g.bounces).unwrap_or_default(),
    })
}

struct Raw {
    t: f64,
    phase: Phase,
    event: &'static str,
    y: State,
}

fn grid_samples<F: Fn(&State) -> State>(
    f: &F,
    tr: &Trajectory,
    dt: f64,
    phase: Phase,
    out: &mut Vec<Raw>,
) {
    let (t0, t1) = (tr.t[0], tr.t_end());
    let mut i = (t0 / dt).floor() as i64 + 1;
    loop {
        let t = i as f64 * dt;
        if t >= t1 - 1e-12 {
            break;
        }
        if t > t0 + 1e-12 {
            out.push(Raw {
                t,
                phase,
                event: "",
                y: tr.sample(f, t),
            });
        }
        i += 1;
    }
}

fn build_waypoints<F: Fn(&State) -> State>(
    f: &F,
    flight: &Trajectory,
    apex: Option<crate::ode::EventHit>,
    t_land: f64,
    ground: Option<&GroundOutcome>,
    spacing: Spacing,
) -> Vec<Waypoint> {
    let dt = match spacing {
        Spacing::Time { dt_s } => dt_s,
        Spacing::Distance { .. } => 0.001,
    };
    let mut raw = vec![Raw {
        t: 0.0,
        phase: Phase::Flight,
        event: "launch",
        y: flight.y[0],
    }];
    grid_samples(f, flight, dt, Phase::Flight, &mut raw);
    if let Some(a) = apex {
        raw.push(Raw {
            t: a.t,
            phase: Phase::Flight,
            event: "apex",
            y: a.y,
        });
    }
    raw.push(Raw {
        t: t_land,
        phase: Phase::Flight,
        event: "landing",
        y: flight.y_end(),
    });
    if let Some(g) = ground {
        for (i, hop) in g.hops.iter().enumerate() {
            // The bounce record holds the post-impact state at the hop start.
            let b = &g.bounces[i];
            let mut y = hop.y[0];
            y[3..6].copy_from_slice(&b.v_out);
            if i > 0 {
                raw.push(Raw {
                    t: hop.t[0],
                    phase: Phase::Bounce,
                    event: "bounce",
                    y,
                });
            }
            grid_samples(f, hop, dt, Phase::Bounce, &mut raw);
        }
        if g.bounces.len() > 1 && g.bounces.len() > g.hops.len() {
            if let Some(&(t, y)) = g.roll.first() {
                raw.push(Raw {
                    t,
                    phase: Phase::Bounce,
                    event: "bounce",
                    y,
                });
            }
        }
        if let Some(&(t, y)) = g.roll.first() {
            raw.push(Raw {
                t,
                phase: Phase::Roll,
                event: "roll_start",
                y,
            });
        }
        // Roll samples on the grid (linear interpolation between 0.5-2 ms samples).
        let roll = &g.roll;
        if roll.len() > 1 {
            let mut j = 0;
            let mut i = (roll[0].0 / dt).floor() as i64 + 1;
            loop {
                let t = i as f64 * dt;
                if t >= g.rest_t - 1e-12 {
                    break;
                }
                while j + 1 < roll.len() && roll[j + 1].0 < t {
                    j += 1;
                }
                if j + 1 >= roll.len() {
                    break;
                }
                let (ta, ya) = roll[j];
                let (tb, yb) = roll[j + 1];
                let w = if tb > ta { (t - ta) / (tb - ta) } else { 0.0 };
                let mut y = [0.0; 9];
                for (k, v) in y.iter_mut().enumerate() {
                    *v = ya[k] + w * (yb[k] - ya[k]);
                }
                raw.push(Raw {
                    t,
                    phase: Phase::Roll,
                    event: "",
                    y,
                });
                i += 1;
            }
        }
        raw.push(Raw {
            t: g.rest_t,
            phase: Phase::Rest,
            event: if g.still_rolling {
                "roll_limit"
            } else {
                "rest"
            },
            y: g.rest,
        });
    }
    raw.sort_by(|a, b| {
        a.t.total_cmp(&b.t)
            .then((a.phase as u8).cmp(&(b.phase as u8)))
    });
    let mut out: Vec<Waypoint> = Vec::with_capacity(raw.len());
    match spacing {
        Spacing::Time { .. } => {
            for r in &raw {
                out.push(waypoint(r.t, r.phase, r.event, &r.y));
            }
        }
        Spacing::Distance { ds_m } => {
            let mut since = 0.0;
            let mut prev: Option<State> = None;
            for r in &raw {
                if let Some(p) = prev {
                    since += norm([r.y[0] - p[0], r.y[1] - p[1], r.y[2] - p[2]]);
                }
                prev = Some(r.y);
                if !r.event.is_empty() || since >= ds_m {
                    out.push(waypoint(r.t, r.phase, r.event, &r.y));
                    since = 0.0;
                }
            }
        }
    }
    out
}
