//! Images in, spin out.

use golf_trajectory::vec3::{add, cross, dot, norm, normalize, scale, sub, V3};
use golf_trajectory::Spin;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::estimate::{estimate, leave_one_out, TimedMap, SAME_TIME_S};
use crate::feature::{dimple_map, DimpleModel};
use crate::locate::{find_seed, fit_line, intersect, locate, Seed};
use crate::rot::{exp, mul_v};
use crate::{Camera, Gray, SpinError, BALL_RADIUS_M};

#[derive(Debug, Clone)]
pub struct Frame {
    /// Index into the camera list.
    pub camera: usize,
    /// Mid-exposure time, s.
    pub time_s: f64,
    pub image: Gray,
    /// Rough ball circle; found automatically when absent.
    pub seed: Option<Seed>,
    /// Ball centre in the world, m, when known better than one image can tell (stereo).
    pub center: Option<V3>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    pub ball_radius_m: f64,
    /// Light positions in the world, m. Empty: each camera has its light around its lens.
    pub lights: Vec<V3>,
    /// Launch direction in the world. Absent: taken from the fitted ball positions.
    pub launch_direction: Option<V3>,
    pub max_rpm: f64,
    pub dimple: DimpleModel,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            ball_radius_m: BALL_RADIUS_M,
            lights: Vec::new(),
            launch_direction: None,
            max_rpm: 13_000.0,
            dimple: DimpleModel::default(),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct SpinResult {
    /// Length of the whole spin vector, rpm.
    pub total_rpm: f64,
    /// Positive lifts the ball; negative is topspin.
    pub backspin_rpm: f64,
    /// Positive curves right.
    pub sidespin_rpm: f64,
    /// Spin about the direction of flight (no effect on curve at launch).
    pub rifle_rpm: f64,
    /// Spin axis tilt, deg, positive curves right.
    pub axis_deg: f64,
    /// Spin vector in world axes, rpm.
    pub omega_rpm: V3,
    pub launch_direction: V3,
    /// Ball speed from the fitted positions, m/s.
    pub ball_speed_mps: f64,
    pub score: f64,
    pub runner_up: f64,
    /// Largest change of the spin vector when one frame is left out, rpm. Absent with fewer
    /// than three frames.
    pub spread_rpm: Option<f64>,
    /// False when the checks below failed; the numbers should then not be used.
    pub reliable: bool,
    pub warnings: Vec<String>,
}

impl SpinResult {
    /// Spin in the form the trajectory model takes.
    pub fn to_trajectory(&self) -> Spin {
        Spin::BackSide {
            backspin_rpm: self.backspin_rpm,
            sidespin_rpm: self.sidespin_rpm,
        }
    }
}

const RPM: f64 = 60.0 / std::f64::consts::TAU;

/// Backspin, sidespin and rifle spin of `omega` for a ball leaving along unit vector `dir`.
/// Same convention as `golf_trajectory::Launch::initial_spin`.
pub fn decompose(omega: V3, dir: V3) -> (f64, f64, f64) {
    let right = normalize(cross(dir, [0.0, 0.0, 1.0]));
    (
        dot(omega, right),
        dot(omega, cross(dir, right)),
        dot(omega, dir),
    )
}

/// Lowest alignment score and lowest lead over the runner-up that count as reliable.
const MIN_SCORE: f64 = 0.30;
const MIN_LEAD: f64 = 0.08;

pub fn measure(
    cameras: &[Camera],
    frames: &[Frame],
    config: &Config,
) -> Result<SpinResult, SpinError> {
    validate(cameras, frames, config)?;
    let centers = find_centers(cameras, frames, config)?;
    let maps: Vec<TimedMap> = frames
        .par_iter()
        .zip(&centers)
        .enumerate()
        .map(|(i, (f, &center))| {
            let cam = &cameras[f.camera];
            let own = [cam.position];
            let lights = if config.lights.is_empty() {
                &own[..]
            } else {
                &config.lights
            };
            let map = dimple_map(
                cam,
                &f.image,
                center,
                config.ball_radius_m,
                lights,
                &config.dimple,
            );
            if map.usable() < 0.4 {
                let reason = format!(
                    "only {:.0}% of the surface is usable (cut off or saturated)",
                    map.usable() * 100.0
                );
                return Err(SpinError::Ball { frame: i, reason });
            }
            Ok(TimedMap {
                camera: f.camera,
                time_s: f.time_s,
                map,
            })
        })
        .collect::<Result<_, _>>()?;
    let track: Vec<(f64, V3)> = frames.iter().map(|f| f.time_s).zip(centers).collect();
    let est = estimate(&maps, config.max_rpm / RPM).ok_or(SpinError::TooFewFrames)?;

    let (_, velocity) = fit_line(&track).ok_or(SpinError::TooFewFrames)?;
    let dir = normalize(config.launch_direction.unwrap_or(velocity));
    if norm(dir) < 0.5 || dir[2].abs() > 0.999 {
        return Err(SpinError::Input(
            "launch direction is zero or vertical; set launch_direction".into(),
        ));
    }
    let omega = scale(est.omega, RPM);
    let (back, side, rifle) = decompose(omega, dir);

    let spread_rpm = leave_one_out(&maps, est.omega)
        .iter()
        .map(|w| norm(sub(*w, est.omega)) * RPM)
        .max_by(f64::total_cmp);
    let mut warnings = Vec::new();
    if est.score < MIN_SCORE {
        warnings.push(format!(
            "frames align poorly (score {:.2}, need {MIN_SCORE})",
            est.score
        ));
    }
    if est.score - est.runner_up < MIN_LEAD {
        warnings.push(format!(
            "a different spin fits almost as well ({:.2} against {:.2})",
            est.runner_up, est.score
        ));
    }
    if let Some(s) = spread_rpm {
        let limit = (0.1 * norm(omega)).max(250.0);
        if s > limit {
            warnings.push(format!(
                "leaving out one frame moves the result by {s:.0} rpm (limit {limit:.0})"
            ));
        }
    }
    Ok(SpinResult {
        total_rpm: norm(omega),
        backspin_rpm: back,
        sidespin_rpm: side,
        rifle_rpm: rifle,
        axis_deg: side.atan2(back).to_degrees(),
        omega_rpm: omega,
        launch_direction: dir,
        ball_speed_mps: norm(velocity),
        score: est.score,
        runner_up: est.runner_up,
        spread_rpm,
        reliable: warnings.is_empty(),
        warnings,
    })
}

/// Every frame's ball turned back by the measured spin to the first frame's time and drawn from
/// the first frame's viewpoint, side by side. With a correct result every logo, scuff and
/// dimple sits at the same place in all panels.
pub fn unspun(
    cameras: &[Camera],
    frames: &[Frame],
    config: &Config,
    omega_rpm: V3,
) -> Result<Gray, SpinError> {
    const HALF: usize = 110;
    validate(cameras, frames, config)?;
    let centers = find_centers(cameras, frames, config)?;
    let side = 2 * HALF;
    let mut out = Gray::new(side * frames.len(), side);
    let z = normalize(sub(cameras[frames[0].camera].position, centers[0]));
    let [right, down, _] = cameras[frames[0].camera].rotation;
    let x = normalize(sub(right, scale(z, dot(right, z))));
    let y = normalize(sub(down, scale(z, dot(down, z))));
    for (i, (f, &c)) in frames.iter().zip(&centers).enumerate() {
        let turn = exp(scale(omega_rpm, (f.time_s - frames[0].time_s) / RPM));
        let cam = &cameras[f.camera];
        for py in 0..side {
            for px in 0..side {
                let u = (px as f64 - HALF as f64 + 0.5) / HALF as f64;
                let v = (py as f64 - HALF as f64 + 0.5) / HALF as f64;
                let r2 = u * u + v * v;
                if r2 > 0.96 {
                    continue;
                }
                let w = (1.0 - r2).sqrt();
                let d: V3 = std::array::from_fn(|k| x[k] * u + y[k] * v + z[k] * w);
                let d = mul_v(&turn, d);
                let p = add(c, scale(d, config.ball_radius_m));
                if dot(d, sub(cam.position, p)) <= 0.0 {
                    continue;
                }
                if let Some(g) = cam.project(p).and_then(|(a, b)| f.image.sample(a, b)) {
                    out.data[py * out.w + i * side + px] = g as f32;
                }
            }
        }
    }
    Ok(out)
}

/// Ball centre per frame: as given, else from the outline, and by intersecting the lines of
/// sight when several cameras saw the ball at the same moment.
fn find_centers(
    cameras: &[Camera],
    frames: &[Frame],
    config: &Config,
) -> Result<Vec<V3>, SpinError> {
    let mut centers: Vec<V3> = frames
        .par_iter()
        .enumerate()
        .map(|(i, f)| {
            if let Some(c) = f.center {
                return Ok(c);
            }
            let ball = |reason: String| SpinError::Ball { frame: i, reason };
            let seed = f
                .seed
                .or_else(|| find_seed(&f.image))
                .ok_or_else(|| ball("no bright round object".into()))?;
            locate(&cameras[f.camera], &f.image, seed, config.ball_radius_m)
                .map(|l| l.center)
                .map_err(ball)
        })
        .collect::<Result<_, _>>()?;
    let single = centers.clone();
    for (i, f) in frames
        .iter()
        .enumerate()
        .filter(|(_, f)| f.center.is_none())
    {
        let rays: Vec<(V3, V3)> = frames
            .iter()
            .zip(&single)
            .filter(|(g, _)| (g.time_s - f.time_s).abs() < SAME_TIME_S)
            .map(|(g, c)| {
                let p = cameras[g.camera].position;
                (p, normalize(sub(*c, p)))
            })
            .collect();
        let wide = rays.iter().any(|r| dot(r.1, rays[0].1) < 0.98);
        if let Some(c) = intersect(&rays).filter(|_| wide) {
            if norm(sub(c, single[i])) > config.ball_radius_m {
                return Err(SpinError::Ball {
                    frame: i,
                    reason: "cameras disagree on where the ball is; check calibration".into(),
                });
            }
            centers[i] = c;
        }
    }
    Ok(centers)
}

fn validate(cameras: &[Camera], frames: &[Frame], config: &Config) -> Result<(), SpinError> {
    let bad = |m: String| Err(SpinError::Input(m));
    for c in cameras {
        c.validate()?;
    }
    for (i, f) in frames.iter().enumerate() {
        if f.camera >= cameras.len() {
            return bad(format!(
                "frame {i} uses camera {}, which does not exist",
                f.camera
            ));
        }
        if !f.time_s.is_finite() {
            return bad(format!("frame {i} has no valid time"));
        }
        if f.image.w < 16 || f.image.h < 16 || f.image.data.len() != f.image.w * f.image.h {
            return bad(format!("frame {i} has an unusable image size"));
        }
        if f.center.is_some_and(|c| !c.iter().all(|v| v.is_finite())) {
            return bad(format!("frame {i} has an invalid ball centre"));
        }
    }
    let d = &config.dimple;
    let ok = config.ball_radius_m > 0.0
        && (100.0..=20_000.0).contains(&config.max_rpm)
        && d.radius_m > 0.0
        && d.radius_m < config.ball_radius_m / 3.0
        && (0.01..1.0).contains(&d.rim_slope)
        && (20.0..=75.0).contains(&d.cap_deg)
        && d.noise_contrast > 0.0;
    if !ok {
        return bad("a setting is outside its allowed range".into());
    }
    let times = || frames.iter().map(|f| f.time_s);
    let (lo, hi) = (
        times().fold(f64::INFINITY, f64::min),
        times().fold(f64::NEG_INFINITY, f64::max),
    );
    if frames.len() < 2 || hi - lo <= SAME_TIME_S {
        return Err(SpinError::TooFewFrames);
    }
    if hi - lo > 0.1 {
        return bad(format!(
            "frames span {:.0} ms; check that times are in the right unit",
            (hi - lo) * 1e3
        ));
    }
    Ok(())
}
