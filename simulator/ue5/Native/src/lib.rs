//! C interface to `golf_trajectory`. Layouts must match include/golf_trajectory_ffi.h.

use std::ffi::c_char;
use std::panic::{catch_unwind, AssertUnwindSafe};

use golf_trajectory::{simulate, FlagKind, Launch, Phase, ShotInput, Spacing, Surface};

pub const ABI_VERSION: u32 = 3;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GolfShot {
    pub ball_speed_mps: f64,
    pub vla_deg: f64,
    pub hla_deg: f64,
    pub total_spin_rpm: f64,
    pub spin_axis_deg: f64,
    pub temperature_c: f64,
    pub humidity: f64,
    pub altitude_m: f64,
    pub wind_mps: f64,
    pub wind_from_deg: f64,
    pub firmness: f64,
    pub moisture: f64,
    pub point_dt_s: f64,
    pub stimp_ft: f64,
    pub surface: i32,
    pub reserved: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct GolfMetrics {
    pub carry_m: f64,
    pub total_m: f64,
    pub carry_lateral_m: f64,
    pub total_lateral_m: f64,
    pub curve_m: f64,
    pub apex_m: f64,
    pub hang_time_s: f64,
    pub landing_angle_deg: f64,
    pub landing_speed_mps: f64,
    pub landing_spin_rpm: f64,
    pub rest_time_s: f64,
    pub bounce_count: u64,
    pub carry_downrange_m: f64,
    pub total_downrange_m: f64,
    pub roll_m: f64,
    pub total_min_m: f64,
    pub total_max_m: f64,
    pub apex_time_s: f64,
    pub apex_downrange_m: f64,
    pub air_density_kg_m3: f64,
    pub air_viscosity_pa_s: f64,
    pub station_pressure_pa: f64,
    pub still_rolling: u32,
    pub warnings: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GolfPoint {
    pub t_s: f64,
    pub downrange_m: f64,
    pub right_m: f64,
    pub height_m: f64,
    pub spin_x_rpm: f64,
    pub spin_right_rpm: f64,
    pub spin_z_rpm: f64,
    pub speed_mps: f64,
    pub phase: i32,
    pub reserved: i32,
}

// Sizes on the C++ side are asserted to the same numbers.
const _: () = assert!(size_of::<GolfShot>() == 120);
const _: () = assert!(size_of::<GolfMetrics>() == 184);
const _: () = assert!(size_of::<GolfPoint>() == 72);

fn run(s: &GolfShot) -> Result<(GolfMetrics, Vec<GolfPoint>), String> {
    let mut input = ShotInput::new(Launch::new(
        s.ball_speed_mps,
        s.vla_deg,
        s.hla_deg,
        s.total_spin_rpm,
        s.spin_axis_deg,
    ));
    input.atmosphere.temperature_c = s.temperature_c;
    input.atmosphere.relative_humidity = s.humidity;
    input.atmosphere.altitude_m = s.altitude_m;
    input.atmosphere.wind.speed_mps = s.wind_mps;
    input.atmosphere.wind.from_deg = s.wind_from_deg;
    input.course.firmness = s.firmness;
    input.course.moisture = s.moisture;
    input.course.stimp_ft = (s.stimp_ft != 0.0).then_some(s.stimp_ft);
    input.course.surface = match s.surface {
        0 => Surface::Green,
        1 => Surface::Fairway,
        2 => Surface::Tee,
        3 => Surface::LightRough,
        4 => Surface::Rough,
        5 => Surface::Bunker,
        6 => Surface::CartPath,
        n => return Err(format!("unknown surface {n}")),
    };
    input.options.spacing = Spacing::Time { dt_s: s.point_dt_s };
    let r = simulate(&input).map_err(|e| e.to_string())?;
    let m = &r.metrics;
    let metrics = GolfMetrics {
        carry_m: m.carry_m,
        total_m: m.total_m,
        carry_lateral_m: m.carry_lateral_m,
        total_lateral_m: m.total_lateral_m,
        curve_m: m.curve_m,
        apex_m: m.apex_m,
        hang_time_s: m.hang_time_s,
        landing_angle_deg: m.landing_angle_deg,
        landing_speed_mps: m.landing_speed_mps,
        landing_spin_rpm: m.landing_spin_rpm,
        rest_time_s: m.rest_time_s,
        bounce_count: m.bounce_count as u64,
        carry_downrange_m: m.carry_downrange_m,
        total_downrange_m: m.total_downrange_m,
        roll_m: m.roll_m,
        total_min_m: m.total_min_m,
        total_max_m: m.total_max_m,
        apex_time_s: m.apex_time_s,
        apex_downrange_m: m.apex_downrange_m,
        air_density_kg_m3: r.air.density_kg_m3,
        air_viscosity_pa_s: r.air.viscosity_pa_s,
        station_pressure_pa: r.air.station_pressure_pa,
        still_rolling: u32::from(m.still_rolling),
        warnings: r.flags.iter().fold(0, |bits, f| {
            bits | match f.kind {
                FlagKind::ReynoldsBelowRange => 1,
                FlagKind::ReynoldsAboveRange => 2,
                FlagKind::SpinRatioAboveRange => 4,
                FlagKind::SpinRatioBelowRange => 8,
                FlagKind::ReverseMagnusRisk => 16,
            }
        }),
    };
    let points = r
        .waypoints
        .iter()
        .map(|w| GolfPoint {
            t_s: w.t_s,
            downrange_m: w.downrange_m,
            right_m: w.lateral_right_m,
            height_m: w.height_m,
            spin_x_rpm: w.spin_x_rpm,
            spin_right_rpm: w.spin_right_rpm,
            spin_z_rpm: w.spin_z_rpm,
            speed_mps: w.speed_mps,
            phase: match w.phase {
                Phase::Flight => 0,
                Phase::Bounce => 1,
                Phase::Roll => 2,
                Phase::Rest => 3,
            },
            reserved: 0,
        })
        .collect();
    Ok((metrics, points))
}

#[no_mangle]
pub extern "C" fn golf_abi_version() -> u32 {
    ABI_VERSION
}

/// # Safety
/// `shot`, `metrics`, `points` and `point_count` must be valid for their types. `error` must be
/// null or point to `error_size` writable bytes.
#[no_mangle]
pub unsafe extern "C" fn golf_simulate(
    shot: *const GolfShot,
    metrics: *mut GolfMetrics,
    points: *mut *mut GolfPoint,
    point_count: *mut usize,
    error: *mut c_char,
    error_size: usize,
) -> i32 {
    let fail = |message: &str| {
        if !error.is_null() && error_size > 0 {
            let mut n = message.len().min(error_size - 1);
            while !message.is_char_boundary(n) {
                n -= 1;
            }
            std::ptr::copy_nonoverlapping(message.as_ptr(), error.cast(), n);
            *error.add(n) = 0;
        }
        1
    };
    if shot.is_null() || metrics.is_null() || points.is_null() || point_count.is_null() {
        return fail("null argument");
    }
    *points = std::ptr::null_mut();
    *point_count = 0;
    let input = *shot;
    // A panic must not cross into C++.
    match catch_unwind(AssertUnwindSafe(|| run(&input))) {
        Ok(Ok((m, p))) => {
            *metrics = m;
            *point_count = p.len();
            *points = Box::into_raw(p.into_boxed_slice()).cast();
            0
        }
        Ok(Err(e)) => fail(&e),
        Err(_) => fail("the trajectory model panicked"),
    }
}

/// # Safety
/// The pair must come from one successful `golf_simulate` call and be freed once.
#[no_mangle]
pub unsafe extern "C" fn golf_points_free(points: *mut GolfPoint, point_count: usize) {
    if !points.is_null() {
        drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(
            points,
            point_count,
        )));
    }
}
