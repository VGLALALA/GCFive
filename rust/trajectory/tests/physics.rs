//! Physics, convention and robustness tests on the public API.

use golf_trajectory::shot::{simulate_with_air, validate};
use golf_trajectory::units::{G, MPH, YARD};
use golf_trajectory::*;

fn driver() -> Launch {
    Launch::new(171.0 * MPH, 10.4, 0.0, 2545.0, 0.0)
}

fn run(input: &ShotInput) -> ShotResult {
    simulate(input).expect("valid input")
}

fn shot(l: Launch) -> ShotInput {
    ShotInput::new(l)
}

#[test]
fn vacuum_matches_closed_form() {
    let (v, th) = (60.0_f64, 25f64.to_radians());
    let mut input = shot(Launch::new(v, 25.0, 0.0, 3000.0, 0.0));
    input.options.ground = false;
    let mut air = validate(&input).unwrap();
    air.density_kg_m3 = 0.0;
    let r = simulate_with_air(&input, air).unwrap();
    let m = &r.metrics;
    let range = v * v * (2.0 * th).sin() / G;
    let apex = (v * th.sin()).powi(2) / (2.0 * G);
    let time = 2.0 * v * th.sin() / G;
    assert!(
        (m.carry_m / range - 1.0).abs() < 1e-6,
        "{} vs {range}",
        m.carry_m
    );
    assert!((m.apex_m / apex - 1.0).abs() < 1e-6);
    assert!((m.hang_time_s / time - 1.0).abs() < 1e-6);
    assert!((m.landing_angle_deg - 25.0).abs() < 1e-5);
    assert!((m.apex_time_s / (time / 2.0) - 1.0).abs() < 1e-6);
}

#[test]
fn mirror_symmetry() {
    let a = run(&shot(Launch::new(65.0, 13.0, 3.0, 5000.0, 12.0)));
    let b = run(&shot(Launch::new(65.0, 13.0, -3.0, 5000.0, -12.0)));
    assert!((a.metrics.carry_m - b.metrics.carry_m).abs() < 1e-9);
    assert!((a.metrics.carry_lateral_m + b.metrics.carry_lateral_m).abs() < 1e-9);
    assert!((a.metrics.total_m - b.metrics.total_m).abs() < 1e-6);
    assert!((a.metrics.total_lateral_m + b.metrics.total_lateral_m).abs() < 1e-6);
    assert!((a.metrics.curve_m + b.metrics.curve_m).abs() < 1e-9);
    assert_eq!(a.waypoints.len(), b.waypoints.len());
    for (p, q) in a.waypoints.iter().zip(&b.waypoints) {
        assert!((p.downrange_m - q.downrange_m).abs() < 1e-6);
        assert!((p.lateral_right_m + q.lateral_right_m).abs() < 1e-6);
        assert!((p.height_m - q.height_m).abs() < 1e-6);
    }
}

#[test]
fn spin_axis_and_hla_signs() {
    // axis = 0, HLA = 0: no lateral motion at all, positive lift.
    let r = run(&shot(driver()));
    assert!(r.metrics.carry_lateral_m.abs() < 1e-9);
    assert!(r.metrics.apex_m > 20.0);
    // axis +10: finishes right of the start line.
    let r = run(&shot(Launch::new(171.0 * MPH, 10.4, 0.0, 2545.0, 10.0)));
    assert!(r.metrics.carry_lateral_m > 5.0 && r.metrics.curve_m > 5.0);
    // backspin/sidespin form with positive sidespin also goes right.
    let mut l = driver();
    l.spin = Spin::BackSide {
        backspin_rpm: 2500.0,
        sidespin_rpm: 400.0,
    };
    assert!(run(&shot(l)).metrics.carry_lateral_m > 0.0);
    // HLA +2, axis 0: lateral ~ carry tan(2 deg), to the right.
    let r = run(&shot(Launch::new(171.0 * MPH, 10.4, 2.0, 2545.0, 0.0)));
    let expect = r.metrics.carry_downrange_m * 2f64.to_radians().tan();
    assert!(
        (r.metrics.carry_lateral_m - expect).abs() < 0.05,
        "{} vs {expect}",
        r.metrics.carry_lateral_m
    );
    assert!(r.metrics.curve_m.abs() < 0.05);
}

/// Translational + potential + rotational energy per unit mass.
fn energy(w: &Waypoint, k: f64, radius: f64) -> f64 {
    let omega = w.spin_rpm * std::f64::consts::PI / 30.0;
    0.5 * w.speed_mps.powi(2) + G * w.height_m + 0.5 * k * radius * radius * omega * omega
}

#[test]
fn energy_never_increases_without_wind() {
    for l in [
        driver(),
        Launch::new(123.0 * MPH, 16.1, 1.0, 7124.0, -5.0),
        Launch::new(40.0, 30.0, 0.0, 9000.0, 0.0),
    ] {
        let r = run(&shot(l));
        let ball = Ball::default();
        let (k, rad) = (ball.inertia_ratio(), ball.radius());
        // Flight only: translational + potential (lift does no work).
        let flight: Vec<&Waypoint> = r
            .waypoints
            .iter()
            .filter(|w| w.phase == Phase::Flight)
            .collect();
        for p in flight.windows(2) {
            let e0 = 0.5 * p[0].speed_mps.powi(2) + G * p[0].height_m;
            let e1 = 0.5 * p[1].speed_mps.powi(2) + G * p[1].height_m;
            assert!(e1 <= e0 + 1e-9, "flight energy rose at t={}", p[1].t_s);
        }
        // Whole shot including spin energy.
        for p in r.waypoints.windows(2) {
            let (e0, e1) = (energy(&p[0], k, rad), energy(&p[1], k, rad));
            assert!(
                e1 <= e0 + 1e-6 * e0.abs().max(1.0),
                "energy rose at t={} ({:?}->{:?}) {e0} -> {e1}",
                p[1].t_s,
                p[0].phase,
                p[1].phase
            );
        }
    }
}

fn carry_with_wind(mph: f64, from: f64) -> f64 {
    let mut i = shot(driver());
    i.atmosphere.wind = Wind {
        speed_mps: mph * MPH,
        from_deg: from,
        profile: WindProfile::default(),
    };
    i.options.ground = false;
    run(&i).metrics.carry_m
}

#[test]
fn headwind_shorter_than_tailwind() {
    let calm = carry_with_wind(0.0, 0.0);
    let head = carry_with_wind(20.0, 0.0);
    let tail = carry_with_wind(20.0, 180.0);
    assert!(head < calm && calm < tail);
    let ratio = (calm - head) / (tail - calm);
    assert!(
        (1.5..=2.5).contains(&ratio),
        "headwind loss / tailwind gain = {ratio}"
    );
}

#[test]
fn crosswind_directions() {
    let mut i = shot(driver());
    i.atmosphere.wind = Wind {
        speed_mps: 5.0,
        from_deg: 90.0,
        profile: WindProfile::Uniform,
    };
    assert!(
        run(&i).metrics.carry_lateral_m < -1.0,
        "wind from the right pushes left"
    );
    i.atmosphere.wind.from_deg = 270.0;
    assert!(run(&i).metrics.carry_lateral_m > 1.0);
}

#[test]
fn altitude_carries_farther_for_driver() {
    let mut i = shot(driver());
    i.options.ground = false;
    let sea = run(&i).metrics.carry_m;
    i.atmosphere.altitude_m = 1609.0;
    let denver = run(&i).metrics.carry_m;
    assert!(denver > sea * 1.02, "{} vs {}", denver / YARD, sea / YARD);
}

#[test]
fn humidity_effect_small() {
    let mut i = shot(driver());
    i.options.ground = false;
    i.atmosphere.relative_humidity = 0.1;
    let dry = run(&i).metrics.carry_m;
    i.atmosphere.relative_humidity = 0.9;
    let wet = run(&i).metrics.carry_m;
    assert!(wet > dry, "humid air is lighter");
    assert!((wet - dry) / YARD < 1.0);
}

#[test]
fn firmer_ground_rolls_more() {
    let mut rolls = Vec::new();
    for f in [0.0, 0.25, 0.5, 0.75, 1.0] {
        let mut i = shot(driver());
        i.course.firmness = f;
        i.options.waypoints = false;
        rolls.push(run(&i).metrics.roll_m);
    }
    assert!(rolls.windows(2).all(|w| w[1] > w[0]), "{rolls:?}");
}

#[test]
fn faster_green_rolls_more_and_band_contains_nominal() {
    let l = Launch::new(123.0 * MPH, 16.1, 0.0, 7124.0, 0.0);
    let mut i = shot(l);
    i.course.surface = Surface::Green;
    i.course.stimp_ft = Some(8.0);
    let slow = run(&i);
    i.course.stimp_ft = Some(13.0);
    let fast = run(&i);
    assert!(fast.metrics.roll_m > slow.metrics.roll_m);
    for r in [&slow, &fast] {
        assert!(
            r.metrics.total_min_m <= r.metrics.total_m
                && r.metrics.total_m <= r.metrics.total_max_m
        );
    }
}

#[test]
fn uphill_landing_shortens_carry() {
    let mut i = shot(driver());
    i.options.ground = false;
    let flat = run(&i).metrics;
    i.course.landing_elevation_m = 10.0;
    let up = run(&i).metrics;
    assert!(up.carry_m < flat.carry_m && up.hang_time_s < flat.hang_time_s);
    i.course.landing_elevation_m = 100.0;
    i.course.landing_elevation_m = 55.0;
    assert!(
        simulate(&i).is_err(),
        "landing area above the apex must be an error"
    );
}

#[test]
fn slopes_steer_the_roll() {
    let mut i = shot(driver());
    i.course.slope_cross_deg = 4.0; // rises to the right: ball runs left
    let r = run(&i);
    assert!(r.metrics.total_lateral_m < r.metrics.carry_lateral_m - 0.5);
    let mut j = shot(driver());
    j.course.slope_along_deg = 4.0; // uphill
    let up = run(&j).metrics.roll_m;
    j.course.slope_along_deg = -4.0;
    let down = run(&j).metrics.roll_m;
    assert!(down > up);
}

#[test]
fn range_flags() {
    let wedge = run(&shot(Launch::new(104.0 * MPH, 23.7, 0.0, 9316.0, 0.0)));
    assert!(wedge
        .flags
        .iter()
        .any(|f| f.kind == FlagKind::SpinRatioAboveRange));
    let chip = run(&shot(Launch::new(15.0, 30.0, 0.0, 2000.0, 0.0)));
    assert!(chip
        .flags
        .iter()
        .any(|f| f.kind == FlagKind::ReynoldsBelowRange));
    let drv = run(&shot(driver()));
    assert!(!drv
        .flags
        .iter()
        .any(|f| f.kind == FlagKind::SpinRatioAboveRange));
    // Low-spin driver (S 0.054 at launch) is flagged; the PGA average driver (S 0.0744) is not.
    let low = run(&shot(Launch::new(167.0 * MPH, 10.9, 0.0, 1800.0, 0.0)));
    let f = low
        .flags
        .iter()
        .find(|f| f.kind == FlagKind::SpinRatioBelowRange)
        .expect("low-spin flag");
    assert!(f.first_time_s == 0.0 && (f.extreme_value - 0.0538).abs() < 0.001);
    assert!(!drv
        .flags
        .iter()
        .any(|f| f.kind == FlagKind::SpinRatioBelowRange));
    let knuckle = run(&shot(Launch::new(30.0, 20.0, 0.0, 200.0, 0.0)));
    assert!(knuckle
        .flags
        .iter()
        .any(|f| f.kind == FlagKind::ReverseMagnusRisk));
}

#[test]
fn waypoints_are_complete_and_ordered() {
    let r = run(&shot(driver()));
    let w = &r.waypoints;
    assert_eq!(w[0].event, "launch");
    for ev in ["apex", "landing", "roll_start", "rest"] {
        assert_eq!(w.iter().filter(|p| p.event == ev).count(), 1, "{ev}");
    }
    assert!(w.iter().filter(|p| p.event == "bounce").count() + 1 == r.metrics.bounce_count);
    assert!(w.windows(2).all(|p| p[1].t_s >= p[0].t_s));
    let order = |p: Phase| p as u8;
    assert!(w.windows(2).all(|p| order(p[1].phase) >= order(p[0].phase)));
    let apex = w.iter().find(|p| p.event == "apex").unwrap();
    assert!((apex.height_m - r.metrics.apex_m).abs() < 1e-9);
    assert!(w.iter().all(|p| p.height_m <= r.metrics.apex_m + 1e-9));
    let land = w.iter().find(|p| p.event == "landing").unwrap();
    assert!((land.t_s - r.metrics.hang_time_s).abs() < 1e-12 && land.height_m.abs() < 1e-9);
    assert_eq!(w.last().unwrap().phase, Phase::Rest);
    // 0.01 s grid in flight.
    let flight = w
        .iter()
        .filter(|p| p.phase == Phase::Flight && p.event.is_empty())
        .count();
    assert!((flight as f64 - r.metrics.hang_time_s / 0.01).abs() < 2.0);
    // Distance spacing.
    let mut i = shot(driver());
    i.options.spacing = Spacing::Distance { ds_m: 5.0 };
    let d = run(&i);
    assert!(
        d.waypoints.len() < 120 && d.waypoints.len() > 50,
        "{}",
        d.waypoints.len()
    );
}

#[test]
fn integrator_step_error_negligible() {
    let carry = |o: SimOptions| {
        let mut i = shot(driver());
        i.options = o;
        run(&i).metrics.carry_m / YARD
    };
    let base = SimOptions::flight_only();
    let tight = carry(SimOptions {
        rtol: 1e-12,
        ..base
    });
    let default = carry(base);
    let rk4 = carry(SimOptions {
        fixed_rk4_dt_s: Some(0.001),
        ..base
    });
    assert!((default - tight).abs() < 1e-3, "{default} {tight}");
    assert!((rk4 - tight).abs() < 1e-3, "{rk4} {tight}");
}

#[test]
fn invalid_inputs_rejected() {
    let bad = [
        Launch::new(-1.0, 10.0, 0.0, 2500.0, 0.0),
        Launch::new(70.0, 10.0, 60.0, 2500.0, 0.0),
        Launch::new(70.0, 10.0, 0.0, 2500.0, 120.0),
        Launch::new(70.0, f64::INFINITY, 0.0, 2500.0, 0.0),
    ];
    for l in bad {
        assert!(simulate(&shot(l)).is_err(), "{l:?}");
    }
    let mut i = shot(driver());
    i.ball.mass_kg = 0.459;
    assert!(simulate(&i).is_err());
    let mut i = shot(driver());
    i.course.moisture = -0.1;
    assert!(simulate(&i).is_err());
    let mut i = shot(driver());
    i.atmosphere.wind.speed_mps = -3.0;
    assert!(simulate(&i).is_err());
    let mut i = shot(driver());
    i.options.spacing = Spacing::Time { dt_s: 0.0 };
    assert!(simulate(&i).is_err());
}

#[test]
fn measured_ball_speed_is_not_temperature_corrected() {
    // Cold air changes the flight only through density/viscosity: initial velocity identical.
    let mut i = shot(driver());
    i.atmosphere.temperature_c = 0.0;
    let cold = run(&i);
    let warm = run(&shot(driver()));
    assert_eq!(cold.waypoints[0].speed_mps, warm.waypoints[0].speed_mps);
    assert!(cold.metrics.carry_m < warm.metrics.carry_m);
}
