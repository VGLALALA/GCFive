//! Spin recovered from rendered balls with known spin. Limits sit at roughly twice the errors
//! seen over many seeds, so they catch regressions rather than describe typical accuracy.

use golf_spin::measure::decompose;
use golf_spin::synth::{film, BallModel, Layout, Optics, Rng, Shot};
use golf_spin::{measure, Camera, Config, Frame, SpinError, SpinResult};
use golf_trajectory::vec3::{norm, scale, sub, V3};
use golf_trajectory::Launch;

const RPM: f64 = 60.0 / std::f64::consts::TAU;

fn cameras(two: bool) -> Vec<Camera> {
    let at = |p| Camera::look_at(1250.0, 319.5, 159.5, p, [0.08, 0.0, 0.035]);
    let mut c = vec![at([0.08, -0.45, 0.06])];
    if two {
        c.push(at([0.36, -0.33, 0.16]));
    }
    c
}

fn shoot(
    launch: Launch,
    layout: Layout,
    cams: &[Camera],
    max_frames: usize,
    seed: u64,
) -> Vec<Frame> {
    let mut rng = Rng(seed);
    let shot = Shot {
        start: [-0.01, 0.0, 0.0213],
        velocity: launch.initial_velocity(),
        omega: launch.initial_spin(),
        orientation: rng.rotation(),
    };
    let ball = BallModel::new(layout, &mut rng);
    film(
        &ball,
        &shot,
        cams,
        1180.0,
        max_frames,
        &Optics::default(),
        &mut rng,
    )
}

fn vector_error(r: &SpinResult, launch: &Launch) -> f64 {
    let truth: V3 = scale(launch.initial_spin(), RPM);
    norm(sub(r.omega_rpm, truth))
}

#[test]
fn decompose_matches_the_trajectory_convention() {
    let l = Launch::new(60.0, 14.0, 3.0, 5000.0, 12.0);
    let (b, s, r) = decompose(scale(l.initial_spin(), RPM), l.direction());
    let (eb, es) = l.spin.back_side();
    assert!((b - eb).abs() < 1e-6 && (s - es).abs() < 1e-6 && r.abs() < 1e-6);
}

#[test]
fn one_camera_driver_iron_wedge() {
    for (speed, vla, rpm) in [
        (70.0, 12.0, 2600.0),
        (53.0, 17.0, 7000.0),
        (40.0, 27.0, 10_000.0),
    ] {
        let l = Launch::new(speed, vla, 2.0, rpm, 8.0);
        let cams = cameras(false);
        let frames = shoot(l, Layout::Irregular, &cams, 5, 11);
        assert!(frames.len() >= 2);
        let r = measure(&cams, &frames, &Config::default()).unwrap();
        let e = vector_error(&r, &l);
        assert!(r.reliable, "{:?}", r.warnings);
        assert!(e < 250.0, "{rpm} rpm: spin vector off by {e:.0} rpm");
        assert!((r.ball_speed_mps / speed - 1.0).abs() < 0.02);
    }
}

#[test]
fn two_cameras_fix_direction_and_sidespin() {
    let l = Launch::new(53.0, 17.0, 2.0, 7000.0, 8.0);
    let cams = cameras(true);
    let frames = shoot(l, Layout::Irregular, &cams, 4, 5);
    let r = measure(&cams, &frames, &Config::default()).unwrap();
    let (b, s) = l.spin.back_side();
    assert!(r.reliable, "{:?}", r.warnings);
    assert!(
        (r.backspin_rpm - b).abs() < 100.0,
        "back {}",
        r.backspin_rpm
    );
    assert!(
        (r.sidespin_rpm - s).abs() < 150.0,
        "side {}",
        r.sidespin_rpm
    );
    assert!((r.ball_speed_mps - 53.0).abs() < 0.3);
}

#[test]
fn topspin_comes_out_negative() {
    let mut l = Launch::new(40.0, 8.0, 0.0, 3000.0, 180.0);
    l.hla_deg = 0.0;
    let cams = cameras(false);
    let frames = shoot(l, Layout::Irregular, &cams, 5, 3);
    let r = measure(&cams, &frames, &Config::default()).unwrap();
    assert!(
        (r.backspin_rpm + 3000.0).abs() < 250.0,
        "{}",
        r.backspin_rpm
    );
}

/// A perfectly symmetric ball seen twice can fit a wrong spin equally well. Getting it wrong is
/// acceptable; getting it wrong without saying so is not.
#[test]
fn a_wrong_answer_is_flagged() {
    let l = Launch::new(53.0, 17.0, 0.0, 7000.0, 0.0);
    let cams = cameras(false);
    for seed in 0..10 {
        let frames = shoot(l, Layout::Icosahedral, &cams, 2, seed);
        let r = measure(&cams, &frames, &Config::default()).unwrap();
        let e = vector_error(&r, &l);
        assert!(e < 800.0 || !r.reliable, "seed {seed}: silent error {e:.0}");
    }
}

#[test]
fn unusable_input_is_refused() {
    let l = Launch::new(53.0, 17.0, 0.0, 7000.0, 0.0);
    let cams = cameras(false);
    let frames = shoot(l, Layout::Irregular, &cams, 2, 1);
    let cfg = Config::default();
    assert_eq!(
        measure(&cams, &frames[..1], &cfg).unwrap_err(),
        SpinError::TooFewFrames
    );
    let mut same_time = frames.clone();
    same_time[1].time_s = same_time[0].time_s;
    assert_eq!(
        measure(&cams, &same_time, &cfg).unwrap_err(),
        SpinError::TooFewFrames
    );
    let mut dark = frames.clone();
    dark[1].image.data.fill(8.0);
    assert!(matches!(
        measure(&cams, &dark, &cfg),
        Err(SpinError::Ball { frame: 1, .. })
    ));
    let mut bad = frames.clone();
    bad[0].camera = 4;
    assert!(matches!(
        measure(&cams, &bad, &cfg),
        Err(SpinError::Input(_))
    ));
    let mut milliseconds = frames;
    milliseconds[1].time_s *= 1e3;
    milliseconds[1].time_s += 1.0;
    assert!(matches!(
        measure(&cams, &milliseconds, &cfg),
        Err(SpinError::Input(_))
    ));
}
