//! Command line: measure spin from PNG files, render a test shot, or run the accuracy table.

use std::path::{Path, PathBuf};
use std::time::Instant;

use golf_spin::feature::dimple_map;
use golf_spin::locate::Seed;
use golf_spin::measure::{decompose, unspun};
use golf_spin::synth::{film, BallModel, Layout, Optics, Rng, Shot};
use golf_spin::{measure, Camera, Config, Frame, Gray, BALL_RADIUS_M};
use golf_trajectory::vec3::{norm, scale, sub, V3};
use golf_trajectory::Launch;
use serde::{Deserialize, Serialize};

const RPM: f64 = 60.0 / std::f64::consts::TAU;

#[derive(Serialize, Deserialize)]
struct Input {
    cameras: Vec<Camera>,
    frames: Vec<InputFrame>,
    #[serde(default)]
    config: Config,
}

#[derive(Serialize, Deserialize)]
struct InputFrame {
    camera: usize,
    /// Mid-exposure time, microseconds.
    time_us: f64,
    /// PNG path, relative to the JSON file.
    image: PathBuf,
    #[serde(default)]
    seed: Option<Seed>,
    #[serde(default)]
    center: Option<V3>,
}

const USAGE: &str = "golf-spin: markerless golf ball spin from camera images

  golf-spin measure <input.json> [--maps <folder>]   spin as JSON; optional check pictures
  golf-spin demo <folder>                            write a rendered shot and its input.json
  golf-spin bench [shots]                            accuracy on rendered shots (default 12)";

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let result = match args[..] {
        ["measure", input] => run_measure(Path::new(input), None),
        ["measure", input, "--maps", dir] => run_measure(Path::new(input), Some(Path::new(dir))),
        ["demo", dir] => demo(Path::new(dir)),
        ["bench"] => bench(12),
        ["bench", n] => n
            .parse()
            .map_err(|_| format!("not a number: {n}").into())
            .and_then(bench),
        _ => {
            eprintln!("{USAGE}");
            std::process::exit(2);
        }
    };
    if let Err(e) = result {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

type Outcome = Result<(), Box<dyn std::error::Error>>;

fn run_measure(path: &Path, maps: Option<&Path>) -> Outcome {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let input: Input =
        serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    let base = path.parent().unwrap_or(Path::new("."));
    let frames = input
        .frames
        .iter()
        .map(|f| {
            Ok(Frame {
                camera: f.camera,
                time_s: f.time_us * 1e-6,
                image: Gray::load_png(&base.join(&f.image))?,
                seed: f.seed,
                center: f.center,
            })
        })
        .collect::<Result<Vec<_>, golf_spin::SpinError>>()?;
    if let Some(dir) = maps {
        save_maps(&input, &frames, dir)?;
    }
    let r = measure(&input.cameras, &frames, &input.config)?;
    if let Some(dir) = maps {
        unspun(&input.cameras, &frames, &input.config, r.omega_rpm)?
            .save_png(&dir.join("unspun.png"))?;
    }
    println!("{}", serde_json::to_string_pretty(&r)?);
    Ok(())
}

fn save_maps(input: &Input, frames: &[Frame], dir: &Path) -> Outcome {
    std::fs::create_dir_all(dir)?;
    for (i, f) in frames.iter().enumerate() {
        let cam = input.cameras.get(f.camera).ok_or("unknown camera")?;
        let c = &input.config;
        let center = match f.center {
            Some(p) => p,
            None => {
                let seed = f
                    .seed
                    .or_else(|| golf_spin::locate::find_seed(&f.image))
                    .ok_or("ball not found")?;
                golf_spin::locate::locate(cam, &f.image, seed, c.ball_radius_m)?.center
            }
        };
        let lights = if c.lights.is_empty() {
            vec![cam.position]
        } else {
            c.lights.clone()
        };
        let map = dimple_map(cam, &f.image, center, c.ball_radius_m, &lights, &c.dimple);
        map.to_image().save_png(&dir.join(format!("map{i}.png")))?;
        let (x, y) = cam.project(center).ok_or("ball behind camera")?;
        eprintln!(
            "frame {i}: centre {x:.2},{y:.2} px, range {:.1} mm, usable {:.0}%, dimple strength {:.2}",
            norm(sub(center, cam.position)) * 1e3,
            map.usable() * 100.0,
            map.strength()
        );
    }
    Ok(())
}

/// The planned rig: 5 mm lens, 4 um pixels, 640x320 region, about 450 mm from the ball, on the
/// golfer's right looking across the target line. The second camera looks from 40 deg further
/// downrange and slightly above.
fn rig(two: bool) -> Vec<Camera> {
    let aim = [0.08, 0.0, 0.035];
    let mut c = vec![Camera::look_at(
        1250.0,
        319.5,
        159.5,
        [0.08, -0.45, 0.06],
        aim,
    )];
    if two {
        c.push(Camera::look_at(
            1250.0,
            319.5,
            159.5,
            [0.36, -0.33, 0.16],
            aim,
        ));
    }
    c
}

struct Case {
    name: &'static str,
    /// Ball speed m/s, launch angle deg, total spin rpm.
    shot: (f64, f64, f64),
    layout: Layout,
    optics: Optics,
    frames: usize,
    two: bool,
    /// Give the true ball centre instead of fitting the outline.
    known_center: bool,
}

const FPS: f64 = 1180.0;

struct Truth {
    omega_rpm: V3,
    back: f64,
    side: f64,
    axis: f64,
}

fn make(case: &Case, seed: u64) -> (Vec<Camera>, Vec<Frame>, Truth) {
    let mut rng = Rng(seed);
    let cams = rig(case.two);
    let (speed, vla, rpm) = case.shot;
    let (hla, tilt) = (rng.range(-4.0, 4.0), rng.range(-15.0, 15.0));
    let l = Launch::new(speed, vla, hla, rpm, tilt);
    // Real shots carry a little rifle spin as well.
    let rifle = scale(l.direction(), rng.range(-200.0, 200.0) / RPM);
    let omega = golf_trajectory::vec3::add(l.initial_spin(), rifle);
    let phase = rng.uniform() / FPS;
    let velocity = l.initial_velocity();
    let shot = Shot {
        start: golf_trajectory::vec3::add([-0.02, 0.0, 0.0213], scale(velocity, phase)),
        velocity,
        omega,
        orientation: rng.rotation(),
    };
    let ball = BallModel::new(case.layout, &mut rng);
    let mut frames = film(
        &ball,
        &shot,
        &cams,
        FPS,
        case.frames,
        &case.optics,
        &mut rng,
    );
    if case.known_center {
        for f in &mut frames {
            f.center = Some(golf_trajectory::vec3::add(
                shot.start,
                scale(velocity, f.time_s),
            ));
        }
    }
    let omega_rpm = scale(omega, RPM);
    let (back, side, _) = decompose(omega_rpm, l.direction());
    let truth = Truth {
        omega_rpm,
        back,
        side,
        axis: side.atan2(back).to_degrees(),
    };
    (cams, frames, truth)
}

fn bench(shots: u64) -> Outcome {
    const DRIVER: (f64, f64, f64) = (70.0, 12.0, 2600.0);
    const IRON: (f64, f64, f64) = (53.0, 17.0, 7000.0);
    const WEDGE: (f64, f64, f64) = (40.0, 27.0, 10000.0);
    let base = |name, shot| Case {
        name,
        shot,
        layout: Layout::Irregular,
        optics: Optics::default(),
        frames: 5,
        two: false,
        known_center: false,
    };
    let exposure = |us: f64| Optics {
        exposure_s: us * 1e-6,
        ..Optics::default()
    };
    let cases = [
        base("driver", DRIVER),
        base("7-iron", IRON),
        base("wedge", WEDGE),
        Case {
            known_center: true,
            ..base("driver, true centre", DRIVER)
        },
        Case {
            known_center: true,
            ..base("7-iron, true centre", IRON)
        },
        Case {
            known_center: true,
            ..base("wedge, true centre", WEDGE)
        },
        Case {
            two: true,
            ..base("driver, two cameras", DRIVER)
        },
        Case {
            two: true,
            ..base("7-iron, two cameras", IRON)
        },
        Case {
            two: true,
            ..base("wedge, two cameras", WEDGE)
        },
        Case {
            frames: 2,
            ..base("7-iron, 2 frames", IRON)
        },
        Case {
            layout: Layout::Icosahedral,
            ..base("7-iron, symmetric ball", IRON)
        },
        Case {
            layout: Layout::Icosahedral,
            frames: 2,
            ..base("  same, 2 frames", IRON)
        },
        Case {
            layout: Layout::Spiral,
            ..base("7-iron, spiral ball", IRON)
        },
        Case {
            optics: exposure(15.0),
            ..base("driver, 15 us", DRIVER)
        },
        Case {
            optics: exposure(30.0),
            ..base("driver, 30 us", DRIVER)
        },
        Case {
            optics: Optics {
                blur_px: 1.5,
                ..Optics::default()
            },
            ..base("7-iron, soft focus", IRON)
        },
        Case {
            optics: Optics {
                peak: 60.0,
                noise: 3.0,
                electrons: 15.0,
                ..Optics::default()
            },
            ..base("7-iron, dim and noisy", IRON)
        },
        Case {
            optics: Optics {
                gloss: 1.2,
                ..Optics::default()
            },
            ..base("7-iron, very glossy", IRON)
        },
    ];
    println!("Rendered shots, {shots} per row. Errors are medians; worst is the largest spin-vector error.");
    println!(
        "{:24} {:>6} {:>7} {:>7} {:>7} {:>7} {:>6} {:>6} {:>8} {:>8}",
        "case", "frames", "back", "side", "axis", "worst", "right", "kept", "bad kept", "ms"
    );
    for case in &cases {
        let (mut back, mut side, mut axis, mut vec_err) = (vec![], vec![], vec![], vec![]);
        let (mut right, mut kept, mut bad_kept, mut frames_n, mut ms, mut failed) =
            (0, 0, 0, 0, 0.0, 0);
        for s in 0..shots {
            let (cams, frames, truth) = make(case, 1000 + s);
            frames_n += frames.len();
            let t = Instant::now();
            let r = measure(&cams, &frames, &Config::default());
            ms += t.elapsed().as_secs_f64() * 1e3;
            let r = match r {
                Ok(r) => r,
                Err(e) => {
                    failed += 1;
                    if std::env::var_os("VERBOSE").is_some() {
                        println!("    shot {s}: {e}");
                    }
                    continue;
                }
            };
            let e = norm(sub(r.omega_rpm, truth.omega_rpm));
            let good = e < 0.1 * norm(truth.omega_rpm) + 100.0;
            right += u32::from(good);
            kept += u32::from(r.reliable);
            bad_kept += u32::from(r.reliable && !good);
            back.push((r.backspin_rpm - truth.back).abs());
            side.push((r.sidespin_rpm - truth.side).abs());
            axis.push((r.axis_deg - truth.axis).abs());
            vec_err.push(e);
            if std::env::var_os("VERBOSE").is_some() {
                println!(
                    "    shot {s}: n={} err {:?} score {:.2}/{:.2} spread {:?} speed {:.1}",
                    frames.len(),
                    sub(r.omega_rpm, truth.omega_rpm).map(f64::round),
                    r.score,
                    r.runner_up,
                    r.spread_rpm.map(f64::round),
                    r.ball_speed_mps
                );
            }
        }
        let med = |v: &mut Vec<f64>| {
            v.sort_by(f64::total_cmp);
            v.get(v.len() / 2).copied().unwrap_or(f64::NAN)
        };
        println!(
            "{:24} {:>6.1} {:>7.0} {:>7.0} {:>7.2} {:>7.0} {:>6} {:>6} {:>8} {:>8.0}{}",
            case.name,
            frames_n as f64 / shots as f64,
            med(&mut back),
            med(&mut side),
            med(&mut axis),
            vec_err.iter().copied().fold(0.0, f64::max),
            format!("{right}/{shots}"),
            format!("{kept}/{shots}"),
            bad_kept,
            ms / shots as f64,
            if failed > 0 {
                format!("  ({failed} refused)")
            } else {
                String::new()
            }
        );
    }
    Ok(())
}

fn demo(dir: &Path) -> Outcome {
    std::fs::create_dir_all(dir)?;
    let case = Case {
        name: "demo",
        shot: (53.0, 17.0, 7000.0),
        layout: Layout::Irregular,
        optics: Optics::default(),
        frames: 4,
        two: false,
        known_center: false,
    };
    let (cameras, frames, truth) = make(&case, 7);
    let mut input = Input {
        cameras,
        frames: Vec::new(),
        config: Config {
            ball_radius_m: BALL_RADIUS_M,
            ..Config::default()
        },
    };
    for (i, f) in frames.iter().enumerate() {
        let name = PathBuf::from(format!("frame{i}.png"));
        f.image.save_png(&dir.join(&name))?;
        input.frames.push(InputFrame {
            camera: f.camera,
            time_us: f.time_s * 1e6,
            image: name,
            seed: None,
            center: None,
        });
    }
    std::fs::write(
        dir.join("input.json"),
        serde_json::to_string_pretty(&input)?,
    )?;
    println!(
        "{} frames written to {}. True backspin {:.0} rpm, sidespin {:.0} rpm, axis {:.1} deg.",
        frames.len(),
        dir.display(),
        truth.back,
        truth.side,
        truth.axis
    );
    Ok(())
}
