//! 3D driving range driven by the `golf_trajectory` physics.

// Engine systems take their inputs as arguments, which trips both of these lints.
#![allow(clippy::too_many_arguments, clippy::type_complexity)]

mod layout;
mod scene;
mod shot;
mod ui;
mod view;

use std::path::PathBuf;

use bevy::diagnostic::{DiagnosticsStore, FrameTimeDiagnosticsPlugin};
use bevy::light::DirectionalLightShadowMap;
use bevy::prelude::*;
use bevy::render::view::screenshot::{save_to_disk, Screenshot, ScreenshotCaptured};
use bevy::window::{PresentMode, WindowResolution};
use bevy_egui::EguiPlugin;

use shot::Range;
use view::{Eye, View};

const USAGE: &str = "golf-range: 3D driving range

  golf-range [shots.json|shots.csv]   open the range, optionally with a list of shots (N = next)
  golf-range --watch live.json        play the last shot of the file whenever the file changes

Picture for a report, then exit:
  golf-range [shots] --capture out.png [--view tee|follow|side|landing|ball] [--at seconds]
             [--shot n] [--hour h] [--clouds 0..0.8] [--size 1920x1080] [--no-ui]";

#[derive(Default)]
struct Args {
    file: Option<PathBuf>,
    watch: Option<PathBuf>,
    capture: Option<PathBuf>,
    view: Option<View>,
    at: f32,
    shot: usize,
    hour: Option<f32>,
    clouds: Option<f32>,
    size: Option<(u32, u32)>,
    no_ui: bool,
}

fn parse() -> Result<Args, String> {
    let mut a = Args::default();
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        let mut value = || it.next().ok_or(format!("{arg} needs a value"));
        fn num<T: std::str::FromStr>(s: String) -> Result<T, String> {
            s.parse().map_err(|_| format!("`{s}` is not a number"))
        }
        match arg.as_str() {
            "--watch" => a.watch = Some(value()?.into()),
            "--capture" => a.capture = Some(value()?.into()),
            "--view" => {
                let v = value()?;
                a.view = Some(View::parse(&v).ok_or(format!("unknown view `{v}`"))?);
            }
            "--at" => a.at = num(value()?)?,
            "--shot" => a.shot = num::<usize>(value()?)?.saturating_sub(1),
            "--hour" => a.hour = Some(num(value()?)?),
            "--clouds" => a.clouds = Some(num(value()?)?),
            "--size" => {
                let v = value()?;
                let (w, h) = v.split_once('x').ok_or("--size wants e.g. 1920x1080")?;
                a.size = Some((num(w.into())?, num(h.into())?));
            }
            "--no-ui" => a.no_ui = true,
            s if s.starts_with('-') => return Err(format!("unknown option {s}")),
            s => a.file = Some(s.into()),
        }
    }
    Ok(a)
}

#[derive(Resource)]
struct Capture {
    path: PathBuf,
    frame: u32,
}

fn main() {
    let args = parse().unwrap_or_else(|e| {
        eprintln!("{e}\n\n{USAGE}");
        std::process::exit(2);
    });
    let mut range = Range::new();
    if let Some(p) = &args.file {
        range.queue = shot::read_file(p).unwrap_or_else(|e| {
            eprintln!("{e}");
            std::process::exit(1);
        });
    }
    range.watch = args.watch.map(|p| (p, None));
    let mut eye = Eye::default();
    let mut sky = scene::Sky::default();
    let mut ui = ui::Ui::default();
    sky.hour = args.hour.unwrap_or(sky.hour);
    sky.clouds = args.clouds.unwrap_or(sky.clouds);
    eye.view = args.view.unwrap_or(eye.view);
    ui.hidden = args.no_ui;
    // With --watch the picture shows live playback of whatever arrives in the file.
    if args.capture.is_some() && range.watch.is_none() {
        let list = if range.queue.is_empty() {
            &range.presets
        } else {
            &range.queue
        };
        let Some(q) = list.get(args.shot).cloned() else {
            eprintln!("there is no shot {}", args.shot + 1);
            std::process::exit(1);
        };
        range.load(&q);
        range.hit();
        if let Some(e) = &range.error {
            eprintln!("{e}");
            std::process::exit(1);
        }
        range.t = args.at;
        range.paused = true;
    }

    let mut resolution = WindowResolution::new(1600, 900);
    if let Some((w, h)) = args.size {
        resolution = WindowResolution::new(w, h).with_scale_factor_override(1.0);
    }
    let mut app = App::new();
    app.add_plugins(DefaultPlugins.set(WindowPlugin {
        primary_window: Some(Window {
            title: "GCFive Range".into(),
            resolution,
            present_mode: PresentMode::AutoVsync,
            ..default()
        }),
        ..default()
    }))
    .insert_resource(DirectionalLightShadowMap { size: 4096 })
    .insert_resource(range)
    .insert_resource(eye)
    .insert_resource(sky)
    .insert_resource(ui)
    .add_plugins((
        EguiPlugin::default(),
        FrameTimeDiagnosticsPlugin::default(),
        scene::ScenePlugin,
        view::ViewPlugin,
        ui::UiPlugin,
    ))
    .add_systems(Update, (shot::watch, shot::advance).chain());
    if let Some(path) = args.capture {
        app.insert_resource(Capture { path, frame: 0 })
            .add_systems(Last, capture);
    }
    app.run();
}

/// Give shaders, sky tables and fonts time to settle, then save one picture and quit.
fn capture(mut commands: Commands, mut c: ResMut<Capture>, stats: Res<DiagnosticsStore>) {
    c.frame += 1;
    if c.frame == 240 {
        if let Some(ms) = stats
            .get(&FrameTimeDiagnosticsPlugin::FRAME_TIME)
            .and_then(|d| d.average())
        {
            println!("{ms:.1} ms per frame");
        }
        commands
            .spawn(Screenshot::primary_window())
            .observe(save_to_disk(c.path.clone()))
            .observe(
                |_: On<ScreenshotCaptured>, mut exit: MessageWriter<AppExit>| {
                    exit.write(AppExit::Success);
                },
            );
    }
}
