//! Camera, ball motion and the trace behind the ball.

use bevy::anti_alias::fxaa::Fxaa;
use bevy::asset::RenderAssetUsages;
use bevy::camera::visibility::NoFrustumCulling;
use bevy::camera::Exposure;
use bevy::camera_controller::free_camera::{FreeCamera, FreeCameraPlugin};
use bevy::core_pipeline::tonemapping::Tonemapping;
use bevy::light::{AtmosphereEnvironmentMapLight, NotShadowCaster, NotShadowReceiver};
use bevy::mesh::{Indices, PrimitiveTopology};
use bevy::pbr::{Atmosphere, AtmosphereSettings, ScatteringMedium};
use bevy::post_process::bloom::Bloom;
use bevy::prelude::*;
use bevy::render::view::{ColorGrading, ColorGradingGlobal, ColorGradingSection};

use crate::layout::height;
use crate::scene::{Ball, BALL_RADIUS};
use crate::shot::{Flown, Range};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum View {
    Tee,
    Follow,
    Side,
    Landing,
    Ball,
    Free,
}

impl View {
    pub const ALL: [Self; 6] = [
        Self::Tee,
        Self::Follow,
        Self::Side,
        Self::Landing,
        Self::Ball,
        Self::Free,
    ];
    pub fn parse(s: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|v| format!("{v:?}").eq_ignore_ascii_case(s))
    }
}

#[derive(Resource)]
pub struct Eye {
    pub view: View,
    /// Draw the ball larger when it would be smaller than about two pixels.
    pub enlarge: bool,
    pub old_traces: bool,
    /// Jump to the new place instead of gliding.
    pub cut: bool,
}

impl Default for Eye {
    fn default() -> Self {
        Self {
            view: View::Tee,
            enlarge: true,
            old_traces: true,
            cut: true,
        }
    }
}

#[derive(Component)]
struct Trace;
#[derive(Component)]
struct OldTrace(usize);

pub struct ViewPlugin;

impl Plugin for ViewPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins(FreeCameraPlugin)
            .init_resource::<Eye>()
            .add_systems(Startup, setup)
            .add_systems(
                Update,
                (move_ball, aim_camera, draw_trace, keep_old_traces)
                    .chain()
                    .after(crate::shot::advance),
            );
    }
}

fn setup(
    mut commands: Commands,
    mut media: ResMut<Assets<ScatteringMedium>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    let firm = ColorGradingSection {
        contrast: 1.045,
        ..default()
    };
    commands.spawn((
        Camera3d::default(),
        Projection::Perspective(PerspectiveProjection {
            fov: 50f32.to_radians(),
            near: 0.02,
            far: 12_000.0,
            ..default()
        }),
        Transform::from_xyz(0.0, 1.6, 4.0),
        Atmosphere::earthlike(media.add(ScatteringMedium::default())),
        AtmosphereSettings::default(),
        AtmosphereEnvironmentMapLight::default(),
        Exposure { ev100: 13.35 },
        Tonemapping::AgX,
        ColorGrading {
            global: ColorGradingGlobal {
                post_saturation: 1.14,
                ..default()
            },
            shadows: firm,
            midtones: firm,
            highlights: firm,
        },
        Bloom::NATURAL,
        Msaa::Sample4,
        Fxaa::default(),
    ));
    commands.spawn((
        Trace,
        Mesh3d(meshes.add(empty())),
        MeshMaterial3d(materials.add(trace_material(Color::WHITE, 1.0))),
        NoFrustumCulling,
        NotShadowCaster,
        NotShadowReceiver,
    ));
}

fn trace_material(c: Color, strength: f32) -> StandardMaterial {
    StandardMaterial {
        base_color: (c.to_linear() * strength).with_alpha(1.0).into(),
        unlit: true,
        fog_enabled: false,
        cull_mode: None,
        ..default()
    }
}

fn empty() -> Mesh {
    Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    )
    .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, vec![[0.0f32; 3]; 3])
    .with_inserted_indices(Indices::U32(vec![0, 1, 2]))
}

/// Ball centre for a playback time.
fn ball_at(f: &Flown, t: f32) -> Vec3 {
    f.position(t) + Vec3::Y * BALL_RADIUS
}

fn move_ball(
    range: Res<Range>,
    eye: Res<Eye>,
    camera: Single<&Transform, (With<Camera3d>, Without<Ball>)>,
    mut ball: Single<&mut Transform, With<Ball>>,
) {
    if let Some(f) = range.current() {
        ball.translation = ball_at(f, range.t);
        ball.rotation = f.attitude(range.t);
    }
    let dist = ball.translation.distance(camera.translation);
    let grow = (dist * 0.0015 / BALL_RADIUS).max(1.0);
    ball.scale = Vec3::splat(if eye.enlarge { grow } else { 1.0 });
}

fn aim_camera(
    mut commands: Commands,
    time: Res<Time>,
    range: Res<Range>,
    mut eye: ResMut<Eye>,
    cam: Single<(Entity, &mut Transform, &mut Projection, Option<&FreeCamera>), With<Camera3d>>,
) {
    let (entity, mut tf, mut proj, free) = cam.into_inner();
    if eye.view == View::Free {
        if free.is_none() {
            commands.entity(entity).insert(FreeCamera {
                walk_speed: 8.0,
                run_speed: 45.0,
                ..default()
            });
            if let Projection::Perspective(p) = &mut *proj {
                p.fov = 50f32.to_radians();
            }
        }
        return;
    }
    if free.is_some() {
        commands.entity(entity).remove::<FreeCamera>();
    }
    let rest = Vec3::Y * BALL_RADIUS;
    let f = range.current();
    let t = range.t;
    let ball = f.map_or(rest, |f| ball_at(f, t));
    let heading = f.map_or(Vec3::NEG_Z, |f| {
        let v = f.position(t + 0.05) - f.position((t - 0.05).max(0.0));
        let v = Vec3::new(v.x, 0.0, v.z);
        let overall = f.position(f.end());
        let overall = Vec3::new(overall.x, 0.0, overall.z).normalize_or(Vec3::NEG_Z);
        // A nearly stopped ball has no useful direction of its own.
        (v.normalize_or_zero() * v.length().min(1.0) + overall * 0.3).normalize_or(overall)
    });
    let (mut from, mut look, mut fov) = match eye.view {
        View::Follow => {
            let back = 5.5 + ball.y * 0.12;
            (
                ball - heading * back + Vec3::Y * (1.1 + ball.y * 0.03),
                ball + heading * 6.0,
                58.0,
            )
        }
        View::Side => {
            // Far enough to the right to hold the whole flight.
            let reach = f.map_or(200.0, |f| f.result.metrics.total_downrange_m as f32);
            let mid = Vec3::new(0.0, 12.0, -reach * 0.5);
            (
                Vec3::new(reach * 0.58 + 20.0, 34.0, -reach * 0.5),
                mid,
                62.0,
            )
        }
        View::Landing => {
            let end = f.map_or(Vec3::new(0.0, 0.0, -230.0), |f| {
                let m = &f.result.metrics;
                Vec3::new(m.carry_lateral_m as f32, 0.0, -m.carry_downrange_m as f32)
            });
            let from = end + Vec3::new(13.0, 3.2, -30.0);
            (from, ball, 42.0)
        }
        View::Ball => (ball + Vec3::new(0.13, 0.055, 0.17), ball, 30.0),
        _ => {
            // Behind the player, panning and zooming after the ball like a camera operator.
            let from = Vec3::new(0.42, 1.55, 3.9);
            let gone = (ball.distance(rest) / 60.0).clamp(0.0, 1.0);
            let ahead = Vec3::new(0.0, 5.0, -60.0);
            let calm = rest.lerp(ahead, 0.028);
            let fov = 50.0 - 12.0 * gone;
            // Once the ball climbs, keep it in the upper part of the picture and the range below.
            let dir = calm.lerp(ball, gone) - from;
            let flat = Vec3::new(dir.x, 0.0, dir.z).length();
            let pitch = dir.y.atan2(flat) - gone * 0.24 * f32::to_radians(fov);
            let look = from + Vec3::new(dir.x, flat * pitch.tan(), dir.z);
            (from, look, fov)
        }
    };
    from.y = from.y.max(height(-from.z, from.x) + 0.04);
    if !look.is_finite() || look.distance(from) < 1e-3 {
        look = from + Vec3::NEG_Z;
    }
    if !fov.is_finite() {
        fov = 50.0;
    }
    let want = Transform::from_translation(from).looking_at(look, Vec3::Y);
    let k = if eye.cut || range.paused || eye.view == View::Ball {
        1.0
    } else {
        1.0 - (-time.delta_secs() * 9.0).exp()
    };
    eye.cut = false;
    tf.translation = tf.translation.lerp(want.translation, k);
    tf.rotation = tf.rotation.slerp(want.rotation, k);
    if let Projection::Perspective(p) = &mut *proj {
        p.fov += (fov.to_radians() - p.fov) * k;
    }
}

/// Tube through the flight up to time `t`, about two pixels wide from any distance.
fn tube(f: &Flown, t: f32, eye: Vec3, width: f32) -> Mesh {
    const SIDES: usize = 6;
    let last = f.locate(t).0;
    let mut path: Vec<Vec3> = f.result.waypoints[..=last]
        .iter()
        .step_by(4)
        .map(|w| crate::shot::place(w) + Vec3::Y * BALL_RADIUS)
        .collect();
    path.push(ball_at(f, t));
    path.dedup_by(|a, b| a.distance(*b) < 0.02);
    if path.len() < 2 {
        return empty();
    }
    let mut pos = Vec::with_capacity(path.len() * SIDES);
    let mut index = Vec::with_capacity(path.len() * SIDES * 6);
    for (i, p) in path.iter().enumerate() {
        let dir = path[(i + 1).min(path.len() - 1)] - path[i.saturating_sub(1)];
        let dir = dir.normalize_or(Vec3::NEG_Z);
        let x = dir.cross(Vec3::Y).normalize_or(Vec3::X);
        let y = x.cross(dir);
        // Thin near the viewer and tapering at the tee.
        let near = (p.distance(path[0]) / 6.0).clamp(0.12, 1.0);
        let r = ((p.distance(eye) * 0.00095).max(0.004) * near).min(0.5) * width;
        for s in 0..SIDES {
            let (sin, cos) = (s as f32 / SIDES as f32 * std::f32::consts::TAU).sin_cos();
            pos.push((*p + (x * cos + y * sin) * r).to_array());
        }
        if i > 0 {
            let (a, b) = (((i - 1) * SIDES) as u32, (i * SIDES) as u32);
            for s in 0..SIDES as u32 {
                let n = (s + 1) % SIDES as u32;
                index.extend([a + s, b + s, a + n, a + n, b + s, b + n]);
            }
        }
    }
    Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    )
    .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, pos)
    .with_inserted_indices(Indices::U32(index))
}

fn draw_trace(
    range: Res<Range>,
    eye: Res<Eye>,
    camera: Single<&Transform, With<Camera3d>>,
    trace: Single<(&Mesh3d, &MeshMaterial3d<StandardMaterial>), With<Trace>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    let mesh = match range.current() {
        Some(f) if eye.view != View::Ball => tube(f, range.t, camera.translation, 1.0),
        _ => empty(),
    };
    if let Some(m) = meshes.get_mut(&trace.0 .0) {
        *m = mesh;
    }
    if let (Some(f), Some(m)) = (range.current(), materials.get_mut(&trace.1 .0)) {
        *m = trace_material(f.color, 2.4);
    }
}

fn keep_old_traces(
    mut commands: Commands,
    range: Res<Range>,
    eye: Res<Eye>,
    camera: Single<&Transform, With<Camera3d>>,
    old: Query<(Entity, &OldTrace, &Mesh3d)>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut drawn: Local<Vec3>,
) {
    let done = range.shots.len().saturating_sub(1);
    let show = eye.old_traces && eye.view != View::Ball;
    for (e, o, _) in &old {
        if o.0 >= done || !show {
            commands.entity(e).despawn();
        }
    }
    if !show {
        return;
    }
    // Widths depend on the viewer; refresh them once the viewer has moved noticeably.
    let moved = drawn.distance(camera.translation) > 8.0;
    for (_, o, m) in old.iter().filter(|(_, o, _)| moved && o.0 < done) {
        let f = &range.shots[o.0];
        if let Some(m) = meshes.get_mut(&m.0) {
            *m = tube(f, f.end(), camera.translation, 0.7);
        }
    }
    if moved {
        *drawn = camera.translation;
    }
    for i in (0..done).filter(|i| !old.iter().any(|(_, o, _)| o.0 == *i)) {
        let f = &range.shots[i];
        commands.spawn((
            OldTrace(i),
            Mesh3d(meshes.add(tube(f, f.end(), camera.translation, 0.7))),
            MeshMaterial3d(materials.add(trace_material(f.color, 0.8))),
            NoFrustumCulling,
            NotShadowCaster,
            NotShadowReceiver,
        ));
    }
}
