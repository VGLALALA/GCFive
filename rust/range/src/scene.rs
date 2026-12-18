//! Everything you see: ground, grass, trees, targets, tee line, sky and light.

use std::f32::consts::{PI, TAU};

use ab_glyph::{Font, FontRef, PxScale, ScaleFont};
use bevy::asset::RenderAssetUsages;
use bevy::camera::visibility::{NoFrustumCulling, VisibilityRange};
use bevy::image::ImageSampler;
use bevy::light::light_consts::lux;
use bevy::light::{CascadeShadowConfigBuilder, NotShadowCaster, NotShadowReceiver};
use bevy::mesh::{Indices, PrimitiveTopology};
use bevy::pbr::{ExtendedMaterial, MaterialExtension};
use bevy::prelude::*;
use bevy::render::render_resource::{AsBindGroup, Extent3d, Face, TextureDimension, TextureFormat};
use bevy::shader::ShaderRef;

use crate::layout::{height, noise, Layout, FLAT_HALF_WIDTH};
use crate::shot::Range;

pub const BALL_RADIUS: f32 = 0.021_335;

#[derive(Asset, AsBindGroup, TypePath, Debug, Clone)]
pub struct Ground {
    #[texture(100)]
    #[sampler(101)]
    map: Handle<Image>,
}

impl MaterialExtension for Ground {
    fn fragment_shader() -> ShaderRef {
        "embedded://golf_range/shaders/ground.wgsl".into()
    }
}

#[derive(Asset, AsBindGroup, TypePath, Debug, Clone)]
pub struct Grass {
    #[texture(100, visibility(vertex, fragment))]
    #[sampler(101, visibility(vertex, fragment))]
    map: Handle<Image>,
    #[uniform(102, visibility(vertex, fragment))]
    wind: Vec4,
}

impl MaterialExtension for Grass {
    fn vertex_shader() -> ShaderRef {
        "embedded://golf_range/shaders/grass.wgsl".into()
    }
    fn fragment_shader() -> ShaderRef {
        "embedded://golf_range/shaders/grass.wgsl".into()
    }
}

#[derive(Asset, AsBindGroup, TypePath, Debug, Clone)]
pub struct Clouds {
    /// Direction to the sun, cloud cover 0..1.
    #[uniform(0)]
    sun: Vec4,
    /// Wind drift x, z, unused, daylight.
    #[uniform(1)]
    drift: Vec4,
}

impl Material for Clouds {
    fn fragment_shader() -> ShaderRef {
        "embedded://golf_range/shaders/clouds.wgsl".into()
    }
    fn alpha_mode(&self) -> AlphaMode {
        AlphaMode::Blend
    }
    fn specialize(
        _: &bevy::pbr::MaterialPipeline,
        d: &mut bevy::render::render_resource::RenderPipelineDescriptor,
        _: &bevy::mesh::MeshVertexBufferLayoutRef,
        _: bevy::pbr::MaterialPipelineKey<Self>,
    ) -> Result<(), bevy::render::render_resource::SpecializedMeshPipelineError> {
        d.primitive.cull_mode = None;
        Ok(())
    }
}

type GroundMat = ExtendedMaterial<StandardMaterial, Ground>;
type GrassMat = ExtendedMaterial<StandardMaterial, Grass>;

#[derive(Resource, Clone, PartialEq)]
pub struct Sky {
    /// Local time, h.
    pub hour: f32,
    pub clouds: f32,
}

impl Default for Sky {
    fn default() -> Self {
        Self {
            hour: 16.2,
            clouds: 0.46,
        }
    }
}

#[derive(Component)]
pub struct Ball;
#[derive(Component)]
pub struct Sun;
#[derive(Component)]
struct CloudDome;
#[derive(Component)]
struct GrassTile(i32, i32);
#[derive(Component)]
struct Cloth;

pub struct ScenePlugin;

impl Plugin for ScenePlugin {
    fn build(&self, app: &mut App) {
        bevy::asset::embedded_asset!(app, "shaders/ground.wgsl");
        bevy::asset::embedded_asset!(app, "shaders/grass.wgsl");
        bevy::asset::embedded_asset!(app, "shaders/clouds.wgsl");
        app.add_plugins((
            MaterialPlugin::<GroundMat>::default(),
            MaterialPlugin::<GrassMat>::default(),
            MaterialPlugin::<Clouds>::default(),
        ))
        .init_resource::<Sky>()
        .insert_resource(GlobalAmbientLight::NONE)
        .add_systems(Startup, (ground, trees, targets, tee_line, sky))
        .add_systems(Update, (move_sun, wave_cloth, update_wind))
        .add_systems(
            PostUpdate,
            follow_camera.before(TransformSystems::Propagate),
        );
    }
}

/// Mesh under construction, with a colour per vertex.
#[derive(Default)]
struct Build {
    pos: Vec<[f32; 3]>,
    normal: Vec<[f32; 3]>,
    uv: Vec<[f32; 2]>,
    color: Vec<[f32; 4]>,
    index: Vec<u32>,
}

impl Build {
    fn vertex(&mut self, p: Vec3, n: Vec3, uv: [f32; 2], c: [f32; 4]) -> u32 {
        self.pos.push(p.to_array());
        self.normal.push(n.to_array());
        self.uv.push(uv);
        self.color.push(c);
        self.pos.len() as u32 - 1
    }

    /// Quad from corners in order around its edge.
    fn quad(&mut self, p: [Vec3; 4], n: [Vec3; 4], c: [f32; 4]) {
        let uv = [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];
        let i = (0..4).map(|k| self.vertex(p[k], n[k], uv[k], c)).min();
        let i = i.unwrap_or(0);
        self.index.extend([i, i + 1, i + 2, i, i + 2, i + 3]);
    }

    fn cuboid(&mut self, center: Vec3, size: Vec3, c: [f32; 4]) {
        let h = size / 2.0;
        for (n, u) in [
            (Vec3::X, Vec3::Y),
            (Vec3::NEG_X, Vec3::Y),
            (Vec3::Y, Vec3::Z),
            (Vec3::NEG_Y, Vec3::Z),
            (Vec3::Z, Vec3::Y),
            (Vec3::NEG_Z, Vec3::Y),
        ] {
            let s = u.cross(n);
            let at = |a: f32, b: f32| center + (n + s * a + u * b) * h;
            self.quad(
                [at(-1.0, -1.0), at(1.0, -1.0), at(1.0, 1.0), at(-1.0, 1.0)],
                [n; 4],
                c,
            );
        }
    }

    /// Tapered tube between two points.
    fn limb(&mut self, a: Vec3, b: Vec3, ra: f32, rb: f32, sides: u32, c: [f32; 4]) {
        let axis = (b - a).normalize_or(Vec3::Y);
        let (x, y) = axis.any_orthonormal_pair();
        let first = self.pos.len() as u32;
        for k in 0..=sides {
            let t = k as f32 / sides as f32;
            let n = x * (t * TAU).cos() + y * (t * TAU).sin();
            self.vertex(a + n * ra, n, [t, 1.0], c);
            self.vertex(b + n * rb, n, [t, 0.0], c);
        }
        for k in 0..sides {
            let i = first + 2 * k;
            self.index.extend([i, i + 2, i + 1, i + 1, i + 2, i + 3]);
        }
    }

    fn mesh(self) -> Mesh {
        Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::default(),
        )
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, self.pos)
        .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, self.normal)
        .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, self.uv)
        .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, self.color)
        .with_inserted_indices(Indices::U32(self.index))
    }
}

/// Repeatable random numbers in 0..1.
struct Dice(u32);
impl Dice {
    fn roll(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
        let w = ((self.0 >> ((self.0 >> 28) + 4)) ^ self.0).wrapping_mul(277_803_737);
        ((w >> 22) ^ w) as f32 / u32::MAX as f32
    }
    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.roll()
    }
    fn dir(&mut self) -> Vec3 {
        let z = self.range(-1.0, 1.0);
        let a = self.range(0.0, TAU);
        let r = (1.0 - z * z).sqrt();
        Vec3::new(r * a.cos(), z, r * a.sin())
    }
}

/// Signed distances to turf edges, baked for the shaders: 160 m wide, 360 m long.
fn surface_map(layout: &Layout) -> Image {
    const W: u32 = 640;
    const H: u32 = 1440;
    let mut px = Vec::with_capacity((W * H * 4) as usize);
    for y in 0..H {
        for x in 0..W {
            let r = (x as f32 + 0.5) / W as f32 * 160.0 - 80.0;
            let d = (y as f32 + 0.5) / H as f32 * 360.0 - 20.0;
            for v in layout.distances(d, r) {
                px.push(((v / 8.0 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8);
            }
            px.push(255);
        }
    }
    let mut img = Image::new(
        Extent3d {
            width: W,
            height: H,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        px,
        TextureFormat::Rgba8Unorm,
        RenderAssetUsages::RENDER_WORLD,
    );
    img.sampler = ImageSampler::linear();
    img
}

const TILE: f32 = 2.0;
const TILES: i32 = 34;

fn ground(
    mut commands: Commands,
    range: Res<Range>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut images: ResMut<Assets<Image>>,
    mut grounds: ResMut<Assets<GroundMat>>,
    mut grasses: ResMut<Assets<GrassMat>>,
) {
    let map = images.add(surface_map(&range.layout));

    // Cells grow from 2.5 m near the range to about 60 m on the horizon.
    const N: i32 = 220;
    let spread = |i: i32| {
        let t = i as f32 / N as f32;
        t * 550.0 + t.powi(5) * 4500.0
    };
    let mut b = Build::default();
    for j in -N..=N {
        for i in -N..=N {
            let (r, d) = (spread(i), 150.0 + spread(j));
            let e = 0.5 + 0.01 * (r.abs() + d.abs());
            let n = Vec3::new(
                height(d, r - e) - height(d, r + e),
                2.0 * e,
                height(d + e, r) - height(d - e, r),
            );
            b.vertex(
                Vec3::new(r, height(d, r), -d),
                n.normalize(),
                [0.0; 2],
                [1.0; 4],
            );
        }
    }
    let w = (2 * N + 1) as u32;
    for j in 0..w - 1 {
        for i in 0..w - 1 {
            let k = j * w + i;
            b.index.extend([k, k + 1, k + w, k + 1, k + w + 1, k + w]);
        }
    }
    commands.spawn((
        Mesh3d(meshes.add(b.mesh())),
        MeshMaterial3d(grounds.add(ExtendedMaterial {
            base: StandardMaterial::default(),
            extension: Ground { map: map.clone() },
        })),
        NoFrustumCulling,
    ));

    // One tile of blades, reused all around the camera.
    let mut dice = Dice(11);
    let mut b = Build::default();
    for _ in 0..3400 {
        let root = Vec3::new(dice.range(0.0, TILE), 0.0, dice.range(0.0, TILE));
        let a = dice.range(0.0, TAU);
        let face = Vec3::new(a.cos(), 0.0, a.sin());
        let c = [dice.roll(), dice.roll(), dice.roll(), 1.0];
        let i = b.pos.len() as u32;
        for uv in [[-1.0, 0.0], [1.0, 0.0], [-1.0, 0.5], [1.0, 0.5], [0.0, 1.0]] {
            b.vertex(root, face, uv, c);
        }
        b.index
            .extend([i, i + 1, i + 2, i + 1, i + 3, i + 2, i + 2, i + 3, i + 4]);
    }
    let tile = meshes.add(b.mesh());
    let material = grasses.add(ExtendedMaterial {
        base: StandardMaterial {
            perceptual_roughness: 0.75,
            reflectance: 0.3,
            cull_mode: None,
            diffuse_transmission: 0.25,
            ..default()
        },
        extension: Grass {
            map,
            wind: Vec4::new(0.0, 0.0, TILES as f32 * TILE / 2.0, 0.0),
        },
    });
    for i in 0..TILES {
        for j in 0..TILES {
            commands.spawn((
                GrassTile(i, j),
                Mesh3d(tile.clone()),
                MeshMaterial3d(material.clone()),
                Transform::default(),
                NotShadowCaster,
            ));
        }
    }
}

/// Keep the grass tiles and the cloud dome around the camera.
fn follow_camera(
    camera: Single<&Transform, With<Camera3d>>,
    mut tiles: Query<
        (&GrassTile, &mut Transform, &mut Visibility),
        (Without<Camera3d>, Without<CloudDome>),
    >,
    mut dome: Single<&mut Transform, (With<CloudDome>, Without<Camera3d>)>,
) {
    let c = camera.translation;
    dome.translation = c;
    let above = c.y - height(-c.z, c.x);
    let wrap = |cam: f32, k: i32| {
        // The copy of column `k` nearest to the camera.
        let n = ((cam / TILE - k as f32) / TILES as f32).round();
        (k as f32 + n * TILES as f32) * TILE
    };
    for (t, mut tf, mut vis) in &mut tiles {
        let p = Vec3::new(wrap(c.x, t.0), 0.0, wrap(c.z, t.1));
        let used = above < 25.0 && p.x.abs() < FLAT_HALF_WIDTH + TILE;
        vis.set_if_neq(if used {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        });
        if tf.translation != p {
            tf.translation = p;
        }
    }
}

const BARK: [f32; 4] = [0.085, 0.060, 0.042, 1.0];

/// Broadleaf tree about 11 m tall. `leaves` scales the leaf count; fewer leaves are larger.
fn broadleaf(seed: u32, leaves: f32) -> Mesh {
    let mut dice = Dice(seed);
    let mut b = Build::default();
    let mut tips = Vec::new();
    let mut open = vec![(Vec3::ZERO, Vec3::Y, 3.1, 0.21, 0)];
    while let Some((p, dir, len, rad, level)) = open.pop() {
        let end = p + dir * len;
        b.limb(p, end, rad, rad * 0.68, if level < 2 { 9 } else { 5 }, BARK);
        if level >= 2 {
            tips.push((end, 1.0));
        }
        if level == 4 {
            continue;
        }
        for k in 0..if level == 0 { 5 } else { 3 } {
            let out = (dir + dice.dir() * if level == 0 { 0.85 } else { 0.75 } + Vec3::Y * 0.18)
                .normalize();
            let l = len * dice.range(0.58, 0.80);
            let from = end - dir * len * 0.22 * (k as f32 * 0.5) * dice.roll();
            open.push((from, out, l, rad * 0.62, level + 1));
        }
    }
    let mid = tips.iter().map(|t| t.0).sum::<Vec3>() / tips.len() as f32;
    let hue = [0.048, 0.088, 0.018];
    let per_tip = (84.0 * leaves) as usize;
    let size = 0.135 / leaves.sqrt();
    for (tip, _) in tips {
        let bulk = dice.range(0.78, 1.2);
        for _ in 0..per_tip.max(3) {
            let p = tip + dice.dir() * 1.15 * dice.roll().sqrt();
            // Light a crown as one rounded mass, with some sparkle from single leaves.
            let round = (p - mid).normalize_or(Vec3::Y);
            let n = (round + dice.dir() * 0.55 + Vec3::Y * 0.25).normalize();
            let depth = ((p - mid).length() / 4.2).clamp(0.45, 1.0);
            let v = bulk * depth * dice.range(0.75, 1.25);
            leaf(&mut b, &mut dice, p, n, size, size * 0.62, shade(hue, v));
        }
    }
    b.mesh()
}

/// Spruce about 13 m tall.
fn spruce(seed: u32, needles: f32) -> Mesh {
    let mut dice = Dice(seed);
    let mut b = Build::default();
    const TOP: f32 = 13.0;
    b.limb(Vec3::ZERO, Vec3::Y * TOP, 0.19, 0.01, 8, BARK);
    let hue = [0.022, 0.050, 0.020];
    let mut y = 1.1;
    while y < TOP - 0.15 {
        let reach = 2.7 * (1.0 - y / TOP).powf(0.85) + 0.08;
        let n = 9;
        let spin = dice.range(0.0, TAU);
        for k in 0..n {
            let a = spin + (k as f32 + dice.range(-0.3, 0.3)) * TAU / n as f32;
            let out = Vec3::new(a.cos(), dice.range(-0.35, -0.12), a.sin());
            let len = reach * dice.range(0.75, 1.1);
            let base = Vec3::Y * y;
            b.limb(base, base + out * len, 0.022, 0.004, 3, BARK);
            let count = ((len * 34.0 * needles) as usize).max(2);
            for _ in 0..count {
                let t = dice.roll().sqrt();
                let side = Vec3::new(-a.sin(), 0.0, a.cos());
                let w = 0.42 * (1.15 - t) * len.min(1.6);
                let drop = Vec3::Y * dice.range(-0.14, 0.03);
                let p = base + out * len * t + side * dice.range(-w, w) + drop;
                let nrm = (Vec3::new(a.cos(), 0.55, a.sin()) + dice.dir() * 0.45).normalize();
                let v = (0.45 + 0.75 * t) * dice.range(0.75, 1.25);
                let s = 0.15 / needles.sqrt();
                leaf(&mut b, &mut dice, p, nrm, s, s * 0.34, shade(hue, v));
            }
        }
        y += 0.30;
    }
    b.mesh()
}

fn shade(c: [f32; 3], v: f32) -> [f32; 4] {
    [c[0] * v, c[1] * v, c[2] * v, 1.0]
}

/// Pointed four-corner leaf.
fn leaf(b: &mut Build, dice: &mut Dice, p: Vec3, n: Vec3, len: f32, wid: f32, c: [f32; 4]) {
    let along = dice.dir();
    let side = along.cross(dice.dir()).normalize_or(Vec3::X);
    let corners = [
        p - along * len,
        p + side * wid,
        p + along * len,
        p - side * wid,
    ];
    b.quad(corners, [n; 4], c);
}

fn trees(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    let foliage = materials.add(StandardMaterial {
        perceptual_roughness: 0.8,
        reflectance: 0.25,
        cull_mode: None,
        diffuse_transmission: 0.35,
        ..default()
    });
    const KINDS: u32 = 7;
    let mut make = |k: u32, density: f32| {
        meshes.add(if k < 4 {
            broadleaf(100 + k, density)
        } else {
            spruce(200 + k, density)
        })
    };
    let levels: Vec<[Handle<Mesh>; 3]> = (0..KINDS)
        .map(|k| [make(k, 1.0), make(k, 0.28), make(k, 0.07)])
        .collect();
    let mut dice = Dice(5);
    let mut spots: Vec<(f32, f32, f32)> = Vec::new();
    let mut tries = 0;
    while spots.len() < 1500 && tries < 60_000 {
        tries += 1;
        let d = dice.range(-60.0, 620.0);
        let r = dice.range(-330.0, 330.0);
        let off = (r.abs() - 79.0).max(d - 343.0).max(-34.0 - d);
        if off < 0.0 {
            continue;
        }
        // Dense along the edge, thinning into groves behind.
        let chance = if off < 26.0 {
            0.9
        } else {
            (noise(d * 0.02, r * 0.02 + 9.0) - 0.35).max(0.0)
        };
        let gap = 3.6 + 0.012 * off;
        if dice.roll() > chance || spots.iter().any(|s| (s.0 - d).hypot(s.1 - r) < gap) {
            continue;
        }
        spots.push((d, r, dice.range(0.72, 1.35)));
    }
    for (d, r, size) in spots {
        // Conifers keep to their own stands.
        let conifer = noise(d * 0.018 + 50.0, r * 0.018) > 0.56;
        let kind = if conifer {
            4 + (dice.roll() * 2.99) as usize
        } else {
            (dice.roll() * 3.99) as usize
        };
        let t = Transform::from_xyz(r, height(d, r) - 0.15, -d)
            .with_rotation(Quat::from_rotation_y(dice.range(0.0, TAU)))
            .with_scale(Vec3::new(size, size * dice.range(0.9, 1.15), size));
        let cut = [0.0..0.0, 55.0..65.0, 150.0..170.0, 9000.0..9001.0];
        for (l, mesh) in levels[kind].iter().enumerate() {
            commands.spawn((
                Mesh3d(mesh.clone()),
                MeshMaterial3d(foliage.clone()),
                t,
                VisibilityRange {
                    start_margin: cut[l].clone(),
                    end_margin: cut[l + 1].clone(),
                    use_aabb: false,
                },
            ));
        }
    }
}

/// Text on a plain board.
fn label(text: &str, w: u32, h: u32, ink: [u8; 3], paper: [u8; 3]) -> Image {
    let font = FontRef::try_from_slice(include_bytes!("../assets/FiraMono-subset.ttf"))
        .expect("bundled font is valid");
    let mut px: Vec<u8> = (0..w * h)
        .flat_map(|i| {
            let (x, y) = (i % w, i / w);
            let m = h / 24;
            let frame = x < m || y < m || x >= w - m || y >= h - m;
            let c = if frame { ink } else { paper };
            [c[0], c[1], c[2], 255]
        })
        .collect();
    let scale = PxScale::from(h as f32 * 0.82);
    let sized = font.as_scaled(scale);
    let width: f32 = text
        .chars()
        .map(|c| sized.h_advance(font.glyph_id(c)))
        .sum();
    let mut x = (w as f32 - width) / 2.0;
    let y = (h as f32 + sized.ascent() + sized.descent()) / 2.0;
    for c in text.chars() {
        let id = font.glyph_id(c);
        let g = id.with_scale_and_position(scale, ab_glyph::point(x, y));
        x += sized.h_advance(id);
        if let Some(o) = font.outline_glyph(g) {
            let b = o.px_bounds();
            o.draw(|gx, gy, cover| {
                let (ix, iy) = (gx as i32 + b.min.x as i32, gy as i32 + b.min.y as i32);
                if ix < 0 || iy < 0 || ix >= w as i32 || iy >= h as i32 {
                    return;
                }
                let i = ((iy as u32 * w + ix as u32) * 4) as usize;
                for k in 0..3 {
                    let (p, q) = (f32::from(px[i + k]), f32::from(ink[k]));
                    px[i + k] = (p + (q - p) * cover.min(1.0)) as u8;
                }
            });
        }
    }
    let mut img = Image::new(
        Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        px,
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::RENDER_WORLD,
    );
    img.sampler = ImageSampler::linear();
    img
}

const CLOTH: (usize, usize) = (12, 6);

fn targets(
    mut commands: Commands,
    range: Res<Range>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut images: ResMut<Assets<Image>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    let white = [0.80, 0.80, 0.78, 1.0];
    let painted = materials.add(StandardMaterial {
        perceptual_roughness: 0.45,
        ..default()
    });
    for (i, t) in range.layout.targets.iter().enumerate() {
        let at = Vec3::new(t.green.r, 0.0, -t.green.d);
        let mut b = Build::default();
        for k in 0..6 {
            let (y0, y1) = (k as f32 * 0.42, (k + 1) as f32 * 0.42);
            let c = if k % 2 == 0 {
                white
            } else {
                [0.55, 0.03, 0.03, 1.0]
            };
            b.limb(Vec3::Y * y0, Vec3::Y * y1, 0.011, 0.011, 10, c);
        }
        // The hole: a dark disc with a white rim.
        b.limb(
            Vec3::Y * 0.004,
            Vec3::Y * 0.0045,
            0.058,
            0.0,
            24,
            [0.6, 0.6, 0.6, 1.0],
        );
        b.limb(
            Vec3::Y * 0.005,
            Vec3::Y * 0.0055,
            0.054,
            0.0,
            24,
            [0.004, 0.004, 0.004, 1.0],
        );
        commands.spawn((
            Mesh3d(meshes.add(b.mesh())),
            MeshMaterial3d(painted.clone()),
            Transform::from_translation(at),
        ));
        let hue = [5.0, 48.0, 215.0, 5.0, 48.0, 215.0][i];
        commands.spawn((
            Cloth,
            Mesh3d(meshes.add(cloth(0.0, 0.0))),
            MeshMaterial3d(materials.add(StandardMaterial {
                base_color: Color::hsl(hue, 0.85, 0.42),
                perceptual_roughness: 0.85,
                cull_mode: None,
                double_sided: true,
                diffuse_transmission: 0.3,
                ..default()
            })),
            Transform::from_translation(at + Vec3::Y * 2.5),
            NoFrustumCulling,
        ));

        // Distance boards on both sides.
        let (w, h) = (2.6, 1.3);
        let face = materials.add(StandardMaterial {
            base_color_texture: Some(images.add(label(
                &t.yards.to_string(),
                512,
                256,
                [245, 245, 240],
                [18, 60, 38],
            ))),
            perceptual_roughness: 0.6,
            ..default()
        });
        for side in [-1.0f32, 1.0] {
            let p = Vec3::new(side * 54.0, 0.0, -t.green.d);
            let turn = Transform::from_translation(p)
                .looking_at(Vec3::new(0.0, 0.0, 6.0), Vec3::Y)
                .rotation
                * Quat::from_rotation_y(PI);
            let mut b = Build::default();
            b.cuboid(
                Vec3::new(0.0, 1.5, -0.03),
                Vec3::new(w + 0.08, h + 0.08, 0.05),
                [0.5, 0.5, 0.48, 1.0],
            );
            for x in [-0.95, 0.95] {
                b.cuboid(
                    Vec3::new(x, 0.75, -0.07),
                    Vec3::new(0.09, 1.7, 0.06),
                    [0.16, 0.12, 0.08, 1.0],
                );
            }
            commands
                .spawn((
                    Mesh3d(meshes.add(b.mesh())),
                    MeshMaterial3d(painted.clone()),
                    Transform::from_translation(p).with_rotation(turn),
                ))
                .with_child((
                    Mesh3d(meshes.add(Rectangle::new(w, h))),
                    MeshMaterial3d(face.clone()),
                    Transform::from_xyz(0.0, 1.5, 0.0),
                ));
        }
    }
}

/// Flag 0.5 x 0.35 m: hangs in calm air and streams along +x in wind.
fn cloth(time: f32, wind_mps: f32) -> Mesh {
    let (nx, ny) = CLOTH;
    let lift = (wind_mps / 7.0).clamp(0.0, 1.0);
    let angle = (1.0 - lift) * 1.35;
    let at = |i: usize, j: usize| {
        let (u, v) = (i as f32 / nx as f32, j as f32 / ny as f32);
        let wave =
            u * (0.05 + 0.03 * lift) * (u * 8.0 - time * (2.0 + wind_mps * 1.6) + v * 1.2).sin();
        let fold = (1.0 - lift) * 0.05 * (u * 9.0 + v * 2.0).sin() * u;
        Vec3::new(
            0.5 * u * angle.cos(),
            -0.35 * v * (1.0 - 0.25 * (1.0 - lift) * u) - 0.5 * u * angle.sin(),
            wave + fold,
        )
    };
    let mut b = Build::default();
    for j in 0..=ny {
        for i in 0..=nx {
            let du = at((i + 1).min(nx), j) - at(i.saturating_sub(1), j);
            let dv = at(i, (j + 1).min(ny)) - at(i, j.saturating_sub(1));
            let n = dv.cross(du).normalize_or(Vec3::Z);
            b.vertex(at(i, j), n, [0.0; 2], [1.0; 4]);
        }
    }
    let w = nx as u32 + 1;
    for j in 0..ny as u32 {
        for i in 0..nx as u32 {
            let k = j * w + i;
            b.index.extend([k, k + w, k + 1, k + 1, k + w, k + w + 1]);
        }
    }
    b.mesh()
}

/// Wind velocity in world axes at a height, m/s.
pub fn wind_at(range: &Range, h: f64) -> Vec3 {
    let v = range.form.to_input().atmosphere.wind.velocity_at(h);
    Vec3::new(-v[1] as f32, v[2] as f32, -v[0] as f32)
}

fn wave_cloth(
    time: Res<Time>,
    range: Res<Range>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut flags: Query<(&Mesh3d, &mut Transform), With<Cloth>>,
) {
    let w = wind_at(&range, 2.4);
    for (mesh, mut t) in &mut flags {
        if w.length() > 0.05 {
            t.rotation = Quat::from_rotation_y((-w.z).atan2(w.x));
        }
        if let Some(m) = meshes.get_mut(&mesh.0) {
            *m = cloth(time.elapsed_secs() + t.translation.z, w.length());
        }
    }
}

fn update_wind(
    range: Res<Range>,
    sky: Res<Sky>,
    mut last: Local<Option<Vec3>>,
    mut grasses: ResMut<Assets<GrassMat>>,
    mut clouds: ResMut<Assets<Clouds>>,
) {
    let w = wind_at(&range, 0.5);
    if *last == Some(w) && !sky.is_changed() {
        return;
    }
    *last = Some(w);
    for (_, g) in grasses.iter_mut() {
        g.extension.wind.x = w.x;
        g.extension.wind.y = w.z;
    }
    let up = wind_at(&range, 100.0);
    for (_, c) in clouds.iter_mut() {
        c.drift.x = -up.x - 1.0;
        c.drift.y = -up.z;
    }
}

/// Dimpled ball, real size.
fn ball_mesh() -> Mesh {
    let mut mesh = Sphere::new(1.0).mesh().ico(79).expect("valid subdivision");
    // 332 dimples on a spiral with a slight equator seam.
    const N: usize = 332;
    let golden = PI * (3.0 - 5f32.sqrt());
    let centers: Vec<Vec3> = (0..N)
        .map(|i| {
            let y = 1.0 - (2 * i + 1) as f32 / N as f32;
            let r = (1.0 - y * y).sqrt();
            let a = golden * i as f32;
            Vec3::new(r * a.cos(), y, r * a.sin())
        })
        .collect();
    let size = 0.094f32;
    let depth = 0.010;
    let surface = |p: Vec3| {
        let c = centers.iter().map(|c| c.dot(p)).fold(-1.0, f32::max);
        let x = c.clamp(-1.0, 1.0).acos() / size;
        let bowl = if x < 1.0 { (1.0 - x * x) * depth } else { 0.0 };
        p * (1.0 - bowl)
    };
    let pos: Vec<Vec3> = match mesh.attribute(Mesh::ATTRIBUTE_POSITION) {
        Some(bevy::mesh::VertexAttributeValues::Float32x3(v)) => {
            v.iter().map(|p| Vec3::from_array(*p).normalize()).collect()
        }
        _ => Vec::new(),
    };
    let e = 0.006;
    let (mut p2, mut n2) = (Vec::new(), Vec::new());
    for p in pos {
        let (x, y) = p.any_orthonormal_pair();
        let dx = surface((p + x * e).normalize()) - surface((p - x * e).normalize());
        let dy = surface((p + y * e).normalize()) - surface((p - y * e).normalize());
        let n = dx.cross(dy).normalize();
        p2.push((surface(p) * BALL_RADIUS).to_array());
        n2.push((if n.dot(p) < 0.0 { -n } else { n }).to_array());
    }
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, p2);
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, n2);
    mesh
}

fn tee_line(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut images: ResMut<Assets<Image>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    let mat = materials.add(StandardMaterial {
        perceptual_roughness: 0.9,
        reflectance: 0.2,
        ..default()
    });
    let mut b = Build::default();
    // Paving with joints, 46 m wide, its top 3 cm below the mats.
    for i in -15..=15 {
        for j in 0..4 {
            let x = i as f32 * 1.5;
            let z = -0.55 + j as f32 * 1.5;
            let g = 0.23 + 0.05 * noise(i as f32 * 3.1, j as f32 * 5.7);
            b.cuboid(
                Vec3::new(x, -0.075, z),
                Vec3::new(1.488, 0.11, 1.488),
                [g, g * 0.97, g * 0.92, 1.0],
            );
        }
    }
    let mut turf = Build::default();
    let mut dice = Dice(77);
    for bay in -7..=7 {
        let x = bay as f32 * 3.0;
        // Hitting mat: rubber base and a turf top at ball level.
        b.cuboid(
            Vec3::new(x, -0.018, 0.0),
            Vec3::new(1.5, 0.026, 1.5),
            [0.012, 0.012, 0.013, 1.0],
        );
        turf.cuboid(
            Vec3::new(x, -0.004, 0.0),
            Vec3::new(1.44, 0.008, 1.44),
            [0.018, 0.048, 0.017, 1.0],
        );
        for side in [-0.52, 0.52] {
            turf.cuboid(
                Vec3::new(x + side, 0.0005, 0.0),
                Vec3::new(0.025, 0.001, 1.44),
                [0.62, 0.62, 0.60, 1.0],
            );
        }
        // Bay divider: two posts and a rail.
        let dx = x + 1.5;
        for z in [-0.9, 1.0] {
            b.limb(
                Vec3::new(dx, -0.03, z),
                Vec3::new(dx, 0.42, z),
                0.022,
                0.022,
                12,
                [0.05, 0.05, 0.055, 1.0],
            );
        }
        b.limb(
            Vec3::new(dx, 0.40, -0.9),
            Vec3::new(dx, 0.40, 1.0),
            0.016,
            0.016,
            12,
            [0.05, 0.05, 0.055, 1.0],
        );
        // Ball tray.
        let t = Vec3::new(x + 1.12, 0.0, 0.25);
        let wood = [0.17, 0.095, 0.045, 1.0];
        b.cuboid(t + Vec3::Y * -0.01, Vec3::new(0.36, 0.02, 0.5), wood);
        for (o, s) in [
            (Vec3::new(0.18, 0.03, 0.0), Vec3::new(0.02, 0.08, 0.5)),
            (Vec3::new(-0.18, 0.03, 0.0), Vec3::new(0.02, 0.08, 0.5)),
            (Vec3::new(0.0, 0.03, 0.25), Vec3::new(0.38, 0.08, 0.02)),
            (Vec3::new(0.0, 0.03, -0.25), Vec3::new(0.38, 0.08, 0.02)),
        ] {
            b.cuboid(t + o, s, wood);
        }
    }
    // Synthetic turf pile on the mat in use.
    for _ in 0..170_000 {
        let p = Vec3::new(dice.range(-0.72, 0.72), 0.0, dice.range(-0.72, 0.72));
        if p.length() < BALL_RADIUS * 0.8 || (p.x.abs() - 0.52).abs() < 0.014 {
            continue;
        }
        let a = dice.range(0.0, TAU);
        let side = Vec3::new(a.cos(), 0.0, a.sin()) * 0.00055;
        let tip = p + Vec3::new(
            dice.range(-0.005, 0.005),
            dice.range(0.006, 0.011),
            dice.range(-0.007, 0.002),
        );
        let v = dice.range(0.65, 1.35);
        let c = [0.040 * v, 0.098 * v, 0.036 * v, 1.0];
        let n = (Vec3::Y + side * 500.0).normalize();
        let i = turf.vertex(p - side, n, [0.0; 2], c.map(|x| x * 0.5));
        turf.vertex(p + side, n, [0.0; 2], c.map(|x| x * 0.5));
        turf.vertex(tip, n, [0.0; 2], c);
        turf.index.extend([i, i + 1, i + 2]);
    }
    let soft = materials.add(StandardMaterial {
        perceptual_roughness: 0.85,
        reflectance: 0.2,
        cull_mode: None,
        ..default()
    });
    commands.spawn((
        Mesh3d(meshes.add(b.mesh())),
        MeshMaterial3d(mat.clone()),
        Transform::default(),
    ));
    commands.spawn((
        Mesh3d(meshes.add(turf.mesh())),
        MeshMaterial3d(soft),
        Transform::default(),
    ));

    // Bay numbers on the paving behind the mats.
    for bay in -7..=7 {
        let face = images.add(label(
            &(bay + 8).to_string(),
            128,
            128,
            [235, 235, 230],
            [40, 44, 46],
        ));
        commands.spawn((
            Mesh3d(meshes.add(Rectangle::new(0.3, 0.3))),
            MeshMaterial3d(materials.add(StandardMaterial {
                base_color_texture: Some(face),
                perceptual_roughness: 0.8,
                ..default()
            })),
            Transform::from_xyz(bay as f32 * 3.0, -0.018, 1.25)
                .with_rotation(Quat::from_rotation_x(-PI / 2.0)),
            NotShadowCaster,
        ));
    }

    let ball = meshes.add(ball_mesh());
    let cover = materials.add(StandardMaterial {
        base_color: Color::linear_rgb(0.80, 0.80, 0.78),
        perceptual_roughness: 0.28,
        clearcoat: 0.6,
        clearcoat_perceptual_roughness: 0.12,
        cull_mode: Some(Face::Back),
        ..default()
    });
    commands
        .spawn((
            Ball,
            Mesh3d(ball.clone()),
            MeshMaterial3d(cover.clone()),
            Transform::from_xyz(0.0, BALL_RADIUS, 0.0),
        ))
        .with_children(|p| {
            // An alignment line, so that the spin can be seen in slow motion.
            p.spawn((
                Mesh3d(meshes.add(stripe())),
                MeshMaterial3d(materials.add(StandardMaterial {
                    base_color: Color::linear_rgb(0.02, 0.05, 0.30),
                    perceptual_roughness: 0.4,
                    ..default()
                })),
                Transform::default(),
            ));
        });
    // Balls waiting in the trays near the camera.
    for bay in -2..=2 {
        for k in 0..28 {
            let (i, j) = (k % 7, k / 7);
            let p = Vec3::new(
                bay as f32 * 3.0 + 1.12 - 0.14 + j as f32 * 0.046 * 2.0 + 0.012 * (i % 2) as f32,
                BALL_RADIUS,
                0.25 - 0.2 + i as f32 * 0.0668,
            );
            commands.spawn((
                Mesh3d(ball.clone()),
                MeshMaterial3d(cover.clone()),
                Transform::from_translation(p).with_rotation(Quat::from_euler(
                    EulerRot::XYZ,
                    k as f32,
                    bay as f32 + k as f32 * 2.0,
                    0.3,
                )),
                VisibilityRange::abrupt(0.0, 25.0),
            ));
        }
    }
}

/// Thin band around a third of the ball.
fn stripe() -> Mesh {
    let mut b = Build::default();
    const N: usize = 64;
    for i in 0..=N {
        let a = (i as f32 / N as f32 - 0.5) * 2.2;
        for s in [-1.0f32, 1.0] {
            let p = Vec3::new(s * 0.045, a.cos(), a.sin()).normalize();
            b.vertex(p * BALL_RADIUS * 1.0015, p, [0.0; 2], [1.0; 4]);
        }
    }
    for i in 0..N as u32 {
        let k = 2 * i;
        b.index.extend([k, k + 2, k + 1, k + 1, k + 2, k + 3]);
    }
    b.mesh()
}

fn sky(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut clouds: ResMut<Assets<Clouds>>,
) {
    commands.spawn((
        Sun,
        DirectionalLight {
            shadows_enabled: true,
            // Sunlight above the atmosphere; the atmosphere dims and colours it.
            illuminance: lux::RAW_SUNLIGHT,
            shadow_depth_bias: 0.06,
            shadow_normal_bias: 2.4,
            ..default()
        },
        Transform::default(),
        CascadeShadowConfigBuilder {
            num_cascades: 4,
            minimum_distance: 0.05,
            first_cascade_far_bound: 7.0,
            maximum_distance: 320.0,
            overlap_proportion: 0.15,
        }
        .build(),
    ));
    commands.spawn((
        CloudDome,
        Mesh3d(meshes.add(Sphere::new(6000.0).mesh().uv(48, 24))),
        MeshMaterial3d(clouds.add(Clouds {
            sun: Vec4::ZERO,
            drift: Vec4::ZERO,
        })),
        Transform::default(),
        NoFrustumCulling,
        NotShadowCaster,
        NotShadowReceiver,
    ));
}

/// Direction to the sun for a local hour: mid-latitude early summer, range facing north.
pub fn sun_direction(hour: f32) -> Vec3 {
    let (lat, decl) = (38f32.to_radians(), 20f32.to_radians());
    let h = (hour - 12.0) * 15f32.to_radians();
    let up = lat.sin() * decl.sin() + lat.cos() * decl.cos() * h.cos();
    let north = lat.cos() * decl.sin() - lat.sin() * decl.cos() * h.cos();
    let east = -decl.cos() * h.sin();
    Vec3::new(east, up, -north).normalize()
}

fn move_sun(
    sky: Res<Sky>,
    mut sun: Single<&mut Transform, With<Sun>>,
    mut clouds: ResMut<Assets<Clouds>>,
) {
    if !sky.is_changed() {
        return;
    }
    let s = sun_direction(sky.hour);
    sun.look_to(-s, Vec3::Y);
    for (_, c) in clouds.iter_mut() {
        c.sun = s.extend(sky.clouds);
        c.drift.w = ((s.y + 0.08) * 4.0).clamp(0.02, 1.0);
    }
}
