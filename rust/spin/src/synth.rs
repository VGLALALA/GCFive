//! Ray-traced dimpled balls with known spin, for tests and accuracy checks.
//!
//! Deliberately richer than the model in [`crate::feature`]: several LEDs on a ring instead of
//! one point light, gloss, mixed dimple sizes, motion blur, defocus and sensor noise.

use golf_trajectory::vec3::{add, dot, norm, normalize, scale, sub, V3};
use rayon::prelude::*;

use crate::rot::{basis, exp, mul, mul_v, tmul_v, M3};
use crate::{Camera, Frame, Gray, BALL_RADIUS_M};

/// Small deterministic random generator (SplitMix64).
pub struct Rng(pub u64);

impl Rng {
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    pub fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    pub fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.uniform()
    }
    pub fn normal(&mut self) -> f64 {
        let r = (-2.0 * (1.0 - self.uniform()).ln()).sqrt();
        r * (std::f64::consts::TAU * self.uniform()).cos()
    }
    pub fn rotation(&mut self) -> M3 {
        let axis = normalize([self.normal(), self.normal(), self.normal()]);
        // Composing two turns is close enough to uniform for test variety.
        mul(
            &exp(scale(axis, self.range(0.0, 3.1))),
            &exp([self.range(0.0, 6.2), 0.0, 0.0]),
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Layout {
    /// 362 equal dimples with perfect icosahedral symmetry: the hardest case for aliases.
    Icosahedral,
    /// The same layout with about 1 degree of scatter and mixed sizes.
    Irregular,
    /// 336 dimples on a spiral.
    Spiral,
}

pub struct BallModel {
    /// Centre direction, cosine of the angular radius, angular radius.
    dimples: Vec<(V3, f64, f64)>,
    rim_slope: f64,
}

impl BallModel {
    pub fn new(layout: Layout, rng: &mut Rng) -> Self {
        let centers = match layout {
            Layout::Spiral => spiral(336),
            _ => geodesic(6),
        };
        let mixed = layout != Layout::Icosahedral;
        let dimples = centers
            .into_iter()
            .map(|c| {
                let (c, r_mm) = if mixed {
                    let j = scale([rng.normal(), rng.normal(), rng.normal()], 0.014);
                    (normalize(add(c, j)), rng.range(1.6, 2.05))
                } else {
                    (c, 1.85)
                };
                let a = r_mm * 1e-3 / BALL_RADIUS_M;
                (c, a.cos(), a)
            })
            .collect();
        Self {
            dimples,
            rim_slope: rng.range(0.16, 0.26),
        }
    }

    /// Surface normal of the dimpled ball in body axes at the smooth direction `d`.
    fn normal(&self, d: V3) -> V3 {
        let mut best: Option<(f64, &(V3, f64, f64))> = None;
        for p in &self.dimples {
            let c = dot(d, p.0);
            if c > p.1 && best.is_none_or(|b| c > b.0) {
                best = Some((c, p));
            }
        }
        let Some((c, p)) = best else { return d };
        let rho = c.clamp(-1.0, 1.0).acos() / p.2;
        // Bowl with a slightly rounded rim.
        let slope = self.rim_slope * rho * ((1.0 - rho) / 0.08).min(1.0);
        let inward = normalize(sub(p.0, scale(d, c)));
        normalize(add(d, scale(inward, slope)))
    }
}

fn spiral(n: usize) -> Vec<V3> {
    let golden = std::f64::consts::PI * (3.0 - 5f64.sqrt());
    (0..n)
        .map(|i| {
            let z = 1.0 - (2 * i + 1) as f64 / n as f64;
            let r = (1.0 - z * z).sqrt();
            let a = golden * i as f64;
            [r * a.cos(), r * a.sin(), z]
        })
        .collect()
}

/// Vertices of an icosahedron with every edge split into `n`: `10 n^2 + 2` points.
fn geodesic(n: usize) -> Vec<V3> {
    let g = (1.0 + 5f64.sqrt()) / 2.0;
    let mut v: Vec<V3> = Vec::new();
    for a in [-1.0, 1.0] {
        for b in [-g, g] {
            v.extend([[0.0, a, b], [a, b, 0.0], [b, 0.0, a]]);
        }
    }
    let mut out: Vec<V3> = Vec::new();
    for i in 0..12 {
        for j in i + 1..12 {
            for k in j + 1..12 {
                let edge = |a: usize, b: usize| (norm(sub(v[a], v[b])) - 2.0).abs() < 1e-9;
                if !(edge(i, j) && edge(j, k) && edge(i, k)) {
                    continue;
                }
                for a in 0..=n {
                    for b in 0..=n - a {
                        let w = [a, b, n - a - b].map(|x| x as f64);
                        let p = add(add(scale(v[i], w[0]), scale(v[j], w[1])), scale(v[k], w[2]));
                        let p = normalize(p);
                        if !out.iter().any(|q| norm(sub(*q, p)) < 1e-6) {
                            out.push(p);
                        }
                    }
                }
            }
        }
    }
    out
}

#[derive(Debug, Clone)]
pub struct Shot {
    pub start: V3,
    pub velocity: V3,
    /// rad/s in world axes.
    pub omega: V3,
    /// Ball orientation at `t = 0` (body to world).
    pub orientation: M3,
}

#[derive(Debug, Clone)]
pub struct Optics {
    pub width: usize,
    pub height: usize,
    pub exposure_s: f64,
    /// Gaussian blur of lens and focus, px.
    pub blur_px: f64,
    /// Brightest matte grey level.
    pub peak: f64,
    /// Strength of the gloss highlight relative to the matte peak.
    pub gloss: f64,
    /// Read noise in grey levels; shot noise is added on top.
    pub noise: f64,
    /// Electrons per grey level, sets the shot noise.
    pub electrons: f64,
    pub ring_radius_m: f64,
}

impl Default for Optics {
    fn default() -> Self {
        Self {
            width: 640,
            height: 320,
            exposure_s: 5e-6,
            blur_px: 0.7,
            peak: 170.0,
            gloss: 0.35,
            noise: 1.5,
            electrons: 40.0,
            ring_radius_m: 0.05,
        }
    }
}

/// Render one exposure centred on `time_s`.
pub fn render(
    ball: &BallModel,
    shot: &Shot,
    cam: &Camera,
    time_s: f64,
    optics: &Optics,
    rng: &mut Rng,
) -> Gray {
    const SUB: usize = 3;
    const STEPS: usize = 5;
    let (w, h) = (optics.width, optics.height);
    let fwd = cam.rotation[2];
    let (lx, ly) = basis(fwd);
    let leds: Vec<V3> = (0..6)
        .map(|k| {
            let (s, c) = (k as f64 / 6.0 * std::f64::consts::TAU).sin_cos();
            let r = optics.ring_radius_m;
            add(cam.position, add(scale(lx, r * c), scale(ly, r * s)))
        })
        .collect();
    let poses: Vec<(V3, M3)> = (0..STEPS)
        .map(|k| {
            let t = time_s + ((k as f64 + 0.5) / STEPS as f64 - 0.5) * optics.exposure_s;
            (
                add(shot.start, scale(shot.velocity, t)),
                mul(&exp(scale(shot.omega, t)), &shot.orientation),
            )
        })
        .collect();
    let light_at = |center: V3, pose: &M3, dir: V3| -> f64 {
        let oc = sub(cam.position, center);
        let b = dot(oc, dir);
        let disc = b * b - (dot(oc, oc) - BALL_RADIUS_M * BALL_RADIUS_M);
        if disc <= 0.0 {
            return 0.0;
        }
        let p = add(cam.position, scale(dir, -b - disc.sqrt()));
        let smooth = scale(sub(p, center), 1.0 / BALL_RADIUS_M);
        let n = mul_v(pose, ball.normal(tmul_v(pose, smooth)));
        let reference = norm(oc) - BALL_RADIUS_M;
        leds.iter()
            .map(|&l| {
                let to = sub(l, p);
                let d = norm(to);
                let l = scale(to, 1.0 / d);
                let half = normalize(sub(l, dir));
                let matte = dot(n, l).max(0.0);
                let gloss = optics.gloss * dot(n, half).max(0.0).powi(120);
                (matte + gloss) * (reference / d).powi(2) / leds.len() as f64
            })
            .sum()
    };
    let mut img = Gray::new(w, h);
    img.data.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for (x, out) in row.iter_mut().enumerate() {
            let near = poses.iter().any(|(c, _)| {
                cam.project(*c).is_some_and(|(cx, cy)| {
                    let r = cam.fx * BALL_RADIUS_M / norm(sub(*c, cam.position)) + 4.0;
                    (cx - x as f64).hypot(cy - y as f64) < r
                })
            });
            if !near {
                continue;
            }
            let mut sum = 0.0;
            for s in 0..SUB * SUB {
                let o = |i: usize| (i as f64 + 0.5) / SUB as f64 - 0.5;
                let dir = cam.ray(x as f64 + o(s % SUB), y as f64 + o(s / SUB));
                sum += poses.iter().map(|(c, m)| light_at(*c, m, dir)).sum::<f64>();
            }
            *out = (optics.peak * sum / (SUB * SUB * STEPS) as f64) as f32;
        }
    });
    let mut img = blur(&img, optics.blur_px);
    const BACKGROUND: f64 = 8.0;
    for v in &mut img.data {
        let level = f64::from(*v) + BACKGROUND;
        let sd = (level / optics.electrons + optics.noise * optics.noise).sqrt();
        *v = (level + sd * rng.normal()).round().clamp(0.0, 255.0) as f32;
    }
    img
}

fn blur(img: &Gray, sigma: f64) -> Gray {
    if sigma <= 0.0 {
        return img.clone();
    }
    let r = (3.0 * sigma).ceil() as isize;
    let k: Vec<f32> = (-r..=r)
        .map(|i| (-0.5 * (i as f64 / sigma).powi(2)).exp() as f32)
        .collect();
    let total: f32 = k.iter().sum();
    let pass = |src: &Gray, dx: isize, dy: isize| {
        let mut out = Gray::new(src.w, src.h);
        for y in 0..src.h as isize {
            for x in 0..src.w as isize {
                let mut s = 0.0;
                for (i, w) in (-r..=r).zip(&k) {
                    let sx = (x + i * dx).clamp(0, src.w as isize - 1) as usize;
                    let sy = (y + i * dy).clamp(0, src.h as isize - 1) as usize;
                    s += w * src.at(sx, sy);
                }
                out.data[y as usize * src.w + x as usize] = s / total;
            }
        }
        out
    };
    pass(&pass(img, 1, 0), 0, 1)
}

/// Whether the whole ball is inside the image at time `t`.
pub fn in_view(shot: &Shot, cam: &Camera, t: f64, optics: &Optics) -> bool {
    let c = add(shot.start, scale(shot.velocity, t));
    let r = cam.fx * BALL_RADIUS_M / norm(sub(c, cam.position)) + 8.0;
    cam.project(c).is_some_and(|(x, y)| {
        x > r && y > r && x < optics.width as f64 - r && y < optics.height as f64 - r
    })
}

/// All frames, at `fps` from `t = 0`, in which a camera sees the whole ball (at most
/// `max_frames` per camera).
pub fn film(
    ball: &BallModel,
    shot: &Shot,
    cameras: &[Camera],
    fps: f64,
    max_frames: usize,
    optics: &Optics,
    rng: &mut Rng,
) -> Vec<Frame> {
    let mut frames = Vec::new();
    for (camera, cam) in cameras.iter().enumerate() {
        let times = (0..40).map(|k| k as f64 / fps);
        for t in times
            .filter(|&t| in_view(shot, cam, t, optics))
            .take(max_frames)
        {
            frames.push(Frame {
                camera,
                time_s: t,
                image: render(ball, shot, cam, t, optics, rng),
                seed: None,
                center: None,
            });
        }
    }
    frames
}
