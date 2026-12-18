//! Dimple map: where on the visible ball surface is there a dimple centre?
//!
//! A dimple has no colour; it is visible only through shading, and the shading changes as the
//! ball turns under a fixed light (the bright side of a dimple flips when it crosses the
//! middle of the ball). Comparing raw brightness between frames is therefore unreliable.
//! Instead every surface spot is compared with what a dimple *at that spot* would look like
//! under the known light. The match value peaks on the dimple centre wherever it sits, so
//! maps from different frames and different cameras can be compared directly.

use golf_trajectory::vec3::{add, dot, norm, normalize, scale, sub, V3};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::rot::basis;
use crate::{Camera, Gray};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DimpleModel {
    /// Dimple radius, m.
    pub radius_m: f64,
    /// Surface slope at the dimple rim, rad.
    pub rim_slope: f64,
    /// Use the surface up to this angle from the line of sight, deg.
    pub cap_deg: f64,
    /// Contrast (fraction of local brightness) below which a spot is treated as noise.
    pub noise_contrast: f64,
    /// Grey level from which a pixel counts as saturated.
    pub saturation: f64,
}

impl Default for DimpleModel {
    fn default() -> Self {
        Self {
            radius_m: 0.0019,
            rim_slope: 0.2,
            cap_deg: 64.0,
            noise_contrast: 0.015,
            saturation: 252.0,
        }
    }
}

/// Grid spacing of the map, in Lambert units (about 1 degree).
const CELL: f32 = 0.0175;

/// Dimple map on a Lambert equal-area grid around the line of sight.
#[derive(Debug, Clone)]
pub struct DimpleMap {
    /// Map axes in world coordinates; `axes[2]` points from the ball to the camera.
    pub axes: [[f32; 3]; 3],
    half: usize,
    n: usize,
    /// `(value, weight)`; weight 0 means not usable.
    cells: Vec<[f32; 2]>,
    /// Usable cells on every second grid line as `(world direction, value, weight)`.
    pub points: Vec<([f32; 3], f32, f32)>,
}

impl DimpleMap {
    /// Value and weight at a world direction from the ball centre.
    #[inline]
    pub fn lookup(&self, d: [f32; 3]) -> Option<(f32, f32)> {
        let a = &self.axes;
        let z = a[2][0] * d[0] + a[2][1] * d[1] + a[2][2] * d[2];
        if z < 0.2 {
            return None;
        }
        let x = a[0][0] * d[0] + a[0][1] * d[1] + a[0][2] * d[2];
        let y = a[1][0] * d[0] + a[1][1] * d[1] + a[1][2] * d[2];
        let k = (2.0 / (1.0 + z)).sqrt() / CELL;
        let (u, v) = (x * k + self.half as f32, y * k + self.half as f32);
        let max = (self.n - 1) as f32;
        if !(u >= 0.0 && v >= 0.0 && u < max && v < max) {
            return None;
        }
        let (iu, iv) = (u as usize, v as usize);
        let (fu, fv) = (u - iu as f32, v - iv as f32);
        let i = iv * self.n + iu;
        let (p, q) = (
            &self.cells[i..i + 2],
            &self.cells[i + self.n..i + self.n + 2],
        );
        let w = [
            (1.0 - fu) * (1.0 - fv),
            fu * (1.0 - fv),
            (1.0 - fu) * fv,
            fu * fv,
        ];
        let weight = p[0][1].min(p[1][1]).min(q[0][1]).min(q[1][1]);
        if weight <= 0.0 {
            return None;
        }
        let value = p[0][0] * w[0] + p[1][0] * w[1] + q[0][0] * w[2] + q[1][0] * w[3];
        Some((value, weight))
    }

    /// Share of the cap that gave usable values.
    pub fn usable(&self) -> f64 {
        let cap = self.cells.iter().filter(|c| !c[0].is_nan()).count();
        let ok = self.cells.iter().filter(|c| c[1] > 0.0).count();
        ok as f64 / cap.max(1) as f64
    }

    /// RMS map value: about 0.1 for noise, well above 0.3 for crisp dimples.
    pub fn strength(&self) -> f64 {
        let (mut s, mut w) = (0.0, 0.0);
        for p in &self.points {
            s += f64::from(p.1 * p.1 * p.2);
            w += f64::from(p.2);
        }
        (s / w.max(1e-9)).sqrt()
    }

    /// Picture of the map for inspection, 4 px per cell.
    pub fn to_image(&self) -> Gray {
        let z = 4;
        let mut g = Gray::new(self.n * z, self.n * z);
        for y in 0..g.h {
            for x in 0..g.w {
                // Flip so that the picture has the same handedness as the camera image.
                let c = self.cells[(self.n - 1 - y / z) * self.n + x / z];
                if c[1] > 0.0 {
                    g.data[y * g.w + x] = 128.0 + 127.0 * c[0];
                }
            }
        }
        g
    }
}

/// Template sample offsets in dimple radii: `(x, y, rho)`.
fn pattern() -> Vec<(f64, f64, f64)> {
    let mut p = vec![(0.0, 0.0, 0.0)];
    for (rho, n) in [(0.3, 6), (0.6, 10), (0.85, 14), (1.1, 16), (1.35, 18)] {
        for k in 0..n {
            let (s, c) = (k as f64 / n as f64 * std::f64::consts::TAU).sin_cos();
            p.push((rho * c, rho * s, rho));
        }
    }
    p
}

/// Build the dimple map of one ball image. `lights` are world positions of light sources of
/// equal strength.
pub fn dimple_map(
    cam: &Camera,
    img: &Gray,
    center: V3,
    ball_radius: f64,
    lights: &[V3],
    model: &DimpleModel,
) -> DimpleMap {
    let z = normalize(sub(cam.position, center));
    let (x, y) = basis(z);
    let cap_cos = model.cap_deg.to_radians().cos();
    let cap_r = (2.0 * (1.0 - cap_cos)).sqrt();
    let half = (cap_r / f64::from(CELL)).ceil() as usize + 1;
    let n = 2 * half + 1;
    let pattern = pattern();
    let reach = model.radius_m / ball_radius;

    let world = |l: V3| add(add(scale(x, l[0]), scale(y, l[1])), scale(z, l[2]));
    // Brightness of a matte surface patch at `p` with normal `m`.
    let shade = |p: V3, m: V3| {
        lights
            .iter()
            .map(|&l| {
                let to = sub(l, p);
                let d = norm(to);
                (dot(m, to) / d).max(0.0) / (d * d)
            })
            .sum::<f64>()
    };

    let cell = |i: usize| -> [f32; 2] {
        let u = (i % n) as f64 - half as f64;
        let v = (i / n) as f64 - half as f64;
        let (u, v) = (u * f64::from(CELL), v * f64::from(CELL));
        let r2 = u * u + v * v;
        if r2 > cap_r * cap_r {
            return [f32::NAN, 0.0];
        }
        let k = (1.0 - r2 / 4.0).sqrt();
        let c = world([u * k, v * k, 1.0 - r2 / 2.0]);
        let (tx, ty) = basis(c);
        let mut data = [0.0; 80];
        let mut model_v = [0.0; 80];
        let mut saturated = 0;
        for (s, &(px, py, rho)) in pattern.iter().enumerate() {
            let dir = add(scale(tx, px), scale(ty, py));
            let q = normalize(add(c, scale(dir, reach)));
            let p = add(center, scale(q, ball_radius));
            let Some(value) = cam.project(p).and_then(|(a, b)| img.sample(a, b)) else {
                return [0.0, 0.0];
            };
            let smooth = shade(p, q);
            if smooth <= 0.0 {
                return [0.0, 0.0];
            }
            if value >= model.saturation {
                saturated += 1;
            }
            data[s] = value / smooth;
            // A bowl's wall leans towards its centre, more so near the rim.
            model_v[s] = if rho > 0.0 && rho < 1.0 {
                let lean = scale(dir, -model.rim_slope);
                shade(p, normalize(add(q, lean))) / smooth
            } else {
                1.0
            };
        }
        let m = pattern.len();
        if saturated * 4 > m {
            return [0.0, 0.0];
        }
        let mean = |a: &[f64]| a.iter().sum::<f64>() / a.len() as f64;
        let (dm, tm) = (mean(&data[..m]), mean(&model_v[..m]));
        if dm <= 0.0 {
            return [0.0, 0.0];
        }
        let (mut dt, mut dd, mut tt) = (0.0, 0.0, 0.0);
        for (d, t) in data[..m].iter().zip(&model_v[..m]) {
            let (d, t) = (d / dm - 1.0, t - tm);
            dt += d * t;
            dd += d * d;
            tt += t * t;
        }
        let floor = model.noise_contrast * (m as f64).sqrt();
        let value = dt / (tt.sqrt() * (dd + floor * floor).sqrt()).max(1e-12);
        // Foreshortened surface carries fewer pixels.
        [value as f32, dot(c, z) as f32]
    };
    let mut cells: Vec<[f32; 2]> = (0..n * n).into_par_iter().map(cell).collect();

    // Remove the weighted mean so that correlation scores need no mean correction.
    let (mut s, mut w) = (0.0, 0.0);
    for c in cells.iter().filter(|c| c[1] > 0.0) {
        s += c[0] * c[1];
        w += c[1];
    }
    let mean = if w > 0.0 { s / w } else { 0.0 };
    let mut points = Vec::new();
    for (i, c) in cells.iter_mut().enumerate() {
        if c[1] <= 0.0 {
            continue;
        }
        c[0] -= mean;
        if (i % n).is_multiple_of(2) && (i / n).is_multiple_of(2) {
            let u = ((i % n) as f64 - half as f64) * f64::from(CELL);
            let v = ((i / n) as f64 - half as f64) * f64::from(CELL);
            let r2 = u * u + v * v;
            let k = (1.0 - r2 / 4.0).sqrt();
            let d = world([u * k, v * k, 1.0 - r2 / 2.0]);
            points.push((d.map(|a| a as f32), c[0], c[1]));
        }
    }
    DimpleMap {
        axes: [x, y, z].map(|a| a.map(|b| b as f32)),
        half,
        n,
        cells,
        points,
    }
}
