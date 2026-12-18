//! Where things are on the range. The physics, the pictures and the surface map all read this.
//!
//! Ground coordinates: `d` metres downrange of the ball, `r` metres to the right.

use golf_trajectory::course::Surface;
use golf_trajectory::units::YARD;

pub struct Ellipse {
    pub d: f32,
    pub r: f32,
    pub half_d: f32,
    pub half_r: f32,
    pub phase: f32,
}

impl Ellipse {
    /// Approximate signed distance to the wavy edge, m, positive inside.
    pub fn inside(&self, d: f32, r: f32) -> f32 {
        let (u, v) = ((d - self.d) / self.half_d, (r - self.r) / self.half_r);
        let q = (u * u + v * v).sqrt();
        let a = v.atan2(u);
        let wave =
            1.0 + 0.07 * (2.0 * a + self.phase).sin() + 0.05 * (3.0 * a + 2.3 * self.phase).sin();
        (wave - q) * self.half_d.min(self.half_r)
    }
}

pub struct Target {
    pub yards: u32,
    pub green: Ellipse,
}

/// `(yards, lateral m, half length m, half width m)`.
const TARGETS: [(u32, f32, f32, f32); 6] = [
    (50, -9.0, 6.0, 7.0),
    (100, 13.0, 8.0, 9.0),
    (150, -15.0, 9.0, 11.0),
    (200, 12.0, 10.0, 12.0),
    (250, -10.0, 11.0, 13.0),
    (300, 8.0, 12.0, 15.0),
];

/// Sand as `(target index, forward offset, right offset, half length, half width)`.
const SAND: [(usize, f32, f32, f32, f32); 8] = [
    (1, -9.5, 9.0, 2.6, 4.2),
    (1, 3.0, -13.0, 4.0, 2.4),
    (2, -11.5, -6.0, 2.8, 5.0),
    (2, 1.0, 15.0, 4.6, 2.8),
    (3, -12.5, 7.0, 3.0, 5.5),
    (3, 4.0, -16.5, 5.0, 3.0),
    (4, -13.5, -9.0, 3.2, 5.5),
    (5, -15.0, 12.0, 3.4, 6.0),
];

pub struct Layout {
    pub targets: Vec<Target>,
    pub bunkers: Vec<Ellipse>,
}

impl Default for Layout {
    fn default() -> Self {
        let targets: Vec<Target> = TARGETS
            .iter()
            .enumerate()
            .map(|(i, &(yards, r, half_d, half_r))| Target {
                yards,
                green: Ellipse {
                    d: yards as f32 * YARD as f32,
                    r,
                    half_d,
                    half_r,
                    phase: i as f32 * 1.7,
                },
            })
            .collect();
        let bunkers = SAND
            .iter()
            .enumerate()
            .map(|(i, &(t, fwd, right, half_d, half_r))| Ellipse {
                d: targets[t].green.d + fwd,
                r: targets[t].green.r + right,
                half_d,
                half_r,
                phase: 0.6 + i as f32 * 2.1,
            })
            .collect();
        Self { targets, bunkers }
    }
}

/// Everything within this of the centre line and up to `FLAT_END` is level, as the physics
/// assumes.
pub const FLAT_HALF_WIDTH: f32 = 72.0;
pub const FLAT_END: f32 = 335.0;

impl Layout {
    /// Signed distances `[green, sand, fairway]`, m, positive inside.
    pub fn distances(&self, d: f32, r: f32) -> [f32; 3] {
        let max = |it: &mut dyn Iterator<Item = f32>| it.fold(-99.0f32, f32::max);
        let green = max(&mut self.targets.iter().map(|t| t.green.inside(d, r)));
        let sand = max(&mut self.bunkers.iter().map(|b| b.inside(d, r)));
        let half = 44.0 + 4.0 * (d * 0.031).sin() + 2.5 * (d * 0.071 + 1.0).sin();
        let fairway = (half - r.abs()).min(322.0 - d).min(d - 5.0);
        [green, sand, fairway]
    }

    pub fn surface_at(&self, d: f32, r: f32) -> Surface {
        let [green, sand, fairway] = self.distances(d, r);
        if sand > 0.0 {
            Surface::Bunker
        } else if green > 0.0 {
            Surface::Green
        } else if fairway > 0.0 {
            Surface::Fairway
        } else {
            Surface::LightRough
        }
    }
}

/// Smooth value noise in 0..1.
pub fn noise(x: f32, y: f32) -> f32 {
    let hash = |ix: i32, iy: i32| {
        let mut h = (ix as u32).wrapping_mul(0x9E37_79B1) ^ (iy as u32).wrapping_mul(0x85EB_CA77);
        h = (h ^ (h >> 15)).wrapping_mul(0xC2B2_AE3D);
        h = (h ^ (h >> 13)).wrapping_mul(0x27D4_EB2F);
        ((h ^ (h >> 16)) & 0xFF_FFFF) as f32 / 16_777_215.0
    };
    let (x0, y0) = (x.floor(), y.floor());
    let s = |t: f32| t * t * (3.0 - 2.0 * t);
    let (u, v) = (s(x - x0), s(y - y0));
    let (i, j) = (x0 as i32, y0 as i32);
    let a = hash(i, j) * (1.0 - u) + hash(i + 1, j) * u;
    let b = hash(i, j + 1) * (1.0 - u) + hash(i + 1, j + 1) * u;
    a * (1.0 - v) + b * v
}

pub fn fbm(x: f32, y: f32, octaves: u32) -> f32 {
    let (mut sum, mut amp, mut f, mut total) = (0.0, 1.0, 1.0, 0.0);
    for k in 0..octaves {
        sum += amp * noise(x * f + k as f32 * 17.3, y * f - k as f32 * 9.1);
        total += amp;
        amp *= 0.5;
        f *= 2.03;
    }
    sum / total
}

/// Ground height, m. Zero on the range itself, hills around it.
pub fn height(d: f32, r: f32) -> f32 {
    let side = (r.abs() - FLAT_HALF_WIDTH).max(0.0);
    let ahead = (d - FLAT_END).max(0.0);
    let behind = (-30.0 - d).max(0.0);
    let away = (side * side + ahead * ahead + behind * behind).sqrt();
    if away <= 0.0 {
        return 0.0;
    }
    let near = 1.0 - (-away / 45.0).exp();
    let far = ((away - 120.0) / 900.0).clamp(0.0, 1.0);
    let banks = near * (1.5 + 7.0 * fbm(d * 0.011 + 3.0, r * 0.011, 4));
    let hills =
        far * far * (3.0 - 2.0 * far) * 260.0 * fbm(d * 0.0011, r * 0.0011 + 5.0, 6).powi(2);
    banks + hills * if behind > 0.0 { 0.35 } else { 1.0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn targets_are_greens_at_their_distance() {
        let l = Layout::default();
        for t in &l.targets {
            assert_eq!(l.surface_at(t.green.d, t.green.r), Surface::Green);
            assert!((t.green.d - t.yards as f32 * 0.9144).abs() < 0.01);
        }
        for b in &l.bunkers {
            assert_eq!(l.surface_at(b.d, b.r), Surface::Bunker);
        }
        assert_eq!(l.surface_at(120.0, 0.0), Surface::Fairway);
        assert_eq!(l.surface_at(120.0, 65.0), Surface::LightRough);
    }

    #[test]
    fn range_is_level_where_balls_land() {
        for d in [0.0, 100.0, 330.0] {
            for r in [-70.0, 0.0, 70.0] {
                assert_eq!(height(d, r), 0.0);
            }
        }
        assert!(height(900.0, 300.0) > 5.0);
    }
}
