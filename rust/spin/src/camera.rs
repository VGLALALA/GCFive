//! Pinhole camera. Images must already be free of lens distortion.

use golf_trajectory::vec3::{cross, normalize, scale, sub, V3};
use serde::{Deserialize, Serialize};

use crate::rot::{is_rotation, mul_v, tmul_v, M3};
use crate::SpinError;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Camera {
    /// Focal length, px.
    pub fx: f64,
    pub fy: f64,
    /// Principal point, px (pixel centres at integers). With a ROI, relative to the ROI.
    pub cx: f64,
    pub cy: f64,
    /// Position in the world, m.
    pub position: V3,
    /// World to camera rotation; rows are image right, image down, forward.
    pub rotation: M3,
}

impl Camera {
    /// Camera at `position` aimed at `target`, image up as close to world up as possible.
    pub fn look_at(f: f64, cx: f64, cy: f64, position: V3, target: V3) -> Self {
        let fwd = normalize(sub(target, position));
        let right = normalize(cross(fwd, [0.0, 0.0, 1.0]));
        let down = cross(fwd, right);
        Self {
            fx: f,
            fy: f,
            cx,
            cy,
            position,
            rotation: [right, down, fwd],
        }
    }

    pub fn validate(&self) -> Result<(), SpinError> {
        let finite = [self.fx, self.fy, self.cx, self.cy]
            .iter()
            .chain(&self.position)
            .all(|v| v.is_finite());
        if !finite || self.fx <= 0.0 || self.fy <= 0.0 {
            return Err(SpinError::Input(
                "camera numbers must be finite and focal lengths positive".into(),
            ));
        }
        if !is_rotation(&self.rotation, 1e-4) {
            return Err(SpinError::Input(
                "camera rotation is not a proper rotation matrix".into(),
            ));
        }
        Ok(())
    }

    /// Pixel of a world point, `None` behind the camera.
    pub fn project(&self, p: V3) -> Option<(f64, f64)> {
        let c = mul_v(&self.rotation, sub(p, self.position));
        (c[2] > 1e-9).then(|| {
            (
                self.fx * c[0] / c[2] + self.cx,
                self.fy * c[1] / c[2] + self.cy,
            )
        })
    }

    /// Unit world direction through a pixel.
    pub fn ray(&self, x: f64, y: f64) -> V3 {
        let d = normalize([(x - self.cx) / self.fx, (y - self.cy) / self.fy, 1.0]);
        tmul_v(&self.rotation, d)
    }

    /// World point at `range` metres along a pixel's ray.
    pub fn at_range(&self, x: f64, y: f64, range: f64) -> V3 {
        let d = scale(self.ray(x, y), range);
        [
            self.position[0] + d[0],
            self.position[1] + d[1],
            self.position[2] + d[2],
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn project_inverts_ray_and_keeps_up_up() {
        let c = Camera::look_at(1250.0, 320.0, 160.0, [0.08, -0.45, 0.05], [0.08, 0.0, 0.03]);
        c.validate().unwrap();
        let p = c.at_range(400.0, 90.0, 0.47);
        let (x, y) = c.project(p).unwrap();
        assert!((x - 400.0).abs() < 1e-9 && (y - 90.0).abs() < 1e-9);
        let (x0, y0) = c.project([0.08, 0.0, 0.03]).unwrap();
        // From the golfer's right, downrange appears to the right and up appears up.
        let (x1, _) = c.project([0.10, 0.0, 0.03]).unwrap();
        let (_, y1) = c.project([0.08, 0.0, 0.05]).unwrap();
        assert!(x1 > x0 && y1 < y0);
    }
}
