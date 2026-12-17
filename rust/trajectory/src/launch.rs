//! Launch conditions and sign conventions (RESEARCH.md section 3).
//!
//! Conventions (right-handed golfer view, looking down the target line):
//! - VLA: degrees above horizontal, up positive.
//! - HLA: degrees from the target line, **right positive**.
//! - Spin axis tilt: degrees, **positive = axis tilted right = ball curves right**
//!   (fade/slice for a right-hander), TrackMan/GCQuad convention.
//! - Sidespin: rpm, positive = curves right. `backspin = total cos(axis)`,
//!   `sidespin = total sin(axis)`.
//!
//! Launch data are *measured* post-impact values: no temperature correction is applied to
//! ball speed (that effect is already in a measured speed). Temperature enters only via air
//! density and viscosity.

use serde::{Deserialize, Serialize};

use crate::error::{check_range, InputError};
use crate::units::rpm_to_rad_s;
use crate::vec3::{add, cross, scale, V3};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Spin {
    /// Total spin (rpm) and spin-axis tilt (deg, right positive).
    TotalAxis { total_rpm: f64, axis_deg: f64 },
    /// Backspin and sidespin (rpm, sidespin right positive).
    BackSide {
        backspin_rpm: f64,
        sidespin_rpm: f64,
    },
}

impl Spin {
    /// `(total_rpm, axis_deg)`.
    pub fn total_axis(&self) -> (f64, f64) {
        match *self {
            Spin::TotalAxis {
                total_rpm,
                axis_deg,
            } => (total_rpm, axis_deg),
            Spin::BackSide {
                backspin_rpm,
                sidespin_rpm,
            } => (
                backspin_rpm.hypot(sidespin_rpm),
                sidespin_rpm.atan2(backspin_rpm).to_degrees(),
            ),
        }
    }
    /// `(backspin_rpm, sidespin_rpm)`.
    pub fn back_side(&self) -> (f64, f64) {
        let (t, a) = self.total_axis();
        (t * a.to_radians().cos(), t * a.to_radians().sin())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Launch {
    pub ball_speed_mps: f64,
    pub vla_deg: f64,
    pub hla_deg: f64,
    pub spin: Spin,
}

impl Launch {
    pub fn new(
        ball_speed_mps: f64,
        vla_deg: f64,
        hla_deg: f64,
        total_rpm: f64,
        axis_deg: f64,
    ) -> Self {
        Self {
            ball_speed_mps,
            vla_deg,
            hla_deg,
            spin: Spin::TotalAxis {
                total_rpm,
                axis_deg,
            },
        }
    }

    pub fn validate(&self) -> Result<(), InputError> {
        check_range("launch.ball_speed", self.ball_speed_mps, 0.5, 105.0, "m/s")?;
        check_range("launch.vla", self.vla_deg, -15.0, 85.0, "deg")?;
        check_range("launch.hla", self.hla_deg, -45.0, 45.0, "deg")?;
        match self.spin {
            Spin::TotalAxis {
                total_rpm,
                axis_deg,
            } => {
                check_range("launch.total_spin", total_rpm, 0.0, 15_000.0, "rpm")?;
                check_range("launch.spin_axis", axis_deg, -90.0, 90.0, "deg")?;
            }
            Spin::BackSide {
                backspin_rpm,
                sidespin_rpm,
            } => {
                check_range("launch.backspin", backspin_rpm, 0.0, 15_000.0, "rpm")?;
                check_range("launch.sidespin", sidespin_rpm, -15_000.0, 15_000.0, "rpm")?;
                check_range(
                    "launch.total_spin",
                    backspin_rpm.hypot(sidespin_rpm),
                    0.0,
                    15_000.0,
                    "rpm",
                )?;
            }
        }
        Ok(())
    }

    /// Unit launch direction in the internal frame (x downrange, y left, z up).
    pub fn direction(&self) -> V3 {
        let (v, h) = (self.vla_deg.to_radians(), self.hla_deg.to_radians());
        [v.cos() * h.cos(), -v.cos() * h.sin(), v.sin()]
    }

    pub fn initial_velocity(&self) -> V3 {
        scale(self.direction(), self.ball_speed_mps)
    }

    /// Initial spin vector, rad/s. Pure backspin is the horizontal axis pointing to the
    /// right of the start line, `(-sin h, -cos h, 0)`; the tilt rotates it about the launch
    /// direction so the axis stays perpendicular to the initial velocity (no gyro spin).
    /// RESEARCH.md rotates about the horizontal x axis instead; the two differ only by a
    /// small gyro component when both tilt and VLA are non-zero (see README).
    pub fn initial_spin(&self) -> V3 {
        let (total_rpm, axis_deg) = self.spin.total_axis();
        let h = self.hla_deg.to_radians();
        let a = axis_deg.to_radians();
        let d = self.direction();
        let e0 = [-h.sin(), -h.cos(), 0.0];
        let e = add(scale(e0, a.cos()), scale(cross(d, e0), a.sin()));
        scale(e, rpm_to_rad_s(total_rpm))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vec3::{dot, norm};

    #[test]
    fn spin_conversions() {
        let s = Spin::TotalAxis {
            total_rpm: 3000.0,
            axis_deg: 10.0,
        };
        let (b, sd) = s.back_side();
        assert!((b - 3000.0 * 10f64.to_radians().cos()).abs() < 1e-9);
        assert!(sd > 0.0);
        let back = Spin::BackSide {
            backspin_rpm: b,
            sidespin_rpm: sd,
        };
        let (t, a) = back.total_axis();
        assert!((t - 3000.0).abs() < 1e-9 && (a - 10.0).abs() < 1e-9);
    }

    #[test]
    fn velocity_signs() {
        let l = Launch::new(50.0, 10.0, 5.0, 3000.0, 0.0);
        let v = l.initial_velocity();
        assert!(v[0] > 0.0 && v[2] > 0.0);
        assert!(v[1] < 0.0, "positive HLA goes right = negative y-left");
        assert!((norm(v) - 50.0).abs() < 1e-12);
        // Horizontal start direction is exactly HLA (fixes the old Python rotation bug).
        assert!(((-v[1]).atan2(v[0]).to_degrees() - 5.0).abs() < 1e-12);
    }

    #[test]
    fn spin_vector_geometry() {
        let l = Launch::new(50.0, 12.0, 3.0, 3000.0, 15.0);
        let w = l.initial_spin();
        assert!(dot(w, l.direction()).abs() < 1e-9, "no gyro spin");
        assert!((norm(w) - rpm_to_rad_s(3000.0)).abs() < 1e-9);
        // Zero tilt, zero HLA: axis points to the golfer's right (-y).
        let w0 = Launch::new(50.0, 12.0, 0.0, 3000.0, 0.0).initial_spin();
        assert!(w0[1] < 0.0 && w0[0].abs() < 1e-12 && w0[2].abs() < 1e-12);
        // Lift direction w x v: up, and right (-y) for positive tilt.
        let lift = cross(w, l.initial_velocity());
        assert!(lift[2] > 0.0 && lift[1] < 0.0);
    }

    #[test]
    fn invalid_launch() {
        assert!(Launch::new(f64::NAN, 10.0, 0.0, 3000.0, 0.0)
            .validate()
            .is_err());
        assert!(Launch::new(-5.0, 10.0, 0.0, 3000.0, 0.0)
            .validate()
            .is_err());
        assert!(Launch::new(76.0, 95.0, 0.0, 3000.0, 0.0)
            .validate()
            .is_err());
        assert!(Launch::new(76.0, 10.0, 0.0, 30_000.0, 0.0)
            .validate()
            .is_err());
        assert!(Launch::new(171.0 * 0.44704, 10.0, 0.0, 2545.0, 0.0)
            .validate()
            .is_ok());
        // mph passed as m/s
        assert!(Launch::new(171.0, 10.0, 0.0, 2545.0, 0.0)
            .validate()
            .is_err());
    }
}
