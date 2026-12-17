//! Landing-area description and ground parameters (RESEARCH.md 8.3, 9, 10).
//!
//! Everything except the green friction and the Stimpmeter conversion is an
//! assumption [A]; see the README.

use serde::{Deserialize, Serialize};

use crate::error::{check_range, InputError};
use crate::vec3::{normalize, V3};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Surface {
    Green,
    #[default]
    Fairway,
    Tee,
    LightRough,
    Rough,
    Bunker,
    CartPath,
}

impl Surface {
    pub fn parse(s: &str) -> Option<Self> {
        Some(
            match s.to_ascii_lowercase().replace(['-', ' '], "_").as_str() {
                "green" => Surface::Green,
                "fairway" => Surface::Fairway,
                "tee" => Surface::Tee,
                "light_rough" | "first_cut" => Surface::LightRough,
                "rough" => Surface::Rough,
                "bunker" | "sand" => Surface::Bunker,
                "cart_path" | "path" | "hardpan" => Surface::CartPath,
                _ => return None,
            },
        )
    }

    /// `(mu, k_e multiplier, k_theta multiplier, rolling resistance rho_g, e cap)`.
    fn table(self) -> (f64, f64, f64, f64, f64) {
        match self {
            // mu 0.40 from Haake via Penner [S2]; rho_g from Stimpmeter.
            Surface::Green => (0.40, 1.0, 1.0, 0.784 / DEFAULT_GREEN_STIMP_FT, 0.95),
            Surface::Fairway | Surface::Tee => (0.40, 1.0, 1.0, FAIRWAY_ROLL_RESISTANCE, 0.95),
            Surface::LightRough => (0.45, 0.8, 1.2, 0.50, 0.95),
            Surface::Rough => (0.50, 0.6, 1.5, 1.0, 0.95),
            Surface::Bunker => (0.60, 0.15, 2.0, 2.5, 0.95),
            Surface::CartPath => (0.30, 2.5, 0.2, 0.05, 0.75),
        }
    }
}

/// Default green speed when the surface is a green and no Stimpmeter reading is given.
pub const DEFAULT_GREEN_STIMP_FT: f64 = 10.0;

/// Fairway rolling resistance, the RESEARCH.md 8.3 table value [A] (kept; see
/// [`PENNER_FIRMNESS`] for what was calibrated instead).
pub const FAIRWAY_ROLL_RESISTANCE: f64 = 0.25;

/// Firmness at which Penner's bounce constants apply unchanged. Calibrated once
/// (`golf-traj calibrate-roll`) so the PGA 2023 fit-row driver on a firmness-0.5 fairway
/// rolls 17 yd (ShotLink average, RESEARCH.md 12) [A, calibrated]. RESEARCH.md assumed 0.5,
/// but with that value the bounces alone carry a drive about 22 yd past the landing point,
/// so the 17 yd target cannot be met by rolling resistance; RESEARCH.md 8.2 also says
/// Penner's constants represent medium-firm to firm turf.
pub const PENNER_FIRMNESS: f64 = 0.96;

/// On greens Penner's constants (fitted by Penner to Haake's green impacts) apply at normal
/// firmness 0.5, as in RESEARCH.md 8.3. Keeps a full wedge on a normal green within the R04
/// range (-1 to +1.5 yd) instead of spinning back about 9 yd with the fairway anchor.
pub const PENNER_FIRMNESS_GREEN: f64 = 0.5;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Course {
    pub surface: Surface,
    /// 0 very soft, 0.5 normal, 1 very firm (roughly TruFirm 2 to 9 MPa) [A].
    pub firmness: f64,
    /// 0 dry, 1 saturated [A, weak support].
    pub moisture: f64,
    /// Stimpmeter reading, ft. Sets rolling resistance `0.784 / stimp` on any surface
    /// when given; greens default to 10 ft.
    pub stimp_ft: Option<f64>,
    /// Grade of the landing area along the target line, deg (positive = ground rises downrange).
    pub slope_along_deg: f64,
    /// Cross grade, deg (positive = ground rises to the golfer's right).
    pub slope_cross_deg: f64,
    /// Ground height at the landing point minus tee height, m (uphill positive).
    pub landing_elevation_m: f64,
    /// Advanced: firmness at which Penner's constants apply. `None` = per-surface default
    /// ([`PENNER_FIRMNESS_GREEN`] on greens, the calibrated [`PENNER_FIRMNESS`] elsewhere).
    /// Exposed for re-calibration only.
    pub penner_firmness: Option<f64>,
}

impl Default for Course {
    fn default() -> Self {
        Self {
            surface: Surface::Fairway,
            firmness: 0.5,
            moisture: 0.0,
            stimp_ft: None,
            slope_along_deg: 0.0,
            slope_cross_deg: 0.0,
            landing_elevation_m: 0.0,
            penner_firmness: None,
        }
    }
}

/// Resolved bounce and roll parameters.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct GroundParams {
    pub mu: f64,
    pub k_theta: f64,
    pub k_e: f64,
    pub e_cap: f64,
    /// Rolling resistance coefficient (dimensionless, Stimpmeter-equivalent), moisture included.
    pub rho_g: f64,
}

/// Landing-area plane: `z = z0 + gx (x - x0) + gy (y - y0)` in the internal frame.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Plane {
    pub z0: f64,
    pub x0: f64,
    pub y0: f64,
    pub gx: f64,
    pub gy: f64,
}

impl Plane {
    pub fn height(&self, x: f64, y: f64) -> f64 {
        self.z0 + self.gx * (x - self.x0) + self.gy * (y - self.y0)
    }
    /// Upward unit normal.
    pub fn normal(&self) -> V3 {
        normalize([-self.gx, -self.gy, 1.0])
    }
}

impl Course {
    pub fn validate(&self) -> Result<(), InputError> {
        check_range("course.firmness", self.firmness, 0.0, 1.0, "")?;
        check_range("course.moisture", self.moisture, 0.0, 1.0, "")?;
        if let Some(s) = self.stimp_ft {
            check_range("course.stimp", s, 3.0, 16.0, "ft")?;
        }
        check_range(
            "course.slope_along",
            self.slope_along_deg,
            -30.0,
            30.0,
            "deg",
        )?;
        check_range(
            "course.slope_cross",
            self.slope_cross_deg,
            -30.0,
            30.0,
            "deg",
        )?;
        let s = (self.slope_along_deg.to_radians().tan().powi(2)
            + self.slope_cross_deg.to_radians().tan().powi(2))
        .sqrt()
        .atan()
        .to_degrees();
        check_range("course.slope (combined)", s, 0.0, 30.0, "deg")?;
        check_range(
            "course.landing_elevation",
            self.landing_elevation_m,
            -100.0,
            60.0,
            "m",
        )?;
        if let Some(p) = self.penner_firmness {
            check_range("course.penner_firmness", p, 0.0, 2.0, "")?;
        }
        Ok(())
    }

    /// Plane through the first-contact point `(x0, y0)` at the landing elevation.
    pub fn plane_at(&self, x0: f64, y0: f64) -> Plane {
        Plane {
            z0: self.landing_elevation_m,
            x0,
            y0,
            gx: self.slope_along_deg.to_radians().tan(),
            // Rising to the right (-y) means z decreases with y.
            gy: -self.slope_cross_deg.to_radians().tan(),
        }
    }

    /// Ground parameters with an optional firmness offset and rolling-resistance multiplier
    /// (used for the min/max total distance band).
    pub fn ground_params(&self, firmness_offset: f64, rho_multiplier: f64) -> GroundParams {
        let anchor = self.penner_firmness.unwrap_or(match self.surface {
            Surface::Green => PENNER_FIRMNESS_GREEN,
            _ => PENNER_FIRMNESS,
        });
        self.ground_params_with(firmness_offset, rho_multiplier, anchor)
    }

    /// As [`Course::ground_params`] with an explicit firmness at which Penner's constants
    /// apply (`k_theta = k_e = 1`). RESEARCH.md 8.3 puts that at 0.5:
    /// `k_theta = 1.45 - 0.9 f`, `k_e = 0.75 + 0.5 f`. Same slopes are used here, shifted.
    pub fn ground_params_with(
        &self,
        firmness_offset: f64,
        rho_multiplier: f64,
        penner_firmness: f64,
    ) -> GroundParams {
        let (mu, ke_mult, kt_mult, rho_table, e_cap) = self.surface.table();
        let firm = (self.firmness - 0.3 * self.moisture + firmness_offset).clamp(0.0, 1.0);
        let k_theta = (1.0 - 0.9 * (firm - penner_firmness)).max(0.1) * kt_mult;
        let k_e = (1.0 + 0.5 * (firm - penner_firmness)).max(0.05) * ke_mult;
        let rho_base = match self.stimp_ft {
            Some(s) => 0.784 / s,
            None => rho_table,
        };
        GroundParams {
            mu,
            k_theta,
            k_e,
            e_cap,
            rho_g: rho_base * (1.0 + 0.5 * self.moisture) * rho_multiplier,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stimp_conversion() {
        let c = Course {
            surface: Surface::Green,
            stimp_ft: Some(8.0),
            ..Course::default()
        };
        assert!((c.ground_params(0.0, 1.0).rho_g - 0.098).abs() < 1e-3);
        let c = Course {
            stimp_ft: Some(12.0),
            ..c
        };
        assert!((c.ground_params(0.0, 1.0).rho_g - 0.0653).abs() < 1e-3);
    }

    #[test]
    fn firmness_mapping() {
        // RESEARCH.md mapping when Penner applies at 0.5.
        let mut c = Course {
            penner_firmness: Some(0.5),
            ..Course::default()
        };
        let normal = c.ground_params(0.0, 1.0);
        assert!((normal.k_theta - 1.0).abs() < 1e-12 && (normal.k_e - 1.0).abs() < 1e-12);
        c.firmness = 1.0;
        let firm = c.ground_params(0.0, 1.0);
        assert!((firm.k_theta - 0.55).abs() < 1e-12 && (firm.k_e - 1.25).abs() < 1e-12);
        c.firmness = 0.0;
        let soft = c.ground_params(0.0, 1.0);
        assert!((soft.k_theta - 1.45).abs() < 1e-12 && (soft.k_e - 0.75).abs() < 1e-12);
        // Calibrated: Penner's constants apply at PENNER_FIRMNESS.
        let c = Course {
            firmness: PENNER_FIRMNESS,
            ..Course::default()
        };
        let p = c.ground_params(0.0, 1.0);
        assert!((p.k_theta - 1.0).abs() < 1e-12 && (p.k_e - 1.0).abs() < 1e-12);
        let g = Course {
            surface: Surface::Green,
            ..Course::default()
        };
        assert!((g.ground_params(0.0, 1.0).k_theta - 1.0).abs() < 1e-12);
    }

    #[test]
    fn plane_geometry() {
        let c = Course {
            slope_along_deg: 5.0,
            slope_cross_deg: 3.0,
            landing_elevation_m: 2.0,
            ..Course::default()
        };
        let p = c.plane_at(200.0, 0.0);
        assert!((p.height(200.0, 0.0) - 2.0).abs() < 1e-12);
        assert!(p.height(210.0, 0.0) > 2.0, "rises downrange");
        assert!(p.height(200.0, -5.0) > 2.0, "rises to the right (-y)");
        let n = p.normal();
        assert!(n[0] < 0.0 && n[1] > 0.0 && n[2] > 0.9);
    }

    #[test]
    fn invalid_course() {
        assert!(Course {
            firmness: 1.5,
            ..Course::default()
        }
        .validate()
        .is_err());
        assert!(Course {
            stimp_ft: Some(25.0),
            ..Course::default()
        }
        .validate()
        .is_err());
        assert!(Course {
            slope_along_deg: 40.0,
            ..Course::default()
        }
        .validate()
        .is_err());
        assert!(Surface::parse("Light rough") == Some(Surface::LightRough));
        assert!(Surface::parse("lava").is_none());
    }
}
