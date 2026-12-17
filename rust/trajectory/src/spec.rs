//! User-facing shot specification with explicit units (CLI flags and JSON files).
//!
//! One flat object; every key is also a CLI flag (`ball_speed` <-> `--ball-speed`).
//! `units` selects the unit of unit-bearing fields:
//!
//! | key | imperial | metric |
//! |---|---|---|
//! | ball_speed, wind_speed | mph | m/s |
//! | temperature | degF | degC |
//! | altitude, landing_elevation | ft | m |
//! | pressure | inHg (or `pressure_unit`) | hPa (or `pressure_unit`) |
//!
//! Unit-free keys: vla, hla, total_spin (rpm), spin_axis (deg), backspin, sidespin (rpm),
//! humidity_pct, wind_from_deg, wind_profile (log|uniform), wind_z0_m, wind_ref_height_m,
//! pressure_kind (station|sea_level), pressure_unit (inhg|psi|hpa|mb|kpa|pa), surface,
//! firmness, moisture, stimp_ft, slope_along_deg, slope_cross_deg, ball_mass_g,
//! ball_diameter_mm, moi_g_cm2, drag_multiplier, lift_multiplier, user_low_spin_calibration (bool), label.

use serde::Deserialize;

use crate::atmosphere::{Atmosphere, Pressure, Wind, WindProfile};
use crate::ball::Ball;
use crate::course::{Course, Surface};
use crate::error::InputError;
use crate::launch::{Launch, Spin};
use crate::shot::ShotInput;
use crate::units::{f_to_c, UnitSystem, FOOT, HPA, INCH_HG, MPH, PSI};

#[derive(Debug, Clone, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub struct ShotSpec {
    pub label: Option<String>,
    pub units: Option<UnitSystem>,
    pub ball_speed: Option<f64>,
    pub vla: Option<f64>,
    pub hla: Option<f64>,
    pub total_spin: Option<f64>,
    pub spin_axis: Option<f64>,
    pub backspin: Option<f64>,
    pub sidespin: Option<f64>,
    pub temperature: Option<f64>,
    pub humidity_pct: Option<f64>,
    pub altitude: Option<f64>,
    pub pressure: Option<f64>,
    pub pressure_unit: Option<String>,
    pub pressure_kind: Option<String>,
    pub wind_speed: Option<f64>,
    pub wind_from_deg: Option<f64>,
    pub wind_profile: Option<String>,
    pub wind_z0_m: Option<f64>,
    pub wind_ref_height_m: Option<f64>,
    pub surface: Option<String>,
    pub firmness: Option<f64>,
    pub moisture: Option<f64>,
    pub stimp_ft: Option<f64>,
    pub slope_along_deg: Option<f64>,
    pub slope_cross_deg: Option<f64>,
    pub landing_elevation: Option<f64>,
    pub ball_mass_g: Option<f64>,
    pub ball_diameter_mm: Option<f64>,
    pub moi_g_cm2: Option<f64>,
    pub drag_multiplier: Option<f64>,
    pub lift_multiplier: Option<f64>,
    /// Low-spin lift calibration chosen by the user (default true, no measured basis).
    pub user_low_spin_calibration: Option<bool>,
}

/// Convert a pressure reading in a named unit to Pa.
pub fn pressure_to_pa(value: f64, unit: &str) -> Result<f64, InputError> {
    Ok(match unit.to_ascii_lowercase().as_str() {
        "inhg" | "in_hg" => value * INCH_HG,
        "psi" => value * PSI,
        "hpa" | "mb" | "mbar" => value * HPA,
        "kpa" => value * 1000.0,
        "pa" => value,
        other => {
            return Err(InputError::new(
                "pressure_unit",
                format!("unknown unit `{other}` (inhg, psi, hpa, mb, kpa, pa)"),
            ))
        }
    })
}

impl ShotSpec {
    pub fn to_input(&self) -> Result<ShotInput, InputError> {
        let u = self.units.unwrap_or_default();
        let imp = u == UnitSystem::Imperial;
        let speed = |v: f64| if imp { v * MPH } else { v };
        let length = |v: f64| if imp { v * FOOT } else { v };
        let ball_speed = self
            .ball_speed
            .ok_or_else(|| InputError::new("ball_speed", "required"))?;
        let spin = match (self.total_spin, self.backspin) {
            (Some(_), Some(_)) => {
                return Err(InputError::new(
                    "spin",
                    "give either total_spin (+ spin_axis) or backspin (+ sidespin), not both",
                ))
            }
            (Some(t), None) => {
                if self.sidespin.is_some() {
                    return Err(InputError::new(
                        "sidespin",
                        "sidespin goes with backspin, not total_spin",
                    ));
                }
                Spin::TotalAxis {
                    total_rpm: t,
                    axis_deg: self.spin_axis.unwrap_or(0.0),
                }
            }
            (None, Some(b)) => {
                if self.spin_axis.is_some() {
                    return Err(InputError::new(
                        "spin_axis",
                        "spin_axis goes with total_spin, not backspin",
                    ));
                }
                Spin::BackSide {
                    backspin_rpm: b,
                    sidespin_rpm: self.sidespin.unwrap_or(0.0),
                }
            }
            (None, None) => return Err(InputError::new("total_spin", "required (or backspin)")),
        };
        let launch = Launch {
            ball_speed_mps: speed(ball_speed),
            vla_deg: self.vla.ok_or_else(|| InputError::new("vla", "required"))?,
            hla_deg: self.hla.unwrap_or(0.0),
            spin,
        };
        let mut atm = Atmosphere::default();
        if let Some(t) = self.temperature {
            atm.temperature_c = if imp { f_to_c(t) } else { t };
        }
        if let Some(h) = self.humidity_pct {
            atm.relative_humidity = h / 100.0;
        }
        if let Some(a) = self.altitude {
            atm.altitude_m = length(a);
        }
        if let Some(p) = self.pressure {
            let unit = self.pressure_unit.clone().unwrap_or_else(|| {
                if imp {
                    "inhg".into()
                } else {
                    "hpa".into()
                }
            });
            let pa = pressure_to_pa(p, &unit)?;
            atm.pressure = Some(match self.pressure_kind.as_deref().unwrap_or("station") {
                "station" => Pressure::Station(pa),
                "sea_level" | "sea-level" | "altimeter" | "qnh" => Pressure::SeaLevel(pa),
                other => {
                    return Err(InputError::new(
                        "pressure_kind",
                        format!("unknown `{other}` (station or sea_level)"),
                    ))
                }
            });
        } else if self.pressure_kind.is_some() || self.pressure_unit.is_some() {
            return Err(InputError::new(
                "pressure",
                "pressure_kind/pressure_unit given without pressure",
            ));
        }
        let profile = match self.wind_profile.as_deref().unwrap_or("log") {
            "uniform" => WindProfile::Uniform,
            "log" => WindProfile::Log {
                z0_m: self.wind_z0_m.unwrap_or(0.03),
                reference_height_m: self.wind_ref_height_m.unwrap_or(10.0),
            },
            other => {
                return Err(InputError::new(
                    "wind_profile",
                    format!("unknown `{other}` (log or uniform)"),
                ))
            }
        };
        atm.wind = Wind {
            speed_mps: speed(self.wind_speed.unwrap_or(0.0)),
            from_deg: self.wind_from_deg.unwrap_or(0.0),
            profile,
        };
        let mut course = Course::default();
        if let Some(s) = &self.surface {
            course.surface = Surface::parse(s).ok_or_else(|| {
                InputError::new("surface", format!("unknown `{s}` (green, fairway, tee, light_rough, rough, bunker, cart_path)"))
            })?;
        }
        if let Some(v) = self.firmness {
            course.firmness = v;
        }
        if let Some(v) = self.moisture {
            course.moisture = v;
        }
        course.stimp_ft = self.stimp_ft;
        if let Some(v) = self.slope_along_deg {
            course.slope_along_deg = v;
        }
        if let Some(v) = self.slope_cross_deg {
            course.slope_cross_deg = v;
        }
        if let Some(v) = self.landing_elevation {
            course.landing_elevation_m = length(v);
        }
        let mut ball = Ball::default();
        if let Some(v) = self.ball_mass_g {
            ball.mass_kg = v / 1000.0;
        }
        if let Some(v) = self.ball_diameter_mm {
            ball.diameter_m = v / 1000.0;
        }
        if let Some(v) = self.moi_g_cm2 {
            ball.moment_of_inertia_kg_m2 = Some(v * 1e-7);
        }
        if let Some(v) = self.drag_multiplier {
            ball.drag_multiplier = v;
        }
        if let Some(v) = self.lift_multiplier {
            ball.lift_multiplier = v;
        }
        let mut input = ShotInput::new(launch);
        if let Some(v) = self.user_low_spin_calibration {
            input.aero.user_low_spin_calibration = v;
        }
        input.atmosphere = atm;
        input.course = course;
        input.ball = ball;
        crate::shot::validate(&input)?;
        Ok(input)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(json: &str) -> ShotSpec {
        serde_json::from_str(json).unwrap()
    }

    #[test]
    fn imperial_and_metric_agree() {
        let a = spec(r#"{"units":"imperial","ball_speed":150,"vla":12,"total_spin":3000,"temperature":77,"pressure":29.92,"altitude":3280.84}"#)
            .to_input()
            .unwrap();
        let b = spec(r#"{"units":"metric","ball_speed":67.056,"vla":12,"total_spin":3000,"temperature":25,"pressure":1013.21,"pressure_unit":"hpa","altitude":1000}"#)
            .to_input()
            .unwrap();
        assert!((a.launch.ball_speed_mps - b.launch.ball_speed_mps).abs() < 1e-9);
        assert!((a.atmosphere.temperature_c - 25.0).abs() < 1e-9);
        assert!((a.atmosphere.altitude_m - 1000.0).abs() < 1e-3);
        let (pa, pb) = (
            a.atmosphere.station_pressure_pa(),
            b.atmosphere.station_pressure_pa(),
        );
        assert!((pa - pb).abs() < 5.0, "{pa} {pb}");
    }

    #[test]
    fn spin_input_conflicts() {
        assert!(
            spec(r#"{"ball_speed":150,"vla":12,"total_spin":3000,"backspin":2900}"#)
                .to_input()
                .is_err()
        );
        assert!(
            spec(r#"{"ball_speed":150,"vla":12,"total_spin":3000,"sidespin":200}"#)
                .to_input()
                .is_err()
        );
        assert!(spec(r#"{"ball_speed":150,"vla":12}"#).to_input().is_err());
        let s = spec(r#"{"ball_speed":150,"vla":12,"backspin":3000,"sidespin":-500}"#)
            .to_input()
            .unwrap();
        assert!(s.launch.spin.total_axis().1 < 0.0);
    }

    #[test]
    fn bad_units_rejected() {
        assert!(spec(
            r#"{"ball_speed":150,"vla":12,"total_spin":3000,"pressure":14.7,"pressure_unit":"bar"}"#
        )
        .to_input()
        .is_err());
        assert!(
            spec(r#"{"ball_speed":150,"vla":12,"total_spin":3000,"surface":"ice"}"#)
                .to_input()
                .is_err()
        );
        assert!(serde_json::from_str::<ShotSpec>(r#"{"ballspeed":150}"#).is_err());
        // psi interpreted as psi
        let s = spec(r#"{"ball_speed":150,"vla":12,"total_spin":3000,"pressure":14.7,"pressure_unit":"psi"}"#).to_input().unwrap();
        assert!((s.atmosphere.station_pressure_pa() - 101_352.9).abs() < 1.0);
    }
}
