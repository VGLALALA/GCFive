//! Air density, viscosity, pressure conversions and wind (RESEARCH.md section 4).

use serde::{Deserialize, Serialize};

use crate::error::{check_range, InputError};
use crate::vec3::V3;

/// Specific gas constant of dry air, J/(kg K) [S].
pub const R_DRY: f64 = 287.058;
/// Specific gas constant of water vapour, J/(kg K) [S].
pub const R_VAPOUR: f64 = 461.495;
const ISA_P0: f64 = 101_325.0;
const ISA_T0: f64 = 288.15;
const LAPSE: f64 = 0.0065;
const G0: f64 = 9.80665;
const M_AIR: f64 = 0.028_965_2;
const R_UNIV: f64 = 8.31446;

/// ISA troposphere station pressure from altitude, Pa [S, Wikipedia "Density of air"].
pub fn isa_pressure_pa(altitude_m: f64) -> f64 {
    let exponent = G0 * M_AIR / (R_UNIV * LAPSE);
    ISA_P0 * (1.0 - LAPSE * altitude_m / ISA_T0).powf(exponent)
}

const NWS_N: f64 = 0.190_284;
const NWS_P0_HPA: f64 = 1013.25;
const NWS_T0: f64 = 288.0;

/// Altimeter setting (sea-level-corrected, QNH) to station pressure [S, NWS / MetPy
/// `altimeter_to_station_pressure`]. Includes the NWS 0.3 hPa sensor-height offset, so
/// at h = 0 the station pressure is A + 0.3 hPa.
pub fn altimeter_to_station_pa(altimeter_pa: f64, altitude_m: f64) -> f64 {
    let a = altimeter_pa / 100.0;
    let inner = a.powf(NWS_N) - NWS_P0_HPA.powf(NWS_N) * LAPSE * altitude_m / NWS_T0;
    (inner.powf(1.0 / NWS_N) + 0.3) * 100.0
}

/// Exact inverse of [`altimeter_to_station_pa`].
pub fn station_to_altimeter_pa(station_pa: f64, altitude_m: f64) -> f64 {
    let ps = station_pa / 100.0 - 0.3;
    let inner = ps.powf(NWS_N) + NWS_P0_HPA.powf(NWS_N) * LAPSE * altitude_m / NWS_T0;
    inner.powf(1.0 / NWS_N) * 100.0
}

/// Tetens saturation vapour pressure over water, Pa, `tc` in degC [S].
pub fn saturation_vapour_pressure_pa(tc: f64) -> f64 {
    610.78 * (17.27 * tc / (tc + 237.3)).exp()
}

/// Humid-air density, ideal-gas mixture [S]. `rh` is a fraction 0..1.
pub fn humid_air_density(pressure_pa: f64, tc: f64, rh: f64) -> f64 {
    let t = tc + 273.15;
    let pv = rh * saturation_vapour_pressure_pa(tc);
    (pressure_pa - pv) / (R_DRY * t) + pv / (R_VAPOUR * t)
}

/// Sutherland viscosity, US Standard Atmosphere 1976 form, Pa s [S].
pub fn sutherland_viscosity(t_k: f64) -> f64 {
    1.458e-6 * t_k.powf(1.5) / (t_k + 110.4)
}

/// Pressure input. The physics needs station pressure; a sea-level-corrected value
/// (altimeter setting / QNH, or a weather-app reading) is reduced with the NWS formula.
/// Treating a true mean-sea-level pressure as QNH adds under about 0.5% density error.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "pa", rename_all = "snake_case")]
pub enum Pressure {
    /// Actual pressure at the site, Pa.
    Station(f64),
    /// Altimeter setting / sea-level-corrected pressure, Pa.
    SeaLevel(f64),
}

/// Vertical wind profile.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum WindProfile {
    /// Same wind at every height.
    Uniform,
    /// Neutral log law `U(z) = U_ref ln((z+z0)/z0) / ln((z_ref+z0)/z0)` [S formula, A defaults].
    Log { z0_m: f64, reference_height_m: f64 },
}

impl Default for WindProfile {
    fn default() -> Self {
        WindProfile::Log {
            z0_m: 0.03,
            reference_height_m: 10.0,
        }
    }
}

/// Horizontal wind. `from_deg`: 0 = headwind (blowing from the target toward the golfer),
/// 90 = from the golfer's right (pushes the ball left), 180 = tailwind, 270 = from the left.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct Wind {
    /// Speed at the reference height (10 m by default for the log profile), m/s.
    pub speed_mps: f64,
    pub from_deg: f64,
    pub profile: WindProfile,
}

impl Wind {
    pub fn calm() -> Self {
        Self::default()
    }

    /// Wind velocity in the internal frame (x downrange, y left, z up) at `height_m`
    /// above the tee plane (clamped at 0).
    pub fn velocity_at(&self, height_m: f64) -> V3 {
        if self.speed_mps == 0.0 {
            return [0.0; 3];
        }
        let factor = match self.profile {
            WindProfile::Uniform => 1.0,
            WindProfile::Log {
                z0_m,
                reference_height_m,
            } => {
                let z = height_m.max(0.0);
                ((z + z0_m) / z0_m).ln() / ((reference_height_m + z0_m) / z0_m).ln()
            }
        };
        let d = self.from_deg.to_radians();
        let u = self.speed_mps * factor;
        // Source direction (cos d, -sin d, 0); wind blows away from it.
        [-u * d.cos(), u * d.sin(), 0.0]
    }

    pub fn validate(&self) -> Result<(), InputError> {
        check_range("wind.speed", self.speed_mps, 0.0, 40.0, "m/s")?;
        check_range("wind.from_deg", self.from_deg, -360.0, 360.0, "deg")?;
        if let WindProfile::Log {
            z0_m,
            reference_height_m,
        } = self.profile
        {
            check_range("wind.z0", z0_m, 0.0001, 2.0, "m")?;
            check_range("wind.reference_height", reference_height_m, 0.5, 100.0, "m")?;
        }
        Ok(())
    }
}

/// Atmospheric conditions at the site.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Atmosphere {
    /// Site altitude above sea level, m. Used for pressure when `pressure` is None and
    /// for reducing a sea-level pressure.
    pub altitude_m: f64,
    pub temperature_c: f64,
    /// Relative humidity as a fraction 0..1.
    pub relative_humidity: f64,
    pub pressure: Option<Pressure>,
    pub wind: Wind,
}

impl Default for Atmosphere {
    /// Reference conditions used for the fit: 25 degC, sea level (ISA pressure), 50% RH, calm.
    fn default() -> Self {
        Self {
            altitude_m: 0.0,
            temperature_c: 25.0,
            relative_humidity: 0.5,
            pressure: None,
            wind: Wind::calm(),
        }
    }
}

/// Resolved air properties.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct AirState {
    pub density_kg_m3: f64,
    pub viscosity_pa_s: f64,
    pub station_pressure_pa: f64,
    pub temperature_k: f64,
}

impl Atmosphere {
    /// USGA-style standard test atmosphere: 75 degF, 30.00 inHg station, 50% RH [M].
    pub fn usga_standard() -> Self {
        Self {
            altitude_m: 0.0,
            temperature_c: crate::units::f_to_c(75.0),
            relative_humidity: 0.5,
            pressure: Some(Pressure::Station(30.0 * crate::units::INCH_HG)),
            wind: Wind::calm(),
        }
    }

    pub fn validate(&self) -> Result<(), InputError> {
        check_range("atmosphere.altitude", self.altitude_m, -500.0, 5000.0, "m")?;
        check_range(
            "atmosphere.temperature",
            self.temperature_c,
            -30.0,
            50.0,
            "degC",
        )?;
        check_range(
            "atmosphere.relative_humidity",
            self.relative_humidity,
            0.0,
            1.0,
            "(fraction)",
        )?;
        match self.pressure {
            Some(Pressure::Station(p)) => {
                check_range("atmosphere.pressure(station)", p, 50_000.0, 110_000.0, "Pa")?
            }
            Some(Pressure::SeaLevel(p)) => check_range(
                "atmosphere.pressure(sea level)",
                p,
                85_000.0,
                110_000.0,
                "Pa",
            )?,
            None => {}
        }
        self.wind.validate()
    }

    pub fn station_pressure_pa(&self) -> f64 {
        match self.pressure {
            Some(Pressure::Station(p)) => p,
            Some(Pressure::SeaLevel(p)) => altimeter_to_station_pa(p, self.altitude_m),
            None => isa_pressure_pa(self.altitude_m),
        }
    }

    pub fn resolve(&self) -> Result<AirState, InputError> {
        self.validate()?;
        let p = self.station_pressure_pa();
        let tk = self.temperature_c + 273.15;
        Ok(AirState {
            density_kg_m3: humid_air_density(p, self.temperature_c, self.relative_humidity),
            viscosity_pa_s: sutherland_viscosity(tk),
            station_pressure_pa: p,
            temperature_k: tk,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn density_reference_values() {
        assert!((humid_air_density(101_325.0, 15.0, 0.0) - 1.2250).abs() < 5e-4);
        assert!((humid_air_density(101_325.0, 25.0, 0.5) - 1.1769).abs() < 5e-4);
        assert!((humid_air_density(101_592.0, 23.9, 0.5) - 1.1848).abs() < 5e-4);
    }

    #[test]
    fn humid_air_is_lighter() {
        assert!(humid_air_density(101_325.0, 25.0, 0.9) < humid_air_density(101_325.0, 25.0, 0.1));
    }

    #[test]
    fn viscosity_reference() {
        assert!((sutherland_viscosity(288.15) - 1.789e-5).abs() < 0.002e-5);
    }

    #[test]
    fn isa_pressure() {
        assert!((isa_pressure_pa(0.0) - 101_325.0).abs() < 1e-6);
        // ISA at 1000 m is 89 876 Pa.
        assert!((isa_pressure_pa(1000.0) - 89_876.0).abs() < 10.0);
    }

    #[test]
    fn altimeter_conversion() {
        let s0 = altimeter_to_station_pa(101_325.0, 0.0);
        assert!(
            (s0 - 101_355.0).abs() < 1e-6,
            "h=0 adds the 0.3 hPa offset: {s0}"
        );
        let s = altimeter_to_station_pa(101_325.0, 1609.0);
        assert!((s / 100.0 - 835.0).abs() < 2.0, "{}", s / 100.0);
        for &(a, h) in &[
            (101_325.0, 0.0),
            (99_000.0, 500.0),
            (102_000.0, 1609.0),
            (101_000.0, 3000.0),
        ] {
            let back = station_to_altimeter_pa(altimeter_to_station_pa(a, h), h);
            assert!((back - a).abs() < 1e-6, "round trip {a} {h} -> {back}");
        }
    }

    #[test]
    fn pressure_kinds_distinguished() {
        let base = Atmosphere {
            altitude_m: 1609.0,
            ..Atmosphere::default()
        };
        let station = Atmosphere {
            pressure: Some(Pressure::Station(101_325.0)),
            ..base
        };
        let sea = Atmosphere {
            pressure: Some(Pressure::SeaLevel(101_325.0)),
            ..base
        };
        let rho_station = station.resolve().unwrap().density_kg_m3;
        let rho_sea = sea.resolve().unwrap().density_kg_m3;
        let rho_isa = base.resolve().unwrap().density_kg_m3;
        assert!(rho_sea < 0.85 * rho_station);
        assert!((rho_sea - rho_isa).abs() / rho_isa < 0.01);
    }

    #[test]
    fn wind_directions() {
        let mut w = Wind {
            speed_mps: 5.0,
            from_deg: 0.0,
            profile: WindProfile::Uniform,
        };
        let head = w.velocity_at(10.0);
        assert!(head[0] < -4.99 && head[1].abs() < 1e-9);
        w.from_deg = 180.0;
        assert!(w.velocity_at(10.0)[0] > 4.99);
        w.from_deg = 90.0; // from the right: pushes left (+y)
        assert!(w.velocity_at(10.0)[1] > 4.99);
    }

    #[test]
    fn log_profile_values() {
        let w = Wind {
            speed_mps: 10.0,
            from_deg: 180.0,
            profile: WindProfile::default(),
        };
        assert!((w.velocity_at(10.0)[0] - 10.0).abs() < 1e-9);
        assert!((w.velocity_at(1.0)[0] / 10.0 - 0.60).abs() < 0.01);
        assert!((w.velocity_at(30.0)[0] / 10.0 - 1.19).abs() < 0.01);
        assert_eq!(w.velocity_at(-1.0)[0], 0.0);
    }

    #[test]
    fn invalid_atmosphere() {
        let a = Atmosphere {
            relative_humidity: 50.0,
            ..Atmosphere::default()
        };
        assert!(a.resolve().is_err());
        let a = Atmosphere {
            temperature_c: f64::NAN,
            ..Atmosphere::default()
        };
        assert!(a.resolve().is_err());
        let a = Atmosphere {
            pressure: Some(Pressure::Station(14.7)),
            ..Atmosphere::default()
        };
        assert!(a.resolve().is_err(), "psi passed as Pa must be rejected");
    }
}
