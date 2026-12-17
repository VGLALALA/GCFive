//! Unit conversions used at the API boundary. Internals are SI.

use serde::{Deserialize, Serialize};

/// Metres per second in one mile per hour (exact).
pub const MPH: f64 = 0.44704;
/// Metres in one yard (exact).
pub const YARD: f64 = 0.9144;
/// Metres in one foot (exact).
pub const FOOT: f64 = 0.3048;
/// Pascals in one inch of mercury (0 degC, conventional).
pub const INCH_HG: f64 = 3386.389;
/// Pascals in one pound-force per square inch.
pub const PSI: f64 = 6_894.757_293_168;
/// Pascals in one hectopascal / millibar.
pub const HPA: f64 = 100.0;
/// Standard gravity, m/s^2.
pub const G: f64 = 9.80665;

pub fn f_to_c(f: f64) -> f64 {
    (f - 32.0) * 5.0 / 9.0
}

pub fn c_to_f(c: f64) -> f64 {
    c * 9.0 / 5.0 + 32.0
}

pub fn rpm_to_rad_s(rpm: f64) -> f64 {
    rpm * std::f64::consts::PI / 30.0
}

pub fn rad_s_to_rpm(w: f64) -> f64 {
    w * 30.0 / std::f64::consts::PI
}

/// Unit system for CLI input and output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum UnitSystem {
    /// m, m/s, degC, Pa (hPa on the CLI), m for heights.
    Metric,
    /// yd for distances, ft for heights and elevation, mph, degF, inHg.
    #[default]
    Imperial,
}

impl UnitSystem {
    /// Long distance (carry, total, lateral) from metres.
    pub fn dist(self, m: f64) -> f64 {
        match self {
            UnitSystem::Metric => m,
            UnitSystem::Imperial => m / YARD,
        }
    }
    pub fn dist_label(self) -> &'static str {
        match self {
            UnitSystem::Metric => "m",
            UnitSystem::Imperial => "yd",
        }
    }
    /// Height (apex) from metres: ft in imperial.
    pub fn height(self, m: f64) -> f64 {
        match self {
            UnitSystem::Metric => m,
            UnitSystem::Imperial => m / FOOT,
        }
    }
    pub fn height_label(self) -> &'static str {
        match self {
            UnitSystem::Metric => "m",
            UnitSystem::Imperial => "ft",
        }
    }
    pub fn speed(self, mps: f64) -> f64 {
        match self {
            UnitSystem::Metric => mps,
            UnitSystem::Imperial => mps / MPH,
        }
    }
    pub fn speed_label(self) -> &'static str {
        match self {
            UnitSystem::Metric => "m/s",
            UnitSystem::Imperial => "mph",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conversions_round_trip() {
        assert!((f_to_c(c_to_f(23.9)) - 23.9).abs() < 1e-12);
        assert!((f_to_c(75.0) - 23.888_888_888_9).abs() < 1e-9);
        assert!((rad_s_to_rpm(rpm_to_rad_s(2545.0)) - 2545.0).abs() < 1e-9);
        assert!((30.0 * INCH_HG - 101_591.67).abs() < 0.01);
        assert!((14.7 * PSI - 101_352.9).abs() < 0.1);
        assert!((171.0 * MPH - 76.443_84).abs() < 1e-9);
    }
}
