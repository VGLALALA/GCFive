//! Reference datasets with the fixed fit / held-out split (RESEARCH.md section 11).
//! The split was decided in RESEARCH.md before any fitting; it is copied verbatim.

use serde::Serialize;

use crate::atmosphere::Atmosphere;
use crate::launch::Launch;
use crate::units::MPH;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum Set {
    /// Used for fitting.
    Fit,
    /// TrackMan 2023 held-out rows.
    HeldOut,
    /// TrackMan circa-2019 rows (consistency check, never fitted).
    HeldOut2019,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct RefShot {
    pub tour: &'static str,
    pub club: &'static str,
    pub ball_mph: f64,
    pub launch_deg: f64,
    pub spin_rpm: f64,
    pub apex_yd: f64,
    pub land_deg: f64,
    pub carry_yd: f64,
    pub set: Set,
}

impl RefShot {
    pub fn launch(&self) -> Launch {
        Launch::new(
            self.ball_mph * MPH,
            self.launch_deg,
            0.0,
            self.spin_rpm,
            0.0,
        )
    }
}

/// Assumed atmosphere for the TrackMan tour tables: 25 degC, sea level, 50% RH, calm
/// [A, RESEARCH.md 11.4].
pub fn trackman_atmosphere() -> Atmosphere {
    Atmosphere::default()
}

#[allow(clippy::too_many_arguments)]
const fn r(
    tour: &'static str,
    club: &'static str,
    ball_mph: f64,
    launch_deg: f64,
    spin_rpm: f64,
    apex_yd: f64,
    land_deg: f64,
    carry_yd: f64,
    set: Set,
) -> RefShot {
    RefShot {
        tour,
        club,
        ball_mph,
        launch_deg,
        spin_rpm,
        apex_yd,
        land_deg,
        carry_yd,
        set,
    }
}

use Set::{Fit as F, HeldOut as H, HeldOut2019 as H19};

/// TrackMan Tour Averages 2023 (PGA and LPGA) [S] and circa 2019 [S].
#[rustfmt::skip]
pub const TRACKMAN: [RefShot; 32] = [
    r("PGA", "Driver", 171.0, 10.4, 2545.0, 35.0, 39.0, 282.0, F),
    r("PGA", "3-wood", 162.0, 9.3, 3663.0, 32.0, 44.0, 249.0, H),
    r("PGA", "5-wood", 156.0, 9.7, 4322.0, 33.0, 48.0, 236.0, F),
    r("PGA", "Hybrid", 149.0, 10.2, 4587.0, 31.0, 49.0, 231.0, H),
    r("PGA", "3-iron", 145.0, 10.3, 4404.0, 30.0, 48.0, 218.0, F),
    r("PGA", "4-iron", 140.0, 10.8, 4782.0, 31.0, 49.0, 209.0, H),
    r("PGA", "5-iron", 135.0, 11.9, 5280.0, 33.0, 50.0, 199.0, F),
    r("PGA", "6-iron", 130.0, 14.0, 6204.0, 32.0, 50.0, 188.0, H),
    r("PGA", "7-iron", 123.0, 16.1, 7124.0, 34.0, 51.0, 176.0, F),
    r("PGA", "8-iron", 118.0, 17.8, 8078.0, 33.0, 51.0, 164.0, H),
    r("PGA", "9-iron", 112.0, 20.0, 8793.0, 32.0, 52.0, 152.0, F),
    r("PGA", "PW", 104.0, 23.7, 9316.0, 32.0, 52.0, 142.0, H),
    r("LPGA", "Driver", 143.0, 12.6, 2506.0, 26.0, 36.0, 223.0, H),
    r("LPGA", "3-wood", 135.0, 11.6, 2595.0, 25.0, 38.0, 200.0, F),
    r("LPGA", "5-wood", 130.0, 12.3, 4320.0, 25.0, 43.0, 189.0, H),
    r("LPGA", "Hybrid", 125.0, 13.9, 4504.0, 25.0, 45.0, 178.0, F),
    r("LPGA", "4-iron", 118.0, 13.9, 4608.0, 25.0, 43.0, 175.0, H),
    r("LPGA", "5-iron", 114.0, 14.6, 4966.0, 25.0, 45.0, 166.0, F),
    r("LPGA", "6-iron", 111.0, 16.7, 5904.0, 25.0, 46.0, 155.0, H),
    r("LPGA", "7-iron", 106.0, 18.5, 6630.0, 26.0, 47.0, 143.0, F),
    r("LPGA", "8-iron", 102.0, 20.8, 7413.0, 27.0, 47.0, 133.0, H),
    r("LPGA", "9-iron", 95.0, 23.5, 7605.0, 27.0, 48.0, 123.0, F),
    r("LPGA", "PW", 88.0, 25.2, 8465.0, 27.0, 48.0, 111.0, H),
    r("PGA-2019", "Driver", 167.0, 10.9, 2686.0, 32.0, 38.0, 275.0, H19),
    r("PGA-2019", "3-wood", 158.0, 9.2, 3655.0, 30.0, 43.0, 243.0, H19),
    r("PGA-2019", "7-iron", 120.0, 16.3, 7097.0, 32.0, 50.0, 172.0, H19),
    r("PGA-2019", "8-iron", 115.0, 18.1, 7998.0, 31.0, 50.0, 160.0, H19),
    r("PGA-2019", "9-iron", 109.0, 20.4, 8647.0, 30.0, 51.0, 148.0, H19),
    r("PGA-2019", "PW", 102.0, 24.2, 9304.0, 29.0, 52.0, 136.0, H19),
    r("LPGA-2019", "Driver", 140.0, 13.2, 2611.0, 25.0, 37.0, 218.0, H19),
    r("LPGA-2019", "3-wood", 132.0, 11.2, 2704.0, 23.0, 39.0, 195.0, H19),
    r("LPGA-2019", "5-iron", 112.0, 14.8, 5081.0, 23.0, 45.0, 161.0, H19),
];

pub fn rows(set: Set) -> Vec<RefShot> {
    TRACKMAN.iter().copied().filter(|r| r.set == set).collect()
}

/// Simulation cross-checks independent of TrackMan [S], atmosphere USGA standard [M].
pub struct SimCheck {
    pub name: &'static str,
    pub ball_mph: f64,
    pub launch_deg: f64,
    pub spin_rpm: f64,
    pub carry_yd: Option<f64>,
    pub total_yd: Option<f64>,
    pub land_speed_mph: Option<f64>,
    pub land_deg: Option<f64>,
    pub land_spin_rpm: Option<f64>,
}

pub const SIM_CHECKS: [SimCheck; 3] = [
    SimCheck {
        name: "USGA ODS launch (R04)",
        ball_mph: 180.0,
        launch_deg: 10.0,
        spin_rpm: 2520.0,
        carry_yd: None,
        total_yd: None,
        land_speed_mph: Some(66.0),
        land_deg: Some(36.0),
        land_spin_rpm: Some(1950.0),
    },
    SimCheck {
        name: "R&A R07 167/10.9/2686",
        ball_mph: 167.0,
        launch_deg: 10.9,
        spin_rpm: 2686.0,
        carry_yd: Some(272.0),
        total_yd: Some(291.0),
        land_speed_mph: None,
        land_deg: None,
        land_spin_rpm: None,
    },
    SimCheck {
        name: "R&A R07 140/13.2/2611",
        ball_mph: 140.0,
        launch_deg: 13.2,
        spin_rpm: 2611.0,
        carry_yd: Some(223.0),
        total_yd: Some(244.0),
        land_speed_mph: None,
        land_deg: None,
        land_spin_rpm: None,
    },
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_sizes() {
        assert_eq!(rows(Set::Fit).len(), 11);
        assert_eq!(rows(Set::HeldOut).len(), 12);
        assert_eq!(rows(Set::HeldOut2019).len(), 9);
    }
}
