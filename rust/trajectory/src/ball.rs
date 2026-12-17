//! Ball properties (RESEARCH.md 5.1, 5.4).

use serde::{Deserialize, Serialize};

use crate::error::{check_range, InputError};

/// Ball physical properties. The default is the Rules-of-Golf limit ball
/// (45.93 g, 42.67 mm) [S]. No brand presets: public data do not support them.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Ball {
    pub mass_kg: f64,
    pub diameter_m: f64,
    /// Moment of inertia, kg m^2. `None` = uniform sphere 0.4 m R^2 (8.36e-6 for the default ball).
    /// Only affects bounce and roll.
    pub moment_of_inertia_kg_m2: Option<f64>,
    /// Drag multiplier `k_D` (data support about +-3% between ball models).
    pub drag_multiplier: f64,
    /// Lift multiplier `k_L` (data support about +-8% between ball models).
    pub lift_multiplier: f64,
}

impl Default for Ball {
    fn default() -> Self {
        Self {
            mass_kg: 0.04593,
            diameter_m: 0.04267,
            moment_of_inertia_kg_m2: None,
            drag_multiplier: 1.0,
            lift_multiplier: 1.0,
        }
    }
}

impl Ball {
    pub fn radius(&self) -> f64 {
        0.5 * self.diameter_m
    }
    pub fn area(&self) -> f64 {
        std::f64::consts::PI * self.diameter_m * self.diameter_m / 4.0
    }
    pub fn moment_of_inertia(&self) -> f64 {
        self.moment_of_inertia_kg_m2
            .unwrap_or(0.4 * self.mass_kg * self.radius() * self.radius())
    }
    /// Dimensionless inertia `k = I / (m R^2)` (0.4 for a uniform sphere).
    pub fn inertia_ratio(&self) -> f64 {
        self.moment_of_inertia() / (self.mass_kg * self.radius() * self.radius())
    }

    pub fn validate(&self) -> Result<(), InputError> {
        check_range("ball.mass", self.mass_kg, 0.03, 0.06, "kg")?;
        check_range("ball.diameter", self.diameter_m, 0.040, 0.046, "m")?;
        check_range("ball.drag_multiplier", self.drag_multiplier, 0.5, 1.5, "")?;
        check_range("ball.lift_multiplier", self.lift_multiplier, 0.5, 1.5, "")?;
        if self.moment_of_inertia_kg_m2.is_some() {
            check_range(
                "ball.moment_of_inertia (as I/(m R^2))",
                self.inertia_ratio(),
                0.3,
                0.6,
                "",
            )?;
        }
        Ok(())
    }
}
