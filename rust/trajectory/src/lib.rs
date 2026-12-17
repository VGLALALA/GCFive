//! Golf ball trajectory model: 3D flight, bounce and roll.
//!
//! Built from `RESEARCH.md` in this crate. Internal frame (SI units):
//! `x` downrange along the target line, `y` to the golfer's **left**, `z` up.
//! Every public output reports lateral values as **right positive**
//! (`lateral_right = -y`).
//!
//! Entry point: [`shot::simulate`] with a [`shot::ShotInput`].

pub mod aero;
pub mod atmosphere;
pub mod ball;
pub mod course;
pub mod error;
pub mod export;
pub mod fit;
pub mod flight;
pub mod ground;
pub mod launch;
pub mod ode;
pub mod plot;
pub mod reference;
pub mod shot;
pub mod spec;
pub mod units;
pub mod vec3;

pub use aero::{AeroParams, DragModel, FlagKind, RangeFlag};
pub use atmosphere::{AirState, Atmosphere, Pressure, Wind, WindProfile};
pub use ball::Ball;
pub use course::{Course, Surface};
pub use error::InputError;
pub use launch::{Launch, Spin};
pub use shot::{simulate, Metrics, Phase, ShotInput, ShotResult, SimOptions, Spacing, Waypoint};
pub use units::UnitSystem;
