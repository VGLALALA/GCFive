//! Markerless golf ball spin from a few timestamped camera images.
//!
//! Pipeline, one call to [`measure::measure`]:
//! 1. [`locate`]: fit the ball's 3D centre to its outline in each image.
//! 2. [`feature`]: turn each ball image into a map of "how much does this spot look like a
//!    dimple centre", using a dimple template re-shaded for the light at that spot. The map
//!    lives on the sphere in world axes, so the viewing-angle change of a moving ball is
//!    removed by construction.
//! 3. [`estimate`]: find the single angular velocity that aligns the maps of all frames.
//! 4. [`measure`]: split it into backspin, sidespin and rifle spin.
//!
//! World frame as in `golf_trajectory`: `x` downrange, `y` to the golfer's left, `z` up, SI.
//! [`synth`] renders balls with known spin for testing.

pub mod camera;
pub mod estimate;
pub mod feature;
pub mod image;
pub mod locate;
pub mod measure;
pub mod rot;
pub mod synth;

pub use camera::Camera;
pub use image::Gray;
pub use measure::{measure, Config, Frame, SpinResult};

/// Radius of a regulation golf ball, m.
pub const BALL_RADIUS_M: f64 = 0.021_335;

#[derive(Debug, Clone, PartialEq)]
pub enum SpinError {
    /// Unusable input (bad file, bad number, unknown camera).
    Input(String),
    /// The ball outline could not be fitted in a frame.
    Ball { frame: usize, reason: String },
    /// Fewer than two frames at different times.
    TooFewFrames,
}

impl std::fmt::Display for SpinError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Input(m) => write!(f, "invalid input: {m}"),
            Self::Ball { frame, reason } => write!(f, "frame {frame}: ball not found: {reason}"),
            Self::TooFewFrames => write!(f, "need at least two frames at different times"),
        }
    }
}

impl std::error::Error for SpinError {}
