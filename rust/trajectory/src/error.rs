//! Input validation errors.

use std::fmt;

#[derive(Debug, Clone, PartialEq)]
pub struct InputError {
    pub field: String,
    pub message: String,
}

impl InputError {
    pub fn new(field: &str, message: impl Into<String>) -> Self {
        Self {
            field: field.to_string(),
            message: message.into(),
        }
    }
}

impl fmt::Display for InputError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "invalid input `{}`: {}", self.field, self.message)
    }
}

impl std::error::Error for InputError {}

/// Reject NaN/inf and values outside `[lo, hi]`.
pub fn check_range(
    field: &str,
    value: f64,
    lo: f64,
    hi: f64,
    unit: &str,
) -> Result<(), InputError> {
    if !value.is_finite() {
        return Err(InputError::new(
            field,
            format!("must be a finite number, got {value}"),
        ));
    }
    if value < lo || value > hi {
        return Err(InputError::new(
            field,
            format!("{value} {unit} is outside the supported range {lo} to {hi} {unit}"),
        ));
    }
    Ok(())
}
