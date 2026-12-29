use columnar_store::utils::{convergent_denominators, gcd_u64, lcm_u64};

use crate::error::{Error, Result};

/// Largest deviation from a grid position that counts as on the grid, in steps.
///
/// Timestamps in seconds with 6 decimals stay within it up to 100 rows per second.
pub(crate) const GRID_TOLERANCE: f64 = 1e-4;

/// Returns [`Error::DuplicateTimestamps`] for the first row that repeats a timestamp.
pub fn validate_timestamps(timestamps: impl IntoIterator<Item = f64>) -> Result<()> {
    let mut seen = std::collections::HashMap::new();
    for (row, t) in timestamps.into_iter().enumerate() {
        // Adding 0.0 turns -0.0 into 0.0.
        let timestamp = t + 0.0;
        if let Some(earlier) = seen.insert(timestamp.to_bits(), row) {
            return Err(Error::DuplicateTimestamps {
                timestamp,
                rows: [earlier, row],
            });
        }
    }
    Ok(())
}

/// Allowance for the float rounding of values up to `magnitude`: four times the
/// float resolution there.
pub(crate) fn float_rounding(magnitude: f64) -> f64 {
    4.0 * f64::EPSILON * magnitude.abs()
}

/// How far a timestamp may lie from its grid position, in steps.
///
/// `position` is a timestamp divided by the timestep; its sign does not matter.
/// The float resolution at that position widens the tolerance of 1e-4 steps.
/// A quarter step is the limit, which keeps neighboring positions apart.
pub fn grid_tolerance(position: f64) -> f64 {
    widened_tolerance(GRID_TOLERANCE, position)
}

/// [`grid_tolerance`] for another `tolerance` than [`GRID_TOLERANCE`].
pub(crate) fn widened_tolerance(tolerance: f64, position: f64) -> f64 {
    (tolerance + float_rounding(position)).min(0.25)
}

/// Whether `value` is greater than zero and finite.
pub(crate) fn is_positive_and_finite(value: f64) -> bool {
    value > 0.0 && value.is_finite()
}

/// Whether `value` lies within `tolerance` of a whole number.
pub fn is_whole(value: f64, tolerance: f64) -> bool {
    (value - value.round()).abs() <= tolerance
}

/// The fractions that approximate `x` better and better, from the simplest one on.
pub(crate) fn rational_approximations(x: f64) -> impl Iterator<Item = f64> {
    convergent_denominators(x).map(move |denominator| {
        let denominator = denominator as f64;
        (x * denominator).round() / denominator
    })
}

/// Numerator and denominator of the best rational approximation of `x`, with a
/// denominator of at most 10 million.
///
/// The numerator is a whole number.
/// Returns `None` for non-finite values (NaN, +Inf, -Inf).
fn rational_approximation(x: f64) -> Option<(f64, u64)> {
    let denominator = convergent_denominators(x).last()?;
    Some(((x * denominator as f64).round(), denominator))
}

/// Greatest common divisor of values, via their rational approximations.
///
/// Holds the divisor of the numerators and the least common multiple of the
/// denominators.
#[derive(Debug, Clone)]
pub struct GcdAccumulator {
    /// Zero until a value differs from zero.
    numerator: u64,
    denominator: u64,
}

impl GcdAccumulator {
    /// Create an accumulator without values, whose result is 1.
    pub fn new() -> Self {
        Self {
            numerator: 0,
            denominator: 1,
        }
    }

    /// Update the accumulator with a new value.
    ///
    /// Non-finite values (NaN, +Inf, -Inf) are silently skipped.
    ///
    /// Returns [`Error::NoCommonTimestep`] where the numerator or the common
    /// denominator exceeds `u64::MAX`, and keeps the accumulated divisor.
    pub fn update(&mut self, value: f64) -> Result<()> {
        if let Some((numerator, denominator)) = rational_approximation(value.abs()) {
            if numerator >= u64::MAX as f64 {
                return Err(Error::NoCommonTimestep);
            }
            self.denominator =
                lcm_u64(self.denominator, denominator).ok_or(Error::NoCommonTimestep)?;
            self.numerator = gcd_u64(numerator as u64, self.numerator);
        }
        Ok(())
    }

    /// Get the current divisor, or the reciprocal of the denominator where every
    /// value is zero.
    pub fn result(&self) -> f64 {
        self.numerator.max(1) as f64 / self.denominator as f64
    }
}

impl Default for GcdAccumulator {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_no_duplicates() {
        assert!(validate_timestamps([1.0, 2.0, 3.0]).is_ok());
    }

    #[test]
    fn validate_with_duplicates() {
        let duplicate = |timestamp, rows| Err(Error::DuplicateTimestamps { timestamp, rows });
        assert_eq!(validate_timestamps([1.0, 2.0, 2.0]), duplicate(2.0, [1, 2]));
        assert_eq!(
            validate_timestamps([0.0, 1.0, -0.0]),
            duplicate(0.0, [0, 2])
        );
    }

    #[test]
    fn validate_empty() {
        assert!(validate_timestamps([]).is_ok());
    }

    #[test]
    fn grid_tolerance_widens_with_the_distance_from_zero() {
        assert_eq!(grid_tolerance(0.0), 1e-4);
        for position in [2f64.powi(40), -(2f64.powi(40))] {
            assert_eq!(grid_tolerance(position), 1e-4 + 2f64.powi(-10));
        }
        for position in [1e18, -1e18] {
            assert_eq!(grid_tolerance(position), 0.25);
        }
    }

    #[test]
    fn gcd_accumulator_incremental() {
        let mut acc = GcdAccumulator::new();
        acc.update(0.5).expect("update");
        acc.update(1.0).expect("update");
        acc.update(1.5).expect("update");
        let result = acc.result();
        assert!((result - 0.5).abs() < 1e-10);
    }

    #[test]
    fn gcd_accumulator_default() {
        let acc = GcdAccumulator::default();
        assert!((acc.result() - 1.0).abs() < 1e-10);
    }

    #[test]
    fn gcd_accumulator_accepts_large_values() {
        let mut acc = GcdAccumulator::new();
        acc.update(94205.625).expect("update");
        acc.update(663855333333333.4).expect("update");
        assert_eq!(acc.result(), 0.375);
    }

    #[test]
    fn gcd_accumulator_counts_numerators() {
        for (values, divisor) in [
            (vec![0.8, 1.2], 0.4),
            (vec![1.0, 1.5], 0.5),
            (vec![2.0, 0.0, 4.0], 2.0),
            (vec![0.0], 1.0),
        ] {
            let mut acc = GcdAccumulator::new();
            for &value in &values {
                acc.update(value).expect("update");
            }
            assert_eq!(acc.result(), divisor, "{values:?}");
        }
    }

    #[test]
    fn gcd_accumulator_refuses_a_numerator_beyond_u64() {
        let mut acc = GcdAccumulator::new();
        acc.update(0.5).expect("update");
        assert_eq!(acc.update(1e20), Err(Error::NoCommonTimestep));
        assert_eq!(acc.result(), 0.5);
    }

    #[test]
    fn gcd_accumulator_skips_non_finite() {
        let mut acc = GcdAccumulator::new();
        acc.update(0.5).expect("update");
        acc.update(f64::INFINITY).expect("update");
        acc.update(f64::NAN).expect("update");
        acc.update(1.0).expect("update");
        assert!((acc.result() - 0.5).abs() < 1e-10);
    }
}
