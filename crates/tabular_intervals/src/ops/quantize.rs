use columnar_store::utils::greatest_common_denominator;

use crate::error::{Error, Result};
use crate::ops::helpers::copy_columns_filtered;
use crate::table::{IntervalTable, START_KEY, STOP_KEY};
use crate::types::{Float, Integer};

/// The first value that is not a whole number.
pub(crate) fn first_fractional(values: &[f64]) -> Option<f64> {
    values.iter().copied().find(|v| *v != v.round())
}

/// Validate that all values are finite (no infinity).
/// NaN is already rejected at IntervalTable construction time.
fn validate_finite(values: &[f64]) -> Result<()> {
    debug_assert!(
        values.iter().all(|v| !v.is_nan()),
        "NaN should be rejected at IntervalTable construction"
    );
    if values.iter().any(|v| v.is_infinite()) {
        return Err(Error::NonFiniteValue);
    }
    Ok(())
}

/// Validate a conversion factor given by the caller.
fn validate_factor(factor: f64) -> Result<()> {
    if factor.is_finite() && factor > 0.0 {
        Ok(())
    } else {
        Err(Error::InvalidFactor(factor))
    }
}

/// Check that a boundary divided by the factor is a whole number.
///
/// The tolerance grows with the rounding error of the boundary, of the factor
/// and of the division. A quarter step is the limit, which keeps neighboring
/// steps apart.
fn is_whole(quotient: f64) -> bool {
    let rounding = 2.0 * f64::EPSILON * quotient.abs();
    (quotient - quotient.round()).abs() <= (1e-9 + rounding).min(0.25)
}

/// Infer the factor that puts every (finite) value on the integer grid.
fn infer_factor(values: &[f64]) -> Result<f64> {
    if first_fractional(values).is_none() {
        return Ok(1.0);
    }
    // 0 for values without a common divisor.
    let factor = greatest_common_denominator(values);
    if factor > 0.0 && values.iter().all(|value| is_whole(value / factor)) {
        Ok(factor)
    } else {
        Err(Error::NoCommonStep)
    }
}

/// Validate that dividing by factor produces exact integers in the i64 range.
fn validate_conversion(values: &[f64], factor: f64) -> Result<()> {
    // 2^63, the first value above the range. i64::MAX has no exact f64.
    const UPPER: f64 = -(i64::MIN as f64);
    for &value in values {
        let quantized = value / factor;
        if !(-UPPER..UPPER).contains(&quantized) {
            return Err(Error::QuantizedOutOfRange { value, factor });
        }
        if !is_whole(quantized) {
            return Err(Error::PrecisionLoss { value, factor });
        }
    }
    Ok(())
}

/// Quantize: convert IntervalTable<Float> to IntervalTable<Integer>.
pub(crate) fn quantize_impl(
    table: &IntervalTable<Float>,
    factor: Option<f64>,
) -> Result<(IntervalTable<Integer>, f64)> {
    if let Some(factor) = factor {
        validate_factor(factor)?;
    }

    let starts = table.start();
    let stops = table.stop();
    validate_finite(&starts)?;
    validate_finite(&stops)?;

    let all_values: Vec<f64> = starts.iter().chain(stops.iter()).copied().collect();
    let conversion_factor = match factor {
        Some(factor) => factor,
        None => infer_factor(&all_values)?,
    };
    validate_conversion(&all_values, conversion_factor)?;

    let int_starts: Vec<i64> = starts
        .iter()
        .map(|&v| (v / conversion_factor).round() as i64)
        .collect();
    let int_stops: Vec<i64> = stops
        .iter()
        .map(|&v| (v / conversion_factor).round() as i64)
        .collect();

    let base = IntervalTable::<Integer>::new(int_starts, int_stops)?;
    let result = copy_columns_filtered(table.view(), base, |k| k == START_KEY || k == STOP_KEY)?;

    Ok((result, conversion_factor))
}

/// Dequantize: convert IntervalTable<Integer> to IntervalTable<Float>.
pub(crate) fn dequantize_impl(
    table: &IntervalTable<Integer>,
    factor: f64,
) -> Result<IntervalTable<Float>> {
    validate_factor(factor)?;

    let starts = table.start();
    let stops = table.stop();
    let float_starts: Vec<f64> = starts.iter().map(|&v| v as f64 * factor).collect();
    let float_stops: Vec<f64> = stops.iter().map(|&v| v as f64 * factor).collect();

    let base = IntervalTable::<Float>::new(float_starts, float_stops)?;
    copy_columns_filtered(table.view(), base, |k| k == START_KEY || k == STOP_KEY)
}

#[cfg(test)]
mod tests {
    use super::*;

    // --- first_fractional ---

    #[test]
    fn first_fractional_finds_the_first_value_between_integers() {
        assert_eq!(first_fractional(&[1.0, 2.5, 3.5]), Some(2.5));
        assert_eq!(first_fractional(&[0.0, 2.0, f64::INFINITY]), None);
        assert_eq!(first_fractional(&[]), None);
    }

    // --- validate_finite ---

    #[test]
    fn validate_finite_ok() {
        assert!(validate_finite(&[1.0, 2.0, 3.0]).is_ok());
    }

    #[test]
    fn validate_finite_infinity() {
        assert!(matches!(
            validate_finite(&[1.0, f64::INFINITY]),
            Err(Error::NonFiniteValue)
        ));
    }

    #[test]
    fn validate_finite_neg_infinity() {
        assert!(matches!(
            validate_finite(&[f64::NEG_INFINITY]),
            Err(Error::NonFiniteValue)
        ));
    }

    #[test]
    fn validate_finite_empty() {
        assert!(validate_finite(&[]).is_ok());
    }

    // --- validate_conversion ---

    #[test]
    fn validate_conversion_exact() {
        assert!(validate_conversion(&[0.0, 0.25, 0.5, 0.75, 1.0], 0.25).is_ok());
    }

    #[test]
    fn validate_conversion_lossy() {
        assert!(matches!(
            validate_conversion(&[0.5], 0.3),
            Err(Error::PrecisionLoss { value: 0.5, .. })
        ));
    }

    #[test]
    fn validate_conversion_empty() {
        assert!(validate_conversion(&[], 0.5).is_ok());
    }
}
