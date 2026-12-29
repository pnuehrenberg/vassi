/// Greatest common divisor. The one of 0 and `a` is `a`.
pub fn gcd_u64(a: u64, b: u64) -> u64 {
    if b == 0 { a } else { gcd_u64(b, a % b) }
}

/// Least common multiple, `None` where it exceeds `u64::MAX`.
pub fn lcm_u64(a: u64, b: u64) -> Option<u64> {
    if a == 0 || b == 0 {
        Some(0)
    } else {
        (a / gcd_u64(a, b)).checked_mul(b)
    }
}

/// Denominators, up to 10 million, of the fractions that approximate `x` better and
/// better: the convergents of its continued fraction.
///
/// Empty for non-finite values (NaN, +Inf, -Inf).
pub fn convergent_denominators(x: f64) -> impl Iterator<Item = u64> {
    let limit: u64 = 10_000_000;
    let mut previous: u64 = 1;
    let mut denominator: u64 = 0;
    let mut rest = x.is_finite().then_some(x.abs());
    std::iter::from_fn(move || {
        let value = rest?;
        let whole = value.floor();
        let next = (whole as u64)
            .saturating_mul(denominator)
            .saturating_add(previous);
        if next > limit {
            return None;
        }
        (previous, denominator) = (denominator, next);
        let fraction = value - whole;
        rest = (fraction >= 1e-15).then(|| 1.0 / fraction);
        Some(next)
    })
    .take(64)
}

/// Smallest common divisor, relative to the largest value that is not whole:
/// 256 times the float resolution.
///
/// Close to the float resolution, any value is a whole multiple of the divisor
/// by chance.
const SMALLEST_DIVISOR: f64 = 256.0 * f64::EPSILON;

/// A common divisor of float values via rational approximation: one over the
/// least common multiple of their denominators. For `[1.5, 4.5]` this is 0.5.
///
/// Non-finite values (NaN, +Inf, -Inf) are skipped. Returns 0 for no values, and
/// where the values have no common divisor that their float resolution can tell.
pub fn greatest_common_denominator(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }

    let common_denom = values
        .iter()
        .filter_map(|&value| convergent_denominators(value).last())
        .try_fold(1, lcm_u64);
    let largest = values
        .iter()
        .filter(|value| value.is_finite() && value.fract() != 0.0)
        .fold(0.0, |largest: f64, value| largest.max(value.abs()));
    common_denom
        .map(|denom| 1.0 / denom as f64)
        .filter(|divisor| *divisor >= SMALLEST_DIVISOR * largest)
        .unwrap_or(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    // --- greatest_common_denominator ---

    #[test]
    fn gcd_integer_values() {
        let result = greatest_common_denominator(&[2.0, 4.0, 6.0]);
        assert!((result - 1.0).abs() < 1e-10);
    }

    #[test]
    fn gcd_fractional_values() {
        let result = greatest_common_denominator(&[0.5, 1.0, 1.5]);
        assert!((result - 0.5).abs() < 1e-10);
    }

    #[test]
    fn gcd_single_value() {
        let result = greatest_common_denominator(&[0.25]);
        assert!((result - 0.25).abs() < 1e-10);
    }

    #[test]
    fn gcd_empty() {
        assert_eq!(greatest_common_denominator(&[]), 0.0);
    }

    #[test]
    fn gcd_without_a_common_step_is_zero() {
        let roots = [2.0, 3.0, 5.0, 7.0, 11.0, 13.0].map(f64::sqrt);
        assert_eq!(greatest_common_denominator(&roots), 0.0);
    }

    #[test]
    fn gcd_below_the_float_resolution_is_zero() {
        // The larger one is 2^51 and 2^46 times the divisor of the two.
        for values in [[20000.0, 30000.0], [2.0, 7.0]] {
            let values = values.map(f64::sqrt);
            assert_eq!(greatest_common_denominator(&values), 0.0);
        }
    }

    #[test]
    fn gcd_of_large_values() {
        assert_eq!(greatest_common_denominator(&[1e17, 0.5]), 0.5);
        assert_eq!(greatest_common_denominator(&[1e6 + 0.001, 0.25]), 0.001);
    }

    #[test]
    fn gcd_of_a_value_too_large_for_its_fraction_is_zero() {
        assert_eq!(greatest_common_denominator(&[237964627.092]), 0.0);
    }

    #[test]
    fn gcd_repeated_value() {
        assert_eq!(greatest_common_denominator(&[0.5; 3]), 0.5);
    }

    // --- convergent_denominators ---

    #[test]
    fn convergent_denominators_end_at_the_best_approximation() {
        let denominators = |x: f64| convergent_denominators(x).collect::<Vec<_>>();
        assert_eq!(denominators(0.5), [1, 2]);
        assert_eq!(denominators(-1.75), [1, 1, 4]);
        assert_eq!(denominators(0.0), [1]);
        assert_eq!(denominators(std::f64::consts::PI)[..4], [1, 7, 106, 113]);
    }

    #[test]
    fn convergent_denominators_of_non_finite_values_are_empty() {
        for x in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            assert_eq!(convergent_denominators(x).next(), None);
        }
    }

    // --- lcm_u64 ---

    #[test]
    fn lcm_of_zero_and_of_large_values() {
        assert_eq!(lcm_u64(0, 0), Some(0));
        assert_eq!(lcm_u64(4, 6), Some(12));
        assert_eq!(lcm_u64(u64::MAX, 2), None);
    }

    // --- non-finite values ---

    #[test]
    fn gcd_skips_non_finite() {
        let values = [0.5, f64::INFINITY, f64::NAN, 1.0];
        assert_eq!(greatest_common_denominator(&values), 0.5);
    }

    #[test]
    fn gcd_all_non_finite() {
        let values = [f64::INFINITY, f64::NAN];
        assert_eq!(greatest_common_denominator(&values), 1.0);
    }
}
