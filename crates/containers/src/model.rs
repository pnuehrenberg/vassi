use ndarray::{Array2, ArrayView2};

use crate::error::{Error, Result};

/// A classifier in the manner of scikit-learn, except that `fit` returns a new
/// model.
pub trait Model: Clone {
    /// An unfitted copy with the same parameters and this random state.
    fn with_random_state(&self, seed: u32) -> Result<Self>;
    fn fit(&self, x: ArrayView2<f64>, y: &[u8], sample_weight: Option<&[f64]>) -> Result<Self>;
    fn predict_proba(&self, x: ArrayView2<f64>) -> Result<Array2<f64>>;
    fn is_fitted(&self) -> bool;
}

/// The codes below `n_categories` that `y` lacks, in ascending order.
pub(crate) fn missing_codes(y: &[u8], n_categories: usize) -> Vec<u8> {
    let mut present = vec![false; n_categories];
    for &code in y {
        if let Some(slot) = present.get_mut(code as usize) {
            *slot = true;
        }
    }
    present
        .iter()
        .enumerate()
        .filter(|&(_, &drawn)| !drawn)
        .map(|(code, _)| code as u8)
        .collect()
}

/// Check that every code in `y` is below `n_categories`. `argument` names the
/// parameter in the message.
pub(crate) fn validate_codes_in_range(
    y: &[u8],
    n_categories: usize,
    argument: &'static str,
) -> Result<()> {
    match y.iter().copied().max() {
        Some(max_code) if max_code as usize >= n_categories => Err(Error::CategoryCodeOutOfRange {
            argument,
            code: max_code,
            n_categories,
        }),
        _ => Ok(()),
    }
}

/// The weight `n_samples / (n_categories * count[c])` for each sample, as
/// `compute_sample_weight("balanced", y)` of scikit-learn gives it if `y` holds
/// all categories.
///
/// `n_categories` also counts categories that `y` lacks.
pub fn compute_balanced_weights(y: &[u8], n_categories: usize) -> Result<Vec<f64>> {
    validate_codes_in_range(y, n_categories, "y")?;
    if y.is_empty() {
        return Ok(vec![]);
    }
    let n_samples = y.len();
    let mut counts = vec![0usize; n_categories];
    for &code in y {
        counts[code as usize] += 1;
    }
    let n_samples_f = n_samples as f64;
    Ok(y.iter()
        .map(|&code| n_samples_f / (n_categories as f64 * counts[code as usize] as f64))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_code_is_missing() {
        assert!(missing_codes(&[0, 1, 2, 0, 1], 3).is_empty());
    }

    #[test]
    fn no_code_of_a_single_category_is_missing() {
        assert!(missing_codes(&[0, 0, 0], 1).is_empty());
    }

    #[test]
    fn validate_all_present_empty_draw_covers_nothing() {
        assert_eq!(missing_codes(&[], 2), vec![0, 1]);
    }

    #[test]
    fn validate_missing_code_below_the_maximum() {
        assert_eq!(missing_codes(&[0, 2, 2], 3), vec![1]);
    }

    #[test]
    fn validate_missing_top_declared_code() {
        assert_eq!(missing_codes(&[0, 0, 1, 1], 3), vec![2]);
    }

    #[test]
    fn validate_multiple_missing() {
        assert_eq!(missing_codes(&[0, 3], 4), vec![1, 2]);
    }

    #[test]
    fn validate_ignores_a_code_at_or_above_the_declared_count() {
        assert_eq!(missing_codes(&[0, 5], 2), vec![1]);
    }

    #[test]
    fn balanced_weights_uniform() {
        let y = [0, 0, 0, 1, 1, 1, 2, 2, 2];
        let w = compute_balanced_weights(&y, 3).unwrap();
        assert_eq!(w.len(), 9);
        for &wi in &w {
            assert!((wi - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn balanced_weights_imbalanced() {
        let y = [0, 1, 1, 1];
        let w = compute_balanced_weights(&y, 2).unwrap();
        assert!((w[0] - 2.0).abs() < 1e-12);
        assert!((w[1] - 2.0 / 3.0).abs() < 1e-12);
        assert!((w[2] - 2.0 / 3.0).abs() < 1e-12);
        assert!((w[3] - 2.0 / 3.0).abs() < 1e-12);
    }

    #[test]
    fn balanced_weights_empty() {
        assert!(compute_balanced_weights(&[], 3).unwrap().is_empty());
    }

    #[test]
    fn balanced_weights_use_the_declared_count_not_the_observed_maximum() {
        let y = [0, 1, 1, 1];
        let w = compute_balanced_weights(&y, 3).unwrap();
        assert!((w[0] - 4.0 / 3.0).abs() < 1e-12, "{w:?}");
        for &wi in &w[1..] {
            assert!((wi - 4.0 / 9.0).abs() < 1e-12, "{w:?}");
        }
        let from_observed_maximum = compute_balanced_weights(&y, 2).unwrap();
        assert_ne!(w, from_observed_maximum);
    }

    #[test]
    fn balanced_weights_reject_a_code_at_or_above_the_declared_count() {
        let err = compute_balanced_weights(&[0, 1, 2], 2).unwrap_err();
        match err {
            Error::CategoryCodeOutOfRange {
                argument,
                code,
                n_categories,
            } => {
                assert_eq!(argument, "y");
                assert_eq!(code, 2);
                assert_eq!(n_categories, 2);
            }
            _ => panic!("expected CategoryCodeOutOfRange, got {err:?}"),
        }
    }

    #[test]
    fn balanced_weights_accept_a_gap_below_the_maximum() {
        let unsampled_top_code = [0u8, 0, 1, 1, 2, 2];
        let unsampled_middle_code = [0u8, 0, 2, 2, 3, 3];
        let expected = compute_balanced_weights(&unsampled_top_code, 4).unwrap();
        let with_gap = compute_balanced_weights(&unsampled_middle_code, 4).unwrap();
        assert_eq!(with_gap, expected);
        for &weight in &with_gap {
            assert!((weight - 0.75).abs() < 1e-12, "{with_gap:?}");
        }
    }

    #[test]
    fn balanced_weights_zero_categories_is_an_error_not_a_panic() {
        let err = compute_balanced_weights(&[0], 0).unwrap_err();
        assert!(matches!(err, Error::CategoryCodeOutOfRange { .. }));
    }
}
