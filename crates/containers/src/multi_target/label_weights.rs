//! Sample weights for a label matrix with one column per target.

use ndarray::{Array2, ArrayView1, ArrayView2};

use crate::error::{Error, Result};
use crate::model::compute_balanced_weights;

/// The codes of the labels that are not NaN.
pub(super) fn labeled_codes(labels: ArrayView1<'_, f32>) -> Result<Vec<u8>> {
    let labeled = labels.iter().filter(|label| !label.is_nan());
    labeled
        .map(|&label| {
            let code = label as u8;
            if f32::from(code) == label {
                Ok(code)
            } else {
                Err(Error::InvalidLabel { label })
            }
        })
        .collect()
}

/// The matrix with the weights in `by_column`, which has one per label of a column,
/// and with 0 where `y` is NaN.
pub(super) fn weight_matrix(y: ArrayView2<'_, f32>, by_column: Vec<Vec<f64>>) -> Array2<f64> {
    let mut weights = Array2::zeros(y.dim());
    let columns = weights.columns_mut().into_iter().zip(y.columns());
    for ((mut cells, labels), of_labels) in columns.zip(by_column) {
        let cells = cells.iter_mut().zip(labels);
        let labeled = cells.filter(|(_, label)| !label.is_nan());
        for ((cell, _), weight) in labeled.zip(of_labels) {
            *cell = weight;
        }
    }
    weights
}

/// [`compute_balanced_weights`] of the labels in each column of `y`, and 0 where `y`
/// is NaN. `n_categories` has one entry per column.
pub fn compute_balanced_label_weights(
    y: ArrayView2<'_, f32>,
    n_categories: &[usize],
) -> Result<Array2<f64>> {
    if n_categories.len() != y.ncols() {
        return Err(Error::CategoryCountMismatch {
            counts: n_categories.len(),
            columns: y.ncols(),
        });
    }
    let columns = y.columns().into_iter().zip(n_categories).enumerate();
    let by_column = columns.map(|(column, (labels, &n_categories))| {
        labeled_codes(labels)
            .and_then(|codes| compute_balanced_weights(&codes, n_categories))
            .map_err(|error| error.in_column(column))
    });
    Ok(weight_matrix(y, by_column.collect::<Result<_>>()?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    const UNLABELED: f32 = f32::NAN;

    #[test]
    fn each_column_is_weighted_by_its_labels() {
        let y = array![
            [0.0, UNLABELED, 1.0],
            [1.0, UNLABELED, UNLABELED],
            [1.0, UNLABELED, 0.0],
            [1.0, UNLABELED, 1.0],
            [UNLABELED, UNLABELED, 1.0]
        ];
        let third = 2.0 / 3.0;
        let expected = array![
            [2.0, 0.0, 4.0 / 9.0],
            [third, 0.0, 0.0],
            [third, 0.0, 4.0 / 3.0],
            [third, 0.0, 4.0 / 9.0],
            [0.0, 0.0, 4.0 / 9.0]
        ];
        let weights = compute_balanced_label_weights(y.view(), &[2, 2, 3]).unwrap();
        let mut differences = (&weights - &expected).into_iter();
        assert!(differences.all(|d| d.abs() < 1e-12), "{weights}");
    }

    #[test]
    fn an_error_names_the_column() {
        let y = array![[0.0, 1.0], [UNLABELED, 2.0]];
        let error = |n_categories: &[usize]| {
            compute_balanced_label_weights(y.view(), n_categories)
                .unwrap_err()
                .to_string()
        };
        assert_eq!(
            error(&[2]),
            "n_categories has the length 1, but y has 2 columns: column 1 of y has no entry"
        );
        assert_eq!(
            error(&[2, 3, 2]),
            "n_categories has the length 3, but y has 2 columns: y has no column 2"
        );
        assert!(error(&[2, 2]).starts_with("column 1: y contains category code 2"));
    }
}
