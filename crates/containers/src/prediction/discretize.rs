use std::collections::BTreeMap;

use ndarray::{ArrayView2, Axis};

use crate::category_config::{CategoryConfig, encode_category};
use crate::error::{Error, Result};
use columnar_store::{CategoricalDtype, CollectionView, ColumnBuffer, ColumnSlice, F64, TypedKey};

#[inline(always)]
pub(crate) fn argmax_first_wins(values: &[f64]) -> u8 {
    debug_assert!(!values.is_empty());
    let mut best_j = 0u8;
    let mut best_val = values[0];
    for (j, &val) in values.iter().enumerate().skip(1) {
        if val > best_val {
            best_val = val;
            best_j = j as u8;
        }
    }
    best_j
}

/// Write the code of the most probable category of each row to `buf`. A tie goes
/// to the lowest code.
///
/// A probability below the threshold of its category counts as 0. A row with
/// zeros only is background.
pub(crate) fn discretize_into(
    y_proba: ArrayView2<f64>,
    background_code: u8,
    thresholds: Option<&BTreeMap<u8, f64>>,
    buf: &mut ColumnBuffer<u8>,
) -> Result<()> {
    match thresholds {
        None => {
            for row in y_proba.axis_iter(Axis(0)) {
                let slice = row.as_slice().expect("contiguous row");
                buf.push(argmax_first_wins(slice))?;
            }
        }
        Some(thresh_map) => {
            let n_categories = y_proba.ncols();
            let bg = background_code as usize;
            let mut masked = vec![0.0f64; n_categories];

            for row in y_proba.axis_iter(Axis(0)) {
                let slice = row.as_slice().expect("contiguous row");
                masked.copy_from_slice(slice);

                for (&cat_code, &threshold) in thresh_map {
                    let j = cat_code as usize;
                    if j < n_categories && masked[j] < threshold {
                        masked[j] = 0.0;
                    }
                }

                if masked.iter().all(|&v| v == 0.0) {
                    masked[bg] = 1.0;
                }

                buf.push(argmax_first_wins(&masked))?;
            }
        }
    }
    Ok(())
}

/// `None` before `discretize`.
pub(crate) fn y_pred_from_metadata(
    metadata: &CollectionView,
) -> Option<ColumnSlice<'_, CategoricalDtype>> {
    let key = TypedKey::<CategoricalDtype>::new("y_pred");
    metadata.column(&key).ok()
}

pub(crate) fn y_proba_from_metadata(metadata: &CollectionView) -> ColumnSlice<'_, F64> {
    let key = TypedKey::<F64>::new("y_proba");
    metadata
        .column(&key)
        .expect("metadata was built with a 'y_proba' column")
}

/// The thresholds by category code. They have to be finite.
pub(crate) fn encode_thresholds(
    thresholds: Option<&BTreeMap<String, f64>>,
    category_config: &CategoryConfig,
) -> Result<Option<BTreeMap<u8, f64>>> {
    thresholds
        .map(|t| {
            t.iter()
                .map(|(name, &val)| {
                    let code = encode_category(category_config.dtype(), "thresholds", name)?;
                    if !val.is_finite() {
                        return Err(Error::NonFiniteThreshold {
                            label: name.clone(),
                            value: val,
                        });
                    }
                    Ok((code, val))
                })
                .collect::<Result<BTreeMap<u8, f64>>>()
        })
        .transpose()
}
