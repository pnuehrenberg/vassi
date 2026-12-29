//! Training of a model: rows are drawn and checked, then weighted and fitted.

use std::sync::Arc;

use rand::Rng;

use crate::category_config::CategoryConfig;
use crate::error::{Error, Result};
use crate::model::{compute_balanced_weights, missing_codes, validate_codes_in_range};
use crate::sampling::SampleWeighting;

/// The configuration of each target, in order.
pub(crate) type Configs = Vec<Arc<CategoryConfig>>;

/// The seeds for the training of one model. numpy and scikit-learn take 32 bits.
pub(crate) struct Seeds {
    pub(crate) model: u32,
    pub(crate) draw: u32,
}

impl Seeds {
    pub(crate) fn next(rng: &mut impl Rng) -> Self {
        Self {
            model: rng.next_u32(),
            draw: rng.next_u32(),
        }
    }
}

/// The training of a model on a dataset of type `T`.
pub(crate) trait Training<T> {
    /// Checked training rows.
    type Sample;
    type Model;

    /// Draw rows of `train` and check them.
    fn draw(&self, train: &T, seed: u32) -> Result<(Self::Sample, Configs)>;

    /// Weight the rows and fit a copy of the model to them.
    fn fit(
        &self,
        sample: Self::Sample,
        configs: &[Arc<CategoryConfig>],
        seed: u32,
    ) -> Result<Self::Model>;

    /// Draw rows of `data` and fit a copy of the model to them. Returns it with
    /// the configurations of the rows.
    fn train(&self, data: &T, rng: &mut impl Rng) -> Result<(Self::Model, Configs)> {
        let seeds = Seeds::next(rng);
        let (sample, configs) = self.draw(data, seeds.draw)?;
        let fitted = self.fit(sample, &configs, seeds.model)?;
        Ok((fitted, configs))
    }
}

/// Fail if the drawn labels of one target have a code past its categories or
/// leave out one of them. Most classifiers fit such labels and return a narrower
/// probability matrix.
pub(crate) fn check_drawn_labels(labels: &[u8], config: &CategoryConfig) -> Result<()> {
    let n_categories = config.dtype().len();
    validate_codes_in_range(labels, n_categories, "y")?;
    let missing = missing_codes(labels, n_categories);
    if missing.is_empty() {
        return Ok(());
    }
    let name = |&code: &u8| config.categories()[usize::from(code)].clone();
    Err(Error::DrawnRowsLack {
        categories: missing.iter().map(name).collect(),
    })
}

/// The weight of each drawn label of one target, `None` without weighting.
pub(crate) fn weights_of_labels(
    labels: &[u8],
    config: &Arc<CategoryConfig>,
    weighting: SampleWeighting<'_>,
) -> Result<Option<Vec<f64>>> {
    match weighting {
        SampleWeighting::Unweighted => Ok(None),
        SampleWeighting::Balanced => {
            compute_balanced_weights(labels, config.dtype().len()).map(Some)
        }
        SampleWeighting::Custom(weighting) => {
            let weights = weighting.weigh(labels, config)?;
            if weights.len() != labels.len() {
                return Err(Error::WeightCountMismatch {
                    labels: labels.len(),
                    weights: weights.len(),
                });
            }
            Ok(Some(weights))
        }
    }
}
