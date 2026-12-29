use std::sync::Arc;

use ndarray::Array2;

use crate::category_config::CategoryConfig;
use crate::element::Element;
use crate::error::Result;
use crate::extractor::Extractor;

/// Draws training data from an annotated container.
///
/// `random_state` is the seed of the draw. numpy and scikit-learn take seeds of
/// 32 bits.
pub trait SamplingFunction<C, E: Element> {
    fn sample(
        &self,
        container: &C,
        extractor: &dyn Extractor<E>,
        random_state: u32,
    ) -> Result<(Array2<f64>, Vec<u8>, Arc<CategoryConfig>)>;
}

/// Weights drawn training samples, with one weight per label.
///
/// `category_config` is the configuration of the draw. It gives the names of the
/// codes in `labels` and also lists categories that the draw lacks.
pub trait WeightingFunction {
    fn weigh(&self, labels: &[u8], category_config: &Arc<CategoryConfig>) -> Result<Vec<f64>>;
}

/// How the training samples that are drawn for a model are weighted.
#[derive(Clone, Copy)]
pub enum SampleWeighting<'a> {
    Unweighted,
    /// The weights of `compute_balanced_weights`.
    Balanced,
    Custom(&'a dyn WeightingFunction),
}
