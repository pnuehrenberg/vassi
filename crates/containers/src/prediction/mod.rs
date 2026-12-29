use std::fmt::Debug;
use std::sync::{Arc, OnceLock};

use crate::annotation::CacheAccess;
use crate::category_config::CategoryConfig;
use crate::element::{CacheKind, Container, HasMetadata};
use crate::error::Result;
use crate::observations::Observations;
use crate::sample_description::SampleDescription;
use columnar_store::{CategoricalDtype, ColumnSlice, F64};

pub(crate) mod clean;
pub(crate) mod discretize;
pub(crate) mod element;
pub(crate) mod observations;
pub(crate) mod overlap;
pub(crate) mod postprocessing;
pub(crate) mod priority;

#[cfg(test)]
mod tests;

pub use clean::TimestampLimit;
pub(crate) use discretize::{y_pred_from_metadata, y_proba_from_metadata};
pub(crate) use observations::container_to_predictions;
pub(crate) use postprocessing::{
    PredictedElement, discretize_container, extract_and_predict, metadata_with_codes,
    predict_and_rebuild, predict_elements, proba_blocks, proba_from_caller, rebuild_predicted,
    single,
};
pub(crate) use priority::materialize_priority;
pub use priority::{PredictionPriority, PriorityInput, PriorityLevel, PriorityScorer};

/// Whether elements and containers have predictions.
#[allow(private_bounds)]
pub trait PredictionState: Clone + Debug {
    type Config: Clone + Debug;
    type Cache: Default + CacheAccess;
}

#[derive(Clone, Debug)]
pub struct Unpredicted;
impl PredictionState for Unpredicted {
    type Config = ();
    type Cache = ();
}

#[derive(Clone, Debug)]
pub struct Predicted;
impl PredictionState for Predicted {
    type Config = Arc<CategoryConfig>;
    type Cache = OnceLock<Observations>;
}

pub trait HasPredictions: HasMetadata {
    fn y_pred(&self) -> Option<ColumnSlice<'_, CategoricalDtype>>;
    fn y_proba(&self) -> ColumnSlice<'_, F64>;
    fn prediction_category_config(&self) -> &Arc<CategoryConfig>;
    fn prediction_cache(&self) -> &<Predicted as PredictionState>::Cache;

    /// The prediction table with the annotation assigned to each interval.
    /// Reading the plain table does not run the matching.
    fn prediction_assignment_cache(&self) -> &<Predicted as PredictionState>::Cache;

    #[allow(private_bounds)]
    fn predictions(&self) -> Result<&Observations>
    where
        Self: Container + Sized,
    {
        if self.y_pred().is_none() {
            return Err(crate::error::Error::NotDiscretized);
        }
        Ok(self.prediction_cache().get_or_init(|| {
            let obs = container_to_predictions(self).expect("y_pred confirmed present");
            crate::observations::distribute_to_items(self, &obs, |item, item_obs| {
                item.distribute_observations(item_obs, CacheKind::Prediction)
            });
            obs
        }))
    }

    /// The runs of equal predicted labels, broken at every element.
    #[allow(private_bounds)]
    fn describe_predictions(&self) -> Result<SampleDescription>
    where
        Self: Container + Sized,
    {
        let y_pred = self.y_pred().ok_or(crate::error::Error::NotDiscretized)?;
        Ok(SampleDescription::from_element_categories(
            &y_pred,
            &self.element_sizes(),
        ))
    }
}
