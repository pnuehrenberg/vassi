use std::sync::Arc;

use ndarray::ArcArray2;

use crate::annotation::{Annotated, AnnotationState};
use crate::category_config::CategoryConfig;
use crate::element::{Dyad, HasMetadata, HasMetadataExt, Individual};
use crate::error::Result;
use columnar_store::{CategoricalDtype, CollectionView, ColumnBuffer, ColumnSlice, F64};

use super::discretize::{y_pred_from_metadata, y_proba_from_metadata};
use super::postprocessing::{PredictedElement, metadata_with_proba, proba_from_caller};
use super::{HasPredictions, Predicted, PredictionState, Unpredicted};

macro_rules! impl_with_predictions {
    ($ty:ident, $pred_state:ty) => {
        impl<A: AnnotationState> $ty<A, $pred_state> {
            /// Take a probability matrix of shape `(num_samples, n_categories)` as
            /// the predictions. Earlier predictions are replaced.
            pub fn with_predictions(
                &self,
                y_proba: ArcArray2<f64>,
                category_config: Arc<CategoryConfig>,
            ) -> Result<$ty<A, Predicted>> {
                let buf = proba_from_caller(y_proba, self.num_samples(), &category_config)?;
                self.with_predictions_from_buffer(buf, category_config)
            }

            pub(crate) fn with_predictions_from_buffer(
                &self,
                proba_buf: ColumnBuffer<f64>,
                category_config: Arc<CategoryConfig>,
            ) -> Result<$ty<A, Predicted>> {
                let metadata = metadata_with_proba(self, proba_buf, &category_config)?;
                Ok(self.with_state(metadata, self.annotation_config.clone(), category_config))
            }
        }
    };
}
impl_with_predictions!(Individual, Unpredicted);
impl_with_predictions!(Individual, Predicted);
impl_with_predictions!(Dyad, Unpredicted);
impl_with_predictions!(Dyad, Predicted);

macro_rules! impl_predict {
    ($ty:ident, $pred_state:ty) => {
        impl<A: AnnotationState> $ty<A, $pred_state> {
            pub fn predict(
                &self,
                model: &impl crate::model::Model,
                extractor: &impl crate::extractor::Extractor<Self>,
                category_config: Arc<CategoryConfig>,
            ) -> Result<$ty<A, Predicted>> {
                let buf = crate::prediction::extract_and_predict(
                    self,
                    model,
                    extractor as &dyn crate::extractor::Extractor<Self>,
                    category_config.dtype().len(),
                )?;
                self.with_predictions_from_buffer(buf, category_config)
            }
        }
    };
}
impl_predict!(Individual, Unpredicted);
impl_predict!(Individual, Predicted);
impl_predict!(Dyad, Unpredicted);
impl_predict!(Dyad, Predicted);

macro_rules! impl_has_predictions {
    ($ty:ident) => {
        impl<A: AnnotationState> HasPredictions for $ty<A, Predicted> {
            fn y_pred(&self) -> Option<ColumnSlice<'_, CategoricalDtype>> {
                y_pred_from_metadata(self.metadata())
            }
            fn y_proba(&self) -> ColumnSlice<'_, F64> {
                y_proba_from_metadata(self.metadata())
            }
            fn prediction_category_config(&self) -> &Arc<CategoryConfig> {
                &self.prediction_config
            }
            fn prediction_cache(&self) -> &<Predicted as PredictionState>::Cache {
                &self.prediction_cache
            }
            fn prediction_assignment_cache(&self) -> &<Predicted as PredictionState>::Cache {
                &self.prediction_assignment_cache
            }
        }
    };
}
impl_has_predictions!(Individual);
impl_has_predictions!(Dyad);

macro_rules! impl_predicted_element {
    ($ty:ident) => {
        impl<A: AnnotationState> PredictedElement for $ty<A, Predicted> {
            fn with_metadata(&self, metadata: CollectionView) -> Self {
                self.with_state(
                    metadata,
                    self.annotation_config.clone(),
                    self.prediction_config.clone(),
                )
            }
        }
    };
}
impl_predicted_element!(Individual);
impl_predicted_element!(Dyad);

crate::group::impl_scoring_methods!(Individual<Annotated, Predicted>);
crate::group::impl_scoring_methods!(Dyad<Annotated, Predicted>);
