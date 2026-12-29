use std::sync::Arc;

use columnar_store::{CategoricalDtype, ColumnBuffer, ColumnSlice, F64};
use ndarray::ArcArray2;

use crate::annotation::{Annotated, AnnotationState};
use crate::category_config::CategoryConfig;
use crate::element::{Dyad, HasMetadata, HasMetadataExt, Individual};
use crate::error::Result;
use crate::prediction::{
    HasPredictions, Predicted, PredictionState, Unpredicted, predict_and_rebuild,
    proba_from_caller, y_pred_from_metadata, y_proba_from_metadata,
};

use super::Dataset;

impl<A: AnnotationState> HasPredictions for Dataset<Individual<A, Predicted>, A, Predicted> {
    fn y_proba(&self) -> ColumnSlice<'_, F64> {
        y_proba_from_metadata(self.metadata())
    }

    fn y_pred(&self) -> Option<ColumnSlice<'_, CategoricalDtype>> {
        y_pred_from_metadata(self.metadata())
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

impl<A: AnnotationState> HasPredictions for Dataset<Dyad<A, Predicted>, A, Predicted> {
    fn y_proba(&self) -> ColumnSlice<'_, F64> {
        y_proba_from_metadata(self.metadata())
    }

    fn y_pred(&self) -> Option<ColumnSlice<'_, CategoricalDtype>> {
        y_pred_from_metadata(self.metadata())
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

impl<A: AnnotationState> Dataset<Individual<A, Unpredicted>, A, Unpredicted> {
    /// Take a probability matrix of shape `(num_samples, n_categories)` as the
    /// predictions. Earlier predictions are replaced.
    pub fn with_predictions(
        &self,
        y_proba: ArcArray2<f64>,
        category_config: Arc<CategoryConfig>,
    ) -> Result<Dataset<Individual<A, Predicted>, A, Predicted>> {
        let buf = proba_from_caller(y_proba, self.num_samples(), &category_config)?;
        self.with_predictions_from_buffer(buf, category_config)
    }

    pub(crate) fn with_predictions_from_buffer(
        &self,
        proba_buf: ColumnBuffer<f64>,
        category_config: Arc<CategoryConfig>,
    ) -> Result<Dataset<Individual<A, Predicted>, A, Predicted>> {
        let pred = category_config.clone();
        predict_and_rebuild(self, proba_buf, category_config, |elem, metadata| {
            elem.with_state(metadata, elem.annotation_config.clone(), pred.clone())
        })
    }
}

impl<A: AnnotationState> Dataset<Dyad<A, Unpredicted>, A, Unpredicted> {
    /// Take a probability matrix of shape `(num_samples, n_categories)` as the
    /// predictions. Earlier predictions are replaced.
    pub fn with_predictions(
        &self,
        y_proba: ArcArray2<f64>,
        category_config: Arc<CategoryConfig>,
    ) -> Result<Dataset<Dyad<A, Predicted>, A, Predicted>> {
        let buf = proba_from_caller(y_proba, self.num_samples(), &category_config)?;
        self.with_predictions_from_buffer(buf, category_config)
    }

    pub(crate) fn with_predictions_from_buffer(
        &self,
        proba_buf: ColumnBuffer<f64>,
        category_config: Arc<CategoryConfig>,
    ) -> Result<Dataset<Dyad<A, Predicted>, A, Predicted>> {
        let pred = category_config.clone();
        predict_and_rebuild(self, proba_buf, category_config, |elem, metadata| {
            elem.with_state(metadata, elem.annotation_config.clone(), pred.clone())
        })
    }
}

impl<A: AnnotationState> Dataset<Individual<A, Predicted>, A, Predicted> {
    /// Take a probability matrix of shape `(num_samples, n_categories)` as the
    /// predictions. Earlier predictions are replaced.
    pub fn with_predictions(
        &self,
        y_proba: ArcArray2<f64>,
        category_config: Arc<CategoryConfig>,
    ) -> Result<Dataset<Individual<A, Predicted>, A, Predicted>> {
        let buf = proba_from_caller(y_proba, self.num_samples(), &category_config)?;
        self.with_predictions_from_buffer(buf, category_config)
    }

    pub(crate) fn with_predictions_from_buffer(
        &self,
        proba_buf: ColumnBuffer<f64>,
        category_config: Arc<CategoryConfig>,
    ) -> Result<Dataset<Individual<A, Predicted>, A, Predicted>> {
        let pred = category_config.clone();
        predict_and_rebuild(self, proba_buf, category_config, |elem, metadata| {
            elem.with_state(metadata, elem.annotation_config.clone(), pred.clone())
        })
    }
}

impl<A: AnnotationState> Dataset<Dyad<A, Predicted>, A, Predicted> {
    /// Take a probability matrix of shape `(num_samples, n_categories)` as the
    /// predictions. Earlier predictions are replaced.
    pub fn with_predictions(
        &self,
        y_proba: ArcArray2<f64>,
        category_config: Arc<CategoryConfig>,
    ) -> Result<Dataset<Dyad<A, Predicted>, A, Predicted>> {
        let buf = proba_from_caller(y_proba, self.num_samples(), &category_config)?;
        self.with_predictions_from_buffer(buf, category_config)
    }

    pub(crate) fn with_predictions_from_buffer(
        &self,
        proba_buf: ColumnBuffer<f64>,
        category_config: Arc<CategoryConfig>,
    ) -> Result<Dataset<Dyad<A, Predicted>, A, Predicted>> {
        let pred = category_config.clone();
        predict_and_rebuild(self, proba_buf, category_config, |elem, metadata| {
            elem.with_state(metadata, elem.annotation_config.clone(), pred.clone())
        })
    }
}

macro_rules! impl_dataset_predict {
    ($elem:ident, $pred_state:ty) => {
        impl<A: AnnotationState> Dataset<$elem<A, $pred_state>, A, $pred_state> {
            pub fn predict(
                &self,
                model: &impl crate::model::Model,
                extractor: &impl crate::extractor::Extractor<$elem<A, $pred_state>>,
                category_config: Arc<CategoryConfig>,
            ) -> Result<Dataset<$elem<A, Predicted>, A, Predicted>> {
                let buf = crate::prediction::extract_and_predict(
                    self,
                    model,
                    extractor as &dyn crate::extractor::Extractor<$elem<A, $pred_state>>,
                    category_config.dtype().len(),
                )?;
                self.with_predictions_from_buffer(buf, category_config)
            }
        }
    };
}
impl_dataset_predict!(Individual, Unpredicted);
impl_dataset_predict!(Individual, Predicted);
impl_dataset_predict!(Dyad, Unpredicted);
impl_dataset_predict!(Dyad, Predicted);

crate::group::impl_scoring_methods!(
    Dataset<Individual<Annotated, Predicted>, Annotated, Predicted>
);
crate::group::impl_scoring_methods!(Dataset<Dyad<Annotated, Predicted>, Annotated, Predicted>);
