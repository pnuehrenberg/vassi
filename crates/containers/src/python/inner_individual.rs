//! `InnerIndividual`: the four states of `Individual` as one type for the Python classes.

use std::collections::BTreeMap;
use std::sync::Arc;

use ndarray::ArcArray2;
use pyo3::prelude::*;
use tabular_intervals::{Integer, IntervalTable};
use trajectory::{Quantized, TrajectoryView};

use columnar_store::{CategoricalDtype, ColumnSlice, F64};
use postural_features::window::Aggregation;

use crate::annotation::{Annotated, AnnotationState, Gaps, HasAnnotations, Labels, Raw};
use crate::any_extractor::AnyExtractor;
use crate::category_config::CategoryConfig;
use crate::element::{Element, HasMetadata, HasMetadataExt, Individual};
use crate::error::{Error, Result};
use crate::model::Model;
use crate::observations::Observations;
use crate::prediction::{HasPredictions, Predicted, TimestampLimit, Unpredicted};
use crate::sample_description::{Describable, SampleDescription};

use super::extractor::IdTypes;

/// Run `$body` with the value of any variant.
macro_rules! individual_dispatch_all {
    ($self:expr, $binding:ident => $body:expr) => {
        match $self {
            InnerIndividual::Raw($binding) => $body,
            InnerIndividual::Annotated($binding) => $body,
            InnerIndividual::Predicted($binding) => $body,
            InnerIndividual::AnnotatedPredicted($binding) => $body,
        }
    };
}

/// Run `$body` with the value of an annotated variant, else return `$err`.
macro_rules! individual_dispatch_annotated {
    ($self:expr, $binding:ident => $body:expr, $err:expr) => {
        match $self {
            InnerIndividual::Annotated($binding) => $body,
            InnerIndividual::AnnotatedPredicted($binding) => $body,
            _ => Err($err),
        }
    };
}

/// Run `$body` with the value of a predicted variant, else return `$err`.
macro_rules! individual_dispatch_predicted {
    ($self:expr, $binding:ident => $body:expr, $err:expr) => {
        match $self {
            InnerIndividual::Predicted($binding) => $body,
            InnerIndividual::AnnotatedPredicted($binding) => $body,
            _ => Err($err),
        }
    };
}

pub(crate) enum InnerIndividual {
    Raw(Individual<Raw, Unpredicted>),
    Annotated(Individual<Annotated, Unpredicted>),
    Predicted(Individual<Raw, Predicted>),
    AnnotatedPredicted(Individual<Annotated, Predicted>),
}

impl InnerIndividual {
    pub(crate) fn trajectory(&self) -> &TrajectoryView<Quantized> {
        individual_dispatch_all!(self, inner => inner.trajectory())
    }

    pub(crate) fn num_samples(&self) -> usize {
        individual_dispatch_all!(self, inner => inner.num_samples())
    }

    pub(crate) fn describe(&self) -> SampleDescription {
        individual_dispatch_all!(self, inner => inner.describe())
    }

    /// The types of its ids, `None` if it was created without a group.
    pub(crate) fn id_types(&self) -> Option<IdTypes<'_>> {
        individual_dispatch_all!(self, inner => IdTypes::of_element(inner))
    }

    pub(crate) fn variant_name(&self) -> &'static str {
        match self {
            InnerIndividual::Raw(_) => "Individual",
            InnerIndividual::Annotated(_) => "AnnotatedIndividual",
            InnerIndividual::Predicted(_) => "PredictedIndividual",
            InnerIndividual::AnnotatedPredicted(_) => "AnnotatedPredictedIndividual",
        }
    }
}

impl InnerIndividual {
    pub(crate) fn with_annotations_and_gaps(
        &self,
        raw_observations: &IntervalTable<Integer>,
        category_config: Arc<CategoryConfig>,
        gaps: Gaps,
    ) -> Result<InnerIndividual> {
        match self {
            InnerIndividual::Raw(inner) => Ok(InnerIndividual::Annotated(
                inner.with_annotations_and_gaps(raw_observations, category_config, gaps)?,
            )),
            InnerIndividual::Annotated(inner) => Ok(InnerIndividual::Annotated(
                inner.with_annotations_and_gaps(raw_observations, category_config, gaps)?,
            )),
            InnerIndividual::Predicted(inner) => Ok(InnerIndividual::AnnotatedPredicted(
                inner.with_annotations_and_gaps(raw_observations, category_config, gaps)?,
            )),
            InnerIndividual::AnnotatedPredicted(inner) => Ok(InnerIndividual::AnnotatedPredicted(
                inner.with_annotations_and_gaps(raw_observations, category_config, gaps)?,
            )),
        }
    }

    pub(crate) fn with_predictions(
        &self,
        y_proba: ArcArray2<f64>,
        category_config: Arc<CategoryConfig>,
    ) -> Result<InnerIndividual> {
        match self {
            InnerIndividual::Raw(inner) => Ok(InnerIndividual::Predicted(
                inner.with_predictions(y_proba, category_config)?,
            )),
            InnerIndividual::Annotated(inner) => Ok(InnerIndividual::AnnotatedPredicted(
                inner.with_predictions(y_proba, category_config)?,
            )),
            InnerIndividual::Predicted(inner) => Ok(InnerIndividual::Predicted(
                inner.with_predictions(y_proba, category_config)?,
            )),
            InnerIndividual::AnnotatedPredicted(inner) => Ok(InnerIndividual::AnnotatedPredicted(
                inner.with_predictions(y_proba, category_config)?,
            )),
        }
    }

    pub(crate) fn predict(
        &self,
        model: &impl Model,
        extractor: &AnyExtractor,
        category_config: Arc<CategoryConfig>,
    ) -> Result<InnerIndividual> {
        match self {
            InnerIndividual::Raw(inner) => Ok(InnerIndividual::Predicted(inner.predict(
                model,
                extractor,
                category_config,
            )?)),
            InnerIndividual::Annotated(inner) => Ok(InnerIndividual::AnnotatedPredicted(
                inner.predict(model, extractor, category_config)?,
            )),
            InnerIndividual::Predicted(inner) => Ok(InnerIndividual::Predicted(inner.predict(
                model,
                extractor,
                category_config,
            )?)),
            InnerIndividual::AnnotatedPredicted(inner) => Ok(InnerIndividual::AnnotatedPredicted(
                inner.predict(model, extractor, category_config)?,
            )),
        }
    }
}

impl InnerIndividual {
    pub(crate) fn y(&self) -> std::result::Result<Labels<'_>, Error> {
        individual_dispatch_annotated!(
            self, inner => Ok(inner.y()),
            Error::UnannotatedContainer
        )
    }

    pub(crate) fn annotation_category_config(
        &self,
    ) -> std::result::Result<&Arc<CategoryConfig>, Error> {
        individual_dispatch_annotated!(
            self, inner => Ok(inner.category_config()),
            Error::UnannotatedContainer
        )
    }

    pub(crate) fn annotations(&self) -> std::result::Result<&Observations, Error> {
        individual_dispatch_annotated!(
            self, inner => Ok(inner.annotations()),
            Error::UnannotatedContainer
        )
    }

    pub(crate) fn annotated_description(
        &self,
    ) -> Result<(&Arc<CategoryConfig>, SampleDescription)> {
        individual_dispatch_annotated!(
            self, inner => Ok((inner.category_config(), inner.describe())),
            Error::UnannotatedContainer
        )
    }
}

impl InnerIndividual {
    pub(crate) fn y_pred(
        &self,
    ) -> std::result::Result<Option<ColumnSlice<'_, CategoricalDtype>>, Error> {
        individual_dispatch_predicted!(
            self, inner => Ok(inner.y_pred()),
            Error::NotDiscretized
        )
    }

    pub(crate) fn y_proba(&self) -> std::result::Result<ColumnSlice<'_, F64>, Error> {
        individual_dispatch_predicted!(
            self, inner => Ok(inner.y_proba()),
            Error::NotDiscretized
        )
    }

    pub(crate) fn prediction_category_config(
        &self,
    ) -> std::result::Result<&Arc<CategoryConfig>, Error> {
        individual_dispatch_predicted!(
            self, inner => Ok(inner.prediction_category_config()),
            Error::NotDiscretized
        )
    }

    pub(crate) fn predictions(&self) -> std::result::Result<&Observations, Error> {
        individual_dispatch_predicted!(
            self, inner => inner.predictions(),
            Error::NotDiscretized
        )
    }

    pub(crate) fn predicted_description(
        &self,
    ) -> Result<(&Arc<CategoryConfig>, SampleDescription)> {
        individual_dispatch_predicted!(
            self, inner => Ok((inner.prediction_category_config(), inner.describe_predictions()?)),
            Error::NotDiscretized
        )
    }

    pub(crate) fn smooth(
        &self,
        window_size: usize,
        mode: Aggregation,
    ) -> PyResult<InnerIndividual> {
        match self {
            InnerIndividual::Predicted(inner) => Ok(InnerIndividual::Predicted(
                inner.smooth(window_size, mode).map_err(PyErr::from)?,
            )),
            InnerIndividual::AnnotatedPredicted(inner) => Ok(InnerIndividual::AnnotatedPredicted(
                inner.smooth(window_size, mode).map_err(PyErr::from)?,
            )),
            _ => Err(pyo3::exceptions::PyValueError::new_err("not predicted")),
        }
    }

    pub(crate) fn smooth_with<'py>(
        &self,
        py: Python<'py>,
        dispatcher: super::conversions::SmoothingDispatcher<'py>,
    ) -> PyResult<InnerIndividual> {
        match self {
            InnerIndividual::Predicted(inner) => Ok(InnerIndividual::Predicted(
                smooth_with_inner_individual(py, inner, dispatcher)?,
            )),
            InnerIndividual::AnnotatedPredicted(inner) => Ok(InnerIndividual::AnnotatedPredicted(
                smooth_with_inner_individual(py, inner, dispatcher)?,
            )),
            _ => Err(pyo3::exceptions::PyValueError::new_err("not predicted")),
        }
    }

    pub(crate) fn discretize(
        &self,
        thresholds: Option<BTreeMap<String, f64>>,
    ) -> PyResult<InnerIndividual> {
        match self {
            InnerIndividual::Predicted(inner) => Ok(InnerIndividual::Predicted(
                inner.discretize(thresholds.as_ref()).map_err(PyErr::from)?,
            )),
            InnerIndividual::AnnotatedPredicted(inner) => Ok(InnerIndividual::AnnotatedPredicted(
                inner.discretize(thresholds.as_ref()).map_err(PyErr::from)?,
            )),
            _ => Err(pyo3::exceptions::PyValueError::new_err("not predicted")),
        }
    }

    pub(crate) fn clean_predictions(
        &self,
        max_gap: Option<&TimestampLimit>,
        min_duration: Option<&TimestampLimit>,
    ) -> PyResult<InnerIndividual> {
        match self {
            InnerIndividual::Predicted(inner) => Ok(InnerIndividual::Predicted(
                inner
                    .clean_predictions(max_gap, min_duration)
                    .map_err(PyErr::from)?,
            )),
            InnerIndividual::AnnotatedPredicted(inner) => Ok(InnerIndividual::AnnotatedPredicted(
                inner
                    .clean_predictions(max_gap, min_duration)
                    .map_err(PyErr::from)?,
            )),
            _ => Err(pyo3::exceptions::PyValueError::new_err("not predicted")),
        }
    }
}

impl InnerIndividual {
    pub(crate) fn f1_score_timestamps(
        &self,
        zero_division: f64,
        ignore: &[String],
    ) -> Result<Vec<f64>> {
        match self {
            InnerIndividual::AnnotatedPredicted(inner) => {
                inner.f1_score_timestamps(zero_division, ignore)
            }
            _ => Err(Error::NotDiscretized),
        }
    }

    pub(crate) fn f1_score_annotations(
        &self,
        zero_division: f64,
        ignore: &[String],
    ) -> Result<Vec<f64>> {
        match self {
            InnerIndividual::AnnotatedPredicted(inner) => {
                inner.f1_score_annotations(zero_division, ignore)
            }
            _ => Err(Error::NotDiscretized),
        }
    }

    pub(crate) fn f1_score_predictions(
        &self,
        zero_division: f64,
        ignore: &[String],
    ) -> Result<Vec<f64>> {
        match self {
            InnerIndividual::AnnotatedPredicted(inner) => {
                inner.f1_score_predictions(zero_division, ignore)
            }
            _ => Err(Error::NotDiscretized),
        }
    }

    pub(crate) fn confusion_timestamps(&self, ignore: &[String]) -> Result<crate::ConfusionCounts> {
        match self {
            InnerIndividual::AnnotatedPredicted(inner) => inner.confusion_timestamps(ignore),
            _ => Err(Error::NotDiscretized),
        }
    }

    pub(crate) fn confusion_annotations(
        &self,
        ignore: &[String],
    ) -> Result<crate::ConfusionCounts> {
        match self {
            InnerIndividual::AnnotatedPredicted(inner) => inner.confusion_annotations(ignore),
            _ => Err(Error::NotDiscretized),
        }
    }

    pub(crate) fn confusion_predictions(
        &self,
        ignore: &[String],
    ) -> Result<crate::ConfusionCounts> {
        match self {
            InnerIndividual::AnnotatedPredicted(inner) => inner.confusion_predictions(ignore),
            _ => Err(Error::NotDiscretized),
        }
    }

    pub(crate) fn annotations_with_predicted_category(&self) -> Result<&crate::Observations> {
        match self {
            InnerIndividual::AnnotatedPredicted(inner) => {
                inner.annotations_with_predicted_category()
            }
            _ => Err(Error::NotDiscretized),
        }
    }

    pub(crate) fn predictions_with_true_category(&self) -> Result<&crate::Observations> {
        match self {
            InnerIndividual::AnnotatedPredicted(inner) => inner.predictions_with_true_category(),
            _ => Err(Error::NotDiscretized),
        }
    }
}

fn smooth_with_inner_individual<'py, A>(
    py: Python<'py>,
    elem: &Individual<A, Predicted>,
    dispatcher: super::conversions::SmoothingDispatcher<'py>,
) -> PyResult<Individual<A, Predicted>>
where
    A: AnnotationState,
{
    use super::conversions::{LazyElementKey, SingleElementKey, apply_smoothing_dispatcher};

    let py_y_proba_2d = columnar_store::python::convert::column_slice_to_numpy(
        py,
        elem.metadata(),
        &columnar_store::ColumnKey::new("y_proba"),
    )?;

    let row_offsets = vec![0_usize];
    let lazy_keys: Box<dyn LazyElementKey> = Box::new(SingleElementKey);

    let closure = apply_smoothing_dispatcher(py, dispatcher, py_y_proba_2d, row_offsets, lazy_keys);

    elem.smooth_with(closure).map_err(PyErr::from)
}
