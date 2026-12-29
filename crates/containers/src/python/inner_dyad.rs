//! `InnerDyad`: the four states of `Dyad` as one type for the Python classes.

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
use crate::element::{Dyad, Element, HasMetadata, HasMetadataExt};
use crate::error::{Error, Result};
use crate::model::Model;
use crate::observations::Observations;
use crate::prediction::{HasPredictions, Predicted, TimestampLimit, Unpredicted};
use crate::sample_description::{Describable, SampleDescription};

use super::extractor::IdTypes;

/// Run `$body` with the value of any variant.
macro_rules! dyad_dispatch_all {
    ($self:expr, $binding:ident => $body:expr) => {
        match $self {
            InnerDyad::Raw($binding) => $body,
            InnerDyad::Annotated($binding) => $body,
            InnerDyad::Predicted($binding) => $body,
            InnerDyad::AnnotatedPredicted($binding) => $body,
        }
    };
}

/// Run `$body` with the value of an annotated variant, else return `$err`.
macro_rules! dyad_dispatch_annotated {
    ($self:expr, $binding:ident => $body:expr, $err:expr) => {
        match $self {
            InnerDyad::Annotated($binding) => $body,
            InnerDyad::AnnotatedPredicted($binding) => $body,
            _ => Err($err),
        }
    };
}

/// Run `$body` with the value of a predicted variant, else return `$err`.
macro_rules! dyad_dispatch_predicted {
    ($self:expr, $binding:ident => $body:expr, $err:expr) => {
        match $self {
            InnerDyad::Predicted($binding) => $body,
            InnerDyad::AnnotatedPredicted($binding) => $body,
            _ => Err($err),
        }
    };
}

pub(crate) enum InnerDyad {
    Raw(Dyad<Raw, Unpredicted>),
    Annotated(Dyad<Annotated, Unpredicted>),
    Predicted(Dyad<Raw, Predicted>),
    AnnotatedPredicted(Dyad<Annotated, Predicted>),
}

impl InnerDyad {
    pub(crate) fn trajectory(&self) -> &TrajectoryView<Quantized> {
        dyad_dispatch_all!(self, inner => inner.trajectory())
    }

    pub(crate) fn trajectory_other(&self) -> &TrajectoryView<Quantized> {
        dyad_dispatch_all!(self, inner => inner.trajectory_other())
    }

    pub(crate) fn num_samples(&self) -> usize {
        dyad_dispatch_all!(self, inner => inner.num_samples())
    }

    pub(crate) fn describe(&self) -> SampleDescription {
        dyad_dispatch_all!(self, inner => inner.describe())
    }

    /// The types of its ids, `None` if it was created without a group.
    pub(crate) fn id_types(&self) -> Option<IdTypes<'_>> {
        dyad_dispatch_all!(self, inner => IdTypes::of_element(inner))
    }

    pub(crate) fn variant_name(&self) -> &'static str {
        match self {
            InnerDyad::Raw(_) => "Dyad",
            InnerDyad::Annotated(_) => "AnnotatedDyad",
            InnerDyad::Predicted(_) => "PredictedDyad",
            InnerDyad::AnnotatedPredicted(_) => "AnnotatedPredictedDyad",
        }
    }
}

impl InnerDyad {
    pub(crate) fn with_annotations_and_gaps(
        &self,
        raw_observations: &IntervalTable<Integer>,
        category_config: Arc<CategoryConfig>,
        gaps: Gaps,
    ) -> Result<InnerDyad> {
        match self {
            InnerDyad::Raw(inner) => Ok(InnerDyad::Annotated(inner.with_annotations_and_gaps(
                raw_observations,
                category_config,
                gaps,
            )?)),
            InnerDyad::Annotated(inner) => Ok(InnerDyad::Annotated(
                inner.with_annotations_and_gaps(raw_observations, category_config, gaps)?,
            )),
            InnerDyad::Predicted(inner) => Ok(InnerDyad::AnnotatedPredicted(
                inner.with_annotations_and_gaps(raw_observations, category_config, gaps)?,
            )),
            InnerDyad::AnnotatedPredicted(inner) => Ok(InnerDyad::AnnotatedPredicted(
                inner.with_annotations_and_gaps(raw_observations, category_config, gaps)?,
            )),
        }
    }

    pub(crate) fn with_predictions(
        &self,
        y_proba: ArcArray2<f64>,
        category_config: Arc<CategoryConfig>,
    ) -> Result<InnerDyad> {
        match self {
            InnerDyad::Raw(inner) => Ok(InnerDyad::Predicted(
                inner.with_predictions(y_proba, category_config)?,
            )),
            InnerDyad::Annotated(inner) => Ok(InnerDyad::AnnotatedPredicted(
                inner.with_predictions(y_proba, category_config)?,
            )),
            InnerDyad::Predicted(inner) => Ok(InnerDyad::Predicted(
                inner.with_predictions(y_proba, category_config)?,
            )),
            InnerDyad::AnnotatedPredicted(inner) => Ok(InnerDyad::AnnotatedPredicted(
                inner.with_predictions(y_proba, category_config)?,
            )),
        }
    }

    pub(crate) fn predict(
        &self,
        model: &impl Model,
        extractor: &AnyExtractor,
        category_config: Arc<CategoryConfig>,
    ) -> Result<InnerDyad> {
        match self {
            InnerDyad::Raw(inner) => Ok(InnerDyad::Predicted(inner.predict(
                model,
                extractor,
                category_config,
            )?)),
            InnerDyad::Annotated(inner) => Ok(InnerDyad::AnnotatedPredicted(inner.predict(
                model,
                extractor,
                category_config,
            )?)),
            InnerDyad::Predicted(inner) => Ok(InnerDyad::Predicted(inner.predict(
                model,
                extractor,
                category_config,
            )?)),
            InnerDyad::AnnotatedPredicted(inner) => Ok(InnerDyad::AnnotatedPredicted(
                inner.predict(model, extractor, category_config)?,
            )),
        }
    }
}

impl InnerDyad {
    pub(crate) fn y(&self) -> std::result::Result<Labels<'_>, Error> {
        dyad_dispatch_annotated!(
            self, inner => Ok(inner.y()),
            Error::UnannotatedContainer
        )
    }

    pub(crate) fn annotation_category_config(
        &self,
    ) -> std::result::Result<&Arc<CategoryConfig>, Error> {
        dyad_dispatch_annotated!(
            self, inner => Ok(inner.category_config()),
            Error::UnannotatedContainer
        )
    }

    pub(crate) fn annotations(&self) -> std::result::Result<&Observations, Error> {
        dyad_dispatch_annotated!(
            self, inner => Ok(inner.annotations()),
            Error::UnannotatedContainer
        )
    }

    pub(crate) fn annotated_description(
        &self,
    ) -> Result<(&Arc<CategoryConfig>, SampleDescription)> {
        dyad_dispatch_annotated!(
            self, inner => Ok((inner.category_config(), inner.describe())),
            Error::UnannotatedContainer
        )
    }
}

impl InnerDyad {
    pub(crate) fn y_pred(
        &self,
    ) -> std::result::Result<Option<ColumnSlice<'_, CategoricalDtype>>, Error> {
        dyad_dispatch_predicted!(
            self, inner => Ok(inner.y_pred()),
            Error::NotDiscretized
        )
    }

    pub(crate) fn y_proba(&self) -> std::result::Result<ColumnSlice<'_, F64>, Error> {
        dyad_dispatch_predicted!(
            self, inner => Ok(inner.y_proba()),
            Error::NotDiscretized
        )
    }

    pub(crate) fn prediction_category_config(
        &self,
    ) -> std::result::Result<&Arc<CategoryConfig>, Error> {
        dyad_dispatch_predicted!(
            self, inner => Ok(inner.prediction_category_config()),
            Error::NotDiscretized
        )
    }

    pub(crate) fn predictions(&self) -> std::result::Result<&Observations, Error> {
        dyad_dispatch_predicted!(
            self, inner => inner.predictions(),
            Error::NotDiscretized
        )
    }

    pub(crate) fn predicted_description(
        &self,
    ) -> Result<(&Arc<CategoryConfig>, SampleDescription)> {
        dyad_dispatch_predicted!(
            self, inner => Ok((inner.prediction_category_config(), inner.describe_predictions()?)),
            Error::NotDiscretized
        )
    }

    pub(crate) fn smooth(&self, window_size: usize, mode: Aggregation) -> PyResult<InnerDyad> {
        match self {
            InnerDyad::Predicted(inner) => Ok(InnerDyad::Predicted(
                inner.smooth(window_size, mode).map_err(PyErr::from)?,
            )),
            InnerDyad::AnnotatedPredicted(inner) => Ok(InnerDyad::AnnotatedPredicted(
                inner.smooth(window_size, mode).map_err(PyErr::from)?,
            )),
            _ => Err(pyo3::exceptions::PyValueError::new_err("not predicted")),
        }
    }

    pub(crate) fn smooth_with<'py>(
        &self,
        py: Python<'py>,
        dispatcher: super::conversions::SmoothingDispatcher<'py>,
    ) -> PyResult<InnerDyad> {
        match self {
            InnerDyad::Predicted(elem) => Ok(InnerDyad::Predicted(smooth_with_inner_dyad(
                py, elem, dispatcher,
            )?)),
            InnerDyad::AnnotatedPredicted(elem) => Ok(InnerDyad::AnnotatedPredicted(
                smooth_with_inner_dyad(py, elem, dispatcher)?,
            )),
            _ => Err(pyo3::exceptions::PyValueError::new_err("not predicted")),
        }
    }

    pub(crate) fn discretize(
        &self,
        thresholds: Option<BTreeMap<String, f64>>,
    ) -> PyResult<InnerDyad> {
        match self {
            InnerDyad::Predicted(inner) => Ok(InnerDyad::Predicted(
                inner.discretize(thresholds.as_ref()).map_err(PyErr::from)?,
            )),
            InnerDyad::AnnotatedPredicted(inner) => Ok(InnerDyad::AnnotatedPredicted(
                inner.discretize(thresholds.as_ref()).map_err(PyErr::from)?,
            )),
            _ => Err(pyo3::exceptions::PyValueError::new_err("not predicted")),
        }
    }

    pub(crate) fn clean_predictions(
        &self,
        max_gap: Option<&TimestampLimit>,
        min_duration: Option<&TimestampLimit>,
    ) -> PyResult<InnerDyad> {
        match self {
            InnerDyad::Predicted(inner) => Ok(InnerDyad::Predicted(
                inner
                    .clean_predictions(max_gap, min_duration)
                    .map_err(PyErr::from)?,
            )),
            InnerDyad::AnnotatedPredicted(inner) => Ok(InnerDyad::AnnotatedPredicted(
                inner
                    .clean_predictions(max_gap, min_duration)
                    .map_err(PyErr::from)?,
            )),
            _ => Err(pyo3::exceptions::PyValueError::new_err("not predicted")),
        }
    }
}

impl InnerDyad {
    pub(crate) fn f1_score_timestamps(
        &self,
        zero_division: f64,
        ignore: &[String],
    ) -> Result<Vec<f64>> {
        match self {
            InnerDyad::AnnotatedPredicted(inner) => {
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
            InnerDyad::AnnotatedPredicted(inner) => {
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
            InnerDyad::AnnotatedPredicted(inner) => {
                inner.f1_score_predictions(zero_division, ignore)
            }
            _ => Err(Error::NotDiscretized),
        }
    }

    pub(crate) fn confusion_timestamps(&self, ignore: &[String]) -> Result<crate::ConfusionCounts> {
        match self {
            InnerDyad::AnnotatedPredicted(inner) => inner.confusion_timestamps(ignore),
            _ => Err(Error::NotDiscretized),
        }
    }

    pub(crate) fn confusion_annotations(
        &self,
        ignore: &[String],
    ) -> Result<crate::ConfusionCounts> {
        match self {
            InnerDyad::AnnotatedPredicted(inner) => inner.confusion_annotations(ignore),
            _ => Err(Error::NotDiscretized),
        }
    }

    pub(crate) fn confusion_predictions(
        &self,
        ignore: &[String],
    ) -> Result<crate::ConfusionCounts> {
        match self {
            InnerDyad::AnnotatedPredicted(inner) => inner.confusion_predictions(ignore),
            _ => Err(Error::NotDiscretized),
        }
    }

    pub(crate) fn annotations_with_predicted_category(&self) -> Result<&crate::Observations> {
        match self {
            InnerDyad::AnnotatedPredicted(inner) => inner.annotations_with_predicted_category(),
            _ => Err(Error::NotDiscretized),
        }
    }

    pub(crate) fn predictions_with_true_category(&self) -> Result<&crate::Observations> {
        match self {
            InnerDyad::AnnotatedPredicted(inner) => inner.predictions_with_true_category(),
            _ => Err(Error::NotDiscretized),
        }
    }
}

fn smooth_with_inner_dyad<'py, A>(
    py: Python<'py>,
    elem: &Dyad<A, Predicted>,
    dispatcher: super::conversions::SmoothingDispatcher<'py>,
) -> PyResult<Dyad<A, Predicted>>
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
