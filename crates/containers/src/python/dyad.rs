//! The Python classes of a `Dyad`, one per combination of its two states.

use std::collections::BTreeMap;
use std::sync::Arc;

use pyo3::prelude::*;

use crate::annotation::{Annotated, Gaps, Raw};
use crate::element::Dyad;
use crate::prediction::{Predicted, TimestampLimit, Unpredicted};
use crate::shared_grid::off_shared_grid;

use super::conversions::{
    self, CategoryNames, counts_by_name, extract_proba_2d, intervals_to_py_list,
};
use super::extractor::build_extractor;
use super::inner_dyad::InnerDyad;
use super::stubs::extract_quantized_trajectory;

fn init_base(inner: Arc<InnerDyad>) -> PyClassInitializer<PyDyad> {
    PyClassInitializer::from(PyDyad { inner })
}

fn init_annotated(inner: Arc<InnerDyad>) -> PyClassInitializer<PyAnnotatedDyad> {
    init_base(Arc::clone(&inner)).add_subclass(PyAnnotatedDyad)
}

fn init_predicted(inner: Arc<InnerDyad>) -> PyClassInitializer<PyPredictedDyad> {
    init_base(Arc::clone(&inner)).add_subclass(PyPredictedDyad)
}

fn init_annotated_predicted(inner: Arc<InnerDyad>) -> PyClassInitializer<PyAnnotatedPredictedDyad> {
    init_annotated(Arc::clone(&inner)).add_subclass(PyAnnotatedPredictedDyad)
}

pub(crate) fn wrap_inner(py: Python<'_>, inner: InnerDyad) -> PyResult<Py<PyAny>> {
    let arc = Arc::new(inner);
    match arc.as_ref() {
        InnerDyad::Raw(_) => Ok(Py::new(py, init_base(arc))?.into_any()),
        InnerDyad::Annotated(_) => Ok(Py::new(py, init_annotated(arc))?.into_any()),
        InnerDyad::Predicted(_) => Ok(Py::new(py, init_predicted(arc))?.into_any()),
        InnerDyad::AnnotatedPredicted(_) => {
            Ok(Py::new(py, init_annotated_predicted(arc))?.into_any())
        }
    }
}

pub(crate) fn wrap_raw(inner: &Dyad<Raw, Unpredicted>) -> PyClassInitializer<PyDyad> {
    init_base(Arc::new(InnerDyad::Raw(inner.clone())))
}

pub(crate) fn wrap_annotated(
    inner: &Dyad<Annotated, Unpredicted>,
) -> PyClassInitializer<PyAnnotatedDyad> {
    init_annotated(Arc::new(InnerDyad::Annotated(inner.clone())))
}

pub(crate) fn wrap_predicted(inner: &Dyad<Raw, Predicted>) -> PyClassInitializer<PyPredictedDyad> {
    init_predicted(Arc::new(InnerDyad::Predicted(inner.clone())))
}

pub(crate) fn wrap_annotated_predicted(
    inner: &Dyad<Annotated, Predicted>,
) -> PyClassInitializer<PyAnnotatedPredictedDyad> {
    init_annotated_predicted(Arc::new(InnerDyad::AnnotatedPredicted(inner.clone())))
}

//  @pyi-doc:Dyad:python/vassi/containers/dyad/__init__.pyi
/// An ordered pair of an :term:`actor <Actor>` and a :term:`recipient <Recipient>`.
#[pyclass(name = "Dyad", subclass)]
pub struct PyDyad {
    pub(crate) inner: Arc<InnerDyad>,
}

#[pymethods]
impl PyDyad {
    #[new]
    fn new(
        actor_trajectory: &Bound<'_, PyAny>,
        recipient_trajectory: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let actor_traj = extract_quantized_trajectory(actor_trajectory, "actor_trajectory")?;
        let recipient_traj =
            extract_quantized_trajectory(recipient_trajectory, "recipient_trajectory")?;
        let both = [
            ("the actor", &actor_traj),
            ("the recipient", &recipient_traj),
        ];
        if let Some((first, second)) = off_shared_grid(both) {
            return Err(crate::Error::DifferentTimestampGrids {
                first: first.to_string(),
                second: second.to_string(),
            }
            .into());
        }
        Ok(Self {
            inner: Arc::new(InnerDyad::Raw(Dyad::new(actor_traj, recipient_traj))),
        })
    }

    //  @pyi-doc:Dyad.trajectory:python/vassi/containers/dyad/__init__.pyi
    /// Trajectory of the actor at the timestamps of this dyad.
    #[getter]
    fn trajectory(
        &self,
        py: Python<'_>,
    ) -> PyResult<Py<trajectory::python::trajectory_view::PyQuantizedTrajectoryView>> {
        super::stubs::wrap_quantized_trajectory(py, self.inner.trajectory().clone())
    }

    //  @pyi-doc:Dyad.trajectory_other:python/vassi/containers/dyad/__init__.pyi
    /// Trajectory of the recipient at the timestamps of this dyad.
    #[getter]
    fn trajectory_other(
        &self,
        py: Python<'_>,
    ) -> PyResult<Py<trajectory::python::trajectory_view::PyQuantizedTrajectoryView>> {
        super::stubs::wrap_quantized_trajectory(py, self.inner.trajectory_other().clone())
    }

    //  @pyi-doc:Dyad.num_samples:python/vassi/containers/dyad/__init__.pyi
    /// Number of timestamps that both trajectories contain.
    #[getter]
    fn num_samples(&self) -> usize {
        self.inner.num_samples()
    }

    //  @pyi-doc:Dyad.with_annotations:python/vassi/containers/dyad/__init__.pyi
    /// Add annotations from a table of intervals.
    #[pyo3(signature = (observations, *, category_config, gaps=Gaps::Background))]
    fn with_annotations(
        &self,
        py: Python<'_>,
        observations: &Bound<'_, PyAny>,
        category_config: &Bound<'_, PyAny>,
        gaps: Gaps,
    ) -> PyResult<Py<PyAny>> {
        let obs = super::stubs::extract_integer_interval_table(observations)?;
        let cfg = super::stubs::extract_category_config(category_config)?;
        let result = self
            .inner
            .with_annotations_and_gaps(&obs, cfg, gaps)
            .map_err(PyErr::from)?;
        wrap_inner(py, result)
    }

    //  @pyi-doc:Dyad.with_predictions:python/vassi/containers/dyad/__init__.pyi
    /// Add predicted probabilities, one row per timestamp.
    #[pyo3(signature = (y_proba, *, category_config))]
    fn with_predictions(
        &self,
        py: Python<'_>,
        y_proba: &Bound<'_, PyAny>,
        category_config: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let arr = extract_proba_2d(y_proba, "y_proba")?;
        let cfg = super::stubs::extract_category_config(category_config)?;
        let result = self.inner.with_predictions(arr, cfg).map_err(PyErr::from)?;
        wrap_inner(py, result)
    }

    //  @pyi-doc:Dyad.predict:python/vassi/containers/dyad/__init__.pyi
    /// Predict the probability of each category at each timestamp.
    #[pyo3(signature = (model, extractor, *, category_config))]
    fn predict(
        &self,
        py: Python<'_>,
        model: &Bound<'_, PyAny>,
        extractor: &Bound<'_, PyAny>,
        category_config: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let classifier = super::classifier::PyClassifier::new(model.clone().unbind())?;
        let extractor = build_extractor(extractor, self.inner.id_types())?;
        let cfg = super::stubs::extract_prediction_config(category_config)?;
        let result = self
            .inner
            .predict(&classifier, &extractor, cfg)
            .map_err(PyErr::from)?;
        wrap_inner(py, result)
    }

    //  @pyi-doc:Dyad.describe:python/vassi/containers/dyad/__init__.pyi
    /// List the intervals of equal labels.
    fn describe(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let desc = self.inner.describe();
        intervals_to_py_list(py, &desc)
    }

    fn __repr__(&self) -> String {
        format!(
            "{}(num_samples={})",
            self.inner.variant_name(),
            self.inner.num_samples()
        )
    }
}

//  @pyi-doc:AnnotatedDyad:python/vassi/containers/dyad/__init__.pyi
/// A :term:`dyad <Dyad>`, an ordered pair of an actor and a recipient, with annotations.
#[pyclass(name = "AnnotatedDyad", extends = PyDyad, subclass)]
pub struct PyAnnotatedDyad;

#[pymethods]
impl PyAnnotatedDyad {
    //  @pyi-doc:AnnotatedDyad.y:python/vassi/containers/dyad/__init__.pyi
    /// Category code of each timestamp as a 1-D array.
    #[getter]
    fn y(self_: PyRef<'_, Self>) -> PyResult<Py<PyAny>> {
        let base = self_.as_super();
        conversions::labels_to_python(self_.py(), &base.inner.y()?)
    }

    //  @pyi-doc:AnnotatedDyad.labeled:python/vassi/containers/dyad/__init__.pyi
    /// Boolean mask of the timestamps that have a label.
    #[getter]
    fn labeled(self_: PyRef<'_, Self>) -> PyResult<Py<PyAny>> {
        let base = self_.as_super();
        conversions::labeled_to_python(self_.py(), &base.inner.y()?)
    }

    //  @pyi-doc:AnnotatedDyad.category_config:python/vassi/containers/dyad/__init__.pyi
    /// Categories and background of the annotations.
    #[getter]
    fn category_config(
        self_: PyRef<'_, Self>,
    ) -> PyResult<super::category_config::PyCategoryConfig> {
        let base = self_.as_super();
        let cfg = base
            .inner
            .annotation_category_config()
            .map_err(PyErr::from)?;
        Ok(super::category_config::PyCategoryConfig::from_arc(cfg))
    }

    //  @pyi-doc:AnnotatedDyad.annotations:python/vassi/containers/dyad/__init__.pyi
    /// Annotations as a table with one row per interval.
    #[getter]
    fn annotations(self_: PyRef<'_, Self>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let base = self_.as_super();
        let obs = base.inner.annotations().map_err(PyErr::from)?;
        super::conversions::observations_to_python(py, obs)
    }

    //  @pyi-doc:AnnotatedDyad.num_samples_by_category:python/vassi/containers/dyad/__init__.pyi
    /// Count the annotated timestamps of each category.
    #[pyo3(signature = (*, categories=None))]
    fn num_samples_by_category(
        self_: PyRef<'_, Self>,
        categories: Option<CategoryNames>,
    ) -> PyResult<BTreeMap<String, usize>> {
        let base = self_.as_super();
        let (config, description) = base.inner.annotated_description()?;
        counts_by_name(config, &description.samples_per_category()?, categories)
    }

    //  @pyi-doc:AnnotatedDyad.num_intervals_by_category:python/vassi/containers/dyad/__init__.pyi
    /// Count the annotated intervals of each category.
    #[pyo3(signature = (*, categories=None))]
    fn num_intervals_by_category(
        self_: PyRef<'_, Self>,
        categories: Option<CategoryNames>,
    ) -> PyResult<BTreeMap<String, usize>> {
        let base = self_.as_super();
        let (config, description) = base.inner.annotated_description()?;
        counts_by_name(config, &description.intervals_per_category()?, categories)
    }
}

//  @pyi-doc:PredictedDyad:python/vassi/containers/dyad/__init__.pyi
/// A :term:`dyad <Dyad>`, an ordered pair of an actor and a recipient, with predictions.
#[pyclass(name = "PredictedDyad", extends = PyDyad)]
pub struct PyPredictedDyad;

#[pymethods]
impl PyPredictedDyad {
    //  @pyi-doc:PredictedDyad.y_pred:python/vassi/containers/dyad/__init__.pyi
    /// Predicted category code of each timestamp, or ``None``.
    #[getter]
    fn y_pred(self_: PyRef<'_, Self>) -> PyResult<Option<Py<PyAny>>> {
        let base = self_.as_super();
        let y_pred = base.inner.y_pred().map_err(PyErr::from)?;
        conversions::predicted_labels_to_python(self_.py(), y_pred)
    }

    //  @pyi-doc:PredictedDyad.y_proba:python/vassi/containers/dyad/__init__.pyi
    /// Predicted probability of each category at each timestamp.
    #[getter]
    fn y_proba(self_: PyRef<'_, Self>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let base = self_.as_super();
        let col = base.inner.y_proba().map_err(PyErr::from)?;
        let arr = col.to_array();
        let py_arr = numpy::PyArray::from_array(py, &arr);
        Ok(py_arr.into_any().unbind())
    }

    //  @pyi-doc:PredictedDyad.prediction_category_config:python/vassi/containers/dyad/__init__.pyi
    /// Categories and background of the predictions.
    #[getter]
    fn prediction_category_config(
        self_: PyRef<'_, Self>,
    ) -> PyResult<super::category_config::PyCategoryConfig> {
        let base = self_.as_super();
        let cfg = base
            .inner
            .prediction_category_config()
            .map_err(PyErr::from)?;
        Ok(super::category_config::PyCategoryConfig::from_arc(cfg))
    }

    //  @pyi-doc:PredictedDyad.predictions:python/vassi/containers/dyad/__init__.pyi
    /// Predicted labels as a table with one row per interval.
    #[getter]
    fn predictions(self_: PyRef<'_, Self>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let base = self_.as_super();
        let obs = base.inner.predictions().map_err(PyErr::from)?;
        super::conversions::observations_to_python(py, obs)
    }

    //  @pyi-doc:PredictedDyad.num_samples_by_predicted_category:python/vassi/containers/dyad/__init__.pyi
    /// Count the predicted timestamps of each category.
    #[pyo3(signature = (*, categories=None))]
    fn num_samples_by_predicted_category(
        self_: PyRef<'_, Self>,
        categories: Option<CategoryNames>,
    ) -> PyResult<BTreeMap<String, usize>> {
        let base = self_.as_super();
        let (config, description) = base.inner.predicted_description()?;
        counts_by_name(config, &description.samples_per_category()?, categories)
    }

    //  @pyi-doc:PredictedDyad.num_intervals_by_predicted_category:python/vassi/containers/dyad/__init__.pyi
    /// Count the predicted intervals of each category.
    #[pyo3(signature = (*, categories=None))]
    fn num_intervals_by_predicted_category(
        self_: PyRef<'_, Self>,
        categories: Option<CategoryNames>,
    ) -> PyResult<BTreeMap<String, usize>> {
        let base = self_.as_super();
        let (config, description) = base.inner.predicted_description()?;
        counts_by_name(config, &description.intervals_per_category()?, categories)
    }

    //  @pyi-doc:PredictedDyad.smooth:python/vassi/containers/dyad/__init__.pyi
    /// Smooth the probabilities with a sliding window.
    #[pyo3(signature = (window_size, mode))]
    fn smooth(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        window_size: i64,
        mode: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let window_size = conversions::non_negative("window_size", window_size)?;
        let base = self_.as_super();
        let agg = super::conversions::aggregation_from_python(mode)?;
        let result = base.inner.smooth(window_size, agg)?;
        wrap_inner(py, result)
    }

    //  @pyi-doc:PredictedDyad.smooth_with:python/vassi/containers/dyad/__init__.pyi
    /// Smooth the probabilities of each category with a given function.
    #[pyo3(signature = (smoothing_function))]
    fn smooth_with(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        smoothing_function: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let base = self_.as_super();
        let inner = &base.inner;
        let category_config = inner.prediction_category_config()?;
        let dispatcher = super::conversions::build_smoothing_dispatcher(
            smoothing_function,
            category_config.as_ref(),
        )?;
        let result = inner.smooth_with(py, dispatcher)?;
        wrap_inner(py, result)
    }

    //  @pyi-doc:PredictedDyad.discretize:python/vassi/containers/dyad/__init__.pyi
    /// Assign a category to each timestamp from the probabilities.
    #[pyo3(signature = (thresholds = None))]
    fn discretize(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        thresholds: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let base = self_.as_super();
        let thresh = super::conversions::thresholds_from_python(thresholds)?;
        let result = base.inner.discretize(thresh)?;
        wrap_inner(py, result)
    }

    //  @pyi-doc:PredictedDyad.clean_predictions:python/vassi/containers/dyad/__init__.pyi
    /// Fill short gaps and remove short intervals in the predicted labels.
    #[pyo3(signature = (*, max_gap = None, min_duration = None))]
    fn clean_predictions(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        max_gap: Option<TimestampLimit>,
        min_duration: Option<TimestampLimit>,
    ) -> PyResult<Py<PyAny>> {
        let base = self_.as_super();
        let result = base
            .inner
            .clean_predictions(max_gap.as_ref(), min_duration.as_ref())?;
        wrap_inner(py, result)
    }
}

//  @pyi-doc:AnnotatedPredictedDyad:python/vassi/containers/dyad/__init__.pyi
/// A :term:`dyad <Dyad>`, an ordered pair of an actor and a recipient, with annotations and predictions.
#[pyclass(name = "AnnotatedPredictedDyad", extends = PyAnnotatedDyad)]
pub struct PyAnnotatedPredictedDyad;

#[pymethods]
impl PyAnnotatedPredictedDyad {
    //  @pyi-doc:AnnotatedPredictedDyad.y_pred:python/vassi/containers/dyad/__init__.pyi
    /// Predicted category code of each timestamp, or ``None``.
    #[getter]
    fn y_pred(self_: PyRef<'_, Self>) -> PyResult<Option<Py<PyAny>>> {
        let annotated = self_.as_super();
        let base = annotated.as_super();
        let y_pred = base.inner.y_pred().map_err(PyErr::from)?;
        conversions::predicted_labels_to_python(self_.py(), y_pred)
    }

    //  @pyi-doc:AnnotatedPredictedDyad.y_proba:python/vassi/containers/dyad/__init__.pyi
    /// Predicted probability of each category at each timestamp.
    #[getter]
    fn y_proba(self_: PyRef<'_, Self>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let annotated = self_.as_super();
        let base = annotated.as_super();
        let col = base.inner.y_proba().map_err(PyErr::from)?;
        let arr = col.to_array();
        let py_arr = numpy::PyArray::from_array(py, &arr);
        Ok(py_arr.into_any().unbind())
    }

    //  @pyi-doc:AnnotatedPredictedDyad.prediction_category_config:python/vassi/containers/dyad/__init__.pyi
    /// Categories and background of the predictions.
    #[getter]
    fn prediction_category_config(
        self_: PyRef<'_, Self>,
    ) -> PyResult<super::category_config::PyCategoryConfig> {
        let annotated = self_.as_super();
        let base = annotated.as_super();
        let cfg = base
            .inner
            .prediction_category_config()
            .map_err(PyErr::from)?;
        Ok(super::category_config::PyCategoryConfig::from_arc(cfg))
    }

    //  @pyi-doc:AnnotatedPredictedDyad.predictions:python/vassi/containers/dyad/__init__.pyi
    /// Predicted labels as a table with one row per interval.
    #[getter]
    fn predictions(self_: PyRef<'_, Self>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let annotated = self_.as_super();
        let base = annotated.as_super();
        let obs = base.inner.predictions().map_err(PyErr::from)?;
        super::conversions::observations_to_python(py, obs)
    }

    //  @pyi-doc:AnnotatedPredictedDyad.smooth:python/vassi/containers/dyad/__init__.pyi
    /// Smooth the probabilities with a sliding window.
    #[pyo3(signature = (window_size, mode))]
    fn smooth(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        window_size: i64,
        mode: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let window_size = conversions::non_negative("window_size", window_size)?;
        let annotated = self_.as_super();
        let base = annotated.as_super();
        let agg = super::conversions::aggregation_from_python(mode)?;
        let result = base.inner.smooth(window_size, agg)?;
        wrap_inner(py, result)
    }

    //  @pyi-doc:AnnotatedPredictedDyad.smooth_with:python/vassi/containers/dyad/__init__.pyi
    /// Smooth the probabilities of each category with a given function.
    #[pyo3(signature = (smoothing_function))]
    fn smooth_with(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        smoothing_function: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let annotated = self_.as_super();
        let base = annotated.as_super();
        let inner = &base.inner;
        let category_config = inner.prediction_category_config()?;
        let dispatcher = super::conversions::build_smoothing_dispatcher(
            smoothing_function,
            category_config.as_ref(),
        )?;
        let result = inner.smooth_with(py, dispatcher)?;
        wrap_inner(py, result)
    }

    //  @pyi-doc:AnnotatedPredictedDyad.discretize:python/vassi/containers/dyad/__init__.pyi
    /// Assign a category to each timestamp from the probabilities.
    #[pyo3(signature = (thresholds = None))]
    fn discretize(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        thresholds: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let annotated = self_.as_super();
        let base = annotated.as_super();
        let thresh = super::conversions::thresholds_from_python(thresholds)?;
        let result = base.inner.discretize(thresh)?;
        wrap_inner(py, result)
    }

    //  @pyi-doc:AnnotatedPredictedDyad.clean_predictions:python/vassi/containers/dyad/__init__.pyi
    /// Fill short gaps and remove short intervals in the predicted labels.
    #[pyo3(signature = (*, max_gap = None, min_duration = None))]
    fn clean_predictions(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        max_gap: Option<TimestampLimit>,
        min_duration: Option<TimestampLimit>,
    ) -> PyResult<Py<PyAny>> {
        let annotated = self_.as_super();
        let base = annotated.as_super();
        let result = base
            .inner
            .clean_predictions(max_gap.as_ref(), min_duration.as_ref())?;
        wrap_inner(py, result)
    }

    //  @pyi-doc:AnnotatedPredictedDyad.num_samples_by_predicted_category:python/vassi/containers/dyad/__init__.pyi
    /// Count the predicted timestamps of each category.
    #[pyo3(signature = (*, categories=None))]
    fn num_samples_by_predicted_category(
        self_: PyRef<'_, Self>,
        categories: Option<CategoryNames>,
    ) -> PyResult<BTreeMap<String, usize>> {
        let base = self_.as_super().as_super();
        let (config, description) = base.inner.predicted_description()?;
        counts_by_name(config, &description.samples_per_category()?, categories)
    }

    //  @pyi-doc:AnnotatedPredictedDyad.num_intervals_by_predicted_category:python/vassi/containers/dyad/__init__.pyi
    /// Count the predicted intervals of each category.
    #[pyo3(signature = (*, categories=None))]
    fn num_intervals_by_predicted_category(
        self_: PyRef<'_, Self>,
        categories: Option<CategoryNames>,
    ) -> PyResult<BTreeMap<String, usize>> {
        let base = self_.as_super().as_super();
        let (config, description) = base.inner.predicted_description()?;
        counts_by_name(config, &description.intervals_per_category()?, categories)
    }

    //  @pyi-doc:AnnotatedPredictedDyad.f1_score_timestamps:python/vassi/containers/dyad/__init__.pyi
    /// Compute the F1 score of each category from the timestamps.
    #[pyo3(signature = (*, categories=None, ignore=None, zero_division=0.0))]
    fn f1_score_timestamps(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        categories: Option<CategoryNames>,
        ignore: Option<CategoryNames>,
        zero_division: f64,
    ) -> PyResult<Py<PyAny>> {
        let annotated = self_.as_super();
        let base = annotated.as_super();
        let scores = base
            .inner
            .f1_score_timestamps(zero_division, &ignore.unwrap_or_default())
            .map_err(PyErr::from)?;
        let cfg = base
            .inner
            .prediction_category_config()
            .map_err(PyErr::from)?;
        let filtered = super::conversions::filter_scores_by_category(cfg, scores, categories)?;
        let arr = numpy::PyArray1::from_vec(py, filtered);
        Ok(arr.into_any().unbind())
    }

    //  @pyi-doc:AnnotatedPredictedDyad.f1_score_annotations:python/vassi/containers/dyad/__init__.pyi
    /// Compute the F1 score of each category from the annotated intervals.
    #[pyo3(signature = (*, categories=None, ignore=None, zero_division=0.0))]
    fn f1_score_annotations(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        categories: Option<CategoryNames>,
        ignore: Option<CategoryNames>,
        zero_division: f64,
    ) -> PyResult<Py<PyAny>> {
        let annotated = self_.as_super();
        let base = annotated.as_super();
        let scores = base
            .inner
            .f1_score_annotations(zero_division, &ignore.unwrap_or_default())
            .map_err(PyErr::from)?;
        let cfg = base
            .inner
            .prediction_category_config()
            .map_err(PyErr::from)?;
        let filtered = super::conversions::filter_scores_by_category(cfg, scores, categories)?;
        let arr = numpy::PyArray1::from_vec(py, filtered);
        Ok(arr.into_any().unbind())
    }

    //  @pyi-doc:AnnotatedPredictedDyad.f1_score_predictions:python/vassi/containers/dyad/__init__.pyi
    /// Compute the F1 score of each category from the predicted intervals.
    #[pyo3(signature = (*, categories=None, ignore=None, zero_division=0.0))]
    fn f1_score_predictions(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        categories: Option<CategoryNames>,
        ignore: Option<CategoryNames>,
        zero_division: f64,
    ) -> PyResult<Py<PyAny>> {
        let annotated = self_.as_super();
        let base = annotated.as_super();
        let scores = base
            .inner
            .f1_score_predictions(zero_division, &ignore.unwrap_or_default())
            .map_err(PyErr::from)?;
        let cfg = base
            .inner
            .prediction_category_config()
            .map_err(PyErr::from)?;
        let filtered = super::conversions::filter_scores_by_category(cfg, scores, categories)?;
        let arr = numpy::PyArray1::from_vec(py, filtered);
        Ok(arr.into_any().unbind())
    }

    //  @pyi-doc:AnnotatedPredictedDyad.confusion_timestamps:python/vassi/containers/dyad/__init__.pyi
    /// Compute the confusion matrix of the timestamps.
    #[pyo3(signature = (*, ignore=None))]
    fn confusion_timestamps(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        ignore: Option<CategoryNames>,
    ) -> PyResult<Py<PyAny>> {
        let annotated = self_.as_super();
        let base = annotated.as_super();
        let counts = base
            .inner
            .confusion_timestamps(&ignore.unwrap_or_default())
            .map_err(PyErr::from)?;
        super::conversions::confusion_to_python(py, &counts)
    }

    //  @pyi-doc:AnnotatedPredictedDyad.confusion_annotations:python/vassi/containers/dyad/__init__.pyi
    /// Compute the confusion matrix of the annotated intervals.
    #[pyo3(signature = (*, ignore=None))]
    fn confusion_annotations(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        ignore: Option<CategoryNames>,
    ) -> PyResult<Py<PyAny>> {
        let annotated = self_.as_super();
        let base = annotated.as_super();
        let counts = base
            .inner
            .confusion_annotations(&ignore.unwrap_or_default())
            .map_err(PyErr::from)?;
        super::conversions::confusion_to_python(py, &counts)
    }

    //  @pyi-doc:AnnotatedPredictedDyad.confusion_predictions:python/vassi/containers/dyad/__init__.pyi
    /// Compute the confusion matrix of the predicted intervals.
    #[pyo3(signature = (*, ignore=None))]
    fn confusion_predictions(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        ignore: Option<CategoryNames>,
    ) -> PyResult<Py<PyAny>> {
        let annotated = self_.as_super();
        let base = annotated.as_super();
        let counts = base
            .inner
            .confusion_predictions(&ignore.unwrap_or_default())
            .map_err(PyErr::from)?;
        super::conversions::confusion_to_python(py, &counts)
    }

    //  @pyi-doc:AnnotatedPredictedDyad.annotations_with_predicted_category:python/vassi/containers/dyad/__init__.pyi
    /// Return the annotated intervals with the predicted category of each.
    fn annotations_with_predicted_category(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
    ) -> PyResult<Py<PyAny>> {
        let annotated = self_.as_super();
        let base = annotated.as_super();
        let observations = base
            .inner
            .annotations_with_predicted_category()
            .map_err(PyErr::from)?;
        super::conversions::observations_to_python(py, observations)
    }

    //  @pyi-doc:AnnotatedPredictedDyad.predictions_with_true_category:python/vassi/containers/dyad/__init__.pyi
    /// Return the predicted intervals with the annotated category of each.
    fn predictions_with_true_category(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
    ) -> PyResult<Py<PyAny>> {
        let annotated = self_.as_super();
        let base = annotated.as_super();
        let observations = base
            .inner
            .predictions_with_true_category()
            .map_err(PyErr::from)?;
        super::conversions::observations_to_python(py, observations)
    }
}
