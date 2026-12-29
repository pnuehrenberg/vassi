//! The Python classes of a `Individual`, one per combination of its two states.

use std::collections::BTreeMap;
use std::sync::Arc;

use pyo3::prelude::*;

use crate::annotation::{Annotated, Gaps, Raw};
use crate::element::Individual;
use crate::prediction::{Predicted, TimestampLimit, Unpredicted};

use super::conversions::{
    self, CategoryNames, counts_by_name, extract_proba_2d, intervals_to_py_list,
};
use super::extractor::build_extractor;
use super::inner_individual::InnerIndividual;

fn init_base(inner: Arc<InnerIndividual>) -> PyClassInitializer<PyIndividual> {
    PyClassInitializer::from(PyIndividual { inner })
}

fn init_annotated(inner: Arc<InnerIndividual>) -> PyClassInitializer<PyAnnotatedIndividual> {
    init_base(Arc::clone(&inner)).add_subclass(PyAnnotatedIndividual)
}

fn init_predicted(inner: Arc<InnerIndividual>) -> PyClassInitializer<PyPredictedIndividual> {
    init_base(Arc::clone(&inner)).add_subclass(PyPredictedIndividual)
}

fn init_annotated_predicted(
    inner: Arc<InnerIndividual>,
) -> PyClassInitializer<PyAnnotatedPredictedIndividual> {
    init_annotated(Arc::clone(&inner)).add_subclass(PyAnnotatedPredictedIndividual)
}

pub(crate) fn wrap_inner(py: Python<'_>, inner: InnerIndividual) -> PyResult<Py<PyAny>> {
    let arc = Arc::new(inner);
    match arc.as_ref() {
        InnerIndividual::Raw(_) => Ok(Py::new(py, init_base(arc))?.into_any()),
        InnerIndividual::Annotated(_) => Ok(Py::new(py, init_annotated(arc))?.into_any()),
        InnerIndividual::Predicted(_) => Ok(Py::new(py, init_predicted(arc))?.into_any()),
        InnerIndividual::AnnotatedPredicted(_) => {
            Ok(Py::new(py, init_annotated_predicted(arc))?.into_any())
        }
    }
}

pub(crate) fn wrap_raw(inner: &Individual<Raw, Unpredicted>) -> PyClassInitializer<PyIndividual> {
    init_base(Arc::new(InnerIndividual::Raw(inner.clone())))
}

pub(crate) fn wrap_annotated(
    inner: &Individual<Annotated, Unpredicted>,
) -> PyClassInitializer<PyAnnotatedIndividual> {
    init_annotated(Arc::new(InnerIndividual::Annotated(inner.clone())))
}

pub(crate) fn wrap_predicted(
    inner: &Individual<Raw, Predicted>,
) -> PyClassInitializer<PyPredictedIndividual> {
    init_predicted(Arc::new(InnerIndividual::Predicted(inner.clone())))
}

pub(crate) fn wrap_annotated_predicted(
    inner: &Individual<Annotated, Predicted>,
) -> PyClassInitializer<PyAnnotatedPredictedIndividual> {
    init_annotated_predicted(Arc::new(InnerIndividual::AnnotatedPredicted(inner.clone())))
}

//  @pyi-doc:Individual:python/vassi/containers/individual/__init__.pyi
/// One tracked subject with its :term:`trajectory <Trajectory>`.
#[pyclass(name = "Individual", subclass)]
pub struct PyIndividual {
    pub(crate) inner: Arc<InnerIndividual>,
}

#[pymethods]
impl PyIndividual {
    #[new]
    fn new(trajectory: &Bound<'_, PyAny>) -> PyResult<Self> {
        let traj = super::stubs::extract_quantized_trajectory(trajectory, "trajectory")?;
        Ok(Self {
            inner: Arc::new(InnerIndividual::Raw(Individual::new(traj))),
        })
    }

    //  @pyi-doc:Individual.trajectory:python/vassi/containers/individual/__init__.pyi
    /// Trajectory of this individual.
    #[getter]
    fn trajectory(
        &self,
        py: Python<'_>,
    ) -> PyResult<Py<trajectory::python::trajectory_view::PyQuantizedTrajectoryView>> {
        super::stubs::wrap_quantized_trajectory(py, self.inner.trajectory().clone())
    }

    //  @pyi-doc:Individual.num_samples:python/vassi/containers/individual/__init__.pyi
    /// Number of timestamps in the trajectory.
    #[getter]
    fn num_samples(&self) -> usize {
        self.inner.num_samples()
    }

    //  @pyi-doc:Individual.with_annotations:python/vassi/containers/individual/__init__.pyi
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

    //  @pyi-doc:Individual.with_predictions:python/vassi/containers/individual/__init__.pyi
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

    //  @pyi-doc:Individual.predict:python/vassi/containers/individual/__init__.pyi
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

    //  @pyi-doc:Individual.describe:python/vassi/containers/individual/__init__.pyi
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

//  @pyi-doc:AnnotatedIndividual:python/vassi/containers/individual/__init__.pyi
/// An :term:`individual <Individual>`, one tracked subject, with annotations.
#[pyclass(name = "AnnotatedIndividual", extends = PyIndividual, subclass)]
pub struct PyAnnotatedIndividual;

#[pymethods]
impl PyAnnotatedIndividual {
    //  @pyi-doc:AnnotatedIndividual.y:python/vassi/containers/individual/__init__.pyi
    /// Category code of each timestamp as a 1-D array.
    #[getter]
    fn y(self_: PyRef<'_, Self>) -> PyResult<Py<PyAny>> {
        let base = self_.as_super();
        conversions::labels_to_python(self_.py(), &base.inner.y()?)
    }

    //  @pyi-doc:AnnotatedIndividual.labeled:python/vassi/containers/individual/__init__.pyi
    /// Boolean mask of the timestamps that have a label.
    #[getter]
    fn labeled(self_: PyRef<'_, Self>) -> PyResult<Py<PyAny>> {
        let base = self_.as_super();
        conversions::labeled_to_python(self_.py(), &base.inner.y()?)
    }

    //  @pyi-doc:AnnotatedIndividual.category_config:python/vassi/containers/individual/__init__.pyi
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

    //  @pyi-doc:AnnotatedIndividual.annotations:python/vassi/containers/individual/__init__.pyi
    /// Annotations as a table with one row per interval.
    #[getter]
    fn annotations(self_: PyRef<'_, Self>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let base = self_.as_super();
        let obs = base.inner.annotations().map_err(PyErr::from)?;
        super::conversions::observations_to_python(py, obs)
    }

    //  @pyi-doc:AnnotatedIndividual.num_samples_by_category:python/vassi/containers/individual/__init__.pyi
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

    //  @pyi-doc:AnnotatedIndividual.num_intervals_by_category:python/vassi/containers/individual/__init__.pyi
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

//  @pyi-doc:PredictedIndividual:python/vassi/containers/individual/__init__.pyi
/// An :term:`individual <Individual>`, one tracked subject, with predictions.
#[pyclass(name = "PredictedIndividual", extends = PyIndividual)]
pub struct PyPredictedIndividual;

#[pymethods]
impl PyPredictedIndividual {
    //  @pyi-doc:PredictedIndividual.y_pred:python/vassi/containers/individual/__init__.pyi
    /// Predicted category code of each timestamp, or ``None``.
    #[getter]
    fn y_pred(self_: PyRef<'_, Self>) -> PyResult<Option<Py<PyAny>>> {
        let base = self_.as_super();
        let y_pred = base.inner.y_pred().map_err(PyErr::from)?;
        conversions::predicted_labels_to_python(self_.py(), y_pred)
    }

    //  @pyi-doc:PredictedIndividual.y_proba:python/vassi/containers/individual/__init__.pyi
    /// Predicted probability of each category at each timestamp.
    #[getter]
    fn y_proba(self_: PyRef<'_, Self>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let base = self_.as_super();
        let col = base.inner.y_proba().map_err(PyErr::from)?;
        let arr = col.to_array();
        let py_arr = numpy::PyArray::from_array(py, &arr);
        Ok(py_arr.into_any().unbind())
    }

    //  @pyi-doc:PredictedIndividual.prediction_category_config:python/vassi/containers/individual/__init__.pyi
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

    //  @pyi-doc:PredictedIndividual.predictions:python/vassi/containers/individual/__init__.pyi
    /// Predicted labels as a table with one row per interval.
    #[getter]
    fn predictions(self_: PyRef<'_, Self>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let base = self_.as_super();
        let obs = base.inner.predictions().map_err(PyErr::from)?;
        super::conversions::observations_to_python(py, obs)
    }

    //  @pyi-doc:PredictedIndividual.num_samples_by_predicted_category:python/vassi/containers/individual/__init__.pyi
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

    //  @pyi-doc:PredictedIndividual.num_intervals_by_predicted_category:python/vassi/containers/individual/__init__.pyi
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

    //  @pyi-doc:PredictedIndividual.smooth:python/vassi/containers/individual/__init__.pyi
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

    //  @pyi-doc:PredictedIndividual.smooth_with:python/vassi/containers/individual/__init__.pyi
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

    //  @pyi-doc:PredictedIndividual.discretize:python/vassi/containers/individual/__init__.pyi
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

    //  @pyi-doc:PredictedIndividual.clean_predictions:python/vassi/containers/individual/__init__.pyi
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

//  @pyi-doc:AnnotatedPredictedIndividual:python/vassi/containers/individual/__init__.pyi
/// An :term:`individual <Individual>`, one tracked subject, with annotations and predictions.
#[pyclass(name = "AnnotatedPredictedIndividual", extends = PyAnnotatedIndividual)]
pub struct PyAnnotatedPredictedIndividual;

#[pymethods]
impl PyAnnotatedPredictedIndividual {
    //  @pyi-doc:AnnotatedPredictedIndividual.y_pred:python/vassi/containers/individual/__init__.pyi
    /// Predicted category code of each timestamp, or ``None``.
    #[getter]
    fn y_pred(self_: PyRef<'_, Self>) -> PyResult<Option<Py<PyAny>>> {
        let annotated = self_.as_super();
        let base = annotated.as_super();
        let y_pred = base.inner.y_pred().map_err(PyErr::from)?;
        conversions::predicted_labels_to_python(self_.py(), y_pred)
    }

    //  @pyi-doc:AnnotatedPredictedIndividual.y_proba:python/vassi/containers/individual/__init__.pyi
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

    //  @pyi-doc:AnnotatedPredictedIndividual.prediction_category_config:python/vassi/containers/individual/__init__.pyi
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

    //  @pyi-doc:AnnotatedPredictedIndividual.predictions:python/vassi/containers/individual/__init__.pyi
    /// Predicted labels as a table with one row per interval.
    #[getter]
    fn predictions(self_: PyRef<'_, Self>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let annotated = self_.as_super();
        let base = annotated.as_super();
        let obs = base.inner.predictions().map_err(PyErr::from)?;
        super::conversions::observations_to_python(py, obs)
    }

    //  @pyi-doc:AnnotatedPredictedIndividual.smooth:python/vassi/containers/individual/__init__.pyi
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

    //  @pyi-doc:AnnotatedPredictedIndividual.smooth_with:python/vassi/containers/individual/__init__.pyi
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

    //  @pyi-doc:AnnotatedPredictedIndividual.discretize:python/vassi/containers/individual/__init__.pyi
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

    //  @pyi-doc:AnnotatedPredictedIndividual.clean_predictions:python/vassi/containers/individual/__init__.pyi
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

    //  @pyi-doc:AnnotatedPredictedIndividual.num_samples_by_predicted_category:python/vassi/containers/individual/__init__.pyi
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

    //  @pyi-doc:AnnotatedPredictedIndividual.num_intervals_by_predicted_category:python/vassi/containers/individual/__init__.pyi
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

    //  @pyi-doc:AnnotatedPredictedIndividual.f1_score_timestamps:python/vassi/containers/individual/__init__.pyi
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

    //  @pyi-doc:AnnotatedPredictedIndividual.f1_score_annotations:python/vassi/containers/individual/__init__.pyi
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

    //  @pyi-doc:AnnotatedPredictedIndividual.f1_score_predictions:python/vassi/containers/individual/__init__.pyi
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

    //  @pyi-doc:AnnotatedPredictedIndividual.confusion_timestamps:python/vassi/containers/individual/__init__.pyi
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

    //  @pyi-doc:AnnotatedPredictedIndividual.confusion_annotations:python/vassi/containers/individual/__init__.pyi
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

    //  @pyi-doc:AnnotatedPredictedIndividual.confusion_predictions:python/vassi/containers/individual/__init__.pyi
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

    //  @pyi-doc:AnnotatedPredictedIndividual.annotations_with_predicted_category:python/vassi/containers/individual/__init__.pyi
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

    //  @pyi-doc:AnnotatedPredictedIndividual.predictions_with_true_category:python/vassi/containers/individual/__init__.pyi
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
