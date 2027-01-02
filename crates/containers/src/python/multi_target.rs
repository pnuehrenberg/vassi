//! Python classes for datasets with several targets.
//!
//! - `PyMultiTargetDataset` (base, subclass)
//! - `PyPredictedMultiTargetDataset` (extends PyMultiTargetDataset)

use std::collections::BTreeMap;
use std::sync::Arc;

use py_backed_ndarray::python_type_name;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyMapping, PyTuple};

use crate::annotation::{Annotated, Gaps};
use crate::any_extractor::AnyExtractor;
use crate::category_config::CategoryConfig;
use crate::dataset::Dataset;
use crate::element::{Dyad, Individual};
use crate::error::{Error, Result};
use crate::multi_target::{ByTarget, MultiTarget, Named, TargetCodes, check_targets};
use crate::prediction::{Predicted, Unpredicted};
use crate::scoring::ConfusionCounts;

use super::category_config::PyCategoryConfig;
use super::classifier::PyMultiTargetClassifier;
use super::conversions::{self, CategoryNames};
use super::dataset::{InnerDataset, PyAnnotatedPredictedDataset, wrap_dataset};
use super::errors::name_target;
use super::extractor::build_extractor;
use super::grouping::optional_unit_grouping;
use super::sampling_fn::MultiTargetSamplingAdapter;
use super::weighting_fn::PySampleWeighting;

/// The targets of a dataset, by its kind of element and with or without
/// predictions.
pub(super) enum InnerMultiTarget {
    Individual(MultiTarget<Dataset<Individual<Annotated, Unpredicted>, Annotated, Unpredicted>>),
    Dyad(MultiTarget<Dataset<Dyad<Annotated, Unpredicted>, Annotated, Unpredicted>>),
    PredictedIndividual(
        MultiTarget<Dataset<Individual<Annotated, Predicted>, Annotated, Predicted>>,
    ),
    PredictedDyad(MultiTarget<Dataset<Dyad<Annotated, Predicted>, Annotated, Predicted>>),
}

/// The variants of `InnerMultiTarget` and `InnerDataset` that hold the same
/// type of dataset.
macro_rules! impl_from_targets {
    ($($variant:ident => $dataset:ident($elem:ident, $pred_state:ident),)+) => {
        $(
            impl From<MultiTarget<Dataset<$elem<Annotated, $pred_state>, Annotated, $pred_state>>>
                for InnerMultiTarget
            {
                fn from(
                    targets: MultiTarget<
                        Dataset<$elem<Annotated, $pred_state>, Annotated, $pred_state>,
                    >,
                ) -> Self {
                    Self::$variant(targets)
                }
            }
        )+

        impl InnerMultiTarget {
            fn names(&self) -> Vec<&str> {
                match self {
                    $(Self::$variant(targets) => targets.names(),)+
                }
            }

            /// The dataset of the first target. Its elements are those of every
            /// target.
            fn first(&self) -> InnerDataset {
                match self {
                    $(Self::$variant(targets) => {
                        InnerDataset::$dataset(Arc::clone(targets.first()))
                    })+
                }
            }

            fn target(&self, name: &str) -> Result<InnerDataset> {
                Ok(match self {
                    $(Self::$variant(targets) => {
                        InnerDataset::$dataset(Arc::clone(targets.target(name)?))
                    })+
                })
            }
        }
    };
}
impl_from_targets! {
    Individual => AnnotatedIndividual(Individual, Unpredicted),
    Dyad => AnnotatedDyad(Dyad, Unpredicted),
    PredictedIndividual => AnnotatedPredictedIndividual(Individual, Predicted),
    PredictedDyad => AnnotatedPredictedDyad(Dyad, Predicted),
}

/// Bind the targets of any variant.
macro_rules! dispatch_targets {
    ($self:expr, $targets:ident => $body:expr) => {
        match $self {
            InnerMultiTarget::Individual($targets) => $body,
            InnerMultiTarget::Dyad($targets) => $body,
            InnerMultiTarget::PredictedIndividual($targets) => $body,
            InnerMultiTarget::PredictedDyad($targets) => $body,
        }
    };
}

/// Bind the targets of a predicted variant, the only kind that
/// `PyPredictedMultiTargetDataset` holds.
macro_rules! dispatch_predicted_targets {
    ($self:expr, $targets:ident => $body:expr) => {
        match &$self.as_super().inner {
            InnerMultiTarget::PredictedIndividual($targets) => $body,
            InnerMultiTarget::PredictedDyad($targets) => $body,
            _ => unreachable!("the class with predictions holds predicted targets"),
        }
    };
}

/// Whether annotations are given by target. Fails if only one of the two
/// arguments is a mapping.
pub(super) fn is_by_target(
    observations: &Bound<'_, PyAny>,
    category_config: &Bound<'_, PyAny>,
) -> PyResult<bool> {
    let [tables, configs] =
        [observations, category_config].map(|argument| argument.cast::<PyMapping>().is_ok());
    if tables == configs {
        return Ok(tables);
    }
    Err(PyTypeError::new_err(
        "observations and category_config must both be mappings by target, or neither of them",
    ))
}

/// Annotate `dataset` once per target of the mapping `category_config`.
pub(super) fn with_target_annotations(
    py: Python<'_>,
    dataset: &InnerDataset,
    observations: &Bound<'_, PyAny>,
    category_config: &Bound<'_, PyAny>,
    gaps: Gaps,
) -> PyResult<Py<PyAny>> {
    let tables = by_target(
        "observations",
        observations,
        super::stubs::extract_integer_interval_table,
    )?;
    let configs = configs_by_target("category_config", category_config)?;
    let tables = tables.into_iter().collect();
    macro_rules! annotate {
        ($dataset:expr) => {
            wrap_targets(py, $dataset.with_target_annotations(tables, configs, gaps)?)
        };
    }
    match dataset {
        InnerDataset::RawIndividual(dataset) => annotate!(dataset),
        InnerDataset::RawDyad(dataset) => annotate!(dataset),
        InnerDataset::AnnotatedIndividual(dataset) => annotate!(dataset),
        InnerDataset::AnnotatedDyad(dataset) => annotate!(dataset),
        InnerDataset::PredictedIndividual(_)
        | InnerDataset::PredictedDyad(_)
        | InnerDataset::AnnotatedPredictedIndividual(_)
        | InnerDataset::AnnotatedPredictedDyad(_) => Err(PyValueError::new_err(
            "a dataset with predictions cannot be annotated for several targets: annotate the \
             dataset without them, then attach predictions for each target",
        )),
    }
}

/// Read a mapping from the name of a target to a value, in its order. An error
/// in a value names the target.
fn by_target<'py, T>(
    argument: &str,
    values: &Bound<'py, PyAny>,
    extract: impl Fn(&Bound<'py, PyAny>) -> PyResult<T>,
) -> PyResult<ByTarget<T>> {
    read_values(
        conversions::named_items(argument, "target", values)?,
        extract,
    )
}

/// Read a mapping from the name of a target to its categories, in its order.
pub(super) fn configs_by_target(
    argument: &str,
    values: &Bound<'_, PyAny>,
) -> PyResult<ByTarget<Arc<CategoryConfig>>> {
    by_target(argument, values, super::stubs::extract_category_config)
}

fn read_values<'py, T>(
    items: ByTarget<Bound<'py, PyAny>>,
    extract: impl Fn(&Bound<'py, PyAny>) -> PyResult<T>,
) -> PyResult<ByTarget<T>> {
    items
        .into_iter()
        .map(|(name, value)| {
            let value = extract(&value).map_err(|e| name_target(value.py(), &name, e))?;
            Ok((name, value))
        })
        .collect()
}

/// Read an optional mapping by target that may leave out some of `targets`. The
/// names are checked before the values are read.
fn by_some_targets<'py, T>(
    argument: &'static str,
    values: Option<&Bound<'py, PyAny>>,
    targets: &InnerMultiTarget,
    extract: impl Fn(&Bound<'py, PyAny>) -> PyResult<T>,
) -> PyResult<BTreeMap<String, T>> {
    let Some(values) = values else {
        return Ok(BTreeMap::new());
    };
    let items = conversions::named_items(argument, "target", values)?;
    let given = items.iter().map(|(name, _)| name);
    check_targets(argument, &targets.names(), given, Named::AnyOf)?;
    Ok(read_values(items, extract)?.into_iter().collect())
}

/// Read names of categories, by target.
fn names_by_target(
    argument: &'static str,
    names: Option<&Bound<'_, PyAny>>,
    targets: &InnerMultiTarget,
) -> PyResult<BTreeMap<String, Vec<String>>> {
    by_some_targets(argument, names, targets, |names| {
        Ok(names.extract::<CategoryNames>()?.to_vec())
    })
}

/// The categories that a split requires, `None` for all of every target.
fn required_by_target(
    categories: Option<&Bound<'_, PyAny>>,
    targets: &InnerMultiTarget,
) -> PyResult<Option<BTreeMap<String, Vec<String>>>> {
    categories
        .map(|_| names_by_target("categories", categories, targets))
        .transpose()
}

/// One entry per target in a `dict`, in the order of the targets.
fn dict_by_target<'py, T, V: IntoPyObject<'py>>(
    py: Python<'py>,
    values: ByTarget<T>,
    convert: impl Fn(T) -> PyResult<V>,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    for (target, value) in values {
        dict.set_item(target, convert(value)?)?;
    }
    Ok(dict)
}

fn configs_to_python(
    py: Python<'_>,
    configs: ByTarget<Arc<CategoryConfig>>,
) -> PyResult<Bound<'_, PyDict>> {
    dict_by_target(py, configs, |config| {
        Ok(PyCategoryConfig::from_arc(&config))
    })
}

/// Both parts of a split.
fn pair_to_python<T: Into<InnerMultiTarget>>(
    py: Python<'_>,
    (train, test): (T, T),
) -> PyResult<Bound<'_, PyTuple>> {
    PyTuple::new(py, [wrap_targets(py, train)?, wrap_targets(py, test)?])
}

/// `uint8` for dense labels, `float32` with NaN for sparse ones.
fn codes_to_python(py: Python<'_>, codes: TargetCodes) -> Bound<'_, PyAny> {
    match codes {
        TargetCodes::Dense(codes) => numpy::PyArray2::from_owned_array(py, codes).into_any(),
        TargetCodes::Sparse(codes) => numpy::PyArray2::from_owned_array(py, codes).into_any(),
    }
}

fn f1_scores_to_python<'py>(
    py: Python<'py>,
    scores: ByTarget<Vec<f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    dict_by_target(py, scores, |scores| {
        Ok(numpy::PyArray1::from_vec(py, scores))
    })
}

fn confusion_to_python<'py>(
    py: Python<'py>,
    counts: ByTarget<ConfusionCounts>,
) -> PyResult<Bound<'py, PyDict>> {
    dict_by_target(py, counts, |counts| {
        conversions::confusion_to_python(py, &counts)
    })
}

/// Wrap the datasets of several targets in the class that fits them.
pub(super) fn wrap_targets(
    py: Python<'_>,
    targets: impl Into<InnerMultiTarget>,
) -> PyResult<Py<PyAny>> {
    let inner = targets.into();
    let predicted = matches!(
        inner,
        InnerMultiTarget::PredictedIndividual(_) | InnerMultiTarget::PredictedDyad(_)
    );
    let base = PyClassInitializer::from(PyMultiTargetDataset { inner });
    if predicted {
        let predicted = base.add_subclass(PyPredictedMultiTargetDataset);
        return Ok(Py::new(py, predicted)?.into_any());
    }
    Ok(Py::new(py, base)?.into_any())
}

//  @pyi-doc:MultiTargetDataset:python/vassi/containers/multi_target/__init__.pyi
/// A dataset annotated for several targets.
#[pyclass(name = "MultiTargetDataset", subclass)]
pub struct PyMultiTargetDataset {
    inner: InnerMultiTarget,
}

impl PyMultiTargetDataset {
    fn owned_names(&self) -> Vec<String> {
        let names = self.inner.names().into_iter();
        names.map(str::to_string).collect()
    }

    fn build_extractor(&self, extractor: &Bound<'_, PyAny>) -> PyResult<AnyExtractor> {
        build_extractor(extractor, Some(self.inner.first().id_types()))
    }
}

#[pymethods]
impl PyMultiTargetDataset {
    fn __len__(&self) -> usize {
        self.inner.first().len()
    }

    //  @pyi-doc:MultiTargetDataset.num_samples:python/vassi/containers/multi_target/__init__.pyi
    /// Number of timestamps, summed over all elements.
    #[getter]
    fn num_samples(&self) -> usize {
        self.inner.first().num_samples()
    }

    //  @pyi-doc:MultiTargetDataset.actors:python/vassi/containers/multi_target/__init__.pyi
    /// Ids of the individuals that are the actor of an element, as pairs ``(group_id, actor_id)``.
    #[getter]
    fn actors(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.inner.first().actors_to_python(py)
    }

    //  @pyi-doc:MultiTargetDataset.individuals:python/vassi/containers/multi_target/__init__.pyi
    /// Ids of all individuals, actors and recipients, as pairs ``(group_id, individual_id)``.
    #[getter]
    fn individuals(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.inner.first().individuals_to_python(py)
    }

    //  @pyi-doc:MultiTargetDataset.category_configs:python/vassi/containers/multi_target/__init__.pyi
    /// Categories and background of each target, in the order of the targets.
    #[getter]
    fn category_configs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let configs = dispatch_targets!(&self.inner, targets => targets.category_configs());
        configs_to_python(py, configs)
    }

    //  @pyi-doc:MultiTargetDataset.y:python/vassi/containers/multi_target/__init__.pyi
    /// Category code of each timestamp, one column per target.
    #[getter]
    fn y(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let codes = dispatch_targets!(&self.inner, targets => targets.y())?;
        Ok(codes_to_python(py, codes).unbind())
    }

    //  @pyi-doc:MultiTargetDataset.labeled:python/vassi/containers/multi_target/__init__.pyi
    /// Boolean mask of the timestamps that have a label, one column per target.
    #[getter]
    fn labeled<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, numpy::PyArray2<bool>>> {
        let labeled = dispatch_targets!(&self.inner, targets => targets.labeled())?;
        Ok(numpy::PyArray2::from_owned_array(py, labeled))
    }

    //  @pyi-doc:MultiTargetDataset.target:python/vassi/containers/multi_target/__init__.pyi
    /// Return the dataset of one target.
    fn target(&self, py: Python<'_>, name: &str) -> PyResult<Py<PyAny>> {
        wrap_dataset(py, self.inner.target(name)?)
    }

    //  @pyi-doc:MultiTargetDataset.with_selection:python/vassi/containers/multi_target/__init__.pyi
    /// Keep or remove the elements of the given actors in every target.
    #[pyo3(signature = (actors, *, discard = false, include_recipients = false))]
    fn with_selection(
        &self,
        py: Python<'_>,
        actors: &Bound<'_, PyAny>,
        discard: bool,
        include_recipients: bool,
    ) -> PyResult<Py<PyAny>> {
        let first = self.inner.first();
        let (actors, mode) = first.selection_from_python(actors, discard, include_recipients)?;
        dispatch_targets!(&self.inner, targets => {
            wrap_targets(py, targets.with_selection(&actors, mode)?)
        })
    }

    //  @pyi-doc:MultiTargetDataset.split:python/vassi/containers/multi_target/__init__.pyi
    /// Split the actors into train and test, with the same actors in every target.
    #[pyo3(signature = (size, *, categories=None, group_by=None, random_state=None))]
    fn split<'py>(
        &self,
        py: Python<'py>,
        size: &Bound<'_, PyAny>,
        categories: Option<&Bound<'_, PyAny>>,
        group_by: Option<&Bound<'_, PyAny>>,
        random_state: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let size = conversions::proportion_from_python("size", size)?;
        let required = required_by_target(categories, &self.inner)?;
        let grouping = optional_unit_grouping(py, group_by, &self.inner.first())?;
        let mut rng = conversions::optional_rng(random_state)?;
        dispatch_targets!(&self.inner, targets => {
            let parts = targets.split(&size, required.as_ref(), grouping.as_ref(), &mut rng)?;
            pair_to_python(py, parts)
        })
    }

    //  @pyi-doc:MultiTargetDataset.k_fold:python/vassi/containers/multi_target/__init__.pyi
    /// Split the actors into ``k`` folds, with the same actors in every target.
    #[pyo3(signature = (k, *, categories=None, group_by=None, random_state=None))]
    fn k_fold<'py>(
        &self,
        py: Python<'py>,
        k: i64,
        categories: Option<&Bound<'_, PyAny>>,
        group_by: Option<&Bound<'_, PyAny>>,
        random_state: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Bound<'py, PyList>> {
        let k = conversions::non_negative("k", k)?;
        let required = required_by_target(categories, &self.inner)?;
        let grouping = optional_unit_grouping(py, group_by, &self.inner.first())?;
        let mut rng = conversions::optional_rng(random_state)?;
        dispatch_targets!(&self.inner, targets => {
            let folds = targets.k_fold(k, required.as_ref(), grouping.as_ref(), &mut rng)?;
            let folds = folds.into_iter().map(|parts| pair_to_python(py, parts));
            PyList::new(py, folds.collect::<PyResult<Vec<_>>>()?)
        })
    }

    //  @pyi-doc:MultiTargetDataset.sample_by_categories:python/vassi/containers/multi_target/__init__.pyi
    /// Draw training samples by the categories of the targets.
    #[allow(clippy::type_complexity)]
    #[pyo3(signature = (category_sizes, extractor, *, pinned=None, min_per_stratum=1, random_state=None))]
    fn sample_by_categories<'py>(
        &self,
        py: Python<'py>,
        category_sizes: &Bound<'_, PyAny>,
        extractor: &Bound<'_, PyAny>,
        pinned: Option<&Bound<'_, PyAny>>,
        min_per_stratum: i64,
        random_state: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(
        Bound<'py, numpy::PyArray2<f64>>,
        Bound<'py, PyAny>,
        Bound<'py, PyDict>,
    )> {
        let min_per_stratum = conversions::non_negative("min_per_stratum", min_per_stratum)?;
        let sizes = by_some_targets(
            "category_sizes",
            Some(category_sizes),
            &self.inner,
            super::sampler::extract_category_sizes,
        )?;
        let pinned = match pinned {
            Some(pinned) => py_backed_ndarray::extract_indices(pinned, "pinned")?.to_vec(),
            None => Vec::new(),
        };
        let extractor = self.build_extractor(extractor)?;
        let mut rng = conversions::optional_rng(random_state)?;
        let sample = dispatch_targets!(&self.inner, targets => {
            targets.sample_by_categories(&sizes, &extractor, pinned, min_per_stratum, &mut rng)
        })?;
        Ok((
            numpy::PyArray2::from_owned_array(py, sample.x),
            codes_to_python(py, sample.y),
            configs_to_python(py, sample.category_configs)?,
        ))
    }

    //  @pyi-doc:MultiTargetDataset.predict:python/vassi/containers/multi_target/__init__.pyi
    /// Predict the probabilities of all targets with one classifier.
    #[pyo3(signature = (model, extractor, *, category_config))]
    fn predict(
        &self,
        py: Python<'_>,
        model: &Bound<'_, PyAny>,
        extractor: &Bound<'_, PyAny>,
        category_config: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let configs = configs_by_target("category_config", category_config)?;
        let model = PyMultiTargetClassifier::new(model, self.owned_names())?;
        let extractor = self.build_extractor(extractor)?;
        dispatch_targets!(&self.inner, targets => {
            wrap_targets(py, targets.predict(&model, &extractor, configs)?)
        })
    }

    //  @pyi-doc:MultiTargetDataset.k_fold_predict:python/vassi/containers/multi_target/__init__.pyi
    /// Predict each actor with a model that was trained on other actors.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (k, model, extractor, sampling_fn, *, categories=None, group_by=None, balance_sample_weights=PySampleWeighting::balanced(), random_state=None))]
    fn k_fold_predict(
        &self,
        py: Python<'_>,
        k: i64,
        model: &Bound<'_, PyAny>,
        extractor: &Bound<'_, PyAny>,
        sampling_fn: &Bound<'_, PyAny>,
        categories: Option<&Bound<'_, PyAny>>,
        group_by: Option<&Bound<'_, PyAny>>,
        balance_sample_weights: PySampleWeighting,
        random_state: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let k = conversions::non_negative("k", k)?;
        let model = PyMultiTargetClassifier::to_fit(model, self.owned_names())?;
        let sampling_fn = MultiTargetSamplingAdapter::new(sampling_fn, extractor)?;
        let extractor = self.build_extractor(extractor)?;
        let required = required_by_target(categories, &self.inner)?;
        let grouping = optional_unit_grouping(py, group_by, &self.inner.first())?;
        let mut rng = conversions::optional_rng(random_state)?;
        dispatch_targets!(&self.inner, targets => {
            wrap_targets(
                py,
                targets.k_fold_predict(
                    k,
                    required.as_ref(),
                    grouping.as_ref(),
                    &model,
                    &extractor,
                    &sampling_fn,
                    balance_sample_weights.as_weighting(),
                    &mut rng,
                )?,
            )
        })
    }

    //  @pyi-doc:MultiTargetDataset.fit:python/vassi/containers/multi_target/__init__.pyi
    /// Train a model for all targets on the whole dataset, in the same way as in a fold.
    #[pyo3(signature = (model, extractor, sampling_fn, *, balance_sample_weights=PySampleWeighting::balanced(), random_state=None))]
    fn fit<'py>(
        &self,
        py: Python<'py>,
        model: &Bound<'_, PyAny>,
        extractor: &Bound<'_, PyAny>,
        sampling_fn: &Bound<'_, PyAny>,
        balance_sample_weights: PySampleWeighting,
        random_state: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(Py<PyAny>, Bound<'py, PyDict>)> {
        let model = PyMultiTargetClassifier::to_fit(model, self.owned_names())?;
        let sampling_fn = MultiTargetSamplingAdapter::new(sampling_fn, extractor)?;
        let extractor = self.build_extractor(extractor)?;
        let mut rng = conversions::optional_rng(random_state)?;
        let weighting = balance_sample_weights.as_weighting();
        let (fitted, configs) = dispatch_targets!(&self.inner, targets => {
            targets.fit(&model, &extractor, &sampling_fn, weighting, &mut rng)
        })?;
        Ok((fitted.into_object(), configs_to_python(py, configs)?))
    }

    //  @pyi-doc:MultiTargetDataset.with_predictions:python/vassi/containers/multi_target/__init__.pyi
    /// Add predicted probabilities for each target, one row per timestamp.
    #[pyo3(signature = (y_proba, *, category_config))]
    fn with_predictions(
        &self,
        py: Python<'_>,
        y_proba: &Bound<'_, PyAny>,
        category_config: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let y_proba = by_target("y_proba", y_proba, |matrix| {
            conversions::extract_proba_2d(matrix, "y_proba")
        })?;
        let configs = configs_by_target("category_config", category_config)?;
        let (y_proba, configs) = (y_proba.into_iter().collect(), configs.into_iter().collect());
        dispatch_targets!(&self.inner, targets => {
            wrap_targets(py, targets.with_predictions(y_proba, configs)?)
        })
    }

    fn __repr__(slf: &Bound<'_, Self>) -> PyResult<String> {
        let targets = &slf.borrow().inner;
        let dataset = targets.first();
        let element = if dataset.is_of_dyads() {
            "Dyad"
        } else {
            "Individual"
        };
        Ok(format!(
            "{}[{element}](len={}, num_samples={}, targets={})",
            slf.get_type().name()?,
            dataset.len(),
            dataset.num_samples(),
            PyList::new(slf.py(), targets.names())?.repr()?,
        ))
    }
}

//  @pyi-doc:PredictedMultiTargetDataset:python/vassi/containers/multi_target/__init__.pyi
/// A dataset with annotations and predictions for several targets.
#[pyclass(name = "PredictedMultiTargetDataset", extends = PyMultiTargetDataset)]
pub struct PyPredictedMultiTargetDataset;

#[pymethods]
impl PyPredictedMultiTargetDataset {
    //  @pyi-doc:PredictedMultiTargetDataset.map_targets:python/vassi/containers/multi_target/__init__.pyi
    /// Replace the dataset of each target with the result of a function.
    fn map_targets(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        function: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let apply = |target: &str, dataset: InnerDataset| -> PyResult<InnerDataset> {
            let mapped = function.call1((target, wrap_dataset(py, dataset)?))?;
            let mapped = mapped
                .cast::<PyAnnotatedPredictedDataset>()
                .map_err(|_| {
                    PyTypeError::new_err(format!(
                        "the function must return an AnnotatedPredictedDataset, got {} for \
                         target {target:?}",
                        python_type_name(&mapped)
                    ))
                })?
                .borrow();
            Ok(mapped.as_super().as_super().inner.clone())
        };
        macro_rules! map_targets {
            ($targets:expr, $variant:ident) => {
                wrap_targets(
                    py,
                    $targets.map_targets(|target, dataset| {
                        let dataset = InnerDataset::$variant(Arc::clone(dataset));
                        match apply(target, dataset).map_err(Error::PythonError)? {
                            InnerDataset::$variant(mapped) => Ok(mapped),
                            _ => Err(Error::TargetElementsDiffer {
                                target: target.to_string(),
                            }),
                        }
                    })?,
                )
            };
        }
        match &self_.as_super().inner {
            InnerMultiTarget::PredictedIndividual(targets) => {
                map_targets!(targets, AnnotatedPredictedIndividual)
            }
            InnerMultiTarget::PredictedDyad(targets) => {
                map_targets!(targets, AnnotatedPredictedDyad)
            }
            _ => unreachable!("the class with predictions holds predicted targets"),
        }
    }

    //  @pyi-doc:PredictedMultiTargetDataset.discretize:python/vassi/containers/multi_target/__init__.pyi
    /// Assign a category of each target to each timestamp from the probabilities.
    #[pyo3(signature = (thresholds = None))]
    fn discretize(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        thresholds: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let targets = &self_.as_super().inner;
        let thresholds = by_some_targets("thresholds", thresholds, targets, |values| {
            Ok(conversions::thresholds_from_python(Some(values))?.unwrap_or_default())
        })?;
        dispatch_predicted_targets!(self_, targets => {
            wrap_targets(py, targets.discretize(&thresholds)?)
        })
    }

    //  @pyi-doc:PredictedMultiTargetDataset.f1_score_timestamps:python/vassi/containers/multi_target/__init__.pyi
    /// Compute the F1 score per category and target from the timestamps.
    #[pyo3(signature = (*, ignore=None, zero_division=0.0))]
    fn f1_score_timestamps<'py>(
        self_: PyRef<'_, Self>,
        py: Python<'py>,
        ignore: Option<&Bound<'_, PyAny>>,
        zero_division: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let ignore = names_by_target("ignore", ignore, &self_.as_super().inner)?;
        let values = dispatch_predicted_targets!(self_, targets => targets.f1_score_timestamps(zero_division, &ignore))?;
        f1_scores_to_python(py, values)
    }

    //  @pyi-doc:PredictedMultiTargetDataset.f1_score_annotations:python/vassi/containers/multi_target/__init__.pyi
    /// Compute the F1 score per category and target from the annotated intervals.
    #[pyo3(signature = (*, ignore=None, zero_division=0.0))]
    fn f1_score_annotations<'py>(
        self_: PyRef<'_, Self>,
        py: Python<'py>,
        ignore: Option<&Bound<'_, PyAny>>,
        zero_division: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let ignore = names_by_target("ignore", ignore, &self_.as_super().inner)?;
        let values = dispatch_predicted_targets!(self_, targets => targets.f1_score_annotations(zero_division, &ignore))?;
        f1_scores_to_python(py, values)
    }

    //  @pyi-doc:PredictedMultiTargetDataset.f1_score_predictions:python/vassi/containers/multi_target/__init__.pyi
    /// Compute the F1 score per category and target from the predicted intervals.
    #[pyo3(signature = (*, ignore=None, zero_division=0.0))]
    fn f1_score_predictions<'py>(
        self_: PyRef<'_, Self>,
        py: Python<'py>,
        ignore: Option<&Bound<'_, PyAny>>,
        zero_division: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let ignore = names_by_target("ignore", ignore, &self_.as_super().inner)?;
        let values = dispatch_predicted_targets!(self_, targets => targets.f1_score_predictions(zero_division, &ignore))?;
        f1_scores_to_python(py, values)
    }

    //  @pyi-doc:PredictedMultiTargetDataset.confusion_timestamps:python/vassi/containers/multi_target/__init__.pyi
    /// Compute the confusion matrix of the timestamps for each target.
    #[pyo3(signature = (*, ignore=None))]
    fn confusion_timestamps<'py>(
        self_: PyRef<'_, Self>,
        py: Python<'py>,
        ignore: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let ignore = names_by_target("ignore", ignore, &self_.as_super().inner)?;
        let values =
            dispatch_predicted_targets!(self_, targets => targets.confusion_timestamps(&ignore))?;
        confusion_to_python(py, values)
    }

    //  @pyi-doc:PredictedMultiTargetDataset.confusion_annotations:python/vassi/containers/multi_target/__init__.pyi
    /// Compute the confusion matrix of the annotated intervals for each target.
    #[pyo3(signature = (*, ignore=None))]
    fn confusion_annotations<'py>(
        self_: PyRef<'_, Self>,
        py: Python<'py>,
        ignore: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let ignore = names_by_target("ignore", ignore, &self_.as_super().inner)?;
        let values =
            dispatch_predicted_targets!(self_, targets => targets.confusion_annotations(&ignore))?;
        confusion_to_python(py, values)
    }

    //  @pyi-doc:PredictedMultiTargetDataset.confusion_predictions:python/vassi/containers/multi_target/__init__.pyi
    /// Compute the confusion matrix of the predicted intervals for each target.
    #[pyo3(signature = (*, ignore=None))]
    fn confusion_predictions<'py>(
        self_: PyRef<'_, Self>,
        py: Python<'py>,
        ignore: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let ignore = names_by_target("ignore", ignore, &self_.as_super().inner)?;
        let values =
            dispatch_predicted_targets!(self_, targets => targets.confusion_predictions(&ignore))?;
        confusion_to_python(py, values)
    }
}
