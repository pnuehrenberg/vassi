//! Python class hierarchy for `Dataset` containers.
//!
//! Eight InnerDataset variants (2 element types x 4 typestates):
//! - `RawIndividual`, `RawDyad`
//! - `AnnotatedIndividual`, `AnnotatedDyad`
//! - `PredictedIndividual`, `PredictedDyad`
//! - `AnnotatedPredictedIndividual`, `AnnotatedPredictedDyad`
//!
//! Four pyclass types:
//! - `PyDataset` (base, subclass)
//! - `PyAnnotatedDataset` (extends PyDataset, subclass)
//! - `PyPredictedDataset` (extends PyDataset)
//! - `PyAnnotatedPredictedDataset` (extends PyAnnotatedDataset)

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::PySet;

use columnar_store::DiscreteDType;
use columnar_store::python::convert::read_options;
use ndarray::ArcArray2;
use tabular_intervals::{Integer, IntervalTable};
use trajectory::python::timestamped::PyTimestampedView;

use crate::annotation::{Annotated, Gaps, HasAnnotations, Raw};
use crate::any_extractor::AnyExtractor;
use crate::category_config::CategoryConfig;
use crate::element::{Dyad, Element, HasMetadata, Individual};
use crate::error::Result;
use crate::group_metrics::{DistanceMatrix, KeypointSource, dataset_distance_matrices};
use crate::prediction::{HasPredictions, Predicted, TimestampLimit, Unpredicted};
use crate::sample_description::{Describable, SampleDescription};
use crate::sampling::SamplingFunction;
use crate::split::{SelectionMode, SelectionSet};

use super::classifier::PyClassifier;
use super::conversions::{CategoryNames, CleaningPriority, counts_by_name, smooth_each_element};
use super::extractor::{IdTypes, build_extractor};
use super::sampling_fn::SamplingFunctionAdapter;
use super::{conversions, element_ranges, multi_target};

// ---------------------------------------------------------------------------
// Training
// ---------------------------------------------------------------------------

/// A Python sampling function for datasets of type `D`, which are wrapped in
/// `variant`. Its calls receive the Python `extractor`.
fn sampling_adapter<D: Clone, E: Element>(
    sampling_fn: &Bound<'_, PyAny>,
    extractor: &Bound<'_, PyAny>,
    variant: fn(Arc<D>) -> InnerDataset,
) -> PyResult<impl SamplingFunction<D, E>> {
    SamplingFunctionAdapter::new(sampling_fn, extractor, move |py, dataset: &D| {
        wrap_dataset(py, variant(Arc::new(dataset.clone())))
    })
}

macro_rules! do_k_fold_predict {
    ($ds:expr, $in_variant:ident => $out_variant:ident,
     $classifier:expr, $built:expr, $sampling_fn:expr, $extractor:expr,
     $k:expr, $categories:expr, $grouping:expr, $sample_weighting:expr, $rng:expr) => {{
        let adapter = sampling_adapter($sampling_fn, $extractor, InnerDataset::$in_variant)?;
        let result = $ds
            .k_fold_predict(
                $k,
                $categories,
                $grouping,
                &$classifier,
                &$built,
                &adapter,
                $sample_weighting,
                &mut $rng,
            )
            .map_err(PyErr::from)?;
        InnerDataset::$out_variant(Arc::new(result))
    }};
}

// ---------------------------------------------------------------------------
// Dispatch macros (local, named with dataset_ prefix)
// ---------------------------------------------------------------------------

/// Bind the dataset of the listed variants. The others give the fallback.
macro_rules! dispatch_variants {
    ([$($variant:ident),+], $self:expr, $ds:ident => $body:expr $(, $fallback:expr)?) => {
        match $self {
            $(InnerDataset::$variant($ds) => {
                let $ds = &**$ds;
                $body
            })+
            $(_ => $fallback,)?
        }
    };
}

/// Dispatch on all 8 variants, binding the inner dataset.
macro_rules! dataset_dispatch_all {
    ($self:expr, $ds:ident => $body:expr) => {
        dispatch_variants!([RawIndividual, RawDyad, AnnotatedIndividual, AnnotatedDyad, PredictedIndividual, PredictedDyad, AnnotatedPredictedIndividual, AnnotatedPredictedDyad], $self, $ds => $body)
    };
}

/// Dispatch on the 4 annotated variants only; return $err for others.
macro_rules! dataset_dispatch_annotated {
    ($self:expr, $ds:ident => $body:expr, $err:expr) => {
        dispatch_variants!([AnnotatedIndividual, AnnotatedDyad, AnnotatedPredictedIndividual, AnnotatedPredictedDyad], $self, $ds => $body, Err($err))
    };
}

/// Dispatch on the 4 predicted variants only; return $err for others.
macro_rules! dataset_dispatch_predicted {
    ($self:expr, $ds:ident => $body:expr, $err:expr) => {
        dispatch_variants!([PredictedIndividual, PredictedDyad, AnnotatedPredictedIndividual, AnnotatedPredictedDyad], $self, $ds => $body, Err($err))
    };
}

/// Dispatch on the 2 annotated and predicted variants only; return a
/// `ValueError` for others.
macro_rules! dataset_dispatch_annotated_predicted {
    ($self:expr, $ds:ident => $body:expr) => {
        dispatch_variants!([AnnotatedPredictedIndividual, AnnotatedPredictedDyad], $self, $ds => $body, Err(pyo3::exceptions::PyValueError::new_err("not annotated+predicted")))
    };
}

/// Build an `InnerDataset` from a fallible transition of each variant. The
/// first name is the variant to match, the second the one of the result.
macro_rules! dataset_transition {
    ($self:expr, $ds:ident => $body:expr, { $($from:ident => $to:ident,)+ }) => {
        match $self {
            $(InnerDataset::$from($ds) => Ok(InnerDataset::$to(Arc::new($body?))),)+
        }
    };
}

// ---------------------------------------------------------------------------
// InnerDataset enum (8 variants)
// ---------------------------------------------------------------------------

use crate::Dataset;

/// Cloning shares the dataset and its caches.
#[derive(Clone)]
pub(crate) enum InnerDataset {
    RawIndividual(Arc<Dataset<Individual<Raw, Unpredicted>, Raw, Unpredicted>>),
    RawDyad(Arc<Dataset<Dyad<Raw, Unpredicted>, Raw, Unpredicted>>),
    AnnotatedIndividual(Arc<Dataset<Individual<Annotated, Unpredicted>, Annotated, Unpredicted>>),
    AnnotatedDyad(Arc<Dataset<Dyad<Annotated, Unpredicted>, Annotated, Unpredicted>>),
    PredictedIndividual(Arc<Dataset<Individual<Raw, Predicted>, Raw, Predicted>>),
    PredictedDyad(Arc<Dataset<Dyad<Raw, Predicted>, Raw, Predicted>>),
    AnnotatedPredictedIndividual(
        Arc<Dataset<Individual<Annotated, Predicted>, Annotated, Predicted>>,
    ),
    AnnotatedPredictedDyad(Arc<Dataset<Dyad<Annotated, Predicted>, Annotated, Predicted>>),
}

// ---------------------------------------------------------------------------
// Basic methods (all variants via dataset_dispatch_all!)
// ---------------------------------------------------------------------------

impl InnerDataset {
    pub(crate) fn num_samples(&self) -> usize {
        dataset_dispatch_all!(self, ds => ds.num_samples())
    }

    pub(crate) fn len(&self) -> usize {
        dataset_dispatch_all!(self, ds => ds.len())
    }

    pub(crate) fn distance_matrices(
        &self,
        keypoints: &KeypointSource,
        keypoints_other: Option<&KeypointSource>,
    ) -> Result<BTreeMap<crate::Id, Arc<DistanceMatrix>>> {
        dataset_dispatch_all!(
            self,
            ds => dataset_distance_matrices(ds, keypoints, keypoints_other, BTreeMap::new())
        )
    }

    /// `(group_id, actor_id, recipient_id)` for every element, the recipient
    /// present only on a dataset of dyads.
    pub(crate) fn element_identities(&self) -> Vec<(crate::Id, crate::Id, Option<crate::Id>)> {
        fn identities<E, A, P>(
            dataset: &Dataset<E, A, P>,
        ) -> Vec<(crate::Id, crate::Id, Option<crate::Id>)>
        where
            E: crate::element::Element,
            A: crate::annotation::AnnotationState,
            P: crate::prediction::PredictionState,
            Dataset<E, A, P>: crate::element::ElementIterable<E>,
        {
            use crate::element::ElementIterable;
            dataset
                .keyed_elements()
                .into_iter()
                .map(|(group_id, key, _)| {
                    (
                        group_id
                            .expect("a dataset always keys its elements by group")
                            .clone(),
                        E::actor_id(key).clone(),
                        E::recipient_id(key).cloned(),
                    )
                })
                .collect()
        }
        dataset_dispatch_all!(self, ds => identities(ds))
    }

    pub(crate) fn variant_name(&self) -> &'static str {
        match self {
            InnerDataset::RawIndividual(_) => "Dataset[Individual]",
            InnerDataset::RawDyad(_) => "Dataset[Dyad]",
            InnerDataset::AnnotatedIndividual(_) => "AnnotatedDataset[Individual]",
            InnerDataset::AnnotatedDyad(_) => "AnnotatedDataset[Dyad]",
            InnerDataset::PredictedIndividual(_) => "PredictedDataset[Individual]",
            InnerDataset::PredictedDyad(_) => "PredictedDataset[Dyad]",
            InnerDataset::AnnotatedPredictedIndividual(_) => {
                "AnnotatedPredictedDataset[Individual]"
            }
            InnerDataset::AnnotatedPredictedDyad(_) => "AnnotatedPredictedDataset[Dyad]",
        }
    }

    pub(crate) fn group_dtype(&self) -> &DiscreteDType {
        dataset_dispatch_all!(self, ds => ds.group_dtype())
    }

    pub(crate) fn element_ranges(
        &self,
        py: Python<'_>,
    ) -> PyResult<Vec<(Py<PyAny>, usize, usize)>> {
        let actor_dtype = self.actor_dtype();
        let group_dtype = self.group_dtype();
        dataset_dispatch_all!(
            self,
            ds => element_ranges::dataset_element_ranges(py, ds, actor_dtype, group_dtype)
        )
    }

    /// Fetch the prediction category config from any predicted variant.
    /// Returns a PyErr on non-predicted variants, matching sibling
    /// PyO3 getters (which raise PyValueError directly via `new_err`).
    pub(crate) fn prediction_category_config(
        &self,
    ) -> pyo3::PyResult<&Arc<crate::category_config::CategoryConfig>> {
        dataset_dispatch_predicted!(
            self,
            ds => Ok(ds.prediction_category_config()),
            pyo3::exceptions::PyValueError::new_err("not predicted")
        )
    }

    pub(crate) fn actor_dtype(&self) -> &DiscreteDType {
        dataset_dispatch_all!(self, ds => ds.actor_dtype())
    }

    pub(crate) fn id_types(&self) -> IdTypes<'_> {
        IdTypes {
            actor: self.actor_dtype(),
            group: Some(self.group_dtype()),
        }
    }

    pub(crate) fn is_of_dyads(&self) -> bool {
        matches!(
            self,
            InnerDataset::RawDyad(_)
                | InnerDataset::AnnotatedDyad(_)
                | InnerDataset::PredictedDyad(_)
                | InnerDataset::AnnotatedPredictedDyad(_)
        )
    }

    /// The `(group_id, actor_id)` pairs of the actors, as a Python set.
    pub(crate) fn actors_to_python(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.pairs_to_python(py, dataset_dispatch_all!(self, ds => ds.actors()))
    }

    /// The `(group_id, individual_id)` pairs of all participants, as a Python
    /// set.
    pub(crate) fn individuals_to_python(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.pairs_to_python(py, dataset_dispatch_all!(self, ds => ds.individuals()))
    }

    fn pairs_to_python(
        &self,
        py: Python<'_>,
        pairs: BTreeSet<(crate::Id, crate::Id)>,
    ) -> PyResult<Py<PyAny>> {
        let (gdtype, adtype) = (self.group_dtype(), self.actor_dtype());
        let py_set = PySet::empty(py)?;
        for (group, id) in &pairs {
            py_set.add((
                conversions::id_to_python(py, group, gdtype)?,
                conversions::id_to_python(py, id, adtype)?,
            ))?;
        }
        Ok(py_set.into_any().unbind())
    }

    pub(crate) fn with_annotations_and_gaps(
        &self,
        observations: &IntervalTable<Integer>,
        category_config: Arc<CategoryConfig>,
        gaps: Gaps,
    ) -> Result<Self> {
        dataset_transition!(
            self,
            ds => ds.with_annotations_and_gaps(observations, category_config, gaps),
            {
                RawIndividual => AnnotatedIndividual,
                RawDyad => AnnotatedDyad,
                AnnotatedIndividual => AnnotatedIndividual,
                AnnotatedDyad => AnnotatedDyad,
                PredictedIndividual => AnnotatedPredictedIndividual,
                PredictedDyad => AnnotatedPredictedDyad,
                AnnotatedPredictedIndividual => AnnotatedPredictedIndividual,
                AnnotatedPredictedDyad => AnnotatedPredictedDyad,
            }
        )
    }

    pub(crate) fn with_predictions(
        &self,
        y_proba: ArcArray2<f64>,
        category_config: Arc<CategoryConfig>,
    ) -> Result<Self> {
        dataset_transition!(
            self,
            ds => ds.with_predictions(y_proba, category_config),
            {
                RawIndividual => PredictedIndividual,
                RawDyad => PredictedDyad,
                AnnotatedIndividual => AnnotatedPredictedIndividual,
                AnnotatedDyad => AnnotatedPredictedDyad,
                PredictedIndividual => PredictedIndividual,
                PredictedDyad => PredictedDyad,
                AnnotatedPredictedIndividual => AnnotatedPredictedIndividual,
                AnnotatedPredictedDyad => AnnotatedPredictedDyad,
            }
        )
    }

    /// Read the arguments of `with_selection`.
    pub(crate) fn selection_from_python(
        &self,
        actors: &Bound<'_, PyAny>,
        discard: bool,
        include_recipients: bool,
    ) -> PyResult<(SelectionSet, SelectionMode)> {
        let actors =
            conversions::selection_set_from_python(actors, self.actor_dtype(), self.group_dtype())?;
        let mode = match (discard, include_recipients) {
            (false, false) => SelectionMode::Select,
            (true, false) => SelectionMode::Discard,
            (false, true) => SelectionMode::SelectDyads,
            (true, true) => SelectionMode::DiscardDyads,
        };
        Ok((actors, mode))
    }

    pub(crate) fn with_selection(
        &self,
        actors: &SelectionSet,
        mode: SelectionMode,
    ) -> Result<Self> {
        dataset_transition!(
            self,
            ds => ds.with_selection(actors, mode),
            {
                RawIndividual => RawIndividual,
                RawDyad => RawDyad,
                AnnotatedIndividual => AnnotatedIndividual,
                AnnotatedDyad => AnnotatedDyad,
                PredictedIndividual => PredictedIndividual,
                PredictedDyad => PredictedDyad,
                AnnotatedPredictedIndividual => AnnotatedPredictedIndividual,
                AnnotatedPredictedDyad => AnnotatedPredictedDyad,
            }
        )
    }

    pub(crate) fn predict(
        &self,
        model: &PyClassifier,
        extractor: &AnyExtractor,
        category_config: Arc<CategoryConfig>,
    ) -> Result<Self> {
        dataset_transition!(
            self,
            ds => ds.predict(model, extractor, category_config),
            {
                RawIndividual => PredictedIndividual,
                RawDyad => PredictedDyad,
                AnnotatedIndividual => AnnotatedPredictedIndividual,
                AnnotatedDyad => AnnotatedPredictedDyad,
                PredictedIndividual => PredictedIndividual,
                PredictedDyad => PredictedDyad,
                AnnotatedPredictedIndividual => AnnotatedPredictedIndividual,
                AnnotatedPredictedDyad => AnnotatedPredictedDyad,
            }
        )
    }

    /// Discretize the predictions of any predicted variant.
    pub(crate) fn discretize(&self, thresholds: Option<&BTreeMap<String, f64>>) -> Result<Self> {
        match self {
            InnerDataset::PredictedIndividual(ds) => ds
                .discretize(thresholds)
                .map(Arc::new)
                .map(InnerDataset::PredictedIndividual),
            InnerDataset::PredictedDyad(ds) => ds
                .discretize(thresholds)
                .map(Arc::new)
                .map(InnerDataset::PredictedDyad),
            InnerDataset::AnnotatedPredictedIndividual(ds) => ds
                .discretize(thresholds)
                .map(Arc::new)
                .map(InnerDataset::AnnotatedPredictedIndividual),
            InnerDataset::AnnotatedPredictedDyad(ds) => ds
                .discretize(thresholds)
                .map(Arc::new)
                .map(InnerDataset::AnnotatedPredictedDyad),
            _ => unreachable!("only predicted classes call this"),
        }
    }

    fn annotated_description(&self) -> PyResult<(&Arc<CategoryConfig>, SampleDescription)> {
        dataset_dispatch_annotated!(
            self,
            ds => Ok((ds.category_config(), ds.describe())),
            pyo3::exceptions::PyValueError::new_err("not annotated")
        )
    }

    fn predicted_description(&self) -> PyResult<(&Arc<CategoryConfig>, SampleDescription)> {
        dataset_dispatch_predicted!(
            self,
            ds => Ok((ds.prediction_category_config(), ds.describe_predictions()?)),
            pyo3::exceptions::PyValueError::new_err("not predicted")
        )
    }
}

conversions::impl_clean_predictions!(InnerDataset, "dataset", std::ops::Deref::deref);

// ---------------------------------------------------------------------------
// PyClassInitializer chains
// ---------------------------------------------------------------------------

fn init_base(inner: InnerDataset) -> PyClassInitializer<PyDataset> {
    PyClassInitializer::from(PyDataset { inner })
}

fn init_annotated(inner: InnerDataset) -> PyClassInitializer<PyAnnotatedDataset> {
    init_base(inner).add_subclass(PyAnnotatedDataset)
}

fn init_predicted(inner: InnerDataset) -> PyClassInitializer<PyPredictedDataset> {
    init_base(inner).add_subclass(PyPredictedDataset)
}

fn init_annotated_predicted(
    inner: InnerDataset,
) -> PyClassInitializer<PyAnnotatedPredictedDataset> {
    init_annotated(inner).add_subclass(PyAnnotatedPredictedDataset)
}

// ---------------------------------------------------------------------------
// wrap_dataset: dispatch InnerDataset variant -> correct Python subclass
// ---------------------------------------------------------------------------

pub(crate) fn wrap_dataset(py: Python<'_>, inner: InnerDataset) -> PyResult<Py<PyAny>> {
    match inner {
        InnerDataset::RawIndividual(_) | InnerDataset::RawDyad(_) => {
            Ok(Py::new(py, init_base(inner))?.into_any())
        }
        InnerDataset::AnnotatedIndividual(_) | InnerDataset::AnnotatedDyad(_) => {
            Ok(Py::new(py, init_annotated(inner))?.into_any())
        }
        InnerDataset::PredictedIndividual(_) | InnerDataset::PredictedDyad(_) => {
            Ok(Py::new(py, init_predicted(inner))?.into_any())
        }
        InnerDataset::AnnotatedPredictedIndividual(_) | InnerDataset::AnnotatedPredictedDyad(_) => {
            Ok(Py::new(py, init_annotated_predicted(inner))?.into_any())
        }
    }
}

// ---------------------------------------------------------------------------
// DatasetIterator
// ---------------------------------------------------------------------------

//  @pyi-doc:DatasetIterator:python/vassi/containers/dataset/__init__.pyi
/// Iterator over the pairs ``(group_id, group)`` of a dataset.
#[pyclass(generic)]
pub struct DatasetIterator {
    items: Vec<(Py<PyAny>, Py<PyAny>)>,
    index: usize,
}

#[pymethods]
impl DatasetIterator {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(&mut self, py: Python<'_>) -> Option<Py<PyAny>> {
        if self.index < self.items.len() {
            let (k, v) = &self.items[self.index];
            self.index += 1;
            let tup = pyo3::types::PyTuple::new(py, [k.clone_ref(py), v.clone_ref(py)]).ok()?;
            Some(tup.into_any().unbind())
        } else {
            None
        }
    }
}

// ============================================================================
// PyDataset
// ============================================================================

//  @pyi-doc:Dataset:python/vassi/containers/dataset/__init__.pyi
/// A collection of one or more :term:`groups <Group>`, sets of individuals that were observed together.
#[pyclass(name = "Dataset", subclass)]
pub struct PyDataset {
    pub(crate) inner: InnerDataset,
}

#[pymethods]
impl PyDataset {
    //  @pyi-doc:Dataset.from_trajectories:python/vassi/containers/dataset/__init__.pyi
    /// Create a dataset from the trajectories of all individuals.
    #[staticmethod]
    #[pyo3(signature = (trajectories, *, group_dtype, actor_dtype, element_type))]
    fn from_trajectories(
        py: Python<'_>,
        trajectories: &Bound<'_, pyo3::types::PyDict>,
        group_dtype: &Bound<'_, PyAny>,
        actor_dtype: &Bound<'_, PyAny>,
        element_type: &str,
    ) -> PyResult<Py<PyAny>> {
        let gdtype = conversions::extract_dtype(group_dtype, "group_dtype")?;
        let adtype = conversions::extract_dtype(actor_dtype, "actor_dtype")?;
        let traj_map = conversions::extract_nested_trajectory_map(trajectories, &gdtype, &adtype)?;
        let inner = match element_type {
            "individual" => {
                let ds = Dataset::<Individual>::from_trajectories(traj_map, gdtype, adtype)
                    .map_err(PyErr::from)?;
                InnerDataset::RawIndividual(Arc::new(ds))
            }
            "dyad" => {
                let ds = Dataset::<Dyad>::from_trajectories(traj_map, gdtype, adtype)
                    .map_err(PyErr::from)?;
                InnerDataset::RawDyad(Arc::new(ds))
            }
            _ => {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "element_type must be 'individual' or 'dyad', got '{element_type}'"
                )));
            }
        };
        wrap_dataset(py, inner)
    }

    //  @pyi-doc:Dataset.from_view:python/vassi/containers/dataset/__init__.pyi
    /// Create a dataset from a timestamped view.
    #[staticmethod]
    #[pyo3(signature = (view, *, element_type))]
    fn from_view(
        py: Python<'_>,
        view: &Bound<'_, PyTimestampedView>,
        element_type: &str,
    ) -> PyResult<Py<PyAny>> {
        let view = conversions::unsorted_view(view)?;
        let inner = match element_type {
            "individual" => {
                let ds = Dataset::<Individual>::from_view(&view).map_err(PyErr::from)?;
                InnerDataset::RawIndividual(Arc::new(ds))
            }
            "dyad" => {
                let ds = Dataset::<Dyad>::from_view(&view).map_err(PyErr::from)?;
                InnerDataset::RawDyad(Arc::new(ds))
            }
            _ => {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "element_type must be 'individual' or 'dyad', got '{element_type}'"
                )));
            }
        };
        wrap_dataset(py, inner)
    }

    //  @pyi-doc:Dataset.from_file:python/vassi/containers/dataset/__init__.pyi
    /// Create a dataset from an Arrow IPC file.
    #[staticmethod]
    #[pyo3(signature = (path, *, element_type, mmap_threshold = Some(0)))]
    fn from_file(
        py: Python<'_>,
        path: PathBuf,
        element_type: &str,
        mmap_threshold: Option<i128>,
    ) -> PyResult<Py<PyAny>> {
        let options = read_options(mmap_threshold)?;
        let inner = match element_type {
            "individual" => {
                let ds = Dataset::<Individual>::from_file(&path, options).map_err(PyErr::from)?;
                InnerDataset::RawIndividual(Arc::new(ds))
            }
            "dyad" => {
                let ds = Dataset::<Dyad>::from_file(&path, options).map_err(PyErr::from)?;
                InnerDataset::RawDyad(Arc::new(ds))
            }
            _ => {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "element_type must be 'individual' or 'dyad', got '{element_type}'"
                )));
            }
        };
        wrap_dataset(py, inner)
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    //  @pyi-doc:Dataset.num_samples:python/vassi/containers/dataset/__init__.pyi
    /// Number of timestamps, summed over all elements.
    #[getter]
    fn num_samples(&self) -> usize {
        self.inner.num_samples()
    }

    //  @pyi-doc:Dataset.actors:python/vassi/containers/dataset/__init__.pyi
    /// Ids of the individuals that are the actor of an element, as pairs ``(group_id, actor_id)``.
    #[getter]
    fn actors(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.inner.actors_to_python(py)
    }

    //  @pyi-doc:Dataset.individuals:python/vassi/containers/dataset/__init__.pyi
    /// Ids of all individuals, actors and recipients, as pairs ``(group_id, individual_id)``.
    #[getter]
    fn individuals(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.inner.individuals_to_python(py)
    }

    //  @pyi-doc:Dataset.describe:python/vassi/containers/dataset/__init__.pyi
    /// List the intervals of equal labels.
    fn describe(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let desc = dataset_dispatch_all!(&self.inner, ds => ds.describe());
        conversions::intervals_to_py_list(py, &desc)
    }

    //  @pyi-doc:Dataset.distance_matrix:python/vassi/containers/dataset/__init__.pyi
    /// Compute the smallest distances between the individuals of each group.
    #[pyo3(signature = (keypoint_key, keypoint_key_other=None))]
    fn distance_matrix(
        &self,
        py: Python<'_>,
        keypoint_key: &Bound<'_, PyAny>,
        keypoint_key_other: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let (keypoints, keypoints_other) =
            super::distance_matrix::keypoint_sources(keypoint_key, keypoint_key_other)?;
        let matrices = self
            .inner
            .distance_matrices(&keypoints, keypoints_other.as_ref())?;
        super::sampler::dm_map_to_py(py, &matrices, self.inner.id_types())
    }

    //  @pyi-doc:Dataset.element_ranges:python/vassi/containers/dataset/__init__.pyi
    /// List the range of rows of each element.
    fn element_ranges(&self, py: Python<'_>) -> PyResult<Vec<(Py<PyAny>, usize, usize)>> {
        self.inner.element_ranges(py)
    }

    //  @pyi-doc:Dataset.sampler:python/vassi/containers/dataset/__init__.pyi
    /// Create a sampler that draws samples from this dataset.
    #[pyo3(signature = (*, random_state=None))]
    fn sampler(
        self_: &Bound<'_, Self>,
        random_state: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<super::sampler::PySampler> {
        super::sampler::create_sampler(self_.as_any(), random_state)
    }

    fn __repr__(&self) -> String {
        format!(
            "{}(len={}, num_samples={})",
            self.inner.variant_name(),
            self.inner.len(),
            self.inner.num_samples()
        )
    }

    //  @pyi-doc:Dataset.with_annotations:python/vassi/containers/dataset/__init__.pyi
    //  @pyi-doc:PredictedDataset.with_annotations:python/vassi/containers/dataset/__init__.pyi
    //  @pyi-doc:AnnotatedPredictedDataset.with_annotations:python/vassi/containers/dataset/__init__.pyi
    /// Add annotations from a table of intervals.
    #[pyo3(signature = (observations, *, category_config, gaps=Gaps::Background))]
    fn with_annotations(
        &self,
        py: Python<'_>,
        observations: &Bound<'_, PyAny>,
        category_config: &Bound<'_, PyAny>,
        gaps: Gaps,
    ) -> PyResult<Py<PyAny>> {
        if multi_target::is_by_target(observations, category_config)? {
            return multi_target::with_target_annotations(
                py,
                &self.inner,
                observations,
                category_config,
                gaps,
            );
        }
        let obs = super::stubs::extract_integer_interval_table(observations)?;
        let cfg = super::stubs::extract_category_config(category_config)?;
        wrap_dataset(py, self.inner.with_annotations_and_gaps(&obs, cfg, gaps)?)
    }

    //  @pyi-doc:Dataset.with_predictions:python/vassi/containers/dataset/__init__.pyi
    /// Add predicted probabilities, one row per timestamp.
    #[pyo3(signature = (y_proba, *, category_config))]
    fn with_predictions(
        &self,
        py: Python<'_>,
        y_proba: &Bound<'_, PyAny>,
        category_config: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let arr = conversions::extract_proba_2d(y_proba, "y_proba")?;
        let cfg = super::stubs::extract_category_config(category_config)?;
        wrap_dataset(py, self.inner.with_predictions(arr, cfg)?)
    }

    //  @pyi-doc:Dataset.predict:python/vassi/containers/dataset/__init__.pyi
    /// Predict the probability of each category at each timestamp.
    #[pyo3(signature = (model, extractor, *, category_config))]
    fn predict(
        &self,
        py: Python<'_>,
        model: &Bound<'_, PyAny>,
        extractor: &Bound<'_, PyAny>,
        category_config: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let classifier = PyClassifier::new(model.clone().unbind())?;
        let extractor = build_extractor(extractor, Some(self.inner.id_types()))?;
        let cfg = super::stubs::extract_prediction_config(category_config)?;
        wrap_dataset(py, self.inner.predict(&classifier, &extractor, cfg)?)
    }

    //  @pyi-doc:Dataset.get:python/vassi/containers/dataset/__init__.pyi
    /// Return the group with the given id.
    fn get(&self, py: Python<'_>, key: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let gdtype = self.inner.group_dtype();
        let gid = conversions::id_from_python(key, gdtype, "key", "group")
            .map_err(|e| conversions::as_missing_key(e, key))?;
        match &self.inner {
            InnerDataset::RawIndividual(ds) => {
                let g = ds.get(&gid).ok_or_else(|| conversions::missing_key(key))?;
                super::group::wrap_group(py, super::group::InnerGroup::RawIndividual(g.clone()))
            }
            InnerDataset::RawDyad(ds) => {
                let g = ds.get(&gid).ok_or_else(|| conversions::missing_key(key))?;
                super::group::wrap_group(py, super::group::InnerGroup::RawDyad(g.clone()))
            }
            InnerDataset::AnnotatedIndividual(ds) => {
                let g = ds.get(&gid).ok_or_else(|| conversions::missing_key(key))?;
                super::group::wrap_group(
                    py,
                    super::group::InnerGroup::AnnotatedIndividual(g.clone()),
                )
            }
            InnerDataset::AnnotatedDyad(ds) => {
                let g = ds.get(&gid).ok_or_else(|| conversions::missing_key(key))?;
                super::group::wrap_group(py, super::group::InnerGroup::AnnotatedDyad(g.clone()))
            }
            InnerDataset::PredictedIndividual(ds) => {
                let g = ds.get(&gid).ok_or_else(|| conversions::missing_key(key))?;
                super::group::wrap_group(
                    py,
                    super::group::InnerGroup::PredictedIndividual(g.clone()),
                )
            }
            InnerDataset::PredictedDyad(ds) => {
                let g = ds.get(&gid).ok_or_else(|| conversions::missing_key(key))?;
                super::group::wrap_group(py, super::group::InnerGroup::PredictedDyad(g.clone()))
            }
            InnerDataset::AnnotatedPredictedIndividual(ds) => {
                let g = ds.get(&gid).ok_or_else(|| conversions::missing_key(key))?;
                super::group::wrap_group(
                    py,
                    super::group::InnerGroup::AnnotatedPredictedIndividual(g.clone()),
                )
            }
            InnerDataset::AnnotatedPredictedDyad(ds) => {
                let g = ds.get(&gid).ok_or_else(|| conversions::missing_key(key))?;
                super::group::wrap_group(
                    py,
                    super::group::InnerGroup::AnnotatedPredictedDyad(g.clone()),
                )
            }
        }
    }

    fn __iter__(&self, py: Python<'_>) -> PyResult<DatasetIterator> {
        let gdtype = self.inner.group_dtype();
        let mut items: Vec<(Py<PyAny>, Py<PyAny>)> = Vec::new();
        match &self.inner {
            InnerDataset::RawIndividual(ds) => {
                for (gid, g) in ds.iter() {
                    let py_key = conversions::id_to_python(py, gid, gdtype)?;
                    let py_val = super::group::wrap_group(
                        py,
                        super::group::InnerGroup::RawIndividual(g.clone()),
                    )?;
                    items.push((py_key, py_val));
                }
            }
            InnerDataset::RawDyad(ds) => {
                for (gid, g) in ds.iter() {
                    let py_key = conversions::id_to_python(py, gid, gdtype)?;
                    let py_val =
                        super::group::wrap_group(py, super::group::InnerGroup::RawDyad(g.clone()))?;
                    items.push((py_key, py_val));
                }
            }
            InnerDataset::AnnotatedIndividual(ds) => {
                for (gid, g) in ds.iter() {
                    let py_key = conversions::id_to_python(py, gid, gdtype)?;
                    let py_val = super::group::wrap_group(
                        py,
                        super::group::InnerGroup::AnnotatedIndividual(g.clone()),
                    )?;
                    items.push((py_key, py_val));
                }
            }
            InnerDataset::AnnotatedDyad(ds) => {
                for (gid, g) in ds.iter() {
                    let py_key = conversions::id_to_python(py, gid, gdtype)?;
                    let py_val = super::group::wrap_group(
                        py,
                        super::group::InnerGroup::AnnotatedDyad(g.clone()),
                    )?;
                    items.push((py_key, py_val));
                }
            }
            InnerDataset::PredictedIndividual(ds) => {
                for (gid, g) in ds.iter() {
                    let py_key = conversions::id_to_python(py, gid, gdtype)?;
                    let py_val = super::group::wrap_group(
                        py,
                        super::group::InnerGroup::PredictedIndividual(g.clone()),
                    )?;
                    items.push((py_key, py_val));
                }
            }
            InnerDataset::PredictedDyad(ds) => {
                for (gid, g) in ds.iter() {
                    let py_key = conversions::id_to_python(py, gid, gdtype)?;
                    let py_val = super::group::wrap_group(
                        py,
                        super::group::InnerGroup::PredictedDyad(g.clone()),
                    )?;
                    items.push((py_key, py_val));
                }
            }
            InnerDataset::AnnotatedPredictedIndividual(ds) => {
                for (gid, g) in ds.iter() {
                    let py_key = conversions::id_to_python(py, gid, gdtype)?;
                    let py_val = super::group::wrap_group(
                        py,
                        super::group::InnerGroup::AnnotatedPredictedIndividual(g.clone()),
                    )?;
                    items.push((py_key, py_val));
                }
            }
            InnerDataset::AnnotatedPredictedDyad(ds) => {
                for (gid, g) in ds.iter() {
                    let py_key = conversions::id_to_python(py, gid, gdtype)?;
                    let py_val = super::group::wrap_group(
                        py,
                        super::group::InnerGroup::AnnotatedPredictedDyad(g.clone()),
                    )?;
                    items.push((py_key, py_val));
                }
            }
        }
        Ok(DatasetIterator { items, index: 0 })
    }

    //  @pyi-doc:Dataset.with_selection:python/vassi/containers/dataset/__init__.pyi
    /// Keep or remove the elements of the given actors.
    #[pyo3(signature = (actors, *, discard = false, include_recipients = false))]
    fn with_selection(
        &self,
        py: Python<'_>,
        actors: &Bound<'_, PyAny>,
        discard: bool,
        include_recipients: bool,
    ) -> PyResult<Py<PyAny>> {
        let (actors, mode) =
            self.inner
                .selection_from_python(actors, discard, include_recipients)?;
        wrap_dataset(py, self.inner.with_selection(&actors, mode)?)
    }

    //  @pyi-doc:Dataset.split:python/vassi/containers/dataset/__init__.pyi
    /// Split the actors into a train and a test dataset.
    #[pyo3(signature = (size, *, group_by = None, random_state = None))]
    fn split(
        &self,
        py: Python<'_>,
        size: &Bound<'_, PyAny>,
        group_by: Option<&Bound<'_, PyAny>>,
        random_state: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let proportion = conversions::proportion_from_python("size", size)?;
        let grouping = super::grouping::optional_unit_grouping(py, group_by, &self.inner)?;
        let grouping = grouping.as_ref();
        let mut rng = conversions::optional_rng(random_state)?;
        macro_rules! do_split {
            ($ds:expr, $variant:ident) => {{
                let (a, b) = $ds
                    .split(&proportion, grouping, &mut rng)
                    .map_err(PyErr::from)?;
                (
                    InnerDataset::$variant(Arc::new(a)),
                    InnerDataset::$variant(Arc::new(b)),
                )
            }};
        }

        let (a, b) = match &self.inner {
            InnerDataset::RawIndividual(ds) => do_split!(ds, RawIndividual),
            InnerDataset::RawDyad(ds) => do_split!(ds, RawDyad),
            InnerDataset::AnnotatedIndividual(ds) => do_split!(ds, AnnotatedIndividual),
            InnerDataset::AnnotatedDyad(ds) => do_split!(ds, AnnotatedDyad),
            InnerDataset::PredictedIndividual(ds) => do_split!(ds, PredictedIndividual),
            InnerDataset::PredictedDyad(ds) => do_split!(ds, PredictedDyad),
            InnerDataset::AnnotatedPredictedIndividual(ds) => {
                do_split!(ds, AnnotatedPredictedIndividual)
            }
            InnerDataset::AnnotatedPredictedDyad(ds) => do_split!(ds, AnnotatedPredictedDyad),
        };
        let py_a = wrap_dataset(py, a)?;
        let py_b = wrap_dataset(py, b)?;
        let tup = pyo3::types::PyTuple::new(py, [py_a, py_b])?;
        Ok(tup.into_any().unbind())
    }

    //  @pyi-doc:Dataset.k_fold:python/vassi/containers/dataset/__init__.pyi
    /// Split the actors into ``k`` folds.
    #[pyo3(signature = (k, *, group_by = None, random_state = None))]
    fn k_fold(
        &self,
        py: Python<'_>,
        k: i64,
        group_by: Option<&Bound<'_, PyAny>>,
        random_state: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let k = conversions::non_negative("k", k)?;
        let grouping = super::grouping::optional_unit_grouping(py, group_by, &self.inner)?;
        let grouping = grouping.as_ref();
        let mut rng = conversions::optional_rng(random_state)?;

        macro_rules! do_k_fold {
            ($ds:expr, $variant:ident) => {{
                let folds = $ds.k_fold(k, grouping, &mut rng).map_err(PyErr::from)?;
                let list = pyo3::types::PyList::empty(py);
                for (train, test) in folds {
                    let py_train = wrap_dataset(py, InnerDataset::$variant(Arc::new(train)))?;
                    let py_test = wrap_dataset(py, InnerDataset::$variant(Arc::new(test)))?;
                    let tup = pyo3::types::PyTuple::new(py, [py_train, py_test])?;
                    list.append(tup)?;
                }
                Ok(list.into_any().unbind())
            }};
        }

        match &self.inner {
            InnerDataset::RawIndividual(ds) => do_k_fold!(ds, RawIndividual),
            InnerDataset::RawDyad(ds) => do_k_fold!(ds, RawDyad),
            InnerDataset::AnnotatedIndividual(ds) => do_k_fold!(ds, AnnotatedIndividual),
            InnerDataset::AnnotatedDyad(ds) => do_k_fold!(ds, AnnotatedDyad),
            InnerDataset::PredictedIndividual(ds) => do_k_fold!(ds, PredictedIndividual),
            InnerDataset::PredictedDyad(ds) => do_k_fold!(ds, PredictedDyad),
            InnerDataset::AnnotatedPredictedIndividual(ds) => {
                do_k_fold!(ds, AnnotatedPredictedIndividual)
            }
            InnerDataset::AnnotatedPredictedDyad(ds) => do_k_fold!(ds, AnnotatedPredictedDyad),
        }
    }
}

// ============================================================================
// PyAnnotatedDataset
// ============================================================================

//  @pyi-doc:AnnotatedDataset:python/vassi/containers/dataset/__init__.pyi
/// A dataset, a collection of :term:`groups <Group>` of individuals observed together, with annotations.
#[pyclass(name = "AnnotatedDataset", extends = PyDataset, subclass)]
pub struct PyAnnotatedDataset;

#[pymethods]
impl PyAnnotatedDataset {
    //  @pyi-doc:AnnotatedDataset.y:python/vassi/containers/dataset/__init__.pyi
    /// Category code of each timestamp as a 1-D array.
    #[getter]
    fn y(self_: PyRef<'_, Self>) -> PyResult<Py<PyAny>> {
        let base = self_.as_super();
        let labels = dataset_dispatch_annotated!(
            &base.inner,
            ds => Ok(ds.y()),
            pyo3::exceptions::PyValueError::new_err("not annotated")
        )?;
        conversions::labels_to_python(self_.py(), &labels)
    }

    //  @pyi-doc:AnnotatedDataset.labeled:python/vassi/containers/dataset/__init__.pyi
    /// Boolean mask of the timestamps that have a label.
    #[getter]
    fn labeled(self_: PyRef<'_, Self>) -> PyResult<Py<PyAny>> {
        let base = self_.as_super();
        let labels = dataset_dispatch_annotated!(
            &base.inner,
            ds => Ok(ds.y()),
            pyo3::exceptions::PyValueError::new_err("not annotated")
        )?;
        conversions::labeled_to_python(self_.py(), &labels)
    }

    //  @pyi-doc:AnnotatedDataset.category_config:python/vassi/containers/dataset/__init__.pyi
    /// Categories and background of the annotations.
    #[getter]
    fn category_config(
        self_: PyRef<'_, Self>,
    ) -> PyResult<super::category_config::PyCategoryConfig> {
        let base = self_.as_super();
        let cfg = dataset_dispatch_annotated!(
            &base.inner,
            ds => Ok(ds.category_config()),
            pyo3::exceptions::PyValueError::new_err("not annotated")
        )?;
        Ok(super::category_config::PyCategoryConfig::from_arc(cfg))
    }

    //  @pyi-doc:AnnotatedDataset.annotations:python/vassi/containers/dataset/__init__.pyi
    /// Annotations as a table with one row per interval.
    #[getter]
    fn annotations(self_: PyRef<'_, Self>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let base = self_.as_super();
        let obs = dataset_dispatch_annotated!(
            &base.inner,
            ds => Ok(ds.annotations()),
            pyo3::exceptions::PyValueError::new_err("not annotated")
        )?;
        super::conversions::observations_to_python(py, obs)
    }

    //  @pyi-doc:AnnotatedDataset.num_samples_by_category:python/vassi/containers/dataset/__init__.pyi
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

    //  @pyi-doc:AnnotatedDataset.num_intervals_by_category:python/vassi/containers/dataset/__init__.pyi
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

    //  @pyi-doc:AnnotatedDataset.k_fold_predict:python/vassi/containers/dataset/__init__.pyi
    //  @pyi-doc:AnnotatedPredictedDataset.k_fold_predict:python/vassi/containers/dataset/__init__.pyi
    /// Predict each actor with a model that was trained on other actors.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (k, model, extractor, sampling_fn, *, categories=None, group_by=None, balance_sample_weights=super::weighting_fn::PySampleWeighting::balanced(), random_state=None))]
    fn k_fold_predict(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        k: i64,
        model: &Bound<'_, PyAny>,
        extractor: &Bound<'_, PyAny>,
        sampling_fn: &Bound<'_, PyAny>,
        categories: Option<Vec<String>>,
        group_by: Option<&Bound<'_, PyAny>>,
        balance_sample_weights: super::weighting_fn::PySampleWeighting,
        random_state: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let k = conversions::non_negative("k", k)?;
        let base = self_.as_super();
        let classifier = PyClassifier::to_fit(model)?;
        let built = build_extractor(extractor, Some(base.inner.id_types()))?;
        let mut rng = conversions::optional_rng(random_state)?;
        let grouping = super::grouping::optional_unit_grouping(py, group_by, &base.inner)?;
        let grouping = grouping.as_ref();
        let categories = categories.as_deref();
        let sample_weighting = balance_sample_weights.as_weighting();

        let inner = match &base.inner {
            InnerDataset::AnnotatedIndividual(ds) => do_k_fold_predict!(
                ds, AnnotatedIndividual => AnnotatedPredictedIndividual,
                classifier, built, sampling_fn, extractor, k, categories, grouping,
                sample_weighting, rng
            ),
            InnerDataset::AnnotatedDyad(ds) => do_k_fold_predict!(
                ds, AnnotatedDyad => AnnotatedPredictedDyad,
                classifier, built, sampling_fn, extractor, k, categories, grouping,
                sample_weighting, rng
            ),
            InnerDataset::AnnotatedPredictedIndividual(ds) => do_k_fold_predict!(
                ds, AnnotatedPredictedIndividual => AnnotatedPredictedIndividual,
                classifier, built, sampling_fn, extractor, k, categories, grouping,
                sample_weighting, rng
            ),
            InnerDataset::AnnotatedPredictedDyad(ds) => do_k_fold_predict!(
                ds, AnnotatedPredictedDyad => AnnotatedPredictedDyad,
                classifier, built, sampling_fn, extractor, k, categories, grouping,
                sample_weighting, rng
            ),
            _ => {
                return Err(pyo3::exceptions::PyTypeError::new_err(
                    "k_fold_predict requires an annotated dataset",
                ));
            }
        };
        wrap_dataset(py, inner)
    }

    //  @pyi-doc:AnnotatedDataset.fit:python/vassi/containers/dataset/__init__.pyi
    /// Train a model on the whole dataset, in the same way as in a fold.
    #[pyo3(signature = (model, extractor, sampling_fn, *, balance_sample_weights=super::weighting_fn::PySampleWeighting::balanced(), random_state=None))]
    fn fit(
        self_: PyRef<'_, Self>,
        model: &Bound<'_, PyAny>,
        extractor: &Bound<'_, PyAny>,
        sampling_fn: &Bound<'_, PyAny>,
        balance_sample_weights: super::weighting_fn::PySampleWeighting,
        random_state: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(Py<PyAny>, super::category_config::PyCategoryConfig)> {
        let base = self_.as_super();
        let classifier = PyClassifier::to_fit(model)?;
        let built = build_extractor(extractor, Some(base.inner.id_types()))?;
        let mut rng = conversions::optional_rng(random_state)?;
        let sample_weighting = balance_sample_weights.as_weighting();

        macro_rules! do_fit {
            ($ds:expr, $variant:ident) => {{
                let adapter = sampling_adapter(sampling_fn, extractor, InnerDataset::$variant)?;
                $ds.fit(&classifier, &built, &adapter, sample_weighting, &mut rng)
            }};
        }
        let (fitted, category_config) = match &base.inner {
            InnerDataset::AnnotatedIndividual(ds) => do_fit!(ds, AnnotatedIndividual),
            InnerDataset::AnnotatedDyad(ds) => do_fit!(ds, AnnotatedDyad),
            InnerDataset::AnnotatedPredictedIndividual(ds) => {
                do_fit!(ds, AnnotatedPredictedIndividual)
            }
            InnerDataset::AnnotatedPredictedDyad(ds) => do_fit!(ds, AnnotatedPredictedDyad),
            _ => unreachable!("PyAnnotatedDataset only wraps annotated variants"),
        }?;
        let config = super::category_config::PyCategoryConfig::from_arc(&category_config);
        Ok((fitted.into_object(), config))
    }

    //  @pyi-doc:AnnotatedDataset.k_fold:python/vassi/containers/dataset/__init__.pyi
    /// Split the actors into ``k`` folds, with every category in each test part.
    #[pyo3(signature = (k, *, categories=None, group_by=None, random_state=None))]
    fn k_fold(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        k: i64,
        categories: Option<Vec<String>>,
        group_by: Option<&Bound<'_, PyAny>>,
        random_state: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let k = conversions::non_negative("k", k)?;
        let base = self_.as_super();
        let grouping = super::grouping::optional_unit_grouping(py, group_by, &base.inner)?;
        let grouping = grouping.as_ref();
        let mut rng = conversions::optional_rng(random_state)?;
        let cats_ref = categories.as_deref();

        macro_rules! do_validated_k_fold {
            ($ds:expr, $variant:ident) => {{
                let folds = $ds
                    .k_fold_validated(k, cats_ref, grouping, &mut rng)
                    .map_err(PyErr::from)?;
                let list = pyo3::types::PyList::empty(py);
                for (train, test) in folds {
                    let py_train = wrap_dataset(py, InnerDataset::$variant(Arc::new(train)))?;
                    let py_test = wrap_dataset(py, InnerDataset::$variant(Arc::new(test)))?;
                    let tup = pyo3::types::PyTuple::new(py, [py_train, py_test])?;
                    list.append(tup)?;
                }
                Ok(list.into_any().unbind())
            }};
        }

        match &base.inner {
            InnerDataset::AnnotatedIndividual(ds) => do_validated_k_fold!(ds, AnnotatedIndividual),
            InnerDataset::AnnotatedDyad(ds) => do_validated_k_fold!(ds, AnnotatedDyad),
            InnerDataset::AnnotatedPredictedIndividual(ds) => {
                do_validated_k_fold!(ds, AnnotatedPredictedIndividual)
            }
            InnerDataset::AnnotatedPredictedDyad(ds) => {
                do_validated_k_fold!(ds, AnnotatedPredictedDyad)
            }
            _ => unreachable!("PyAnnotatedDataset only wraps annotated variants"),
        }
    }

    //  @pyi-doc:AnnotatedDataset.split:python/vassi/containers/dataset/__init__.pyi
    /// Split the actors into train and test, with every category on both sides.
    #[pyo3(signature = (size, *, categories=None, group_by=None, random_state=None))]
    fn split(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        size: &Bound<'_, PyAny>,
        categories: Option<Vec<String>>,
        group_by: Option<&Bound<'_, PyAny>>,
        random_state: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let base = self_.as_super();
        let proportion = super::conversions::proportion_from_python("size", size)?;
        let grouping = super::grouping::optional_unit_grouping(py, group_by, &base.inner)?;
        let grouping = grouping.as_ref();
        let mut rng = conversions::optional_rng(random_state)?;
        let cats_ref = categories.as_deref();

        macro_rules! do_validated_split {
            ($ds:expr, $variant:ident) => {{
                let (a, b) = $ds
                    .split_validated(&proportion, cats_ref, grouping, &mut rng)
                    .map_err(PyErr::from)?;
                let py_a = wrap_dataset(py, InnerDataset::$variant(Arc::new(a)))?;
                let py_b = wrap_dataset(py, InnerDataset::$variant(Arc::new(b)))?;
                let tup = pyo3::types::PyTuple::new(py, [py_a, py_b])?;
                Ok(tup.into_any().unbind())
            }};
        }

        match &base.inner {
            InnerDataset::AnnotatedIndividual(ds) => do_validated_split!(ds, AnnotatedIndividual),
            InnerDataset::AnnotatedDyad(ds) => do_validated_split!(ds, AnnotatedDyad),
            InnerDataset::AnnotatedPredictedIndividual(ds) => {
                do_validated_split!(ds, AnnotatedPredictedIndividual)
            }
            InnerDataset::AnnotatedPredictedDyad(ds) => {
                do_validated_split!(ds, AnnotatedPredictedDyad)
            }
            _ => unreachable!("PyAnnotatedDataset only wraps annotated variants"),
        }
    }
}

// ============================================================================
// PyPredictedDataset
// ============================================================================

//  @pyi-doc:PredictedDataset:python/vassi/containers/dataset/__init__.pyi
/// A dataset, a collection of :term:`groups <Group>` of individuals observed together, with predictions.
#[pyclass(name = "PredictedDataset", extends = PyDataset)]
pub struct PyPredictedDataset;

#[pymethods]
impl PyPredictedDataset {
    //  @pyi-doc:PredictedDataset.y_pred:python/vassi/containers/dataset/__init__.pyi
    /// Predicted category code of each timestamp, or ``None``.
    #[getter]
    fn y_pred(self_: PyRef<'_, Self>) -> PyResult<Option<Py<PyAny>>> {
        let base = self_.as_super();
        let y_pred = dataset_dispatch_predicted!(
            &base.inner,
            ds => Ok(ds.y_pred()),
            pyo3::exceptions::PyValueError::new_err("not predicted")
        )?;
        conversions::predicted_labels_to_python(self_.py(), y_pred)
    }

    //  @pyi-doc:PredictedDataset.y_proba:python/vassi/containers/dataset/__init__.pyi
    /// Predicted probability of each category at each timestamp.
    #[getter]
    fn y_proba(self_: PyRef<'_, Self>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let base = self_.as_super();
        let col = dataset_dispatch_predicted!(
            &base.inner,
            ds => Ok(ds.y_proba()),
            pyo3::exceptions::PyValueError::new_err("not predicted")
        )?;
        let arr = col.to_array();
        let py_arr = numpy::PyArray::from_array(py, &arr);
        Ok(py_arr.into_any().unbind())
    }

    //  @pyi-doc:PredictedDataset.prediction_category_config:python/vassi/containers/dataset/__init__.pyi
    /// Categories and background of the predictions.
    #[getter]
    fn prediction_category_config(
        self_: PyRef<'_, Self>,
    ) -> PyResult<super::category_config::PyCategoryConfig> {
        let base = self_.as_super();
        let cfg = dataset_dispatch_predicted!(
            &base.inner,
            ds => Ok(ds.prediction_category_config()),
            pyo3::exceptions::PyValueError::new_err("not predicted")
        )?;
        Ok(super::category_config::PyCategoryConfig::from_arc(cfg))
    }

    //  @pyi-doc:PredictedDataset.predictions:python/vassi/containers/dataset/__init__.pyi
    /// Predicted labels as a table with one row per interval.
    #[getter]
    fn predictions(self_: PyRef<'_, Self>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let base = self_.as_super();
        let obs = dataset_dispatch_predicted!(
            &base.inner,
            ds => Ok(ds.predictions().map_err(PyErr::from)?),
            pyo3::exceptions::PyValueError::new_err("not predicted")
        )?;
        super::conversions::observations_to_python(py, obs)
    }

    //  @pyi-doc:PredictedDataset.num_samples_by_predicted_category:python/vassi/containers/dataset/__init__.pyi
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

    //  @pyi-doc:PredictedDataset.num_intervals_by_predicted_category:python/vassi/containers/dataset/__init__.pyi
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

    //  @pyi-doc:PredictedDataset.smooth:python/vassi/containers/dataset/__init__.pyi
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
        let agg = conversions::aggregation_from_python(mode)?;
        let inner = match &base.inner {
            InnerDataset::PredictedIndividual(ds) => InnerDataset::PredictedIndividual(Arc::new(
                ds.smooth(window_size, agg).map_err(PyErr::from)?,
            )),
            InnerDataset::PredictedDyad(ds) => InnerDataset::PredictedDyad(Arc::new(
                ds.smooth(window_size, agg).map_err(PyErr::from)?,
            )),
            _ => return Err(pyo3::exceptions::PyValueError::new_err("not predicted")),
        };
        wrap_dataset(py, inner)
    }

    //  @pyi-doc:PredictedDataset.smooth_with:python/vassi/containers/dataset/__init__.pyi
    /// Smooth the probabilities of each category with a given function.
    #[pyo3(signature = (smoothing_function))]
    fn smooth_with(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        smoothing_function: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let base = self_.as_super();
        let category_config = base.inner.prediction_category_config()?;
        let dispatcher = super::conversions::build_smoothing_dispatcher(
            smoothing_function,
            category_config.as_ref(),
        )?;
        let inner = match &base.inner {
            InnerDataset::PredictedIndividual(ds) => {
                let closure = smooth_each_element(py, ds.as_ref(), dispatcher)?;
                InnerDataset::PredictedIndividual(Arc::new(
                    ds.smooth_with(closure).map_err(PyErr::from)?,
                ))
            }
            InnerDataset::PredictedDyad(ds) => {
                let closure = smooth_each_element(py, ds.as_ref(), dispatcher)?;
                InnerDataset::PredictedDyad(Arc::new(ds.smooth_with(closure).map_err(PyErr::from)?))
            }
            _ => return Err(pyo3::exceptions::PyValueError::new_err("not predicted")),
        };
        wrap_dataset(py, inner)
    }

    //  @pyi-doc:PredictedDataset.discretize:python/vassi/containers/dataset/__init__.pyi
    /// Assign a category to each timestamp from the probabilities.
    #[pyo3(signature = (thresholds = None))]
    fn discretize(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        thresholds: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let base = self_.as_super();
        let thresh = conversions::thresholds_from_python(thresholds)?;
        wrap_dataset(py, base.inner.discretize(thresh.as_ref())?)
    }

    //  @pyi-doc:PredictedDataset.clean_predictions:python/vassi/containers/dataset/__init__.pyi
    /// Fill short gaps and remove short intervals in the predicted labels.
    #[pyo3(signature = (*, max_gap = None, min_duration = None, priority = CleaningPriority::Omitted))]
    fn clean_predictions(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        max_gap: Option<TimestampLimit>,
        min_duration: Option<TimestampLimit>,
        priority: CleaningPriority,
    ) -> PyResult<Py<PyAny>> {
        let base = self_.as_super();
        let inner =
            base.inner
                .clean_predictions(max_gap.as_ref(), min_duration.as_ref(), priority)?;
        wrap_dataset(py, inner)
    }

    //  @pyi-doc:PredictedDataset.resolve_overlapping_predictions:python/vassi/containers/dataset/__init__.pyi
    /// Keep one prediction per actor where those of its dyads overlap.
    #[pyo3(signature = (priority, *, max_bout_gap = None, drop_partial = false))]
    fn resolve_overlapping_predictions(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        priority: &Bound<'_, PyAny>,
        max_bout_gap: Option<i64>,
        drop_partial: bool,
    ) -> PyResult<Py<PyAny>> {
        let base = self_.as_super();
        let prio = conversions::extract_prediction_priority(priority)?;
        let inner = match &base.inner {
            InnerDataset::PredictedDyad(ds) => InnerDataset::PredictedDyad(Arc::new(
                ds.resolve_overlapping_predictions(prio, max_bout_gap, drop_partial)
                    .map_err(PyErr::from)?,
            )),
            InnerDataset::PredictedIndividual(_) => {
                return Err(conversions::resolves_dyads_only("dataset"));
            }
            _ => return Err(pyo3::exceptions::PyValueError::new_err("not predicted")),
        };
        wrap_dataset(py, inner)
    }
}

// ============================================================================
// PyAnnotatedPredictedDataset
// ============================================================================

//  @pyi-doc:AnnotatedPredictedDataset:python/vassi/containers/dataset/__init__.pyi
/// A dataset, a collection of :term:`groups <Group>` of individuals observed together, with annotations and predictions.
#[pyclass(name = "AnnotatedPredictedDataset", extends = PyAnnotatedDataset)]
pub struct PyAnnotatedPredictedDataset;

#[pymethods]
impl PyAnnotatedPredictedDataset {
    // Prediction properties (same as PyPredictedDataset, via as_super chain)
    //  @pyi-doc:AnnotatedPredictedDataset.y_pred:python/vassi/containers/dataset/__init__.pyi
    /// Predicted category code of each timestamp, or ``None``.
    #[getter]
    fn y_pred(self_: PyRef<'_, Self>) -> PyResult<Option<Py<PyAny>>> {
        let annotated = self_.as_super();
        let base = annotated.as_super();
        let y_pred = dataset_dispatch_predicted!(
            &base.inner,
            ds => Ok(ds.y_pred()),
            pyo3::exceptions::PyValueError::new_err("not predicted")
        )?;
        conversions::predicted_labels_to_python(self_.py(), y_pred)
    }

    //  @pyi-doc:AnnotatedPredictedDataset.y_proba:python/vassi/containers/dataset/__init__.pyi
    /// Predicted probability of each category at each timestamp.
    #[getter]
    fn y_proba(self_: PyRef<'_, Self>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let annotated = self_.as_super();
        let base = annotated.as_super();
        let col = dataset_dispatch_predicted!(
            &base.inner,
            ds => Ok(ds.y_proba()),
            pyo3::exceptions::PyValueError::new_err("not predicted")
        )?;
        let arr = col.to_array();
        let py_arr = numpy::PyArray::from_array(py, &arr);
        Ok(py_arr.into_any().unbind())
    }

    //  @pyi-doc:AnnotatedPredictedDataset.prediction_category_config:python/vassi/containers/dataset/__init__.pyi
    /// Categories and background of the predictions.
    #[getter]
    fn prediction_category_config(
        self_: PyRef<'_, Self>,
    ) -> PyResult<super::category_config::PyCategoryConfig> {
        let annotated = self_.as_super();
        let base = annotated.as_super();
        let cfg = dataset_dispatch_predicted!(
            &base.inner,
            ds => Ok(ds.prediction_category_config()),
            pyo3::exceptions::PyValueError::new_err("not predicted")
        )?;
        Ok(super::category_config::PyCategoryConfig::from_arc(cfg))
    }

    //  @pyi-doc:AnnotatedPredictedDataset.predictions:python/vassi/containers/dataset/__init__.pyi
    /// Predicted labels as a table with one row per interval.
    #[getter]
    fn predictions(self_: PyRef<'_, Self>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let annotated = self_.as_super();
        let base = annotated.as_super();
        let obs = dataset_dispatch_predicted!(
            &base.inner,
            ds => Ok(ds.predictions().map_err(PyErr::from)?),
            pyo3::exceptions::PyValueError::new_err("not predicted")
        )?;
        super::conversions::observations_to_python(py, obs)
    }

    //  @pyi-doc:AnnotatedPredictedDataset.smooth:python/vassi/containers/dataset/__init__.pyi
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
        let agg = conversions::aggregation_from_python(mode)?;
        let inner = match &base.inner {
            InnerDataset::AnnotatedPredictedIndividual(ds) => {
                InnerDataset::AnnotatedPredictedIndividual(Arc::new(
                    ds.smooth(window_size, agg).map_err(PyErr::from)?,
                ))
            }
            InnerDataset::AnnotatedPredictedDyad(ds) => InnerDataset::AnnotatedPredictedDyad(
                Arc::new(ds.smooth(window_size, agg).map_err(PyErr::from)?),
            ),
            _ => {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "not annotated+predicted",
                ));
            }
        };
        wrap_dataset(py, inner)
    }

    //  @pyi-doc:AnnotatedPredictedDataset.smooth_with:python/vassi/containers/dataset/__init__.pyi
    /// Smooth the probabilities of each category with a given function.
    #[pyo3(signature = (smoothing_function))]
    fn smooth_with(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        smoothing_function: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        // Double as_super: Self → PyAnnotatedDataset → PyDataset
        let annotated = self_.as_super();
        let base = annotated.as_super();
        let category_config = base.inner.prediction_category_config()?;
        let dispatcher = super::conversions::build_smoothing_dispatcher(
            smoothing_function,
            category_config.as_ref(),
        )?;
        let inner = match &base.inner {
            InnerDataset::AnnotatedPredictedIndividual(ds) => {
                let closure = smooth_each_element(py, ds.as_ref(), dispatcher)?;
                InnerDataset::AnnotatedPredictedIndividual(Arc::new(
                    ds.smooth_with(closure).map_err(PyErr::from)?,
                ))
            }
            InnerDataset::AnnotatedPredictedDyad(ds) => {
                let closure = smooth_each_element(py, ds.as_ref(), dispatcher)?;
                InnerDataset::AnnotatedPredictedDyad(Arc::new(
                    ds.smooth_with(closure).map_err(PyErr::from)?,
                ))
            }
            _ => return Err(pyo3::exceptions::PyValueError::new_err("not predicted")),
        };
        wrap_dataset(py, inner)
    }

    //  @pyi-doc:AnnotatedPredictedDataset.discretize:python/vassi/containers/dataset/__init__.pyi
    /// Assign a category to each timestamp from the probabilities.
    #[pyo3(signature = (thresholds = None))]
    fn discretize(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        thresholds: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let annotated = self_.as_super();
        let base = annotated.as_super();
        let thresh = conversions::thresholds_from_python(thresholds)?;
        wrap_dataset(py, base.inner.discretize(thresh.as_ref())?)
    }

    //  @pyi-doc:AnnotatedPredictedDataset.clean_predictions:python/vassi/containers/dataset/__init__.pyi
    /// Fill short gaps and remove short intervals in the predicted labels.
    #[pyo3(signature = (*, max_gap = None, min_duration = None, priority = CleaningPriority::Omitted))]
    fn clean_predictions(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        max_gap: Option<TimestampLimit>,
        min_duration: Option<TimestampLimit>,
        priority: CleaningPriority,
    ) -> PyResult<Py<PyAny>> {
        let annotated = self_.as_super();
        let base = annotated.as_super();
        let inner =
            base.inner
                .clean_predictions(max_gap.as_ref(), min_duration.as_ref(), priority)?;
        wrap_dataset(py, inner)
    }

    //  @pyi-doc:AnnotatedPredictedDataset.num_samples_by_predicted_category:python/vassi/containers/dataset/__init__.pyi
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

    //  @pyi-doc:AnnotatedPredictedDataset.num_intervals_by_predicted_category:python/vassi/containers/dataset/__init__.pyi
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

    // F1 score methods (AnnotatedPredicted only)
    //  @pyi-doc:AnnotatedPredictedDataset.f1_score_timestamps:python/vassi/containers/dataset/__init__.pyi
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
        let ignore = ignore.unwrap_or_default();
        let scores = dataset_dispatch_annotated_predicted!(
            &base.inner,
            ds => ds.f1_score_timestamps(zero_division, &ignore).map_err(PyErr::from)
        )?;
        let cfg = base.inner.prediction_category_config()?;
        let filtered = super::conversions::filter_scores_by_category(cfg, scores, categories)?;
        let arr = numpy::PyArray1::from_vec(py, filtered);
        Ok(arr.into_any().unbind())
    }

    //  @pyi-doc:AnnotatedPredictedDataset.f1_score_annotations:python/vassi/containers/dataset/__init__.pyi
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
        let ignore = ignore.unwrap_or_default();
        let scores = dataset_dispatch_annotated_predicted!(
            &base.inner,
            ds => ds.f1_score_annotations(zero_division, &ignore).map_err(PyErr::from)
        )?;
        let cfg = base.inner.prediction_category_config()?;
        let filtered = super::conversions::filter_scores_by_category(cfg, scores, categories)?;
        let arr = numpy::PyArray1::from_vec(py, filtered);
        Ok(arr.into_any().unbind())
    }

    //  @pyi-doc:AnnotatedPredictedDataset.f1_score_predictions:python/vassi/containers/dataset/__init__.pyi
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
        let ignore = ignore.unwrap_or_default();
        let scores = dataset_dispatch_annotated_predicted!(
            &base.inner,
            ds => ds.f1_score_predictions(zero_division, &ignore).map_err(PyErr::from)
        )?;
        let cfg = base.inner.prediction_category_config()?;
        let filtered = super::conversions::filter_scores_by_category(cfg, scores, categories)?;
        let arr = numpy::PyArray1::from_vec(py, filtered);
        Ok(arr.into_any().unbind())
    }

    //  @pyi-doc:AnnotatedPredictedDataset.confusion_timestamps:python/vassi/containers/dataset/__init__.pyi
    /// Compute the confusion matrix of the timestamps.
    #[pyo3(signature = (*, ignore=None))]
    fn confusion_timestamps(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        ignore: Option<CategoryNames>,
    ) -> PyResult<Py<PyAny>> {
        let annotated = self_.as_super();
        let base = annotated.as_super();
        let ignore = ignore.unwrap_or_default();
        let counts = dataset_dispatch_annotated_predicted!(
            &base.inner,
            ds => ds.confusion_timestamps(&ignore).map_err(PyErr::from)
        )?;
        super::conversions::confusion_to_python(py, &counts)
    }

    //  @pyi-doc:AnnotatedPredictedDataset.confusion_annotations:python/vassi/containers/dataset/__init__.pyi
    /// Compute the confusion matrix of the annotated intervals.
    #[pyo3(signature = (*, ignore=None))]
    fn confusion_annotations(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        ignore: Option<CategoryNames>,
    ) -> PyResult<Py<PyAny>> {
        let annotated = self_.as_super();
        let base = annotated.as_super();
        let ignore = ignore.unwrap_or_default();
        let counts = dataset_dispatch_annotated_predicted!(
            &base.inner,
            ds => ds.confusion_annotations(&ignore).map_err(PyErr::from)
        )?;
        super::conversions::confusion_to_python(py, &counts)
    }

    //  @pyi-doc:AnnotatedPredictedDataset.confusion_predictions:python/vassi/containers/dataset/__init__.pyi
    /// Compute the confusion matrix of the predicted intervals.
    #[pyo3(signature = (*, ignore=None))]
    fn confusion_predictions(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        ignore: Option<CategoryNames>,
    ) -> PyResult<Py<PyAny>> {
        let annotated = self_.as_super();
        let base = annotated.as_super();
        let ignore = ignore.unwrap_or_default();
        let counts = dataset_dispatch_annotated_predicted!(
            &base.inner,
            ds => ds.confusion_predictions(&ignore).map_err(PyErr::from)
        )?;
        super::conversions::confusion_to_python(py, &counts)
    }

    //  @pyi-doc:AnnotatedPredictedDataset.annotations_with_predicted_category:python/vassi/containers/dataset/__init__.pyi
    /// Return the annotated intervals with the predicted category of each.
    fn annotations_with_predicted_category(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
    ) -> PyResult<Py<PyAny>> {
        let annotated = self_.as_super();
        let base = annotated.as_super();
        let observations = dataset_dispatch_annotated_predicted!(
            &base.inner,
            ds => ds.annotations_with_predicted_category().map_err(PyErr::from)
        )?;
        super::conversions::observations_to_python(py, observations)
    }

    //  @pyi-doc:AnnotatedPredictedDataset.predictions_with_true_category:python/vassi/containers/dataset/__init__.pyi
    /// Return the predicted intervals with the annotated category of each.
    fn predictions_with_true_category(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
    ) -> PyResult<Py<PyAny>> {
        let annotated = self_.as_super();
        let base = annotated.as_super();
        let observations = dataset_dispatch_annotated_predicted!(
            &base.inner,
            ds => ds.predictions_with_true_category().map_err(PyErr::from)
        )?;
        super::conversions::observations_to_python(py, observations)
    }

    //  @pyi-doc:AnnotatedPredictedDataset.resolve_overlapping_predictions:python/vassi/containers/dataset/__init__.pyi
    /// Keep one prediction per actor where those of its dyads overlap.
    #[pyo3(signature = (priority, *, max_bout_gap = None, drop_partial = false))]
    fn resolve_overlapping_predictions(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        priority: &Bound<'_, PyAny>,
        max_bout_gap: Option<i64>,
        drop_partial: bool,
    ) -> PyResult<Py<PyAny>> {
        let annotated = self_.as_super();
        let base = annotated.as_super();
        let prio = conversions::extract_prediction_priority(priority)?;
        let inner = match &base.inner {
            InnerDataset::AnnotatedPredictedDyad(ds) => {
                InnerDataset::AnnotatedPredictedDyad(Arc::new(
                    ds.resolve_overlapping_predictions(prio, max_bout_gap, drop_partial)
                        .map_err(PyErr::from)?,
                ))
            }
            InnerDataset::AnnotatedPredictedIndividual(_) => {
                return Err(conversions::resolves_dyads_only("dataset"));
            }
            _ => {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "not annotated+predicted",
                ));
            }
        };
        wrap_dataset(py, inner)
    }
}
