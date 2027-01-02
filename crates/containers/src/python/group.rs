//! Python class hierarchy for `Group` containers.
//!
//! Eight InnerGroup variants (2 element types x 4 typestates):
//! - `RawIndividual`, `RawDyad`
//! - `AnnotatedIndividual`, `AnnotatedDyad`
//! - `PredictedIndividual`, `PredictedDyad`
//! - `AnnotatedPredictedIndividual`, `AnnotatedPredictedDyad`
//!
//! Four pyclass types:
//! - `PyGroup` (base, subclass)
//! - `PyAnnotatedGroup` (extends PyGroup, subclass)
//! - `PyPredictedGroup` (extends PyGroup)
//! - `PyAnnotatedPredictedGroup` (extends PyAnnotatedGroup)

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::PySet;

use columnar_store::DiscreteDType;
use columnar_store::python::convert::read_options;

use trajectory::python::timestamped::PyTimestampedView;

use crate::Id;
use crate::annotation::{Annotated, Gaps, HasAnnotations, Raw};
use crate::category_config::CategoryConfig;
use crate::element::{Dyad, HasMetadata, Individual};
use crate::group_metrics::{DistanceMatrix, KeypointSource, group_distance_matrix};
use crate::prediction::{HasPredictions, Predicted, TimestampLimit, Unpredicted};
use crate::sample_description::{Describable, SampleDescription};

use super::conversions::{CategoryNames, CleaningPriority, counts_by_name, smooth_each_element};
use super::extractor::{IdTypes, build_extractor};
use super::{conversions, element_ranges};

// ---------------------------------------------------------------------------
// Dispatch macros (local, named with group_ prefix)
// ---------------------------------------------------------------------------

/// Dispatch on all 8 variants, binding the inner group.
macro_rules! group_dispatch_all {
    ($self:expr, $g:ident => $body:expr) => {
        match $self {
            InnerGroup::RawIndividual($g) => $body,
            InnerGroup::RawDyad($g) => $body,
            InnerGroup::AnnotatedIndividual($g) => $body,
            InnerGroup::AnnotatedDyad($g) => $body,
            InnerGroup::PredictedIndividual($g) => $body,
            InnerGroup::PredictedDyad($g) => $body,
            InnerGroup::AnnotatedPredictedIndividual($g) => $body,
            InnerGroup::AnnotatedPredictedDyad($g) => $body,
        }
    };
}

/// Dispatch on the 4 annotated variants only; return $err for others.
macro_rules! group_dispatch_annotated {
    ($self:expr, $g:ident => $body:expr, $err:expr) => {
        match $self {
            InnerGroup::AnnotatedIndividual($g) => $body,
            InnerGroup::AnnotatedDyad($g) => $body,
            InnerGroup::AnnotatedPredictedIndividual($g) => $body,
            InnerGroup::AnnotatedPredictedDyad($g) => $body,
            _ => Err($err),
        }
    };
}

/// Dispatch on the 4 predicted variants only; return $err for others.
macro_rules! group_dispatch_predicted {
    ($self:expr, $g:ident => $body:expr, $err:expr) => {
        match $self {
            InnerGroup::PredictedIndividual($g) => $body,
            InnerGroup::PredictedDyad($g) => $body,
            InnerGroup::AnnotatedPredictedIndividual($g) => $body,
            InnerGroup::AnnotatedPredictedDyad($g) => $body,
            _ => Err($err),
        }
    };
}

/// Dispatch on the 2 annotated and predicted variants only; return a
/// `ValueError` for others.
macro_rules! group_dispatch_annotated_predicted {
    ($self:expr, $g:ident => $body:expr) => {
        match $self {
            InnerGroup::AnnotatedPredictedIndividual($g) => $body,
            InnerGroup::AnnotatedPredictedDyad($g) => $body,
            _ => Err(pyo3::exceptions::PyValueError::new_err(
                "not annotated+predicted",
            )),
        }
    };
}

// ---------------------------------------------------------------------------
// InnerGroup enum (8 variants)
// ---------------------------------------------------------------------------

use crate::Group;

pub(crate) enum InnerGroup {
    RawIndividual(Group<Individual<Raw, Unpredicted>, Raw, Unpredicted>),
    RawDyad(Group<Dyad<Raw, Unpredicted>, Raw, Unpredicted>),
    AnnotatedIndividual(Group<Individual<Annotated, Unpredicted>, Annotated, Unpredicted>),
    AnnotatedDyad(Group<Dyad<Annotated, Unpredicted>, Annotated, Unpredicted>),
    PredictedIndividual(Group<Individual<Raw, Predicted>, Raw, Predicted>),
    PredictedDyad(Group<Dyad<Raw, Predicted>, Raw, Predicted>),
    AnnotatedPredictedIndividual(Group<Individual<Annotated, Predicted>, Annotated, Predicted>),
    AnnotatedPredictedDyad(Group<Dyad<Annotated, Predicted>, Annotated, Predicted>),
}

// ---------------------------------------------------------------------------
// Basic methods (all variants via group_dispatch_all!)
// ---------------------------------------------------------------------------

impl InnerGroup {
    pub(crate) fn num_samples(&self) -> usize {
        group_dispatch_all!(self, g => g.num_samples())
    }

    pub(crate) fn len(&self) -> usize {
        group_dispatch_all!(self, g => g.len())
    }

    pub(crate) fn element_ranges(
        &self,
        py: Python<'_>,
    ) -> PyResult<Vec<(Py<PyAny>, usize, usize)>> {
        let actor_dtype = self.actor_dtype();
        group_dispatch_all!(
            self,
            g => element_ranges::group_element_ranges(py, g, actor_dtype)
        )
    }

    pub(crate) fn distance_matrix(
        &self,
        keypoints: &KeypointSource,
        keypoints_other: Option<&KeypointSource>,
    ) -> crate::Result<DistanceMatrix> {
        group_dispatch_all!(self, g => group_distance_matrix(g, keypoints, keypoints_other))
    }

    pub(crate) fn variant_name(&self) -> &'static str {
        match self {
            InnerGroup::RawIndividual(_) => "Group[Individual]",
            InnerGroup::RawDyad(_) => "Group[Dyad]",
            InnerGroup::AnnotatedIndividual(_) => "AnnotatedGroup[Individual]",
            InnerGroup::AnnotatedDyad(_) => "AnnotatedGroup[Dyad]",
            InnerGroup::PredictedIndividual(_) => "PredictedGroup[Individual]",
            InnerGroup::PredictedDyad(_) => "PredictedGroup[Dyad]",
            InnerGroup::AnnotatedPredictedIndividual(_) => "AnnotatedPredictedGroup[Individual]",
            InnerGroup::AnnotatedPredictedDyad(_) => "AnnotatedPredictedGroup[Dyad]",
        }
    }

    pub(crate) fn actors_cloned(&self) -> BTreeSet<Id> {
        group_dispatch_all!(self, g => g.actors().into_iter().cloned().collect())
    }

    pub(crate) fn individuals_cloned(&self) -> BTreeSet<Id> {
        group_dispatch_all!(self, g => g.individuals().into_iter().cloned().collect())
    }

    /// Fetch the prediction category config from any predicted variant.
    /// Returns a PyErr on non-predicted variants, matching sibling
    /// PyO3 getters (which raise PyValueError directly via `new_err`).
    pub(crate) fn prediction_category_config(
        &self,
    ) -> pyo3::PyResult<&Arc<crate::category_config::CategoryConfig>> {
        group_dispatch_predicted!(
            self,
            g => Ok(g.prediction_category_config()),
            pyo3::exceptions::PyValueError::new_err("not predicted")
        )
    }

    pub(crate) fn actor_dtype(&self) -> &DiscreteDType {
        group_dispatch_all!(self, g => g.actor_dtype())
    }

    fn id_types(&self) -> IdTypes<'_> {
        IdTypes {
            actor: self.actor_dtype(),
            group: None,
        }
    }

    fn annotated_description(&self) -> PyResult<(&Arc<CategoryConfig>, SampleDescription)> {
        group_dispatch_annotated!(
            self,
            g => Ok((g.category_config(), g.describe())),
            pyo3::exceptions::PyValueError::new_err("not annotated")
        )
    }

    fn predicted_description(&self) -> PyResult<(&Arc<CategoryConfig>, SampleDescription)> {
        group_dispatch_predicted!(
            self,
            g => Ok((g.prediction_category_config(), g.describe_predictions()?)),
            pyo3::exceptions::PyValueError::new_err("not predicted")
        )
    }
}

conversions::impl_clean_predictions!(InnerGroup, "group", std::convert::identity);

// ---------------------------------------------------------------------------
// PyClassInitializer chains
// ---------------------------------------------------------------------------

fn init_base(inner: Arc<InnerGroup>) -> PyClassInitializer<PyGroup> {
    PyClassInitializer::from(PyGroup { inner })
}

fn init_annotated(inner: Arc<InnerGroup>) -> PyClassInitializer<PyAnnotatedGroup> {
    init_base(Arc::clone(&inner)).add_subclass(PyAnnotatedGroup)
}

fn init_predicted(inner: Arc<InnerGroup>) -> PyClassInitializer<PyPredictedGroup> {
    init_base(Arc::clone(&inner)).add_subclass(PyPredictedGroup)
}

fn init_annotated_predicted(
    inner: Arc<InnerGroup>,
) -> PyClassInitializer<PyAnnotatedPredictedGroup> {
    init_annotated(Arc::clone(&inner)).add_subclass(PyAnnotatedPredictedGroup)
}

// ---------------------------------------------------------------------------
// wrap_group: dispatch InnerGroup variant -> correct Python subclass
// ---------------------------------------------------------------------------

pub(crate) fn wrap_group(py: Python<'_>, inner: InnerGroup) -> PyResult<Py<PyAny>> {
    let arc = Arc::new(inner);
    match arc.as_ref() {
        InnerGroup::RawIndividual(_) | InnerGroup::RawDyad(_) => {
            Ok(Py::new(py, init_base(arc))?.into_any())
        }
        InnerGroup::AnnotatedIndividual(_) | InnerGroup::AnnotatedDyad(_) => {
            Ok(Py::new(py, init_annotated(arc))?.into_any())
        }
        InnerGroup::PredictedIndividual(_) | InnerGroup::PredictedDyad(_) => {
            Ok(Py::new(py, init_predicted(arc))?.into_any())
        }
        InnerGroup::AnnotatedPredictedIndividual(_) | InnerGroup::AnnotatedPredictedDyad(_) => {
            Ok(Py::new(py, init_annotated_predicted(arc))?.into_any())
        }
    }
}

// ---------------------------------------------------------------------------
// Key conversion helpers for Dyad (Id, Id)
// ---------------------------------------------------------------------------

fn extract_dyad_key(obj: &Bound<'_, PyAny>, dtype: &DiscreteDType) -> PyResult<(Id, Id)> {
    let tup = obj.cast::<pyo3::types::PyTuple>().map_err(|_| {
        pyo3::exceptions::PyTypeError::new_err("dyad key must be a tuple of (actor, recipient)")
    })?;
    if tup.len() != 2 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "dyad key tuple must have exactly 2 elements",
        ));
    }
    let id = |position, role| {
        conversions::id_from_python(&tup.get_item(position)?, dtype, "key", role)
            .map_err(|e| conversions::as_missing_key(e, obj))
    };
    Ok((id(0, "actor")?, id(1, "recipient")?))
}

fn dyad_key_to_python(
    py: Python<'_>,
    a: &Id,
    b: &Id,
    dtype: &DiscreteDType,
) -> PyResult<Py<PyAny>> {
    conversions::element_key_to_python(py, &[a.clone(), b.clone()], dtype)
}

// ---------------------------------------------------------------------------
// GroupIterator
// ---------------------------------------------------------------------------

//  @pyi-doc:GroupIterator:python/vassi/containers/group/__init__.pyi
/// Iterator over the pairs ``(key, element)`` of a group.
#[pyclass(generic)]
pub struct GroupIterator {
    items: Vec<(Py<PyAny>, Py<PyAny>)>,
    index: usize,
}

#[pymethods]
impl GroupIterator {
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
// PyGroup
// ============================================================================

//  @pyi-doc:Group:python/vassi/containers/group/__init__.pyi
/// A set of :term:`individuals <Individual>` that were observed together, for example in one cage or arena.
#[pyclass(name = "Group", subclass)]
pub struct PyGroup {
    pub(crate) inner: Arc<InnerGroup>,
}

#[pymethods]
impl PyGroup {
    //  @pyi-doc:Group.from_trajectories:python/vassi/containers/group/__init__.pyi
    /// Create a group from the trajectories of its individuals.
    #[staticmethod]
    #[pyo3(signature = (trajectories, *, actor_dtype, element_type))]
    fn from_trajectories(
        py: Python<'_>,
        trajectories: &Bound<'_, pyo3::types::PyDict>,
        actor_dtype: &Bound<'_, PyAny>,
        element_type: &str,
    ) -> PyResult<Py<PyAny>> {
        let dtype = conversions::extract_dtype(actor_dtype, "actor_dtype")?;
        let traj_map = conversions::extract_trajectory_map(trajectories, "trajectories", &dtype)?;
        let inner = match element_type {
            "individual" => {
                let g =
                    Group::<Individual>::from_trajectories(traj_map, dtype).map_err(PyErr::from)?;
                InnerGroup::RawIndividual(g)
            }
            "dyad" => {
                let g = Group::<Dyad>::from_trajectories(traj_map, dtype).map_err(PyErr::from)?;
                InnerGroup::RawDyad(g)
            }
            _ => {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "element_type must be 'individual' or 'dyad', got '{element_type}'"
                )));
            }
        };
        wrap_group(py, inner)
    }

    //  @pyi-doc:Group.from_view:python/vassi/containers/group/__init__.pyi
    /// Create a group from a timestamped view with a single group.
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
                let g = Group::<Individual>::from_view(&view).map_err(PyErr::from)?;
                InnerGroup::RawIndividual(g)
            }
            "dyad" => {
                let g = Group::<Dyad>::from_view(&view).map_err(PyErr::from)?;
                InnerGroup::RawDyad(g)
            }
            _ => {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "element_type must be 'individual' or 'dyad', got '{element_type}'"
                )));
            }
        };
        wrap_group(py, inner)
    }

    //  @pyi-doc:Group.from_file:python/vassi/containers/group/__init__.pyi
    /// Create a group from an Arrow IPC file with a single group.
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
                let g = Group::<Individual>::from_file(&path, options).map_err(PyErr::from)?;
                InnerGroup::RawIndividual(g)
            }
            "dyad" => {
                let g = Group::<Dyad>::from_file(&path, options).map_err(PyErr::from)?;
                InnerGroup::RawDyad(g)
            }
            _ => {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "element_type must be 'individual' or 'dyad', got '{element_type}'"
                )));
            }
        };
        wrap_group(py, inner)
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    //  @pyi-doc:Group.num_samples:python/vassi/containers/group/__init__.pyi
    /// Number of timestamps, summed over all elements.
    #[getter]
    fn num_samples(&self) -> usize {
        self.inner.num_samples()
    }

    //  @pyi-doc:Group.actors:python/vassi/containers/group/__init__.pyi
    /// Ids of the individuals that are the actor of an element.
    #[getter]
    fn actors(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let actor_set = self.inner.actors_cloned();
        let dtype = self.inner.actor_dtype();
        let py_set = PySet::empty(py)?;
        for id in &actor_set {
            let py_id = conversions::id_to_python(py, id, dtype)?;
            py_set.add(py_id)?;
        }
        Ok(py_set.into_any().unbind())
    }

    //  @pyi-doc:Group.individuals:python/vassi/containers/group/__init__.pyi
    /// Ids of all individuals, actors and recipients.
    #[getter]
    fn individuals(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let individual_set = self.inner.individuals_cloned();
        let dtype = self.inner.actor_dtype();
        let py_set = PySet::empty(py)?;
        for id in &individual_set {
            let py_id = conversions::id_to_python(py, id, dtype)?;
            py_set.add(py_id)?;
        }
        Ok(py_set.into_any().unbind())
    }

    //  @pyi-doc:Group.describe:python/vassi/containers/group/__init__.pyi
    /// List the intervals of equal labels.
    fn describe(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let desc = group_dispatch_all!(self.inner.as_ref(), g => g.describe());
        conversions::intervals_to_py_list(py, &desc)
    }

    //  @pyi-doc:Group.distance_matrix:python/vassi/containers/group/__init__.pyi
    /// Compute the smallest distances between the individuals of this group.
    #[pyo3(signature = (keypoint_key, keypoint_key_other=None))]
    fn distance_matrix(
        &self,
        py: Python<'_>,
        keypoint_key: &Bound<'_, PyAny>,
        keypoint_key_other: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<super::distance_matrix::PyDistanceMatrix>> {
        let (keypoints, keypoints_other) =
            super::distance_matrix::keypoint_sources(keypoint_key, keypoint_key_other)?;
        let dm = self
            .inner
            .distance_matrix(&keypoints, keypoints_other.as_ref())?;
        Py::new(
            py,
            super::distance_matrix::PyDistanceMatrix::new(
                Arc::new(dm),
                self.inner.actor_dtype().clone(),
            ),
        )
    }

    //  @pyi-doc:Group.element_ranges:python/vassi/containers/group/__init__.pyi
    /// List the range of rows of each element.
    fn element_ranges(&self, py: Python<'_>) -> PyResult<Vec<(Py<PyAny>, usize, usize)>> {
        self.inner.element_ranges(py)
    }

    //  @pyi-doc:Group.sampler:python/vassi/containers/group/__init__.pyi
    /// Create a sampler that draws samples from this group.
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

    //  @pyi-doc:Group.with_annotations:python/vassi/containers/group/__init__.pyi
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
        let inner = match self.inner.as_ref() {
            InnerGroup::RawIndividual(g) => InnerGroup::AnnotatedIndividual(
                g.with_annotations_and_gaps(&obs, cfg, gaps)
                    .map_err(PyErr::from)?,
            ),
            InnerGroup::RawDyad(g) => InnerGroup::AnnotatedDyad(
                g.with_annotations_and_gaps(&obs, cfg, gaps)
                    .map_err(PyErr::from)?,
            ),
            InnerGroup::AnnotatedIndividual(g) => InnerGroup::AnnotatedIndividual(
                g.with_annotations_and_gaps(&obs, cfg, gaps)
                    .map_err(PyErr::from)?,
            ),
            InnerGroup::AnnotatedDyad(g) => InnerGroup::AnnotatedDyad(
                g.with_annotations_and_gaps(&obs, cfg, gaps)
                    .map_err(PyErr::from)?,
            ),
            InnerGroup::PredictedIndividual(g) => InnerGroup::AnnotatedPredictedIndividual(
                g.with_annotations_and_gaps(&obs, cfg, gaps)
                    .map_err(PyErr::from)?,
            ),
            InnerGroup::PredictedDyad(g) => InnerGroup::AnnotatedPredictedDyad(
                g.with_annotations_and_gaps(&obs, cfg, gaps)
                    .map_err(PyErr::from)?,
            ),
            InnerGroup::AnnotatedPredictedIndividual(g) => {
                InnerGroup::AnnotatedPredictedIndividual(
                    g.with_annotations_and_gaps(&obs, cfg, gaps)
                        .map_err(PyErr::from)?,
                )
            }
            InnerGroup::AnnotatedPredictedDyad(g) => InnerGroup::AnnotatedPredictedDyad(
                g.with_annotations_and_gaps(&obs, cfg, gaps)
                    .map_err(PyErr::from)?,
            ),
        };
        wrap_group(py, inner)
    }

    //  @pyi-doc:Group.with_predictions:python/vassi/containers/group/__init__.pyi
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
        let inner = match self.inner.as_ref() {
            InnerGroup::RawIndividual(g) => {
                InnerGroup::PredictedIndividual(g.with_predictions(arr, cfg).map_err(PyErr::from)?)
            }
            InnerGroup::RawDyad(g) => {
                InnerGroup::PredictedDyad(g.with_predictions(arr, cfg).map_err(PyErr::from)?)
            }
            InnerGroup::AnnotatedIndividual(g) => InnerGroup::AnnotatedPredictedIndividual(
                g.with_predictions(arr, cfg).map_err(PyErr::from)?,
            ),
            InnerGroup::AnnotatedDyad(g) => InnerGroup::AnnotatedPredictedDyad(
                g.with_predictions(arr, cfg).map_err(PyErr::from)?,
            ),
            InnerGroup::PredictedIndividual(g) => {
                InnerGroup::PredictedIndividual(g.with_predictions(arr, cfg).map_err(PyErr::from)?)
            }
            InnerGroup::PredictedDyad(g) => {
                InnerGroup::PredictedDyad(g.with_predictions(arr, cfg).map_err(PyErr::from)?)
            }
            InnerGroup::AnnotatedPredictedIndividual(g) => {
                InnerGroup::AnnotatedPredictedIndividual(
                    g.with_predictions(arr, cfg).map_err(PyErr::from)?,
                )
            }
            InnerGroup::AnnotatedPredictedDyad(g) => InnerGroup::AnnotatedPredictedDyad(
                g.with_predictions(arr, cfg).map_err(PyErr::from)?,
            ),
        };
        wrap_group(py, inner)
    }

    //  @pyi-doc:Group.predict:python/vassi/containers/group/__init__.pyi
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
        let extractor = build_extractor(extractor, Some(self.inner.id_types()))?;
        let cfg = super::stubs::extract_prediction_config(category_config)?;
        let inner = match self.inner.as_ref() {
            InnerGroup::RawIndividual(g) => InnerGroup::PredictedIndividual(
                g.predict(&classifier, &extractor, cfg)
                    .map_err(PyErr::from)?,
            ),
            InnerGroup::RawDyad(g) => InnerGroup::PredictedDyad(
                g.predict(&classifier, &extractor, cfg)
                    .map_err(PyErr::from)?,
            ),
            InnerGroup::AnnotatedIndividual(g) => InnerGroup::AnnotatedPredictedIndividual(
                g.predict(&classifier, &extractor, cfg)
                    .map_err(PyErr::from)?,
            ),
            InnerGroup::AnnotatedDyad(g) => InnerGroup::AnnotatedPredictedDyad(
                g.predict(&classifier, &extractor, cfg)
                    .map_err(PyErr::from)?,
            ),
            InnerGroup::PredictedIndividual(g) => InnerGroup::PredictedIndividual(
                g.predict(&classifier, &extractor, cfg)
                    .map_err(PyErr::from)?,
            ),
            InnerGroup::PredictedDyad(g) => InnerGroup::PredictedDyad(
                g.predict(&classifier, &extractor, cfg)
                    .map_err(PyErr::from)?,
            ),
            InnerGroup::AnnotatedPredictedIndividual(g) => {
                InnerGroup::AnnotatedPredictedIndividual(
                    g.predict(&classifier, &extractor, cfg)
                        .map_err(PyErr::from)?,
                )
            }
            InnerGroup::AnnotatedPredictedDyad(g) => InnerGroup::AnnotatedPredictedDyad(
                g.predict(&classifier, &extractor, cfg)
                    .map_err(PyErr::from)?,
            ),
        };
        wrap_group(py, inner)
    }

    //  @pyi-doc:Group.get:python/vassi/containers/group/__init__.pyi
    /// Return the element with the given key.
    fn get(&self, py: Python<'_>, key: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let dtype = self.inner.actor_dtype();
        let actor_id = || {
            conversions::id_from_python(key, dtype, "key", "actor")
                .map_err(|e| conversions::as_missing_key(e, key))
        };
        match self.inner.as_ref() {
            InnerGroup::RawIndividual(g) => {
                let id = actor_id()?;
                let elem = g.get(&id).ok_or_else(|| conversions::missing_key(key))?;
                Ok(Py::new(py, super::individual::wrap_raw(elem))?.into_any())
            }
            InnerGroup::RawDyad(g) => {
                let (a, b) = extract_dyad_key(key, dtype)?;
                let elem = g
                    .get(&(a, b))
                    .ok_or_else(|| conversions::missing_key(key))?;
                Ok(Py::new(py, super::dyad::wrap_raw(elem))?.into_any())
            }
            InnerGroup::AnnotatedIndividual(g) => {
                let id = actor_id()?;
                let elem = g.get(&id).ok_or_else(|| conversions::missing_key(key))?;
                Ok(Py::new(py, super::individual::wrap_annotated(elem))?.into_any())
            }
            InnerGroup::AnnotatedDyad(g) => {
                let (a, b) = extract_dyad_key(key, dtype)?;
                let elem = g
                    .get(&(a, b))
                    .ok_or_else(|| conversions::missing_key(key))?;
                Ok(Py::new(py, super::dyad::wrap_annotated(elem))?.into_any())
            }
            InnerGroup::PredictedIndividual(g) => {
                let id = actor_id()?;
                let elem = g.get(&id).ok_or_else(|| conversions::missing_key(key))?;
                Ok(Py::new(py, super::individual::wrap_predicted(elem))?.into_any())
            }
            InnerGroup::PredictedDyad(g) => {
                let (a, b) = extract_dyad_key(key, dtype)?;
                let elem = g
                    .get(&(a, b))
                    .ok_or_else(|| conversions::missing_key(key))?;
                Ok(Py::new(py, super::dyad::wrap_predicted(elem))?.into_any())
            }
            InnerGroup::AnnotatedPredictedIndividual(g) => {
                let id = actor_id()?;
                let elem = g.get(&id).ok_or_else(|| conversions::missing_key(key))?;
                Ok(Py::new(py, super::individual::wrap_annotated_predicted(elem))?.into_any())
            }
            InnerGroup::AnnotatedPredictedDyad(g) => {
                let (a, b) = extract_dyad_key(key, dtype)?;
                let elem = g
                    .get(&(a, b))
                    .ok_or_else(|| conversions::missing_key(key))?;
                Ok(Py::new(py, super::dyad::wrap_annotated_predicted(elem))?.into_any())
            }
        }
    }

    fn __iter__(&self, py: Python<'_>) -> PyResult<GroupIterator> {
        let dtype = self.inner.actor_dtype();
        let mut items: Vec<(Py<PyAny>, Py<PyAny>)> = Vec::new();
        match self.inner.as_ref() {
            InnerGroup::RawIndividual(g) => {
                for (k, v) in g.iter() {
                    let py_key = conversions::id_to_python(py, k, dtype)?;
                    let py_val = Py::new(py, super::individual::wrap_raw(v))?.into_any();
                    items.push((py_key, py_val));
                }
            }
            InnerGroup::RawDyad(g) => {
                for ((a, b), v) in g.iter() {
                    let py_key = dyad_key_to_python(py, a, b, dtype)?;
                    let py_val = Py::new(py, super::dyad::wrap_raw(v))?.into_any();
                    items.push((py_key, py_val));
                }
            }
            InnerGroup::AnnotatedIndividual(g) => {
                for (k, v) in g.iter() {
                    let py_key = conversions::id_to_python(py, k, dtype)?;
                    let py_val = Py::new(py, super::individual::wrap_annotated(v))?.into_any();
                    items.push((py_key, py_val));
                }
            }
            InnerGroup::AnnotatedDyad(g) => {
                for ((a, b), v) in g.iter() {
                    let py_key = dyad_key_to_python(py, a, b, dtype)?;
                    let py_val = Py::new(py, super::dyad::wrap_annotated(v))?.into_any();
                    items.push((py_key, py_val));
                }
            }
            InnerGroup::PredictedIndividual(g) => {
                for (k, v) in g.iter() {
                    let py_key = conversions::id_to_python(py, k, dtype)?;
                    let py_val = Py::new(py, super::individual::wrap_predicted(v))?.into_any();
                    items.push((py_key, py_val));
                }
            }
            InnerGroup::PredictedDyad(g) => {
                for ((a, b), v) in g.iter() {
                    let py_key = dyad_key_to_python(py, a, b, dtype)?;
                    let py_val = Py::new(py, super::dyad::wrap_predicted(v))?.into_any();
                    items.push((py_key, py_val));
                }
            }
            InnerGroup::AnnotatedPredictedIndividual(g) => {
                for (k, v) in g.iter() {
                    let py_key = conversions::id_to_python(py, k, dtype)?;
                    let py_val =
                        Py::new(py, super::individual::wrap_annotated_predicted(v))?.into_any();
                    items.push((py_key, py_val));
                }
            }
            InnerGroup::AnnotatedPredictedDyad(g) => {
                for ((a, b), v) in g.iter() {
                    let py_key = dyad_key_to_python(py, a, b, dtype)?;
                    let py_val = Py::new(py, super::dyad::wrap_annotated_predicted(v))?.into_any();
                    items.push((py_key, py_val));
                }
            }
        }
        Ok(GroupIterator { items, index: 0 })
    }

    //  @pyi-doc:Group.with_selection:python/vassi/containers/group/__init__.pyi
    /// Keep or remove the elements of the given actors.
    #[pyo3(signature = (actors, *, discard = false))]
    fn with_selection(
        &self,
        py: Python<'_>,
        actors: &Bound<'_, PyAny>,
        discard: bool,
    ) -> PyResult<Py<PyAny>> {
        let dtype = self.inner.actor_dtype();
        let id_set = conversions::extract_id_set(actors, dtype)?;
        let mode = if discard {
            crate::split::SelectionMode::Discard
        } else {
            crate::split::SelectionMode::Select
        };
        let inner = match self.inner.as_ref() {
            InnerGroup::RawIndividual(g) => {
                InnerGroup::RawIndividual(g.with_selection(&id_set, mode).map_err(PyErr::from)?)
            }
            InnerGroup::RawDyad(g) => {
                InnerGroup::RawDyad(g.with_selection(&id_set, mode).map_err(PyErr::from)?)
            }
            InnerGroup::AnnotatedIndividual(g) => InnerGroup::AnnotatedIndividual(
                g.with_selection(&id_set, mode).map_err(PyErr::from)?,
            ),
            InnerGroup::AnnotatedDyad(g) => {
                InnerGroup::AnnotatedDyad(g.with_selection(&id_set, mode).map_err(PyErr::from)?)
            }
            InnerGroup::PredictedIndividual(g) => InnerGroup::PredictedIndividual(
                g.with_selection(&id_set, mode).map_err(PyErr::from)?,
            ),
            InnerGroup::PredictedDyad(g) => {
                InnerGroup::PredictedDyad(g.with_selection(&id_set, mode).map_err(PyErr::from)?)
            }
            InnerGroup::AnnotatedPredictedIndividual(g) => {
                InnerGroup::AnnotatedPredictedIndividual(
                    g.with_selection(&id_set, mode).map_err(PyErr::from)?,
                )
            }
            InnerGroup::AnnotatedPredictedDyad(g) => InnerGroup::AnnotatedPredictedDyad(
                g.with_selection(&id_set, mode).map_err(PyErr::from)?,
            ),
        };
        wrap_group(py, inner)
    }
}

// ============================================================================
// PyAnnotatedGroup
// ============================================================================

//  @pyi-doc:AnnotatedGroup:python/vassi/containers/group/__init__.pyi
/// A :term:`group <Group>`, a set of individuals observed together, with annotations.
#[pyclass(name = "AnnotatedGroup", extends = PyGroup, subclass)]
pub struct PyAnnotatedGroup;

#[pymethods]
impl PyAnnotatedGroup {
    //  @pyi-doc:AnnotatedGroup.y:python/vassi/containers/group/__init__.pyi
    /// Category code of each timestamp as a 1-D array.
    #[getter]
    fn y(self_: PyRef<'_, Self>) -> PyResult<Py<PyAny>> {
        let base = self_.as_super();
        let labels = group_dispatch_annotated!(
            base.inner.as_ref(),
            g => Ok(g.y()),
            pyo3::exceptions::PyValueError::new_err("not annotated")
        )?;
        conversions::labels_to_python(self_.py(), &labels)
    }

    //  @pyi-doc:AnnotatedGroup.labeled:python/vassi/containers/group/__init__.pyi
    /// Boolean mask of the timestamps that have a label.
    #[getter]
    fn labeled(self_: PyRef<'_, Self>) -> PyResult<Py<PyAny>> {
        let base = self_.as_super();
        let labels = group_dispatch_annotated!(
            base.inner.as_ref(),
            g => Ok(g.y()),
            pyo3::exceptions::PyValueError::new_err("not annotated")
        )?;
        conversions::labeled_to_python(self_.py(), &labels)
    }

    //  @pyi-doc:AnnotatedGroup.category_config:python/vassi/containers/group/__init__.pyi
    /// Categories and background of the annotations.
    #[getter]
    fn category_config(
        self_: PyRef<'_, Self>,
    ) -> PyResult<super::category_config::PyCategoryConfig> {
        let base = self_.as_super();
        let cfg = group_dispatch_annotated!(
            base.inner.as_ref(),
            g => Ok(g.category_config()),
            pyo3::exceptions::PyValueError::new_err("not annotated")
        )?;
        Ok(super::category_config::PyCategoryConfig::from_arc(cfg))
    }

    //  @pyi-doc:AnnotatedGroup.annotations:python/vassi/containers/group/__init__.pyi
    /// Annotations as a table with one row per interval.
    #[getter]
    fn annotations(self_: PyRef<'_, Self>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let base = self_.as_super();
        let obs = group_dispatch_annotated!(
            base.inner.as_ref(),
            g => Ok(g.annotations()),
            pyo3::exceptions::PyValueError::new_err("not annotated")
        )?;
        super::conversions::observations_to_python(py, obs)
    }

    //  @pyi-doc:AnnotatedGroup.num_samples_by_category:python/vassi/containers/group/__init__.pyi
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

    //  @pyi-doc:AnnotatedGroup.num_intervals_by_category:python/vassi/containers/group/__init__.pyi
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

// ============================================================================
// PyPredictedGroup
// ============================================================================

//  @pyi-doc:PredictedGroup:python/vassi/containers/group/__init__.pyi
/// A :term:`group <Group>`, a set of individuals observed together, with predictions.
#[pyclass(name = "PredictedGroup", extends = PyGroup)]
pub struct PyPredictedGroup;

#[pymethods]
impl PyPredictedGroup {
    //  @pyi-doc:PredictedGroup.y_pred:python/vassi/containers/group/__init__.pyi
    /// Predicted category code of each timestamp, or ``None``.
    #[getter]
    fn y_pred(self_: PyRef<'_, Self>) -> PyResult<Option<Py<PyAny>>> {
        let base = self_.as_super();
        let y_pred = group_dispatch_predicted!(
            base.inner.as_ref(),
            g => Ok(g.y_pred()),
            pyo3::exceptions::PyValueError::new_err("not predicted")
        )?;
        conversions::predicted_labels_to_python(self_.py(), y_pred)
    }

    //  @pyi-doc:PredictedGroup.y_proba:python/vassi/containers/group/__init__.pyi
    /// Predicted probability of each category at each timestamp.
    #[getter]
    fn y_proba(self_: PyRef<'_, Self>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let base = self_.as_super();
        let col = group_dispatch_predicted!(
            base.inner.as_ref(),
            g => Ok(g.y_proba()),
            pyo3::exceptions::PyValueError::new_err("not predicted")
        )?;
        let arr = col.to_array();
        let py_arr = numpy::PyArray::from_array(py, &arr);
        Ok(py_arr.into_any().unbind())
    }

    //  @pyi-doc:PredictedGroup.prediction_category_config:python/vassi/containers/group/__init__.pyi
    /// Categories and background of the predictions.
    #[getter]
    fn prediction_category_config(
        self_: PyRef<'_, Self>,
    ) -> PyResult<super::category_config::PyCategoryConfig> {
        let base = self_.as_super();
        let cfg = group_dispatch_predicted!(
            base.inner.as_ref(),
            g => Ok(g.prediction_category_config()),
            pyo3::exceptions::PyValueError::new_err("not predicted")
        )?;
        Ok(super::category_config::PyCategoryConfig::from_arc(cfg))
    }

    //  @pyi-doc:PredictedGroup.predictions:python/vassi/containers/group/__init__.pyi
    /// Predicted labels as a table with one row per interval.
    #[getter]
    fn predictions(self_: PyRef<'_, Self>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let base = self_.as_super();
        let obs = group_dispatch_predicted!(
            base.inner.as_ref(),
            g => Ok(g.predictions().map_err(PyErr::from)?),
            pyo3::exceptions::PyValueError::new_err("not predicted")
        )?;
        super::conversions::observations_to_python(py, obs)
    }

    //  @pyi-doc:PredictedGroup.num_samples_by_predicted_category:python/vassi/containers/group/__init__.pyi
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

    //  @pyi-doc:PredictedGroup.num_intervals_by_predicted_category:python/vassi/containers/group/__init__.pyi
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

    //  @pyi-doc:PredictedGroup.smooth:python/vassi/containers/group/__init__.pyi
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
        let inner = match base.inner.as_ref() {
            InnerGroup::PredictedIndividual(g) => {
                InnerGroup::PredictedIndividual(g.smooth(window_size, agg).map_err(PyErr::from)?)
            }
            InnerGroup::PredictedDyad(g) => {
                InnerGroup::PredictedDyad(g.smooth(window_size, agg).map_err(PyErr::from)?)
            }
            _ => return Err(pyo3::exceptions::PyValueError::new_err("not predicted")),
        };
        wrap_group(py, inner)
    }

    //  @pyi-doc:PredictedGroup.smooth_with:python/vassi/containers/group/__init__.pyi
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
        let inner = match base.inner.as_ref() {
            InnerGroup::PredictedIndividual(g) => {
                let closure = smooth_each_element(py, g, dispatcher)?;
                InnerGroup::PredictedIndividual(g.smooth_with(closure).map_err(PyErr::from)?)
            }
            InnerGroup::PredictedDyad(g) => {
                let closure = smooth_each_element(py, g, dispatcher)?;
                InnerGroup::PredictedDyad(g.smooth_with(closure).map_err(PyErr::from)?)
            }
            _ => return Err(pyo3::exceptions::PyValueError::new_err("not predicted")),
        };
        wrap_group(py, inner)
    }

    //  @pyi-doc:PredictedGroup.discretize:python/vassi/containers/group/__init__.pyi
    /// Assign a category to each timestamp from the probabilities.
    #[pyo3(signature = (thresholds = None))]
    fn discretize(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        thresholds: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let base = self_.as_super();
        let thresh = conversions::thresholds_from_python(thresholds)?;
        let inner = match base.inner.as_ref() {
            InnerGroup::PredictedIndividual(g) => {
                InnerGroup::PredictedIndividual(g.discretize(thresh.as_ref()).map_err(PyErr::from)?)
            }
            InnerGroup::PredictedDyad(g) => {
                InnerGroup::PredictedDyad(g.discretize(thresh.as_ref()).map_err(PyErr::from)?)
            }
            _ => return Err(pyo3::exceptions::PyValueError::new_err("not predicted")),
        };
        wrap_group(py, inner)
    }

    //  @pyi-doc:PredictedGroup.clean_predictions:python/vassi/containers/group/__init__.pyi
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
        wrap_group(py, inner)
    }

    //  @pyi-doc:PredictedGroup.resolve_overlapping_predictions:python/vassi/containers/group/__init__.pyi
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
        let inner = match base.inner.as_ref() {
            InnerGroup::PredictedDyad(g) => InnerGroup::PredictedDyad(
                g.resolve_overlapping_predictions(prio, max_bout_gap, drop_partial)
                    .map_err(PyErr::from)?,
            ),
            InnerGroup::PredictedIndividual(_) => {
                return Err(conversions::resolves_dyads_only("group"));
            }
            _ => return Err(pyo3::exceptions::PyValueError::new_err("not predicted")),
        };
        wrap_group(py, inner)
    }
}

// ============================================================================
// PyAnnotatedPredictedGroup
// ============================================================================

//  @pyi-doc:AnnotatedPredictedGroup:python/vassi/containers/group/__init__.pyi
/// A :term:`group <Group>`, a set of individuals observed together, with annotations and predictions.
#[pyclass(name = "AnnotatedPredictedGroup", extends = PyAnnotatedGroup)]
pub struct PyAnnotatedPredictedGroup;

#[pymethods]
impl PyAnnotatedPredictedGroup {
    // Prediction properties (same as PyPredictedGroup, via as_super chain)
    //  @pyi-doc:AnnotatedPredictedGroup.y_pred:python/vassi/containers/group/__init__.pyi
    /// Predicted category code of each timestamp, or ``None``.
    #[getter]
    fn y_pred(self_: PyRef<'_, Self>) -> PyResult<Option<Py<PyAny>>> {
        let annotated = self_.as_super();
        let base = annotated.as_super();
        let y_pred = group_dispatch_predicted!(
            base.inner.as_ref(),
            g => Ok(g.y_pred()),
            pyo3::exceptions::PyValueError::new_err("not predicted")
        )?;
        conversions::predicted_labels_to_python(self_.py(), y_pred)
    }

    //  @pyi-doc:AnnotatedPredictedGroup.y_proba:python/vassi/containers/group/__init__.pyi
    /// Predicted probability of each category at each timestamp.
    #[getter]
    fn y_proba(self_: PyRef<'_, Self>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let annotated = self_.as_super();
        let base = annotated.as_super();
        let col = group_dispatch_predicted!(
            base.inner.as_ref(),
            g => Ok(g.y_proba()),
            pyo3::exceptions::PyValueError::new_err("not predicted")
        )?;
        let arr = col.to_array();
        let py_arr = numpy::PyArray::from_array(py, &arr);
        Ok(py_arr.into_any().unbind())
    }

    //  @pyi-doc:AnnotatedPredictedGroup.prediction_category_config:python/vassi/containers/group/__init__.pyi
    /// Categories and background of the predictions.
    #[getter]
    fn prediction_category_config(
        self_: PyRef<'_, Self>,
    ) -> PyResult<super::category_config::PyCategoryConfig> {
        let annotated = self_.as_super();
        let base = annotated.as_super();
        let cfg = group_dispatch_predicted!(
            base.inner.as_ref(),
            g => Ok(g.prediction_category_config()),
            pyo3::exceptions::PyValueError::new_err("not predicted")
        )?;
        Ok(super::category_config::PyCategoryConfig::from_arc(cfg))
    }

    //  @pyi-doc:AnnotatedPredictedGroup.predictions:python/vassi/containers/group/__init__.pyi
    /// Predicted labels as a table with one row per interval.
    #[getter]
    fn predictions(self_: PyRef<'_, Self>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let annotated = self_.as_super();
        let base = annotated.as_super();
        let obs = group_dispatch_predicted!(
            base.inner.as_ref(),
            g => Ok(g.predictions().map_err(PyErr::from)?),
            pyo3::exceptions::PyValueError::new_err("not predicted")
        )?;
        super::conversions::observations_to_python(py, obs)
    }

    //  @pyi-doc:AnnotatedPredictedGroup.smooth:python/vassi/containers/group/__init__.pyi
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
        let inner = match base.inner.as_ref() {
            InnerGroup::AnnotatedPredictedIndividual(g) => {
                InnerGroup::AnnotatedPredictedIndividual(
                    g.smooth(window_size, agg).map_err(PyErr::from)?,
                )
            }
            InnerGroup::AnnotatedPredictedDyad(g) => {
                InnerGroup::AnnotatedPredictedDyad(g.smooth(window_size, agg).map_err(PyErr::from)?)
            }
            _ => {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "not annotated+predicted",
                ));
            }
        };
        wrap_group(py, inner)
    }

    //  @pyi-doc:AnnotatedPredictedGroup.smooth_with:python/vassi/containers/group/__init__.pyi
    /// Smooth the probabilities of each category with a given function.
    #[pyo3(signature = (smoothing_function))]
    fn smooth_with(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
        smoothing_function: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        // Double as_super: Self → PyAnnotatedGroup → PyGroup
        let annotated = self_.as_super();
        let base = annotated.as_super();
        let category_config = base.inner.prediction_category_config()?;
        let dispatcher = super::conversions::build_smoothing_dispatcher(
            smoothing_function,
            category_config.as_ref(),
        )?;
        let inner = match base.inner.as_ref() {
            InnerGroup::AnnotatedPredictedIndividual(g) => {
                let closure = smooth_each_element(py, g, dispatcher)?;
                InnerGroup::AnnotatedPredictedIndividual(
                    g.smooth_with(closure).map_err(PyErr::from)?,
                )
            }
            InnerGroup::AnnotatedPredictedDyad(g) => {
                let closure = smooth_each_element(py, g, dispatcher)?;
                InnerGroup::AnnotatedPredictedDyad(g.smooth_with(closure).map_err(PyErr::from)?)
            }
            _ => return Err(pyo3::exceptions::PyValueError::new_err("not predicted")),
        };
        wrap_group(py, inner)
    }

    //  @pyi-doc:AnnotatedPredictedGroup.discretize:python/vassi/containers/group/__init__.pyi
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
        let inner = match base.inner.as_ref() {
            InnerGroup::AnnotatedPredictedIndividual(g) => {
                InnerGroup::AnnotatedPredictedIndividual(
                    g.discretize(thresh.as_ref()).map_err(PyErr::from)?,
                )
            }
            InnerGroup::AnnotatedPredictedDyad(g) => InnerGroup::AnnotatedPredictedDyad(
                g.discretize(thresh.as_ref()).map_err(PyErr::from)?,
            ),
            _ => {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "not annotated+predicted",
                ));
            }
        };
        wrap_group(py, inner)
    }

    //  @pyi-doc:AnnotatedPredictedGroup.clean_predictions:python/vassi/containers/group/__init__.pyi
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
        wrap_group(py, inner)
    }

    //  @pyi-doc:AnnotatedPredictedGroup.num_samples_by_predicted_category:python/vassi/containers/group/__init__.pyi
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

    //  @pyi-doc:AnnotatedPredictedGroup.num_intervals_by_predicted_category:python/vassi/containers/group/__init__.pyi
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
    //  @pyi-doc:AnnotatedPredictedGroup.f1_score_timestamps:python/vassi/containers/group/__init__.pyi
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
        let scores = group_dispatch_annotated_predicted!(
            base.inner.as_ref(),
            g => g.f1_score_timestamps(zero_division, &ignore).map_err(PyErr::from)
        )?;
        let cfg = base.inner.prediction_category_config()?;
        let filtered = super::conversions::filter_scores_by_category(cfg, scores, categories)?;
        let arr = numpy::PyArray1::from_vec(py, filtered);
        Ok(arr.into_any().unbind())
    }

    //  @pyi-doc:AnnotatedPredictedGroup.f1_score_annotations:python/vassi/containers/group/__init__.pyi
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
        let scores = group_dispatch_annotated_predicted!(
            base.inner.as_ref(),
            g => g.f1_score_annotations(zero_division, &ignore).map_err(PyErr::from)
        )?;
        let cfg = base.inner.prediction_category_config()?;
        let filtered = super::conversions::filter_scores_by_category(cfg, scores, categories)?;
        let arr = numpy::PyArray1::from_vec(py, filtered);
        Ok(arr.into_any().unbind())
    }

    //  @pyi-doc:AnnotatedPredictedGroup.f1_score_predictions:python/vassi/containers/group/__init__.pyi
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
        let scores = group_dispatch_annotated_predicted!(
            base.inner.as_ref(),
            g => g.f1_score_predictions(zero_division, &ignore).map_err(PyErr::from)
        )?;
        let cfg = base.inner.prediction_category_config()?;
        let filtered = super::conversions::filter_scores_by_category(cfg, scores, categories)?;
        let arr = numpy::PyArray1::from_vec(py, filtered);
        Ok(arr.into_any().unbind())
    }

    //  @pyi-doc:AnnotatedPredictedGroup.confusion_timestamps:python/vassi/containers/group/__init__.pyi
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
        let counts = group_dispatch_annotated_predicted!(
            base.inner.as_ref(),
            g => g.confusion_timestamps(&ignore).map_err(PyErr::from)
        )?;
        super::conversions::confusion_to_python(py, &counts)
    }

    //  @pyi-doc:AnnotatedPredictedGroup.confusion_annotations:python/vassi/containers/group/__init__.pyi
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
        let counts = group_dispatch_annotated_predicted!(
            base.inner.as_ref(),
            g => g.confusion_annotations(&ignore).map_err(PyErr::from)
        )?;
        super::conversions::confusion_to_python(py, &counts)
    }

    //  @pyi-doc:AnnotatedPredictedGroup.confusion_predictions:python/vassi/containers/group/__init__.pyi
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
        let counts = group_dispatch_annotated_predicted!(
            base.inner.as_ref(),
            g => g.confusion_predictions(&ignore).map_err(PyErr::from)
        )?;
        super::conversions::confusion_to_python(py, &counts)
    }

    //  @pyi-doc:AnnotatedPredictedGroup.annotations_with_predicted_category:python/vassi/containers/group/__init__.pyi
    /// Return the annotated intervals with the predicted category of each.
    fn annotations_with_predicted_category(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
    ) -> PyResult<Py<PyAny>> {
        let annotated = self_.as_super();
        let base = annotated.as_super();
        let observations = group_dispatch_annotated_predicted!(
            base.inner.as_ref(),
            g => g.annotations_with_predicted_category().map_err(PyErr::from)
        )?;
        super::conversions::observations_to_python(py, observations)
    }

    //  @pyi-doc:AnnotatedPredictedGroup.predictions_with_true_category:python/vassi/containers/group/__init__.pyi
    /// Return the predicted intervals with the annotated category of each.
    fn predictions_with_true_category(
        self_: PyRef<'_, Self>,
        py: Python<'_>,
    ) -> PyResult<Py<PyAny>> {
        let annotated = self_.as_super();
        let base = annotated.as_super();
        let observations = group_dispatch_annotated_predicted!(
            base.inner.as_ref(),
            g => g.predictions_with_true_category().map_err(PyErr::from)
        )?;
        super::conversions::observations_to_python(py, observations)
    }

    //  @pyi-doc:AnnotatedPredictedGroup.resolve_overlapping_predictions:python/vassi/containers/group/__init__.pyi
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
        let inner = match base.inner.as_ref() {
            InnerGroup::AnnotatedPredictedDyad(g) => InnerGroup::AnnotatedPredictedDyad(
                g.resolve_overlapping_predictions(prio, max_bout_gap, drop_partial)
                    .map_err(PyErr::from)?,
            ),
            InnerGroup::AnnotatedPredictedIndividual(_) => {
                return Err(conversions::resolves_dyads_only("group"));
            }
            _ => {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "not annotated+predicted",
                ));
            }
        };
        wrap_group(py, inner)
    }
}
