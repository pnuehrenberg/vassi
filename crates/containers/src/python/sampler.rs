//! The Python class `Sampler`. It owns its container and keeps the distances that
//! it computed for its next calls.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use columnar_store::{ColumnKey, DiscreteDType};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rand::rngs::StdRng;

use crate::Id;
use crate::annotation::{Annotated, Raw};
use crate::any_extractor::AnyExtractor;
use crate::dataset::Dataset;
use crate::element::{Dyad, Individual};
use crate::group::Group;
use crate::group_metrics::DistanceMatrix;
use crate::prediction::{Predicted, Unpredicted};
use crate::sample_description::{Describable, SampleDescription};
use crate::sampler::{InteractionScope, Sampler};

use super::conversions;
use super::dataset::{InnerDataset, PyDataset};
use super::distance_matrix::PyDistanceMatrix;
use super::extractor::{IdTypes, build_extractor};
use super::group::{InnerGroup, PyGroup};
use super::multi_target::PyMultiTargetDataset;
use super::scoping::interaction_scope::{PyAnyDyad, PyThisDyad};

#[derive(Clone)]
enum SamplerContainer {
    GroupIndividualRaw(Arc<Group<Individual<Raw, Unpredicted>, Raw, Unpredicted>>),
    GroupIndividualAnnotated(
        Arc<Group<Individual<Annotated, Unpredicted>, Annotated, Unpredicted>>,
    ),
    GroupIndividualPredicted(Arc<Group<Individual<Raw, Predicted>, Raw, Predicted>>),
    GroupIndividualAnnotatedPredicted(
        Arc<Group<Individual<Annotated, Predicted>, Annotated, Predicted>>,
    ),
    GroupDyadRaw(Arc<Group<Dyad<Raw, Unpredicted>, Raw, Unpredicted>>),
    GroupDyadAnnotated(Arc<Group<Dyad<Annotated, Unpredicted>, Annotated, Unpredicted>>),
    GroupDyadPredicted(Arc<Group<Dyad<Raw, Predicted>, Raw, Predicted>>),
    GroupDyadAnnotatedPredicted(Arc<Group<Dyad<Annotated, Predicted>, Annotated, Predicted>>),
    DatasetIndividualRaw(Arc<Dataset<Individual<Raw, Unpredicted>, Raw, Unpredicted>>),
    DatasetIndividualAnnotated(
        Arc<Dataset<Individual<Annotated, Unpredicted>, Annotated, Unpredicted>>,
    ),
    DatasetIndividualPredicted(Arc<Dataset<Individual<Raw, Predicted>, Raw, Predicted>>),
    DatasetIndividualAnnotatedPredicted(
        Arc<Dataset<Individual<Annotated, Predicted>, Annotated, Predicted>>,
    ),
    DatasetDyadRaw(Arc<Dataset<Dyad<Raw, Unpredicted>, Raw, Unpredicted>>),
    DatasetDyadAnnotated(Arc<Dataset<Dyad<Annotated, Unpredicted>, Annotated, Unpredicted>>),
    DatasetDyadPredicted(Arc<Dataset<Dyad<Raw, Predicted>, Raw, Predicted>>),
    DatasetDyadAnnotatedPredicted(Arc<Dataset<Dyad<Annotated, Predicted>, Annotated, Predicted>>),
}

impl SamplerContainer {
    fn kind_str(&self) -> &'static str {
        match self {
            Self::GroupIndividualRaw(_) => "Group[Individual]",
            Self::GroupIndividualAnnotated(_) => "AnnotatedGroup[Individual]",
            Self::GroupIndividualPredicted(_) => "PredictedGroup[Individual]",
            Self::GroupIndividualAnnotatedPredicted(_) => "AnnotatedPredictedGroup[Individual]",
            Self::GroupDyadRaw(_) => "Group[Dyad]",
            Self::GroupDyadAnnotated(_) => "AnnotatedGroup[Dyad]",
            Self::GroupDyadPredicted(_) => "PredictedGroup[Dyad]",
            Self::GroupDyadAnnotatedPredicted(_) => "AnnotatedPredictedGroup[Dyad]",
            Self::DatasetIndividualRaw(_) => "Dataset[Individual]",
            Self::DatasetIndividualAnnotated(_) => "AnnotatedDataset[Individual]",
            Self::DatasetIndividualPredicted(_) => "PredictedDataset[Individual]",
            Self::DatasetIndividualAnnotatedPredicted(_) => "AnnotatedPredictedDataset[Individual]",
            Self::DatasetDyadRaw(_) => "Dataset[Dyad]",
            Self::DatasetDyadAnnotated(_) => "AnnotatedDataset[Dyad]",
            Self::DatasetDyadPredicted(_) => "PredictedDataset[Dyad]",
            Self::DatasetDyadAnnotatedPredicted(_) => "AnnotatedPredictedDataset[Dyad]",
        }
    }

    /// The type of the actor ids, which is the same in all groups of a dataset.
    fn actor_dtype(&self) -> &DiscreteDType {
        match self {
            Self::GroupIndividualRaw(c) => c.actor_dtype(),
            Self::GroupIndividualAnnotated(c) => c.actor_dtype(),
            Self::GroupIndividualPredicted(c) => c.actor_dtype(),
            Self::GroupIndividualAnnotatedPredicted(c) => c.actor_dtype(),
            Self::GroupDyadRaw(c) => c.actor_dtype(),
            Self::GroupDyadAnnotated(c) => c.actor_dtype(),
            Self::GroupDyadPredicted(c) => c.actor_dtype(),
            Self::GroupDyadAnnotatedPredicted(c) => c.actor_dtype(),
            Self::DatasetIndividualRaw(d) => d.actor_dtype(),
            Self::DatasetIndividualAnnotated(d) => d.actor_dtype(),
            Self::DatasetIndividualPredicted(d) => d.actor_dtype(),
            Self::DatasetIndividualAnnotatedPredicted(d) => d.actor_dtype(),
            Self::DatasetDyadRaw(d) => d.actor_dtype(),
            Self::DatasetDyadAnnotated(d) => d.actor_dtype(),
            Self::DatasetDyadPredicted(d) => d.actor_dtype(),
            Self::DatasetDyadAnnotatedPredicted(d) => d.actor_dtype(),
        }
    }

    /// The type of the group ids of a dataset, `None` for a group.
    fn dataset_group_dtype(&self) -> Option<&DiscreteDType> {
        match self {
            Self::DatasetIndividualRaw(d) => Some(d.group_dtype()),
            Self::DatasetIndividualAnnotated(d) => Some(d.group_dtype()),
            Self::DatasetIndividualPredicted(d) => Some(d.group_dtype()),
            Self::DatasetIndividualAnnotatedPredicted(d) => Some(d.group_dtype()),
            Self::DatasetDyadRaw(d) => Some(d.group_dtype()),
            Self::DatasetDyadAnnotated(d) => Some(d.group_dtype()),
            Self::DatasetDyadPredicted(d) => Some(d.group_dtype()),
            Self::DatasetDyadAnnotatedPredicted(d) => Some(d.group_dtype()),
            _ => None,
        }
    }

    fn id_types(&self) -> IdTypes<'_> {
        IdTypes {
            actor: self.actor_dtype(),
            group: self.dataset_group_dtype(),
        }
    }
}

const DATASET_IDS: &str = "the ids of a dataset include those of its groups";

/// The `dm` argument of a sampler over a group whose individuals have ids of this type.
fn extract_group_dm(
    dm: Option<&Bound<'_, PyAny>>,
    actor_dtype: &DiscreteDType,
) -> PyResult<Option<Arc<DistanceMatrix>>> {
    let Some(dm) = dm else {
        return Ok(None);
    };
    let py_dm = dm.extract::<PyRef<'_, PyDistanceMatrix>>().map_err(|_| {
        PyTypeError::new_err(
            "this sampler wraps a Group container; dm must be a \
             DistanceMatrix (not a dict).",
        )
    })?;
    Ok(Some(py_dm.for_individuals(actor_dtype)?))
}

/// The `dm` argument of a sampler over a dataset with these ids: a mapping from
/// group id to matrix.
fn extract_dataset_dm(
    dm: Option<&Bound<'_, PyAny>>,
    ids: IdTypes<'_>,
) -> PyResult<Option<Arc<DatasetDistances>>> {
    let Some(dm) = dm else {
        return Ok(None);
    };
    let mapping = dm.cast::<pyo3::types::PyMapping>().map_err(|_| {
        PyTypeError::new_err(
            "this sampler wraps a Dataset container; dm must be a \
             dict[int | str, DistanceMatrix] (not a DistanceMatrix).",
        )
    })?;
    let group_dtype = ids.group.expect(DATASET_IDS);
    let mut distances = DatasetDistances::new();
    for key in mapping.keys()?.iter() {
        let group = conversions::id_from_python(&key, group_dtype, "dm", "group")?;
        let matrix = mapping
            .get_item(&key)?
            .extract::<PyRef<'_, PyDistanceMatrix>>()?;
        distances.insert(group, matrix.for_individuals(ids.actor)?);
    }
    Ok(Some(Arc::new(distances)))
}

/// One matrix per group.
type DatasetDistances = BTreeMap<Id, Arc<DistanceMatrix>>;

/// The distances computed last, with the column they were computed from. The
/// samplers that share a cache share the container, which leaves the column as
/// the only thing the distances depend on.
enum DmCache {
    Empty,
    Group(ColumnKey, Arc<DistanceMatrix>),
    Dataset(ColumnKey, Arc<DatasetDistances>),
}

/// Distances of one container shape and their variant of [`DmCache`].
trait CachedDistances {
    fn entry(column: ColumnKey, distances: Arc<Self>) -> DmCache;
    fn of(cache: &DmCache) -> Option<(&ColumnKey, &Arc<Self>)>;
}

impl CachedDistances for DistanceMatrix {
    fn entry(column: ColumnKey, distances: Arc<Self>) -> DmCache {
        DmCache::Group(column, distances)
    }
    fn of(cache: &DmCache) -> Option<(&ColumnKey, &Arc<Self>)> {
        match cache {
            DmCache::Group(column, distances) => Some((column, distances)),
            _ => None,
        }
    }
}

impl CachedDistances for DatasetDistances {
    fn entry(column: ColumnKey, distances: Arc<Self>) -> DmCache {
        DmCache::Dataset(column, distances)
    }
    fn of(cache: &DmCache) -> Option<(&ColumnKey, &Arc<Self>)> {
        match cache {
            DmCache::Dataset(column, distances) => Some((column, distances)),
            _ => None,
        }
    }
}

macro_rules! sampler_dispatch_arms {
    ($ps:expr, $sampler:ident, $body:expr, $($variant:ident),+ $(,)?) => {
        match &$ps.container {
            $(SamplerContainer::$variant(c) => {
                let $sampler = Sampler::from_parts(
                    c.as_ref(),
                    Arc::clone(&$ps.description),
                    Arc::clone(&$ps.excluded),
                    Arc::clone(&$ps.pinned),
                    $ps.rng.clone(),
                );
                $body
            })+
        }
    };
}

/// Run `$body` with the container of any variant.
macro_rules! dispatch_sampler {
    ($ps:expr, $sampler:ident, $body:expr) => {
        sampler_dispatch_arms!(
            $ps,
            $sampler,
            $body,
            GroupIndividualRaw,
            GroupIndividualAnnotated,
            GroupIndividualPredicted,
            GroupIndividualAnnotatedPredicted,
            GroupDyadRaw,
            GroupDyadAnnotated,
            GroupDyadPredicted,
            GroupDyadAnnotatedPredicted,
            DatasetIndividualRaw,
            DatasetIndividualAnnotated,
            DatasetIndividualPredicted,
            DatasetIndividualAnnotatedPredicted,
            DatasetDyadRaw,
            DatasetDyadAnnotated,
            DatasetDyadPredicted,
            DatasetDyadAnnotatedPredicted,
        )
    };
}

/// Run `$body` with the container of an annotated variant.
macro_rules! dispatch_annotated_sampler {
    ($ps:expr, $sampler:ident, $body:expr) => {
        match &$ps.container {
            SamplerContainer::GroupIndividualAnnotated(c) => {
                let $sampler = Sampler::from_parts(
                    c.as_ref(),
                    Arc::clone(&$ps.description),
                    Arc::clone(&$ps.excluded),
                    Arc::clone(&$ps.pinned),
                    $ps.rng.clone(),
                );
                $body
            }
            SamplerContainer::GroupIndividualAnnotatedPredicted(c) => {
                let $sampler = Sampler::from_parts(
                    c.as_ref(),
                    Arc::clone(&$ps.description),
                    Arc::clone(&$ps.excluded),
                    Arc::clone(&$ps.pinned),
                    $ps.rng.clone(),
                );
                $body
            }
            SamplerContainer::GroupDyadAnnotated(c) => {
                let $sampler = Sampler::from_parts(
                    c.as_ref(),
                    Arc::clone(&$ps.description),
                    Arc::clone(&$ps.excluded),
                    Arc::clone(&$ps.pinned),
                    $ps.rng.clone(),
                );
                $body
            }
            SamplerContainer::GroupDyadAnnotatedPredicted(c) => {
                let $sampler = Sampler::from_parts(
                    c.as_ref(),
                    Arc::clone(&$ps.description),
                    Arc::clone(&$ps.excluded),
                    Arc::clone(&$ps.pinned),
                    $ps.rng.clone(),
                );
                $body
            }
            SamplerContainer::DatasetIndividualAnnotated(c) => {
                let $sampler = Sampler::from_parts(
                    c.as_ref(),
                    Arc::clone(&$ps.description),
                    Arc::clone(&$ps.excluded),
                    Arc::clone(&$ps.pinned),
                    $ps.rng.clone(),
                );
                $body
            }
            SamplerContainer::DatasetIndividualAnnotatedPredicted(c) => {
                let $sampler = Sampler::from_parts(
                    c.as_ref(),
                    Arc::clone(&$ps.description),
                    Arc::clone(&$ps.excluded),
                    Arc::clone(&$ps.pinned),
                    $ps.rng.clone(),
                );
                $body
            }
            SamplerContainer::DatasetDyadAnnotated(c) => {
                let $sampler = Sampler::from_parts(
                    c.as_ref(),
                    Arc::clone(&$ps.description),
                    Arc::clone(&$ps.excluded),
                    Arc::clone(&$ps.pinned),
                    $ps.rng.clone(),
                );
                $body
            }
            SamplerContainer::DatasetDyadAnnotatedPredicted(c) => {
                let $sampler = Sampler::from_parts(
                    c.as_ref(),
                    Arc::clone(&$ps.description),
                    Arc::clone(&$ps.excluded),
                    Arc::clone(&$ps.pinned),
                    $ps.rng.clone(),
                );
                $body
            }
            _ => Err(crate::Error::UnannotatedContainer.into()),
        }
    };
}

/// Turn a container of a Python class into a [`SamplerContainer`] and its
/// description.
macro_rules! inner_to_sampler {
    ($inner:expr, $binding:ident, $InnerEnum:ident, $($from:ident => $to:ident),+ $(,)?) => {
        match $inner {
            $($InnerEnum::$from($binding) => (
                SamplerContainer::$to($binding.clone().into()),
                Arc::new($binding.describe()),
            ),)+
        }
    };
}

/// The container of a Python object and its description.
fn extract_sampler_container(
    container: &Bound<'_, PyAny>,
) -> PyResult<(SamplerContainer, Arc<SampleDescription>)> {
    if let Ok(g) = container.extract::<PyRef<'_, PyGroup>>() {
        let (sc, desc) = inner_to_sampler!(g.inner.as_ref(), g, InnerGroup,
            RawIndividual => GroupIndividualRaw,
            AnnotatedIndividual => GroupIndividualAnnotated,
            PredictedIndividual => GroupIndividualPredicted,
            AnnotatedPredictedIndividual => GroupIndividualAnnotatedPredicted,
            RawDyad => GroupDyadRaw,
            AnnotatedDyad => GroupDyadAnnotated,
            PredictedDyad => GroupDyadPredicted,
            AnnotatedPredictedDyad => GroupDyadAnnotatedPredicted,
        );
        return Ok((sc, desc));
    }

    if let Ok(d) = container.extract::<PyRef<'_, PyDataset>>() {
        let (sc, desc) = inner_to_sampler!(&d.inner, ds, InnerDataset,
            RawIndividual => DatasetIndividualRaw,
            AnnotatedIndividual => DatasetIndividualAnnotated,
            PredictedIndividual => DatasetIndividualPredicted,
            AnnotatedPredictedIndividual => DatasetIndividualAnnotatedPredicted,
            RawDyad => DatasetDyadRaw,
            AnnotatedDyad => DatasetDyadAnnotated,
            PredictedDyad => DatasetDyadPredicted,
            AnnotatedPredictedDyad => DatasetDyadAnnotatedPredicted,
        );
        return Ok((sc, desc));
    }

    if container.is_instance_of::<PyMultiTargetDataset>() {
        return Err(PyTypeError::new_err(
            "a dataset with several targets cannot be sampled as a whole: pass the dataset of one \
             target, target(name)",
        ));
    }

    Err(PyTypeError::new_err(
        "container must be a Group or Dataset instance",
    ))
}

/// The RNG of a `random_state` argument. Without one the sampler uses its own.
fn resolve_rng(random_state: Option<&Bound<'_, PyAny>>) -> PyResult<Option<StdRng>> {
    match random_state {
        None => Ok(None),
        Some(obj) => {
            if obj.is_none() {
                return Ok(None);
            }
            Ok(Some(conversions::rng_from_python(obj)?))
        }
    }
}

//  @pyi-doc:Sampler:python/vassi/containers/sampling/__init__.pyi
/// Random draws of samples from a group or a dataset, stratified by interval.
#[pyclass(name = "Sampler", module = "vassi.containers.sampling")]
pub struct PySampler {
    container: SamplerContainer,
    description: Arc<SampleDescription>,
    excluded: Arc<Vec<usize>>,
    pinned: Arc<Vec<usize>>,
    rng: StdRng,
    dm_cache: Arc<Mutex<DmCache>>,
}

impl PySampler {
    fn from_parts(
        container: SamplerContainer,
        description: Arc<SampleDescription>,
        excluded: Arc<Vec<usize>>,
        pinned: Arc<Vec<usize>>,
        rng: StdRng,
        dm_cache: Arc<Mutex<DmCache>>,
    ) -> Self {
        Self {
            container,
            description,
            excluded,
            pinned,
            rng,
            dm_cache,
        }
    }
}

/// The sampler of a Python container.
pub(crate) fn create_sampler(
    container: &Bound<'_, PyAny>,
    random_state: Option<&Bound<'_, PyAny>>,
) -> PyResult<PySampler> {
    let (sc, desc) = extract_sampler_container(container)?;
    let rng = conversions::optional_rng(random_state)?;
    Ok(PySampler::from_parts(
        sc,
        desc,
        Arc::new(Vec::new()),
        Arc::new(Vec::new()),
        rng,
        Arc::new(Mutex::new(DmCache::Empty)),
    ))
}

#[pymethods]
impl PySampler {
    #[new]
    #[pyo3(signature = (container, *, random_state=None))]
    fn __new__(
        container: &Bound<'_, PyAny>,
        random_state: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        create_sampler(container, random_state)
    }

    //  @pyi-doc:Sampler.excluded:python/vassi/containers/sampling/__init__.pyi
    /// Indices of the samples that later draws leave out, in ascending order.
    #[getter]
    fn excluded<'py>(&self, py: Python<'py>) -> Bound<'py, numpy::PyArray1<usize>> {
        numpy::PyArray1::from_slice(py, &self.excluded)
    }

    //  @pyi-doc:Sampler.pinned:python/vassi/containers/sampling/__init__.pyi
    /// Indices of samples that the next draw has to return, in ascending order.
    #[getter]
    fn pinned<'py>(&self, py: Python<'py>) -> Bound<'py, numpy::PyArray1<usize>> {
        numpy::PyArray1::from_slice(py, &self.pinned)
    }

    //  @pyi-doc:Sampler.reset:python/vassi/containers/sampling/__init__.pyi
    /// Return a sampler without excluded and pinned samples.
    fn reset(&self) -> Self {
        Self::from_parts(
            self.container.clone(),
            Arc::clone(&self.description),
            Arc::new(Vec::new()),
            Arc::new(Vec::new()),
            self.rng.clone(),
            Arc::new(Mutex::new(DmCache::Empty)),
        )
    }

    //  @pyi-doc:Sampler.with_pinned:python/vassi/containers/sampling/__init__.pyi
    /// Return a sampler whose next draw includes the given samples.
    fn with_pinned(&self, indices: &Bound<'_, PyAny>) -> PyResult<Self> {
        let idx = py_backed_ndarray::extract_indices(indices, "indices")?;
        let vec: Vec<usize> = idx.to_vec();

        dispatch_sampler!(
            self,
            sampler,
            Ok(self.followed_by(sampler.with_pinned(vec)?))
        )
    }

    //  @pyi-doc:Sampler.with_excluded:python/vassi/containers/sampling/__init__.pyi
    /// Return a sampler that leaves out the given samples in all later draws.
    fn with_excluded(&self, indices: &Bound<'_, PyAny>) -> PyResult<Self> {
        let idx = py_backed_ndarray::extract_indices(indices, "indices")?;
        let vec: Vec<usize> = idx.to_vec();

        dispatch_sampler!(
            self,
            sampler,
            Ok(self.followed_by(sampler.with_excluded(vec)?))
        )
    }

    //  @pyi-doc:Sampler.subsample_indices:python/vassi/containers/sampling/__init__.pyi
    /// Draw samples from all intervals and return their indices.
    #[pyo3(signature = (size, *, min_per_stratum=1, random_state=None))]
    fn subsample_indices<'py>(
        &self,
        py: Python<'py>,
        size: &Bound<'_, PyAny>,
        min_per_stratum: i64,
        random_state: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(Bound<'py, numpy::PyArray1<usize>>, Self)> {
        let min_per_stratum = conversions::non_negative("min_per_stratum", min_per_stratum)?;
        let proportion = conversions::proportion_from_python("size", size)?;
        let mut override_rng = resolve_rng(random_state)?;

        dispatch_sampler!(self, sampler, {
            let (indices, next) =
                sampler.subsample_indices(&proportion, min_per_stratum, override_rng.as_mut())?;
            Ok((
                numpy::PyArray1::from_vec(py, indices),
                self.followed_by(next),
            ))
        })
    }

    //  @pyi-doc:Sampler.subsample_indices_from:python/vassi/containers/sampling/__init__.pyi
    /// Draw from the given samples and return the indices of the drawn ones.
    #[pyo3(signature = (pool, size, *, min_per_stratum=1, random_state=None))]
    fn subsample_indices_from<'py>(
        &self,
        py: Python<'py>,
        pool: &Bound<'_, PyAny>,
        size: &Bound<'_, PyAny>,
        min_per_stratum: i64,
        random_state: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(Bound<'py, numpy::PyArray1<usize>>, Self)> {
        let min_per_stratum = conversions::non_negative("min_per_stratum", min_per_stratum)?;
        let proportion = conversions::proportion_from_python("size", size)?;
        let mut override_rng = resolve_rng(random_state)?;
        let pool_indices = py_backed_ndarray::extract_indices(pool, "pool")?;

        dispatch_sampler!(self, sampler, {
            let (indices, next) = sampler.subsample_indices_from(
                &pool_indices,
                &proportion,
                min_per_stratum,
                override_rng.as_mut(),
            )?;
            Ok((
                numpy::PyArray1::from_vec(py, indices),
                self.followed_by(next),
            ))
        })
    }

    //  @pyi-doc:Sampler.subsample_indices_by_categories:python/vassi/containers/sampling/__init__.pyi
    /// Draw a number of samples for each category and return their indices.
    #[pyo3(signature = (category_sizes, *, background=None, min_per_stratum=1, random_state=None))]
    fn subsample_indices_by_categories<'py>(
        &self,
        py: Python<'py>,
        category_sizes: &Bound<'_, PyAny>,
        background: Option<&str>,
        min_per_stratum: i64,
        random_state: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(
        Bound<'py, numpy::PyArray1<usize>>,
        super::category_config::PyCategoryConfig,
        Self,
    )> {
        let min_per_stratum = conversions::non_negative("min_per_stratum", min_per_stratum)?;
        let sizes = extract_category_sizes(category_sizes)?;
        let mut override_rng = resolve_rng(random_state)?;

        dispatch_annotated_sampler!(self, sampler, {
            let (indices, subset_config, next) = sampler.subsample_indices_by_categories(
                &sizes,
                min_per_stratum,
                background,
                override_rng.as_mut(),
            )?;
            let config = super::category_config::PyCategoryConfig {
                inner: Arc::new(subset_config),
            };
            Ok((
                numpy::PyArray1::from_vec(py, indices),
                config,
                self.followed_by(next),
            ))
        })
    }

    //  @pyi-doc:Sampler.sample:python/vassi/containers/sampling/__init__.pyi
    /// Draw samples from all intervals and compute their features.
    #[allow(clippy::type_complexity)]
    #[pyo3(signature = (size, extractor, *, min_per_stratum=1, random_state=None))]
    fn sample<'py>(
        &self,
        py: Python<'py>,
        size: &Bound<'_, PyAny>,
        extractor: &Bound<'_, PyAny>,
        min_per_stratum: i64,
        random_state: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(Bound<'py, numpy::PyArray2<f64>>, Self)> {
        let min_per_stratum = conversions::non_negative("min_per_stratum", min_per_stratum)?;
        let proportion = conversions::proportion_from_python("size", size)?;
        let mut override_rng = resolve_rng(random_state)?;
        let extractor = self.build_extractor(extractor)?;

        dispatch_sampler!(self, sampler, {
            let (x, next) = sampler.sample(
                &proportion,
                min_per_stratum,
                &extractor,
                override_rng.as_mut(),
            )?;
            Ok((
                numpy::PyArray2::from_owned_array(py, x),
                self.followed_by(next),
            ))
        })
    }

    //  @pyi-doc:Sampler.sample_from:python/vassi/containers/sampling/__init__.pyi
    /// Draw from the given samples and compute the features of the drawn ones.
    #[allow(clippy::type_complexity)]
    #[pyo3(signature = (pool, size, extractor, *, min_per_stratum=1, random_state=None))]
    fn sample_from<'py>(
        &self,
        py: Python<'py>,
        pool: &Bound<'_, PyAny>,
        size: &Bound<'_, PyAny>,
        extractor: &Bound<'_, PyAny>,
        min_per_stratum: i64,
        random_state: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(Bound<'py, numpy::PyArray2<f64>>, Self)> {
        let min_per_stratum = conversions::non_negative("min_per_stratum", min_per_stratum)?;
        let pool = py_backed_ndarray::extract_indices(pool, "pool")?;
        let proportion = conversions::proportion_from_python("size", size)?;
        let mut override_rng = resolve_rng(random_state)?;
        let extractor = self.build_extractor(extractor)?;

        dispatch_sampler!(self, sampler, {
            let (x, next) = sampler.sample_from(
                &pool,
                &proportion,
                min_per_stratum,
                &extractor,
                override_rng.as_mut(),
            )?;
            Ok((
                numpy::PyArray2::from_owned_array(py, x),
                self.followed_by(next),
            ))
        })
    }

    //  @pyi-doc:Sampler.sample_by_categories:python/vassi/containers/sampling/__init__.pyi
    /// Draw a number of samples per category and return their features and labels.
    #[allow(clippy::type_complexity)]
    #[pyo3(signature = (category_sizes, extractor, *, background=None, min_per_stratum=1, random_state=None))]
    fn sample_by_categories<'py>(
        &self,
        py: Python<'py>,
        category_sizes: &Bound<'_, PyAny>,
        extractor: &Bound<'_, PyAny>,
        background: Option<&str>,
        min_per_stratum: i64,
        random_state: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(
        (
            Bound<'py, numpy::PyArray2<f64>>,
            Bound<'py, numpy::PyArray1<u8>>,
            super::category_config::PyCategoryConfig,
        ),
        Self,
    )> {
        let min_per_stratum = conversions::non_negative("min_per_stratum", min_per_stratum)?;
        let sizes = extract_category_sizes(category_sizes)?;
        let mut override_rng = resolve_rng(random_state)?;
        let extractor = self.build_extractor(extractor)?;

        dispatch_annotated_sampler!(self, sampler, {
            let (x, y, subset_config, next) = sampler.sample_by_categories(
                &sizes,
                min_per_stratum,
                &extractor,
                background,
                override_rng.as_mut(),
            )?;
            let config = super::category_config::PyCategoryConfig {
                inner: Arc::new(subset_config),
            };
            Ok((
                (
                    numpy::PyArray2::from_owned_array(py, x),
                    numpy::PyArray1::from_owned_array(py, y),
                    config,
                ),
                self.followed_by(next),
            ))
        })
    }

    //  @pyi-doc:Sampler.where:python/vassi/containers/sampling/__init__.pyi
    /// Return the samples of dyads that have a given behavior or neighbor rank.
    #[pyo3(name = "where")]
    #[pyo3(signature = (*,
        category=None,
        neighbor_rank=None,
        not_directed_at_recipient=false,
        keypoint_key,
        dm=None,
    ))]
    fn where_<'py>(
        &self,
        py: Python<'py>,
        category: Option<&Bound<'_, PyAny>>,
        neighbor_rank: Option<Vec<i32>>,
        not_directed_at_recipient: bool,
        keypoint_key: &str,
        dm: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(Bound<'py, numpy::PyArray1<usize>>, Py<PyAny>)> {
        let col_key = ColumnKey::new(keypoint_key);

        let this_dyad_cats: Option<Vec<String>>;
        let any_dyad_cats: Option<Vec<String>>;
        match category {
            None => {
                this_dyad_cats = None;
                any_dyad_cats = None;
            }
            Some(obj) => {
                if obj.is_none() {
                    this_dyad_cats = None;
                    any_dyad_cats = None;
                } else if let Ok(td) = obj.extract::<PyRef<'_, PyThisDyad>>() {
                    this_dyad_cats = Some(td.categories.clone());
                    any_dyad_cats = None;
                } else if let Ok(ad) = obj.extract::<PyRef<'_, PyAnyDyad>>() {
                    this_dyad_cats = None;
                    any_dyad_cats = Some(ad.categories.clone());
                } else {
                    return Err(PyTypeError::new_err(
                        "category must be None, ThisDyad, or AnyDyad",
                    ));
                }
            }
        }

        let cat_refs_this: Vec<&str>;
        let cat_refs_any: Vec<&str>;
        let scope: Option<InteractionScope<'_>> = if let Some(ref cats) = this_dyad_cats {
            cat_refs_this = cats.iter().map(|s| s.as_str()).collect();
            Some(InteractionScope::ThisDyad(&cat_refs_this))
        } else if let Some(ref cats) = any_dyad_cats {
            cat_refs_any = cats.iter().map(|s| s.as_str()).collect();
            Some(InteractionScope::AnyDyad(&cat_refs_any))
        } else {
            None
        };

        let neighbor_rank = neighbor_rank
            .map(|ranks| conversions::neighbor_ranks("neighbor_rank", ranks))
            .transpose()?;
        let nr_ref = neighbor_rank.as_deref();

        macro_rules! filter {
            ($container:expr, $dm:expr) => {{
                let sampler = self.over($container.as_ref());
                self.with_cached_distances(&col_key, $dm, |dm| {
                    sampler.where_(&col_key, scope, nr_ref, not_directed_at_recipient, dm)
                })?
            }};
        }
        let ids = self.container.id_types();
        let (indices, dm) = match &self.container {
            SamplerContainer::GroupDyadAnnotated(c) => {
                let (indices, dm) = filter!(c, extract_group_dm(dm, c.actor_dtype())?);
                (indices, self.group_distances_to_python(py, dm)?)
            }
            SamplerContainer::GroupDyadAnnotatedPredicted(c) => {
                let (indices, dm) = filter!(c, extract_group_dm(dm, c.actor_dtype())?);
                (indices, self.group_distances_to_python(py, dm)?)
            }
            SamplerContainer::DatasetDyadAnnotated(c) => {
                let (indices, dm) = filter!(c, extract_dataset_dm(dm, ids)?);
                (indices, self.dataset_distances_to_python(py, dm)?)
            }
            SamplerContainer::DatasetDyadAnnotatedPredicted(c) => {
                let (indices, dm) = filter!(c, extract_dataset_dm(dm, ids)?);
                (indices, self.dataset_distances_to_python(py, dm)?)
            }
            _ => {
                return Err(self.needs_annotated_dyads("where"));
            }
        };
        Ok((numpy::PyArray1::from_vec(py, indices), dm))
    }

    //  @pyi-doc:Sampler.subsample_foreground_with_other:python/vassi/containers/sampling/__init__.pyi
    /// Draw timestamps at which the actor is active toward another recipient.
    #[pyo3(signature = (
        size_per_rank, *,
        keypoint_key,
        min_per_stratum=1,
        dm=None,
        random_state=None,
    ))]
    fn subsample_foreground_with_other<'py>(
        &self,
        py: Python<'py>,
        size_per_rank: &Bound<'_, PyAny>,
        keypoint_key: &str,
        min_per_stratum: i64,
        dm: Option<&Bound<'_, PyAny>>,
        random_state: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(Bound<'py, numpy::PyArray1<usize>>, Py<PyAny>, Self)> {
        let min_per_stratum = conversions::non_negative("min_per_stratum", min_per_stratum)?;
        let col_key = ColumnKey::new(keypoint_key);
        let freq_map = extract_size_per_rank(size_per_rank)?;

        macro_rules! draw {
            ($container:expr, $dm:expr) => {{
                let passed = $dm;
                // Seeding from a `Generator` advances it: only once `dm` is accepted.
                let mut override_rng = resolve_rng(random_state)?;
                let sampler = self.over($container.as_ref());
                let ((indices, new_sampler), dm) =
                    self.with_cached_distances(&col_key, passed, |dm| {
                        let (indices, dm, new_sampler) = sampler.subsample_foreground_with_other(
                            &col_key,
                            &freq_map,
                            min_per_stratum,
                            dm,
                            override_rng.as_mut(),
                        )?;
                        Ok(((indices, new_sampler), Some(dm)))
                    })?;
                (indices, dm, self.followed_by(new_sampler))
            }};
        }
        let ids = self.container.id_types();
        let (indices, dm, next) = match &self.container {
            SamplerContainer::GroupDyadAnnotated(c) => {
                let (indices, dm, next) = draw!(c, extract_group_dm(dm, c.actor_dtype())?);
                (indices, self.group_distances_to_python(py, dm)?, next)
            }
            SamplerContainer::GroupDyadAnnotatedPredicted(c) => {
                let (indices, dm, next) = draw!(c, extract_group_dm(dm, c.actor_dtype())?);
                (indices, self.group_distances_to_python(py, dm)?, next)
            }
            SamplerContainer::DatasetDyadAnnotated(c) => {
                let (indices, dm, next) = draw!(c, extract_dataset_dm(dm, ids)?);
                (indices, self.dataset_distances_to_python(py, dm)?, next)
            }
            SamplerContainer::DatasetDyadAnnotatedPredicted(c) => {
                let (indices, dm, next) = draw!(c, extract_dataset_dm(dm, ids)?);
                (indices, self.dataset_distances_to_python(py, dm)?, next)
            }
            _ => {
                return Err(self.needs_annotated_dyads("subsample_foreground_with_other"));
            }
        };
        Ok((numpy::PyArray1::from_vec(py, indices), dm, next))
    }

    fn __repr__(&self) -> String {
        let kind = self.container.kind_str();
        let n = self.description.num_samples();
        let excl = self.excluded.len();
        format!("Sampler({kind}, samples={n}, excluded={excl})")
    }
}

impl PySampler {
    /// The error of `method` for a container without dyads or without annotations.
    fn needs_annotated_dyads(&self, method: &str) -> PyErr {
        PyValueError::new_err(format!(
            "{method} needs annotated dyads, got a sampler of {}. Load the data with \
             element_type=\"dyad\", and add the annotations with with_annotations",
            self.container.kind_str()
        ))
    }

    /// The Rust sampler over `container`, which is the container of this one.
    fn over<'c, C: Describable>(&self, container: &'c C) -> Sampler<'c, C, StdRng> {
        Sampler::from_parts(
            container,
            Arc::clone(&self.description),
            Arc::clone(&self.excluded),
            Arc::clone(&self.pinned),
            self.rng.clone(),
        )
    }

    /// The argument `extractor` of a method, for the elements of the container.
    fn build_extractor(&self, extractor: &Bound<'_, PyAny>) -> PyResult<AnyExtractor> {
        build_extractor(extractor, Some(self.container.id_types()))
    }

    /// This sampler with the state of `next`, a sampler over the same container.
    fn followed_by<C: Describable>(&self, next: Sampler<'_, C, StdRng>) -> Self {
        let (description, excluded, pinned, rng) = next.into_parts();
        Self::from_parts(
            self.container.clone(),
            description,
            excluded,
            pinned,
            rng,
            Arc::clone(&self.dm_cache),
        )
    }

    /// Run `call` with the distances `passed` by the caller, or else with the
    /// cached ones of `column`. Distances that `call` computed are cached.
    /// Passed ones hold for this call only.
    fn with_cached_distances<D: CachedDistances, T>(
        &self,
        column: &ColumnKey,
        passed: Option<Arc<D>>,
        call: impl FnOnce(Option<&Arc<D>>) -> crate::Result<(T, Option<Arc<D>>)>,
    ) -> crate::Result<(T, Option<Arc<D>>)> {
        let is_passed = passed.is_some();
        let known = passed.or_else(|| {
            let cache = self.dm_cache.lock().expect("dm_cache lock poisoned");
            let (cached, distances) = D::of(&cache)?;
            (cached == column).then(|| Arc::clone(distances))
        });
        let (value, distances) = call(known.as_ref())?;
        if let (false, Some(distances)) = (is_passed, &distances) {
            let mut cache = self.dm_cache.lock().expect("dm_cache lock poisoned");
            *cache = D::entry(column.clone(), Arc::clone(distances));
        }
        Ok((value, distances))
    }

    fn group_distances_to_python(
        &self,
        py: Python<'_>,
        distances: Option<Arc<DistanceMatrix>>,
    ) -> PyResult<Py<PyAny>> {
        let Some(distances) = distances else {
            return Ok(py.None());
        };
        let distances = PyDistanceMatrix::new(distances, self.container.actor_dtype().clone());
        Ok(Py::new(py, distances)?.into_any())
    }

    fn dataset_distances_to_python(
        &self,
        py: Python<'_>,
        distances: Option<Arc<DatasetDistances>>,
    ) -> PyResult<Py<PyAny>> {
        match distances {
            Some(distances) => dm_map_to_py(py, &distances, self.container.id_types()),
            None => Ok(py.None()),
        }
    }
}

/// The matrix of each group of a dataset with these ids, as a Python `dict` by group
/// id.
pub(super) fn dm_map_to_py(
    py: Python<'_>,
    dm_map: &DatasetDistances,
    ids: IdTypes<'_>,
) -> PyResult<Py<PyAny>> {
    let group_dtype = ids.group.expect(DATASET_IDS);
    let dict = PyDict::new(py);
    for (id, dm) in dm_map {
        let py_key = conversions::id_to_python(py, id, group_dtype)?;
        let py_dm = Py::new(py, PyDistanceMatrix::new(Arc::clone(dm), ids.actor.clone()))?;
        dict.set_item(py_key, py_dm)?;
    }
    Ok(dict.into_any().unbind())
}

/// The size that `argument` maps `key` to.
fn size_of_key<'py>(
    argument: &str,
    sizes: &Bound<'py, pyo3::types::PyMapping>,
    key: &Bound<'py, PyAny>,
) -> PyResult<crate::split::Proportion> {
    let argument = format!("{argument}[{}]", key.repr()?);
    conversions::proportion_from_python(&argument, &sizes.get_item(key)?)
}

/// The `category_sizes` argument: a size by category or tuple of categories.
pub(super) fn extract_category_sizes(
    obj: &Bound<'_, PyAny>,
) -> PyResult<BTreeMap<crate::CategorySpec, crate::split::Proportion>> {
    let mapping = obj.cast::<pyo3::types::PyMapping>()?;
    let keys = mapping.keys()?;
    let mut result = BTreeMap::new();
    for key in keys.iter() {
        let spec = conversions::category_spec_from_python(&key)?;
        result.insert(spec, size_of_key("category_sizes", mapping, &key)?);
    }
    Ok(result)
}

/// The `size_per_rank` argument: a size by rank or tuple of ranks.
fn extract_size_per_rank(
    obj: &Bound<'_, PyAny>,
) -> PyResult<BTreeMap<Vec<i32>, crate::split::Proportion>> {
    let mapping = obj.cast::<pyo3::types::PyMapping>()?;
    let keys = mapping.keys()?;
    let mut result = BTreeMap::new();
    for key in keys.iter() {
        let ranks = conversions::ranks_from_python("size_per_rank", &key)?;
        result.insert(ranks, size_of_key("size_per_rank", mapping, &key)?);
    }
    Ok(result)
}

#[cfg(test)]
mod dm_identity_tests {
    use super::*;
    use crate::group_metrics::DistanceMatrix;
    use crate::python::testing::init_python;
    use columnar_store::{CategoricalDtype, DiscreteDType};
    use ndarray::Array3;
    use std::collections::BTreeMap;

    /// The ids of a dataset with integer ids of the individuals.
    fn in_groups(group: &DiscreteDType) -> IdTypes<'_> {
        IdTypes {
            actor: &DiscreteDType::I64,
            group: Some(group),
        }
    }

    fn dummy_dm() -> Arc<DistanceMatrix> {
        Arc::new(DistanceMatrix {
            matrix: Array3::<f64>::zeros((0, 0, 0)),
            start: 0,
            stop: 0,
            individuals: BTreeMap::new(),
        })
    }

    fn dummy_py_dm(py: Python<'_>, inner: Arc<DistanceMatrix>) -> Py<PyDistanceMatrix> {
        Py::new(py, PyDistanceMatrix::new(inner, DiscreteDType::I64)).unwrap()
    }

    #[test]
    fn extract_group_dm_preserves_arc_identity() {
        init_python();
        Python::attach(|py| {
            let inner = dummy_dm();
            let py_dm = dummy_py_dm(py, Arc::clone(&inner));
            let input_id = py_dm.borrow(py).arc_id();
            let bound = py_dm.bind(py).as_any();
            let got = match extract_group_dm(Some(bound), &DiscreteDType::I64) {
                Ok(Some(arc)) => arc,
                Ok(None) => panic!("Group dm must return Some"),
                Err(e) => panic!("unexpected error: {e}"),
            };
            assert_eq!(Arc::as_ptr(&got) as usize, input_id);
        });
    }

    #[test]
    fn extract_group_dm_rejects_dict() {
        init_python();
        Python::attach(|py| {
            let d = pyo3::types::PyDict::new(py);
            let err = match extract_group_dm(Some(d.as_any()), &DiscreteDType::I64) {
                Ok(_) => panic!("expected Err"),
                Err(e) => e,
            };
            assert!(err.is_instance_of::<pyo3::exceptions::PyTypeError>(py));
        });
    }

    #[test]
    fn arc_id_matches_arc_as_ptr() {
        init_python();
        Python::attach(|py| {
            let inner = dummy_dm();
            let py_dm = dummy_py_dm(py, Arc::clone(&inner));
            assert_eq!(
                py_dm.borrow(py).arc_id(),
                Arc::as_ptr(&inner) as usize,
                "arc_id() must equal Arc::as_ptr(&self.inner) as usize"
            );
        });
    }

    #[test]
    fn extract_dataset_dm_preserves_btreemap_arc_identity() {
        init_python();
        Python::attach(|py| {
            let inner = dummy_dm();
            let py_dm = dummy_py_dm(py, Arc::clone(&inner));
            let d = pyo3::types::PyDict::new(py);
            d.set_item(0_i64, py_dm).unwrap();
            let got = match extract_dataset_dm(Some(d.as_any()), in_groups(&DiscreteDType::I64)) {
                Ok(Some(arc)) => arc,
                Ok(None) => panic!("Dataset dm must return Some"),
                Err(e) => panic!("Dataset shape must accept int-keyed dict: {e}"),
            };
            let ptr1 = Arc::as_ptr(&got) as usize;
            let got2 = match extract_dataset_dm(Some(d.as_any()), in_groups(&DiscreteDType::I64)) {
                Ok(Some(arc)) => arc,
                Ok(None) => panic!("Dataset dm must return Some"),
                Err(e) => panic!("second call failed: {e}"),
            };
            let ptr2 = Arc::as_ptr(&got2) as usize;
            assert_ne!(ptr1, ptr2, "each call builds a fresh outer Arc");
            let dm1 = got.get(&Id::I64(0)).expect("key 0");
            let dm2 = got2.get(&Id::I64(0)).expect("key 0");
            assert_eq!(
                Arc::as_ptr(dm1) as usize,
                Arc::as_ptr(dm2) as usize,
                "inner Arc<DistanceMatrix> must be preserved across calls"
            );
        });
    }

    #[test]
    fn extract_dataset_dm_decodes_str_keys_with_dtype() {
        init_python();
        Python::attach(|py| {
            let cat = CategoricalDtype::new(vec!["session_a".into(), "session_b".into()]).unwrap();
            let dtype = DiscreteDType::Categorical(Arc::new(cat));
            let inner = dummy_dm();
            let py_dm = dummy_py_dm(py, Arc::clone(&inner));
            let d = pyo3::types::PyDict::new(py);
            d.set_item("session_a", py_dm).unwrap();
            let got = match extract_dataset_dm(Some(d.as_any()), in_groups(&dtype)) {
                Ok(Some(arc)) => arc,
                Ok(None) => panic!("Dataset dm must return Some"),
                Err(e) => panic!("str-key path must accept with dtype: {e}"),
            };
            let dm = got.get(&Id::Categorical(0)).expect("key Categorical(0)");
            assert_eq!(Arc::as_ptr(dm) as usize, Arc::as_ptr(&inner) as usize);
        });
    }

    #[test]
    fn extract_dataset_dm_rejects_keys_of_another_type_than_the_groups() {
        init_python();
        Python::attach(|py| {
            let cat = CategoricalDtype::new(vec!["session_a".into()]).unwrap();
            let labels = DiscreteDType::Categorical(Arc::new(cat));
            let number = 0_i64.into_pyobject(py).unwrap().into_any();
            let label = "session_a".into_pyobject(py).unwrap().into_any();
            let fraction = 1.5_f64.into_pyobject(py).unwrap().into_any();
            for (dtype, key, expected) in [
                (
                    &labels,
                    &number,
                    "dm: 0 is no group id; the group ids are 'session_a'",
                ),
                (
                    &DiscreteDType::I64,
                    &label,
                    "dm: 'session_a' is no group id; the group ids are integers",
                ),
                (
                    &DiscreteDType::I64,
                    &fraction,
                    "dm: 1.5 is no group id; the group ids are integers",
                ),
            ] {
                let d = pyo3::types::PyDict::new(py);
                d.set_item(key, dummy_py_dm(py, dummy_dm())).unwrap();
                let err = match extract_dataset_dm(Some(d.as_any()), in_groups(dtype)) {
                    Ok(_) => panic!("expected Err"),
                    Err(e) => e,
                };
                assert!(err.is_instance_of::<pyo3::exceptions::PyTypeError>(py));
                assert_eq!(err.value(py).to_string(), expected);
            }
        });
    }

    #[test]
    fn extract_dataset_dm_rejects_single_distance_matrix() {
        init_python();
        Python::attach(|py| {
            let inner = dummy_dm();
            let py_dm = dummy_py_dm(py, Arc::clone(&inner));
            let bound = py_dm.bind(py).as_any();
            let err = match extract_dataset_dm(Some(bound), in_groups(&DiscreteDType::I64)) {
                Ok(_) => panic!("expected Err"),
                Err(e) => e,
            };
            assert!(err.is_instance_of::<pyo3::exceptions::PyTypeError>(py));
        });
    }
}
