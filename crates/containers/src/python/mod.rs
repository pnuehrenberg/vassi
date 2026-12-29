//! Python bindings for the containers crate.

// The macros of a module are in scope only in the modules declared after it.
#[macro_use]
pub(crate) mod inner_individual;
#[macro_use]
pub(crate) mod inner_dyad;
#[macro_use]
pub mod group;
#[macro_use]
pub mod dataset;
pub mod functions;
pub mod grouping;
pub mod sampler;

pub mod category_config;
pub(crate) mod classifier;
pub mod combined_extractor;
pub mod conversions;
pub mod distance_matrix;
pub mod dyad;
pub(crate) mod element_ranges;
pub mod errors;
pub mod extractor;
pub mod individual;
pub mod kernel_extractor;
pub mod multi_target;
pub mod neighbor_extractor;
pub(crate) mod sampling_fn;
pub mod scoping;
pub(crate) mod stubs;
#[cfg(test)]
pub(crate) mod testing;
pub(crate) mod weighting_fn;

use pyo3::prelude::*;

use category_config::PyCategoryConfig;

/// Add the Python classes and functions of this crate, and of the crates that it uses,
/// to `m`.
pub fn register_classes(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // The docstring test pairs these markers with the module docstrings of the stubs.
    //  @pyi-doc:__module__:python/vassi/containers/__init__.pyi
    //  @pyi-doc:__module__:python/vassi/containers/dataset/__init__.pyi
    //  @pyi-doc:__module__:python/vassi/containers/multi_target/__init__.pyi
    //  @pyi-doc:__module__:python/vassi/containers/group/__init__.pyi
    //  @pyi-doc:__module__:python/vassi/containers/dyad/__init__.pyi
    //  @pyi-doc:__module__:python/vassi/containers/individual/__init__.pyi
    //  @pyi-doc:__module__:python/vassi/containers/sampling/__init__.pyi
    //  @pyi-doc:__module__:python/vassi/containers/scoring/__init__.pyi
    //  @pyi-doc:__module__:python/vassi/containers/scoping/__init__.pyi
    //  @pyi-doc:__module__:python/vassi/containers/scoping/grouping_scope/__init__.pyi
    //  @pyi-doc:__module__:python/vassi/containers/scoping/source_scope/__init__.pyi
    //  @pyi-doc:__module__:python/vassi/containers/scoping/selection_scope/__init__.pyi
    //  @pyi-doc:__module__:python/vassi/containers/scoping/interaction_scope/__init__.pyi

    columnar_store::python::register_classes(m)?;
    tabular_intervals::python::register_classes(m)?;
    postural_features::python::register_classes(m)?;
    trajectory::python::register_classes(m)?;

    m.add_class::<PyCategoryConfig>()?;
    m.add_class::<distance_matrix::PyDistanceMatrix>()?;
    m.add_class::<extractor::PyBaseExtractor>()?;
    m.add_class::<kernel_extractor::PyKernelExtractor>()?;
    m.add_class::<neighbor_extractor::PyNeighborExtractor>()?;
    m.add_class::<combined_extractor::PyCombinedExtractor>()?;

    // The scoping packages share class names, and each gets a module of its own.
    let source_scope = PyModule::new(m.py(), "source_scope")?;
    source_scope.add_class::<scoping::PyGlobalSource>()?;
    source_scope.add_class::<scoping::PyActorSource>()?;
    source_scope.add_class::<scoping::PyRecipientSource>()?;
    source_scope.add_class::<scoping::PyDyadSource>()?;
    source_scope.add_class::<scoping::PyGroupSource>()?;
    m.add_submodule(&source_scope)?;

    let grouping_scope = PyModule::new(m.py(), "grouping_scope")?;
    grouping_scope.add_class::<scoping::PyActorGrouping>()?;
    grouping_scope.add_class::<scoping::PyRecipientGrouping>()?;
    grouping_scope.add_class::<scoping::PyDyadGrouping>()?;
    grouping_scope.add_class::<scoping::PyGroupGrouping>()?;
    m.add_submodule(&grouping_scope)?;

    let interaction_scope = PyModule::new(m.py(), "interaction_scope")?;
    interaction_scope.add_class::<scoping::PyThisDyad>()?;
    interaction_scope.add_class::<scoping::PyAnyDyad>()?;
    m.add_submodule(&interaction_scope)?;

    let selection_scope = PyModule::new(m.py(), "selection_scope")?;
    selection_scope.add_class::<scoping::PyActor>()?;
    selection_scope.add_class::<scoping::PySpecificActor>()?;
    selection_scope.add_class::<scoping::PyGroupSelection>()?;
    m.add_submodule(&selection_scope)?;

    m.add_class::<individual::PyIndividual>()?;
    m.add_class::<individual::PyAnnotatedIndividual>()?;
    m.add_class::<individual::PyPredictedIndividual>()?;
    m.add_class::<individual::PyAnnotatedPredictedIndividual>()?;

    m.add_class::<dyad::PyDyad>()?;
    m.add_class::<dyad::PyAnnotatedDyad>()?;
    m.add_class::<dyad::PyPredictedDyad>()?;
    m.add_class::<dyad::PyAnnotatedPredictedDyad>()?;

    m.add_class::<group::PyGroup>()?;
    m.add_class::<group::PyAnnotatedGroup>()?;
    m.add_class::<group::PyPredictedGroup>()?;
    m.add_class::<group::PyAnnotatedPredictedGroup>()?;
    m.add_class::<group::GroupIterator>()?;

    m.add_class::<dataset::PyDataset>()?;
    m.add_class::<dataset::PyAnnotatedDataset>()?;
    m.add_class::<dataset::PyPredictedDataset>()?;
    m.add_class::<dataset::PyAnnotatedPredictedDataset>()?;
    m.add_class::<dataset::DatasetIterator>()?;

    m.add_class::<multi_target::PyMultiTargetDataset>()?;
    m.add_class::<multi_target::PyPredictedMultiTargetDataset>()?;

    m.add_class::<sampler::PySampler>()?;

    m.add_function(wrap_pyfunction!(functions::py_compute_balanced_weights, m)?)?;
    m.add_function(wrap_pyfunction!(functions::py_f1_score, m)?)?;
    m.add_function(wrap_pyfunction!(functions::py_extract_observations, m)?)?;

    Ok(())
}
