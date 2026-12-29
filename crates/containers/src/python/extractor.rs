//! The base class of the Python extractors, and the one way in which methods read
//! their argument `extractor`.

use std::sync::Arc;

use columnar_store::DiscreteDType;
use py_backed_ndarray::python_type_name;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;

use crate::any_extractor::AnyExtractor;
use crate::element::Element;

use super::conversions::non_negative;

/// The types of the ids of a container.
#[derive(Clone, Copy)]
pub(crate) struct IdTypes<'a> {
    /// Also the type of the recipients.
    pub actor: &'a DiscreteDType,
    /// `None` for the ids of a single `Group`.
    pub group: Option<&'a DiscreteDType>,
}

impl<'a> IdTypes<'a> {
    /// Those of a single element, `None` for one that was created without a group.
    pub fn of_element(element: &'a impl Element) -> Option<Self> {
        let membership = element.membership()?;
        Some(Self {
            actor: membership.tracks.actor_dtype(),
            group: None,
        })
    }
}

/// How far the names of a kernel are expanded and where they are cut.
#[derive(Clone, Copy)]
pub(crate) struct NameLimits {
    pub depth: Option<usize>,
    pub max_args: usize,
    pub max_reduce_args: usize,
}

/// An extractor as its Python constructor describes it. The keys of its arrays are
/// still Python objects.
pub(crate) trait ExtractorDefinition: Send + Sync {
    fn num_features(&self) -> usize;

    fn names(&self, limits: NameLimits) -> PyResult<Vec<String>>;

    /// Whether the features of a dyad depend on its recipient.
    fn reads_recipient(&self) -> bool;

    /// The extractor for the elements of a container with these ids, `None` for a
    /// single element without ids.
    fn build(&self, py: Python<'_>, ids: Option<IdTypes<'_>>) -> PyResult<AnyExtractor>;
}

//  @pyi-doc:BaseExtractor:python/vassi/containers/sampling/__init__.pyi
/// Base class of the extractors, which compute the feature matrices.
#[pyclass(
    name = "BaseExtractor",
    module = "vassi.containers.sampling",
    subclass,
    frozen
)]
pub struct PyBaseExtractor {
    definition: Arc<dyn ExtractorDefinition>,
}

impl PyBaseExtractor {
    pub(super) fn new(definition: Arc<dyn ExtractorDefinition>) -> Self {
        Self { definition }
    }
}

#[pymethods]
impl PyBaseExtractor {
    //  @pyi-doc:BaseExtractor.num_features:python/vassi/containers/sampling/__init__.pyi
    /// Number of columns in the feature matrix.
    #[getter]
    fn num_features(&self) -> usize {
        self.definition.num_features()
    }

    //  @pyi-doc:BaseExtractor.names:python/vassi/containers/sampling/__init__.pyi
    /// Return the names of the columns of the feature matrix.
    #[pyo3(signature = (*, depth=0, max_args=4, max_reduce_args=4))]
    fn names(
        &self,
        depth: Option<i64>,
        max_args: i64,
        max_reduce_args: i64,
    ) -> PyResult<Vec<String>> {
        self.definition.names(NameLimits {
            depth: depth.map(|n| non_negative("depth", n)).transpose()?,
            max_args: non_negative("max_args", max_args)?,
            max_reduce_args: non_negative("max_reduce_args", max_reduce_args)?,
        })
    }
}

/// The definition of the extractor that a caller passes as `argument`.
pub(super) fn extractor_definition(
    argument: &str,
    value: &Bound<'_, PyAny>,
) -> PyResult<Arc<dyn ExtractorDefinition>> {
    let base = value.cast::<PyBaseExtractor>().map_err(|_| {
        PyTypeError::new_err(format!(
            "{argument} must be a KernelExtractor, a NeighborExtractor or a CombinedExtractor, \
             got {}",
            python_type_name(value)
        ))
    })?;
    Ok(Arc::clone(&base.get().definition))
}

/// The argument `extractor` of a method, for the elements of a container with these
/// ids, `None` for a single element without ids.
pub(crate) fn build_extractor(
    extractor: &Bound<'_, PyAny>,
    ids: Option<IdTypes<'_>>,
) -> PyResult<AnyExtractor> {
    extractor_definition("extractor", extractor)?.build(extractor.py(), ids)
}
