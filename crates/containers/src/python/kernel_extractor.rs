//! Python wrapper for `KernelExtractor`.
//!
//! The constructor copies the source arrays and checks their shapes. The keys of
//! source scopes stay Python objects until `KernelDefinition::build`
//! encodes them with the id dtype of the container.

use std::collections::BTreeMap;
use std::sync::Arc;

use columnar_store::DiscreteDType;
use ndarray::IxDyn;
use numpy::{PyArrayMethods, PyUntypedArray};
use py_backed_ndarray::{python_type_name, read_array};
use pyo3::PyClassInitializer;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;

use postural_features::prelude::MemoryLayout;
use postural_features::python::kernel::PyKernel;
use postural_features::python::window::PyWindowedKernel;

use crate::Id;
use crate::any_extractor::AnyExtractor;
use crate::kernel_extractor::{
    ComputeKernel, KernelExtractor, ScopedSources, SourceArray, SourcePosition, SourceScope,
    check_source_shape, validate_source_coverage,
};

use super::conversions::{id_from_python, named_items, owned_copy};
use super::extractor::{ExtractorDefinition, IdTypes, NameLimits, PyBaseExtractor};
use super::scoping::subject_key::{KeyContext, Keyed, ScopeNames, subject_key, uniform};
use super::scoping::{
    PyActorSource, PyDyadSource, PyGlobalSource, PyGroupSource, PyRecipientSource,
};

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn extract_compute_kernel(obj: &Bound<'_, PyAny>) -> PyResult<ComputeKernel> {
    if let Ok(k) = obj.cast::<PyKernel>() {
        let arc = Arc::clone(k.borrow().kernel_arc());
        return Ok(ComputeKernel::Raw(arc));
    }
    if let Ok(wk) = obj.cast::<PyWindowedKernel>() {
        let borrowed = wk.borrow();
        let inner = borrowed.inner_ref();
        let rebuilt = postural_features::prelude::WindowedKernel::new(
            Arc::clone(inner.kernel()),
            Arc::clone(inner.aggregator()),
        );
        return Ok(ComputeKernel::Windowed(Arc::new(rebuilt)));
    }
    Err(PyTypeError::new_err(
        "kernel must be a Kernel or WindowedKernel",
    ))
}

/// Names the mapping of a position in error messages.
fn position_prefix(position: SourcePosition) -> &'static str {
    match position {
        SourcePosition::Temporal => "",
        SourcePosition::Static => "static ",
    }
}

/// Copy the float64 array of the kernel source `source`.
fn extract_source_array(
    kernel: &ComputeKernel,
    obj: &Bound<'_, PyAny>,
    source: &str,
    position: SourcePosition,
) -> PyResult<SourceArray> {
    let prefix = position_prefix(position);
    let py_arr = read_array::<f64, IxDyn>(obj, &format!("{prefix}data for source '{source}'"))?;
    let readonly = py_arr.try_readonly().map_err(|e| {
        PyValueError::new_err(format!(
            "cannot read {prefix}data for source '{source}': {e}"
        ))
    })?;
    let array = owned_copy(readonly.as_array());
    check_source_shape(kernel, source, array.shape(), position)?;
    Ok(Arc::new(array))
}

// ---------------------------------------------------------------------------
// Scopes with keys that are not encoded yet
// ---------------------------------------------------------------------------

type IdKeyedEntries = Vec<(Py<PyAny>, SourceArray)>;
/// `(actor_key, recipient_key, array)`.
type DyadKeyedEntries = Vec<(Py<PyAny>, Py<PyAny>, SourceArray)>;

/// A [`SourceScope`] with the keys as Python objects.
enum ParsedScope {
    Flat(SourceArray),
    PerActor(IdKeyedEntries),
    PerRecipient(IdKeyedEntries),
    PerDyad(DyadKeyedEntries),
    PerGroup(Vec<(Py<PyAny>, ParsedScope)>),
}

impl ParsedScope {
    fn is_scoped(&self) -> bool {
        !matches!(self, ParsedScope::Flat(_))
    }

    fn differs_by_recipient(&self) -> bool {
        match self {
            Self::Flat(_) | Self::PerActor(_) => false,
            Self::PerRecipient(_) | Self::PerDyad(_) => true,
            Self::PerGroup(entries) => entries
                .iter()
                .any(|(_, scope)| scope.differs_by_recipient()),
        }
    }
}

fn parse_one_scope(
    py: Python<'_>,
    kernel: &ComputeKernel,
    value: &Bound<'_, PyAny>,
    source: &str,
    position: SourcePosition,
) -> PyResult<ParsedScope> {
    // A bare array is short for `Global`.
    if value.is_instance_of::<PyUntypedArray>() {
        return Ok(ParsedScope::Flat(extract_source_array(
            kernel, value, source, position,
        )?));
    }
    if let Ok(g) = value.cast::<PyGlobalSource>() {
        let array = extract_source_array(kernel, g.borrow().data.bind(py), source, position)?;
        return Ok(ParsedScope::Flat(array));
    }
    if let Ok(a) = value.cast::<PyActorSource>() {
        let mut entries = Vec::new();
        for (k, v) in &a.borrow().mapping {
            entries.push((
                k.clone_ref(py),
                extract_source_array(kernel, v.bind(py), source, position)?,
            ));
        }
        return Ok(ParsedScope::PerActor(entries));
    }
    if let Ok(r) = value.cast::<PyRecipientSource>() {
        let mut entries = Vec::new();
        for (k, v) in &r.borrow().mapping {
            entries.push((
                k.clone_ref(py),
                extract_source_array(kernel, v.bind(py), source, position)?,
            ));
        }
        return Ok(ParsedScope::PerRecipient(entries));
    }
    if let Ok(d) = value.cast::<PyDyadSource>() {
        let mut entries = Vec::new();
        for (ak, rk, v) in &d.borrow().mapping {
            entries.push((
                ak.clone_ref(py),
                rk.clone_ref(py),
                extract_source_array(kernel, v.bind(py), source, position)?,
            ));
        }
        return Ok(ParsedScope::PerDyad(entries));
    }
    if let Ok(g) = value.cast::<PyGroupSource>() {
        let mut entries = Vec::new();
        for (gk, nested_val) in &g.borrow().mapping {
            let nested = parse_one_scope(py, kernel, nested_val.bind(py), source, position)?;
            entries.push((gk.clone_ref(py), nested));
        }
        return Ok(ParsedScope::PerGroup(entries));
    }
    Err(PyTypeError::new_err(format!(
        "{}data for source '{source}' must be an array or a source_scope, got {}",
        position_prefix(position),
        python_type_name(value)
    )))
}

/// The arrays and scopes of a mapping by source name.
fn parse_sources(
    kernel: &ComputeKernel,
    argument: &str,
    sources: Option<&Bound<'_, PyAny>>,
    position: SourcePosition,
) -> PyResult<Vec<(String, ParsedScope)>> {
    let Some(sources) = sources else {
        return Ok(Vec::new());
    };
    let items = named_items(argument, "source", sources)?.into_iter();
    items
        .map(|(source, value)| {
            let scope = parse_one_scope(value.py(), kernel, &value, &source, position)?;
            Ok((source, scope))
        })
        .collect()
}

/// The kernel source names of a mapping by column name.
fn parse_columns(
    argument: &str,
    columns: Option<&Bound<'_, PyAny>>,
) -> PyResult<BTreeMap<String, String>> {
    let Some(columns) = columns else {
        return Ok(BTreeMap::new());
    };
    let items = named_items(argument, "column", columns)?.into_iter();
    items
        .map(|(column, source)| {
            let source = source.extract::<String>().map_err(|_| {
                PyTypeError::new_err(format!(
                    "the values of {argument} must be strings, got {}",
                    python_type_name(&source)
                ))
            })?;
            Ok((column, source))
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Use-time key encoding
// ---------------------------------------------------------------------------

const TOP_LEVEL: ScopeNames = ScopeNames {
    actor: "source_scope.Actor",
    recipient: "source_scope.Recipient",
};

const INSIDE_GROUP: ScopeNames = ScopeNames {
    actor: "source_scope.Actor inside Group",
    recipient: "source_scope.Recipient inside Group",
};

/// What the keys in the scope of one source are read with.
#[derive(Clone, Copy)]
struct KeyReader<'a> {
    source: &'a str,
    ids: IdTypes<'a>,
    names: ScopeNames,
}

impl KeyReader<'_> {
    /// The class `scope` of the source as an error names it.
    fn written(&self, scope: &str) -> String {
        format!("{scope} of source '{}'", self.source)
    }

    /// Encode the keys of an `Actor` or `Recipient` scope. Keys that name a group
    /// give a `PerGroup` scope.
    fn subjects(
        &self,
        py: Python<'_>,
        entries: &IdKeyedEntries,
        scope: &str,
        role: &'static str,
        build: fn(BTreeMap<Id, SourceArray>) -> SourceScope<SourceArray>,
    ) -> PyResult<SourceScope<SourceArray>> {
        let ctx = KeyContext {
            scope: &self.written(scope),
            role,
            group_dtype: self.ids.group,
        };
        let mut keys = Vec::with_capacity(entries.len());
        for (key, array) in entries {
            let subject = subject_key(key.bind(py), self.ids.actor, &ctx)?;
            keys.push((subject, Arc::clone(array)));
        }
        Ok(match uniform(keys, &ctx)? {
            Keyed::Bare(subjects) => build(subjects),
            Keyed::PerGroup(groups) => SourceScope::PerGroup(
                groups
                    .into_iter()
                    .map(|(group, subjects)| (group, build(subjects)))
                    .collect(),
            ),
        })
    }

    fn scope(&self, py: Python<'_>, scope: &ParsedScope) -> PyResult<SourceScope<SourceArray>> {
        match scope {
            ParsedScope::Flat(array) => Ok(SourceScope::Global(Arc::clone(array))),
            ParsedScope::PerActor(entries) => self.subjects(
                py,
                entries,
                self.names.actor,
                "actor",
                SourceScope::PerActor,
            ),
            ParsedScope::PerRecipient(entries) => self.subjects(
                py,
                entries,
                self.names.recipient,
                "recipient",
                SourceScope::PerRecipient,
            ),
            ParsedScope::PerDyad(entries) => {
                let scope = self.written("source_scope.Dyad");
                let mut map = BTreeMap::new();
                for (ak, rk, v) in entries {
                    let actor = id_from_python(ak.bind(py), self.ids.actor, &scope, "actor")?;
                    let recip = id_from_python(rk.bind(py), self.ids.actor, &scope, "recipient")?;
                    map.insert((actor, recip), Arc::clone(v));
                }
                Ok(SourceScope::PerDyad(map))
            }
            ParsedScope::PerGroup(entries) => {
                let group_dtype = self.ids.group.ok_or_else(|| {
                    PyValueError::new_err(format!(
                        "{} names groups, which only a Dataset has. For a Group, pass the \
                         scope inside it",
                        self.written("source_scope.Group")
                    ))
                })?;
                let within = Self {
                    ids: IdTypes {
                        group: None,
                        ..self.ids
                    },
                    names: INSIDE_GROUP,
                    ..*self
                };
                let scope = self.written("source_scope.Group");
                let mut map = BTreeMap::new();
                for (gk, nested) in entries {
                    let gid = id_from_python(gk.bind(py), group_dtype, &scope, "group")?;
                    map.insert(gid, within.scope(py, nested)?);
                }
                Ok(SourceScope::PerGroup(map))
            }
        }
    }
}

// ---------------------------------------------------------------------------
// PyKernelExtractor
// ---------------------------------------------------------------------------

struct KernelDefinition {
    kernel: ComputeKernel,
    /// Kernel source name by column.
    actor_sources: BTreeMap<String, String>,
    /// Kernel source name by column. Empty for individuals.
    recipient_sources: BTreeMap<String, String>,
    additional_sources: Vec<(String, ParsedScope)>,
    static_sources: Vec<(String, ParsedScope)>,
    /// `None` for `"auto"`.
    layout: Option<MemoryLayout>,
}

//  @pyi-doc:KernelExtractor:python/vassi/containers/sampling/__init__.pyi
/// A :term:`kernel <Kernel>` with the columns and arrays that it reads.
#[pyclass(name = "KernelExtractor", module = "vassi.containers.sampling", extends = PyBaseExtractor, frozen)]
pub struct PyKernelExtractor {
    definition: Arc<KernelDefinition>,
}

#[pymethods]
impl PyKernelExtractor {
    #[new]
    #[pyo3(signature = (
        kernel,
        actor_sources,
        *,
        recipient_sources=None,
        additional_sources=None,
        static_sources=None,
        order="auto",
    ))]
    fn __new__(
        kernel: &Bound<'_, PyAny>,
        actor_sources: &Bound<'_, PyAny>,
        recipient_sources: Option<&Bound<'_, PyAny>>,
        additional_sources: Option<&Bound<'_, PyAny>>,
        static_sources: Option<&Bound<'_, PyAny>>,
        order: &str,
    ) -> PyResult<(Self, PyBaseExtractor)> {
        let kernel = extract_compute_kernel(kernel)?;
        let dimensionality = kernel.dimensionality();
        if dimensionality > 1 {
            return Err(PyValueError::new_err(format!(
                "kernel dimensionality must be 1, one value per feature, got \
                 {dimensionality}. Call .flatten() on the expression before \
                 compiling it to spread each component over its own column."
            )));
        }

        let actor_sources = parse_columns("actor_sources", Some(actor_sources))?;
        let recipient_sources = parse_columns("recipient_sources", recipient_sources)?;

        let layout = match order {
            "C" => Some(MemoryLayout::C),
            "F" => Some(MemoryLayout::Fortran),
            "auto" => None,
            other => {
                return Err(PyValueError::new_err(format!(
                    "order must be 'C', 'F', or 'auto', got '{other}'"
                )));
            }
        };

        let parse =
            |argument, sources, position| parse_sources(&kernel, argument, sources, position);
        let additional_sources = parse(
            "additional_sources",
            additional_sources,
            SourcePosition::Temporal,
        )?;
        let static_sources = parse("static_sources", static_sources, SourcePosition::Static)?;

        let definition = KernelDefinition {
            kernel,
            actor_sources,
            recipient_sources,
            additional_sources,
            static_sources,
            layout,
        };
        definition.validate_construction()?;
        let definition = Arc::new(definition);
        let base = PyBaseExtractor::new(Arc::clone(&definition) as _);
        Ok((Self { definition }, base))
    }

    //  @pyi-doc:KernelExtractor.kernel:python/vassi/containers/sampling/__init__.pyi
    /// Kernel that computes the features.
    #[getter]
    fn kernel(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        match &self.definition.kernel {
            ComputeKernel::Raw(kernel) => {
                let (wrapper, base) = PyKernel::from_arc(Arc::clone(kernel));
                let bound = Py::new(py, PyClassInitializer::from(base).add_subclass(wrapper))?;
                Ok(bound.into_any())
            }
            ComputeKernel::Windowed(windowed) => {
                let rebuilt = postural_features::prelude::WindowedKernel::new(
                    Arc::clone(windowed.kernel()),
                    Arc::clone(windowed.aggregator()),
                );
                let (wrapper, base) = PyWindowedKernel::from_windowed(rebuilt);
                let bound = Py::new(py, PyClassInitializer::from(base).add_subclass(wrapper))?;
                Ok(bound.into_any())
            }
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "KernelExtractor(num_features={})",
            self.definition.num_features()
        )
    }
}

impl KernelDefinition {
    /// The name of the first source that depends on the ids of the element, if any.
    fn scoped_source(&self) -> Option<&str> {
        let mut sources = self.additional_sources.iter().chain(&self.static_sources);
        sources
            .find(|(_, scope)| scope.is_scoped())
            .map(|(name, _)| name.as_str())
    }

    /// Check that every source of the kernel is supplied.
    fn validate_construction(&self) -> PyResult<()> {
        let names = |sources: &[(String, ParsedScope)]| {
            Some(sources.iter().map(|(name, _)| (name.clone(), ())).collect())
        };
        validate_source_coverage(
            &self.kernel,
            &self.actor_sources,
            &self.recipient_sources,
            &names(&self.additional_sources),
            &names(&self.static_sources),
        )
        .map_err(PyErr::from)
    }

    fn build_scoped(&self, py: Python<'_>, ids: IdTypes<'_>) -> PyResult<KernelExtractor> {
        let encode = |sources: &[(String, ParsedScope)]| {
            let scoped = sources.iter().map(|(source, scope)| {
                let reader = KeyReader {
                    source,
                    ids,
                    names: TOP_LEVEL,
                };
                Ok((source.clone(), reader.scope(py, scope)?))
            });
            let scoped = scoped.collect::<PyResult<ScopedSources>>()?;
            Ok::<_, PyErr>((!scoped.is_empty()).then_some(scoped))
        };
        let extractor = KernelExtractor::with_scoped_sources(
            self.kernel.clone(),
            self.actor_sources.clone(),
            self.recipient_sources.clone(),
            encode(&self.additional_sources)?,
            encode(&self.static_sources)?,
            self.layout,
        )?;
        // Only a scope by group reads a group id, and that needs its type.
        let group = ids.group.unwrap_or(&DiscreteDType::I64);
        Ok(extractor.with_id_dtypes(group.clone(), ids.actor.clone()))
    }

    fn build_flat(&self) -> PyResult<KernelExtractor> {
        Ok(KernelExtractor::for_dyad(
            self.kernel.clone(),
            self.actor_sources.clone(),
            self.recipient_sources.clone(),
            flat_sources(&self.additional_sources),
            flat_sources(&self.static_sources),
            self.layout,
        )?)
    }
}

impl ExtractorDefinition for KernelDefinition {
    fn num_features(&self) -> usize {
        self.kernel.num_columns()
    }

    fn names(&self, limits: NameLimits) -> PyResult<Vec<String>> {
        self.kernel
            .names(limits.depth, limits.max_args, limits.max_reduce_args)
            .map_err(PyValueError::new_err)
    }

    fn reads_recipient(&self) -> bool {
        let is_read = |source: &String| {
            let temporal = self.kernel.required_sources().iter();
            let mut read = temporal.chain(self.kernel.required_static_sources());
            read.any(|name| name == source)
        };
        let mut arrays = self.additional_sources.iter().chain(&self.static_sources);
        self.recipient_sources.values().any(is_read)
            || arrays.any(|(source, scope)| scope.differs_by_recipient() && is_read(source))
    }

    fn build(&self, py: Python<'_>, ids: Option<IdTypes<'_>>) -> PyResult<AnyExtractor> {
        let extractor = match (self.scoped_source(), ids) {
            (None, _) => self.build_flat()?,
            (Some(_), Some(ids)) => self.build_scoped(py, ids)?,
            (Some(source), None) => {
                return Err(PyValueError::new_err(format!(
                    "source '{source}' has one array per id, but an Individual or Dyad that was \
                     created without a group has no ids. Pass one array for it, or use a Group or \
                     a Dataset"
                )));
            }
        };
        Ok(AnyExtractor::Kernel(extractor))
    }
}

/// The flat sources, `None` without one.
fn flat_sources(parsed: &[(String, ParsedScope)]) -> Option<BTreeMap<String, SourceArray>> {
    let map: BTreeMap<String, SourceArray> = parsed
        .iter()
        .filter_map(|(name, scope)| match scope {
            ParsedScope::Flat(array) => Some((name.clone(), Arc::clone(array))),
            _ => None,
        })
        .collect();
    if map.is_empty() { None } else { Some(map) }
}
