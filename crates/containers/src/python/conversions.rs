//! Conversion helpers: Python objects <-> Rust domain types.
//!
//! Each function converts a Python-native representation to the corresponding
//! Rust domain type. Functions are `pub(crate)`, called from the container
//! `#[pymethods]` implementations.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use ndarray::{Array, ArrayView, Dimension};
use numpy::PyArrayMethods;
use py_backed_ndarray::{addressable_or_copy, array_type_error, python_type_name};
use pyo3::Borrowed;
use pyo3::exceptions::{PyKeyError, PyOverflowError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyEllipsis, PyList, PyMapping, PyString, PyTuple};
use rand::SeedableRng;
use rand::rngs::StdRng;

use super::scoping::selection_scope::PyGroupSelection;
use super::scoping::subject_key::{KeyContext, subject_key};
use super::stubs::extract_quantized_trajectory;
use crate::annotation::{Gaps, Labels, code_or_nan};
use crate::category_config::{CategoryConfig, encode_category};
use crate::element::{Container, HasMetadataExt};
use crate::error::{PROBABILITY_AXES, as_dtype, fmt_ids};
use crate::multi_target::TargetCodes;
use crate::observations::IdentityColumns;
use crate::prediction::{
    HasPredictions, PredictionPriority, PriorityInput, PriorityLevel, PriorityScorer,
    TimestampLimit,
};
use crate::sample_description::SampleDescription;
use crate::split_indices::cumulative_offsets;
use crate::{CategorySpec, Id, Proportion, SelectionSet};
use columnar_store::python::types::{PyCategoricalDType, PyIntDType};
use columnar_store::{
    CategoricalDtype, ColumnKey, ColumnShape, ColumnSlice, DiscreteDType, Schema, fmt_shape,
};
use postural_features::window::Aggregation;
use trajectory::python::inner_view::InnerView;
use trajectory::python::timestamped::PyTimestampedView;
use trajectory::{MaybeUnsorted, TimestampedView};

/// Convert a Python `int | str` to [`Id`], using the provided dtype for
/// interpretation.
///
/// - `DiscreteDType::I64`: extract a Python `int`, or anything else with
///   `__index__`, as `Id::I64`.
/// - `DiscreteDType::Categorical(dtype)`: extract a Python `str` and encode it
///   against the given `CategoricalDtype`.
///
/// A `bool` is not an id, though it has `__index__`.
///
/// A value of another type is a `TypeError`, and a label that the dtype does not
/// list a `ValueError`. Both start with `argument`. `role` says what the id names:
/// an `actor`, a `recipient` or a `group`.
pub(crate) fn id_from_python(
    obj: &Bound<'_, pyo3::PyAny>,
    dtype: &DiscreteDType,
    argument: &str,
    role: &str,
) -> PyResult<Id> {
    let not_an_id = |new_err: fn(String) -> PyErr| match obj.repr() {
        Ok(value) => new_err(format!(
            "{argument}: {value} is no {role} id; the {role} ids are {}",
            fmt_ids(dtype)
        )),
        Err(repr_error) => repr_error,
    };
    match dtype {
        DiscreteDType::I64 => {
            if obj.is_instance_of::<PyBool>() {
                return Err(not_an_id(PyTypeError::new_err));
            }
            obj.extract().map(Id::I64).map_err(|error| {
                if error.is_instance_of::<PyTypeError>(obj.py()) {
                    not_an_id(PyTypeError::new_err)
                } else {
                    error
                }
            })
        }
        DiscreteDType::Categorical(labels) => {
            let label = obj
                .cast::<PyString>()
                .map_err(|_| not_an_id(PyTypeError::new_err))?;
            labels
                .encode(label.to_str()?)
                .map(Id::Categorical)
                .map_err(|_| not_an_id(PyValueError::new_err))
        }
    }
}

/// The error of reading `key` as the id of something that has to exist.
///
/// [`id_from_python`] reports a label that the dtype does not list as a
/// `ValueError`. No element has that label, which makes it a `KeyError` here.
pub(crate) fn as_missing_key(error: PyErr, key: &Bound<'_, PyAny>) -> PyErr {
    if error.is_instance_of::<PyValueError>(key.py()) {
        missing_key(key)
    } else {
        error
    }
}

/// A `KeyError` with the key as it was written.
pub(crate) fn missing_key(key: &Bound<'_, PyAny>) -> PyErr {
    PyKeyError::new_err((key.clone().unbind(),))
}

/// Turn the `ValueError` of a label that the dtype of the ids does not list into a
/// `KeyError` with the same text.
fn as_unknown_id(error: PyErr, py: Python<'_>) -> PyErr {
    if error.is_instance_of::<PyValueError>(py) {
        PyKeyError::new_err(error.value(py).to_string())
    } else {
        error
    }
}

/// Convert an [`Id`] back to a Python `int | str`, using the provided dtype
/// for decoding.
pub(crate) fn id_to_python(
    py: Python<'_>,
    id: &Id,
    dtype: &DiscreteDType,
) -> PyResult<Py<pyo3::PyAny>> {
    match (id, dtype) {
        (Id::I64(v), DiscreteDType::I64) => Ok(v.into_pyobject(py)?.into_any().unbind()),
        (Id::Categorical(code), DiscreteDType::Categorical(cat_dtype)) => {
            let label = cat_dtype
                .decode(*code)
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            Ok(label.into_pyobject(py)?.into_any().unbind())
        }
        _ => Err(PyTypeError::new_err("Id variant does not match dtype")),
    }
}

/// Convert an element's identity ids to its Python key: a bare id for an
/// individual, an `(actor, recipient)` tuple for a dyad.
pub(crate) fn element_key_to_python(
    py: Python<'_>,
    ids: &[Id],
    dtype: &DiscreteDType,
) -> PyResult<Py<PyAny>> {
    if let [id] = ids {
        return id_to_python(py, id, dtype);
    }
    let parts = ids
        .iter()
        .map(|id| id_to_python(py, id, dtype))
        .collect::<PyResult<Vec<_>>>()?;
    Ok(PyTuple::new(py, parts)?.into_any().unbind())
}

/// Category names from any Python iterable of `str`, in iteration order.
///
/// A bare `str` is refused: iterating one would read each character as a name.
#[derive(Default)]
pub(crate) struct CategoryNames(Vec<String>);

impl std::ops::Deref for CategoryNames {
    type Target = [String];

    fn deref(&self) -> &[String] {
        &self.0
    }
}

impl<'py> FromPyObject<'_, 'py> for CategoryNames {
    type Error = PyErr;

    fn extract(obj: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        if obj.is_instance_of::<PyString>() {
            return Err(PyTypeError::new_err(format!(
                "expected an iterable of names, got the single string {}; pass a list of names",
                obj.repr()?
            )));
        }
        obj.try_iter()?
            .map(|name| name?.extract())
            .collect::<PyResult<_>>()
            .map(Self)
    }
}

/// The names and values of a mapping, in its order. `by` says in an error what the
/// names stand for.
pub(crate) fn named_items<'py>(
    argument: &str,
    by: &str,
    values: &Bound<'py, PyAny>,
) -> PyResult<Vec<(String, Bound<'py, PyAny>)>> {
    let mapping = values.cast::<PyMapping>().map_err(|_| {
        PyTypeError::new_err(format!(
            "{argument} must be a mapping by {by}, got {}",
            python_type_name(values)
        ))
    })?;
    mapping
        .items()?
        .iter()
        .map(|item| {
            let (name, value): (Bound<'py, PyAny>, Bound<'py, PyAny>) = item.extract()?;
            let name = name.extract::<String>().map_err(|_| {
                PyTypeError::new_err(format!(
                    "the keys of {argument} must be strings, got {}",
                    python_type_name(&name)
                ))
            })?;
            Ok((name, value))
        })
        .collect()
}

/// An integer argument as an unsigned number.
///
/// For a negative one PyO3 raises an `OverflowError` without the name of the
/// argument.
pub(crate) fn non_negative(argument: &str, value: i64) -> PyResult<usize> {
    usize::try_from(value).map_err(|_| negative_argument(argument, &value))
}

/// An integer argument that counts something, as an unsigned number. PyO3 would raise
/// an `OverflowError` for a negative one.
pub(crate) fn at_least_one(argument: &str, value: i64) -> PyResult<usize> {
    let count = usize::try_from(value).ok().filter(|&count| count >= 1);
    count
        .ok_or_else(|| PyValueError::new_err(format!("{argument} must be at least 1, got {value}")))
}

fn negative_argument(argument: &str, value: &impl ToString) -> PyErr {
    let (argument, value) = (argument.to_string(), value.to_string());
    crate::Error::NegativeArgument { argument, value }.into()
}

/// The value of `argument` if Python takes it as an index, as it does a numpy
/// integer, and `None` otherwise. A `bool` is not an integer here.
fn unsigned_from_python(argument: &str, obj: &Bound<'_, PyAny>) -> PyResult<Option<usize>> {
    if obj.extract::<bool>().is_ok() {
        return Ok(None);
    }
    let index = obj.py().import("operator")?.getattr("index")?;
    let Ok(value) = index.call1((obj,)) else {
        return Ok(None);
    };
    if value.lt(0)? {
        return Err(negative_argument(argument, &value));
    }
    value.extract().map(Some).map_err(|_| {
        PyOverflowError::new_err(format!(
            "{argument} must be at most {}, got {value}",
            usize::MAX
        ))
    })
}

/// Convert a Python `int | float` to [`Proportion`]. An integer is a count.
/// `argument` names the value in the errors.
pub(crate) fn proportion_from_python(
    argument: &str,
    obj: &Bound<'_, pyo3::PyAny>,
) -> PyResult<Proportion> {
    if let Some(count) = unsigned_from_python(argument, obj)? {
        return Ok(Proportion::Count(count));
    }
    match obj.extract::<f64>() {
        Ok(fraction) if obj.extract::<bool>().is_err() => Ok(Proportion::Fraction(fraction)),
        _ => Err(PyTypeError::new_err(format!(
            "{argument} must be an int or a float, got {}",
            obj.repr()?
        ))),
    }
}

/// Convert a Python `int | Sequence[int]` to `Vec<i32>`. `argument` is the mapping
/// that has it as a key.
///
/// PyO3 reads a `bool` as an int and a `str` as a sequence of its characters.
/// Both are refused by name.
pub(crate) fn ranks_from_python(
    argument: &str,
    obj: &Bound<'_, pyo3::PyAny>,
) -> PyResult<Vec<i32>> {
    let ranks = if obj.extract::<bool>().is_ok() || obj.is_instance_of::<PyString>() {
        None
    } else {
        let rank = obj.extract::<i32>().map(|rank| vec![rank]);
        rank.or_else(|_| obj.extract()).ok()
    };
    match ranks {
        Some(ranks) => neighbor_ranks(argument, ranks),
        None => Err(PyTypeError::new_err(format!(
            "{argument}: {} is neither a rank nor a tuple of ranks",
            obj.repr()?
        ))),
    }
}

/// The ranks of `argument`, each at least -1.
pub(crate) fn neighbor_ranks(argument: &str, ranks: Vec<i32>) -> PyResult<Vec<i32>> {
    match ranks.iter().find(|&&rank| rank < -1) {
        None => Ok(ranks),
        Some(rank) => Err(PyValueError::new_err(format!(
            "{argument} contains the rank {rank}. The nearest neighbor has rank 0, and -1 stands \
             for timestamps without a measured distance"
        ))),
    }
}

/// Convert a Python `str | tuple[str, ...]` to [`CategorySpec`].
pub(crate) fn category_spec_from_python(obj: &Bound<'_, pyo3::PyAny>) -> PyResult<CategorySpec> {
    if let Ok(v) = obj.cast::<PyString>() {
        let s: String = v.extract()?;
        return Ok(CategorySpec::Single(s));
    }
    let items: Vec<String> = obj.extract()?;
    if items.is_empty() {
        return Err(PyValueError::new_err(
            "category spec sequence must not be empty",
        ));
    }
    Ok(CategorySpec::Multiple(items))
}

/// Convert the argument `mode`, `str | tuple[str, float]`, to [`Aggregation`].
pub(crate) fn aggregation_from_python(obj: &Bound<'_, pyo3::PyAny>) -> PyResult<Aggregation> {
    let name = obj.extract::<String>();
    let quantile = obj.extract::<(String, f64)>();
    match (name.as_deref(), &quantile) {
        (Ok("min"), _) => return Ok(Aggregation::Min),
        (Ok("max"), _) => return Ok(Aggregation::Max),
        (Ok("mean"), _) => return Ok(Aggregation::Mean),
        (Ok("median"), _) => return Ok(Aggregation::Quantile(0.5)),
        (_, Ok((name, q))) if name == "quantile" => return Ok(Aggregation::Quantile(*q)),
        _ => {}
    }
    let message = format!(
        "mode must be 'min', 'max', 'mean', 'median' or ('quantile', q), got {}",
        obj.repr()?
    );
    let tuple = obj.cast::<PyTuple>();
    let is_wrong_value = name.is_ok() || quantile.is_ok() || tuple.is_ok_and(|t| t.len() != 2);
    Err(if is_wrong_value {
        PyValueError::new_err(message)
    } else {
        PyTypeError::new_err(message)
    })
}

/// Convert a `random_state` argument, `int | None | numpy.random.Generator`, to
/// [`StdRng`].
///
/// A `Generator` gives the seed: one `random_raw()` of its bit generator, which
/// every `BitGenerator` has. This advances the stream of the `Generator`.
pub(crate) fn rng_from_python(obj: &Bound<'_, pyo3::PyAny>) -> PyResult<StdRng> {
    if obj.is_none() {
        return Ok(StdRng::from_entropy());
    }
    if let Some(seed) = unsigned_from_python("random_state", obj)? {
        return Ok(StdRng::seed_from_u64(seed as u64));
    }
    let Ok(bg) = obj.getattr("bit_generator") else {
        return Err(PyTypeError::new_err(format!(
            "random_state must be an int, None or a numpy.random.Generator, got {}",
            obj.repr()?
        )));
    };
    let seed: u64 = bg.call_method0("random_raw")?.extract()?;
    Ok(StdRng::seed_from_u64(seed))
}

/// The generator of an optional `random_state`, seeded from system entropy
/// without one.
pub(crate) fn optional_rng(obj: Option<&Bound<'_, pyo3::PyAny>>) -> PyResult<StdRng> {
    obj.map_or_else(|| Ok(StdRng::from_entropy()), rng_from_python)
}

/// The entries of the `actors` argument of a selection, at least one.
///
/// A bare `str` is refused: iterating one would read each character as an id.
fn selected_actors<'py>(actors: &Bound<'py, PyAny>) -> PyResult<Vec<Bound<'py, PyAny>>> {
    if actors.is_instance_of::<PyString>() {
        let id = actors.repr()?;
        return Err(PyTypeError::new_err(format!(
            "actors must be an iterable of ids, got the single string {id}. Pass a list: [{id}]"
        )));
    }
    let Ok(entries) = actors.try_iter() else {
        return Err(PyTypeError::new_err(format!(
            "actors must be an iterable of ids, got {}. Pass a list, also for a single actor",
            actors.repr()?
        )));
    };
    let entries = entries.collect::<PyResult<Vec<_>>>()?;
    if entries.is_empty() {
        return Err(PyValueError::new_err(
            "actors is empty. Name at least one actor",
        ));
    }
    Ok(entries)
}

/// Convert a Python iterable of subject keys and [`selection_scope::Group`]
/// scopes to [`SelectionSet`].
///
/// The iterable is a union of predicates: a bare key selects its actor in every
/// group, a group-qualified key or a `Group` scope selects within the group it
/// names, and the two compose.
///
/// [`selection_scope::Group`]: super::scoping::selection_scope::PyGroupSelection
pub(crate) fn selection_set_from_python(
    obj: &Bound<'_, pyo3::PyAny>,
    actor_dtype: &DiscreteDType,
    group_dtype: &DiscreteDType,
) -> PyResult<SelectionSet> {
    let method = "Dataset.with_selection";
    let ctx = KeyContext {
        scope: method,
        role: "actor",
        group_dtype: Some(group_dtype),
    };
    let inside_group = KeyContext {
        scope: "selection_scope.Group",
        role: "actor",
        group_dtype: None,
    };
    let mut actors: BTreeSet<Id> = BTreeSet::new();
    let mut specific: BTreeSet<(Id, Id)> = BTreeSet::new();

    for item in selected_actors(obj)? {
        if let Ok(scope) = item.extract::<PyRef<'_, PyGroupSelection>>() {
            for (key, actors) in &scope.mapping {
                let key = key.bind(item.py());
                let group = id_from_python(key, group_dtype, method, "group")
                    .map_err(|e| as_unknown_id(e, item.py()))?;
                for actor in actors.bind(item.py()) {
                    let key = subject_key(&actor, actor_dtype, &inside_group)
                        .map_err(|e| as_unknown_id(e, item.py()))?;
                    specific.insert((group.clone(), key.subject));
                }
            }
            continue;
        }
        let key = subject_key(&item, actor_dtype, &ctx).map_err(|e| as_unknown_id(e, item.py()))?;
        match key.group {
            Some(group) => specific.insert((group, key.subject)),
            None => actors.insert(key.subject),
        };
    }

    if !actors.is_empty() && !specific.is_empty() {
        return Ok(SelectionSet::Mixed { actors, specific });
    }
    if !specific.is_empty() {
        return Ok(SelectionSet::Specific(specific));
    }
    Ok(SelectionSet::Actors(actors))
}

/// `Mapping[str, float] | None` -> `Option<BTreeMap<String, f64>>`.
pub(crate) fn thresholds_from_python(
    obj: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<BTreeMap<String, f64>>> {
    let Some(obj) = obj else { return Ok(None) };
    if obj.is_none() {
        return Ok(None);
    }
    let mapping = obj.cast::<PyMapping>()?;
    values_by_category(mapping).map(Some)
}

/// `Mapping[str, V]` -> `BTreeMap<String, V>`.
fn values_by_category<'py, V>(mapping: &Bound<'py, PyMapping>) -> PyResult<BTreeMap<String, V>>
where
    V: for<'a> FromPyObject<'a, 'py, Error = PyErr>,
{
    let mut result = BTreeMap::new();
    for key in mapping.keys()?.iter() {
        let name: String = key.extract()?;
        result.insert(name, mapping.get_item(&key)?.extract()?);
    }
    Ok(result)
}

/// `int | Mapping[str, int]` -> `TimestampLimit`.
impl<'py> FromPyObject<'_, 'py> for TimestampLimit {
    type Error = PyErr;

    fn extract(obj: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        match obj.cast::<PyMapping>() {
            Ok(mapping) => values_by_category(&mapping).map(TimestampLimit::PerCategory),
            Err(_) => obj.extract().map(TimestampLimit::Shared),
        }
    }
}

/// `Literal["background", "unlabeled"]` -> `Gaps`.
impl<'py> FromPyObject<'_, 'py> for Gaps {
    type Error = PyErr;

    fn extract(obj: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        match obj.extract::<String>().as_deref() {
            Ok("background") => Ok(Self::Background),
            Ok("unlabeled") => Ok(Self::Unlabeled),
            _ => Err(PyValueError::new_err(format!(
                "gaps must be 'background' or 'unlabeled', got {}",
                obj.repr()?
            ))),
        }
    }
}

/// The `priority` argument of `clean_predictions`. An omitted priority and an
/// explicit `None` differ: only the latter agrees to keep overlaps. The Python
/// signature shows `Ellipsis` for the omitted one.
pub(crate) enum CleaningPriority {
    Omitted,
    Stated(Option<PredictionPriority>),
}

impl<'py> FromPyObject<'_, 'py> for CleaningPriority {
    type Error = PyErr;

    fn extract(obj: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        if obj.is(PyEllipsis::get(obj.py())) {
            return Ok(Self::Omitted);
        }
        if obj.is_none() {
            return Ok(Self::Stated(None));
        }
        extract_prediction_priority(&obj).map(|priority| Self::Stated(Some(priority)))
    }
}

impl CleaningPriority {
    /// The priority for the dyads of `container`. Filling gaps can make them
    /// overlap. `max_gap` needs a stated priority.
    pub(crate) fn for_dyads(
        self,
        container: &impl HasPredictions,
        max_gap: Option<&TimestampLimit>,
    ) -> PyResult<Option<PredictionPriority>> {
        require_discretized(container)?;
        match self {
            Self::Stated(priority) => Ok(priority),
            Self::Omitted if max_gap.is_none() => Ok(None),
            Self::Omitted => Err(PyValueError::new_err(
                "max_gap can make the predictions of one actor overlap: \
                 pass a priority to resolve the overlaps, or priority=None to keep them",
            )),
        }
    }

    /// Refuse a priority for the individuals of `container`, a `kind` of collection.
    pub(crate) fn for_individuals(
        self,
        container: &impl HasPredictions,
        kind: &str,
    ) -> PyResult<()> {
        require_discretized(container)?;
        match self {
            Self::Stated(Some(_)) => Err(resolves_dyads_only(kind)),
            Self::Stated(None) | Self::Omitted => Ok(()),
        }
    }
}

fn require_discretized(container: &impl HasPredictions) -> PyResult<()> {
    match container.y_pred() {
        Some(_) => Ok(()),
        None => Err(crate::error::Error::NotDiscretized.into()),
    }
}

/// Implement `clean_predictions` on the inner enum of one collection, named
/// `container` in the error for individuals. `container_of` borrows the
/// container from the value of a variant.
macro_rules! impl_clean_predictions {
    ($inner:ident, $container:literal, $container_of:path) => {
        impl $inner {
            /// Fill gaps, resolve overlaps and drop short intervals in the
            /// predictions.
            fn clean_predictions(
                &self,
                max_gap: Option<&TimestampLimit>,
                min_duration: Option<&TimestampLimit>,
                priority: CleaningPriority,
            ) -> PyResult<Self> {
                Ok(match self {
                    Self::PredictedIndividual(inner) => {
                        let inner = $container_of(inner);
                        priority.for_individuals(inner, $container)?;
                        Self::PredictedIndividual(
                            inner.clean_predictions(max_gap, min_duration)?.into(),
                        )
                    }
                    Self::PredictedDyad(inner) => {
                        let inner = $container_of(inner);
                        let priority = priority.for_dyads(inner, max_gap)?;
                        Self::PredictedDyad(
                            inner
                                .clean_predictions(max_gap, min_duration, priority)?
                                .into(),
                        )
                    }
                    Self::AnnotatedPredictedIndividual(inner) => {
                        let inner = $container_of(inner);
                        priority.for_individuals(inner, $container)?;
                        Self::AnnotatedPredictedIndividual(
                            inner.clean_predictions(max_gap, min_duration)?.into(),
                        )
                    }
                    Self::AnnotatedPredictedDyad(inner) => {
                        let inner = $container_of(inner);
                        let priority = priority.for_dyads(inner, max_gap)?;
                        Self::AnnotatedPredictedDyad(
                            inner
                                .clean_predictions(max_gap, min_duration, priority)?
                                .into(),
                        )
                    }
                    _ => return Err(pyo3::exceptions::PyValueError::new_err("not predicted")),
                })
            }
        }
    };
}
pub(super) use impl_clean_predictions;

/// The error for a priority in a `container`, a group or a dataset, of individuals.
pub(crate) fn resolves_dyads_only(container: &str) -> PyErr {
    PyTypeError::new_err(format!(
        "this {container} has individuals as elements, and their predictions do not overlap; \
         priority is only for dyads"
    ))
}

/// `Labels` -> 1-D `np.uint8` array of category codes. Sparse labels give an
/// `np.float32` array instead, with NaN for unlabeled samples.
pub(crate) fn labels_to_python(py: Python<'_>, labels: &Labels<'_>) -> PyResult<Py<PyAny>> {
    let (codes, unlabeled) = labels.codes_to_vec()?;
    if unlabeled.is_none() {
        return Ok(numpy::PyArray1::from_vec(py, codes).into_any().unbind());
    }
    let codes = codes
        .into_iter()
        .map(|code| code_or_nan(code, unlabeled))
        .collect();
    Ok(numpy::PyArray1::from_vec(py, codes).into_any().unbind())
}

/// `Labels` -> 1-D `np.bool_` array, true for the samples that have a label.
pub(crate) fn labeled_to_python(py: Python<'_>, labels: &Labels<'_>) -> PyResult<Py<PyAny>> {
    let (codes, unlabeled) = labels.codes_to_vec()?;
    let labeled = codes
        .into_iter()
        .map(|code| Some(code) != unlabeled)
        .collect();
    Ok(numpy::PyArray1::from_vec(py, labeled).into_any().unbind())
}

/// A column of predicted labels -> 1-D `np.uint8` array of category codes.
pub(crate) fn predicted_labels_to_python(
    py: Python<'_>,
    y_pred: Option<ColumnSlice<'_, CategoricalDtype>>,
) -> PyResult<Option<Py<PyAny>>> {
    let Some(y_pred) = y_pred else {
        return Ok(None);
    };
    let codes = y_pred.codes_to_vec().map_err(crate::error::Error::from)?;
    Ok(Some(
        numpy::PyArray1::from_vec(py, codes).into_any().unbind(),
    ))
}

/// Convert a `SampleDescription` to a Python list of dicts.
pub(crate) fn intervals_to_py_list(
    py: Python<'_>,
    desc: &SampleDescription,
) -> PyResult<Py<PyAny>> {
    let list = PyList::empty(py);
    for interval in desc.intervals() {
        let d = PyDict::new(py);
        d.set_item("global_start", interval.global_start)?;
        d.set_item("len", interval.len)?;
        match interval.category_code {
            Some(c) => d.set_item("category_code", c)?,
            None => d.set_item("category_code", py.None())?,
        }
        list.append(d)?;
    }
    Ok(list.into_any().unbind())
}

/// Replace the category codes in `counts` by their names in `category_config`.
///
/// `categories` selects names of `category_config`, and a name without an entry
/// in `counts` gets 0. `None` keeps the categories in `counts`.
pub(crate) fn counts_by_name(
    category_config: &CategoryConfig,
    counts: &BTreeMap<u8, usize>,
    categories: Option<CategoryNames>,
) -> PyResult<BTreeMap<String, usize>> {
    if let Some(selected) = categories {
        let mut result = BTreeMap::new();
        for name in selected.iter() {
            let code = encode_category(category_config.dtype(), "categories", name)?;
            result.insert(name.clone(), counts.get(&code).copied().unwrap_or(0));
        }
        Ok(result)
    } else {
        let mut result = BTreeMap::new();
        for (&code, &count) in counts {
            let name = category_config.decode(code).map_err(PyErr::from)?;
            result.insert(name.to_string(), count);
        }
        Ok(result)
    }
}

/// Filter a per-category score vector by category names.
///
/// `scores[i]` is the score of the category with code `i`. The result follows
/// the order of `categories` and repeats a repeated name. `None` keeps all.
pub(crate) fn filter_scores_by_category(
    category_config: &CategoryConfig,
    scores: Vec<f64>,
    categories: Option<CategoryNames>,
) -> PyResult<Vec<f64>> {
    let Some(selected) = categories else {
        return Ok(scores);
    };
    let mut out = Vec::with_capacity(selected.len());
    for name in selected.iter() {
        let code = encode_category(category_config.dtype(), "categories", name)? as usize;
        let value = scores.get(code).copied().unwrap_or_else(|| {
            unreachable!(
                "score index {code} out of range for '{name}' (scores.len()={len}) — vector was not produced against this CategoryConfig",
                len = scores.len()
            )
        });
        out.push(value);
    }
    Ok(out)
}

/// Wrap an interval table as a Python `QuantizedIntervalTable`.
pub(crate) fn interval_table_to_python(
    py: Python<'_>,
    table: tabular_intervals::IntervalTable<tabular_intervals::Integer>,
) -> PyResult<Py<PyAny>> {
    let py_table = tabular_intervals::python::table::new_quantized_from_integer(py, table)?;
    Ok(py_table.into_any())
}

/// Wrap an observation table as a Python `QuantizedIntervalTable`.
pub(crate) fn observations_to_python(
    py: Python<'_>,
    observations: &crate::observations::Observations,
) -> PyResult<Py<PyAny>> {
    interval_table_to_python(py, observations.table().clone())
}

/// Convert a confusion matrix to a square `np.uint64` array, row-major over
/// the prediction category codes.
pub(crate) fn confusion_to_python(
    py: Python<'_>,
    counts: &crate::scoring::ConfusionCounts,
) -> PyResult<Py<PyAny>> {
    let n = counts.n_categories();
    let cells: Vec<u64> = counts.counts().iter().map(|&count| count as u64).collect();
    let matrix = ndarray::Array2::from_shape_vec((n, n), cells)
        .expect("the matrix holds exactly n_categories squared cells");
    Ok(numpy::PyArray2::from_owned_array(py, matrix)
        .into_any()
        .unbind())
}

/// Copy a 1-D float32 or float64 array into `output`.
///
/// Another element type or number of dimensions is a `TypeError`, another
/// length a `ValueError`. `context` writes the start of their messages.
pub(crate) fn extract_f64_into_1d(
    obj: &Bound<'_, PyAny>,
    output: &mut ndarray::ArrayViewMut1<'_, f64>,
    context: impl Fn() -> String,
) -> PyResult<()> {
    let expected_len = output.len();

    if let Ok(py_arr) = obj.cast::<numpy::PyArrayDyn<f64>>() {
        let py_arr = addressable_or_copy(py_arr)?;
        let readonly = py_arr
            .try_readonly()
            .map_err(|e| PyValueError::new_err(format!("{}: cannot read array: {e}", context())))?;
        let view = readonly.as_array();
        if view.ndim() != 1 {
            return Err(PyTypeError::new_err(format!(
                "{}: expected 1-D array, got {}-D",
                context(),
                view.ndim()
            )));
        }
        let view_1d = view
            .into_dimensionality::<ndarray::Ix1>()
            .expect("the view has one dimension");
        if view_1d.len() != expected_len {
            return Err(PyValueError::new_err(format!(
                "{}: expected length {expected_len}, got {}",
                context(),
                view_1d.len()
            )));
        }
        if let (Some(in_slice), Some(out_slice)) = (view_1d.as_slice(), output.as_slice_mut()) {
            out_slice.copy_from_slice(in_slice);
        } else {
            for (out, src) in output.iter_mut().zip(view_1d.iter()) {
                *out = *src;
            }
        }
        return Ok(());
    }

    if let Ok(py_arr) = obj.cast::<numpy::PyArrayDyn<f32>>() {
        let py_arr = addressable_or_copy(py_arr)?;
        let readonly = py_arr
            .try_readonly()
            .map_err(|e| PyValueError::new_err(format!("{}: cannot read array: {e}", context())))?;
        let view = readonly.as_array();
        if view.ndim() != 1 {
            return Err(PyTypeError::new_err(format!(
                "{}: expected 1-D array, got {}-D",
                context(),
                view.ndim()
            )));
        }
        let view_1d = view
            .into_dimensionality::<ndarray::Ix1>()
            .expect("the view has one dimension");
        if view_1d.len() != expected_len {
            return Err(PyValueError::new_err(format!(
                "{}: expected length {expected_len}, got {}",
                context(),
                view_1d.len()
            )));
        }
        for (out, src) in output.iter_mut().zip(view_1d.iter()) {
            *out = *src as f64;
        }
        return Ok(());
    }

    Err(array_type_error(
        &context(),
        "a 1-D array of dtype float32 or float64",
        obj,
    ))
}

/// A `f64` copy of the probability matrix that errors call `name`, in C order,
/// whatever the memory order of `matrix`.
fn proba_in_c_order<P: Copy>(
    name: &str,
    matrix: ndarray::ArrayViewD<'_, P>,
    to_f64: impl Fn(P) -> f64,
) -> PyResult<ndarray::ArcArray2<f64>> {
    let shape = matrix.shape().to_vec();
    let matrix = matrix.into_dimensionality::<ndarray::Ix2>().map_err(|_| {
        PyValueError::new_err(format!(
            "{name} has shape {}, expected {PROBABILITY_AXES}",
            fmt_shape(&shape)
        ))
    })?;
    let mut copy = ndarray::Array2::zeros(matrix.raw_dim());
    copy.zip_mut_with(&matrix, |out, &p| *out = to_f64(p));
    Ok(copy.into_shared())
}

/// The 2D `f64` array of a Python object, in C order. Errors call it `name`.
///
/// Accepts float64 and float32 arrays of any memory order.
pub(crate) fn extract_proba_2d(
    obj: &Bound<'_, PyAny>,
    name: &str,
) -> PyResult<ndarray::ArcArray2<f64>> {
    let cannot_read =
        |error: numpy::BorrowError| PyValueError::new_err(format!("cannot read {name}: {error}"));
    if let Ok(py_arr) = obj.cast::<numpy::PyArrayDyn<f64>>() {
        let py_arr = addressable_or_copy(py_arr)?;
        let readonly = py_arr.try_readonly().map_err(cannot_read)?;
        return proba_in_c_order(name, readonly.as_array(), |p| p);
    }

    if let Ok(py_arr) = obj.cast::<numpy::PyArrayDyn<f32>>() {
        let py_arr = addressable_or_copy(py_arr)?;
        let readonly = py_arr.try_readonly().map_err(cannot_read)?;
        return proba_in_c_order(name, readonly.as_array(), f64::from);
    }

    Err(array_type_error(
        name,
        "a 2-D array of dtype float32 or float64",
        obj,
    ))
}

/// Extract a 1-D numpy array of category codes as a `Vec<u8>`.
///
/// Accepts every integer element type. A `CategoricalDtype` holds at most 256
/// labels: a value outside `[0, 255]` is no code and gives a `ValueError`.
/// `argument` names the parameter in error messages.
pub(crate) fn extract_category_codes(obj: &Bound<'_, PyAny>, argument: &str) -> PyResult<Vec<u8>> {
    if let Ok(arr) = obj.cast::<numpy::PyArray1<u8>>() {
        let readonly = arr
            .try_readonly()
            .map_err(|e| PyValueError::new_err(format!("cannot read {argument} array: {e}")))?;
        return Ok(readonly.as_array().iter().copied().collect());
    }

    macro_rules! try_wider_integer_dtype {
        ($($t:ty),+ $(,)?) => {
            $(
                if let Ok(arr) = obj.cast::<numpy::PyArray1<$t>>() {
                    let arr = addressable_or_copy(arr)?;
                    let readonly = arr.try_readonly().map_err(|e| {
                        PyValueError::new_err(format!("cannot read {argument} array: {e}"))
                    })?;
                    return readonly
                        .as_array()
                        .iter()
                        .map(|&value| {
                            u8::try_from(value).map_err(|_| {
                                PyValueError::new_err(format!(
                                    "{argument} contains {value}, which is not a category code \
                                     (codes must be in [0, 255])"
                                ))
                            })
                        })
                        .collect();
                }
            )+
        };
    }
    try_wider_integer_dtype!(i8, u16, i16, u32, i32, u64, i64);

    let error = array_type_error(argument, "a 1-D array of integer category codes", obj);
    Err(with_labels_hint(error, obj))
}

/// A copy of `array`. For a numpy array without rows, `to_owned` panics in a debug
/// build.
pub(crate) fn owned_copy<T: Clone + Default, D: Dimension>(
    array: ArrayView<'_, T, D>,
) -> Array<T, D> {
    if array.is_empty() {
        return Array::default(array.raw_dim());
    }
    array.to_owned()
}

/// The labels of several targets in `argument`, one column per target.
pub(crate) fn extract_target_codes(
    obj: &Bound<'_, PyAny>,
    argument: &str,
) -> PyResult<TargetCodes> {
    if let Ok(codes) = obj.cast::<numpy::PyArray2<u8>>() {
        return Ok(TargetCodes::Dense(owned_copy(codes.readonly().as_array())));
    }
    if let Ok(labels) = obj.cast::<numpy::PyArray2<f32>>() {
        let labels = addressable_or_copy(labels)?;
        return Ok(TargetCodes::Sparse(owned_copy(
            labels.readonly().as_array(),
        )));
    }
    let expected = "a 2-D array of dtype uint8 or float32";
    Err(array_type_error(argument, expected, obj))
}

/// The `error` of an argument that takes category codes. For `np.float32`
/// labels, which can hold unlabeled samples, it adds how to get the codes.
pub(crate) fn with_labels_hint(error: PyErr, obj: &Bound<'_, PyAny>) -> PyErr {
    if obj.cast::<numpy::PyArray1<f32>>().is_err() {
        return error;
    }
    PyTypeError::new_err(format!(
        "{}. Labels with unlabeled timestamps are float32: \
         select the labeled ones first, as in y[labeled].astype(np.uint8)",
        error.value(obj.py())
    ))
}

/// Convert a Python priority specification to [`PredictionPriority`].
///
/// Accepts:
/// - `"mean_probability"` -> `MeanProbability`
/// - `"max_probability"` -> `MaxProbability`
/// - `"duration"` -> `Duration`
/// - any callable -> `Custom`
///
/// The callable is invoked with six positional arguments: the rows being
/// scored as a `QuantizedIntervalTable`, the container's probability matrix,
/// the rows of that matrix each table row covers, the predicted category code
/// at each of those samples, the slice bounds into the two per-sample arrays,
/// and `"bout"` or `"interval"` naming the pass being scored. It returns
/// one float per table row.
pub(crate) fn extract_prediction_priority(obj: &Bound<'_, PyAny>) -> PyResult<PredictionPriority> {
    let name = obj.cast::<PyString>().ok();
    match name.map(|name| name.to_str()).transpose()? {
        Some("mean_probability") => return Ok(PredictionPriority::MeanProbability),
        Some("max_probability") => return Ok(PredictionPriority::MaxProbability),
        Some("duration") => return Ok(PredictionPriority::Duration),
        _ => {}
    }
    if obj.is_callable() {
        let func: Py<PyAny> = obj.clone().unbind();
        let scorer: PriorityScorer = Box::new(move |input: &PriorityInput<'_, '_>| {
            pyo3::Python::attach(|py| {
                let table = tabular_intervals::python::table::new_quantized_from_integer(
                    py,
                    input.table.clone(),
                )
                .map_err(crate::error::Error::PythonError)?;

                let proba = input.y_proba.to_array();
                let py_proba = numpy::PyArray::from_array(py, &proba);

                let rows = input.segments.num_rows();
                let mut sample_index: Vec<i64> = Vec::new();
                let mut sample_category: Vec<u8> = Vec::new();
                let mut row_offsets: Vec<i64> = Vec::with_capacity(rows + 1);
                row_offsets.push(0);
                for i in 0..rows {
                    for segment in input.segments.row(i) {
                        for k in 0..segment.num_samples {
                            sample_index.push((segment.sample_start + k) as i64);
                            sample_category.push(segment.category_code);
                        }
                    }
                    row_offsets.push(sample_index.len() as i64);
                }

                let level = match input.level {
                    PriorityLevel::Bout => "bout",
                    PriorityLevel::Interval => "interval",
                };

                let result = func
                    .call1(
                        py,
                        (
                            table,
                            py_proba,
                            numpy::PyArray1::from_vec(py, sample_index),
                            numpy::PyArray1::from_vec(py, sample_category),
                            numpy::PyArray1::from_vec(py, row_offsets),
                            level,
                        ),
                    )
                    .map_err(crate::error::Error::PythonError)?;
                let result = result.bind(py);
                result.extract::<Vec<f64>>().map_err(|_| {
                    crate::error::Error::PythonError(array_type_error(
                        "the result of priority",
                        "a 1-D array with one number per row of the table",
                        result,
                    ))
                })
            })
        });
        return Ok(PredictionPriority::Custom(scorer));
    }
    let message = format!(
        "priority must be 'mean_probability', 'max_probability', 'duration' or a function, got {}",
        obj.repr()?
    );
    Err(if name.is_some() {
        PyValueError::new_err(message)
    } else {
        PyTypeError::new_err(message)
    })
}

/// The argument `view` of the `from_view` constructors.
pub(crate) fn unsorted_view(
    view: &Bound<'_, PyTimestampedView>,
) -> PyResult<TimestampedView<MaybeUnsorted>> {
    match view.try_borrow()?.inner_ref() {
        InnerView::Unsorted(view) => Ok(view.clone()),
        _ => Err(PyTypeError::new_err(format!(
            "view must be a TimestampedView, got {}. Pass the view without sorting it by \
             timestamp: the rows of each individual have to be next to each other",
            python_type_name(view)
        ))),
    }
}

/// The type of the ids that the caller passes in `argument`.
///
/// Accepts the type `int`, `IntDType` (the class or an instance), a
/// `CategoricalDType`, the strings `"int"` and `"i64"`, and a list of labels.
pub(crate) fn extract_dtype(obj: &Bound<'_, PyAny>, argument: &str) -> PyResult<DiscreteDType> {
    let py = obj.py();
    let is_int = obj.is(&py.import("builtins")?.getattr("int")?)
        || obj.is(py.get_type::<PyIntDType>())
        || obj.is_instance_of::<PyIntDType>();
    if is_int {
        return Ok(DiscreteDType::I64);
    }

    let refused = |new_err: fn(String) -> PyErr| match obj.repr() {
        Ok(value) => new_err(format!(
            "{argument} must be int, an IntDType or a CategoricalDType, got {value}"
        )),
        Err(repr_error) => repr_error,
    };
    if let Ok(name) = obj.cast::<PyString>() {
        return match name.to_str()? {
            "int" | "i64" => Ok(DiscreteDType::I64),
            _ => Err(refused(PyValueError::new_err)),
        };
    }

    let labels: Vec<String> = if obj.is_instance_of::<PyCategoricalDType>() {
        obj.getattr("categories")?.extract()?
    } else {
        obj.extract().map_err(|_| refused(PyTypeError::new_err))?
    };
    if labels.is_empty() {
        return Err(PyValueError::new_err(format!("{argument} has no labels")));
    }
    Ok(DiscreteDType::Categorical(Arc::new(CategoricalDtype::new(
        labels,
    )?)))
}

/// Trajectories by id from a Python dict of `QuantizedTrajectoryView`. Errors call the
/// dict `name`.
pub(crate) fn extract_trajectory_map(
    dict: &Bound<'_, PyDict>,
    name: &str,
    dtype: &DiscreteDType,
) -> PyResult<BTreeMap<Id, trajectory::TrajectoryView<trajectory::Quantized>>> {
    let mut result = BTreeMap::new();
    for (key, value) in dict.iter() {
        let id = id_from_python(&key, dtype, "trajectories", "actor")?;
        let entry = format!("{name}[{}]", key.repr()?);
        result.insert(id, extract_quantized_trajectory(&value, &entry)?);
    }
    Ok(result)
}

/// Trajectories by group and actor from a Python dict of dicts.
pub(crate) fn extract_nested_trajectory_map(
    dict: &Bound<'_, PyDict>,
    group_dtype: &DiscreteDType,
    actor_dtype: &DiscreteDType,
) -> PyResult<BTreeMap<Id, BTreeMap<Id, trajectory::TrajectoryView<trajectory::Quantized>>>> {
    let mut result = BTreeMap::new();
    for (key, value) in dict.iter() {
        let group = id_from_python(&key, group_dtype, "trajectories", "group")?;
        let entry = format!("trajectories[{}]", key.repr()?);
        let individuals = value.cast::<PyDict>().map_err(|_| {
            PyTypeError::new_err(format!(
                "{entry} must be a dict with one trajectory per individual, got {}",
                python_type_name(&value)
            ))
        })?;
        result.insert(
            group,
            extract_trajectory_map(individuals, &entry, actor_dtype)?,
        );
    }
    Ok(result)
}

/// Extract a `BTreeSet<Id>` from a Python iterable using the given dtype.
///
/// Reads each item as a [`subject_key`], which accepts a bare actor id or a
/// [`selection_scope::Actor`]. A group-level selection has no group of its own,
/// so every group-qualified spelling is refused.
///
/// [`selection_scope::Actor`]: super::scoping::selection_scope::PyActor
pub(crate) fn extract_id_set(
    obj: &Bound<'_, PyAny>,
    dtype: &DiscreteDType,
) -> PyResult<BTreeSet<Id>> {
    let ctx = KeyContext {
        scope: "Group.with_selection",
        role: "actor",
        group_dtype: None,
    };
    let mut result = BTreeSet::new();
    for item in selected_actors(obj)? {
        let key = subject_key(&item, dtype, &ctx).map_err(|e| as_unknown_id(e, item.py()))?;
        result.insert(key.subject);
    }
    Ok(result)
}

/// Names an element in error messages.
pub(crate) trait LazyElementKey: Send + Sync {
    fn format_element(&self, elem_idx: usize) -> String;
}

/// The one element of an `Individual` or `Dyad`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SingleElementKey;

impl LazyElementKey for SingleElementKey {
    fn format_element(&self, _elem_idx: usize) -> String {
        "element".to_string()
    }
}

/// The elements of a `Group` or `Dataset`.
impl LazyElementKey for IdentityColumns {
    fn format_element(&self, elem_idx: usize) -> String {
        let columns = self.col_names.iter().zip(&self.col_dtypes);
        let schema = columns.fold(Schema::new(), |schema, (name, dtype)| {
            schema
                .column(name.as_str(), as_dtype(dtype), ColumnShape::Scalar)
                .expect("the identity columns have different names")
        });
        let element = schema.describe_group(&self.col_names, &self.lookups[elem_idx]);
        format!("element ({element})")
    }
}

/// The callable for each category: one for all, or one entry per category code
/// with `None` for a column that stays as it is.
#[derive(Debug)]
pub(crate) enum SmoothingDispatcher<'py> {
    Uniform {
        callable: Bound<'py, PyAny>,
        category_config: Arc<crate::category_config::CategoryConfig>,
    },
    PerCategory {
        callables: Vec<Option<Bound<'py, PyAny>>>,
        category_config: Arc<crate::category_config::CategoryConfig>,
    },
}

impl<'py> SmoothingDispatcher<'py> {
    /// The callable for category code `j`, `None` if its column stays as it is.
    pub(crate) fn callable_for(&self, j: usize) -> Option<&Bound<'py, PyAny>> {
        match self {
            SmoothingDispatcher::Uniform { callable, .. } => Some(callable),
            SmoothingDispatcher::PerCategory { callables, .. } => {
                callables.get(j).and_then(|opt| opt.as_ref())
            }
        }
    }

    /// The name of category code `j` for error messages.
    pub(crate) fn category_name(&self, j: usize) -> String {
        let cfg = match self {
            SmoothingDispatcher::Uniform {
                category_config, ..
            } => category_config,
            SmoothingDispatcher::PerCategory {
                category_config, ..
            } => category_config,
        };
        cfg.decode(j as u8)
            .map(|s| s.to_string())
            .unwrap_or_else(|_| format!("category {j}"))
    }
}

/// Convert a Python `smoothing_function` to a [`SmoothingDispatcher`].
///
/// A mapping that is also callable counts as a callable. Unknown names in a
/// mapping are a `KeyError`, anything of the wrong type a `TypeError`.
pub(crate) fn build_smoothing_dispatcher<'py>(
    smoothing_function: &Bound<'py, PyAny>,
    category_config: &crate::category_config::CategoryConfig,
) -> PyResult<SmoothingDispatcher<'py>> {
    use pyo3::exceptions::PyKeyError;
    use pyo3::types::{PyMapping, PyString};

    let cfg_arc = Arc::new(category_config.clone());

    if smoothing_function.is_callable() {
        return Ok(SmoothingDispatcher::Uniform {
            callable: smoothing_function.clone(),
            category_config: cfg_arc,
        });
    }

    if let Ok(mapping) = smoothing_function.cast::<PyMapping>() {
        let n = category_config.dtype().len();
        let mut table: Vec<Option<Bound<'py, PyAny>>> = (0..n).map(|_| None).collect();

        let keys = mapping.keys().map_err(|e| {
            PyTypeError::new_err(format!("smoothing_function mapping keys() failed: {e}"))
        })?;

        let mut unknown_keys: Vec<String> = Vec::new();
        let mut non_callable_keys: Vec<String> = Vec::new();

        for key in keys.iter() {
            let key_str: String = match key.cast::<PyString>() {
                Ok(s) => s.extract()?,
                Err(_) => {
                    return Err(PyTypeError::new_err(format!(
                        "smoothing_function mapping key must be str, got {}",
                        python_type_name(&key),
                    )));
                }
            };

            let code = match category_config.encode(&key_str) {
                Ok(c) => c,
                Err(_) => {
                    unknown_keys.push(key_str);
                    continue;
                }
            };

            let value = mapping.get_item(&key).map_err(|e| {
                PyTypeError::new_err(format!("smoothing_function mapping get_item failed: {e}"))
            })?;
            if !value.is_callable() {
                non_callable_keys.push(key_str);
                continue;
            }
            table[code as usize] = Some(value);
        }

        if !unknown_keys.is_empty() {
            let valid: Vec<String> = (0..n)
                .map(|i| {
                    category_config
                        .decode(i as u8)
                        .map(|s| s.to_string())
                        .unwrap_or_default()
                })
                .collect();
            return Err(PyKeyError::new_err(format!(
                "unknown category names in smoothing_function mapping: {unknown_keys:?}; valid: {valid:?}"
            )));
        }

        if !non_callable_keys.is_empty() {
            return Err(PyTypeError::new_err(format!(
                "smoothing_function mapping values must be callable; non-callable keys: {non_callable_keys:?}"
            )));
        }

        return Ok(SmoothingDispatcher::PerCategory {
            callables: table,
            category_config: cfg_arc,
        });
    }

    Err(PyTypeError::new_err(format!(
        "smoothing_function must be a callable or Mapping[str, Callable], got {}",
        python_type_name(smoothing_function),
    )))
}

/// The closure that smooths one category of one element with the callable of
/// `dispatcher`.
///
/// The callable gets a slice of `py_y_proba_2d`, the probabilities of the whole
/// container. `row_offsets` holds the first row of each element in it.
pub(crate) fn apply_smoothing_dispatcher<'py>(
    py: Python<'py>,
    dispatcher: SmoothingDispatcher<'py>,
    py_y_proba_2d: Bound<'py, PyAny>,
    row_offsets: Vec<usize>,
    lazy_keys: Box<dyn LazyElementKey + 'py>,
) -> impl FnMut(
    usize,
    usize,
    ndarray::ArrayView1<'_, f64>,
    ndarray::ArrayViewMut1<'_, f64>,
) -> crate::error::Result<()>
+ 'py {
    move |elem_idx, cat_idx, input, mut output| {
        let callable = match dispatcher.callable_for(cat_idx) {
            Some(c) => c,
            None => {
                output.assign(&input);
                return Ok(());
            }
        };

        let n = input.len();
        if n == 0 {
            return Ok(());
        }

        let row_start = *row_offsets.get(elem_idx).ok_or_else(|| {
            crate::error::Error::PythonError(pyo3::exceptions::PyRuntimeError::new_err(format!(
                "smooth_with: element index {elem_idx} out of range (row_offsets.len() = {})",
                row_offsets.len()
            )))
        })?;
        let row_end = row_start + n;

        let py_slice = py_y_proba_2d
            .get_item((
                pyo3::types::PySlice::new(py, row_start as isize, row_end as isize, 1),
                cat_idx,
            ))
            .map_err(crate::error::Error::PythonError)?;

        let result_obj = callable
            .call1((py_slice,))
            .map_err(crate::error::Error::PythonError)?;

        let context = || {
            format!(
                "smooth_with result for {} category '{}'",
                lazy_keys.format_element(elem_idx),
                dispatcher.category_name(cat_idx),
            )
        };
        extract_f64_into_1d(&result_obj, &mut output, context)
            .map_err(crate::error::Error::PythonError)?;

        Ok(())
    }
}

/// The closure of [`apply_smoothing_dispatcher`] for the elements of a `Group` or
/// `Dataset`.
#[allow(clippy::type_complexity)]
pub(crate) fn smooth_each_element<'py>(
    py: Python<'py>,
    container: &(impl Container + HasMetadataExt),
    dispatcher: SmoothingDispatcher<'py>,
) -> PyResult<
    impl FnMut(
        usize,
        usize,
        ndarray::ArrayView1<'_, f64>,
        ndarray::ArrayViewMut1<'_, f64>,
    ) -> crate::error::Result<()>
    + 'py,
> {
    let y_proba = columnar_store::python::convert::column_slice_to_numpy(
        py,
        container.metadata(),
        &ColumnKey::new("y_proba"),
    )?;
    Ok(apply_smoothing_dispatcher(
        py,
        dispatcher,
        y_proba,
        cumulative_offsets(&container.element_sizes()),
        Box::new(IdentityColumns::of(container)),
    ))
}

#[cfg(test)]
mod extract_proba_2d_tests {
    use super::extract_proba_2d;
    use crate::python::testing::init_python;
    use numpy::{PyArray1, PyArray2};
    use pyo3::IntoPyObjectExt;
    use pyo3::prelude::*;

    #[test]
    fn f32_input_is_accepted_and_cast_to_f64() {
        init_python();
        Python::attach(|py| {
            let arr =
                PyArray2::from_vec2(py, &[vec![0.5_f32, 0.25_f32], vec![0.125_f32, 0.0625_f32]])
                    .unwrap();
            let bound: Bound<'_, PyAny> = arr.into_any();
            let result = extract_proba_2d(&bound, "y_proba").expect("f32 input should be accepted");
            assert_eq!(result.shape(), &[2, 2]);
            assert_eq!(result[[0, 0]], 0.5);
            assert_eq!(result[[0, 1]], 0.25);
            assert_eq!(result[[1, 0]], 0.125);
            assert_eq!(result[[1, 1]], 0.0625);
        });
    }

    #[test]
    fn f64_input_is_accepted() {
        init_python();
        Python::attach(|py| {
            let arr = PyArray2::from_vec2(py, &[vec![1.0_f64, 2.0], vec![3.0, 4.0]]).unwrap();
            let bound: Bound<'_, PyAny> = arr.into_any();
            let result = extract_proba_2d(&bound, "y_proba").expect("f64 input should be accepted");
            assert_eq!(result.shape(), &[2, 2]);
            assert_eq!(result[[0, 0]], 1.0);
            assert_eq!(result[[1, 1]], 4.0);
        });
    }

    #[test]
    fn integer_input_returns_type_error() {
        init_python();
        Python::attach(|py| {
            let arr = numpy::PyArray2::<i32>::zeros(py, [2, 2], false);
            let bound: Bound<'_, PyAny> = arr.into_any();
            let err =
                extract_proba_2d(&bound, "y_proba").expect_err("i32 input should be rejected");
            assert!(err.is_instance_of::<pyo3::exceptions::PyTypeError>(py));
        });
    }

    #[test]
    fn one_d_input_returns_value_error() {
        init_python();
        Python::attach(|py| {
            let arr = PyArray1::from_slice(py, &[1.0_f64, 2.0, 3.0]);
            let bound: Bound<'_, PyAny> = arr.into_any();
            let err = extract_proba_2d(&bound, "y_proba").expect_err("1D should be rejected");
            assert!(err.is_instance_of::<pyo3::exceptions::PyValueError>(py));
            assert!(
                err.to_string()
                    .contains("y_proba has shape (3,), expected ")
            );
        });
    }

    #[test]
    fn non_array_input_returns_type_error() {
        init_python();
        Python::attach(|py| {
            let val = 42_i64.into_bound_py_any(py).unwrap();
            let err = extract_proba_2d(&val, "y_proba").expect_err("non-array should be rejected");
            assert!(err.is_instance_of::<pyo3::exceptions::PyTypeError>(py));
        });
    }

    #[test]
    fn empty_array_succeeds() {
        init_python();
        Python::attach(|py| {
            let arr = numpy::PyArray2::<f64>::zeros(py, [0, 5], false);
            let bound: Bound<'_, PyAny> = arr.into_any();
            let result = extract_proba_2d(&bound, "y_proba").expect("empty array should succeed");
            assert_eq!(result.shape(), &[0, 5]);
        });
    }
}

#[cfg(test)]
mod extract_category_codes_tests {
    use super::extract_category_codes;
    use crate::python::testing::init_python;
    use numpy::PyArray1;
    use pyo3::IntoPyObjectExt;
    use pyo3::prelude::*;

    #[test]
    fn u8_input_passes_through() {
        init_python();
        Python::attach(|py| {
            let arr = PyArray1::from_slice(py, &[0_u8, 1, 2]);
            let codes = extract_category_codes(&arr.into_any(), "y").expect("u8 accepted");
            assert_eq!(codes, vec![0, 1, 2]);
        });
    }

    #[test]
    fn i64_input_is_narrowed() {
        init_python();
        Python::attach(|py| {
            let arr = PyArray1::from_slice(py, &[0_i64, 1, 2]);
            let codes = extract_category_codes(&arr.into_any(), "y").expect("i64 accepted");
            assert_eq!(codes, vec![0, 1, 2]);
        });
    }

    #[test]
    fn every_integer_element_type_is_accepted() {
        init_python();
        Python::attach(|py| {
            macro_rules! assert_accepted {
                ($($t:ty),+ $(,)?) => {
                    $(
                        let arr = PyArray1::from_slice(py, &[0 as $t, 1, 2]);
                        let codes = extract_category_codes(&arr.into_any(), "y")
                            .unwrap_or_else(|e| panic!("{} rejected: {e}", stringify!($t)));
                        assert_eq!(codes, vec![0, 1, 2], "{}", stringify!($t));
                    )+
                };
            }
            assert_accepted!(u8, i8, u16, i16, u32, i32, u64, i64);
        });
    }

    #[test]
    fn value_above_the_code_range_is_a_value_error() {
        init_python();
        Python::attach(|py| {
            let arr = PyArray1::from_slice(py, &[0_i64, 300]);
            let err = extract_category_codes(&arr.into_any(), "y").expect_err("300 rejected");
            assert!(err.is_instance_of::<pyo3::exceptions::PyValueError>(py));
            assert!(err.to_string().contains("300"), "{err}");
        });
    }

    #[test]
    fn negative_value_is_a_value_error() {
        init_python();
        Python::attach(|py| {
            let arr = PyArray1::from_slice(py, &[0_i32, -1]);
            let err = extract_category_codes(&arr.into_any(), "y").expect_err("-1 rejected");
            assert!(err.is_instance_of::<pyo3::exceptions::PyValueError>(py));
            assert!(err.to_string().contains("-1"), "{err}");
        });
    }

    #[test]
    fn float_input_is_a_type_error_naming_the_element_type() {
        init_python();
        Python::attach(|py| {
            let arr = PyArray1::from_slice(py, &[0.0_f64, 1.0]);
            let err = extract_category_codes(&arr.into_any(), "y").expect_err("f64 rejected");
            assert!(err.is_instance_of::<pyo3::exceptions::PyTypeError>(py));
            let msg = err.to_string();
            assert!(msg.contains("float64"), "{msg}");
            assert!(msg.contains('y'), "{msg}");
        });
    }

    #[test]
    fn two_d_input_is_a_type_error_naming_the_dimensionality() {
        init_python();
        Python::attach(|py| {
            let arr = numpy::PyArray2::<u8>::zeros(py, [2_usize, 3], false);
            let err = extract_category_codes(&arr.into_any(), "y").expect_err("2-D rejected");
            assert!(err.is_instance_of::<pyo3::exceptions::PyTypeError>(py));
            assert!(err.to_string().contains("2-D"), "{err}");
        });
    }

    #[test]
    fn non_array_input_is_a_type_error() {
        init_python();
        Python::attach(|py| {
            let val = vec![0_i64, 1].into_bound_py_any(py).unwrap();
            let err = extract_category_codes(&val, "y").expect_err("list rejected");
            assert!(err.is_instance_of::<pyo3::exceptions::PyTypeError>(py));
            assert!(err.to_string().contains("list"), "{err}");
        });
    }
}

#[cfg(test)]
mod extract_f64_into_1d_tests {
    use super::extract_f64_into_1d;
    use crate::python::testing::init_python;
    use ndarray::Array1;
    use numpy::PyArray1;
    use pyo3::prelude::*;

    #[test]
    fn f64_contiguous_fast_path() {
        init_python();
        Python::attach(|py| {
            let arr = PyArray1::from_slice(py, &[1.0_f64, 2.0, 3.0, 4.0]);
            let bound: Bound<'_, PyAny> = arr.into_any();
            let mut output = Array1::<f64>::zeros(4);
            extract_f64_into_1d(&bound, &mut output.view_mut(), || "test".into())
                .expect("f64 contiguous should succeed");
            assert_eq!(output.as_slice().unwrap(), &[1.0, 2.0, 3.0, 4.0]);
        });
    }

    #[test]
    fn f32_contiguous_cast_path() {
        init_python();
        Python::attach(|py| {
            let arr = PyArray1::from_slice(py, &[1.5_f32, 2.25, 3.125, 4.0625]);
            let bound: Bound<'_, PyAny> = arr.into_any();
            let mut output = Array1::<f64>::zeros(4);
            extract_f64_into_1d(&bound, &mut output.view_mut(), || "test".into())
                .expect("f32 contiguous should succeed");
            assert_eq!(output.as_slice().unwrap(), &[1.5, 2.25, 3.125, 4.0625]);
        });
    }

    #[test]
    fn f64_non_contiguous_via_column_slice_fallback_path() {
        init_python();
        Python::attach(|py| {
            let arr = numpy::PyArray2::<f64>::from_vec2(
                py,
                &[
                    vec![0.0_f64, 1.0],
                    vec![2.0, 3.0],
                    vec![4.0, 5.0],
                    vec![6.0, 7.0],
                ],
            )
            .unwrap();
            let s2 = pyo3::types::PySlice::full(py);
            let idx0 = 0_i64.into_pyobject(py).unwrap();
            let key = pyo3::types::PyTuple::new(py, [s2.as_any(), idx0.as_any()]).unwrap();
            let col0 = arr.as_any().get_item(key).unwrap();
            let mut output = Array1::<f64>::zeros(4);
            extract_f64_into_1d(&col0, &mut output.view_mut(), || "test".into())
                .expect("non-contiguous fallback should succeed");
            assert_eq!(output.as_slice().unwrap(), &[0.0, 2.0, 4.0, 6.0]);
        });
    }

    #[test]
    fn wrong_length_returns_value_error() {
        init_python();
        Python::attach(|py| {
            let arr = PyArray1::from_slice(py, &[1.0_f64, 2.0, 3.0]);
            let bound: Bound<'_, PyAny> = arr.into_any();
            let mut output = Array1::<f64>::zeros(5);
            let err = extract_f64_into_1d(&bound, &mut output.view_mut(), || "ctx".into())
                .expect_err("wrong length should fail");
            assert!(err.is_instance_of::<pyo3::exceptions::PyValueError>(py));
            let msg = err.to_string();
            assert!(msg.contains("ctx"));
            assert!(msg.contains("expected length 5"));
            assert!(msg.contains("got 3"));
        });
    }

    #[test]
    fn integer_dtype_returns_type_error() {
        init_python();
        Python::attach(|py| {
            let arr = numpy::PyArray1::<i32>::zeros(py, [4_usize], false);
            let bound: Bound<'_, PyAny> = arr.into_any();
            let mut output = Array1::<f64>::zeros(4);
            let err = extract_f64_into_1d(&bound, &mut output.view_mut(), || "ctx".into())
                .expect_err("i32 should be rejected");
            assert!(err.is_instance_of::<pyo3::exceptions::PyTypeError>(py));
        });
    }

    #[test]
    fn two_d_input_returns_type_error() {
        init_python();
        Python::attach(|py| {
            let arr = numpy::PyArray2::<f64>::zeros(py, [2_usize, 3], false);
            let bound: Bound<'_, PyAny> = arr.into_any();
            let mut output = Array1::<f64>::zeros(6);
            let err = extract_f64_into_1d(&bound, &mut output.view_mut(), || "ctx".into())
                .expect_err("2D should be rejected");
            assert!(err.is_instance_of::<pyo3::exceptions::PyTypeError>(py));
        });
    }

    #[test]
    fn empty_input_empty_output_succeeds() {
        init_python();
        Python::attach(|py| {
            let arr = numpy::PyArray1::<f64>::zeros(py, [0_usize], false);
            let bound: Bound<'_, PyAny> = arr.into_any();
            let mut output = Array1::<f64>::zeros(0);
            extract_f64_into_1d(&bound, &mut output.view_mut(), || "ctx".into())
                .expect("empty/empty should succeed");
        });
    }

    #[test]
    fn output_unchanged_on_error() {
        init_python();
        Python::attach(|py| {
            let arr = PyArray1::from_slice(py, &[1.0_f64, 2.0]);
            let bound: Bound<'_, PyAny> = arr.into_any();
            let mut output = Array1::<f64>::from_vec(vec![999.0; 5]);
            let _ = extract_f64_into_1d(&bound, &mut output.view_mut(), || "ctx".into());
            assert_eq!(output.as_slice().unwrap(), &[999.0; 5]);
        });
    }
}

#[cfg(test)]
mod lazy_element_key_tests {
    use super::{LazyElementKey, SingleElementKey};

    #[test]
    fn single_element_key_ignores_index() {
        let key = SingleElementKey;
        assert_eq!(key.format_element(0), "element");
        assert_eq!(key.format_element(42), "element");
    }
}

#[cfg(test)]
mod smoothing_dispatcher_tests {
    use super::{SmoothingDispatcher, build_smoothing_dispatcher};
    use crate::category_config::CategoryConfig;
    use crate::python::testing::init_python;
    use pyo3::IntoPyObjectExt;
    use pyo3::prelude::*;
    use pyo3::types::PyDict;

    fn make_cat_config(names: &[&str]) -> CategoryConfig {
        let categories: Vec<String> = names.iter().map(|s| s.to_string()).collect();
        CategoryConfig::new(categories, names[0]).expect("valid")
    }

    fn run_py_expr<'py>(py: Python<'py>, code: &std::ffi::CStr) -> Bound<'py, PyAny> {
        let globals = PyDict::new(py);
        py.eval(code, Some(&globals), Some(&globals)).unwrap()
    }

    #[test]
    fn callable_input_yields_uniform_variant() {
        init_python();
        Python::attach(|py| {
            let cfg = make_cat_config(&["a", "b", "c"]);
            let lambda = run_py_expr(py, c"lambda x: x");
            let dispatcher = build_smoothing_dispatcher(&lambda, &cfg).expect("ok");
            assert!(matches!(dispatcher, SmoothingDispatcher::Uniform { .. }));
            assert!(dispatcher.callable_for(0).is_some());
            assert!(dispatcher.callable_for(2).is_some());
        });
    }

    #[test]
    fn full_mapping_yields_per_category_with_all_some() {
        init_python();
        Python::attach(|py| {
            let cfg = make_cat_config(&["a", "b", "c"]);
            let mapping = PyDict::new(py);
            let lambda = run_py_expr(py, c"lambda x: x");
            mapping.set_item("a", &lambda).unwrap();
            mapping.set_item("b", &lambda).unwrap();
            mapping.set_item("c", &lambda).unwrap();
            let dispatcher = build_smoothing_dispatcher(mapping.as_any(), &cfg).expect("ok");
            assert!(matches!(
                dispatcher,
                SmoothingDispatcher::PerCategory { .. }
            ));
            assert!(dispatcher.callable_for(0).is_some());
            assert!(dispatcher.callable_for(1).is_some());
            assert!(dispatcher.callable_for(2).is_some());
        });
    }

    #[test]
    fn partial_mapping_passes_through_missing_categories() {
        init_python();
        Python::attach(|py| {
            let cfg = make_cat_config(&["a", "b", "c"]);
            let mapping = PyDict::new(py);
            let lambda = run_py_expr(py, c"lambda x: x");
            mapping.set_item("b", &lambda).unwrap();
            let dispatcher = build_smoothing_dispatcher(mapping.as_any(), &cfg).expect("ok");
            let b_code = cfg.encode("b").unwrap() as usize;
            assert!(
                dispatcher
                    .callable_for(cfg.encode("a").unwrap() as usize)
                    .is_none()
            );
            assert!(dispatcher.callable_for(b_code).is_some());
            assert!(
                dispatcher
                    .callable_for(cfg.encode("c").unwrap() as usize)
                    .is_none()
            );
        });
    }

    #[test]
    fn empty_mapping_yields_all_pass_through() {
        init_python();
        Python::attach(|py| {
            let cfg = make_cat_config(&["a", "b"]);
            let mapping = PyDict::new(py);
            let dispatcher = build_smoothing_dispatcher(mapping.as_any(), &cfg).expect("ok");
            assert!(dispatcher.callable_for(0).is_none());
            assert!(dispatcher.callable_for(1).is_none());
        });
    }

    #[test]
    fn unknown_key_returns_key_error() {
        init_python();
        Python::attach(|py| {
            let cfg = make_cat_config(&["a", "b"]);
            let mapping = PyDict::new(py);
            let lambda = run_py_expr(py, c"lambda x: x");
            mapping.set_item("zzz", &lambda).unwrap();
            let err = build_smoothing_dispatcher(mapping.as_any(), &cfg).unwrap_err();
            assert!(err.is_instance_of::<pyo3::exceptions::PyKeyError>(py));
            assert!(err.to_string().contains("zzz"));
        });
    }

    #[test]
    fn multiple_unknown_keys_all_listed() {
        init_python();
        Python::attach(|py| {
            let cfg = make_cat_config(&["a", "b"]);
            let mapping = PyDict::new(py);
            let lambda = run_py_expr(py, c"lambda x: x");
            mapping.set_item("xxx", &lambda).unwrap();
            mapping.set_item("yyy", &lambda).unwrap();
            let err = build_smoothing_dispatcher(mapping.as_any(), &cfg).unwrap_err();
            let msg = err.to_string();
            assert!(msg.contains("xxx"), "expected xxx in error: {msg}");
            assert!(msg.contains("yyy"), "expected yyy in error: {msg}");
        });
    }

    #[test]
    fn non_callable_value_returns_type_error() {
        init_python();
        Python::attach(|py| {
            let cfg = make_cat_config(&["a"]);
            let mapping = PyDict::new(py);
            mapping.set_item("a", 42_i64).unwrap();
            let err = build_smoothing_dispatcher(mapping.as_any(), &cfg).unwrap_err();
            assert!(err.is_instance_of::<pyo3::exceptions::PyTypeError>(py));
        });
    }

    #[test]
    fn non_string_key_returns_type_error() {
        init_python();
        Python::attach(|py| {
            let cfg = make_cat_config(&["a"]);
            let mapping = PyDict::new(py);
            let lambda = run_py_expr(py, c"lambda x: x");
            mapping.set_item(0_i64, &lambda).unwrap();
            let err = build_smoothing_dispatcher(mapping.as_any(), &cfg).unwrap_err();
            assert!(err.is_instance_of::<pyo3::exceptions::PyTypeError>(py));
        });
    }

    #[test]
    fn non_callable_non_mapping_returns_type_error() {
        init_python();
        Python::attach(|py| {
            let cfg = make_cat_config(&["a"]);
            let val = 42_i64.into_bound_py_any(py).unwrap();
            let err = build_smoothing_dispatcher(&val, &cfg).unwrap_err();
            assert!(err.is_instance_of::<pyo3::exceptions::PyTypeError>(py));
        });
    }

    #[test]
    fn category_name_returns_label_for_index() {
        init_python();
        Python::attach(|py| {
            let cfg = make_cat_config(&["a", "b", "c"]);
            let lambda = run_py_expr(py, c"lambda x: x");
            let dispatcher = build_smoothing_dispatcher(&lambda, &cfg).expect("ok");
            assert_eq!(
                dispatcher.category_name(cfg.encode("a").unwrap() as usize),
                "a"
            );
            assert_eq!(
                dispatcher.category_name(cfg.encode("b").unwrap() as usize),
                "b"
            );
            assert_eq!(
                dispatcher.category_name(cfg.encode("c").unwrap() as usize),
                "c"
            );
        });
    }
}

#[cfg(test)]
mod apply_smoothing_dispatcher_tests {
    use super::*;
    use crate::category_config::CategoryConfig;
    use crate::python::testing::init_python;
    use ndarray::Array1;
    use numpy::PyArray2;

    #[test]
    fn closure_invokes_user_callable_and_writes_output() {
        use pyo3::types::PyDict;
        init_python();
        Python::attach(|py| {
            let cfg = CategoryConfig::new(vec!["bg".into(), "a".into(), "b".into()], "bg").unwrap();
            let globals = PyDict::new(py);
            let lambda = py
                .eval(c"lambda x: x * 2.0", Some(&globals), Some(&globals))
                .unwrap();
            let mapping = PyDict::new(py);
            mapping.set_item("a", &lambda).unwrap();
            mapping.set_item("b", &lambda).unwrap();
            let dispatcher = build_smoothing_dispatcher(mapping.as_any(), &cfg).unwrap();

            let arr = PyArray2::from_vec2(
                py,
                &[
                    vec![0.1, 0.4, 0.5],
                    vec![0.2, 0.3, 0.5],
                    vec![0.3, 0.2, 0.5],
                    vec![0.4, 0.1, 0.5],
                ],
            )
            .unwrap();
            let py_y_proba_2d: Bound<'_, PyAny> = arr.into_any();

            let row_offsets = vec![0_usize];
            let lazy_keys: Box<dyn LazyElementKey> = Box::new(SingleElementKey);

            let mut closure =
                apply_smoothing_dispatcher(py, dispatcher, py_y_proba_2d, row_offsets, lazy_keys);

            let mut out_bg = Array1::<f64>::zeros(4);
            let mut out_a = Array1::<f64>::zeros(4);
            let mut out_b = Array1::<f64>::zeros(4);
            // The closure reads `input` only for a category without a callable.
            let input_bg = ndarray::arr1(&[0.1_f64, 0.2, 0.3, 0.4]);
            let dummy_input = Array1::<f64>::zeros(4);

            closure(0, 0, input_bg.view(), out_bg.view_mut()).unwrap();
            closure(0, 1, dummy_input.view(), out_a.view_mut()).unwrap();
            closure(0, 2, dummy_input.view(), out_b.view_mut()).unwrap();

            assert_eq!(out_bg.as_slice().unwrap(), &[0.1, 0.2, 0.3, 0.4]);
            assert_eq!(out_a.as_slice().unwrap(), &[0.8, 0.6, 0.4, 0.2]);
            assert_eq!(out_b.as_slice().unwrap(), &[1.0, 1.0, 1.0, 1.0]);
        });
    }
}

#[cfg(test)]
mod ranks_from_python_tests {
    use super::ranks_from_python;
    use crate::python::testing::init_python;
    use pyo3::IntoPyObjectExt;
    use pyo3::prelude::*;
    use pyo3::types::{PyList, PyTuple};

    #[test]
    fn bare_int_yields_single_element_vec() {
        init_python();
        Python::attach(|py| {
            let obj = 4_i32.into_bound_py_any(py).unwrap();
            let v = ranks_from_python("size_per_rank", &obj).unwrap();
            assert_eq!(v, vec![4]);
        });
    }

    #[test]
    fn tuple_of_ints_yields_vec() {
        init_python();
        Python::attach(|py| {
            let tup = PyTuple::new(py, [0_i32, 1, 2]).unwrap();
            let v = ranks_from_python("size_per_rank", tup.as_any()).unwrap();
            assert_eq!(v, vec![0, 1, 2]);
        });
    }

    #[test]
    fn list_of_ints_yields_vec() {
        init_python();
        Python::attach(|py| {
            let list = PyList::new(py, [5_i32, 6]).unwrap();
            let v = ranks_from_python("size_per_rank", list.as_any()).unwrap();
            assert_eq!(v, vec![5, 6]);
        });
    }

    #[test]
    fn string_key_errors() {
        init_python();
        Python::attach(|py| {
            let s = "abc".into_bound_py_any(py).unwrap();
            let err = ranks_from_python("size_per_rank", &s).unwrap_err();
            assert!(err.is_instance_of::<pyo3::exceptions::PyTypeError>(py));
        });
    }

    #[test]
    fn numeric_string_key_also_errors() {
        // Read as a sequence, "123" would give three ranks.
        init_python();
        Python::attach(|py| {
            let s = "123".into_bound_py_any(py).unwrap();
            let err = ranks_from_python("size_per_rank", &s).unwrap_err();
            assert!(err.is_instance_of::<pyo3::exceptions::PyTypeError>(py));
        });
    }

    #[test]
    fn bool_key_errors() {
        init_python();
        Python::attach(|py| {
            let b = true.into_bound_py_any(py).unwrap();
            let err = ranks_from_python("size_per_rank", &b).unwrap_err();
            assert!(err.is_instance_of::<pyo3::exceptions::PyTypeError>(py));
        });
    }

    #[test]
    fn minus_one_is_the_lowest_rank() {
        init_python();
        Python::attach(|py| {
            let ranks = |ranks: [i32; 2]| {
                ranks_from_python("size_per_rank", PyTuple::new(py, ranks)?.as_any())
            };
            assert_eq!(ranks([-1, 2]).unwrap(), vec![-1, 2]);
            assert!(ranks([0, -2]).is_err());
        });
    }
}

#[cfg(test)]
mod filter_scores_by_category_tests {
    use super::*;

    fn names(labels: &[&str]) -> Option<CategoryNames> {
        Some(CategoryNames(
            labels.iter().map(ToString::to_string).collect(),
        ))
    }

    #[test]
    fn filter_scores_by_category_none_returns_all() {
        let cfg = CategoryConfig::new(vec!["bg".into(), "a".into(), "b".into()], "bg").unwrap();
        let out = filter_scores_by_category(&cfg, vec![0.1, 0.2, 0.3], None).unwrap();
        assert_eq!(out, vec![0.1, 0.2, 0.3]);
    }

    #[test]
    fn filter_scores_by_category_some_preserves_order() {
        let cfg = CategoryConfig::new(vec!["bg".into(), "a".into(), "b".into()], "bg").unwrap();
        let out = filter_scores_by_category(&cfg, vec![0.1, 0.2, 0.3], names(&["b", "a"])).unwrap();
        assert_eq!(out, vec![0.3, 0.2]);
    }

    #[test]
    fn filter_scores_by_category_unknown_name_errors() {
        let cfg = CategoryConfig::new(vec!["bg".into(), "a".into()], "bg").unwrap();
        let result = filter_scores_by_category(&cfg, vec![0.1, 0.2], names(&["missing"]));
        assert!(result.is_err());
    }

    #[test]
    fn filter_scores_by_category_empty_list_returns_empty() {
        let cfg = CategoryConfig::new(vec!["bg".into(), "a".into()], "bg").unwrap();
        let out = filter_scores_by_category(&cfg, vec![0.1, 0.2], names(&[])).unwrap();
        assert!(out.is_empty());
    }

    #[test]
    fn filter_scores_by_category_duplicates_preserved() {
        let cfg = CategoryConfig::new(vec!["bg".into(), "a".into()], "bg").unwrap();
        let out = filter_scores_by_category(&cfg, vec![0.1, 0.2], names(&["a", "a"])).unwrap();
        assert_eq!(out, vec![0.2, 0.2]);
    }
}
