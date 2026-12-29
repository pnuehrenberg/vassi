use numpy::PyUntypedArray;
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyMapping, PyTuple};

// The classes keep their keys as Python objects. `KernelExtractor.build` encodes
// them with the id dtypes of the container that they are used with.

/// Refuse a value of a [`PyGroupSource`] that is neither an array nor a scope for the
/// arrays of the group.
fn check_group_value(_key: &Bound<'_, PyAny>, value: &Bound<'_, PyAny>) -> PyResult<()> {
    if value.is_instance_of::<PyGroupSource>() {
        return Err(pyo3::exceptions::PyTypeError::new_err(
            "source_scope.Group nests one level: a value is an array, or a \
             Global, Actor, Recipient or Dyad scope",
        ));
    }
    if !value.is_instance_of::<PyUntypedArray>()
        && !value.is_instance_of::<PyGlobalSource>()
        && !value.is_instance_of::<PyActorSource>()
        && !value.is_instance_of::<PyRecipientSource>()
        && !value.is_instance_of::<PyDyadSource>()
    {
        return Err(pyo3::exceptions::PyTypeError::new_err(
            "source_scope.Group values must be an array, Global, Actor, \
             Recipient, or Dyad",
        ));
    }
    Ok(())
}

//  @pyi-doc:Global:python/vassi/containers/scoping/source_scope/__init__.pyi
/// One array that every actor and recipient reads.
#[pyclass(
    name = "Global",
    module = "vassi.containers.scoping.source_scope",
    frozen,
    generic
)]
#[derive(Debug)]
pub struct PyGlobalSource {
    pub(crate) data: Py<PyAny>,
}

#[pymethods]
impl PyGlobalSource {
    #[new]
    fn new(data: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self {
            data: data.clone().unbind(),
        })
    }

    fn __repr__(&self) -> String {
        "Global(...)".to_owned()
    }
}

//  @pyi-doc:Actor:python/vassi/containers/scoping/source_scope/__init__.pyi
id_keyed_scope!(
    PyActorSource,
    py_name = "Actor",
    module = "vassi.containers.scoping.source_scope",
    doc = "An array for each actor, chosen by the actor id.",
    empty_msg = "source_scope.Actor mapping must not be empty",
    repr_prefix = "Actor",
    repr_noun = "entries",
    generic
);

//  @pyi-doc:Recipient:python/vassi/containers/scoping/source_scope/__init__.pyi
id_keyed_scope!(
    PyRecipientSource,
    py_name = "Recipient",
    module = "vassi.containers.scoping.source_scope",
    doc = "An array for each recipient, chosen by the recipient id.",
    empty_msg = "source_scope.Recipient mapping must not be empty",
    repr_prefix = "Recipient",
    repr_noun = "entries",
    generic
);

//  @pyi-doc:Dyad:python/vassi/containers/scoping/source_scope/__init__.pyi
pair_keyed_scope!(
    PyDyadSource,
    py_name = "Dyad",
    module = "vassi.containers.scoping.source_scope",
    doc = "An array for each ordered pair of an actor and a recipient.",
    key_msg = "source_scope.Dyad keys must be (int|str, int|str) tuples",
    pair_msg = "source_scope.Dyad keys must be 2-tuples",
    empty_msg = "source_scope.Dyad mapping must not be empty",
    repr_prefix = "Dyad",
    generic
);

//  @pyi-doc:Group:python/vassi/containers/scoping/source_scope/__init__.pyi
id_keyed_scope!(
    PyGroupSource,
    py_name = "Group",
    module = "vassi.containers.scoping.source_scope",
    validate = check_group_value,
    doc = "An array or another source scope for each group.",
    empty_msg = "source_scope.Group mapping must not be empty",
    repr_prefix = "Group",
    repr_noun = "groups",
    generic
);
