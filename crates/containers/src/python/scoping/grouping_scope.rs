//! Grouping-scope predicates: the blocks a split keeps together.
//!
//! Keys are stored as raw `Py<PyAny>` values and encoded to [`crate::Id`] at
//! use time, against the consuming dataset's id dtype, the way the
//! source-scope classes are resolved.

use pyo3::prelude::*;
use pyo3::types::{PyAny, PyDict, PyMapping, PyTuple, PyType};

/// Refuse a value that cannot name a block. Blocks are found by equality, and NaN and
/// NaT are not equal to themselves.
fn check_block(key: &Bound<'_, PyAny>, block: &Bound<'_, PyAny>) -> PyResult<()> {
    block.hash()?;
    if equals_itself(block) {
        return Ok(());
    }
    Err(pyo3::exceptions::PyValueError::new_err(format!(
        "mapping has {} as the block of {}. Name the block, or give the key a separate one",
        block.str()?,
        key.repr()?
    )))
}

/// Refuse a value of a [`PyGroupGrouping`] that is neither a block nor a scope for the
/// actors of the group.
fn check_group_value(key: &Bound<'_, PyAny>, value: &Bound<'_, PyAny>) -> PyResult<()> {
    if value.is_instance_of::<PyGroupGrouping>() {
        return Err(pyo3::exceptions::PyTypeError::new_err(
            "grouping_scope.Group nests one level: a value is a block, or an \
             Actor, Recipient or Dyad scope",
        ));
    }
    check_block(key, value)
}

fn equals_itself(value: &Bound<'_, PyAny>) -> bool {
    match value.cast::<PyTuple>() {
        // Python compares the items of a tuple by identity first.
        Ok(items) => items.iter().all(|item| equals_itself(&item)),
        // The comparison fails for `pandas.NA`.
        Err(_) => value.eq(value).unwrap_or(false),
    }
}

//  @pyi-doc:Actor:python/vassi/containers/scoping/grouping_scope/__init__.pyi
//  @pyi-doc:Actor.mapping:python/vassi/containers/scoping/grouping_scope/__init__.pyi
id_keyed_scope!(
    PyActorGrouping,
    py_name = "Actor",
    module = "vassi.containers.scoping.grouping_scope",
    getter = mapping,
    validate = check_block,
    doc = "Blocks of actors, given by the actor id.",
    empty_msg = "grouping_scope.Actor mapping must not be empty",
    repr_prefix = "Actor",
    repr_noun = "entries"
);

//  @pyi-doc:Recipient:python/vassi/containers/scoping/grouping_scope/__init__.pyi
//  @pyi-doc:Recipient.mapping:python/vassi/containers/scoping/grouping_scope/__init__.pyi
id_keyed_scope!(
    PyRecipientGrouping,
    py_name = "Recipient",
    module = "vassi.containers.scoping.grouping_scope",
    getter = mapping,
    validate = check_block,
    doc = "Blocks of actors, given by the ids of their recipients.",
    empty_msg = "grouping_scope.Recipient mapping must not be empty",
    repr_prefix = "Recipient",
    repr_noun = "entries"
);

//  @pyi-doc:Dyad:python/vassi/containers/scoping/grouping_scope/__init__.pyi
//  @pyi-doc:Dyad.mapping:python/vassi/containers/scoping/grouping_scope/__init__.pyi
pair_keyed_scope!(
    PyDyadGrouping,
    py_name = "Dyad",
    module = "vassi.containers.scoping.grouping_scope",
    getter = mapping,
    validate = check_block,
    doc = "Blocks of actors, given by ordered pairs of an actor and a recipient.",
    key_msg = "grouping_scope.Dyad keys must be (int|str, int|str) tuples",
    pair_msg = "grouping_scope.Dyad keys must be 2-tuples",
    empty_msg = "grouping_scope.Dyad mapping must not be empty",
    repr_prefix = "Dyad"
);

//  @pyi-doc:Group:python/vassi/containers/scoping/grouping_scope/__init__.pyi
//  @pyi-doc:Group.mapping:python/vassi/containers/scoping/grouping_scope/__init__.pyi
id_keyed_scope!(
    PyGroupGrouping,
    py_name = "Group",
    module = "vassi.containers.scoping.grouping_scope",
    getter = mapping,
    validate = check_group_value,
    doc = "Blocks of actors, given by the group id.",
    empty_msg = "grouping_scope.Group mapping must not be empty",
    repr_prefix = "Group",
    repr_noun = "groups"
);
