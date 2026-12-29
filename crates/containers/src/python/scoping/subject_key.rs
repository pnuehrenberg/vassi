//! The subject-key grammar the scoping packages share.
//!
//! A subject key names one subject, optionally within one group: a bare id, a
//! `(group, id)` tuple, or a [`selection_scope.SpecificActor`]. A mapping's
//! keys are all bare or all group-qualified, and a qualified mapping
//! normalizes into the per-group form the core types already carry.
//!
//! [`selection_scope.SpecificActor`]: super::selection_scope::PySpecificActor

use std::collections::BTreeMap;

use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use columnar_store::DiscreteDType;

use super::selection_scope::{PyActor, PyGroupSelection, PySpecificActor};
use crate::Id;
use crate::python::conversions::id_from_python;

/// One subject, with the group a qualified key names.
#[derive(Debug)]
pub(crate) struct SubjectKey {
    pub group: Option<Id>,
    pub subject: Id,
    /// The key as the caller wrote it, for the errors that name it.
    pub written: String,
}

/// Where a key is being read, for the errors that name the scope and the
/// subject role, and the dtype a qualified key encodes its group against.
///
/// `group_dtype` is `None` where a key cannot name a group, either because the
/// container is one group or because an enclosing `Group` scope already named it.
pub(crate) struct KeyContext<'a> {
    pub scope: &'a str,
    pub role: &'static str,
    pub group_dtype: Option<&'a DiscreteDType>,
}

/// The scope names the subject-key errors print, for one nesting position.
#[derive(Clone, Copy)]
pub(crate) struct ScopeNames {
    pub actor: &'static str,
    pub recipient: &'static str,
}

/// Encode one subject key against the container's id dtypes.
///
/// Accepts a [`selection_scope.Actor`] or a bare id as the bare spelling, and
/// a [`selection_scope.SpecificActor`] or a `(group, subject)` 2-tuple as the
/// qualified one. A [`selection_scope.Group`] names several subjects and is
/// refused here.
///
/// [`selection_scope.Actor`]: super::selection_scope::PyActor
/// [`selection_scope.SpecificActor`]: super::selection_scope::PySpecificActor
/// [`selection_scope.Group`]: super::selection_scope::PyGroupSelection
pub(crate) fn subject_key(
    obj: &Bound<'_, PyAny>,
    actor_dtype: &DiscreteDType,
    ctx: &KeyContext<'_>,
) -> PyResult<SubjectKey> {
    let written = obj.repr()?.to_string();
    let subject_id = |id| id_from_python(id, actor_dtype, ctx.scope, ctx.role);
    if let Ok(actor) = obj.extract::<PyRef<'_, PyActor>>() {
        let subject = subject_id(actor.value.bind(obj.py()))?;
        return Ok(SubjectKey {
            group: None,
            subject,
            written,
        });
    }
    if let Ok(specific) = obj.extract::<PyRef<'_, PySpecificActor>>() {
        return Ok(SubjectKey {
            group: Some(group_id(specific.group.bind(obj.py()), ctx, &written)?),
            subject: subject_id(specific.actor.bind(obj.py()))?,
            written,
        });
    }
    if obj.is_instance_of::<PyGroupSelection>() {
        // A Group scope spreads the qualified spelling over a mapping, so a
        // reader without a group dimension refuses it like any other.
        qualifying_dtype(ctx, &written)?;
        return Err(PyTypeError::new_err(format!(
            "{} takes one {} key, not a Group scope: {}",
            ctx.scope, ctx.role, written
        )));
    }
    if let Ok(pair) = obj.cast::<PyTuple>() {
        // Any tuple is an attempt at the qualified spelling, so a reader
        // without a group dimension refuses it before its length matters.
        qualifying_dtype(ctx, &written)?;
        if pair.len() != 2 {
            return Err(PyTypeError::new_err(format!(
                "{} takes an id or a pair (group, {}), got {}",
                ctx.scope, ctx.role, written
            )));
        }
        return Ok(SubjectKey {
            group: Some(group_id(&pair.get_item(0)?, ctx, &written)?),
            subject: subject_id(&pair.get_item(1)?)?,
            written,
        });
    }
    Ok(SubjectKey {
        group: None,
        subject: subject_id(obj)?,
        written,
    })
}

/// The dtype the group half of a qualified key encodes against, refusing the
/// qualified spelling where the reader has no group dimension.
fn qualifying_dtype<'a>(ctx: &KeyContext<'a>, written: &str) -> PyResult<&'a DiscreteDType> {
    ctx.group_dtype.ok_or_else(|| {
        PyTypeError::new_err(format!(
            "{} takes {} ids without a group, got {written}. Pass the {} id alone",
            ctx.scope, ctx.role, ctx.role
        ))
    })
}

/// Encode the group half `id` of the qualified key `written`.
fn group_id(id: &Bound<'_, PyAny>, ctx: &KeyContext<'_>, written: &str) -> PyResult<Id> {
    id_from_python(id, qualifying_dtype(ctx, written)?, ctx.scope, "group")
}

/// A subject-keyed mapping in whichever of the two spellings its keys used.
#[derive(Debug)]
pub(crate) enum Keyed<V> {
    Bare(BTreeMap<Id, V>),
    PerGroup(BTreeMap<Id, BTreeMap<Id, V>>),
}

impl<V> Keyed<V> {
    /// The value one subject of one group takes.
    pub(crate) fn get(&self, group: &Id, subject: &Id) -> Option<&V> {
        match self {
            Self::Bare(subjects) => subjects.get(subject),
            Self::PerGroup(groups) => groups.get(group).and_then(|subjects| subjects.get(subject)),
        }
    }
}

/// Collect encoded keys into one mapping, holding every key to one spelling.
pub(crate) fn uniform<V>(
    entries: Vec<(SubjectKey, V)>,
    ctx: &KeyContext<'_>,
) -> PyResult<Keyed<V>> {
    let qualified = entries
        .iter()
        .filter(|(key, _)| key.group.is_some())
        .count();
    let bare = entries.len() - qualified;
    if bare > 0 && qualified > 0 {
        // A tie names a bare key.
        let minority_is_bare = bare <= qualified;
        let odd = entries
            .iter()
            .find(|(key, _)| key.group.is_none() == minority_is_bare)
            .map(|(key, _)| key.written.as_str())
            .expect("a mixed mapping holds a key of each spelling");
        let with_or_without = if minority_is_bare { "without" } else { "with" };
        return Err(PyTypeError::new_err(format!(
            "{} has keys with and without a group, for example {odd} {with_or_without} one. \
             Write every key the same way",
            ctx.scope
        )));
    }
    if qualified == 0 {
        let mut subjects = BTreeMap::new();
        for (key, value) in entries {
            subjects.insert(key.subject, value);
        }
        return Ok(Keyed::Bare(subjects));
    }
    let mut groups: BTreeMap<Id, BTreeMap<Id, V>> = BTreeMap::new();
    for (key, value) in entries {
        let group = key.group.expect("no bare key reaches the per-group form");
        groups.entry(group).or_default().insert(key.subject, value);
    }
    Ok(Keyed::PerGroup(groups))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::python::testing::init_python;
    use columnar_store::CategoricalDtype;
    use pyo3::IntoPyObjectExt;
    use pyo3::exceptions::{PyTypeError, PyValueError};
    use pyo3::types::PyFrozenSet;
    use std::sync::Arc;

    fn categorical(labels: &[&str]) -> DiscreteDType {
        DiscreteDType::Categorical(Arc::new(
            CategoricalDtype::new(labels.iter().map(|s| (*s).to_string()).collect())
                .expect("non-empty categories"),
        ))
    }

    fn dataset_context<'a>(group_dtype: &'a DiscreteDType) -> KeyContext<'a> {
        KeyContext {
            scope: "grouping_scope.Actor",
            role: "actor",
            group_dtype: Some(group_dtype),
        }
    }

    fn groupless_context() -> KeyContext<'static> {
        KeyContext {
            scope: "grouping_scope.Actor",
            role: "actor",
            group_dtype: None,
        }
    }

    #[test]
    fn a_bare_int_names_a_subject_in_no_group() {
        init_python();
        Python::attach(|py| {
            let key = 6_i64.into_bound_py_any(py).unwrap();
            let encoded = subject_key(
                &key,
                &DiscreteDType::I64,
                &dataset_context(&DiscreteDType::I64),
            )
            .expect("a bare int is a subject key");
            assert_eq!(encoded.group, None);
            assert_eq!(encoded.subject, Id::I64(6));
            assert_eq!(encoded.written, "6");
        });
    }

    #[test]
    fn a_bare_label_encodes_against_a_categorical_dtype() {
        init_python();
        Python::attach(|py| {
            let actor_dtype = categorical(&["alice", "bob"]);
            let group_dtype = categorical(&["session_a", "session_b"]);
            let key = "bob".into_bound_py_any(py).unwrap();
            let encoded = subject_key(&key, &actor_dtype, &dataset_context(&group_dtype))
                .expect("a known label is a subject key");
            assert_eq!(encoded.group, None);
            assert_eq!(encoded.subject, Id::Categorical(1));
        });
    }

    #[test]
    fn an_actor_scope_is_the_bare_spelling() {
        init_python();
        Python::attach(|py| {
            let actor = Py::new(
                py,
                PyActor {
                    value: 6_i64.into_py_any(py).unwrap(),
                },
            )
            .unwrap();
            let key = actor.into_bound(py).into_any();
            let encoded = subject_key(
                &key,
                &DiscreteDType::I64,
                &dataset_context(&DiscreteDType::I64),
            )
            .expect("an Actor is a subject key");
            assert_eq!(encoded.group, None);
            assert_eq!(encoded.subject, Id::I64(6));
        });
    }

    #[test]
    fn a_pair_names_a_subject_within_one_group() {
        init_python();
        Python::attach(|py| {
            let key = PyTuple::new(py, [1_i64, 6_i64]).unwrap().into_any();
            let encoded = subject_key(
                &key,
                &DiscreteDType::I64,
                &dataset_context(&DiscreteDType::I64),
            )
            .expect("a (group, actor) pair is a subject key");
            assert_eq!(encoded.group, Some(Id::I64(1)));
            assert_eq!(encoded.subject, Id::I64(6));
            assert_eq!(encoded.written, "(1, 6)");
        });
    }

    #[test]
    fn a_specific_actor_names_a_subject_within_one_group() {
        init_python();
        Python::attach(|py| {
            let actor_dtype = categorical(&["alice", "bob"]);
            let group_dtype = categorical(&["session_a", "session_b"]);
            let specific = Py::new(
                py,
                PySpecificActor {
                    group: "session_b".into_py_any(py).unwrap(),
                    actor: "alice".into_py_any(py).unwrap(),
                },
            )
            .unwrap();
            let key = specific.into_bound(py).into_any();
            let encoded = subject_key(&key, &actor_dtype, &dataset_context(&group_dtype))
                .expect("a SpecificActor is a subject key");
            assert_eq!(encoded.group, Some(Id::Categorical(1)));
            assert_eq!(encoded.subject, Id::Categorical(0));
        });
    }

    #[test]
    fn a_specific_actor_encodes_against_integer_dtypes() {
        init_python();
        Python::attach(|py| {
            let specific = Py::new(
                py,
                PySpecificActor {
                    group: 1_i64.into_py_any(py).unwrap(),
                    actor: 6_i64.into_py_any(py).unwrap(),
                },
            )
            .unwrap();
            let key = specific.into_bound(py).into_any();
            let encoded = subject_key(
                &key,
                &DiscreteDType::I64,
                &dataset_context(&DiscreteDType::I64),
            )
            .expect("a SpecificActor is a subject key");
            assert_eq!(encoded.group, Some(Id::I64(1)));
            assert_eq!(encoded.subject, Id::I64(6));
        });
    }

    #[test]
    fn a_pair_encodes_against_categorical_dtypes() {
        init_python();
        Python::attach(|py| {
            let actor_dtype = categorical(&["alice", "bob"]);
            let group_dtype = categorical(&["session_a", "session_b"]);
            let key = PyTuple::new(py, ["session_b", "alice"]).unwrap().into_any();
            let encoded = subject_key(&key, &actor_dtype, &dataset_context(&group_dtype))
                .expect("a (group, actor) pair is a subject key");
            assert_eq!(encoded.group, Some(Id::Categorical(1)));
            assert_eq!(encoded.subject, Id::Categorical(0));
            assert_eq!(encoded.written, "('session_b', 'alice')");
        });
    }

    #[test]
    fn a_bool_is_not_an_id() {
        init_python();
        Python::attach(|py| {
            let key = true.into_bound_py_any(py).unwrap();
            let err = subject_key(
                &key,
                &DiscreteDType::I64,
                &dataset_context(&DiscreteDType::I64),
            )
            .expect_err("True is not an actor id");
            assert!(err.is_instance_of::<PyTypeError>(py));
            assert!(err.to_string().contains("True is no actor id"), "{err}");
        });
    }

    #[test]
    fn a_group_the_dtype_does_not_hold_is_a_value_error() {
        init_python();
        Python::attach(|py| {
            let actor_dtype = categorical(&["alice", "bob"]);
            let group_dtype = categorical(&["session_a"]);
            let key = PyTuple::new(py, ["session_c", "alice"]).unwrap().into_any();
            let err = subject_key(&key, &actor_dtype, &dataset_context(&group_dtype))
                .expect_err("an unknown group label is refused");
            assert!(err.is_instance_of::<PyValueError>(py));
        });
    }

    #[test]
    fn a_group_of_the_wrong_type_is_a_type_error() {
        init_python();
        Python::attach(|py| {
            let key = PyTuple::new(py, ["a", "6"]).unwrap().into_any();
            let err = subject_key(
                &key,
                &DiscreteDType::I64,
                &dataset_context(&DiscreteDType::I64),
            )
            .expect_err("a str group against an integer dtype is refused");
            assert!(err.is_instance_of::<PyTypeError>(py));
            assert!(err.to_string().contains("'a' is no group id"), "{err}");
        });
    }

    #[test]
    fn a_group_scope_is_not_one_subject_key() {
        init_python();
        Python::attach(|py| {
            let selection = Py::new(
                py,
                PyGroupSelection {
                    mapping: vec![(
                        10_i64.into_py_any(py).unwrap(),
                        PyFrozenSet::new(py, [6_i64]).unwrap().unbind(),
                    )],
                },
            )
            .unwrap();
            let key = selection.into_bound(py).into_any();
            let err = subject_key(
                &key,
                &DiscreteDType::I64,
                &dataset_context(&DiscreteDType::I64),
            )
            .expect_err("a Group scope names several subjects");
            assert!(err.is_instance_of::<PyTypeError>(py));
            assert_eq!(
                err.value(py).to_string(),
                "grouping_scope.Actor takes one actor key, not a Group scope: \
                 Group({...} 1 groups)"
            );
        });
    }

    #[test]
    fn a_qualified_key_needs_a_group_dimension() {
        init_python();
        Python::attach(|py| {
            let key = PyTuple::new(py, [1_i64, 6_i64]).unwrap().into_any();
            let err = subject_key(&key, &DiscreteDType::I64, &groupless_context())
                .expect_err("no group dimension refuses a qualified key");
            assert!(err.is_instance_of::<PyTypeError>(py));
            assert_eq!(
                err.value(py).to_string(),
                "grouping_scope.Actor takes actor ids without a group, got (1, 6). \
                 Pass the actor id alone"
            );
        });
    }

    #[test]
    fn bare_keys_collect_into_one_mapping() {
        init_python();
        Python::attach(|py| {
            let entries = vec![
                (
                    subject_key(
                        &6_i64.into_bound_py_any(py).unwrap(),
                        &DiscreteDType::I64,
                        &dataset_context(&DiscreteDType::I64),
                    )
                    .unwrap(),
                    "left",
                ),
                (
                    subject_key(
                        &7_i64.into_bound_py_any(py).unwrap(),
                        &DiscreteDType::I64,
                        &dataset_context(&DiscreteDType::I64),
                    )
                    .unwrap(),
                    "right",
                ),
            ];
            let keyed = uniform(entries, &dataset_context(&DiscreteDType::I64))
                .expect("bare keys are uniform");
            assert!(matches!(keyed, Keyed::Bare(_)));
            assert_eq!(keyed.get(&Id::I64(0), &Id::I64(6)), Some(&"left"));
            assert_eq!(keyed.get(&Id::I64(9), &Id::I64(7)), Some(&"right"));
        });
    }

    #[test]
    fn qualified_keys_collect_per_group() {
        init_python();
        Python::attach(|py| {
            let context = dataset_context(&DiscreteDType::I64);
            let mut entries = Vec::new();
            for (group, actor, block) in [(0_i64, 6_i64, "left"), (1_i64, 6_i64, "right")] {
                let key = PyTuple::new(py, [group, actor]).unwrap().into_any();
                entries.push((
                    subject_key(&key, &DiscreteDType::I64, &context).unwrap(),
                    block,
                ));
            }
            let keyed = uniform(entries, &context).expect("qualified keys are uniform");
            assert!(matches!(keyed, Keyed::PerGroup(_)));
            assert_eq!(keyed.get(&Id::I64(0), &Id::I64(6)), Some(&"left"));
            assert_eq!(keyed.get(&Id::I64(1), &Id::I64(6)), Some(&"right"));
            assert_eq!(keyed.get(&Id::I64(2), &Id::I64(6)), None);
        });
    }

    #[test]
    fn a_mapping_mixing_the_two_spellings_names_the_odd_key() {
        init_python();
        Python::attach(|py| {
            let context = dataset_context(&DiscreteDType::I64);
            let bare = subject_key(
                &6_i64.into_bound_py_any(py).unwrap(),
                &DiscreteDType::I64,
                &context,
            )
            .unwrap();
            let first = subject_key(
                &PyTuple::new(py, [0_i64, 7_i64]).unwrap().into_any(),
                &DiscreteDType::I64,
                &context,
            )
            .unwrap();
            let second = subject_key(
                &PyTuple::new(py, [1_i64, 7_i64]).unwrap().into_any(),
                &DiscreteDType::I64,
                &context,
            )
            .unwrap();
            let err = uniform(vec![(first, "a"), (bare, "b"), (second, "c")], &context)
                .expect_err("a mixed mapping is refused");
            assert!(err.is_instance_of::<PyTypeError>(py));
            assert_eq!(
                err.value(py).to_string(),
                "grouping_scope.Actor has keys with and without a group, for example 6 without \
                 one. Write every key the same way"
            );
        });
    }

    #[test]
    fn the_minority_spelling_is_the_one_named() {
        init_python();
        Python::attach(|py| {
            let context = dataset_context(&DiscreteDType::I64);
            let qualified = subject_key(
                &PyTuple::new(py, [0_i64, 7_i64]).unwrap().into_any(),
                &DiscreteDType::I64,
                &context,
            )
            .unwrap();
            let mut entries = vec![(qualified, "a")];
            for actor in [6_i64, 8, 9] {
                entries.push((
                    subject_key(
                        &actor.into_bound_py_any(py).unwrap(),
                        &DiscreteDType::I64,
                        &context,
                    )
                    .unwrap(),
                    "b",
                ));
            }
            let err = uniform(entries, &context).expect_err("a mixed mapping is refused");
            assert!(err.to_string().contains("(0, 7) with one"), "{err}");
        });
    }
}
