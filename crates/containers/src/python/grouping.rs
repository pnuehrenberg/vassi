//! Resolve a Python grouping scope into the blocks a split keeps together.
//!
//! A fold assignment moves a whole `(group_id, actor_id)` unit, so a scope
//! keyed on recipients or on ordered pairs is read through the elements a unit
//! contains: every element of a unit must name the same block.

use std::collections::{BTreeMap, BTreeSet};

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyDict};

use columnar_store::DiscreteDType;

use crate::error::{Error, written_id};
use crate::{Id, UnitGrouping};

use super::conversions::id_from_python;
use super::dataset::InnerDataset;
use super::scoping::subject_key::{
    KeyContext, Keyed, ScopeNames, SubjectKey, subject_key, uniform,
};
use super::scoping::{PyActorGrouping, PyDyadGrouping, PyGroupGrouping, PyRecipientGrouping};

/// A block index and the key that named it, as the caller wrote that key.
type Block = (usize, String);

/// One element of the dataset: its group, actor and recipient.
type Element = (Id, Id, Option<Id>);

/// Interns block values by Python equality, keeping one index and one
/// displayed name per distinct value.
struct BlockIndex<'py> {
    index_of: Bound<'py, PyDict>,
    labels: Vec<String>,
}

impl<'py> BlockIndex<'py> {
    fn new(py: Python<'py>) -> Self {
        Self {
            index_of: PyDict::new(py),
            labels: Vec::new(),
        }
    }

    fn intern(&mut self, value: &Bound<'py, PyAny>) -> PyResult<usize> {
        if let Some(existing) = self.index_of.get_item(value)? {
            return existing.extract::<usize>();
        }
        let index = self.labels.len();
        self.index_of.set_item(value, index)?;
        self.labels.push(value.repr()?.to_string());
        Ok(index)
    }
}

/// The subject mapping one scope resolves an element against.
enum Subjects {
    Actor(Keyed<Block>),
    Recipient(Keyed<Block>),
    Dyad(BTreeMap<(Id, Id), Block>),
}

/// What one group's entry of a `Group` scope names.
enum GroupValue {
    /// One block for every element of the group.
    Whole(usize),
    /// A subject mapping read within the group.
    Subjects(Subjects),
}

/// One entry of a `Group` scope, with its key as the caller wrote it.
struct GroupEntry {
    written: String,
    value: GroupValue,
}

/// A grouping scope whose keys are encoded against the dataset's id dtypes.
enum EncodedGrouping {
    Subjects(Subjects),
    Group(BTreeMap<Id, GroupEntry>),
}

const TOP_LEVEL: ScopeNames = ScopeNames {
    actor: "grouping_scope.Actor",
    recipient: "grouping_scope.Recipient",
};

const INSIDE_GROUP: ScopeNames = ScopeNames {
    actor: "grouping_scope.Actor inside Group",
    recipient: "grouping_scope.Recipient inside Group",
};

/// The first key of `mapping` that none of `present` matches, as the caller
/// wrote it.
fn unmatched<K: Ord>(mapping: &BTreeMap<K, Block>, present: &BTreeSet<K>) -> Option<String> {
    mapping
        .iter()
        .find(|(key, _)| !present.contains(key))
        .map(|(_, (_, written))| written.clone())
}

/// The elements one group holds.
fn within_group(elements: &[Element], group: &Id) -> Vec<Element> {
    elements
        .iter()
        .filter(|(element_group, _, _)| element_group == group)
        .cloned()
        .collect()
}

/// The first key of `keyed` that no element matches, `present` naming the
/// identifiers one slice of elements holds.
fn unmatched_keyed(
    keyed: &Keyed<Block>,
    elements: &[Element],
    present: fn(&[Element]) -> BTreeSet<Id>,
) -> Option<String> {
    match keyed {
        Keyed::Bare(subjects) => unmatched(subjects, &present(elements)),
        Keyed::PerGroup(groups) => groups.iter().find_map(|(group, subjects)| {
            unmatched(subjects, &present(&within_group(elements, group)))
        }),
    }
}

/// The actor of every element.
fn actor_set(elements: &[Element]) -> BTreeSet<Id> {
    elements.iter().map(|(_, actor, _)| actor.clone()).collect()
}

/// The recipient of every dyadic element.
fn recipient_set(elements: &[Element]) -> BTreeSet<Id> {
    elements
        .iter()
        .filter_map(|(_, _, recipient)| recipient.clone())
        .collect()
}

impl Subjects {
    fn name(&self) -> &'static str {
        match self {
            Self::Actor(_) => "Actor",
            Self::Recipient(_) => "Recipient",
            Self::Dyad(_) => "Dyad",
        }
    }

    /// Whether this scope reads the recipient side of an element.
    fn reads_recipients(&self) -> bool {
        matches!(self, Self::Recipient(_) | Self::Dyad(_))
    }

    /// What each key names.
    fn role(&self) -> &'static str {
        match self {
            Self::Actor(_) => "actor",
            Self::Recipient(_) => "recipient",
            Self::Dyad(_) => "dyad",
        }
    }

    /// Block of one element, where the mapping names its key.
    fn block_for(&self, group: &Id, actor: &Id, recipient: Option<&Id>) -> Option<usize> {
        match self {
            Self::Actor(keyed) => keyed.get(group, actor).map(|(block, _)| *block),
            Self::Recipient(keyed) => recipient
                .and_then(|id| keyed.get(group, id))
                .map(|(block, _)| *block),
            Self::Dyad(mapping) => recipient
                .and_then(|id| mapping.get(&(actor.clone(), id.clone())))
                .map(|(block, _)| *block),
        }
    }

    /// What the mapping is missing for an element it names no block for,
    /// written the way the caller wrote its keys.
    fn unmapped_subject(
        &self,
        group: &Id,
        actor: &Id,
        recipient: Option<&Id>,
        actor_dtype: &DiscreteDType,
        group_dtype: &DiscreteDType,
    ) -> String {
        let recipient = recipient.map(|id| written_id(id, actor_dtype));
        match self {
            Self::Actor(_) => format!(
                "actor {} of group {}",
                written_id(actor, actor_dtype),
                written_id(group, group_dtype)
            ),
            Self::Recipient(_) => match recipient {
                Some(id) => format!("recipient {id}"),
                None => format!("actor {}", written_id(actor, actor_dtype)),
            },
            Self::Dyad(_) => match recipient {
                Some(id) => format!("dyad ({}, {})", written_id(actor, actor_dtype), id),
                None => format!("actor {}", written_id(actor, actor_dtype)),
            },
        }
    }

    /// The first key none of `elements` matches.
    fn unmatched_key(&self, elements: &[Element]) -> Option<String> {
        match self {
            Self::Actor(keyed) => unmatched_keyed(keyed, elements, actor_set),
            Self::Recipient(keyed) => unmatched_keyed(keyed, elements, recipient_set),
            Self::Dyad(mapping) => unmatched(
                mapping,
                &elements
                    .iter()
                    .filter_map(|(_, actor, recipient)| {
                        recipient.clone().map(|id| (actor.clone(), id))
                    })
                    .collect(),
            ),
        }
    }
}

impl EncodedGrouping {
    fn name(&self) -> &'static str {
        match self {
            Self::Subjects(subjects) => subjects.name(),
            Self::Group(_) => "Group",
        }
    }

    /// Whether this scope reads the recipient side of an element.
    fn reads_recipients(&self) -> bool {
        match self {
            Self::Subjects(subjects) => subjects.reads_recipients(),
            Self::Group(mapping) => mapping.values().any(|entry| match &entry.value {
                GroupValue::Whole(_) => false,
                GroupValue::Subjects(subjects) => subjects.reads_recipients(),
            }),
        }
    }

    /// What each key names that assigns the elements of `group`.
    fn role(&self, group: &Id) -> &'static str {
        self.subjects_for(group).map_or("group", Subjects::role)
    }

    /// The subject mapping that resolves an element of one group.
    fn subjects_for(&self, group: &Id) -> Option<&Subjects> {
        match self {
            Self::Subjects(subjects) => Some(subjects),
            Self::Group(mapping) => match &mapping.get(group)?.value {
                GroupValue::Whole(_) => None,
                GroupValue::Subjects(subjects) => Some(subjects),
            },
        }
    }

    /// Block of one element, where the mapping names its key.
    fn block_for(&self, group: &Id, actor: &Id, recipient: Option<&Id>) -> Option<usize> {
        match self {
            Self::Subjects(subjects) => subjects.block_for(group, actor, recipient),
            Self::Group(mapping) => match &mapping.get(group)?.value {
                GroupValue::Whole(block) => Some(*block),
                GroupValue::Subjects(subjects) => subjects.block_for(group, actor, recipient),
            },
        }
    }

    /// What the mapping is missing for an element it names no block for,
    /// written the way the caller wrote its keys.
    fn unmapped_subject(
        &self,
        group: &Id,
        actor: &Id,
        recipient: Option<&Id>,
        actor_dtype: &DiscreteDType,
        group_dtype: &DiscreteDType,
    ) -> String {
        match self.subjects_for(group) {
            Some(subjects) => {
                subjects.unmapped_subject(group, actor, recipient, actor_dtype, group_dtype)
            }
            None => format!("group {}", written_id(group, group_dtype)),
        }
    }

    /// The first key none of the dataset's elements matches.
    fn unmatched_key(&self, elements: &[Element]) -> Option<String> {
        match self {
            Self::Subjects(subjects) => subjects.unmatched_key(elements),
            Self::Group(mapping) => mapping.iter().find_map(|(group, entry)| {
                let within = within_group(elements, group);
                if within.is_empty() {
                    return Some(entry.written.clone());
                }
                match &entry.value {
                    GroupValue::Whole(_) => None,
                    GroupValue::Subjects(subjects) => subjects
                        .unmatched_key(&within)
                        .map(|key| format!("{key} of group {}", entry.written)),
                }
            }),
        }
    }
}

/// The error of reading `key`. A label that the dtype of the ids does not list is a
/// key that the dataset does not contain.
fn key_error(error: PyErr, key: &Bound<'_, PyAny>, scope: &'static str) -> PyErr {
    if !error.is_instance_of::<PyValueError>(key.py()) {
        return error;
    }
    match key.repr() {
        Ok(key) => {
            let key = key.to_string();
            Error::UnknownGroupingKey { scope, key }.into()
        }
        Err(repr_error) => repr_error,
    }
}

/// Encode one identifier, reporting an unknown one as an unknown grouping key.
fn encode_key(
    key: &Bound<'_, PyAny>,
    dtype: &DiscreteDType,
    scope: &'static str,
    role: &str,
) -> PyResult<Id> {
    let argument = format!("grouping_scope.{scope}");
    id_from_python(key, dtype, &argument, role).map_err(|err| key_error(err, key, scope))
}

/// Encode one subject key, reporting an unknown identifier the same way.
fn encode_subject_key(
    key: &Bound<'_, PyAny>,
    actor_dtype: &DiscreteDType,
    ctx: &KeyContext<'_>,
    scope: &'static str,
) -> PyResult<SubjectKey> {
    subject_key(key, actor_dtype, ctx).map_err(|err| key_error(err, key, scope))
}

/// Encode a subject-keyed mapping, interning its block values.
fn encode_subjects<'py>(
    py: Python<'py>,
    mapping: &[(Py<PyAny>, Py<PyAny>)],
    actor_dtype: &DiscreteDType,
    ctx: &KeyContext<'_>,
    scope: &'static str,
    blocks: &mut BlockIndex<'py>,
) -> PyResult<Keyed<Block>> {
    let mut entries = Vec::with_capacity(mapping.len());
    for (key, value) in mapping {
        let key = key.bind(py);
        let encoded = encode_subject_key(key, actor_dtype, ctx, scope)?;
        let block = blocks.intern(value.bind(py))?;
        let written = encoded.written.clone();
        entries.push((encoded, (block, written)));
    }
    uniform(entries, ctx)
}

/// Encode a mapping keyed by the ordered `(actor, recipient)` pair.
fn encode_dyad<'py>(
    py: Python<'py>,
    mapping: &[(Py<PyAny>, Py<PyAny>, Py<PyAny>)],
    actor_dtype: &DiscreteDType,
    blocks: &mut BlockIndex<'py>,
) -> PyResult<BTreeMap<(Id, Id), Block>> {
    let mut encoded = BTreeMap::new();
    for (actor_key, recipient_key, value) in mapping {
        let actor_key = actor_key.bind(py);
        let recipient_key = recipient_key.bind(py);
        let actor = encode_key(actor_key, actor_dtype, "Dyad", "actor")?;
        let recipient = encode_key(recipient_key, actor_dtype, "Dyad", "recipient")?;
        let block = blocks.intern(value.bind(py))?;
        let written = format!("({}, {})", actor_key.repr()?, recipient_key.repr()?);
        encoded.insert((actor, recipient), (block, written));
    }
    Ok(encoded)
}

/// Encode whichever of the three subject-keyed scopes `value` is, or `None`
/// where it is none of them.
fn encode_subject_scope<'py>(
    py: Python<'py>,
    value: &Bound<'py, PyAny>,
    actor_dtype: &DiscreteDType,
    group_dtype: Option<&DiscreteDType>,
    names: ScopeNames,
    blocks: &mut BlockIndex<'py>,
) -> PyResult<Option<Subjects>> {
    if let Ok(inner) = value.extract::<PyRef<'_, PyActorGrouping>>() {
        let ctx = KeyContext {
            scope: names.actor,
            role: "actor",
            group_dtype,
        };
        let keyed = encode_subjects(py, &inner.mapping, actor_dtype, &ctx, "Actor", blocks)?;
        return Ok(Some(Subjects::Actor(keyed)));
    }
    if let Ok(inner) = value.extract::<PyRef<'_, PyRecipientGrouping>>() {
        let ctx = KeyContext {
            scope: names.recipient,
            role: "recipient",
            group_dtype,
        };
        let keyed = encode_subjects(py, &inner.mapping, actor_dtype, &ctx, "Recipient", blocks)?;
        return Ok(Some(Subjects::Recipient(keyed)));
    }
    if let Ok(inner) = value.extract::<PyRef<'_, PyDyadGrouping>>() {
        let mapping = encode_dyad(py, &inner.mapping, actor_dtype, blocks)?;
        return Ok(Some(Subjects::Dyad(mapping)));
    }
    Ok(None)
}

/// Encode whichever grouping scope `group_by` is.
fn encode_grouping<'py>(
    py: Python<'py>,
    group_by: &Bound<'py, PyAny>,
    actor_dtype: &DiscreteDType,
    group_dtype: &DiscreteDType,
    blocks: &mut BlockIndex<'py>,
) -> PyResult<EncodedGrouping> {
    if let Some(subjects) = encode_subject_scope(
        py,
        group_by,
        actor_dtype,
        Some(group_dtype),
        TOP_LEVEL,
        blocks,
    )? {
        return Ok(EncodedGrouping::Subjects(subjects));
    }
    if let Ok(scope) = group_by.extract::<PyRef<'_, PyGroupGrouping>>() {
        let mut mapping = BTreeMap::new();
        for (key, value) in &scope.mapping {
            let key = key.bind(py);
            let id = encode_key(key, group_dtype, "Group", "group")?;
            let value = value.bind(py);
            let nested = encode_subject_scope(py, value, actor_dtype, None, INSIDE_GROUP, blocks)?;
            let group_value = match nested {
                Some(subjects) => GroupValue::Subjects(subjects),
                None => GroupValue::Whole(blocks.intern(value)?),
            };
            mapping.insert(
                id,
                GroupEntry {
                    written: key.repr()?.to_string(),
                    value: group_value,
                },
            );
        }
        return Ok(EncodedGrouping::Group(mapping));
    }
    Err(PyTypeError::new_err(
        "group_by must be a grouping_scope Actor, Recipient, Dyad or Group",
    ))
}

/// Resolve `group_by` into the blocks `dataset` is split along.
pub(crate) fn unit_grouping_from_python(
    py: Python<'_>,
    group_by: &Bound<'_, PyAny>,
    dataset: &InnerDataset,
) -> PyResult<UnitGrouping> {
    let elements = dataset.element_identities();
    let actor_dtype = dataset.actor_dtype().clone();
    let group_dtype = dataset.group_dtype().clone();

    let mut blocks = BlockIndex::new(py);
    let encoded = encode_grouping(py, group_by, &actor_dtype, &group_dtype, &mut blocks)?;

    if encoded.reads_recipients() && elements.iter().all(|(_, _, recipient)| recipient.is_none()) {
        return Err(Error::GroupingScopeNotDyadic {
            scope: encoded.name(),
        }
        .into());
    }

    if let Some(key) = encoded.unmatched_key(&elements) {
        return Err(Error::UnknownGroupingKey {
            scope: encoded.name(),
            key,
        }
        .into());
    }

    // Splits draw blocks by number. Numbers follow the first element of each block
    // and not the order of the mapping.
    let mut numbers: BTreeMap<usize, usize> = BTreeMap::new();
    let mut labels: Vec<String> = Vec::new();
    let mut claims: BTreeMap<(Id, Id), BTreeSet<usize>> = BTreeMap::new();
    for (group, actor, recipient) in &elements {
        match encoded.block_for(group, actor, recipient.as_ref()) {
            Some(interned) => {
                let block = *numbers.entry(interned).or_insert_with(|| {
                    labels.push(blocks.labels[interned].clone());
                    labels.len() - 1
                });
                claims
                    .entry((group.clone(), actor.clone()))
                    .or_default()
                    .insert(block);
            }
            None => {
                return Err(Error::UngroupedUnit {
                    scope: encoded.name(),
                    subject: encoded.unmapped_subject(
                        group,
                        actor,
                        recipient.as_ref(),
                        &actor_dtype,
                        &group_dtype,
                    ),
                    role: encoded.role(group),
                }
                .into());
            }
        }
    }

    let mut block_of = BTreeMap::new();
    for (unit, claimed) in claims {
        if claimed.len() > 1 {
            return Err(Error::ConflictingUnitBlocks {
                group: written_id(&unit.0, &group_dtype),
                actor: written_id(&unit.1, &actor_dtype),
                blocks: claimed.iter().map(|block| labels[*block].clone()).collect(),
            }
            .into());
        }
        let block = *claimed.iter().next().expect("one block per unit");
        block_of.insert(unit, block);
    }

    Ok(UnitGrouping::new(encoded.name(), block_of, labels))
}

/// Resolve an optional `group_by` argument.
pub(crate) fn optional_unit_grouping(
    py: Python<'_>,
    group_by: Option<&Bound<'_, PyAny>>,
    dataset: &InnerDataset,
) -> PyResult<Option<UnitGrouping>> {
    match group_by {
        None => Ok(None),
        Some(scope) => Ok(Some(unit_grouping_from_python(py, scope, dataset)?)),
    }
}
