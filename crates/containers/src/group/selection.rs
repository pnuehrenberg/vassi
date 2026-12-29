use std::collections::{BTreeMap, BTreeSet};

use crate::Id;
use crate::annotation::{AnnotationState, CacheAccess};
use crate::element::{
    Container, Dyad, Element, ElementExt, HasMetadataExt, Individual,
    rebuild_metadata_from_children,
};
use crate::error::{Error, Result, written_id};
use crate::prediction::PredictionState;
use crate::split::SelectionMode;

use super::Group;

impl<E: Element, A: AnnotationState, P: PredictionState> Group<E, A, P> {
    /// The ids that a selection with `mode` can name.
    pub(crate) fn selectable_ids(&self, mode: SelectionMode) -> BTreeSet<&Id> {
        if mode.reads_recipients() {
            self.individuals()
        } else {
            self.actors()
        }
    }
}

/// Fail if `mode` reads recipients and the elements are individuals.
pub(crate) fn check_mode<E: ElementExt>(mode: SelectionMode) -> Result<()> {
    if mode.reads_recipients() && !E::identity_column_names().contains(&"recipient") {
        return Err(Error::SelectionNotDyadic);
    }
    Ok(())
}

/// A selection without the cached tables of `group`. `None` if the selection is empty.
pub(crate) fn with_selection_core<
    E: Element + HasMetadataExt,
    A: AnnotationState,
    P: PredictionState,
>(
    group: &Group<E, A, P>,
    actors: &BTreeSet<Id>,
    mode: SelectionMode,
) -> Result<Option<Group<E, A, P>>> {
    let remains = |key: &E::Key| {
        let recipient = E::recipient_id(key).filter(|_| mode.reads_recipients());
        let mut ids = std::iter::once(E::actor_id(key)).chain(recipient);
        ids.all(|id| actors.contains(id) == mode.keeps_specified())
    };
    let elements: BTreeMap<E::Key, E> = group
        .elements
        .iter()
        .filter(|(key, _)| remains(key))
        .map(|(key, element)| (key.clone(), element.clone()))
        .collect();
    if elements.is_empty() {
        return Ok(None);
    }
    let metadata = rebuild_metadata_from_children(
        &group.metadata,
        elements.values().map(|element| element.metadata()),
    )?;
    Ok(Some(Group::from_parts(
        elements,
        metadata,
        group.annotation_config.clone(),
        group.prediction_config.clone(),
        group.actor_dtype.clone(),
    )))
}

macro_rules! impl_group_with_selection {
    ($elem:ident) => {
        impl<A: AnnotationState, P: PredictionState> Group<$elem<A, P>, A, P> {
            pub fn with_selection(
                &self,
                actors: &BTreeSet<Id>,
                mode: SelectionMode,
            ) -> Result<Self> {
                check_mode::<$elem<A, P>>(mode)?;
                let new_group = with_selection_core(self, actors, mode)?.ok_or_else(|| {
                    let example = actors.first().map(|id| written_id(id, &self.actor_dtype));
                    Error::EmptySelection { mode, example }
                })?;
                let lookups = Container::element_lookups(&new_group);
                let keys = Container::identity_keys(&new_group);

                if let Some(source_obs) = self.annotation_cache.get() {
                    crate::observations::precache_selection(source_obs, &keys, &lookups, |obs| {
                        crate::observations::precache_and_distribute(
                            &new_group,
                            obs,
                            |g| &g.annotation_cache,
                            |elem, elem_obs| {
                                let _ = elem.annotation_cache.set(elem_obs);
                            },
                        );
                    })?;
                }
                if let Some(source_obs) = self.prediction_cache.get() {
                    crate::observations::precache_selection(source_obs, &keys, &lookups, |obs| {
                        crate::observations::precache_and_distribute(
                            &new_group,
                            obs,
                            |g| &g.prediction_cache,
                            |elem, elem_obs| {
                                let _ = elem.prediction_cache.set(elem_obs);
                            },
                        );
                    })?;
                }
                if let Some(source_obs) = self.annotation_assignment_cache.get() {
                    crate::observations::precache_selection(source_obs, &keys, &lookups, |obs| {
                        crate::observations::precache_and_distribute(
                            &new_group,
                            obs,
                            |g| &g.annotation_assignment_cache,
                            |elem, elem_obs| {
                                let _ = elem.annotation_assignment_cache.set(elem_obs);
                            },
                        );
                    })?;
                }
                if let Some(source_obs) = self.prediction_assignment_cache.get() {
                    crate::observations::precache_selection(source_obs, &keys, &lookups, |obs| {
                        crate::observations::precache_and_distribute(
                            &new_group,
                            obs,
                            |g| &g.prediction_assignment_cache,
                            |elem, elem_obs| {
                                let _ = elem.prediction_assignment_cache.set(elem_obs);
                            },
                        );
                    })?;
                }
                Ok(new_group)
            }
        }
    };
}

impl_group_with_selection!(Individual);
impl_group_with_selection!(Dyad);
