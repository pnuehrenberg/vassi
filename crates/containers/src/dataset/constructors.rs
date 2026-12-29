use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use columnar_store::{CollectionView, DiscreteDType};
use trajectory::{Quantized, TrajectoryView};

use crate::Id;
use crate::annotation::{Annotated, AnnotationState, HasAnnotations, Labels, Raw};
use crate::default_mmap_policy;
use crate::element::{Dyad, Element, ElementIterable, HasMetadata, HasMetadataExt, Individual};
use crate::error::{Error, Result, written_id};
use crate::group::Group;
use crate::prediction::PredictionState;
use crate::sample_description::{Describable, SampleDescription};
use crate::split::{SelectionMode, SelectionSet};

use super::Dataset;

impl<E: Element> Dataset<E> {
    pub(crate) fn from_groups(
        groups: BTreeMap<Id, Group<E>>,
        group_dtype: DiscreteDType,
    ) -> Result<Self> {
        if groups.is_empty() {
            return Err(Error::NoIndividuals);
        }
        let store = columnar_store::DataStore::new(Arc::new(columnar_store::Schema::new()))
            .with_mmap_policy(Some(default_mmap_policy()));
        Ok(Self {
            groups,
            metadata: CollectionView::new(Arc::new(store)),
            annotation_config: (),
            prediction_config: (),
            group_dtype,
            annotation_cache: Default::default(),
            prediction_cache: Default::default(),
            annotation_assignment_cache: Default::default(),
            prediction_assignment_cache: Default::default(),
            confusion_cache: Default::default(),
        })
    }
}

impl<E: Element, A: AnnotationState, P: PredictionState> HasMetadata for Dataset<E, A, P> {
    fn num_samples(&self) -> usize {
        self.groups.values().map(|g| g.num_samples()).sum()
    }
}

impl<E: Element, A: AnnotationState, P: PredictionState> HasMetadataExt for Dataset<E, A, P> {
    fn metadata(&self) -> &CollectionView {
        &self.metadata
    }
}

impl<E: Element, A: AnnotationState, P: PredictionState> Dataset<E, A, P> {
    pub fn group_dtype(&self) -> &DiscreteDType {
        &self.group_dtype
    }

    /// The type of the actor ids, which is the same in all groups.
    pub(crate) fn actor_dtype(&self) -> &DiscreteDType {
        let first = self.groups.values().next().expect("non-empty dataset");
        first.actor_dtype()
    }

    pub fn get(&self, id: &Id) -> Option<&Group<E, A, P>> {
        self.groups.get(id)
    }

    pub fn iter(&self) -> impl Iterator<Item = (&Id, &Group<E, A, P>)> {
        self.groups.iter()
    }

    pub fn len(&self) -> usize {
        self.groups.len()
    }

    pub fn is_empty(&self) -> bool {
        self.groups.is_empty()
    }

    pub fn actors(&self) -> BTreeSet<(Id, Id)> {
        self.groups
            .iter()
            .flat_map(|(gid, group)| {
                group
                    .actors()
                    .into_iter()
                    .map(move |aid| (gid.clone(), aid.clone()))
            })
            .collect()
    }

    /// `(group_id, id)` of all actors and recipients.
    pub fn individuals(&self) -> BTreeSet<(Id, Id)> {
        self.groups
            .iter()
            .flat_map(|(gid, group)| {
                group
                    .individuals()
                    .into_iter()
                    .map(move |iid| (gid.clone(), iid.clone()))
            })
            .collect()
    }

    /// The `(group_id, id)` of the individuals that `actors` names. An id that is only
    /// a recipient counts if `mode` reads recipients.
    pub(super) fn resolve_actors(
        &self,
        actors: &SelectionSet,
        mode: SelectionMode,
    ) -> Result<BTreeSet<(Id, Id)>> {
        match actors {
            SelectionSet::Actors(ids) => Ok(self
                .groups
                .iter()
                .flat_map(|(gid, group)| {
                    group
                        .selectable_ids(mode)
                        .into_iter()
                        .filter(|a| ids.contains(a))
                        .map(move |a| (gid.clone(), a.clone()))
                })
                .collect()),
            SelectionSet::Specific(pairs) => {
                for (gid, aid) in pairs {
                    let group = self.groups.get(gid);
                    if !group.is_some_and(|group| group.selectable_ids(mode).contains(aid)) {
                        return Err(Error::ActorNotFound {
                            group: written_id(gid, &self.group_dtype),
                            actor: written_id(aid, self.actor_dtype()),
                        });
                    }
                }
                Ok(pairs.clone())
            }
            SelectionSet::Mixed { actors, specific } => {
                let mut resolved =
                    self.resolve_actors(&SelectionSet::Actors(actors.clone()), mode)?;
                let specific_resolved =
                    self.resolve_actors(&SelectionSet::Specific(specific.clone()), mode)?;
                resolved.extend(specific_resolved);
                Ok(resolved)
            }
        }
    }

    pub(super) fn from_parts(
        groups: BTreeMap<Id, Group<E, A, P>>,
        metadata: CollectionView,
        annotation_config: A::Config,
        prediction_config: P::Config,
        group_dtype: DiscreteDType,
    ) -> Self {
        Self {
            groups,
            metadata,
            annotation_config,
            prediction_config,
            group_dtype,
            annotation_cache: Default::default(),
            prediction_cache: Default::default(),
            annotation_assignment_cache: Default::default(),
            prediction_assignment_cache: Default::default(),
            confusion_cache: Default::default(),
        }
    }
}

impl Dataset<Individual> {
    pub fn from_trajectories(
        trajectories: BTreeMap<Id, BTreeMap<Id, TrajectoryView<Quantized>>>,
        group_dtype: DiscreteDType,
        actor_dtype: DiscreteDType,
    ) -> Result<Self> {
        let groups: BTreeMap<Id, Group<Individual>> = trajectories
            .into_iter()
            .map(|(gid, trajs)| {
                let group = Group::<Individual>::from_trajectories(trajs, actor_dtype.clone())
                    .map_err(|error| error.in_group(written_id(&gid, &group_dtype)))?;
                Ok((gid, group))
            })
            .collect::<Result<_>>()?;
        Self::from_groups(groups, group_dtype)
    }
}

impl Dataset<Dyad> {
    pub fn from_trajectories(
        trajectories: BTreeMap<Id, BTreeMap<Id, TrajectoryView<Quantized>>>,
        group_dtype: DiscreteDType,
        actor_dtype: DiscreteDType,
    ) -> Result<Self> {
        let groups: BTreeMap<Id, Group<Dyad>> = trajectories
            .into_iter()
            .map(|(gid, trajs)| {
                let group = Group::<Dyad>::from_trajectories(trajs, actor_dtype.clone())
                    .map_err(|error| error.in_group(written_id(&gid, &group_dtype)))?;
                Ok((gid, group))
            })
            .collect::<Result<_>>()?;
        Self::from_groups(groups, group_dtype)
    }
}

impl<E: Element, P: PredictionState> Describable for Dataset<E, Raw, P> {
    fn describe(&self) -> SampleDescription {
        SampleDescription::from_element_sizes(&self.element_sizes())
    }
}

impl<E: Element + HasAnnotations, P: PredictionState> Describable for Dataset<E, Annotated, P> {
    fn describe(&self) -> SampleDescription {
        Labels::from_metadata(&self.metadata, &self.annotation_config)
            .describe_elements(&self.element_sizes())
    }
}
