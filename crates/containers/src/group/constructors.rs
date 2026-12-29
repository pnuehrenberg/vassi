use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use columnar_store::{CollectionView, DataStore, DiscreteDType};
use trajectory::{Quantized, TrajectoryView};

use crate::Id;
use crate::annotation::HasAnnotations;
use crate::annotation::{AnnotationState, Labels, Raw};
use crate::default_mmap_policy;
use crate::element::{
    Dyad, Element, ElementIterable, HasMetadata, HasMetadataExt, Individual, distinct_actors,
};
use crate::error::{Error, Result, written_id};
use crate::group_tracks::GroupTracks;
use crate::prediction::PredictionState;
use crate::sample_description::{Describable, SampleDescription};
use crate::shared_grid::off_shared_grid;

use super::Group;

impl<E: Element> Group<E> {
    pub(crate) fn from_elements(
        elements: BTreeMap<E::Key, E>,
        actor_dtype: DiscreteDType,
    ) -> Result<Self> {
        if elements.is_empty() {
            return Err(Error::NoIndividuals);
        }
        let store = DataStore::new(Arc::new(columnar_store::Schema::new()))
            .with_mmap_policy(Some(default_mmap_policy()));
        Ok(Self {
            elements,
            metadata: CollectionView::new(Arc::new(store)),
            annotation_config: (),
            prediction_config: (),
            actor_dtype,
            annotation_cache: Default::default(),
            prediction_cache: Default::default(),
            annotation_assignment_cache: Default::default(),
            prediction_assignment_cache: Default::default(),
            confusion_cache: Default::default(),
        })
    }
}

impl<E: Element, A: AnnotationState, P: PredictionState> HasMetadata for Group<E, A, P> {
    fn num_samples(&self) -> usize {
        self.elements.values().map(|e| e.num_samples()).sum()
    }
}

impl<E: Element, A: AnnotationState, P: PredictionState> HasMetadataExt for Group<E, A, P> {
    fn metadata(&self) -> &CollectionView {
        &self.metadata
    }
}

impl<E: Element, A: AnnotationState, P: PredictionState> Group<E, A, P> {
    pub fn get(&self, key: &E::Key) -> Option<&E> {
        self.elements.get(key)
    }

    pub fn iter(&self) -> impl Iterator<Item = (&E::Key, &E)> {
        self.elements.iter()
    }

    pub fn len(&self) -> usize {
        self.elements.len()
    }

    pub fn is_empty(&self) -> bool {
        self.elements.is_empty()
    }

    /// The ids that are the actor of an element.
    pub fn actors(&self) -> BTreeSet<&Id> {
        distinct_actors(self)
    }

    /// The ids that are the actor or the recipient of an element.
    pub fn individuals(&self) -> BTreeSet<&Id> {
        let mut set: BTreeSet<&Id> = BTreeSet::new();
        for key in self.elements.keys() {
            set.insert(E::actor_id(key));
            if let Some(rid) = E::recipient_id(key) {
                set.insert(rid);
            }
        }
        set
    }

    pub fn actor_dtype(&self) -> &DiscreteDType {
        &self.actor_dtype
    }

    pub(crate) fn from_parts(
        elements: BTreeMap<E::Key, E>,
        metadata: CollectionView,
        annotation_config: A::Config,
        prediction_config: P::Config,
        actor_dtype: DiscreteDType,
    ) -> Self {
        Group {
            elements,
            metadata,
            annotation_config,
            prediction_config,
            actor_dtype,
            annotation_cache: Default::default(),
            prediction_cache: Default::default(),
            annotation_assignment_cache: Default::default(),
            prediction_assignment_cache: Default::default(),
            confusion_cache: Default::default(),
        }
    }
}

impl<E: Element, P: PredictionState> Describable for Group<E, Raw, P> {
    fn describe(&self) -> SampleDescription {
        SampleDescription::from_element_sizes(&self.element_sizes())
    }
}

impl<E: Element + HasAnnotations, P: PredictionState> Describable
    for Group<E, crate::annotation::Annotated, P>
{
    fn describe(&self) -> SampleDescription {
        Labels::from_metadata(&self.metadata, &self.annotation_config)
            .describe_elements(&self.element_sizes())
    }
}

/// Fail for trajectories that place equal timestamps on different positions.
fn ensure_shared_grid(
    trajectories: &BTreeMap<Id, TrajectoryView<Quantized>>,
    actor_dtype: &DiscreteDType,
) -> Result<()> {
    match off_shared_grid(trajectories) {
        None => Ok(()),
        Some((first, second)) => Err(Error::DifferentTimestampGrids {
            first: format!("individual {}", written_id(first, actor_dtype)),
            second: format!("individual {}", written_id(second, actor_dtype)),
        }),
    }
}

impl Group<Individual> {
    /// Build a group from one trajectory per individual.
    /// Fails if they are not on one integer time grid.
    pub fn from_trajectories(
        trajectories: BTreeMap<Id, TrajectoryView<Quantized>>,
        actor_dtype: DiscreteDType,
    ) -> Result<Self> {
        ensure_shared_grid(&trajectories, &actor_dtype)?;
        let tracks = Arc::new(GroupTracks::new(trajectories, actor_dtype.clone()));
        let ids = tracks.iter().map(|(id, _)| id);
        let elements = ids.map(|id| (id.clone(), Individual::of_group(&tracks, id)));
        Self::from_elements(elements.collect(), actor_dtype)
    }
}

impl Group<Dyad> {
    /// Build the dyads of all ordered pairs of individuals. Fails for fewer than
    /// two, and if the trajectories are not on one integer time grid.
    pub fn from_trajectories(
        trajectories: BTreeMap<Id, TrajectoryView<Quantized>>,
        actor_dtype: DiscreteDType,
    ) -> Result<Self> {
        if trajectories.len() < 2 {
            return Err(Error::TooFewIndividuals {
                individuals: trajectories.len(),
            });
        }
        ensure_shared_grid(&trajectories, &actor_dtype)?;
        let tracks = Arc::new(GroupTracks::new(trajectories, actor_dtype.clone()));
        let mut elements = BTreeMap::new();
        for (actor, _) in tracks.iter() {
            for (recipient, _) in tracks.iter().filter(|(id, _)| *id != actor) {
                let dyad = Dyad::of_group(&tracks, actor, recipient);
                elements.insert((actor.clone(), recipient.clone()), dyad);
            }
        }
        Self::from_elements(elements, actor_dtype)
    }
}
