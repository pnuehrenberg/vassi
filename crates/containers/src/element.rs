use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Debug;
use std::hash::Hash;
use std::marker::PhantomData;
use std::sync::Arc;

use columnar_store::storage::arrow_backed_array::ArrowElement;
use columnar_store::{CollectionView, ColumnBuffer, DataStore};
use trajectory::{Quantized, TrajectoryView};

use crate::Id;
use crate::annotation::{AnnotationState, CacheAccess};
use crate::error::Result;
use crate::group_tracks::{GroupTracks, shared_span};
use crate::observations::Observations;
use crate::prediction::{PredictionState, Unpredicted};
use columnar_store::DiscreteDType;

pub(crate) fn empty_metadata() -> CollectionView {
    let schema = Arc::new(columnar_store::Schema::new());
    let store = Arc::new(DataStore::new(schema));
    CollectionView::new(store)
}

/// The rows of the metadata view `outer` that belong to the children which a
/// selection keeps.
pub(crate) fn rebuild_metadata_from_children<'a>(
    outer: &CollectionView,
    inner_views: impl Iterator<Item = &'a CollectionView>,
) -> crate::error::Result<CollectionView> {
    if outer.store().keys().is_empty() {
        return Ok(empty_metadata());
    }
    let selectors: Vec<columnar_store::Selector> = inner_views
        .map(|inner| outer.relative_selector(inner))
        .collect::<std::result::Result<_, _>>()?;
    let refs: Vec<&columnar_store::Selector> = selectors.iter().collect();
    Ok(outer.select_composed(&refs)?)
}

/// An element or container with one row of metadata per sample.
pub trait HasMetadata {
    fn num_samples(&self) -> usize;
}

pub(crate) trait HasMetadataExt: HasMetadata {
    fn metadata(&self) -> &CollectionView;

    /// A buffer of shape `(num_samples, *trailing_shape)` under the policy of the
    /// metadata.
    fn buffer<T: ArrowElement>(&self, trailing_shape: &[usize]) -> Result<ColumnBuffer<T>> {
        let mut shape = vec![self.num_samples()];
        shape.extend_from_slice(trailing_shape);
        Ok(ColumnBuffer::new(
            &shape,
            self.metadata().store().mmap_policy(),
        )?)
    }

    /// A store with the rows of this container only, to add a column to. The
    /// store of `metadata()` can hold those of its parent.
    ///
    /// Copies the data if the rows are not contiguous.
    fn owned_store(&self) -> Result<Arc<DataStore>> {
        let store = self.metadata().to_store()?;
        debug_assert!(
            store.keys().is_empty() || store.len() == self.num_samples(),
            "owned_store: store with columns has len {} but num_samples is {}",
            store.len(),
            self.num_samples(),
        );
        Ok(store)
    }
}

/// The place of an element in the group that it was created with.
#[derive(Clone, Debug)]
pub struct Membership<K> {
    pub key: K,
    pub tracks: Arc<GroupTracks>,
}

/// An `Individual` or `Dyad`. `Key` is its key in a group.
pub trait Element: Clone + HasMetadata {
    type Key: Ord + Clone + Hash + Debug;
    fn trajectory(&self) -> &TrajectoryView<Quantized>;
    /// `None` for an element that was created from trajectories alone.
    fn membership(&self) -> Option<&Membership<Self::Key>>;
    fn actor_id(key: &Self::Key) -> &Id;
    fn recipient_id(_key: &Self::Key) -> Option<&Id> {
        None
    }
    /// The trajectory of each individual of the element.
    fn trajectories<'a>(
        &'a self,
        key: &'a Self::Key,
    ) -> Vec<(&'a Id, &'a TrajectoryView<Quantized>)> {
        vec![(Self::actor_id(key), self.trajectory())]
    }
}

use columnar_store::{ColumnKey, DiscreteScalar};

pub(crate) trait ElementExt: Element {
    /// The columns of an observation table that name an element of a group.
    fn identity_column_names() -> &'static [&'static str];

    /// The values of the identity columns for `key`.
    fn key_to_lookup(key: &Self::Key) -> Vec<DiscreteScalar>;
}

impl<A: AnnotationState, P: PredictionState> ElementExt for Individual<A, P> {
    fn identity_column_names() -> &'static [&'static str] {
        &["actor"]
    }
    fn key_to_lookup(key: &Id) -> Vec<DiscreteScalar> {
        vec![key.clone()]
    }
}

impl<A: AnnotationState, P: PredictionState> ElementExt for Dyad<A, P> {
    fn identity_column_names() -> &'static [&'static str] {
        &["actor", "recipient"]
    }
    fn key_to_lookup(key: &(Id, Id)) -> Vec<DiscreteScalar> {
        vec![key.0.clone(), key.1.clone()]
    }
}

/// `(group_id, element_key, element)`. Only the elements of a `Dataset` have a group id.
pub type KeyedElement<'a, E> = (Option<&'a crate::Id>, &'a <E as Element>::Key, &'a E);

/// The elements of a container, over all levels of nesting.
pub trait ElementIterable<E: Element> {
    fn elements(&self) -> Vec<&E>;

    /// Number of samples of each element, in the order of `elements`.
    fn element_sizes(&self) -> Vec<usize> {
        self.elements().iter().map(|e| e.num_samples()).collect()
    }

    /// The elements with their keys. Empty for a single element without a key, which
    /// was created from trajectories alone.
    fn keyed_elements(&self) -> Vec<KeyedElement<'_, E>> {
        vec![]
    }
}

/// The distinct actor ids in the element keys of a container.
pub(crate) fn distinct_actors<'a, E>(container: &'a impl ElementIterable<E>) -> BTreeSet<&'a Id>
where
    E: Element<Key: 'a> + 'a,
{
    let keyed = container.keyed_elements().into_iter();
    keyed.map(|(_, key, _)| E::actor_id(key)).collect()
}

/// The item type of an element, which has no items. Never constructed.
pub(crate) struct Leaf<E>(PhantomData<E>);

impl<E: Element> HasMetadata for Leaf<E> {
    fn num_samples(&self) -> usize {
        0
    }
}

impl<E: Element> ElementIterable<E> for Leaf<E> {
    fn elements(&self) -> Vec<&E> {
        vec![]
    }
}

impl<E: Element> Container for Leaf<E> {
    type Elem = E;
    type Item = Leaf<E>;
    type ItemKey = ();
    fn items(&self) -> &BTreeMap<(), Leaf<E>> {
        unreachable!("Leaf has no items")
    }
    fn item_partition_keys(&self) -> Vec<ColumnKey> {
        vec![]
    }
    fn item_key_to_lookup(_: &()) -> Vec<DiscreteScalar> {
        vec![]
    }
    fn identity_keys(&self) -> Vec<ColumnKey> {
        vec![]
    }
    fn element_lookups(&self) -> Vec<Vec<DiscreteScalar>> {
        vec![]
    }
    fn identity_dtypes(&self) -> Vec<DiscreteDType> {
        vec![]
    }
    fn cache_by_kind(&self, _: CacheKind) -> &dyn CacheAccess {
        &()
    }

    type Ann = crate::annotation::Raw;
    type Pred = Unpredicted;
    type Rebuilt<E2: Element<Key = E::Key>, Ao: AnnotationState, Po: PredictionState> = Leaf<E2>;

    fn annotation_config(&self) -> &() {
        unreachable!("Leaf has no state")
    }
    fn prediction_config(&self) -> &() {
        unreachable!("Leaf has no state")
    }
    fn assemble<E2, Ao, Po>(
        &self,
        _: BTreeMap<(), <Leaf<E2> as Container>::Rebuilt<E2, Ao, Po>>,
        _: CollectionView,
        _: Ao::Config,
        _: Po::Config,
    ) -> Leaf<E2>
    where
        E2: Element<Key = E::Key>,
        Ao: AnnotationState,
        Po: PredictionState,
    {
        unreachable!("Leaf has no items")
    }

    fn rebuild<E2, Ao, Po>(
        &self,
        _: CollectionView,
        _: Ao::Config,
        _: Po::Config,
        _: &mut impl FnMut(&E, CollectionView) -> E2,
    ) -> crate::error::Result<Leaf<E2>>
    where
        E2: Element<Key = E::Key>,
        Ao: AnnotationState,
        Po: PredictionState,
    {
        unreachable!("Leaf has no items to rebuild")
    }
}

/// Selects the observation cache `Container::cache_by_kind` returns.
///
/// Each `Assignment` slot names the interval table decorated with the code the
/// matcher assigned its rows.
#[derive(Clone, Copy)]
pub(crate) enum CacheKind {
    Annotation,
    Prediction,
    AnnotationAssignment,
    PredictionAssignment,
}

/// A container with its direct items: elements for a group, groups for a
/// dataset, nothing for an element.
pub(crate) trait Container: ElementIterable<Self::Elem> + HasMetadata {
    type Elem: Element;
    type Item: Container<Elem = Self::Elem>;
    type ItemKey: Ord + Clone;

    fn items(&self) -> &BTreeMap<Self::ItemKey, Self::Item>;

    /// The columns of an observation table that name an item.
    fn item_partition_keys(&self) -> Vec<ColumnKey>;

    /// The values of `item_partition_keys` for `key`.
    fn item_key_to_lookup(key: &Self::ItemKey) -> Vec<DiscreteScalar>;

    /// The columns of an observation table that name an element.
    fn identity_keys(&self) -> Vec<ColumnKey>;

    /// The values of `identity_keys` for each element.
    fn element_lookups(&self) -> Vec<Vec<DiscreteScalar>>;

    /// The dtypes of `identity_keys`.
    fn identity_dtypes(&self) -> Vec<DiscreteDType>;

    fn cache_by_kind(&self, kind: CacheKind) -> &dyn CacheAccess;

    type Ann: AnnotationState;
    type Pred: PredictionState;

    /// This container with other elements and states.
    type Rebuilt<
        E2: Element<Key = <Self::Elem as Element>::Key>,
        Ao: AnnotationState,
        Po: PredictionState,
    >;

    fn annotation_config(&self) -> &<Self::Ann as AnnotationState>::Config;

    fn prediction_config(&self) -> &<Self::Pred as PredictionState>::Config;

    fn assemble<E2, Ao, Po>(
        &self,
        rebuilt_items: BTreeMap<Self::ItemKey, <Self::Item as Container>::Rebuilt<E2, Ao, Po>>,
        metadata: CollectionView,
        annotation_config: Ao::Config,
        prediction_config: Po::Config,
    ) -> Self::Rebuilt<E2, Ao, Po>
    where
        E2: Element<Key = <Self::Elem as Element>::Key>,
        Ao: AnnotationState,
        Po: PredictionState;

    /// This container with every element replaced by what `build_element` returns
    /// for it and for its rows of `metadata`.
    fn rebuild<E2, Ao, Po>(
        &self,
        metadata: CollectionView,
        annotation_config: Ao::Config,
        prediction_config: Po::Config,
        build_element: &mut impl FnMut(&Self::Elem, CollectionView) -> E2,
    ) -> crate::error::Result<Self::Rebuilt<E2, Ao, Po>>
    where
        E2: Element<Key = <Self::Elem as Element>::Key>,
        Ao: AnnotationState,
        Po: PredictionState,
        Self: Sized,
    {
        let mut rebuilt_items = BTreeMap::new();
        let mut offset = 0;
        for (key, item) in self.items() {
            let n = item.num_samples();
            let item_metadata = metadata.slice(offset..offset + n)?;
            rebuilt_items.insert(
                key.clone(),
                item.rebuild(
                    item_metadata,
                    annotation_config.clone(),
                    prediction_config.clone(),
                    build_element,
                )?,
            );
            offset += n;
        }
        Ok(self.assemble(
            rebuilt_items,
            metadata,
            annotation_config,
            prediction_config,
        ))
    }

    /// Cache `obs` here, and in each item the rows that belong to it.
    fn distribute_observations(&self, obs: Observations, kind: CacheKind)
    where
        Self: Sized,
    {
        let cache = self.cache_by_kind(kind);
        let _ = cache.set(obs);
        if let Some(cached) = cache.get() {
            crate::observations::distribute_to_items(self, cached, |item, item_obs| {
                item.distribute_observations(item_obs, kind)
            });
        }
    }
}

/// An element is a container of itself.
impl<E: Element> ElementIterable<E> for E {
    fn elements(&self) -> Vec<&E> {
        vec![self]
    }

    fn keyed_elements(&self) -> Vec<KeyedElement<'_, E>> {
        let membership = self.membership().into_iter();
        membership.map(|member| (None, &member.key, self)).collect()
    }
}

impl<A: AnnotationState, P: PredictionState> Container for Individual<A, P> {
    type Elem = Self;
    type Item = Leaf<Self>;
    type ItemKey = ();
    fn items(&self) -> &BTreeMap<(), Leaf<Self>> {
        unreachable!("element has no items")
    }
    fn item_partition_keys(&self) -> Vec<ColumnKey> {
        vec![]
    }
    fn item_key_to_lookup(_: &()) -> Vec<DiscreteScalar> {
        vec![]
    }
    fn identity_keys(&self) -> Vec<ColumnKey> {
        vec![]
    }
    fn element_lookups(&self) -> Vec<Vec<DiscreteScalar>> {
        vec![vec![]]
    }
    fn identity_dtypes(&self) -> Vec<DiscreteDType> {
        vec![]
    }
    fn cache_by_kind(&self, kind: CacheKind) -> &dyn CacheAccess {
        match kind {
            CacheKind::Annotation => &self.annotation_cache as &dyn CacheAccess,
            CacheKind::Prediction => &self.prediction_cache as &dyn CacheAccess,
            CacheKind::AnnotationAssignment => {
                &self.annotation_assignment_cache as &dyn CacheAccess
            }
            CacheKind::PredictionAssignment => {
                &self.prediction_assignment_cache as &dyn CacheAccess
            }
        }
    }

    type Ann = A;
    type Pred = P;
    type Rebuilt<
        E2: Element<Key = <Self as Element>::Key>,
        Ao: AnnotationState,
        Po: PredictionState,
    > = E2;

    fn annotation_config(&self) -> &A::Config {
        &self.annotation_config
    }
    fn prediction_config(&self) -> &P::Config {
        &self.prediction_config
    }

    fn assemble<E2, Ao, Po>(
        &self,
        _: BTreeMap<(), <Leaf<Self> as Container>::Rebuilt<E2, Ao, Po>>,
        _: CollectionView,
        _: Ao::Config,
        _: Po::Config,
    ) -> E2
    where
        E2: Element<Key = <Self as Element>::Key>,
        Ao: AnnotationState,
        Po: PredictionState,
    {
        unreachable!("elements override rebuild")
    }

    fn rebuild<E2, Ao, Po>(
        &self,
        metadata: CollectionView,
        _: Ao::Config,
        _: Po::Config,
        build_element: &mut impl FnMut(&Self, CollectionView) -> E2,
    ) -> crate::error::Result<E2>
    where
        E2: Element<Key = <Self as Element>::Key>,
        Ao: AnnotationState,
        Po: PredictionState,
    {
        Ok(build_element(self, metadata))
    }
}

impl<A: AnnotationState, P: PredictionState> Container for Dyad<A, P> {
    type Elem = Self;
    type Item = Leaf<Self>;
    type ItemKey = ();
    fn items(&self) -> &BTreeMap<(), Leaf<Self>> {
        unreachable!("element has no items")
    }
    fn item_partition_keys(&self) -> Vec<ColumnKey> {
        vec![]
    }
    fn item_key_to_lookup(_: &()) -> Vec<DiscreteScalar> {
        vec![]
    }
    fn identity_keys(&self) -> Vec<ColumnKey> {
        vec![]
    }
    fn element_lookups(&self) -> Vec<Vec<DiscreteScalar>> {
        vec![vec![]]
    }
    fn identity_dtypes(&self) -> Vec<DiscreteDType> {
        vec![]
    }
    fn cache_by_kind(&self, kind: CacheKind) -> &dyn CacheAccess {
        match kind {
            CacheKind::Annotation => &self.annotation_cache as &dyn CacheAccess,
            CacheKind::Prediction => &self.prediction_cache as &dyn CacheAccess,
            CacheKind::AnnotationAssignment => {
                &self.annotation_assignment_cache as &dyn CacheAccess
            }
            CacheKind::PredictionAssignment => {
                &self.prediction_assignment_cache as &dyn CacheAccess
            }
        }
    }

    type Ann = A;
    type Pred = P;
    type Rebuilt<
        E2: Element<Key = <Self as Element>::Key>,
        Ao: AnnotationState,
        Po: PredictionState,
    > = E2;

    fn annotation_config(&self) -> &A::Config {
        &self.annotation_config
    }
    fn prediction_config(&self) -> &P::Config {
        &self.prediction_config
    }

    fn assemble<E2, Ao, Po>(
        &self,
        _: BTreeMap<(), <Leaf<Self> as Container>::Rebuilt<E2, Ao, Po>>,
        _: CollectionView,
        _: Ao::Config,
        _: Po::Config,
    ) -> E2
    where
        E2: Element<Key = <Self as Element>::Key>,
        Ao: AnnotationState,
        Po: PredictionState,
    {
        unreachable!("elements override rebuild")
    }

    fn rebuild<E2, Ao, Po>(
        &self,
        metadata: CollectionView,
        _: Ao::Config,
        _: Po::Config,
        build_element: &mut impl FnMut(&Self, CollectionView) -> E2,
    ) -> crate::error::Result<E2>
    where
        E2: Element<Key = <Self as Element>::Key>,
        Ao: AnnotationState,
        Po: PredictionState,
    {
        Ok(build_element(self, metadata))
    }
}

pub struct Individual<A: AnnotationState = Raw, P: PredictionState = Unpredicted> {
    pub(crate) trajectory: TrajectoryView<Quantized>,
    pub(crate) membership: Option<Membership<Id>>,
    pub(crate) metadata: CollectionView,
    pub(crate) annotation_config: A::Config,
    pub(crate) prediction_config: P::Config,
    pub(crate) annotation_cache: A::Cache,
    pub(crate) prediction_cache: P::Cache,
    pub(crate) annotation_assignment_cache: A::Cache,
    pub(crate) prediction_assignment_cache: P::Cache,
    pub(crate) confusion_cache: A::ConfusionCache,
}

use crate::annotation::Raw;

impl Individual {
    pub fn new(trajectory: TrajectoryView<Quantized>) -> Self {
        Self {
            trajectory,
            membership: None,
            metadata: empty_metadata(),
            annotation_config: (),
            prediction_config: (),
            annotation_cache: Default::default(),
            prediction_cache: Default::default(),
            annotation_assignment_cache: Default::default(),
            prediction_assignment_cache: Default::default(),
            confusion_cache: Default::default(),
        }
    }

    /// An individual of a group.
    pub(crate) fn of_group(tracks: &Arc<GroupTracks>, id: &Id) -> Self {
        Self {
            membership: Some(Membership {
                key: id.clone(),
                tracks: Arc::clone(tracks),
            }),
            ..Self::new(tracks.trajectory(id).clone())
        }
    }
}

#[cfg(test)]
impl Individual {
    pub(crate) fn new_with_metadata(
        trajectory: TrajectoryView<Quantized>,
        metadata: CollectionView,
    ) -> Self {
        Self::new(trajectory).with_state(metadata, (), ())
    }
}

impl<A: AnnotationState, P: PredictionState> HasMetadata for Individual<A, P> {
    fn num_samples(&self) -> usize {
        self.trajectory.len()
    }
}

impl<A: AnnotationState, P: PredictionState> HasMetadataExt for Individual<A, P> {
    fn metadata(&self) -> &CollectionView {
        &self.metadata
    }
}

impl<A: AnnotationState, P: PredictionState> Element for Individual<A, P> {
    type Key = Id;

    fn trajectory(&self) -> &TrajectoryView<Quantized> {
        &self.trajectory
    }

    fn membership(&self) -> Option<&Membership<Id>> {
        self.membership.as_ref()
    }

    fn actor_id(key: &Id) -> &Id {
        key
    }
}

/// An actor and a recipient, with both trajectories cut to the time they share.
/// Without shared time both are empty.
pub struct Dyad<A: AnnotationState = Raw, P: PredictionState = Unpredicted> {
    pub(crate) trajectory: TrajectoryView<Quantized>,
    pub(crate) trajectory_other: TrajectoryView<Quantized>,
    pub(crate) membership: Option<Membership<(Id, Id)>>,
    pub(crate) metadata: CollectionView,
    pub(crate) annotation_config: A::Config,
    pub(crate) prediction_config: P::Config,
    pub(crate) annotation_cache: A::Cache,
    pub(crate) prediction_cache: P::Cache,
    pub(crate) annotation_assignment_cache: A::Cache,
    pub(crate) prediction_assignment_cache: P::Cache,
    pub(crate) confusion_cache: A::ConfusionCache,
}

impl Dyad {
    pub fn new(
        trajectory: TrajectoryView<Quantized>,
        trajectory_other: TrajectoryView<Quantized>,
    ) -> Self {
        let span = shared_span(&trajectory, &trajectory_other);
        let cut = |trajectory: TrajectoryView<Quantized>| {
            let shared = match span {
                Some((start, stop)) => trajectory.slice_at(start, stop),
                None => trajectory.slice(0..0),
            };
            shared.expect("a range within the trajectory")
        };
        Self {
            trajectory: cut(trajectory),
            trajectory_other: cut(trajectory_other),
            membership: None,
            metadata: empty_metadata(),
            annotation_config: (),
            prediction_config: (),
            annotation_cache: Default::default(),
            prediction_cache: Default::default(),
            annotation_assignment_cache: Default::default(),
            prediction_assignment_cache: Default::default(),
            confusion_cache: Default::default(),
        }
    }

    /// The dyad of two individuals of a group.
    pub(crate) fn of_group(tracks: &Arc<GroupTracks>, actor: &Id, recipient: &Id) -> Self {
        let [trajectory, trajectory_other] =
            [actor, recipient].map(|id| tracks.trajectory(id).clone());
        Self {
            membership: Some(Membership {
                key: (actor.clone(), recipient.clone()),
                tracks: Arc::clone(tracks),
            }),
            ..Self::new(trajectory, trajectory_other)
        }
    }
}

#[cfg(test)]
impl Dyad {
    pub(crate) fn new_with_metadata(
        trajectory: TrajectoryView<Quantized>,
        trajectory_other: TrajectoryView<Quantized>,
        metadata: CollectionView,
    ) -> Self {
        Self::new(trajectory, trajectory_other).with_state(metadata, (), ())
    }
}

impl<A: AnnotationState, P: PredictionState> Dyad<A, P> {
    pub fn trajectory_other(&self) -> &TrajectoryView<Quantized> {
        &self.trajectory_other
    }
}

impl<A: AnnotationState, P: PredictionState> HasMetadata for Dyad<A, P> {
    fn num_samples(&self) -> usize {
        self.trajectory.len()
    }
}

impl<A: AnnotationState, P: PredictionState> HasMetadataExt for Dyad<A, P> {
    fn metadata(&self) -> &CollectionView {
        &self.metadata
    }
}

impl<A: AnnotationState, P: PredictionState> Element for Dyad<A, P> {
    type Key = (Id, Id);

    fn trajectory(&self) -> &TrajectoryView<Quantized> {
        &self.trajectory
    }

    fn membership(&self) -> Option<&Membership<(Id, Id)>> {
        self.membership.as_ref()
    }

    fn actor_id(key: &(Id, Id)) -> &Id {
        &key.0
    }

    fn recipient_id(key: &(Id, Id)) -> Option<&Id> {
        Some(&key.1)
    }

    fn trajectories<'a>(
        &'a self,
        (actor, recipient): &'a (Id, Id),
    ) -> Vec<(&'a Id, &'a TrajectoryView<Quantized>)> {
        vec![
            (actor, &self.trajectory),
            (recipient, &self.trajectory_other),
        ]
    }
}

macro_rules! impl_state_traits_element {
    ($ty:ident { $($field:ident),+ }) => {
        impl<A: AnnotationState, P: PredictionState> $ty<A, P> {
            /// This element with other metadata and states. The caches are empty.
            pub(crate) fn with_state<Ao: AnnotationState, Po: PredictionState>(
                &self,
                metadata: CollectionView,
                annotation_config: Ao::Config,
                prediction_config: Po::Config,
            ) -> $ty<Ao, Po> {
                $ty {
                    $($field: self.$field.clone(),)+
                    metadata,
                    annotation_config,
                    prediction_config,
                    annotation_cache: Default::default(),
                    prediction_cache: Default::default(),
                    annotation_assignment_cache: Default::default(),
                    prediction_assignment_cache: Default::default(),
                    confusion_cache: Default::default(),
                }
            }
        }
        impl<A: AnnotationState, P: PredictionState> Clone for $ty<A, P> {
            fn clone(&self) -> Self {
                self.with_state(
                    self.metadata.clone(),
                    self.annotation_config.clone(),
                    self.prediction_config.clone(),
                )
            }
        }
        impl<A: AnnotationState, P: PredictionState> std::fmt::Debug for $ty<A, P> {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.debug_struct(stringify!($ty))
                    $(.field(stringify!($field), &self.$field))+
                    .field("metadata", &self.metadata)
                    .field("annotation_config", &self.annotation_config)
                    .field("prediction_config", &self.prediction_config)
                    .finish()
            }
        }
    };
}

impl_state_traits_element!(Individual {
    trajectory,
    membership
});
impl_state_traits_element!(Dyad {
    trajectory,
    trajectory_other,
    membership
});

use crate::sample_description::{Describable, SampleDescription};

macro_rules! impl_describable_raw {
    ($ty:ident) => {
        impl<P: PredictionState> Describable for $ty<Raw, P> {
            fn describe(&self) -> SampleDescription {
                SampleDescription::from_element_sizes(&[self.num_samples()])
            }
        }
    };
}

impl_describable_raw!(Individual);
impl_describable_raw!(Dyad);

#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn make_trajectory(start: i64, stop: i64) -> TrajectoryView<Quantized> {
    use columnar_store::{ColumnShape, ColumnWriter, DType};
    use ndarray::IxDyn;
    use trajectory::{Schema, TimestampedView, Timestep};
    let timestamps: Vec<f64> = (start..=stop).map(|t| t as f64).collect();
    let xs: Vec<f64> = timestamps.iter().map(|t| t * 10.0).collect();
    let n = timestamps.len();
    let schema = Arc::new(
        Schema::new()
            .column("timestamp", DType::F64, ColumnShape::Scalar)
            .expect("schema")
            .column("x", DType::F64, ColumnShape::Scalar)
            .expect("schema")
            .timestamp_key("timestamp")
            .expect("schema")
            .timestep(Timestep::Integer(1))
            .expect("schema"),
    );
    let ts_col = ColumnBuffer::from_vec(timestamps)
        .into_column(IxDyn(&[n]))
        .expect("ts column");
    let x_col = ColumnBuffer::from_vec(xs)
        .into_column(IxDyn(&[n]))
        .expect("x column");
    let store = Arc::new(
        DataStore::new(schema.store_schema().clone())
            .with_column("timestamp", ts_col)
            .expect("add timestamp column")
            .with_column("x", x_col)
            .expect("add x column"),
    );
    let view = CollectionView::new(store);
    let tv = TimestampedView::new(view, schema).expect("timestamped view");
    TrajectoryView::new(tv.sort().expect("sort"))
        .quantize()
        .expect("quantize")
}

/// A trajectory with a column `"keypoints"` of shape `(T, N, 2)`. Keypoint `k` at
/// timestamp `t` lies at `(k, t)`.
#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn make_keypoint_trajectory(
    start: i64,
    stop: i64,
    n_keypoints: usize,
) -> TrajectoryView<Quantized> {
    use columnar_store::{ColumnShape, ColumnWriter, DType};
    use ndarray::IxDyn;
    use trajectory::{Schema, TimestampedView, Timestep};

    let timestamps: Vec<f64> = (start..=stop).map(|t| t as f64).collect();
    let n = timestamps.len();
    let mut kp_data = Vec::with_capacity(n * n_keypoints * 2);
    for t in start..=stop {
        for k in 0..n_keypoints {
            kp_data.push(k as f64);
            kp_data.push(t as f64);
        }
    }
    let xs: Vec<f64> = timestamps.iter().map(|t| t * 10.0).collect();

    let schema = Arc::new(
        Schema::new()
            .column("timestamp", DType::F64, ColumnShape::Scalar)
            .expect("schema")
            .column("x", DType::F64, ColumnShape::Scalar)
            .expect("schema")
            .column(
                "keypoints",
                DType::F64,
                ColumnShape::Fixed(vec![n_keypoints, 2]),
            )
            .expect("schema")
            .timestamp_key("timestamp")
            .expect("schema")
            .timestep(Timestep::Integer(1))
            .expect("schema"),
    );
    let ts_col = ColumnBuffer::from_vec(timestamps)
        .into_column(IxDyn(&[n]))
        .expect("ts column");
    let x_col = ColumnBuffer::from_vec(xs)
        .into_column(IxDyn(&[n]))
        .expect("x column");
    let kp_col = ColumnBuffer::from_vec(kp_data)
        .into_column(IxDyn(&[n, n_keypoints, 2]))
        .expect("kp column");
    let store = Arc::new(
        DataStore::new(schema.store_schema().clone())
            .with_column("timestamp", ts_col)
            .expect("add timestamp column")
            .with_column("x", x_col)
            .expect("add x column")
            .with_column("keypoints", kp_col)
            .expect("add keypoints column"),
    );
    let view = CollectionView::new(store);
    let tv = TimestampedView::new(view, schema).expect("timestamped view");
    TrajectoryView::new(tv.sort().expect("sort"))
        .quantize()
        .expect("quantize")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn individual_metadata_empty() {
        let traj = make_trajectory(0, 4);
        let ind = Individual::new(traj);
        assert!(ind.metadata().is_empty());
    }

    #[test]
    fn individual_with_metadata() {
        use std::sync::Arc;
        let traj = make_trajectory(0, 4);
        let schema = Arc::new(columnar_store::Schema::new());
        let store = Arc::new(DataStore::new(schema));
        let view = CollectionView::new(store);
        let ind = Individual::new_with_metadata(traj, view);
        assert!(ind.metadata().is_empty());
    }

    #[test]
    fn dyad_metadata_empty() {
        let traj_a = make_trajectory(0, 9);
        let traj_b = make_trajectory(0, 9);
        let dyad = Dyad::new(traj_a, traj_b);
        assert!(dyad.metadata().is_empty());
    }

    #[test]
    fn dyad_with_metadata() {
        use std::sync::Arc;
        let traj_a = make_trajectory(0, 9);
        let traj_b = make_trajectory(0, 9);
        let schema = Arc::new(columnar_store::Schema::new());
        let store = Arc::new(DataStore::new(schema));
        let view = CollectionView::new(store);
        let dyad = Dyad::new_with_metadata(traj_a, traj_b, view);
        assert!(dyad.metadata().is_empty());
    }

    #[test]
    fn individual_recipient_id_is_none() {
        let key = Id::I64(1);
        assert!(<Individual as Element>::recipient_id(&key).is_none());
    }

    #[test]
    fn dyad_recipient_id_is_some() {
        let key = (Id::I64(1), Id::I64(2));
        let rid = <Dyad as Element>::recipient_id(&key);
        assert_eq!(rid, Some(&Id::I64(2)));
    }

    #[test]
    fn owned_store_fresh_individual_is_arc_clone() {
        let traj = make_trajectory(0, 9);
        let ind = Individual::new(traj);

        assert!(ind.metadata().selector().is_all());

        let store_before = Arc::clone(ind.metadata().store());
        let store_after = ind.owned_store().expect("owned_store ok");
        assert!(Arc::ptr_eq(&store_before, &store_after));
    }
}
