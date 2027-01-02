use std::collections::BTreeMap;
use std::path::Path;

use columnar_store::{DiscreteDType, ReadOptions};
use trajectory::{MaybeUnsorted, Quantized, TimestampedView, TrajectoryView};

use crate::Id;
use crate::element::{Dyad, Individual};
use crate::error::{Error, Result, written_id};
use crate::from_view::{
    SharedTimestep, column_dtype, load_view, partition_individuals, quantize_individuals,
    sort_individuals,
};

use super::Dataset;

/// Trajectories by group and actor.
type GroupsMap = BTreeMap<Id, BTreeMap<Id, TrajectoryView<Quantized>>>;

impl Dataset<Individual> {
    /// Build a dataset from a view that is sorted by its group and identity keys.
    /// All individuals share one timestep.
    pub fn from_view(view: &TimestampedView<MaybeUnsorted>) -> Result<Self> {
        let (groups_map, group_dtype, actor_dtype) = prepare_dataset_trajectories(view)?;
        Self::from_trajectories(groups_map, group_dtype, actor_dtype)
    }

    /// [`from_view`](Self::from_view) for an Arrow file.
    pub fn from_file(path: &Path, options: ReadOptions) -> Result<Self> {
        Self::from_view(&load_view(path, options)?)
    }
}

impl Dataset<Dyad> {
    /// Build the dyads of all ordered pairs of individuals of each group, as
    /// `Dataset::<Individual>::from_view` reads them.
    pub fn from_view(view: &TimestampedView<MaybeUnsorted>) -> Result<Self> {
        let (groups_map, group_dtype, actor_dtype) = prepare_dataset_trajectories(view)?;
        Self::from_trajectories(groups_map, group_dtype, actor_dtype)
    }

    /// [`from_view`](Self::from_view) for an Arrow file, as in
    /// `Dataset::<Individual>::from_file`.
    pub fn from_file(path: &Path, options: ReadOptions) -> Result<Self> {
        Self::from_view(&load_view(path, options)?)
    }
}

/// Partition `view` by `[group_key, identity_key]` and quantize every group at the
/// [`SharedTimestep`] of the dataset.
fn prepare_dataset_trajectories(
    view: &TimestampedView<MaybeUnsorted>,
) -> Result<(GroupsMap, DiscreteDType, DiscreteDType)> {
    let schema = view.schema();
    let group_key = schema
        .group_key
        .as_ref()
        .ok_or(Error::MissingSchemaKey { key: "group" })?;
    let identity_key = schema
        .identity_key
        .as_ref()
        .ok_or(Error::MissingSchemaKey { key: "identity" })?;

    let group_dtype = column_dtype(view, group_key)?;
    let actor_dtype = column_dtype(view, identity_key)?;

    let partitions = partition_individuals(view, &[group_key.clone(), identity_key.clone()])?;

    let mut buckets: BTreeMap<Id, Vec<(Id, columnar_store::CollectionView)>> = BTreeMap::new();
    for (keys, partition_collection) in partitions {
        let mut keys = keys;
        let actor_id = keys.pop().expect("two keys per [group, actor] partition");
        let group_id = keys.pop().expect("two keys per [group, actor] partition");
        buckets
            .entry(group_id)
            .or_default()
            .push((actor_id, partition_collection));
    }

    let groups = buckets
        .into_iter()
        .map(|(group_id, partitions)| {
            let individuals = sort_individuals(partitions, view, &actor_dtype)
                .map_err(|error| error.in_group(written_id(&group_id, &group_dtype)))?;
            Ok((group_id, individuals))
        })
        .collect::<Result<Vec<_>>>()?;
    let individuals = groups.iter().flat_map(|(_, individuals)| individuals);
    let timestep = SharedTimestep::new(view, individuals.map(|(_, rows)| rows))?;
    let groups_map = groups
        .into_iter()
        .map(|(group_id, individuals)| {
            let trajectories = quantize_individuals(individuals, &actor_dtype, timestep)
                .map_err(|error| error.in_group(written_id(&group_id, &group_dtype)))?;
            Ok((group_id, trajectories))
        })
        .collect::<Result<GroupsMap>>()?;

    Ok((groups_map, group_dtype, actor_dtype))
}
