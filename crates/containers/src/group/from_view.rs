use std::collections::BTreeMap;
use std::path::Path;
use std::slice;

use columnar_store::{DiscreteDType, ReadOptions};
use trajectory::{MaybeUnsorted, Quantized, TimestampedView, TrajectoryView};

use crate::Id;
use crate::element::{Dyad, Individual};
use crate::error::{Error, Result};
use crate::from_view::{
    SharedTimestep, column_dtype, load_view, partition_individuals, quantize_individuals,
    sort_individuals,
};

use super::Group;

/// Partition `view` by `identity_key` and quantize the individuals at their
/// [`SharedTimestep`].
pub(crate) fn prepare_individual_trajectories(
    view: &TimestampedView<MaybeUnsorted>,
) -> Result<(BTreeMap<Id, TrajectoryView<Quantized>>, DiscreteDType)> {
    let schema = view.schema();
    let identity_key = schema
        .identity_key
        .as_ref()
        .ok_or(Error::MissingSchemaKey { key: "identity" })?;

    let actor_dtype = column_dtype(view, identity_key)?;
    let partitions = partition_individuals(view, slice::from_ref(identity_key))?;

    let actor_partitions = partitions.into_iter().map(|(mut keys, collection)| {
        let actor_id = keys
            .pop()
            .expect("one key per identity partition from partition_by_sorted");
        (actor_id, collection)
    });

    let individuals = sort_individuals(actor_partitions, view, &actor_dtype)?;
    let timestep = SharedTimestep::new(view, individuals.iter().map(|(_, rows)| rows))?;
    let trajectories = quantize_individuals(individuals, &actor_dtype, timestep)?;
    Ok((trajectories, actor_dtype))
}

/// Fail with `MultipleGroups` for a view with more than one value of the group
/// key, whatever the order of its rows.
fn ensure_single_group(view: &TimestampedView<MaybeUnsorted>) -> Result<()> {
    let Some(group_key) = view.schema().group_key.as_ref() else {
        return Ok(());
    };
    let groups = view
        .as_collection()
        .partition_by_sorted(slice::from_ref(group_key));
    match groups {
        Ok(groups) if groups.len() <= 1 => Ok(()),
        Ok(_) | Err(columnar_store::Error::NotSortedByGroup { .. }) => Err(Error::MultipleGroups {
            column: group_key.to_string(),
        }),
        Err(e) => Err(e.into()),
    }
}

impl Group<Individual> {
    /// Build a group from a view that is sorted by its identity key and holds one
    /// group. The individuals share one timestep.
    pub fn from_view(view: &TimestampedView<MaybeUnsorted>) -> Result<Self> {
        ensure_single_group(view)?;
        let (trajectories, actor_dtype) = prepare_individual_trajectories(view)?;
        Self::from_trajectories(trajectories, actor_dtype)
    }

    /// [`from_view`](Self::from_view) for an Arrow file.
    pub fn from_file(path: &Path, options: ReadOptions) -> Result<Self> {
        Self::from_view(&load_view(path, options)?)
    }
}

impl Group<Dyad> {
    /// Build the dyads of all ordered pairs of individuals of one group, as
    /// `Group::<Individual>::from_view` reads them.
    pub fn from_view(view: &TimestampedView<MaybeUnsorted>) -> Result<Self> {
        ensure_single_group(view)?;
        let (trajectories, actor_dtype) = prepare_individual_trajectories(view)?;
        Self::from_trajectories(trajectories, actor_dtype)
    }

    /// [`from_view`](Self::from_view) for an Arrow file, as in
    /// `Group::<Individual>::from_file`.
    pub fn from_file(path: &Path, options: ReadOptions) -> Result<Self> {
        Self::from_view(&load_view(path, options)?)
    }
}
