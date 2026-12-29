//! The trajectories of the individuals that were observed together.

use std::collections::BTreeMap;

use columnar_store::DiscreteDType;
use trajectory::{Quantized, TrajectoryView};

use crate::Id;

/// The trajectories of all individuals that a group was created with.
///
/// The elements of the group share it, and so do those of its selections.
#[derive(Debug)]
pub struct GroupTracks {
    trajectories: BTreeMap<Id, TrajectoryView<Quantized>>,
    actor_dtype: DiscreteDType,
}

impl GroupTracks {
    /// `actor_dtype` is the type of the ids.
    pub(crate) fn new(
        trajectories: BTreeMap<Id, TrajectoryView<Quantized>>,
        actor_dtype: DiscreteDType,
    ) -> Self {
        Self {
            trajectories,
            actor_dtype,
        }
    }

    /// The individuals in the order of their ids.
    pub fn iter(&self) -> impl Iterator<Item = (&Id, &TrajectoryView<Quantized>)> {
        self.trajectories.iter()
    }

    /// The trajectory of an individual of the group. Panics for another id.
    pub fn trajectory(&self, id: &Id) -> &TrajectoryView<Quantized> {
        &self.trajectories[id]
    }

    /// The type of the ids.
    pub fn actor_dtype(&self) -> &DiscreteDType {
        &self.actor_dtype
    }
}

/// The first and the last timestamp that two trajectories share, `None` without one.
pub(crate) fn shared_span(
    trajectory: &TrajectoryView<Quantized>,
    other: &TrajectoryView<Quantized>,
) -> Option<(i64, i64)> {
    let start = trajectory.start_timestamp().max(other.start_timestamp());
    let stop = trajectory.end_timestamp().min(other.end_timestamp());
    let share_time = !trajectory.is_empty() && !other.is_empty() && start <= stop;
    share_time.then_some((start, stop))
}
