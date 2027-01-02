//! What the `from_view` and `from_file` constructors of `Group` and `Dataset` share.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use columnar_store::{CollectionView, ColumnKey, DataStore, DiscreteDType, ReadOptions};
use trajectory::utils::{grid_tolerance, is_whole};
use trajectory::{
    Complete, MaybeIncomplete, MaybeUnsorted, Quantized, TimestampSlice, TimestampTransform,
    TimestampedView, Timestep, TrajectoryView,
};

use crate::Id;
use crate::error::{Error, Result, needed_column, written_id};

/// The view of an Arrow file with the trajectory schema in its metadata.
pub(crate) fn load_view(
    path: &Path,
    options: ReadOptions,
) -> Result<TimestampedView<MaybeUnsorted>> {
    let store: Arc<DataStore> = DataStore::from_file(path, options)?;
    let schema = trajectory::Schema::from_store_metadata(
        Arc::clone(store.schema_arc()),
        store.extra_metadata(),
    )?;
    Ok(TimestampedView::new(
        CollectionView::new(store),
        Arc::new(schema),
    )?)
}

/// The rows of each combination of `keys`, which tell the individuals of `view` apart.
pub(crate) fn partition_individuals(
    view: &TimestampedView<MaybeUnsorted>,
    keys: &[ColumnKey],
) -> Result<Vec<(Vec<Id>, CollectionView)>> {
    view.as_collection()
        .partition_by_sorted(keys)
        .map_err(|error| match error {
            columnar_store::Error::NotSortedByGroup { group } => Error::ScatteredRows {
                individual: group,
                columns: keys.iter().map(ColumnKey::to_string).collect(),
            },
            error => error.into(),
        })
}

/// The type of a key column. Fails if the column is absent or holds floats.
pub(crate) fn column_dtype(
    view: &TimestampedView<MaybeUnsorted>,
    key: &ColumnKey,
) -> Result<DiscreteDType> {
    let store_cfg = view.schema().store_schema();
    let dtype = store_cfg.dtype_for(key).map_err(needed_column)?;
    Ok(DiscreteDType::try_from(dtype)?)
}

/// The integer grid position of a group's earliest timestamp `start`.
///
/// A position is the timestamp divided by the timestep (`scale` is its
/// reciprocal), rounded down where `start` is not a whole number of timesteps.
fn first_position(start: f64, scale: f64) -> f64 {
    let position = start * scale;
    if is_whole(position, grid_tolerance(position)) {
        position.round()
    } else {
        position.floor()
    }
}

/// The two steps from a timestamp to its integer grid position, for a group
/// whose earliest timestamp is `start`: count the timesteps since `start`, then
/// add [`first_position`].
fn grid_steps(start: f64, scale: f64) -> (TimestampTransform, TimestampTransform) {
    (
        TimestampTransform::new(start, scale),
        TimestampTransform::new(-first_position(start, scale), 1.0),
    )
}

/// One individual's timestamps, with the timestep inferred from them.
struct Timestamps<'a> {
    timestamps: TimestampSlice<'a>,
    /// `None` where these timestamps alone give no timestep, like those of a
    /// single row.
    inferred: Option<Timestep>,
}

impl<'a> Timestamps<'a> {
    fn of(rows: &'a TrajectoryView<MaybeIncomplete>) -> Self {
        Self {
            timestamps: rows.timestamps(),
            inferred: rows.timestep().ok(),
        }
    }

    fn duration(&self) -> f64 {
        let last = self.timestamps.len().saturating_sub(1);
        match (self.timestamps.get(0), self.timestamps.get(last)) {
            (Some(first), Some(last)) => last - first,
            _ => 0.0,
        }
    }

    /// Whether every row has its own position on the grid of `timestep` that starts
    /// at the first row. Rows with equal timestamps share one.
    fn fit(&self, timestep: Timestep) -> bool {
        // Inference has checked these rows, whole numbers against 0 and not against
        // the first row.
        if self.inferred == Some(timestep) {
            return true;
        }
        let Some(first) = self.timestamps.get(0) else {
            return true;
        };
        let timestep = timestep.as_f64();
        let mut pairs = self.timestamps.pairs().into_iter().flatten();
        self.timestamps.is_on_spaced_grid(first, timestep)
            && pairs.all(|(a, b)| a == b || b - a > 0.5 * timestep)
    }
}

/// The inferred timestep of the individual with the longest duration that fits the
/// timestamps of every other individual.
///
/// The smaller timestep goes first where durations are equal, which makes the
/// result independent of the order of `individuals`. `None` where there is none.
fn common_timestep(individuals: &[Timestamps<'_>]) -> Option<Timestep> {
    let mut candidates: Vec<(f64, Timestep)> = individuals
        .iter()
        .filter_map(|individual| Some((individual.duration(), individual.inferred?)))
        .collect();
    candidates.sort_by(|(duration, timestep), (other_duration, other)| {
        other_duration
            .total_cmp(duration)
            .then(timestep.as_f64().total_cmp(&other.as_f64()))
    });
    // Similar candidates fail at the same individual.
    let mut misfit: Option<&Timestamps<'_>> = None;
    candidates
        .into_iter()
        .map(|(_, timestep)| timestep)
        .find(|&timestep| {
            if misfit.is_some_and(|individual| !individual.fit(timestep)) {
                return false;
            }
            misfit = individuals
                .iter()
                .find(|individual| !individual.fit(timestep));
            misfit.is_none()
        })
}

/// The timestep of every individual in a group or dataset.
#[derive(Clone, Copy)]
pub(crate) struct SharedTimestep {
    /// Spacing of the timestamps that the view shows.
    spacing: f64,
    /// The same spacing on the stored timestamps, before the view's transform, if it
    /// is inferred. `None` if the schema declares it.
    inferred: Option<Timestep>,
}

impl SharedTimestep {
    /// The timestep that the schema of `view` declares, or else the
    /// [`common_timestep`] of its `individuals`.
    ///
    /// # Errors
    ///
    /// For a view without rows. The others occur only where the schema declares none:
    ///
    /// - `SingleRowsWithoutTimestep`: every individual has a single row.
    /// - `InconsistentTimestep`: no inferred timestep fits all timestamps.
    pub(crate) fn new<'a>(
        view: &TimestampedView<MaybeUnsorted>,
        individuals: impl Iterator<Item = &'a TrajectoryView<MaybeIncomplete>>,
    ) -> Result<Self> {
        if view.is_empty() {
            return Err(trajectory::Error::Empty.into());
        }
        let transform = view.timestamp_transform();
        if let Some(declared) = view.schema().timestep {
            let shown = transform.map_or(declared, |transform| declared.scaled(transform.scale));
            return Ok(Self {
                spacing: shown.as_f64(),
                inferred: None,
            });
        }
        let individuals: Vec<_> = individuals.map(Timestamps::of).collect();
        if individuals.iter().all(|own| own.timestamps.len() < 2) {
            return Err(Error::SingleRowsWithoutTimestep);
        }
        let inferred = common_timestep(&individuals).ok_or(Error::InconsistentTimestep)?;
        Ok(Self {
            spacing: inferred.as_f64(),
            inferred: Some(
                transform.map_or(inferred, |transform| inferred.unscaled(transform.scale)),
            ),
        })
    }

    /// Fill the gaps of `rows` from the same view. A declared timestep may not leave out
    /// rows.
    fn fill_gaps(
        self,
        rows: &TrajectoryView<MaybeIncomplete>,
    ) -> trajectory::Result<TrajectoryView<Complete>> {
        match self.inferred {
            Some(timestep) => rows.interpolate_inferred(timestep),
            None => rows.interpolate(None),
        }
    }
}

/// The rows of each individual of a group, sorted by timestamp, with the
/// timestamp transform of the `view` that `partitions` come from.
///
/// # Errors
///
/// In `InIndividual`, `TimestampNotFinite` for NaN or an infinity, and
/// `InvalidScale` for a transform that does not keep the order.
pub(crate) fn sort_individuals(
    partitions: impl IntoIterator<Item = (Id, CollectionView)>,
    view: &TimestampedView<MaybeUnsorted>,
    actor_dtype: &DiscreteDType,
) -> Result<Vec<(Id, TrajectoryView<MaybeIncomplete>)>> {
    partitions
        .into_iter()
        .map(|(id, collection)| {
            let stored =
                TimestampedView::<MaybeUnsorted>::new(collection, Arc::clone(view.schema()))?;
            let rows = match view.timestamp_transform() {
                Some(transform) => stored.map_timestamps(transform),
                None => stored,
            };
            let sorted = rows
                .sort()
                .and_then(|sorted| sorted.timestamps().check_finite().map(|()| sorted))
                .map_err(|error| Error::from(error).in_individual(written_id(&id, actor_dtype)))?;
            Ok((id, TrajectoryView::<MaybeIncomplete>::new(sorted)))
        })
        .collect()
}

/// Fill the gaps of a group's individuals and place them on one integer grid.
///
/// Timestamps are counted in timesteps from the group's earliest one, where float
/// resolution is finest, then shifted by its [`first_position`]. A row's integer
/// timestamp is its timestamp divided by the timestep, minus the fraction of a step
/// that the earliest timestamp leaves over.
///
/// # Errors
///
/// All but `DeclaredTimestepLeavesOutRow` are in `InIndividual`.
///
/// - `OffsetsNotOnSharedGrid`: the first timestamp of an individual is not a whole
///   number of timesteps after the earliest one.
/// - `InvalidTimestep`: the timestep does not divide the duration of an individual.
/// - `DeclaredTimestepLeavesOutRow`: an individual has rows that filling at the
///   declared timestep does not use.
/// - `InferredTimestepTooSmall`: filling at an inferred timestep adds more than
///   1 GiB.
pub(crate) fn quantize_individuals(
    individuals: Vec<(Id, TrajectoryView<MaybeIncomplete>)>,
    actor_dtype: &DiscreteDType,
    timestep: SharedTimestep,
) -> Result<BTreeMap<Id, TrajectoryView<Quantized>>> {
    let earliest = individuals
        .iter()
        .filter_map(|(_, rows)| rows.timestamps().get(0))
        .fold(f64::INFINITY, f64::min);
    let (from_earliest, to_position) = grid_steps(earliest, 1.0 / timestep.spacing);

    individuals
        .into_iter()
        .map(|(id, rows)| {
            let first = rows.timestamps().get(0).unwrap_or(earliest);
            let individual = || written_id(&id, actor_dtype);
            let quantized = timestep
                .fill_gaps(&rows)
                .map_err(|error| match error {
                    trajectory::Error::DeclaredTimestepLeavesOutRow {
                        timestep,
                        timestamp,
                        ..
                    } => Error::DeclaredTimestepLeavesOutRow {
                        individual: individual(),
                        timestep,
                        timestamp,
                    },
                    error => Error::from(error).in_individual(individual()),
                })?
                .map_timestamps(Some(from_earliest))?
                .try_quantize()
                .map_err(|_| {
                    let error = Error::OffsetsNotOnSharedGrid {
                        first,
                        earliest,
                        timestep: timestep.spacing,
                        inferred: timestep.inferred.map(|stored| stored.as_f64()),
                    };
                    error.in_individual(individual())
                })?;
            Ok((id, quantized.map_timestamps(to_position)?))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn to_grid(start: f64, scale: f64) -> TimestampTransform {
        let (from_earliest, to_position) = grid_steps(start, scale);
        from_earliest.then(&to_position)
    }

    /// The grid positions of `len` timestamps spaced `timestep` apart from
    /// `start`, each checked against the grid tolerance at its position.
    fn positions(start: f64, timestep: f64, len: usize) -> Vec<i64> {
        let transform = to_grid(start, 1.0 / timestep);
        (0..len)
            .map(|i| {
                let position = transform.apply(start + i as f64 * timestep);
                assert!(
                    is_whole(position, grid_tolerance(position)),
                    "{position} is not on the integer grid"
                );
                position.round() as i64
            })
            .collect()
    }

    #[test]
    fn whole_step_starts_keep_their_position() {
        assert_eq!(positions(0.0, 1.0, 3), [0, 1, 2]);
        assert_eq!(positions(3.0, 1.0, 3), [3, 4, 5]);
        assert_eq!(positions(20.0, 1.0, 3), [20, 21, 22]);
        assert_eq!(positions(-2.0, 1.0, 4), [-2, -1, 0, 1]);
    }

    #[test]
    fn integer_timestamps_at_timestep_one_map_exactly() {
        for start in [0.0, 3.0, 20.0, -2.0] {
            assert_eq!(to_grid(start, 1.0), TimestampTransform::identity());
        }
    }

    #[test]
    fn a_leftover_fraction_is_removed() {
        assert_eq!(positions(0.3, 1.0, 3), [0, 1, 2]);
        assert_eq!(positions(1.3, 1.0, 3), [1, 2, 3]);
        assert_eq!(positions(-0.3, 1.0, 3), [-1, 0, 1]);
    }

    #[test]
    fn whole_step_starts_far_from_zero_keep_their_position() {
        // Epoch seconds and epoch milliseconds, in timesteps.
        for (rate, first) in [(29.97, 50_949_000_000_i64), (0.023_976, 40_759_200_000)] {
            let timestep = 1.0 / rate;
            for step in first..first + 10_000 {
                let start = step as f64 / rate;
                assert_eq!(first_position(start, 1.0 / timestep), step as f64);
            }
            let start = first as f64 / rate;
            assert!(
                positions(start, timestep, 3_000)
                    .into_iter()
                    .eq(first..first + 3_000)
            );
        }
    }

    #[test]
    fn a_leftover_fraction_far_from_zero_is_removed() {
        let start = 50_949_000_000.3 / 29.97;
        assert_eq!(first_position(start, 29.97), 50_949_000_000.0);
    }

    #[test]
    fn positions_count_timesteps() {
        assert_eq!(positions(3.0, 0.5, 3), [6, 7, 8]);
    }

    #[test]
    fn a_late_start_at_a_repeating_fraction_stays_on_the_grid() {
        let timestep = 1.0 / 30.0;
        assert!(
            positions(10_000.0, timestep, 3_000)
                .into_iter()
                .eq(300_000..303_000)
        );
        assert_eq!(
            positions(300_001.0 * timestep, timestep, 2),
            [300_001, 300_002]
        );
    }
}
