//! Unified data enum for the PyO3 view hierarchy.
//!
//! `InnerView` holds one of five Rust typestates. Every dispatch
//! method is written once with a 5-arm match, so the Python
//! wrapper classes never duplicate logic.

use std::collections::BTreeSet;
use std::ops::Range;
use std::sync::Arc;

use columnar_store::{CollectionView, ColumnKey, DataStore, DiscreteScalar, RowRef};

use crate::error::{Error, Result};
use crate::schema::Schema;
use crate::timestamp_slice::TimestampSlice;
use crate::timestamped::TimestampedView;
use crate::trajectory::TrajectoryView;
use crate::types::{TimestampTransform, Timestep};
use crate::{Complete, MaybeIncomplete, MaybeUnsorted, Quantized, Sorted};

/// The unified data holder for the entire PyO3 view hierarchy.
///
/// Only `PyTimestampedView` stores this enum. All child classes are
/// empty marker types accessing the root data via `PyRef::as_ref()` chains.
pub enum InnerView {
    Unsorted(TimestampedView<MaybeUnsorted>),
    Sorted(TimestampedView<Sorted>),
    MaybeIncomplete(TrajectoryView<MaybeIncomplete>),
    Complete(TrajectoryView<Complete>),
    Quantized(TrajectoryView<Quantized>),
}

// ---------------------------------------------------------------------------
// Clone
// ---------------------------------------------------------------------------

impl Clone for InnerView {
    fn clone(&self) -> Self {
        match self {
            InnerView::Unsorted(v) => InnerView::Unsorted(v.clone()),
            InnerView::Sorted(v) => InnerView::Sorted(v.clone()),
            InnerView::MaybeIncomplete(v) => InnerView::MaybeIncomplete(v.clone()),
            InnerView::Complete(v) => InnerView::Complete(v.clone()),
            InnerView::Quantized(v) => InnerView::Quantized(v.clone()),
        }
    }
}

// ---------------------------------------------------------------------------
// Helper macro — dispatch on all 5 variants, binding `v`
// ---------------------------------------------------------------------------

/// Invoke an expression on the inner value `v` for every variant.
macro_rules! dispatch_all {
    ($self:expr, |$v:ident| $body:expr) => {
        match $self {
            InnerView::Unsorted($v) => $body,
            InnerView::Sorted($v) => $body,
            InnerView::MaybeIncomplete($v) => $body,
            InnerView::Complete($v) => $body,
            InnerView::Quantized($v) => $body,
        }
    };
}

/// Invoke on trajectory variants only (MaybeIncomplete / Complete / Quantized).
/// Returns `Err` for Unsorted / Sorted.
macro_rules! dispatch_trajectory {
    ($self:expr, |$v:ident| $body:expr) => {
        match $self {
            InnerView::MaybeIncomplete($v) => $body,
            InnerView::Complete($v) => $body,
            InnerView::Quantized($v) => $body,
            InnerView::Unsorted(_) | InnerView::Sorted(_) => Err(Error::NotSorted),
        }
    };
}

// ---------------------------------------------------------------------------
// Accessors (all variants)
// ---------------------------------------------------------------------------

impl InnerView {
    pub fn as_quantized(&self) -> Option<&TrajectoryView<Quantized>> {
        match self {
            InnerView::Quantized(v) => Some(v),
            _ => None,
        }
    }

    pub(crate) fn len(&self) -> usize {
        dispatch_all!(self, |v| v.len())
    }

    pub(crate) fn schema(&self) -> &Arc<Schema> {
        dispatch_all!(self, |v| v.schema())
    }

    pub(crate) fn as_collection(&self) -> &CollectionView {
        dispatch_all!(self, |v| v.as_collection())
    }

    pub(crate) fn is_sorted(&self) -> bool {
        match self {
            InnerView::Unsorted(v) => v.is_sorted(),
            InnerView::Sorted(v) => v.is_sorted(),
            InnerView::MaybeIncomplete(v) => v.is_sorted(),
            InnerView::Complete(v) => v.is_sorted(),
            InnerView::Quantized(v) => v.is_sorted(),
        }
    }

    pub(crate) fn timestamp_key(&self) -> &ColumnKey {
        self.schema()
            .timestamp_key
            .as_ref()
            .expect("invariant: InnerView always wraps a view with a timestamp_key")
    }

    pub(crate) fn timestamps(&self) -> TimestampSlice<'_> {
        dispatch_all!(self, |v| v.timestamps())
    }

    pub(crate) fn timestamp_transform(&self) -> Option<TimestampTransform> {
        dispatch_all!(self, |v| v.timestamp_transform())
    }

    pub(crate) fn keys(&self) -> Vec<String> {
        self.as_collection()
            .keys()
            .into_iter()
            .map(|k| k.to_string())
            .collect()
    }

    // -----------------------------------------------------------------------
    // State transitions (all variants)
    // -----------------------------------------------------------------------

    /// The rows in ascending order. A trajectory keeps its declared timestep and drops
    /// its other guarantees, which a `SortedTimestampedView` does not give.
    pub(crate) fn sort(&self) -> Result<InnerView> {
        match self {
            InnerView::Unsorted(v) => Ok(InnerView::Sorted(v.sort()?)),
            InnerView::Sorted(v) => Ok(InnerView::Sorted(v.clone())),
            InnerView::MaybeIncomplete(_) | InnerView::Complete(_) | InnerView::Quantized(_) => {
                self.as_trajectory(None)
            }
        }
    }

    pub(crate) fn slice(&self, range: Range<usize>) -> Result<InnerView> {
        match self {
            InnerView::Unsorted(v) => Ok(InnerView::Unsorted(v.slice(range)?)),
            InnerView::Sorted(v) => Ok(InnerView::Sorted(v.slice(range)?)),
            InnerView::MaybeIncomplete(v) => Ok(InnerView::MaybeIncomplete(v.slice(range)?)),
            InnerView::Complete(v) => Ok(InnerView::Complete(v.slice(range)?)),
            InnerView::Quantized(v) => Ok(InnerView::Quantized(v.slice(range)?)),
        }
    }

    pub(crate) fn map_timestamps(&self, transform: TimestampTransform) -> Result<InnerView> {
        match self {
            InnerView::Unsorted(v) => Ok(InnerView::Unsorted(v.map_timestamps(transform))),
            InnerView::Sorted(v) => Ok(InnerView::Sorted(v.map_timestamps(transform)?)),
            InnerView::MaybeIncomplete(v) => {
                Ok(InnerView::MaybeIncomplete(v.map_timestamps(transform)?))
            }
            InnerView::Complete(v) => Ok(InnerView::Complete(v.map_timestamps(Some(transform))?)),
            InnerView::Quantized(v) => Ok(InnerView::Quantized(v.map_timestamps(transform)?)),
        }
    }

    pub(crate) fn select_indices(&self, indices: &[usize]) -> Result<InnerView> {
        match self {
            InnerView::Unsorted(v) => Ok(InnerView::Unsorted(v.select_indices(indices)?)),
            InnerView::Sorted(v) => Ok(InnerView::Unsorted(v.select_indices(indices)?)),
            InnerView::MaybeIncomplete(v) => Ok(InnerView::Unsorted(
                v.as_timestamped().select_indices(indices)?,
            )),
            InnerView::Complete(v) => Ok(InnerView::Unsorted(
                v.as_timestamped().select_indices(indices)?,
            )),
            InnerView::Quantized(v) => Ok(InnerView::Unsorted(
                v.as_timestamped().select_indices(indices)?,
            )),
        }
    }

    pub(crate) fn select_mask(&self, mask: &[bool]) -> Result<InnerView> {
        let new_collection = self.as_collection().select_mask(mask)?;
        Ok(self.downgrade_to_unsorted(new_collection))
    }

    pub(crate) fn select_ranges(&self, ranges: &[Range<usize>]) -> Result<InnerView> {
        let new_collection = self.as_collection().select_ranges(ranges)?;
        Ok(self.downgrade_to_unsorted(new_collection))
    }

    /// Restrict the columns to `keys` and the timestamp column.
    pub(crate) fn select_columns(&self, keys: &[ColumnKey]) -> Result<InnerView> {
        let mut keys = keys.to_vec();
        keys.push(self.timestamp_key().clone());
        let new_collection = self.as_collection().select_columns(&keys)?;
        let key_set: BTreeSet<ColumnKey> = keys.iter().cloned().collect();
        let new_schema = Arc::new(self.schema().select_keys(&key_set)?);
        let transform = self.timestamp_transform();
        self.rewrap_preserving_variant(new_collection, new_schema, transform)
    }

    pub(crate) fn partition_by(
        &self,
        keys: &[ColumnKey],
    ) -> Result<Vec<(Vec<DiscreteScalar>, InnerView)>> {
        let groups = self.as_collection().partition_by(keys)?;
        Ok(groups
            .into_iter()
            .map(|(scalars, collection)| (scalars, self.downgrade_to_unsorted(collection)))
            .collect())
    }

    pub(crate) fn partition_by_sorted(
        &self,
        keys: &[ColumnKey],
    ) -> Result<Vec<(Vec<DiscreteScalar>, InnerView)>> {
        let groups = self.as_collection().partition_by_sorted(keys)?;
        let schema = Arc::clone(self.schema());
        let transform = self.timestamp_transform();

        groups
            .into_iter()
            .map(|(scalars, collection)| {
                let inner =
                    self.rewrap_preserving_variant(collection, Arc::clone(&schema), transform)?;
                Ok((scalars, inner))
            })
            .collect()
    }

    pub(crate) fn to_store(&self) -> Result<Arc<DataStore>> {
        match self {
            InnerView::Unsorted(v) => v.to_store(),
            InnerView::Sorted(v) => v.to_store(),
            InnerView::MaybeIncomplete(v) => v.as_timestamped().to_store(),
            InnerView::Complete(v) => v.as_timestamped().to_store(),
            InnerView::Quantized(v) => v.as_timestamped().to_store(),
        }
    }

    // -----------------------------------------------------------------------
    // Trajectory methods (MaybeIncomplete / Complete / Quantized only)
    // -----------------------------------------------------------------------

    pub(crate) fn is_complete(&self) -> Result<bool> {
        dispatch_trajectory!(self, |v| Ok(v.is_complete()))
    }

    pub(crate) fn is_quantized(&self) -> Result<bool> {
        dispatch_trajectory!(self, |v| Ok(v.is_quantized()))
    }

    pub(crate) fn timestep(&self) -> Result<Timestep> {
        dispatch_trajectory!(self, |v| v.timestep())
    }

    pub(crate) fn interpolated_length(&self, timestep: Option<Timestep>) -> Result<usize> {
        dispatch_trajectory!(self, |v| v.interpolated_length(timestep))
    }

    pub(crate) fn interpolate(&self, timestep: Option<Timestep>) -> Result<InnerView> {
        match self {
            InnerView::MaybeIncomplete(v) => Ok(InnerView::Complete(v.interpolate(timestep)?)),
            InnerView::Complete(v) => Ok(InnerView::Complete(v.interpolate(timestep)?)),
            InnerView::Quantized(v) => Ok(InnerView::Complete(
                v.to_maybe_incomplete().interpolate(timestep)?,
            )),
            InnerView::Unsorted(_) | InnerView::Sorted(_) => Err(Error::NotSorted),
        }
    }

    pub(crate) fn quantize(&self) -> Result<InnerView> {
        match self {
            InnerView::MaybeIncomplete(v) => Ok(InnerView::Quantized(v.quantize()?)),
            InnerView::Complete(v) => Ok(InnerView::Quantized(v.to_maybe_incomplete().quantize()?)),
            InnerView::Quantized(v) => Ok(InnerView::Quantized(v.clone())),
            InnerView::Unsorted(_) | InnerView::Sorted(_) => Err(Error::NotSorted),
        }
    }

    pub(crate) fn sample(&self, timestamps: &[f64]) -> Result<InnerView> {
        match self {
            InnerView::MaybeIncomplete(v) => Ok(InnerView::MaybeIncomplete(v.sample(timestamps)?)),
            InnerView::Complete(v) => Ok(InnerView::MaybeIncomplete(v.sample(timestamps)?)),
            InnerView::Quantized(v) => Ok(InnerView::MaybeIncomplete(v.sample(timestamps)?)),
            InnerView::Unsorted(_) | InnerView::Sorted(_) => Err(Error::NotSorted),
        }
    }

    pub(crate) fn slice_at_float(&self, start: f64, stop: f64) -> Result<InnerView> {
        match self {
            InnerView::MaybeIncomplete(v) => {
                Ok(InnerView::MaybeIncomplete(v.slice_at(start, stop)?))
            }
            InnerView::Complete(v) => Ok(InnerView::Complete(v.slice_at(start, stop)?)),
            InnerView::Quantized(_) | InnerView::Unsorted(_) | InnerView::Sorted(_) => {
                Err(Error::NotSorted)
            }
        }
    }

    pub(crate) fn instance(&self, index: usize) -> Result<RowRef<'_>> {
        Ok(self.as_collection().row(index)?)
    }

    pub(crate) fn time_range(&self, start: f64, stop: f64) -> Result<std::ops::Range<usize>> {
        match self {
            InnerView::Sorted(v) => v.time_range(start, stop),
            InnerView::MaybeIncomplete(v) => v.as_timestamped().time_range(start, stop),
            InnerView::Complete(v) => v.as_timestamped().time_range(start, stop),
            InnerView::Quantized(v) => v.as_timestamped().time_range(start, stop),
            InnerView::Unsorted(_) => Err(Error::NotSorted),
        }
    }

    pub(crate) fn slice_window(&self, start: f64, stop: f64) -> Result<InnerView> {
        match self {
            InnerView::Sorted(v) => Ok(InnerView::Sorted(v.slice_window(start, stop)?)),
            InnerView::MaybeIncomplete(v) => {
                let range = v.as_timestamped().time_range(start, stop)?;
                Ok(InnerView::MaybeIncomplete(v.slice(range)?))
            }
            InnerView::Complete(v) => {
                let range = v.as_timestamped().time_range(start, stop)?;
                Ok(InnerView::Complete(v.slice(range)?))
            }
            InnerView::Quantized(v) => {
                let range = v.as_timestamped().time_range(start, stop)?;
                Ok(InnerView::Quantized(v.slice(range)?))
            }
            InnerView::Unsorted(_) => Err(Error::NotSorted),
        }
    }

    /// The rows as a trajectory without further guarantees. `None` keeps the timestep
    /// that was declared for a trajectory.
    pub(crate) fn as_trajectory(&self, timestep: Option<Timestep>) -> Result<InnerView> {
        let trajectory = match self {
            InnerView::Unsorted(_) => return Err(Error::NotSorted),
            InnerView::Sorted(v) => TrajectoryView::new(v.clone()),
            InnerView::MaybeIncomplete(v) => v.clone(),
            InnerView::Complete(v) => v.to_maybe_incomplete(),
            InnerView::Quantized(v) => v.to_maybe_incomplete(),
        };
        Ok(InnerView::MaybeIncomplete(match timestep {
            Some(ts) => TrajectoryView::with_timestep(trajectory.as_timestamped().clone(), ts)?,
            None => trajectory,
        }))
    }

    // -----------------------------------------------------------------------
    // Complete-specific (error on non-Complete/Quantized)
    // -----------------------------------------------------------------------

    pub(crate) fn grid_transform(&self) -> Result<TimestampTransform> {
        match self {
            InnerView::Complete(v) => v.grid_transform(),
            InnerView::Quantized(_) => {
                // Quantized implies Complete — extract grid_transform via Complete
                let complete = self.as_complete()?;
                complete.grid_transform()
            }
            _ => Err(Error::NotQuantizable),
        }
    }

    pub(crate) fn map_timestamps_to_grid(&self) -> Result<InnerView> {
        match self {
            InnerView::Complete(v) => Ok(InnerView::Complete(v.map_timestamps(None)?)),
            InnerView::Quantized(_) => {
                let complete = self.as_complete()?;
                Ok(InnerView::Complete(complete.map_timestamps(None)?))
            }
            _ => Err(Error::NotQuantizable),
        }
    }

    pub(crate) fn try_quantize(&self) -> Result<InnerView> {
        match self {
            InnerView::Complete(v) => Ok(InnerView::Quantized(v.try_quantize()?)),
            InnerView::Quantized(v) => Ok(InnerView::Quantized(v.clone())),
            _ => Err(Error::NotQuantizable),
        }
    }

    // -----------------------------------------------------------------------
    // Quantized-specific (error on non-Quantized)
    // -----------------------------------------------------------------------

    pub(crate) fn start_timestamp(&self) -> Result<i64> {
        match self {
            InnerView::Quantized(v) => Ok(v.start_timestamp()),
            _ => Err(Error::NotQuantizable),
        }
    }

    pub(crate) fn end_timestamp(&self) -> Result<i64> {
        match self {
            InnerView::Quantized(v) => Ok(v.end_timestamp()),
            _ => Err(Error::NotQuantizable),
        }
    }

    pub(crate) fn at(&self, timestamp: i64) -> Result<RowRef<'_>> {
        match self {
            InnerView::Quantized(v) => v.at(timestamp),
            _ => Err(Error::NotQuantizable),
        }
    }

    pub(crate) fn slice_at_int(&self, start: i64, stop: i64) -> Result<InnerView> {
        match self {
            InnerView::Quantized(v) => Ok(InnerView::Quantized(v.slice_at(start, stop)?)),
            _ => Err(Error::NotQuantizable),
        }
    }

    // -----------------------------------------------------------------------
    // Internal helpers
    // -----------------------------------------------------------------------

    /// Wrap a new CollectionView as Unsorted, preserving schema and transform.
    /// Used by downgrading operations (select_mask, select_ranges, partition_by).
    fn downgrade_to_unsorted(&self, collection: CollectionView) -> InnerView {
        let schema = Arc::clone(self.schema());
        let transform = self.timestamp_transform();
        let mut view = TimestampedView::<MaybeUnsorted>::from_inner_unchecked(collection, schema);
        if let Some(t) = transform {
            view = view.map_timestamps(t);
        }
        InnerView::Unsorted(view)
    }

    /// Reconstruct the same variant around a new `CollectionView`.
    ///
    /// Used by self-preserving operations (`select_columns`, `partition_by_sorted`)
    /// that change column visibility or split rows without altering sort order or
    /// completeness guarantees.
    fn rewrap_preserving_variant(
        &self,
        collection: CollectionView,
        schema: Arc<Schema>,
        transform: Option<TimestampTransform>,
    ) -> Result<InnerView> {
        let sorted = || {
            TimestampedView::<Sorted>::from_inner_with_transform(
                collection.clone(),
                Arc::clone(&schema),
                transform,
            )
        };
        Ok(match self {
            InnerView::Unsorted(_) => {
                let mut v =
                    TimestampedView::<MaybeUnsorted>::from_inner_unchecked(collection, schema);
                if let Some(t) = transform {
                    v = v.map_timestamps(t);
                }
                InnerView::Unsorted(v)
            }
            InnerView::Sorted(_) => InnerView::Sorted(sorted()?),
            InnerView::MaybeIncomplete(v) => {
                InnerView::MaybeIncomplete(TrajectoryView::<MaybeIncomplete>::from_inner_unchecked(
                    sorted()?,
                    v.timestep_override(),
                ))
            }
            InnerView::Complete(v) => InnerView::Complete(
                TrajectoryView::<Complete>::from_inner_unchecked(sorted()?, v.timestep_override()),
            ),
            InnerView::Quantized(v) => InnerView::Quantized(
                TrajectoryView::<Quantized>::from_inner_unchecked(sorted()?, v.timestep_override()),
            ),
        })
    }

    /// Reinterpret as `TrajectoryView<Complete>` (for Quantized grid_transform path).
    fn as_complete(&self) -> Result<TrajectoryView<Complete>> {
        match self {
            InnerView::Complete(v) => Ok(v.clone()),
            InnerView::Quantized(v) => Ok(TrajectoryView::<Complete>::from_inner_unchecked(
                v.as_timestamped().clone(),
                v.timestep_override(),
            )),
            _ => Err(Error::NotQuantizable),
        }
    }
}
