use std::marker::PhantomData;
use std::ops::Range;
use std::sync::Arc;

use ndarray::{CowArray, IxDyn};
use rayon::prelude::*;

use columnar_store::{
    CollectionView, Column, ColumnBuffer, ColumnElement, ColumnKey, ColumnSlice, ColumnWriter,
    DataStore, DiscreteScalar, F64, RowRef, TypedKey,
};

use crate::error::{Error, Result};
use crate::inference::{infer_timestep, miscounted_spacing};
use crate::interpolation::{select_rows_view, selected_slice};
use crate::schema::Schema;
use crate::timestamp_slice::TimestampSlice;
use crate::timestamped::TimestampedView;
use crate::types::{TimestampTransform, Timestep};
use crate::utils;
use crate::{Complete, MaybeIncomplete, Quantized, Sorted};

/// A TimestampedView representing a single-animal trajectory.
///
/// TrajectoryView **always wraps sorted data** (`TimestampedView<Sorted>`).
/// The type parameter `CompleteState` encodes whether the data is uniformly sampled:
/// - `TrajectoryView<MaybeIncomplete>`: Completeness unknown, may have gaps
/// - `TrajectoryView<Complete>`: Guaranteed uniformly sampled at timestep
///
/// Use `interpolate()` to transition from `MaybeIncomplete` to `Complete`.
#[derive(Clone, Debug)]
pub struct TrajectoryView<CompleteState = MaybeIncomplete> {
    inner: TimestampedView<Sorted>,
    /// The timestep that the rows are known to have, where the schema declares none or
    /// one that differs by float rounding.
    timestep_override: Option<RawTimestep>,
    _marker: PhantomData<CompleteState>,
}

/// A spacing of the raw timestamps, like the schema's timestep.
#[derive(Clone, Copy, Debug)]
pub(crate) enum RawTimestep {
    /// Given by the caller or the schema.
    Declared(Timestep),
    /// Inferred from the timestamps. A complete view carries the one it was
    /// completed at.
    Inferred(Timestep),
}

impl RawTimestep {
    fn value(self) -> Timestep {
        let (Self::Declared(timestep) | Self::Inferred(timestep)) = self;
        timestep
    }

    fn is_inferred(self) -> bool {
        matches!(self, Self::Inferred(_))
    }
}

/// Express a spacing of the view's effective timestamps on its raw timestamps.
fn raw_from_effective(view: &TimestampedView<Sorted>, timestep: Timestep) -> Timestep {
    match view.timestamp_transform() {
        Some(transform) => timestep.unscaled(transform.scale),
        None => timestep,
    }
}

/// Rows of a grid spaced by `timestep` from the first of `timestamps` to the last.
///
/// `inferred` tells [`Error::InvalidTimestep`] where the timestep comes from.
fn grid_length(timestamps: &TimestampSlice<'_>, timestep: f64, inferred: bool) -> Result<usize> {
    timestamps.check_finite()?;
    let first = timestamps.get(0).ok_or(Error::Empty)?;
    let last = timestamps.get(timestamps.len() - 1).ok_or(Error::Empty)?;
    let duration = last - first;
    let len: f64 = 1.0 + duration / timestep;
    let is_single_row = len.round() == 1.0;
    if !utils::is_whole(len, timestamps.grid_tolerance(timestep)) || is_single_row && last > first {
        return Err(Error::InvalidTimestep {
            timestep,
            duration,
            inferred,
        });
    }
    // An inferred timestep is the spacing of the timestamps.
    if !inferred && let Some(spacing) = miscounted_spacing(timestamps, timestep, len.round() - 1.0)
    {
        return Err(Error::ImpreciseTimestep { timestep, spacing });
    }
    Ok(len.round() as usize)
}

/// The first value and the first one that differs from it.
fn two_values<T: Copy + PartialEq>(values: &CowArray<'_, T, IxDyn>) -> Option<[T; 2]> {
    let first = *values.first()?;
    let other = values.iter().find(|&&value| value != first)?;
    Some([first, *other])
}

// --- Common methods available regardless of complete state ---

impl<CompleteState> TrajectoryView<CompleteState> {
    // --- Read-only delegates ---

    pub fn len(&self) -> usize {
        self.inner.len()
    }

    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    pub fn schema(&self) -> &Arc<Schema> {
        self.inner.schema()
    }

    pub fn as_timestamped(&self) -> &TimestampedView<Sorted> {
        &self.inner
    }

    pub fn as_collection(&self) -> &CollectionView {
        self.inner.as_collection()
    }

    pub fn timestamps(&self) -> TimestampSlice<'_> {
        self.inner.timestamps()
    }

    /// Returns raw underlying timestamps (zero-copy, no transform).
    pub fn raw_timestamps(&self) -> ColumnSlice<'_, F64> {
        self.inner.raw_timestamps()
    }

    /// Always true for TrajectoryView (wraps `TimestampedView<Sorted>`).
    pub fn is_sorted(&self) -> bool {
        true
    }

    // --- Convenience delegates (from CollectionView) ---

    /// Access row by index. Delegates to as_collection().row(index).
    pub fn instance(&self, index: usize) -> Result<RowRef<'_>> {
        Ok(self.as_collection().row(index)?)
    }

    /// Get typed column slice. Delegates to as_collection().column(key).
    pub fn column<T: ColumnElement>(&self, key: &TypedKey<T>) -> Result<ColumnSlice<'_, T>> {
        Ok(self.as_collection().column(key)?)
    }

    /// Iterator over all rows.
    pub fn instances(&self) -> impl Iterator<Item = RowRef<'_>> {
        self.as_collection().rows()
    }

    // --- Timestep (read-only) ---

    /// Spacing of the effective timestamps: the one the rows were completed at > schema >
    /// inferred from the effective timestamps.
    ///
    /// The first two give the spacing of the raw timestamps. An active
    /// timestamp transform scales it: a raw 0.2 under a transform with scale 5.0 is
    /// an effective `Integer(1)`.
    pub fn timestep(&self) -> Result<Timestep> {
        match (self.known_timestep(), self.timestamp_transform()) {
            (Some(raw), Some(transform)) => Ok(raw.value().scaled(transform.scale)),
            (Some(raw), None) => Ok(raw.value()),
            (None, _) => infer_timestep(&self.timestamps()),
        }
    }

    /// The raw timestep that the rows were completed at, or that the schema declares.
    fn known_timestep(&self) -> Option<RawTimestep> {
        let declared = self.schema().timestep.map(RawTimestep::Declared);
        self.timestep_override.or(declared)
    }

    /// Spacing on the raw timestamps, the axis interpolation works on: requested >
    /// [`known_timestep`](Self::known_timestep) > inferred from the effective timestamps.
    fn raw_timestep(&self, requested: Option<Timestep>) -> Result<RawTimestep> {
        let requested = requested.map(RawTimestep::Declared);
        match requested.or(self.known_timestep()) {
            Some(known) => Ok(known),
            None => {
                self.raw_timestamp_slice().check_finite()?;
                let effective = infer_timestep(&self.timestamps())?;
                Ok(RawTimestep::Inferred(raw_from_effective(
                    &self.inner,
                    effective,
                )))
            }
        }
    }

    /// Expected length after interpolation to given timestep.
    /// Uses raw timestamps (interpolation works on raw data).
    pub fn interpolated_length(&self, timestep: Option<Timestep>) -> Result<usize> {
        let timestep = timestep.map(Timestep::validated).transpose()?;
        if self.len() < 2 {
            return Ok(self.len());
        }
        self.checked_grid_length(timestep, self.raw_timestep(timestep)?)
    }

    /// The timestamps without the transform.
    fn raw_timestamp_slice(&self) -> TimestampSlice<'_> {
        TimestampSlice::new(self.raw_timestamps())
    }

    /// The schema of rows that are complete at a raw `timestep`. It declares a timestep
    /// that the caller chose. An inferred one only replaces a declared one.
    fn schema_at(&self, timestep: RawTimestep) -> Result<Arc<Schema>> {
        let schema = self.schema();
        let declared = schema.timestep;
        if declared == Some(timestep.value()) || declared.is_none() && timestep.is_inferred() {
            return Ok(Arc::clone(schema));
        }
        Ok(Arc::new(schema.timestep(timestep.value())?))
    }

    /// [`grid_length`] of the raw timestamps.
    fn raw_grid_length(&self, timestep: RawTimestep) -> Result<usize> {
        grid_length(
            &self.raw_timestamp_slice(),
            timestep.value().validated()?.as_f64(),
            timestep.is_inferred(),
        )
    }

    /// [`raw_grid_length`](Self::raw_grid_length) at the [`raw_timestep`](Self::raw_timestep)
    /// for `requested`. A declared timestep that is not requested has to use every row.
    fn checked_grid_length(
        &self,
        requested: Option<Timestep>,
        timestep: RawTimestep,
    ) -> Result<usize> {
        let len = self.raw_grid_length(timestep)?;
        if requested.is_none()
            && let RawTimestep::Declared(declared) = timestep
        {
            self.check_every_row_is_used(declared)?;
        }
        Ok(len)
    }

    /// Returns [`Error::DeclaredTimestepLeavesOutRow`] where an interpolation to the
    /// `declared` raw timestep does not use every row.
    fn check_every_row_is_used(&self, declared: Timestep) -> Result<()> {
        let timestep = declared.as_f64();
        match self.raw_timestamp_slice().first_row_left_out(timestep) {
            Some((row, timestamp)) => Err(Error::DeclaredTimestepLeavesOutRow {
                timestep,
                row,
                timestamp,
            }),
            None => Ok(()),
        }
    }

    // --- Internal helpers ---

    /// Check that the raw timestamps are spaced by `timestep`, with no row missing.
    /// A single row needs no timestep.
    fn is_complete_at(&self, timestep: Option<RawTimestep>) -> bool {
        self.len() <= 1
            || timestep.is_some_and(|timestep| {
                self.raw_timestamp_slice()
                    .is_uniform_grid(timestep.value().as_f64())
            })
    }

    /// Check if a requested raw timestep is the declared one, or none is requested.
    fn timestep_matches(&self, timestep: Option<Timestep>) -> bool {
        timestep.is_none_or(|requested| {
            matches!(self.known_timestep(), Some(RawTimestep::Declared(own)) if own == requested)
        })
    }

    /// Check if the effective timestamps are consecutive integers at a timestep of 1.
    fn compute_is_quantized(&self) -> bool {
        self.timestep() == Ok(Timestep::Integer(1))
            && self.timestamps().first_off_integers().is_none()
    }

    /// Get the current timestamp transform (if any).
    pub fn timestamp_transform(&self) -> Option<TimestampTransform> {
        self.inner.timestamp_transform()
    }

    /// The same rows without a completeness guarantee, and without the timestep that
    /// was inferred to complete them.
    pub(crate) fn to_maybe_incomplete(&self) -> TrajectoryView<MaybeIncomplete> {
        TrajectoryView::<MaybeIncomplete>::from_inner_unchecked(
            self.inner.clone(),
            self.timestep_override
                .filter(|timestep| !timestep.is_inferred()),
        )
    }

    /// Returns the override of the raw timestep (if any).
    #[cfg(feature = "python")]
    pub(crate) fn timestep_override(&self) -> Option<RawTimestep> {
        self.timestep_override
    }
}

// --- Methods specific to MaybeIncomplete ---

impl TrajectoryView<MaybeIncomplete> {
    /// Construct from a sorted TimestampedView.
    pub fn new(view: TimestampedView<Sorted>) -> Self {
        Self {
            inner: view,
            timestep_override: None,
            _marker: PhantomData,
        }
    }

    /// Construct with an explicit timestep, the spacing of `view.timestamps()`. The schema
    /// of the trajectory declares it.
    ///
    /// Returns [`Error::TimestepNotPositive`] where the timestep, or its value on the
    /// raw timestamps, is not positive and finite.
    pub fn with_timestep(view: TimestampedView<Sorted>, timestep: Timestep) -> Result<Self> {
        let raw = raw_from_effective(&view, timestep.validated()?);
        let schema = Arc::new(view.schema().timestep(raw)?);
        Ok(Self::new(view.with_schema(schema)))
    }

    /// Internal constructor for creating MaybeIncomplete view.
    pub(crate) fn from_inner_unchecked(
        inner: TimestampedView<Sorted>,
        timestep_override: Option<RawTimestep>,
    ) -> Self {
        Self {
            inner,
            timestep_override,
            _marker: PhantomData,
        }
    }

    /// Is the trajectory uniformly sampled at its timestep?
    pub fn is_complete(&self) -> bool {
        self.is_complete_at(self.raw_timestep(None).ok())
    }

    /// Check if data could be converted to Quantized without interpolation.
    pub fn is_quantized(&self) -> bool {
        self.compute_is_quantized()
    }

    /// Slice by row range. Returns MaybeIncomplete (slicing may break completeness).
    pub fn slice(&self, range: Range<usize>) -> Result<TrajectoryView<MaybeIncomplete>> {
        Ok(TrajectoryView::<MaybeIncomplete> {
            inner: self.inner.slice(range)?,
            timestep_override: self.timestep_override,
            _marker: PhantomData,
        })
    }

    /// Apply a timestamp transform (lazy, O(1)).
    /// Delegates to inner TimestampedView.
    pub fn map_timestamps(&self, transform: TimestampTransform) -> Result<Self> {
        Ok(Self {
            inner: self.inner.map_timestamps(transform)?,
            timestep_override: self.timestep_override,
            _marker: PhantomData,
        })
    }

    /// Verify every requested timestamp lies inside `[first, last]` of the
    /// existing data, within the grid tolerance at both ends. NaN lies outside.
    fn check_timestamps_in_range(&self, new_timestamps: &[f64]) -> Result<()> {
        let ts = self.timestamps();
        let first = ts.get(0).ok_or(Error::Empty)?;
        let last = ts.get(ts.len() - 1).ok_or(Error::Empty)?;
        let find_outside = |slack: f64| {
            new_timestamps
                .iter()
                .find(|&&t| t.is_nan() || t < first - slack || t > last + slack)
        };
        // The timestep may have to be inferred from every row.
        if find_outside(0.0).is_none() {
            return Ok(());
        }
        let slack = self.timestep().map_or(0.0, |timestep| {
            let timestep = timestep.as_f64();
            ts.grid_tolerance(timestep) * timestep
        });
        match find_outside(slack) {
            Some(&value) => Err(Error::OutOfInterval {
                argument: "timestamps",
                value,
                min: first,
                max: last,
            }),
            None => Ok(()),
        }
    }

    /// Sample at arbitrary effective timestamps (via linear interpolation).
    /// Preserves the timestamp transform.
    /// Supports N-D columns (interpolates independently for each element).
    /// Rows are returned in ascending timestamp order.
    pub fn sample(&self, new_timestamps: &[f64]) -> Result<TrajectoryView<MaybeIncomplete>> {
        self.check_timestamps_in_range(new_timestamps)?;
        let raw = self.raw_timestamps();
        let first = *raw.get(0).ok_or(Error::Empty)?;
        let last = *raw.get(raw.len() - 1).ok_or(Error::Empty)?;
        let transform = self.timestamp_transform();
        let mut raw_timestamps: Vec<f64> = new_timestamps
            .iter()
            .map(|&t| transform.map_or(t, |transform| transform.apply_inverse(t)))
            // `f64::clamp` panics where a stored timestamp is NaN.
            .map(|t| match t {
                t if t < first => first,
                t if t > last => last,
                t => t,
            })
            .collect();
        raw_timestamps.sort_by(f64::total_cmp);
        let tolerance = TimestampSlice::new(raw).float_rounding();
        let store = self.build_resampled_store(&raw_timestamps, tolerance)?;
        let new_tv = TimestampedView::<Sorted>::from_inner_with_transform(
            CollectionView::new(Arc::new(store)),
            Arc::clone(self.inner.schema()),
            transform,
        )?;
        Ok(TrajectoryView::<MaybeIncomplete>::from_inner_unchecked(
            new_tv,
            self.timestep_override,
        ))
    }

    /// Resample to uniform grid with given (or declared, or inferred) raw timestep.
    /// Returns a Complete trajectory. Preserves the timestamp transform.
    ///
    /// Only a given timestep may leave out rows. Returns
    /// [`Error::DeclaredTimestepLeavesOutRow`] where a declared one does.
    pub fn interpolate(&self, timestep: Option<Timestep>) -> Result<TrajectoryView<Complete>> {
        let timestep = timestep.map(Timestep::validated).transpose()?;
        let raw_timestep = self.raw_timestep(timestep);
        let known = raw_timestep.as_ref().ok().copied();
        // Fast path: already complete at requested timestep
        if self.timestep_matches(timestep) && self.is_complete_at(known) {
            return Ok(TrajectoryView::<Complete>::from_inner_unchecked(
                self.inner.clone(),
                known,
            ));
        }
        let raw_timestep = raw_timestep?;
        let target_len = self.checked_grid_length(timestep, raw_timestep)?;
        self.fill_gaps(raw_timestep, target_len)
    }

    /// Resample like [`interpolate`](Self::interpolate) to a raw `timestep` that the
    /// caller inferred, for example from several trajectories. Shares the rows where
    /// they are complete at `timestep`, declared or not.
    ///
    /// The errors name the timestep as inferred. Returns
    /// [`Error::InferredTimestepTooSmall`] where filling adds more than 1 GiB.
    pub fn interpolate_inferred(&self, timestep: Timestep) -> Result<TrajectoryView<Complete>> {
        let timestep = RawTimestep::Inferred(timestep.validated()?);
        if self.is_complete_at(Some(timestep)) {
            let rows = self.inner.clone().with_schema(self.schema_at(timestep)?);
            return Ok(TrajectoryView::<Complete>::from_inner_unchecked(
                rows,
                Some(timestep),
            ));
        }
        self.fill_gaps(timestep, self.raw_grid_length(timestep)?)
    }

    /// Convert to `Quantized`. Preserves absolute offsets — the resulting
    /// effective timestamps are exactly the input's integer step-1 grid,
    /// not a normalised `[0, 1, 2, …]`.
    ///
    /// Two possible outcomes:
    ///
    /// - **Already integer step-1 in effective space** (e.g. `[0, 1, 2, 3]`
    ///   or `[100, 101, 102]`, or any view whose existing transform already
    ///   produces integer effective timestamps). Cheap wrap — no copy, no
    ///   new transform.
    ///
    /// - **Incomplete or non-step-1 data** (e.g. `[1.0, 2.0, 4.0, 5.0]` with
    ///   a gap at 3). Re-interpolates to a grid of effective step 1 from the first
    ///   effective timestamp to the last and keeps the transform. Returns
    ///   [`Error::TimestampNotWhole`] unless both are integers, for example for
    ///   `[0.3, 1.3, 2.3]` or `[0.0, 1.0, 2.5]`.
    ///
    /// `[0.3, 1.3, 2.3]` is not shifted to effective `[0, 1, 2]`: trajectories that
    /// are aligned by their timestamps need one common shift. The caller chooses it
    /// and calls `map_timestamps(grid(chosen_offset, raw_timestep))` first.
    ///
    /// Returns [`Error::DeclaredTimestepLeavesOutRow`] where the declared timestep is an
    /// effective 1 and does not use every row.
    pub fn quantize(&self) -> Result<TrajectoryView<Quantized>> {
        // Already integer step-1 in effective space — cheap wrap, no copy.
        if self.compute_is_quantized() {
            return Ok(TrajectoryView::<Quantized>::from_integer_grid(
                self.inner.clone(),
            ));
        }
        // The grid starts at the first timestamp and ends at the last one. The caller
        // chose no timestep: a schema without one stays without one.
        let raw_step = raw_from_effective(&self.inner, Timestep::Integer(1)).validated()?;
        let timestamps = self.timestamps();
        timestamps.check_finite()?;
        timestamps.check_whole_ends()?;
        let target_len = grid_length(&timestamps, 1.0, false)?;
        if let Some(RawTimestep::Declared(declared)) = self.known_timestep()
            && self.timestep() == Ok(Timestep::Integer(1))
        {
            self.check_every_row_is_used(declared)?;
        }
        self.resample_to_grid(RawTimestep::Inferred(raw_step), target_len)?
            .try_quantize()
    }

    /// Slice by time range [start, stop] (closed interval, both inclusive).
    /// Selects existing timestamps within the range. No interpolation.
    /// Note: `start` and `stop` are in the transformed timestamp space (if transform is active).
    pub fn slice_at(&self, start: f64, stop: f64) -> Result<TrajectoryView<MaybeIncomplete>> {
        self.slice(self.inner.time_range(start, stop)?)
    }

    /// Refuse to fill at an inferred `timestep` where the resampled store grows
    /// beyond the limit of [`crate::interpolation::exceeds_added_bytes_limit`].
    fn check_inferred_fill(&self, timestep: f64, target_rows: usize) -> Result<()> {
        let collection = self.as_collection();
        let columns = collection
            .keys()
            .into_iter()
            .map(|key| collection.store().column(key))
            .collect::<columnar_store::Result<Vec<_>>>()?;
        let rows = self.len();
        if crate::interpolation::exceeds_added_bytes_limit(columns, rows, target_rows) {
            return Err(Error::InferredTimestepTooSmall {
                timestep,
                rows,
                target_rows,
            });
        }
        Ok(())
    }

    /// Resample to `target_len` rows at a raw `timestep`. An inferred one may not add
    /// more than 1 GiB.
    fn fill_gaps(
        &self,
        timestep: RawTimestep,
        target_len: usize,
    ) -> Result<TrajectoryView<Complete>> {
        if timestep.is_inferred() {
            self.check_inferred_fill(timestep.value().as_f64(), target_len)?;
        }
        self.resample_to_grid(timestep, target_len)
    }

    /// Resample to `target_len` rows from the first to the last raw timestamp.
    fn resample_to_grid(
        &self,
        timestep: RawTimestep,
        target_len: usize,
    ) -> Result<TrajectoryView<Complete>> {
        let raw_step = timestep.value().as_f64();
        let timestamps = self.raw_timestamps();
        let start = *timestamps.get(0).ok_or(Error::Empty)?;
        let stop = *timestamps.get(timestamps.len() - 1).ok_or(Error::Empty)?;

        let mut new_timestamps: Vec<f64> = (0..target_len)
            .map(|i| start + i as f64 * raw_step)
            .collect();
        // Ensure last timestamp matches exactly
        if let Some(last) = new_timestamps.last_mut() {
            *last = stop;
        }

        // We generated new_timestamps from a linspace — guaranteed sorted
        let tolerance = TimestampSlice::new(timestamps).grid_tolerance(raw_step) * raw_step;
        let store = self.build_resampled_store(&new_timestamps, tolerance)?;
        let schema = self.schema_at(timestep)?;
        let new_tv = TimestampedView::<Sorted>::from_inner_with_transform(
            CollectionView::new(schema.describe(Arc::new(store))),
            schema,
            self.timestamp_transform(),
        )?;
        Ok(TrajectoryView::<Complete>::from_inner_unchecked(
            new_tv,
            Some(timestep),
        ))
    }

    /// Two different individuals in the identity column `key`, as a message names them.
    ///
    /// Only the rows of this view count. The store of a partition has the rows of the
    /// others too.
    fn two_identities(&self, key: &ColumnKey) -> Result<Option<[String; 2]>> {
        let rows = self.as_collection();
        let selector = rows.selector();
        let column = rows.store().column(key)?;
        let identities = match column {
            Column::I64(_) => {
                let ids = select_rows_view(column.as_i64_view()?, selector);
                two_values(&ids).map(|ids| ids.map(DiscreteScalar::I64))
            }
            Column::Categorical { .. } if column.ndim() == 1 => {
                let codes = select_rows_view(column.as_u8_view()?, selector);
                two_values(&codes).map(|codes| codes.map(DiscreteScalar::Categorical))
            }
            _ => None,
        };
        let dtype = self.schema().dtype_for(key)?;
        Ok(identities.map(|ids| ids.map(|id| dtype.describe_value(&id))))
    }

    /// Build a resampled DataStore at the given raw timestamps, in ascending order.
    /// One within `tolerance` of a recorded timestamp stands for the same row.
    ///
    /// Handles identity checks, per-column interpolation (parallel), and
    /// identity replication. Of rows that share a timestamp, the last one counts. The
    /// store keeps the metadata of the source. Callers are responsible for wrapping the
    /// result in the appropriate type-state view.
    fn build_resampled_store(&self, new_timestamps: &[f64], tolerance: f64) -> Result<DataStore> {
        if self.is_empty() {
            return Err(Error::Empty);
        }

        let identity_key = self.schema().identity_key.as_ref();
        if let Some(key) = identity_key
            && let Some(identities) = self.two_identities(key)?
        {
            return Err(Error::MultipleIdentities {
                key: key.clone(),
                identities,
            });
        }

        let rows = self.inner.last_rows_by_timestamp()?;
        let (source, selector) = (rows.store(), rows.selector());
        let store_len = source.len();
        let policy = source.mmap_policy();

        let store_schema = self.inner.schema().store_schema().clone();
        let timestamp_key = self.inner.timestamp_key().clone();

        // Zero-copy old_timestamps from raw store data
        let ts_view = source.column(&timestamp_key)?.as_f64_view()?;
        let old_ts_cow = select_rows_view(ts_view, selector);
        let old_ts_slice = selected_slice(&old_ts_cow);

        let mut store = DataStore::new(store_schema)
            .with_extra_metadata(source.extra_metadata().clone())
            .with_mmap_policy(policy.cloned());

        // Add timestamp column
        let ts_col = {
            let mut buf = ColumnBuffer::<f64>::new(&[new_timestamps.len()], policy)?;
            buf.extend_from_slice(new_timestamps)?;
            buf.into_column(ndarray::IxDyn(&[new_timestamps.len()]))?
        };
        store = store.with_column(&timestamp_key, ts_col)?;

        // Interpolate each column (parallel, per-column scan)
        let resample_keys: Vec<&ColumnKey> = rows
            .keys()
            .into_iter()
            .filter(|key| **key != timestamp_key && Some(*key) != identity_key)
            .collect();

        let resampled_columns: Vec<Result<(ColumnKey, Column)>> = resample_keys
            .par_iter()
            .map(|key| {
                let col = source.column(key)?;
                let resampled = crate::interpolation::resample_column_scan(
                    col,
                    selector,
                    store_len,
                    old_ts_slice,
                    new_timestamps,
                    tolerance,
                    policy,
                )?;
                Ok(((*key).clone(), resampled))
            })
            .collect();

        for result in resampled_columns {
            let (key, col) = result?;
            store = store.with_column(&key, col)?;
        }

        if let Some(id_key) = identity_key {
            let id_col = source.column(id_key)?;
            let n = new_timestamps.len();
            let repeated = crate::interpolation::repeat_first_row(id_col, selector, store_len, n)?;
            store = store.with_column(id_key, repeated)?;
        }

        Ok(store)
    }
}

// --- Methods specific to Complete ---

impl TrajectoryView<Complete> {
    /// Internal constructor for creating Complete view.
    pub(crate) fn from_inner_unchecked(
        inner: TimestampedView<Sorted>,
        timestep_override: Option<RawTimestep>,
    ) -> Self {
        Self {
            inner,
            timestep_override,
            _marker: PhantomData,
        }
    }

    /// Always true for Complete views.
    pub fn is_complete(&self) -> bool {
        true
    }

    /// Check if data could be converted to Quantized without interpolation.
    pub fn is_quantized(&self) -> bool {
        self.compute_is_quantized()
    }

    /// Slice by row range. Returns Complete (a subset of a complete grid is still complete).
    pub fn slice(&self, range: Range<usize>) -> Result<TrajectoryView<Complete>> {
        Ok(TrajectoryView::<Complete> {
            inner: self.inner.slice(range)?,
            timestep_override: self.timestep_override,
            _marker: PhantomData,
        })
    }

    /// Extract the grid transform: `(t - start) / timestep`.
    ///
    /// Maps timestamps from `[start, start+step, ...]` to `[0, 1, 2, ...]`.
    /// Requires at least one row. A view that was completed from a single row also
    /// needs a declared timestep.
    pub fn grid_transform(&self) -> Result<TimestampTransform> {
        let start = self.timestamps().get(0).ok_or(Error::Empty)?;
        let timestep = self.timestep()?.as_f64();
        Ok(TimestampTransform::grid(start, timestep))
    }

    /// Apply a timestamp transform (lazy, O(1)).
    ///
    /// If `transform` is `None`, uses the default grid transform
    /// from `grid_transform()`.
    pub fn map_timestamps(
        &self,
        transform: Option<TimestampTransform>,
    ) -> Result<TrajectoryView<Complete>> {
        let t = match transform {
            Some(t) => t,
            None => self.grid_transform()?,
        };
        Ok(TrajectoryView::<Complete> {
            inner: self.inner.map_timestamps(t)?,
            timestep_override: self.timestep_override,
            _marker: PhantomData,
        })
    }

    /// Sample at arbitrary timestamps. Returns MaybeIncomplete.
    pub fn sample(&self, new_timestamps: &[f64]) -> Result<TrajectoryView<MaybeIncomplete>> {
        self.to_maybe_incomplete().sample(new_timestamps)
    }

    /// Interpolate to (possibly different) timestep.
    /// If same timestep, this is cheap (returns clone).
    pub fn interpolate(&self, timestep: Option<Timestep>) -> Result<TrajectoryView<Complete>> {
        let timestep = timestep.map(Timestep::validated).transpose()?;
        if self.timestep_matches(timestep) {
            // Same timestep, cheap clone
            return Ok(self.clone());
        }
        // Re-interpolate to different timestep
        self.to_maybe_incomplete().interpolate(timestep)
    }

    /// Check if already quantized and wrap. Fails if not (no interpolation).
    /// Use this when you have a Complete trajectory and want to verify it's quantized.
    ///
    /// Returns [`Error::TimestepNotOne`] or [`Error::TimestampNotWhole`].
    pub fn try_quantize(&self) -> Result<TrajectoryView<Quantized>> {
        let timestep = self.timestep()?.as_f64();
        if timestep != 1.0 {
            return Err(Error::TimestepNotOne { timestep });
        }
        // Rows without gaps leave the integers at a timestamp that is not whole, where float
        // resolution tells the integers apart.
        if let Some(timestamp) = self.timestamps().first_off_integers() {
            return Err(Error::TimestampNotWhole { timestamp });
        }
        Ok(TrajectoryView::<Quantized>::from_integer_grid(
            self.inner.clone(),
        ))
    }

    /// Slice by time range [start, stop] (closed interval, both inclusive).
    /// Selects existing timestamps within the range. No interpolation.
    /// Returns Complete (a subset of a complete grid is still complete).
    /// Note: `start` and `stop` are in the transformed timestamp space (if transform is active).
    pub fn slice_at(&self, start: f64, stop: f64) -> Result<TrajectoryView<Complete>> {
        self.slice(self.inner.time_range(start, stop)?)
    }
}

// --- Methods specific to Quantized ---

impl TrajectoryView<Quantized> {
    /// Wrap a view whose effective timestamps are consecutive integers (trusted).
    pub(crate) fn from_integer_grid(inner: TimestampedView<Sorted>) -> Self {
        let timestep = raw_from_effective(&inner, Timestep::Integer(1));
        Self::from_inner_unchecked(inner, Some(RawTimestep::Declared(timestep)))
    }

    /// Internal constructor for creating Quantized view (trusted).
    pub(crate) fn from_inner_unchecked(
        inner: TimestampedView<Sorted>,
        timestep_override: Option<RawTimestep>,
    ) -> Self {
        Self {
            inner,
            timestep_override,
            _marker: PhantomData,
        }
    }

    /// Always true (Quantized implies Complete).
    pub fn is_complete(&self) -> bool {
        true
    }

    /// Always true (by definition).
    pub fn is_quantized(&self) -> bool {
        true
    }

    /// First timestamp as integer.
    pub fn start_timestamp(&self) -> i64 {
        let ts = self.timestamps();
        ts.get(0).map(|t| t.round() as i64).unwrap_or(0)
    }

    /// Last timestamp as integer.
    pub fn end_timestamp(&self) -> i64 {
        let ts = self.timestamps();
        let len = ts.len();
        if len == 0 {
            0
        } else {
            ts.get(len - 1).map(|t| t.round() as i64).unwrap_or(0)
        }
    }

    /// Row index of an integer timestamp, the value of `argument`.
    fn row_at(&self, argument: &'static str, timestamp: i64) -> Result<usize> {
        if self.is_empty() {
            return Err(Error::Empty);
        }
        let (first, last) = (self.start_timestamp(), self.end_timestamp());
        if timestamp < first || timestamp > last {
            return Err(Error::OutOfInterval {
                argument,
                value: timestamp as f64,
                min: first as f64,
                max: last as f64,
            });
        }
        Ok((timestamp - first) as usize)
    }

    /// Access row by integer timestamp. O(1) lookup.
    /// Example: at(100) gets row with timestamp=100.
    pub fn at(&self, timestamp: i64) -> Result<RowRef<'_>> {
        Ok(self
            .as_collection()
            .row(self.row_at("timestamp", timestamp)?)?)
    }

    /// Slice by integer timestamp range [start, stop] (closed interval).
    /// Example: slice_at(100, 200) gets timestamps 100, 101, ..., 200.
    pub fn slice_at(&self, start: i64, stop: i64) -> Result<TrajectoryView<Quantized>> {
        if start > stop {
            return Err(Error::ReversedInterval {
                start: start as f64,
                stop: stop as f64,
            });
        }
        self.slice(self.row_at("start", start)?..self.row_at("stop", stop)? + 1)
    }

    /// Slice by row range. Returns Quantized (slicing preserves quantization).
    pub fn slice(&self, range: Range<usize>) -> Result<TrajectoryView<Quantized>> {
        Ok(TrajectoryView::<Quantized> {
            inner: self.inner.slice(range)?,
            timestep_override: self.timestep_override,
            _marker: PhantomData,
        })
    }

    /// Sample at arbitrary timestamps. Returns MaybeIncomplete.
    pub fn sample(&self, new_timestamps: &[f64]) -> Result<TrajectoryView<MaybeIncomplete>> {
        self.to_maybe_incomplete().sample(new_timestamps)
    }

    /// Apply a timestamp transform that keeps the timestamps consecutive integers, a
    /// shift by a whole number.
    ///
    /// Returns [`Error::NotWholeShift`] for any other transform.
    pub fn map_timestamps(&self, transform: TimestampTransform) -> Result<Self> {
        let mapped = Self {
            inner: self.inner.map_timestamps(transform)?,
            timestep_override: self.timestep_override,
            _marker: PhantomData,
        };
        if !mapped.compute_is_quantized() {
            let TimestampTransform { offset, scale } = transform;
            return Err(Error::NotWholeShift { offset, scale });
        }
        Ok(mapped)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use columnar_store::{CategoricalDtype, ColumnShape, DType};
    use ndarray::IxDyn;

    #[test]
    fn inferred_fill_counts_every_column() {
        let labels = Arc::new(CategoricalDtype::new(vec!["a".into()]).expect("labels"));
        let schema = Schema::new()
            .column("timestamp", DType::F64, ColumnShape::Scalar)
            .and_then(|schema| schema.column("identity", DType::I64, ColumnShape::Scalar))
            .and_then(|schema| schema.column("points", DType::F64, ColumnShape::Fixed(vec![2, 3])))
            .and_then(|schema| {
                let dtype = DType::Categorical(Arc::clone(&labels));
                schema.column("label", dtype, ColumnShape::Scalar)
            })
            .and_then(|schema| schema.timestamp_key("timestamp"))
            .and_then(|schema| schema.identity_key("identity"))
            .expect("schema");
        let rows = 2;
        let store = DataStore::new(schema.store_schema().clone())
            .with_column(
                "timestamp",
                ColumnBuffer::from_vec(vec![0.0, 1.0])
                    .into_column(IxDyn(&[rows]))
                    .expect("timestamp"),
            )
            .and_then(|store| {
                let column = ColumnBuffer::from_vec(vec![0i64; rows]).into_column(IxDyn(&[rows]));
                store.with_column("identity", column?)
            })
            .and_then(|store| {
                let points = ColumnBuffer::from_vec(vec![0.0; rows * 6]);
                store.with_column("points", points.into_column(IxDyn(&[rows, 2, 3]))?)
            })
            .and_then(|store| {
                let codes = ColumnBuffer::from_vec(vec![0u8; rows]);
                store.with_column(
                    "label",
                    codes.into_categorical_column(IxDyn(&[rows]), labels)?,
                )
            })
            .expect("store");
        let view = TimestampedView::new(CollectionView::new(Arc::new(store)), Arc::new(schema))
            .and_then(|view| view.sort())
            .expect("view");
        let trajectory = TrajectoryView::new(view);

        let row_bytes = 8 + 8 + 48 + 1;
        let at_limit = rows + (1 << 30) / row_bytes;
        assert_eq!(trajectory.check_inferred_fill(0.5, at_limit), Ok(()));
        assert_eq!(
            trajectory.check_inferred_fill(0.5, at_limit + 1),
            Err(Error::InferredTimestepTooSmall {
                timestep: 0.5,
                rows,
                target_rows: at_limit + 1,
            })
        );
    }
}
