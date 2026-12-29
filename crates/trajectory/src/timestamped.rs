use std::marker::PhantomData;
use std::ops::Range;
use std::sync::Arc;

use columnar_store::{CollectionView, ColumnKey, ColumnSlice, DataStore, F64, TypedKey};

use crate::error::{Error, Result};
use crate::schema::Schema;
use crate::timestamp_slice::TimestampSlice;
use crate::types::TimestampTransform;
use crate::utils;
use crate::{MaybeUnsorted, Sorted};

/// A CollectionView that guarantees a timestamp column exists.
///
/// The type parameter `SortedState` encodes whether the data is sorted:
/// - `TimestampedView<MaybeUnsorted>`: Sorted state unknown, time-based operations unavailable
/// - `TimestampedView<Sorted>`: Guaranteed sorted, all operations available
///
/// Use `sort()` to transition from `MaybeUnsorted` to `Sorted`.
#[derive(Clone, Debug)]
pub struct TimestampedView<SortedState = MaybeUnsorted> {
    inner: CollectionView,
    schema: Arc<Schema>,
    timestamp_transform: Option<TimestampTransform>,
    _marker: PhantomData<SortedState>,
}

// --- Common methods available regardless of sorted state ---

impl<SortedState> TimestampedView<SortedState> {
    // --- Read-only delegates ---

    pub fn len(&self) -> usize {
        self.inner.len()
    }

    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    pub fn schema(&self) -> &Arc<Schema> {
        &self.schema
    }

    pub fn as_collection(&self) -> &CollectionView {
        &self.inner
    }

    pub fn into_collection(self) -> CollectionView {
        self.inner
    }

    pub fn store(&self) -> &Arc<DataStore> {
        self.inner.store()
    }

    // --- Timestamp access (read-only) ---

    pub fn timestamp_key(&self) -> &ColumnKey {
        self.schema
            .timestamp_key
            .as_ref()
            .expect("invariant: TimestampedView always has a timestamp_key")
    }

    /// Returns timestamps (applies transform lazily if present).
    pub fn timestamps(&self) -> TimestampSlice<'_> {
        let raw_slice = self
            .inner
            .column(&self.timestamp_typed_key())
            .expect("invariant: constructor validated timestamp column exists");
        match self.timestamp_transform {
            None => TimestampSlice::new(raw_slice),
            Some(transform) => TimestampSlice::with_transform(raw_slice, transform),
        }
    }

    /// Returns raw underlying timestamps (zero-copy, no transform).
    pub fn raw_timestamps(&self) -> ColumnSlice<'_, F64> {
        self.inner
            .column(&self.timestamp_typed_key())
            .expect("invariant: constructor validated timestamp column exists")
    }

    /// The schema's timestamp key, typed for column access.
    fn timestamp_typed_key(&self) -> TypedKey<F64> {
        TypedKey::<F64>::new(self.timestamp_key().clone())
    }

    /// Get the current timestamp transform (if any).
    pub fn timestamp_transform(&self) -> Option<TimestampTransform> {
        self.timestamp_transform
    }

    /// `transform` applied after the current transform.
    fn composed_transform(&self, transform: TimestampTransform) -> TimestampTransform {
        self.timestamp_transform
            .map_or(transform, |existing| existing.then(&transform))
    }

    /// Produce a standalone DataStore containing only this view's rows, with metadata that
    /// describes the view's schema.
    pub fn to_store(&self) -> Result<Arc<DataStore>> {
        Ok(self.schema.describe(self.inner.to_store()?))
    }

    /// The same rows under a schema with the same columns.
    pub(crate) fn with_schema(self, schema: Arc<Schema>) -> Self {
        Self { schema, ..self }
    }

    /// Check if the data is sorted by timestamp. A NaN beside another row is not sorted.
    /// Uses raw timestamps since linear transforms with positive scale preserve sort order.
    fn compute_is_sorted(&self) -> bool {
        // N-D columns can't be sorted this way
        self.raw_timestamps().iter().is_none_or(|ts| ts.is_sorted())
    }
}

/// Returns [`Error::SchemaMismatch`] for the first column that `schema` and `view` do not
/// both declare in the same way.
fn check_same_columns(
    schema: &columnar_store::Schema,
    view: &columnar_store::Schema,
) -> Result<()> {
    match schema.differences(view).next() {
        Some(difference) => Err(Error::SchemaMismatch { difference }),
        None => Ok(()),
    }
}

// --- Methods specific to MaybeUnsorted ---

impl TimestampedView<MaybeUnsorted> {
    /// Construct from a CollectionView and trajectory Schema.
    ///
    /// Validates:
    /// - The trajectory schema's underlying column schema matches the DataStore's schema
    /// - A timestamp key is set
    /// - The timestamp column data exists in the store
    pub fn new(view: CollectionView, schema: Arc<Schema>) -> Result<Self> {
        check_same_columns(&schema, view.store().schema())?;
        let timestamp_key = schema.timestamp_key.as_ref().ok_or(Error::NoTimestampKey)?;
        // Verify timestamp column data is present (store may be partially filled)
        view.store().column(timestamp_key)?;

        Ok(Self {
            inner: view,
            schema,
            timestamp_transform: None,
            _marker: PhantomData,
        })
    }

    /// Internal constructor for creating MaybeUnsorted view without validation.
    /// Only use when the timestamp key is known to exist.
    #[cfg(feature = "python")]
    pub(crate) fn from_inner_unchecked(inner: CollectionView, schema: Arc<Schema>) -> Self {
        Self {
            inner,
            schema,
            timestamp_transform: None,
            _marker: PhantomData,
        }
    }

    /// Check if the data is sorted by timestamp (computes by scanning).
    pub fn is_sorted(&self) -> bool {
        self.compute_is_sorted()
    }

    /// Returns a new TimestampedView that is guaranteed sorted.
    ///
    /// If already sorted, this is cheap (no data copying).
    /// If unsorted, creates a new DataStore with sorted data.
    /// Preserves the timestamp transform, whose scale must be positive and finite.
    pub fn sort(&self) -> Result<TimestampedView<Sorted>> {
        if self.compute_is_sorted() {
            // Already sorted: just wrap with Sorted marker (cheap)
            TimestampedView::<Sorted>::from_inner_with_transform(
                self.inner.clone(),
                Arc::clone(&self.schema),
                self.timestamp_transform,
            )
        } else {
            // Actually sort the data
            self.sort_impl()
        }
    }

    /// Slice by row range. Returns a view (zero-copy).
    /// Contiguous slicing preserves sort order, but we can't prove it at compile time.
    /// Preserves the timestamp transform.
    pub fn slice(&self, range: Range<usize>) -> Result<TimestampedView<MaybeUnsorted>> {
        Ok(TimestampedView::<MaybeUnsorted> {
            inner: self.inner.slice(range)?,
            schema: Arc::clone(&self.schema),
            timestamp_transform: self.timestamp_transform,
            _marker: PhantomData,
        })
    }

    /// Select specific indices. Returns a view.
    /// Arbitrary selection may reorder rows.
    /// Preserves the timestamp transform.
    pub fn select_indices(&self, indices: &[usize]) -> Result<TimestampedView<MaybeUnsorted>> {
        Ok(TimestampedView::<MaybeUnsorted> {
            inner: self.inner.select_indices(indices)?,
            schema: Arc::clone(&self.schema),
            timestamp_transform: self.timestamp_transform,
            _marker: PhantomData,
        })
    }

    /// Apply a timestamp transform (lazy, O(1)).
    /// Chains with existing transform if present via `then()`.
    /// Returns a new view with the transform applied. The view keeps any scale;
    /// [`sort`](Self::sort) needs a positive, finite one.
    pub fn map_timestamps(&self, transform: TimestampTransform) -> Self {
        Self {
            inner: self.inner.clone(),
            schema: Arc::clone(&self.schema),
            timestamp_transform: Some(self.composed_transform(transform)),
            _marker: PhantomData,
        }
    }

    /// Internal sorting implementation. Preserves the timestamp transform.
    fn sort_impl(&self) -> Result<TimestampedView<Sorted>> {
        // Collect raw timestamps and compute argsort (transforms preserve order for positive scale)
        let ts_vec: Vec<f64> = self.inner.column_values(&self.timestamp_typed_key())?;
        let mut indices: Vec<usize> = (0..ts_vec.len()).collect();
        // NaN, of either sign, comes last.
        indices.sort_by(|&a, &b| {
            let (a, b) = (ts_vec[a], ts_vec[b]);
            a.partial_cmp(&b)
                .unwrap_or_else(|| a.is_nan().cmp(&b.is_nan()))
        });

        // Map local indices to absolute store indices
        let abs_indices: Vec<usize> = indices
            .iter()
            .filter_map(|&local| {
                self.inner
                    .selector()
                    .absolute_index(local, self.inner.store().len())
            })
            .collect();

        let new_store = self.inner.store().gather(&abs_indices)?;
        let new_view = CollectionView::new(new_store);
        TimestampedView::<Sorted>::from_inner_with_transform(
            new_view,
            Arc::clone(&self.schema),
            self.timestamp_transform,
        )
    }
}

// --- Methods specific to Sorted ---

impl TimestampedView<Sorted> {
    /// Internal constructor with explicit transform.
    ///
    /// Returns [`Error::InvalidScale`] where the scale is not positive and finite.
    pub(crate) fn from_inner_with_transform(
        inner: CollectionView,
        schema: Arc<Schema>,
        timestamp_transform: Option<TimestampTransform>,
    ) -> Result<Self> {
        if let Some(TimestampTransform { scale, .. }) = timestamp_transform
            && !utils::is_positive_and_finite(scale)
        {
            return Err(Error::InvalidScale { scale });
        }
        Ok(Self {
            inner,
            schema,
            timestamp_transform,
            _marker: PhantomData,
        })
    }

    /// Check if sorted (always true for Sorted views).
    pub fn is_sorted(&self) -> bool {
        true
    }

    /// Sort is a no-op for already-sorted data (cheap clone).
    pub fn sort(&self) -> Self {
        self.clone()
    }

    /// Slice by row range. Returns a view (zero-copy).
    /// Contiguous slicing preserves sort order.
    /// Preserves the timestamp transform.
    pub fn slice(&self, range: Range<usize>) -> Result<TimestampedView<Sorted>> {
        Ok(TimestampedView::<Sorted> {
            inner: self.inner.slice(range)?,
            schema: Arc::clone(&self.schema),
            timestamp_transform: self.timestamp_transform,
            _marker: PhantomData,
        })
    }

    /// Select specific indices. Returns a view.
    /// Arbitrary selection may reorder rows, so returns MaybeUnsorted.
    /// Preserves the timestamp transform.
    pub fn select_indices(&self, indices: &[usize]) -> Result<TimestampedView<MaybeUnsorted>> {
        Ok(TimestampedView::<MaybeUnsorted> {
            inner: self.inner.select_indices(indices)?,
            schema: Arc::clone(&self.schema),
            timestamp_transform: self.timestamp_transform,
            _marker: PhantomData,
        })
    }

    /// Apply a timestamp transform (lazy, O(1)).
    /// Chains with existing transform if present via `then()`.
    /// Returns a new view with the transform applied.
    ///
    /// Returns [`Error::InvalidScale`] where the composed scale is not positive
    /// and finite.
    pub fn map_timestamps(&self, transform: TimestampTransform) -> Result<Self> {
        Self::from_inner_with_transform(
            self.inner.clone(),
            Arc::clone(&self.schema),
            Some(self.composed_transform(transform)),
        )
    }

    /// The rows without those that share their timestamp with a later row.
    pub(crate) fn last_rows_by_timestamp(&self) -> Result<CollectionView> {
        let timestamps = TimestampSlice::new(self.raw_timestamps());
        let pairs = || timestamps.pairs().into_iter().flatten();
        if pairs().all(|(timestamp, next)| timestamp != next) {
            return Ok(self.inner.clone());
        }
        let last_rows: Vec<usize> = pairs()
            .enumerate()
            .filter(|(_, (timestamp, next))| timestamp != next)
            .map(|(row, _)| row)
            .chain([self.len() - 1])
            .collect();
        Ok(self.inner.select_indices(&last_rows)?)
    }

    /// Convert time bounds to a local row range, which is empty where they lie between
    /// two rows.
    /// Only available on Sorted views.
    /// Note: `start` and `stop` are in the transformed timestamp space.
    ///
    /// Returns [`Error::Empty`] for a view without rows,
    /// [`Error::ReversedInterval`] for `start > stop`, and
    /// [`Error::OutOfInterval`] for a bound that is NaN or outside of the timestamps.
    pub fn time_range(&self, start: f64, stop: f64) -> Result<Range<usize>> {
        if self.is_empty() {
            return Err(Error::Empty);
        }

        let ts = self.timestamps();
        let len = ts.len();
        let first = ts.get(0).ok_or(Error::Empty)?;
        let last = ts.get(len - 1).ok_or(Error::Empty)?;

        if start > stop {
            return Err(Error::ReversedInterval { start, stop });
        }
        let outside = |argument, value| Error::OutOfInterval {
            argument,
            value,
            min: first,
            max: last,
        };
        // A comparison with NaN is false.
        if start < first || start.is_nan() {
            return Err(outside("start", start));
        }
        if stop > last || stop.is_nan() {
            return Err(outside("stop", stop));
        }

        // Binary search using TimestampSlice::partition_point
        // Find first index >= start
        let lo = ts.partition_point(|&t| t < start).ok_or(Error::Empty)?;
        // Find first index > stop, so [lo, hi) includes everything <= stop
        let hi = ts.partition_point(|&t| t <= stop).ok_or(Error::Empty)?;

        Ok(lo..hi)
    }

    /// Slice by time window. Returns a view (zero-copy).
    /// Only available on Sorted views.
    /// Note: `start` and `stop` are in the transformed timestamp space.
    /// Preserves the timestamp transform.
    pub fn slice_window(&self, start: f64, stop: f64) -> Result<Self> {
        let range = self.time_range(start, stop)?;
        Ok(TimestampedView::<Sorted> {
            inner: self.inner.slice(range)?,
            schema: Arc::clone(&self.schema),
            timestamp_transform: self.timestamp_transform,
            _marker: PhantomData,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use columnar_store::{ColumnBuffer, ColumnWriter, DType};
    use ndarray::IxDyn;

    fn make_schema() -> Arc<Schema> {
        Arc::new(
            Schema::new()
                .column("timestamp", DType::F64, columnar_store::ColumnShape::Scalar)
                .expect("column")
                .column("x", DType::F64, columnar_store::ColumnShape::Scalar)
                .expect("column")
                .timestamp_key("timestamp")
                .expect("timestamp_key"),
        )
    }

    fn col_f64(values: &[f64]) -> columnar_store::Column {
        let len = values.len();
        let mut buf = ColumnBuffer::<f64>::new(&[len], None).expect("buf");
        buf.extend_from_slice(values).expect("extend");
        buf.into_column(IxDyn(&[len])).expect("finish")
    }

    fn test_store_sorted() -> (Arc<DataStore>, Arc<Schema>) {
        let schema = make_schema();
        let store = Arc::new(
            DataStore::new(schema.store_schema().clone())
                .with_column("timestamp", col_f64(&[1.0, 2.0, 3.0, 4.0, 5.0]))
                .expect("col")
                .with_column("x", col_f64(&[10.0, 20.0, 30.0, 40.0, 50.0]))
                .expect("col"),
        );
        (store, schema)
    }

    fn test_store_unsorted() -> (Arc<DataStore>, Arc<Schema>) {
        let schema = make_schema();
        let store = Arc::new(
            DataStore::new(schema.store_schema().clone())
                .with_column("timestamp", col_f64(&[3.0, 1.0, 5.0, 2.0, 4.0]))
                .expect("col")
                .with_column("x", col_f64(&[30.0, 10.0, 50.0, 20.0, 40.0]))
                .expect("col"),
        );
        (store, schema)
    }

    #[test]
    fn timestamped_view_new() {
        let (store, schema) = test_store_sorted();
        let view = CollectionView::new(store);
        let tv = TimestampedView::new(view, schema).expect("new");
        assert_eq!(tv.len(), 5);
    }

    #[test]
    fn is_sorted_true() {
        let (store, schema) = test_store_sorted();
        let view = CollectionView::new(store);
        let tv = TimestampedView::new(view, schema).expect("new");
        assert!(tv.is_sorted());
    }

    #[test]
    fn is_sorted_false() {
        let (store, schema) = test_store_unsorted();
        let view = CollectionView::new(store);
        let tv = TimestampedView::new(view, schema).expect("new");
        assert!(!tv.is_sorted());
    }

    #[test]
    fn sort_already_sorted() {
        let (store, schema) = test_store_sorted();
        let view = CollectionView::new(store);
        let tv = TimestampedView::new(view, schema).expect("new");
        let sorted = tv.sort().expect("sort");
        assert!(sorted.is_sorted());
    }

    #[test]
    fn sort_unsorted() {
        let (store, schema) = test_store_unsorted();
        let view = CollectionView::new(store);
        let tv = TimestampedView::new(view, schema).expect("new");
        let sorted = tv.sort().expect("sort");
        assert!(sorted.is_sorted());

        let ts: Vec<f64> = sorted.timestamps().to_vec();
        assert_eq!(ts, vec![1.0, 2.0, 3.0, 4.0, 5.0]);

        let x = TypedKey::<F64>::new("x");
        let x_vals: Vec<f64> = sorted.as_collection().column_values(&x).expect("col");
        assert_eq!(x_vals, vec![10.0, 20.0, 30.0, 40.0, 50.0]);
    }

    #[test]
    fn time_range_exact() {
        let (store, schema) = test_store_sorted();
        let view = CollectionView::new(store);
        let tv = TimestampedView::new(view, schema).expect("new");
        let sorted = tv.sort().expect("sort");
        let range = sorted.time_range(2.0, 4.0).expect("range");
        assert_eq!(range, 1..4);
    }

    #[test]
    fn time_range_out_of_interval() {
        let (store, schema) = test_store_sorted();
        let view = CollectionView::new(store);
        let tv = TimestampedView::new(view, schema).expect("new");
        let sorted = tv.sort().expect("sort");
        assert!(sorted.time_range(0.0, 3.0).is_err());
        assert!(sorted.time_range(2.0, 10.0).is_err());
    }

    #[test]
    fn slice_window() {
        let (store, schema) = test_store_sorted();
        let view = CollectionView::new(store);
        let tv = TimestampedView::new(view, schema).expect("new");
        let sorted = tv.sort().expect("sort");
        let windowed = sorted.slice_window(2.0, 4.0).expect("window");
        assert_eq!(windowed.len(), 3);

        let ts: Vec<f64> = windowed.timestamps().to_vec();
        assert_eq!(ts, vec![2.0, 3.0, 4.0]);
    }

    #[test]
    fn slice() {
        let (store, schema) = test_store_sorted();
        let view = CollectionView::new(store);
        let tv = TimestampedView::new(view, schema).expect("new");
        let sliced = tv.slice(1..4).expect("slice");
        assert_eq!(sliced.len(), 3);
    }

    #[test]
    fn timestamped_view_maybe_unsorted_is_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<TimestampedView<MaybeUnsorted>>();
    }

    #[test]
    fn timestamped_view_sorted_is_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<TimestampedView<Sorted>>();
    }

    #[test]
    fn transform_preserved_through_slice() {
        let (store, schema) = test_store_sorted();
        let view = CollectionView::new(store);
        let tv = TimestampedView::new(view, schema).expect("new");

        let transform = TimestampTransform::new(1.0, 2.0);
        let transformed = tv.map_timestamps(transform);

        let ts: Vec<f64> = transformed.timestamps().to_vec();
        assert_eq!(ts, vec![0.0, 2.0, 4.0, 6.0, 8.0]);

        let sliced = transformed.slice(1..4).expect("slice");
        let sliced_ts: Vec<f64> = sliced.timestamps().to_vec();
        assert_eq!(sliced_ts, vec![2.0, 4.0, 6.0]);
        assert!(sliced.timestamp_transform().is_some());
    }

    #[test]
    fn transform_preserved_through_sort() {
        let (store, schema) = test_store_unsorted();
        let view = CollectionView::new(store);
        let tv = TimestampedView::new(view, schema).expect("new");

        let transform = TimestampTransform::new(1.0, 2.0);
        let transformed = tv.map_timestamps(transform);

        let sorted = transformed.sort().expect("sort");
        assert!(sorted.timestamp_transform().is_some());

        let ts: Vec<f64> = sorted.timestamps().to_vec();
        assert_eq!(ts, vec![0.0, 2.0, 4.0, 6.0, 8.0]);
    }

    #[test]
    fn map_timestamps_chains_transforms() {
        let (store, schema) = test_store_sorted();
        let view = CollectionView::new(store);
        let tv = TimestampedView::new(view, schema).expect("new");

        let t1 = TimestampTransform::new(1.0, 2.0);
        let v1 = tv.map_timestamps(t1);
        let ts1: Vec<f64> = v1.timestamps().to_vec();
        assert_eq!(ts1, vec![0.0, 2.0, 4.0, 6.0, 8.0]);

        let t2 = TimestampTransform::new(0.0, 0.5);
        let v2 = v1.map_timestamps(t2);
        let ts2: Vec<f64> = v2.timestamps().to_vec();
        assert_eq!(ts2, vec![0.0, 1.0, 2.0, 3.0, 4.0]);
    }
}
