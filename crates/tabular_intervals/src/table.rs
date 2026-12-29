use std::marker::PhantomData;
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

use columnar_store::{
    CollectionView, Column, ColumnBuffer, ColumnKey, ColumnShape, ColumnSlice, ColumnWriter, DType,
    DataStore, DiscreteScalar, ReadOptions, Schema, TypedKey,
};
use ndarray::IxDyn;

use crate::error::{Error, Result, check_duration};
use crate::ops::quantize::first_fractional;
use crate::types::{
    BackgroundFilter, Bounds, ColumnDefaults, Float, Integer, IntervalBound, MergeCondition,
    PriorityOrder,
};

/// Column keys for start and stop columns.
pub(crate) const START_KEY: &str = "start";
pub(crate) const STOP_KEY: &str = "stop";

/// Enrich a TypeMismatch error on a start/stop column with the column name
/// and expected dtype, so the user knows which column is wrong.
fn annotate_bound_column_error(err: Error, column: &str, expected: DType) -> Error {
    match &err {
        Error::Data(columnar_store::Error::TypeMismatch { got, .. }) => {
            Error::BoundColumnTypeMismatch {
                column: ColumnKey::new(column),
                expected,
                got: got.clone(),
            }
        }
        _ => err,
    }
}

/// Validate paired bound values: no NaN, and `start <= stop` on every row.
///
/// Both constructors and `from_view` call this. A table built from arrays,
/// from a view, from an Arrow file or from CSV enforces the same conditions.
fn validate_bounds<S: IntervalBound>(starts: &[S::Value], stops: &[S::Value]) -> Result<()> {
    for (i, (s, e)) in starts.iter().zip(stops.iter()).enumerate() {
        if S::is_nan(*s) || S::is_nan(*e) {
            return Err(Error::NaNValue { row: i });
        }
        check_duration(i, s, e)?;
    }
    Ok(())
}

/// An immutable table of intervals.
///
/// Phantom-typed: `IntervalTable<Integer>` has i64 start/stop,
/// `IntervalTable<Float>` has f64 start/stop.
///
/// Backed by `CollectionView` from `columnar_store` — zero-copy views
/// over `Arc<DataStore>`.
#[derive(Clone, Debug)]
pub struct IntervalTable<S> {
    view: CollectionView,
    _marker: PhantomData<S>,
}

// --- Shared methods (generic over S) ---

impl<S: IntervalBound> IntervalTable<S> {
    pub fn len(&self) -> usize {
        self.view.len()
    }

    pub fn is_empty(&self) -> bool {
        self.view.is_empty()
    }

    /// Access the underlying CollectionView.
    pub fn view(&self) -> &CollectionView {
        &self.view
    }

    /// Column names: `start`, `stop`, then remaining columns in alphabetical order.
    pub fn columns(&self) -> Vec<&ColumnKey> {
        let schema = self.view.schema();
        let start_key = ColumnKey::new(START_KEY);
        let stop_key = ColumnKey::new(STOP_KEY);
        let mut keys = Vec::with_capacity(schema.keys.len());
        if let Some(k) = schema.keys.get(&start_key) {
            keys.push(k);
        }
        if let Some(k) = schema.keys.get(&stop_key) {
            keys.push(k);
        }
        for key in &schema.keys {
            if key.as_str() != START_KEY && key.as_str() != STOP_KEY {
                keys.push(key);
            }
        }
        keys
    }

    /// Look up the dtype of a column by key.
    ///
    /// # Errors
    ///
    /// Returns [`columnar_store::Error::MissingKey`] when `key` is not in
    /// the schema.
    pub fn dtype_for(&self, key: &ColumnKey) -> Result<&DType> {
        Ok(self.view.schema().dtype_for(key)?)
    }

    /// Access a typed column by key.
    pub fn column<T: columnar_store::ColumnElement>(
        &self,
        key: &TypedKey<T>,
    ) -> Result<ColumnSlice<'_, T>> {
        Ok(self.view.column(key)?)
    }

    /// Read a column's values, one per row. Categorical columns yield codes.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ColumnNotScalar`] when the column has trailing
    /// dimensions, and the underlying storage error when the column is absent
    /// or has a different element type.
    pub fn column_values<T: columnar_store::ColumnElement>(
        &self,
        key: &TypedKey<T>,
    ) -> Result<Vec<T::Value>> {
        Ok(self.view.column_values(key)?)
    }

    /// Add a metadata column. Returns a new IntervalTable.
    ///
    /// The column must be 1D Scalar shape and have the same length as the table.
    pub fn with_column(self, name: &str, data: Column) -> Result<Self> {
        if !data.column_shape().is_scalar() {
            return Err(Error::ColumnNotScalar {
                column: ColumnKey::new(name),
                shape: data.shape().to_vec(),
            });
        }

        // Build new schema with the additional column, then extend the store.
        // Schema::column() returns Err(DuplicateColumn) if key already exists.
        let new_schema = Arc::new(self.view.schema().column(
            name,
            data.dtype(),
            ColumnShape::Scalar,
        )?);
        let store = self
            .view
            .to_store()?
            .with_schema(new_schema)?
            .with_column(name, data)?;

        let view = CollectionView::new(Arc::new(store));
        Ok(Self::from_view_unchecked(view))
    }

    /// Sort by [group_by..., start], returning a new IntervalTable.
    /// Zero-copy via select_indices.
    ///
    /// Returns `Err` if any group column is invalid (F64 or nonexistent).
    pub fn sort(&self, group_by: &[ColumnKey]) -> Result<Self> {
        if group_by.is_empty() {
            crate::ops::sort::sort_by_start_impl(self)
        } else {
            crate::ops::sort::sort_grouped_impl(self, group_by)
        }
    }

    /// Sort by start column only. Zero-copy via select_indices.
    pub fn with_sorted_start(self) -> Result<Self> {
        if self.is_empty() {
            return Ok(self);
        }
        crate::ops::sort::sort_by_start_impl(&self)
    }

    /// Check that intervals are valid: start <= stop and no overlaps per group.
    /// Sorts first, then validates.
    pub fn check(&self, group_by: &[ColumnKey]) -> Result<()> {
        crate::ops::check::check_impl(self, group_by)
    }

    /// Check validity assuming data is already sorted by [group_by..., start].
    pub fn check_sorted(&self, group_by: &[ColumnKey]) -> Result<()> {
        crate::ops::check::check_sorted_impl(self, group_by)
    }

    /// Merge overlapping and adjacent intervals within groups.
    ///
    /// Returns a new `IntervalTable` where overlapping or adjacent intervals
    /// have been combined. Metadata columns take the value of the interval with
    /// the earliest start in each merged segment. Between equal starts the
    /// earlier row wins.
    ///
    /// - `group_by`: partition columns; merge operates independently within each group.
    /// - `condition`: optional `MergeCondition::Equal(cols)` to add columns to the
    ///   effective group key.
    pub fn merge(&self, group_by: &[ColumnKey], condition: Option<MergeCondition>) -> Result<Self> {
        crate::ops::merge::merge_impl(self, group_by, condition)
    }

    /// Clip intervals to the given bounds, removing intervals entirely outside.
    ///
    /// - `Bounds::Uniform(start, stop)`: apply the same bounds to all rows.
    /// - `Bounds::PerGroup(bounds_table)`: each group gets its own bounds
    ///   (inner join — groups not in bounds are dropped).
    ///
    /// Returns a new `IntervalTable` sorted by `[group_by..., start]`.
    pub fn clip(&self, bounds: Bounds<S>, group_by: &[ColumnKey]) -> Result<Self> {
        crate::ops::clip::clip_impl(self, &bounds, group_by)
    }

    /// Select rows by boolean mask. Zero-copy.
    pub fn select_mask(&self, mask: &[bool]) -> Result<Self> {
        Ok(Self::from_view_unchecked(self.view.select_mask(mask)?))
    }

    /// Select rows by index. Zero-copy.
    pub fn select_indices(&self, indices: &[usize]) -> Result<Self> {
        Ok(Self::from_view_unchecked(
            self.view.select_indices(indices)?,
        ))
    }

    /// Select a contiguous range of rows. Zero-copy.
    pub fn slice(&self, range: Range<usize>) -> Result<Self> {
        Ok(Self::from_view_unchecked(self.view.slice(range)?))
    }

    /// Select rows from multiple ranges. Zero-copy.
    pub fn select_ranges(&self, ranges: &[Range<usize>]) -> Result<Self> {
        Ok(Self::from_view_unchecked(self.view.select_ranges(ranges)?))
    }

    /// Select a subset of metadata columns by name.
    ///
    /// Always keeps `start` and `stop`. Returns `Err` if any named key doesn't exist.
    pub fn select_metadata_columns(&self, keys: &[&str]) -> Result<Self> {
        for &key in keys {
            self.dtype_for(&ColumnKey::new(key))?;
        }
        let mut all_keys: Vec<ColumnKey> =
            vec![ColumnKey::new(START_KEY), ColumnKey::new(STOP_KEY)];
        for &key in keys {
            all_keys.push(ColumnKey::new(key));
        }
        let new_view = self.view.select_columns(&all_keys)?;
        Ok(Self::from_view_unchecked(new_view))
    }

    /// Write this table as CSV to any `Write` sink.
    ///
    /// Categorical columns are decoded to string labels.
    /// Column order is alphabetical (BTreeSet iteration order).
    /// No schema is embedded — use `from_csv` with a matching `Schema`
    /// to read back. The caller is responsible for supplying the correct
    /// `CategoricalDtype` (same labels in the same order) on read.
    pub fn to_csv<W: std::io::Write>(&self, writer: W) -> Result<()> {
        crate::io::csv::to_csv_impl(self, writer)
    }

    /// Read a table from CSV, using `schema` to determine column types.
    ///
    /// The CSV header must match the schema's column keys exactly (order
    /// in the CSV does not matter). Categorical columns are encoded from
    /// string labels using the `CategoricalDtype` in the schema — the
    /// caller is responsible for providing a dtype whose labels and order
    /// match the data. The phantom type `S` determines whether start/stop
    /// are parsed as i64 or f64.
    pub fn from_csv<R: std::io::Read>(reader: R, schema: &Schema) -> Result<Self> {
        crate::io::csv::from_csv_impl(reader, schema).result
    }

    /// Write this table to an Arrow IPC file.
    ///
    /// Materializes the underlying view into a DataStore and delegates
    /// to `DataStore::to_file`. The resulting file preserves all column
    /// types including categorical dtypes — no external schema needed
    /// for reading back.
    pub fn to_file(&self, path: impl AsRef<Path>) -> Result<()> {
        crate::io::file::to_file_impl(self, path.as_ref())
    }

    /// Load a table from an Arrow IPC file.
    ///
    /// Delegates to `DataStore::from_file`, wraps in a `CollectionView`,
    /// and validates start/stop columns match the phantom type `S`.
    pub fn from_file(path: impl AsRef<Path>, options: ReadOptions) -> Result<Self> {
        crate::io::file::from_file_impl(path.as_ref(), options)
    }

    /// Partition the table by group columns.
    ///
    /// Returns a vec of `(group_key, sub_table)` pairs. Group order follows
    /// `BTreeMap` ordering (i.e. sorted by composite key).
    ///
    /// If `group_keys` is empty, returns a single partition containing the
    /// whole table.
    pub fn partition_by(
        &self,
        group_keys: &[ColumnKey],
    ) -> Result<Vec<(Vec<DiscreteScalar>, Self)>> {
        let partitions = self.view.partition_by(group_keys)?;
        Ok(partitions
            .into_iter()
            .map(|(key, view)| (key, Self::from_view_unchecked(view)))
            .collect())
    }

    /// Partition a table in which the rows of each group are next to each other.
    ///
    /// More efficient than `partition_by`: uses contiguous slices instead of
    /// index-gathering. Partitions come in the order in which their groups
    /// appear.
    ///
    /// Returns `Err` if a group appears again after another one.
    pub fn partition_by_sorted(
        &self,
        group_keys: &[ColumnKey],
    ) -> Result<Vec<(Vec<DiscreteScalar>, Self)>> {
        let partitions = self.view.partition_by_sorted(group_keys)?;
        Ok(partitions
            .into_iter()
            .map(|(key, view)| (key, Self::from_view_unchecked(view)))
            .collect())
    }

    /// Concatenate multiple tables into one.
    ///
    /// All tables must have the same schema (same columns and dtypes).
    /// Returns a new table containing all rows in order.
    pub fn concatenate(tables: &[&Self]) -> Result<Self> {
        let views: Vec<&CollectionView> = tables.iter().map(|t| t.view()).collect();
        let store = CollectionView::concatenate(&views)?;
        Ok(Self::from_view_unchecked(CollectionView::new(store)))
    }

    /// Wrap a `CollectionView` as an `IntervalTable`.
    ///
    /// Validates that "start" and "stop" columns exist with the correct type,
    /// have one value per row, contain no NaN, and satisfy start <= stop for
    /// every row. The view's backing store is not cloned; validation allocates
    /// O(n) temporarily.
    pub fn from_view(view: CollectionView) -> Result<Self> {
        let starts = S::start(&view)
            .map_err(|e| annotate_bound_column_error(e, "start", S::EXPECTED_DTYPE))?;
        let stops = S::stop(&view)
            .map_err(|e| annotate_bound_column_error(e, "stop", S::EXPECTED_DTYPE))?;
        validate_bounds::<S>(&starts, &stops)?;
        Ok(Self {
            view,
            _marker: PhantomData,
        })
    }

    /// Wrap a CollectionView without re-validating.
    /// The caller must ensure the view has valid start/stop columns.
    pub(crate) fn from_view_unchecked(view: CollectionView) -> Self {
        debug_assert!(
            {
                if let (Ok(starts), Ok(stops)) = (S::start(&view), S::stop(&view)) {
                    starts.iter().zip(stops.iter()).all(|(s, e)| s <= e)
                } else {
                    true
                }
            },
            "from_view_unchecked: start > stop detected"
        );
        Self {
            view,
            _marker: PhantomData,
        }
    }
}

// --- Integer-specific methods ---

impl IntervalTable<Integer> {
    /// Create a new integer interval table from start and stop arrays.
    ///
    /// Validates that start <= stop on every row.
    pub fn new(start: Vec<i64>, stop: Vec<i64>) -> Result<Self> {
        if start.len() != stop.len() {
            return Err(Error::LengthMismatch {
                start_len: start.len(),
                stop_len: stop.len(),
            });
        }
        validate_bounds::<Integer>(&start, &stop)?;

        let schema = Arc::new(
            Schema::new()
                .column(START_KEY, DType::I64, ColumnShape::Scalar)?
                .column(STOP_KEY, DType::I64, ColumnShape::Scalar)?,
        );
        let start_n = start.len();
        let stop_n = stop.len();
        let store = DataStore::new(schema)
            .with_column(
                START_KEY,
                ColumnBuffer::from_vec(start).into_column(IxDyn(&[start_n]))?,
            )?
            .with_column(
                STOP_KEY,
                ColumnBuffer::from_vec(stop).into_column(IxDyn(&[stop_n]))?,
            )?;
        let view = CollectionView::new(Arc::new(store));
        Ok(Self {
            view,
            _marker: PhantomData,
        })
    }

    /// Access start values as i64 vec.
    pub fn start(&self) -> Vec<i64> {
        Integer::start(&self.view)
            .expect("invariant: start column guaranteed by IntervalTable construction")
    }

    /// Access stop values as i64 vec.
    pub fn stop(&self) -> Vec<i64> {
        Integer::stop(&self.view)
            .expect("invariant: stop column guaranteed by IntervalTable construction")
    }

    /// Fill gaps between non-overlapping intervals, in any order, with synthetic rows.
    ///
    /// - `group_by`: partition columns; densify operates independently within each group.
    /// - `within`: optional bounds — clips first, then pads boundaries.
    ///   `Bounds::Uniform(start, stop)` applies same bounds to all groups.
    ///   `Bounds::PerGroup(bounds_table)` provides per-group bounds.
    /// - `defaults`: required default values for all metadata (non-start/stop/group) columns.
    pub fn densify(
        &self,
        group_by: &[ColumnKey],
        within: Option<Bounds<Integer>>,
        defaults: &ColumnDefaults,
    ) -> Result<Self> {
        crate::ops::densify::densify_impl(self, group_by, within, defaults)
    }

    /// Resolve overlapping intervals by selecting a winner per segment.
    ///
    /// Uses a boundary-explode-select-merge algorithm:
    /// 1. Subdivides the timeline at every interval boundary
    /// 2. For each segment, selects the winner by `priority_col` value
    /// 3. Merges adjacent segments with identical metadata
    ///
    /// - `priority_col`: numeric column (I64 or F64) used to rank intervals.
    /// - `priority_order`: `Higher` means highest value wins, `Lower` means lowest wins.
    /// - `group_by`: partition columns; resolve operates independently per group.
    /// - `drop_partial`: if true, keep only intervals whose boundaries survived intact.
    pub fn resolve(
        &self,
        priority_col: &ColumnKey,
        priority_order: PriorityOrder,
        group_by: &[ColumnKey],
        drop_partial: bool,
    ) -> Result<Self> {
        crate::ops::resolve::resolve_impl(
            self,
            priority_col,
            priority_order,
            group_by,
            drop_partial,
        )
    }

    /// Aggregate intervals into bouts separated by gaps exceeding `max_gap`.
    ///
    /// Returns `(bouts_table, original_with_bout_id)`:
    /// - `bouts_table`: one row per bout with min(start), max(stop), group columns, and `bout_id`
    /// - `original_with_bout_id`: the original table with an appended `bout_id` column
    ///   (`-1` for background rows, `0..` for foreground rows, per-group)
    ///
    /// - `max_gap`: maximum gap (in integer units) tolerated within a bout.
    ///   `gap = start - max_stop - 1`, where `max_stop` is the furthest stop the bout
    ///   has reached so far. A gap > max_gap starts a new bout. A negative `max_gap`
    ///   demands overlap: `-k` keeps an interval whose start is at least `k` units
    ///   inside the bout's reach (`max_stop - start + 1 >= k`).
    /// - `group_by`: partition columns; bout detection operates independently per group.
    /// - `background`: optional filter — matching rows are excluded from bout detection.
    pub fn aggregate(
        &self,
        max_gap: i64,
        group_by: &[ColumnKey],
        background: Option<&BackgroundFilter>,
    ) -> Result<(Self, Self)> {
        crate::ops::aggregate::aggregate_impl(self, max_gap, group_by, background)
    }

    /// Convert integer intervals to float by multiplying start/stop by `factor`.
    ///
    /// All metadata columns are preserved unchanged.
    pub fn dequantize(&self, factor: f64) -> Result<IntervalTable<Float>> {
        crate::ops::quantize::dequantize_impl(self, factor)
    }
}

// --- Float-specific methods ---

impl IntervalTable<Float> {
    /// Create a new float interval table from start and stop arrays.
    ///
    /// Validates that no bound is NaN and start <= stop on every row.
    pub fn new(start: Vec<f64>, stop: Vec<f64>) -> Result<Self> {
        if start.len() != stop.len() {
            return Err(Error::LengthMismatch {
                start_len: start.len(),
                stop_len: stop.len(),
            });
        }
        validate_bounds::<Float>(&start, &stop)?;

        let schema = Arc::new(
            Schema::new()
                .column(START_KEY, DType::F64, ColumnShape::Scalar)?
                .column(STOP_KEY, DType::F64, ColumnShape::Scalar)?,
        );
        let start_n = start.len();
        let stop_n = stop.len();
        let store = DataStore::new(schema)
            .with_column(
                START_KEY,
                ColumnBuffer::from_vec(start).into_column(IxDyn(&[start_n]))?,
            )?
            .with_column(
                STOP_KEY,
                ColumnBuffer::from_vec(stop).into_column(IxDyn(&[stop_n]))?,
            )?;
        let view = CollectionView::new(Arc::new(store));
        Ok(Self {
            view,
            _marker: PhantomData,
        })
    }

    /// Access start values as f64 vec.
    pub fn start(&self) -> Vec<f64> {
        Float::start(&self.view)
            .expect("invariant: start column guaranteed by IntervalTable construction")
    }

    /// Access stop values as f64 vec.
    pub fn stop(&self) -> Vec<f64> {
        Float::stop(&self.view)
            .expect("invariant: stop column guaranteed by IntervalTable construction")
    }

    /// Convert float intervals to integer by dividing start/stop by `factor` and rounding.
    ///
    /// - `factor: None` — one over the least common denominator of all start/stop
    ///   values, 1.0 if all of them are integer-valued. Returns
    ///   `Err(NoCommonStep)` if the values have no common step.
    /// - `factor: Some(f)` — use the provided factor; returns `Err(PrecisionLoss)` if lossy.
    ///
    /// All metadata columns are preserved unchanged.
    pub fn quantize(&self, factor: Option<f64>) -> Result<(IntervalTable<Integer>, f64)> {
        crate::ops::quantize::quantize_impl(self, factor)
    }

    /// Promote a float table to integer bounds when every start/stop value is
    /// already integer-valued (lies exactly on the integer timestamp grid).
    ///
    /// Equivalent to `quantize(Some(1.0))` for integral bounds: divides by a
    /// factor of 1.0 and rounds, so values are reinterpreted unchanged. Does NOT
    /// perform a units conversion: bounds in another unit (e.g. seconds) can be
    /// integer-valued yet still wrong as timestamps, so the caller must use
    /// `quantize(factor)` explicitly for those.
    ///
    /// Returns `Err(Error::NonIntegerBounds)` if any bound is fractional. An
    /// infinite bound is NOT caught here (`f64::INFINITY.round() == f64::INFINITY`,
    /// so `first_fractional` passes it over); it is rejected downstream by
    /// `quantize`'s `validate_finite` as `Error::NonFiniteValue`. NaN cannot occur
    /// (rejected at `IntervalTable` construction).
    /// All metadata columns are preserved unchanged.
    pub fn promote_integer_valued(&self) -> Result<IntervalTable<Integer>> {
        let starts = self.start();
        let stops = self.stop();
        if let Some(value) = first_fractional(&starts).or_else(|| first_fractional(&stops)) {
            return Err(Error::NonIntegerBounds { value });
        }
        // factor 1.0 is lossless here; reuse quantize_impl (metadata copy + checks).
        let (table, _factor) = self.quantize(Some(1.0))?;
        Ok(table)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{column_from_strings, column_from_strings_with_dtype};
    use columnar_store::{CategoricalDtype, ColumnBuffer, ColumnWriter, I64};
    use ndarray::IxDyn;

    /// Build a `CollectionView` directly from named bound columns.
    ///
    /// The constructors validate, so a view they would reject cannot be
    /// obtained from a table.
    fn raw_view<S: IntervalBound>(columns: &[(&str, Vec<S::Value>)]) -> CollectionView {
        let mut schema = Schema::new();
        for (name, _) in columns {
            schema = schema
                .column(*name, S::EXPECTED_DTYPE, ColumnShape::Scalar)
                .unwrap();
        }
        let mut store = DataStore::new(Arc::new(schema));
        for (name, values) in columns {
            store = store
                .with_column(*name, S::column_from_values(values.clone()).unwrap())
                .unwrap();
        }
        CollectionView::new(Arc::new(store))
    }

    /// Read a categorical column back as decoded strings via store-level access.
    fn read_cat_strings(table: &IntervalTable<impl IntervalBound>, col_name: &str) -> Vec<String> {
        let store = table.view().to_store().unwrap();
        let raw = store.column(&ColumnKey::new(col_name)).unwrap();
        let (codes, dtype) = raw.as_categorical().unwrap();
        codes
            .iter()
            .map(|&c| dtype.decode(c).unwrap().to_string())
            .collect()
    }

    // --- Integer IntervalTable tests ---

    #[test]
    fn new_integer_table() {
        let table = IntervalTable::<Integer>::new(vec![0, 10, 20], vec![5, 15, 25]).unwrap();
        assert_eq!(table.len(), 3);
        assert!(!table.is_empty());
        assert_eq!(table.start(), vec![0, 10, 20]);
        assert_eq!(table.stop(), vec![5, 15, 25]);
    }

    #[test]
    fn new_integer_empty() {
        let table = IntervalTable::<Integer>::new(vec![], vec![]).unwrap();
        assert_eq!(table.len(), 0);
        assert!(table.is_empty());
    }

    #[test]
    fn new_integer_invalid_duration() {
        let result = IntervalTable::<Integer>::new(vec![10, 5], vec![5, 10]);
        let err = result.unwrap_err();
        match err {
            Error::InvalidDuration { row, .. } => assert_eq!(row, 0),
            _ => panic!("expected InvalidDuration"),
        }
    }

    #[test]
    fn new_integer_length_mismatch() {
        let result = IntervalTable::<Integer>::new(vec![0, 10], vec![5]);
        assert!(matches!(result, Err(Error::LengthMismatch { .. })));
    }

    #[test]
    fn new_integer_zero_width() {
        // start == stop is valid (zero-width interval)
        let table = IntervalTable::<Integer>::new(vec![5], vec![5]).unwrap();
        assert_eq!(table.len(), 1);
        assert_eq!(table.start(), vec![5]);
        assert_eq!(table.stop(), vec![5]);
    }

    // --- Float IntervalTable tests ---

    #[test]
    fn new_float_table() {
        let table = IntervalTable::<Float>::new(vec![0.0, 1.0, 2.0], vec![0.5, 1.5, 2.5]).unwrap();
        assert_eq!(table.len(), 3);
        assert_eq!(table.start(), vec![0.0, 1.0, 2.0]);
        assert_eq!(table.stop(), vec![0.5, 1.5, 2.5]);
    }

    #[test]
    fn new_float_invalid_duration() {
        let result = IntervalTable::<Float>::new(vec![1.5], vec![0.5]);
        assert!(matches!(result, Err(Error::InvalidDuration { .. })));
    }

    #[test]
    fn new_float_rejects_nan() {
        assert!(matches!(
            IntervalTable::<Float>::new(vec![f64::NAN], vec![1.0]),
            Err(Error::NaNValue { row: 0 })
        ));
        assert!(matches!(
            IntervalTable::<Float>::new(vec![0.0], vec![f64::NAN]),
            Err(Error::NaNValue { row: 0 })
        ));
    }

    #[test]
    fn new_float_allows_infinity() {
        let table =
            IntervalTable::<Float>::new(vec![f64::NEG_INFINITY], vec![f64::INFINITY]).unwrap();
        assert_eq!(table.len(), 1);
    }

    // --- promote_integer_valued tests ---

    #[test]
    fn promote_integer_valued_accepts_integral_float() {
        let table = IntervalTable::<Float>::new(vec![3.0, 5.0], vec![4.0, 6.0]).unwrap();
        let promoted = table.promote_integer_valued().unwrap();
        assert_eq!(promoted.start(), vec![3, 5]);
        assert_eq!(promoted.stop(), vec![4, 6]);
    }

    #[test]
    fn promote_integer_valued_rejects_fractional() {
        let table = IntervalTable::<Float>::new(vec![3.5], vec![4.5]).unwrap();
        assert_eq!(
            table.promote_integer_valued().unwrap_err().to_string(),
            "interval bounds are not all integer-valued, for example 3.5; they must be integer \
             timestamps. For bounds in seconds, round them to multiples of the timestep, as in \
             np.round(start / timestep) * timestep, and then call quantize(timestep)"
        );
    }

    #[test]
    fn promote_integer_valued_rejects_infinite_as_non_finite() {
        // inf is no fraction (inf.round() == inf), then validate_finite rejects.
        let table = IntervalTable::<Float>::new(vec![3.0], vec![f64::INFINITY]).unwrap();
        let result = table.promote_integer_valued();
        assert!(matches!(result, Err(Error::NonFiniteValue)));
    }

    #[test]
    fn promote_integer_valued_empty_table() {
        let table = IntervalTable::<Float>::new(vec![], vec![]).unwrap();
        let promoted = table.promote_integer_valued().unwrap();
        assert_eq!(promoted.len(), 0);
    }

    #[test]
    fn promote_integer_valued_preserves_metadata() {
        let mut actor_buf = ColumnBuffer::<i64>::new(&[2], None).unwrap();
        actor_buf.extend_from_slice(&[7, 9]).unwrap();
        let actor_col = actor_buf.into_column(IxDyn(&[2])).unwrap();

        let table = IntervalTable::<Float>::new(vec![3.0, 5.0], vec![4.0, 6.0])
            .unwrap()
            .with_column("category", column_from_strings(&["A", "B"]))
            .unwrap()
            .with_column("actor", actor_col)
            .unwrap();

        let promoted = table.promote_integer_valued().unwrap();
        assert_eq!(promoted.start(), vec![3, 5]);
        assert_eq!(promoted.stop(), vec![4, 6]);
        // categorical category column labels survive
        assert_eq!(read_cat_strings(&promoted, "category"), vec!["A", "B"]);
        // I64 actor column values survive unchanged
        let store = promoted.view().to_store().unwrap();
        let actor = store.column(&ColumnKey::new("actor")).unwrap();
        let view = actor.as_i64_view().unwrap();
        let values: Vec<i64> = view.iter().copied().collect();
        assert_eq!(values, vec![7, 9]);
    }

    // --- with_column tests ---

    #[test]
    fn with_column_adds_metadata() {
        let table = IntervalTable::<Integer>::new(vec![0, 10, 20], vec![5, 15, 25])
            .unwrap()
            .with_column("category", column_from_strings(&["A", "B", "A"]))
            .unwrap();

        assert_eq!(table.len(), 3);
        // Verify the column is accessible via store-level categorical access
        let vals = read_cat_strings(&table, "category");
        assert_eq!(vals, vec!["A", "B", "A"]);
        // start/stop still accessible
        assert_eq!(table.start(), vec![0, 10, 20]);
    }

    #[test]
    fn with_column_rejects_nd() {
        let table = IntervalTable::<Integer>::new(vec![0, 10], vec![5, 15]).unwrap();
        let mut buf = ColumnBuffer::<f64>::new(&[2, 3], None).unwrap();
        buf.extend_from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
            .unwrap();
        let nd_col = buf.into_column(IxDyn(&[2, 3])).unwrap();
        let result = table.with_column("nd", nd_col);
        assert!(matches!(result, Err(Error::ColumnNotScalar { .. })));
    }

    // --- with_sorted_start tests ---

    #[test]
    fn with_sorted_start_sorts() {
        let table = IntervalTable::<Integer>::new(vec![20, 0, 10], vec![25, 5, 15])
            .unwrap()
            .with_sorted_start()
            .unwrap();
        assert_eq!(table.start(), vec![0, 10, 20]);
        assert_eq!(table.stop(), vec![5, 15, 25]);
    }

    #[test]
    fn with_sorted_start_preserves_metadata() {
        let table = IntervalTable::<Integer>::new(vec![20, 0, 10], vec![25, 5, 15])
            .unwrap()
            .with_column("label", column_from_strings(&["C", "A", "B"]))
            .unwrap()
            .with_sorted_start()
            .unwrap();

        assert_eq!(table.start(), vec![0, 10, 20]);
        let vals = read_cat_strings(&table, "label");
        assert_eq!(vals, vec!["A", "B", "C"]);
    }

    #[test]
    fn with_sorted_start_empty() {
        let table = IntervalTable::<Integer>::new(vec![], vec![])
            .unwrap()
            .with_sorted_start()
            .unwrap();
        assert!(table.is_empty());
    }

    // --- view access ---

    #[test]
    fn view_is_accessible() {
        let table = IntervalTable::<Integer>::new(vec![0, 10], vec![5, 15]).unwrap();
        let view = table.view();
        assert_eq!(view.len(), 2);
    }

    // --- clone ---

    #[test]
    fn table_is_cloneable() {
        let table = IntervalTable::<Integer>::new(vec![0, 10], vec![5, 15]).unwrap();
        let table2 = table.clone();
        assert_eq!(table.len(), table2.len());
        assert_eq!(table.start(), table2.start());
    }

    // --- type inference ---

    #[test]
    fn type_inference_integer() {
        let _table: IntervalTable<Integer> =
            IntervalTable::<Integer>::new(vec![0, 10], vec![5, 15]).unwrap();
    }

    #[test]
    fn type_inference_float() {
        let _table: IntervalTable<Float> =
            IntervalTable::<Float>::new(vec![0.0, 1.0], vec![0.5, 1.5]).unwrap();
    }

    // --- from_view tests ---

    #[test]
    fn from_view_valid() {
        let table = IntervalTable::<Integer>::new(vec![0, 5], vec![3, 8]).unwrap();
        let view = table.view().clone();
        let table2 = IntervalTable::<Integer>::from_view(view).unwrap();
        assert_eq!(table2.start(), vec![0, 5]);
        assert_eq!(table2.stop(), vec![3, 8]);
    }

    #[test]
    fn from_view_preserves_metadata() {
        let table = IntervalTable::<Integer>::new(vec![0], vec![5])
            .unwrap()
            .with_column("cat", column_from_strings(&["a"]))
            .unwrap();
        let view = table.view().clone();
        let table2 = IntervalTable::<Integer>::from_view(view).unwrap();
        assert_eq!(table2.len(), 1);
        let vals = read_cat_strings(&table2, "cat");
        assert_eq!(vals, vec!["a"]);
    }

    #[test]
    fn from_view_empty() {
        let table = IntervalTable::<Integer>::new(vec![], vec![]).unwrap();
        let view = table.view().clone();
        let table2 = IntervalTable::<Integer>::from_view(view).unwrap();
        assert_eq!(table2.len(), 0);
    }

    #[test]
    fn from_view_slice() {
        let table = IntervalTable::<Integer>::new(vec![0, 5, 10], vec![3, 8, 15]).unwrap();
        let view = table.view().slice(1..3).unwrap();
        let table2 = IntervalTable::<Integer>::from_view(view).unwrap();
        assert_eq!(table2.len(), 2);
        assert_eq!(table2.start(), vec![5, 10]);
        assert_eq!(table2.stop(), vec![8, 15]);
    }

    #[test]
    fn from_view_missing_start_errors() {
        let view = raw_view::<Integer>(&[("x", vec![1])]);
        let result = IntervalTable::<Integer>::from_view(view);
        assert!(result.is_err());
    }

    #[test]
    fn from_view_float() {
        let table = IntervalTable::<Float>::new(vec![0.0, 1.5], vec![1.0, 3.0]).unwrap();
        let view = table.view().clone();
        let table2 = IntervalTable::<Float>::from_view(view).unwrap();
        assert_eq!(table2.start(), vec![0.0, 1.5]);
        assert_eq!(table2.stop(), vec![1.0, 3.0]);
    }

    #[test]
    fn from_view_invalid_duration_errors() {
        let view = raw_view::<Integer>(&[("start", vec![10]), ("stop", vec![5])]);
        let result = IntervalTable::<Integer>::from_view(view);
        assert!(matches!(result, Err(Error::InvalidDuration { row: 0, .. })));
    }

    #[test]
    fn from_view_rejects_nan() {
        let view = raw_view::<Float>(&[("start", vec![f64::NAN]), ("stop", vec![1.0])]);
        let result = IntervalTable::<Float>::from_view(view);
        assert!(matches!(result, Err(Error::NaNValue { row: 0 })));
    }

    #[test]
    fn validate_bounds_reports_an_inversion_before_a_later_nan() {
        let view = raw_view::<Float>(&[
            ("start", vec![0.0, 5.0, 0.0, f64::NAN]),
            ("stop", vec![1.0, 1.0, 1.0, 5.0]),
        ]);
        assert!(matches!(
            IntervalTable::<Float>::from_view(view),
            Err(Error::InvalidDuration { row: 1, .. })
        ));
    }

    // --- select_metadata_columns tests ---

    fn make_table_with_meta() -> IntervalTable<Integer> {
        IntervalTable::<Integer>::new(vec![0, 10, 20], vec![5, 15, 25])
            .unwrap()
            .with_column("cat", column_from_strings(&["A", "B", "C"]))
            .unwrap()
            .with_column("score", {
                let v = vec![1i64, 2, 3];
                let n = v.len();
                ColumnBuffer::from_vec(v).into_column(IxDyn(&[n])).unwrap()
            })
            .unwrap()
    }

    #[test]
    fn select_metadata_columns_keeps_start_stop_and_named() {
        let table = make_table_with_meta();
        let result = table.select_metadata_columns(&["cat"]).unwrap();

        // start/stop preserved
        assert_eq!(result.start(), vec![0, 10, 20]);
        assert_eq!(result.stop(), vec![5, 15, 25]);

        // named column preserved
        let vals = read_cat_strings(&result, "cat");
        assert_eq!(vals, vec!["A", "B", "C"]);
    }

    #[test]
    fn select_metadata_columns_strips_other_columns() {
        let table = make_table_with_meta();
        let result = table.select_metadata_columns(&["cat"]).unwrap();

        // "score" should be gone
        let score_key = TypedKey::<I64>::new("score");
        assert!(result.column(&score_key).is_err());
    }

    #[test]
    fn select_metadata_columns_empty_keys_returns_start_stop_only() {
        let table = make_table_with_meta();
        let result = table.select_metadata_columns(&[]).unwrap();

        assert_eq!(result.start(), vec![0, 10, 20]);
        assert_eq!(result.stop(), vec![5, 15, 25]);

        // metadata columns should be gone — check by ColumnKey
        let store = result.view().to_store().unwrap();
        assert!(store.column(&ColumnKey::new("cat")).is_err());
        let score_key = TypedKey::<I64>::new("score");
        assert!(result.column(&score_key).is_err());
    }

    #[test]
    fn select_metadata_columns_missing_key_errors() {
        let table = make_table_with_meta();
        let result = table.select_metadata_columns(&["nonexistent"]);
        assert!(result.is_err());
        // The error should wrap a MissingKey
        match result.unwrap_err() {
            Error::Data(columnar_store::Error::MissingKey(k)) => {
                assert_eq!(k.as_str(), "nonexistent");
            }
            other => panic!("expected Data(MissingKey), got {other:?}"),
        }
    }

    #[test]
    fn select_metadata_columns_data_unchanged() {
        let table = make_table_with_meta();
        let result = table.select_metadata_columns(&["cat", "score"]).unwrap();

        assert_eq!(result.len(), 3);
        assert_eq!(result.start(), vec![0, 10, 20]);
        assert_eq!(result.stop(), vec![5, 15, 25]);

        let score_key = TypedKey::<I64>::new("score");
        let scores: Vec<i64> = result.column_values(&score_key).unwrap();
        assert_eq!(scores, vec![1, 2, 3]);
    }

    #[test]
    fn select_mask_filters_rows() {
        let table = IntervalTable::<Integer>::new(vec![0, 5, 10], vec![4, 9, 14])
            .unwrap()
            .with_column("label", column_from_strings(&["a", "b", "c"]))
            .unwrap();
        let filtered = table.select_mask(&[true, false, true]).unwrap();
        assert_eq!(filtered.len(), 2);
        assert_eq!(filtered.start(), vec![0, 10]);
        assert_eq!(filtered.stop(), vec![4, 14]);
    }

    #[test]
    fn select_indices_selects_rows() {
        let table = IntervalTable::<Integer>::new(vec![0, 5, 10], vec![4, 9, 14])
            .unwrap()
            .with_column("label", column_from_strings(&["a", "b", "c"]))
            .unwrap();
        let selected = table.select_indices(&[2, 0]).unwrap();
        assert_eq!(selected.len(), 2);
        assert_eq!(selected.start(), vec![10, 0]);
        assert_eq!(selected.stop(), vec![14, 4]);
    }

    #[test]
    fn select_metadata_columns_works_on_float_table() {
        let table = IntervalTable::<Float>::new(vec![0.0, 1.0], vec![0.5, 1.5])
            .unwrap()
            .with_column("tag", column_from_strings(&["x", "y"]))
            .unwrap()
            .with_column("val", {
                let v = vec![10i64, 20];
                let n = v.len();
                ColumnBuffer::from_vec(v).into_column(IxDyn(&[n])).unwrap()
            })
            .unwrap();

        let result = table.select_metadata_columns(&["tag"]).unwrap();

        assert_eq!(result.start(), vec![0.0, 1.0]);
        assert_eq!(result.stop(), vec![0.5, 1.5]);

        let tags = read_cat_strings(&result, "tag");
        assert_eq!(tags, vec!["x", "y"]);

        // "val" should be stripped
        let val_key = TypedKey::<I64>::new("val");
        assert!(result.column(&val_key).is_err());
    }

    // --- slice tests ---

    #[test]
    fn slice_returns_subtable() {
        let table = IntervalTable::<Integer>::new(vec![0, 5, 10, 15], vec![4, 9, 14, 19]).unwrap();
        let sliced = table.slice(1..3).unwrap();
        assert_eq!(sliced.len(), 2);
        assert_eq!(sliced.start(), vec![5, 10]);
        assert_eq!(sliced.stop(), vec![9, 14]);
    }

    #[test]
    fn slice_empty_range() {
        let table = IntervalTable::<Integer>::new(vec![0, 5], vec![4, 9]).unwrap();
        let sliced = table.slice(1..1).unwrap();
        assert_eq!(sliced.len(), 0);
    }

    #[test]
    fn slice_preserves_metadata() {
        let table = IntervalTable::<Integer>::new(vec![0, 5, 10], vec![4, 9, 14])
            .unwrap()
            .with_column("label", column_from_strings(&["a", "b", "c"]))
            .unwrap();
        let sliced = table.slice(0..2).unwrap();
        assert_eq!(sliced.len(), 2);
        let vals = read_cat_strings(&sliced, "label");
        assert_eq!(vals, vec!["a", "b"]);
    }

    // --- select_ranges tests ---

    #[test]
    fn select_ranges_returns_subtable() {
        let table =
            IntervalTable::<Integer>::new(vec![0, 5, 10, 15, 20], vec![4, 9, 14, 19, 24]).unwrap();
        let selected = table.select_ranges(&[0..2, 3..5]).unwrap();
        assert_eq!(selected.len(), 4);
        assert_eq!(selected.start(), vec![0, 5, 15, 20]);
        assert_eq!(selected.stop(), vec![4, 9, 19, 24]);
    }

    // --- Schema delegation tests ---

    #[test]
    fn columns_returns_metadata_keys() {
        let table = IntervalTable::<Integer>::new(vec![0, 10], vec![5, 15])
            .unwrap()
            .with_column("cat", column_from_strings(&["A", "B"]))
            .unwrap();
        let cols: Vec<&str> = table.columns().iter().map(|k| k.as_str()).collect();
        // start, stop first, then alphabetical
        assert_eq!(cols, vec!["start", "stop", "cat"]);
    }

    #[test]
    fn dtype_for_returns_dtype() {
        let table = IntervalTable::<Integer>::new(vec![0], vec![5]).unwrap();
        assert_eq!(
            table.dtype_for(&ColumnKey::new("start")).unwrap(),
            &DType::I64
        );
        assert!(table.dtype_for(&ColumnKey::new("nonexistent")).is_err());
    }

    // --- concatenate tests ---

    #[test]
    fn concatenate_two_tables() {
        let t1 = IntervalTable::<Integer>::new(vec![0, 5], vec![4, 9]).unwrap();
        let t2 = IntervalTable::<Integer>::new(vec![10, 15], vec![14, 19]).unwrap();
        let combined = IntervalTable::concatenate(&[&t1, &t2]).unwrap();
        assert_eq!(combined.len(), 4);
        assert_eq!(combined.start(), vec![0, 5, 10, 15]);
        assert_eq!(combined.stop(), vec![4, 9, 14, 19]);
    }

    #[test]
    fn concatenate_preserves_metadata() {
        // Both tables must share the same CategoricalDtype for concatenation to succeed.
        let shared_dtype = Arc::new(CategoricalDtype::new(vec!["A".into(), "B".into()]).unwrap());
        let t1 = IntervalTable::<Integer>::new(vec![0], vec![4])
            .unwrap()
            .with_column(
                "cat",
                column_from_strings_with_dtype(&["A"], Arc::clone(&shared_dtype)),
            )
            .unwrap();
        let t2 = IntervalTable::<Integer>::new(vec![5], vec![9])
            .unwrap()
            .with_column(
                "cat",
                column_from_strings_with_dtype(&["B"], Arc::clone(&shared_dtype)),
            )
            .unwrap();
        let combined = IntervalTable::concatenate(&[&t1, &t2]).unwrap();
        assert_eq!(combined.len(), 2);
        let vals = read_cat_strings(&combined, "cat");
        assert_eq!(vals, vec!["A", "B"]);
    }

    #[test]
    fn concatenate_single_table() {
        let t = IntervalTable::<Integer>::new(vec![0, 5], vec![4, 9]).unwrap();
        let combined = IntervalTable::concatenate(&[&t]).unwrap();
        assert_eq!(combined.len(), 2);
        assert_eq!(combined.start(), vec![0, 5]);
    }

    #[test]
    fn concatenate_float_tables() {
        let t1 = IntervalTable::<Float>::new(vec![0.0], vec![1.0]).unwrap();
        let t2 = IntervalTable::<Float>::new(vec![2.0], vec![3.0]).unwrap();
        let combined = IntervalTable::concatenate(&[&t1, &t2]).unwrap();
        assert_eq!(combined.len(), 2);
        assert_eq!(combined.start(), vec![0.0, 2.0]);
    }

    #[test]
    fn concatenate_empty_slice_errors() {
        let result = IntervalTable::<Integer>::concatenate(&[]);
        assert!(result.is_err());
    }

    // --- partition_by tests ---

    #[test]
    fn partition_by_empty_keys_returns_whole_table() {
        let table = IntervalTable::<Integer>::new(vec![0, 5], vec![4, 9]).unwrap();
        let partitions = table.partition_by(&[]).unwrap();
        assert_eq!(partitions.len(), 1);
        assert_eq!(partitions[0].0, vec![]);
        assert_eq!(partitions[0].1.len(), 2);
    }

    #[test]
    fn partition_by_groups_correctly() {
        let table = IntervalTable::<Integer>::new(vec![0, 5, 10], vec![4, 9, 14])
            .unwrap()
            .with_column("cat", column_from_strings(&["A", "B", "A"]))
            .unwrap();
        let partitions = table.partition_by(&[ColumnKey::new("cat")]).unwrap();
        assert_eq!(partitions.len(), 2);
        // BTreeMap order: A < B
        assert_eq!(partitions[0].1.len(), 2); // two "A" rows
        assert_eq!(partitions[1].1.len(), 1); // one "B" row
    }

    #[test]
    fn partition_by_sorted_groups_correctly() {
        let table = IntervalTable::<Integer>::new(vec![0, 5, 10], vec![4, 9, 14])
            .unwrap()
            .with_column("cat", column_from_strings(&["A", "A", "B"]))
            .unwrap();
        let partitions = table.partition_by_sorted(&[ColumnKey::new("cat")]).unwrap();
        assert_eq!(partitions.len(), 2);
        assert_eq!(partitions[0].1.len(), 2); // two "A" rows
        assert_eq!(partitions[0].1.start(), vec![0, 5]);
        assert_eq!(partitions[1].1.len(), 1); // one "B" row
        assert_eq!(partitions[1].1.start(), vec![10]);
    }

    #[test]
    fn partition_by_preserves_interval_type() {
        let table = IntervalTable::<Float>::new(vec![0.0, 1.0], vec![0.5, 1.5])
            .unwrap()
            .with_column("g", column_from_strings(&["x", "y"]))
            .unwrap();
        let partitions = table.partition_by(&[ColumnKey::new("g")]).unwrap();
        assert_eq!(partitions.len(), 2);
        // Each partition is a valid IntervalTable<Float>
        assert_eq!(partitions[0].1.start(), vec![0.0]);
        assert_eq!(partitions[1].1.start(), vec![1.0]);
    }
}
