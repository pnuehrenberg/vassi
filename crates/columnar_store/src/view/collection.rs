use std::ops::Range;
use std::sync::Arc;

use crate::categorical::CategoricalDtype;
use crate::column_slice::ColumnSlice;
use crate::error::{Error, Result};
use crate::row::RowRef;
use crate::schema::Schema;
use crate::selector::{Selector, SelectorRepr};
use crate::store::DataStore;
use crate::types::{ColumnElement, ColumnKey, DType, DiscreteScalar, I64, TypedKey};

/// Immutable view over a DataStore. Zero-copy.
///
/// All operations return either borrowed data or new views.
/// No operation modifies the underlying DataStore.
#[derive(Clone, Debug)]
pub struct CollectionView {
    store: Arc<DataStore>,
    selector: Selector,
}

impl CollectionView {
    // --- Construction ---

    /// View over entire store.
    pub fn new(store: Arc<DataStore>) -> Self {
        Self {
            store,
            selector: Selector::all(),
        }
    }

    /// View with a specific selector.
    ///
    /// Returns `Error::IndexOutOfBounds` or `Error::StopOutOfBounds` if the
    /// selector is out-of-bounds for the given store.
    pub fn with_selector(store: Arc<DataStore>, selector: Selector) -> Result<Self> {
        selector.validate(store.len())?;
        Ok(Self { store, selector })
    }

    // --- Read-only properties ---

    pub fn len(&self) -> usize {
        self.selector.len(self.store.len())
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn schema(&self) -> &Schema {
        self.store.schema()
    }

    pub fn keys(&self) -> Vec<&ColumnKey> {
        self.store.keys()
    }

    pub fn store(&self) -> &Arc<DataStore> {
        &self.store
    }

    pub fn selector(&self) -> &Selector {
        &self.selector
    }

    // --- Column access (zero-copy) ---

    /// Access a column as a typed slice view.
    ///
    /// # Example
    /// ```
    /// use columnar_store::*;
    /// use ndarray::IxDyn;
    /// use std::sync::Arc;
    /// # fn main() -> Result<()> {
    /// let x_key = TypedKey::<F64>::new("x");
    /// let id_key = TypedKey::<I64>::new("identity");
    ///
    /// # let schema = Arc::new(Schema::new()
    /// #     .column("x", DType::F64, ColumnShape::Scalar)?
    /// #     .column("identity", DType::I64, ColumnShape::Scalar)?);
    /// # let mut x_buf = ColumnBuffer::<f64>::new(&[2], None)?;
    /// # x_buf.extend_from_slice(&[1.0, 2.0])?;
    /// # let mut id_buf = ColumnBuffer::<i64>::new(&[2], None)?;
    /// # id_buf.extend_from_slice(&[1, 1])?;
    /// # let store = Arc::new(DataStore::new(schema)
    /// #     .with_column("x", x_buf.into_column(IxDyn(&[2]))?)?
    /// #     .with_column("identity", id_buf.into_column(IxDyn(&[2]))?)?);
    /// # let view = CollectionView::new(store);
    /// let x: ColumnSlice<'_, F64> = view.column(&x_key)?;
    /// let id: ColumnSlice<'_, I64> = view.column(&id_key)?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn column<T: ColumnElement>(&self, key: &TypedKey<T>) -> Result<ColumnSlice<'_, T>> {
        let col = self.store.column(key.key())?;
        T::extract_slice(col, &self.selector).map_err(|err| err.of_column(key.key()))
    }

    /// Read a column's values, one per row of this view.
    ///
    /// Prefer this over `column(...)` followed by `to_vec()`. It names the
    /// column in the error, which a detached slice cannot. Categorical columns
    /// yield their raw codes.
    ///
    /// # Errors
    ///
    /// Returns [`Error::MissingKey`] when the column is absent,
    /// [`Error::TypeMismatch`] when its element type differs from `T`, and
    /// [`Error::NonScalarSlice`] when it has trailing dimensions.
    pub fn column_values<T: ColumnElement>(&self, key: &TypedKey<T>) -> Result<Vec<T::Value>> {
        let slice = self.column(key)?;
        T::slice_to_vec(&slice).map_err(|err| err.of_column(key.key()))
    }

    // --- Row access (read-only) ---

    /// Single row accessor (no allocation).
    pub fn row(&self, local_index: usize) -> Result<RowRef<'_>> {
        let abs_index = self
            .selector
            .absolute_index(local_index, self.store.len())
            .ok_or(Error::IndexOutOfBounds {
                index: local_index,
                len: self.len(),
            })?;
        RowRef::new(&self.store, abs_index)
    }

    /// Iterator over all rows.
    pub fn rows(&self) -> impl Iterator<Item = RowRef<'_>> {
        (0..self.len()).filter_map(move |i| self.row(i).ok())
    }

    // --- Sub-views (zero-copy, returns new views) ---

    /// Contiguous slice.
    pub fn slice(&self, range: Range<usize>) -> Result<Self> {
        let new_selector = self.selector.slice(range, self.store.len())?;
        Ok(Self {
            store: Arc::clone(&self.store),
            selector: new_selector,
        })
    }

    /// Selection by boolean mask.
    pub fn select_mask(&self, mask: &[bool]) -> Result<Self> {
        if mask.len() != self.len() {
            return Err(Error::LengthMismatch {
                data: "mask".to_string(),
                expected: self.len(),
                got: mask.len(),
            });
        }
        let indices: Vec<usize> = self
            .selector
            .iter_indices(self.store.len())
            .zip(mask.iter())
            .filter_map(|(idx, &keep)| if keep { Some(idx) } else { None })
            .collect();
        let selector = crate::selector::normalize(
            Selector {
                repr: SelectorRepr::Indices(indices.into()),
            },
            self.store.len(),
        );
        Ok(Self {
            store: Arc::clone(&self.store),
            selector,
        })
    }

    /// Selection by index array.
    pub fn select_indices(&self, indices: &[usize]) -> Result<Self> {
        let new_selector = self.selector.compose(
            &Selector {
                repr: SelectorRepr::Indices(indices.to_vec().into()),
            },
            self.store.len(),
        )?;
        Ok(Self {
            store: Arc::clone(&self.store),
            selector: new_selector,
        })
    }

    /// Column projection — returns a new view over a store containing only the specified columns.
    ///
    /// Row count and selector are preserved.
    ///
    /// # Errors
    ///
    /// Returns [`Error::MissingKey`] for the first requested key that is
    /// not in the schema.
    pub fn select_columns(&self, keys: &[ColumnKey]) -> Result<Self> {
        let new_store = self.store.select_columns(keys)?;
        Ok(Self {
            store: new_store,
            selector: self.selector.clone(),
        })
    }

    /// Selection by multiple ranges, in the given order. Ranges may overlap.
    pub fn select_ranges(&self, ranges: &[Range<usize>]) -> Result<Self> {
        let new_selector = self.selector.compose(
            &Selector {
                repr: SelectorRepr::Ranges(ranges.to_vec().into()),
            },
            self.store.len(),
        )?;
        Ok(Self {
            store: Arc::clone(&self.store),
            selector: new_selector,
        })
    }

    /// Merge multiple inner-view selectors into a single sub-view.
    ///
    /// Each inner selector indexes into `self`'s logical (view-relative) space.
    /// The result covers the union of all inner views' rows in order, composed
    /// with `self`'s selector for correct store-relative indices.
    pub fn select_composed(&self, inner_views: &[&Selector]) -> Result<Self> {
        let view_len = self.len();
        for inner in inner_views {
            inner.validate(view_len)?;
        }

        // Composing ranges avoids one index per row.
        let repr = if inner_views.iter().all(|c| c.is_range_like()) {
            let ranges: Vec<Range<usize>> = inner_views
                .iter()
                .flat_map(|c| c.to_ranges(view_len))
                .collect();
            SelectorRepr::Ranges(ranges.into())
        } else {
            let indices: Vec<usize> = inner_views
                .iter()
                .flat_map(|inner| inner.iter_indices(view_len))
                .collect();
            SelectorRepr::Indices(indices.into())
        };
        let merged = crate::selector::normalize(Selector { repr }, view_len);

        let new_selector = self.selector.compose(&merged, self.store.len())?;
        Ok(Self {
            store: Arc::clone(&self.store),
            selector: new_selector,
        })
    }

    /// Compute the selector of `inner` relative to `self`'s logical space.
    ///
    /// Both views must share the same backing store. The result `R` satisfies:
    /// `self.selector.compose(&R, store_len) ≈ inner.selector`
    ///
    /// This is the inverse of composition — it maps the inner view's physical
    /// (store-relative) indices back to logical positions in the outer view.
    pub fn relative_selector(&self, inner: &CollectionView) -> Result<Selector> {
        if !Arc::ptr_eq(&self.store, &inner.store) {
            return Err(Error::StoreMismatch);
        }
        self.selector.inverse_map(&inner.selector, self.store.len())
    }

    // --- Materialization (produces new DataStore) ---

    /// Produce a standalone DataStore containing only this view's rows.
    pub fn to_store(&self) -> Result<Arc<DataStore>> {
        match &self.selector.repr {
            SelectorRepr::All => Ok(Arc::clone(&self.store)),
            SelectorRepr::Range(r) => self.store.slice_range(r.clone()),
            SelectorRepr::Indices(indices) => self.store.gather(indices),
            SelectorRepr::Ranges(ranges) => {
                self.store.gather(&crate::selector::flatten_ranges(ranges))
            }
        }
    }

    /// Concatenate multiple views into a new DataStore.
    pub fn concatenate(views: &[&CollectionView]) -> Result<Arc<DataStore>> {
        if views.is_empty() {
            return Err(Error::Empty);
        }

        // Fast path: when all views share the same underlying store,
        // collect all selected indices and do a single gather.
        let first_store = &views[0].store;
        let all_same_store = views.iter().all(|v| Arc::ptr_eq(&v.store, first_store));

        if all_same_store {
            let store_len = first_store.len();
            let total: usize = views.iter().map(|v| v.len()).sum();
            let mut indices = Vec::with_capacity(total);
            for view in views {
                indices.extend(view.selector.iter_indices(store_len));
            }
            return first_store.gather(&indices);
        }

        // General path: materialize each view individually, then concatenate
        let stores: Vec<Arc<DataStore>> = views
            .iter()
            .map(|v| v.to_store())
            .collect::<Result<Vec<_>>>()?;
        let store_refs: Vec<&DataStore> = stores.iter().map(|s| s.as_ref()).collect();
        DataStore::concatenate(&store_refs)
    }

    // --- Grouping ---

    /// Partition view into sub-views grouped by column values.
    ///
    /// Returns `(group_key, sub_view)` pairs in deterministic order (sorted by key).
    /// Sub-views are zero-copy — created via `select_indices`.
    /// Rejects F64 group keys (not hashable).
    pub fn partition_by(
        &self,
        group_keys: &[ColumnKey],
    ) -> Result<Vec<(Vec<DiscreteScalar>, CollectionView)>> {
        use std::collections::BTreeMap;

        if group_keys.is_empty() {
            return Ok(vec![(vec![], self.clone())]);
        }

        // The map needs one key per row, so each row allocates a Vec with one
        // value per key column. The key columns themselves are not copied.
        let cols: Vec<KeyColumn<'_>> = group_keys
            .iter()
            .map(|k| KeyColumn::extract(self, k))
            .collect::<Result<Vec<_>>>()?;

        // Build groups: composite key -> list of local indices
        let n = self.len();
        let mut groups: BTreeMap<Vec<DiscreteScalar>, Vec<usize>> = BTreeMap::new();
        for local_idx in 0..n {
            let composite_key: Vec<DiscreteScalar> =
                cols.iter().map(|c| c.scalar_at(local_idx)).collect();
            groups.entry(composite_key).or_default().push(local_idx);
        }

        let mut result = Vec::new();
        for (key, indices) in groups {
            let sub_view = self.select_indices(&indices)?;
            result.push((key, sub_view));
        }
        Ok(result)
    }

    /// Partition view into sub-views, assuming data is sorted by group keys.
    ///
    /// Scans for contiguous group boundaries in O(N*K) where K = number of
    /// group keys. Returns Range-based sub-views (enabling zero-copy
    /// `to_store()`) when this view's selector is `All` or `Range`.
    /// If the selector is `Indices`, sub-views fall back to `Indices`
    /// (still correct, but `to_store()` uses gather instead of zero-copy).
    ///
    /// Returns `Error::NotSortedByGroup` if a previously-completed group
    /// key reappears (non-contiguous groups).
    pub fn partition_by_sorted(
        &self,
        group_keys: &[ColumnKey],
    ) -> Result<Vec<(Vec<DiscreteScalar>, CollectionView)>> {
        use std::collections::HashSet;

        if group_keys.is_empty() {
            return Ok(vec![(vec![], self.clone())]);
        }

        // Keys are compared in place; only a partition boundary allocates.
        let cols: Vec<KeyColumn<'_>> = group_keys
            .iter()
            .map(|k| KeyColumn::extract(self, k))
            .collect::<Result<Vec<_>>>()?;

        let n = self.len();
        if n == 0 {
            return Ok(vec![]);
        }

        let not_sorted = |key: &[DiscreteScalar]| Error::NotSortedByGroup {
            group: self.schema().describe_group(group_keys, key),
        };
        let mut result = Vec::new();
        let mut seen: HashSet<Vec<DiscreteScalar>> = HashSet::new();
        let mut group_start = 0;

        for i in 1..n {
            let changed = cols.iter().any(|col| !col.eq(i, group_start));
            if changed {
                let key: Vec<DiscreteScalar> =
                    cols.iter().map(|col| col.scalar_at(group_start)).collect();
                if !seen.insert(key.clone()) {
                    return Err(not_sorted(&key));
                }
                let sub_view = self.slice(group_start..i)?;
                result.push((key, sub_view));
                group_start = i;
            }
        }

        // Emit last group
        let key: Vec<DiscreteScalar> = cols.iter().map(|col| col.scalar_at(group_start)).collect();
        if !seen.insert(key.clone()) {
            return Err(not_sorted(&key));
        }
        let sub_view = self.slice(group_start..n)?;
        result.push((key, sub_view));

        Ok(result)
    }
}

// ---------------------------------------------------------------------------
// KeyColumn<'a> — typed, selector-aware partition-key accessor
// ---------------------------------------------------------------------------

/// Typed view over a single discrete partition-key column on a
/// `CollectionView`. Holds a `ColumnSlice` — selector-aware, zero-alloc,
/// laid out as a raw `&[i64]` / `&[u8]` under the hood.
///
/// Used by `partition_by_sorted` and `partition_by` to walk partition-key
/// columns without materialising a `Vec<DiscreteScalar>` for every row —
/// for a 1 M-row file x 2 keys that's ~32 MB of heap allocation avoided.
/// `DiscreteScalar` values are only materialised at partition boundaries
/// (num_groups x num_keys total), for the returned keys.
enum KeyColumn<'a> {
    I64(ColumnSlice<'a, I64>),
    Categorical(ColumnSlice<'a, CategoricalDtype>),
}

impl<'a> KeyColumn<'a> {
    /// Look up a partition key column on `view` by `ColumnKey`, validating:
    /// - the column exists in schema;
    /// - the column's shape is Scalar (rejects N-D columns with Error::NonScalarKeyColumn);
    /// - the column's dtype is I64 or Categorical (rejects F64 with Error::NotDiscrete).
    fn extract(view: &'a CollectionView, key: &ColumnKey) -> Result<Self> {
        let schema = view.store.schema();
        let dtype = schema.dtype_for(key)?;
        let shape = schema.shape_for(key)?;
        if !shape.is_scalar() {
            return Err(Error::NonScalarKeyColumn { key: key.clone() });
        }
        match dtype {
            DType::I64 => {
                let typed = TypedKey::<I64>::new(key.clone());
                Ok(KeyColumn::I64(view.column(&typed)?))
            }
            DType::Categorical(_) => {
                let typed = TypedKey::<CategoricalDtype>::new(key.clone());
                Ok(KeyColumn::Categorical(view.column(&typed)?))
            }
            DType::F64 => Err(Error::NotDiscrete {
                key: Some(key.clone()),
                got: DType::F64,
            }),
        }
    }

    /// True iff the row at local index `a` has the same value as the row
    /// at local index `b`. Both indices must be in `0..view.len()`.
    #[inline]
    fn eq(&self, a: usize, b: usize) -> bool {
        match self {
            KeyColumn::I64(s) => s.get(a) == s.get(b),
            KeyColumn::Categorical(s) => s.code(a) == s.code(b),
        }
    }

    /// Materialise the value at local index `idx` as a `DiscreteScalar`.
    /// Callers use this only at partition boundaries, not per-row on the
    /// hot path.
    #[inline]
    fn scalar_at(&self, idx: usize) -> DiscreteScalar {
        match self {
            KeyColumn::I64(s) => {
                DiscreteScalar::I64(*s.get(idx).expect("invariant: idx < view.len()"))
            }
            KeyColumn::Categorical(s) => {
                DiscreteScalar::Categorical(s.code(idx).expect("invariant: idx < view.len()"))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::Schema;
    use crate::store::DataStore;
    use crate::types::{Column, ColumnShape, DiscreteScalar, F64};

    fn test_store() -> Arc<DataStore> {
        let schema = Arc::new(
            Schema::new()
                .column("timestamp", DType::F64, ColumnShape::Scalar)
                .unwrap()
                .column("x", DType::F64, ColumnShape::Scalar)
                .unwrap()
                .column("identity", DType::I64, ColumnShape::Scalar)
                .unwrap(),
        );
        Arc::new(
            DataStore::new(schema)
                .with_column(
                    "timestamp",
                    Column::from_vec_f64(vec![1.0, 2.0, 3.0, 4.0, 5.0]),
                )
                .unwrap()
                .with_column(
                    "x",
                    Column::from_vec_f64(vec![10.0, 20.0, 30.0, 40.0, 50.0]),
                )
                .unwrap()
                .with_column("identity", Column::from_vec_i64(vec![1i64, 1, 1, 1, 1]))
                .unwrap(),
        )
    }

    #[test]
    fn view_new() {
        let store = test_store();
        let view = CollectionView::new(store);
        assert_eq!(view.len(), 5);
        assert!(!view.is_empty());
    }

    #[test]
    fn view_column() {
        let store = test_store();
        let view = CollectionView::new(store);
        let x = TypedKey::<F64>::new("x");
        let col = view.column(&x).unwrap();
        let vals: Vec<f64> = col.iter().unwrap().collect();
        assert_eq!(vals, vec![10.0, 20.0, 30.0, 40.0, 50.0]);
    }

    #[test]
    fn view_slice() {
        let store = test_store();
        let view = CollectionView::new(store);
        let sliced = view.slice(1..4).unwrap();
        assert_eq!(sliced.len(), 3);

        let x = TypedKey::<F64>::new("x");
        let col = sliced.column(&x).unwrap();
        let vals: Vec<f64> = col.iter().unwrap().collect();
        assert_eq!(vals, vec![20.0, 30.0, 40.0]);
    }

    #[test]
    fn view_nested_slice() {
        let store = test_store();
        let view = CollectionView::new(store);
        let sliced = view.slice(1..5).unwrap().slice(1..3).unwrap();
        assert_eq!(sliced.len(), 2);

        let x = TypedKey::<F64>::new("x");
        let col = sliced.column(&x).unwrap();
        let vals: Vec<f64> = col.iter().unwrap().collect();
        assert_eq!(vals, vec![30.0, 40.0]);
    }

    #[test]
    fn view_select_mask() {
        let store = test_store();
        let view = CollectionView::new(store);
        let mask = [true, false, true, false, true];
        let selected = view.select_mask(&mask).unwrap();
        assert_eq!(selected.len(), 3);

        let x = TypedKey::<F64>::new("x");
        let col = selected.column(&x).unwrap();
        let vals: Vec<f64> = col.iter().unwrap().collect();
        assert_eq!(vals, vec![10.0, 30.0, 50.0]);
    }

    #[test]
    fn view_select_indices() {
        let store = test_store();
        let view = CollectionView::new(store);
        let selected = view.select_indices(&[0, 4, 2]).unwrap();
        assert_eq!(selected.len(), 3);

        let x = TypedKey::<F64>::new("x");
        let col = selected.column(&x).unwrap();
        let vals: Vec<f64> = col.iter().unwrap().collect();
        assert_eq!(vals, vec![10.0, 50.0, 30.0]);
    }

    #[test]
    fn view_row() {
        let store = test_store();
        let view = CollectionView::new(store);
        let r = view.row(2).unwrap();
        match r.get(&ColumnKey::new("x")).unwrap() {
            crate::types::CellValue::Scalar(crate::types::Scalar::F64(v)) => {
                assert_eq!(v, 30.0)
            }
            other => panic!("expected Scalar(F64), got {other:?}"),
        }
    }

    #[test]
    fn view_rows_iterator() {
        let store = test_store();
        let view = CollectionView::new(store);
        let rows: Vec<_> = view.rows().collect();
        assert_eq!(rows.len(), 5);
    }

    #[test]
    fn view_to_store() {
        let store = test_store();
        let view = CollectionView::new(Arc::clone(&store));
        let sliced = view.slice(1..4).unwrap();
        let materialized = sliced.to_store().unwrap();
        assert_eq!(materialized.len(), 3);
    }

    #[test]
    fn view_concatenate() {
        let store = test_store();
        let view = CollectionView::new(store);
        let v1 = view.slice(0..2).unwrap();
        let v2 = view.slice(3..5).unwrap();
        let combined = CollectionView::concatenate(&[&v1, &v2]).unwrap();
        assert_eq!(combined.len(), 4);
    }

    #[test]
    fn view_is_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<CollectionView>();
    }

    #[test]
    fn view_clone() {
        let store = test_store();
        let view = CollectionView::new(store);
        let view2 = view.clone();
        assert_eq!(view.len(), view2.len());
    }

    #[test]
    fn sliced_view_row_access() {
        let store = test_store();
        let view = CollectionView::new(store);
        let sliced = view.slice(2..5).unwrap();
        let r = sliced.row(0).unwrap();
        match r.get(&ColumnKey::new("x")).unwrap() {
            crate::types::CellValue::Scalar(crate::types::Scalar::F64(v)) => {
                assert_eq!(v, 30.0)
            }
            other => panic!("expected Scalar(F64), got {other:?}"),
        }
    }

    #[test]
    fn indexed_view_row_access() {
        let store = test_store();
        let view = CollectionView::new(store);
        let indexed = view.select_indices(&[4, 2, 0]).unwrap();
        let r = indexed.row(0).unwrap();
        match r.get(&ColumnKey::new("x")).unwrap() {
            crate::types::CellValue::Scalar(crate::types::Scalar::F64(v)) => {
                assert_eq!(v, 50.0)
            }
            other => panic!("expected Scalar(F64), got {other:?}"),
        }
    }

    #[test]
    fn select_mask_all_true_normalizes_to_all() {
        let store = test_store();
        let view = CollectionView::new(store);
        let mask = vec![true; 5];
        let selected = view.select_mask(&mask).unwrap();
        assert!(selected.selector().is_all());
    }

    #[test]
    fn select_mask_contiguous_normalizes_to_range() {
        let store = test_store();
        let view = CollectionView::new(store);
        let mask = [false, true, true, true, false];
        let selected = view.select_mask(&mask).unwrap();
        assert_eq!(selected.selector().as_range(), Some(&(1..4)));
    }

    // --- partition_by tests ---

    fn grouped_store() -> Arc<DataStore> {
        let schema = Arc::new(
            Schema::new()
                .column("x", DType::F64, ColumnShape::Scalar)
                .unwrap()
                .column("group", DType::I64, ColumnShape::Scalar)
                .unwrap(),
        );
        Arc::new(
            DataStore::new(schema)
                .with_column(
                    "x",
                    Column::from_vec_f64(vec![10.0, 20.0, 30.0, 40.0, 50.0]),
                )
                .unwrap()
                .with_column("group", Column::from_vec_i64(vec![1i64, 2, 1, 2, 1]))
                .unwrap(),
        )
    }

    #[test]
    fn partition_by_empty_keys_returns_whole_view() {
        let store = grouped_store();
        let view = CollectionView::new(store);
        let groups = view.partition_by(&[]).unwrap();
        assert_eq!(groups.len(), 1);
        assert!(groups[0].0.is_empty());
        assert_eq!(groups[0].1.len(), 5);
    }

    #[test]
    fn partition_by_single_key() {
        let store = grouped_store();
        let view = CollectionView::new(store);
        let group_key = ColumnKey::new("group");
        let groups = view.partition_by(&[group_key]).unwrap();
        assert_eq!(groups.len(), 2);

        assert_eq!(groups[0].0, vec![DiscreteScalar::I64(1)]);
        assert_eq!(groups[0].1.len(), 3);

        assert_eq!(groups[1].0, vec![DiscreteScalar::I64(2)]);
        assert_eq!(groups[1].1.len(), 2);

        let x = TypedKey::<F64>::new("x");
        let vals: Vec<f64> = groups[0].1.column_values(&x).unwrap();
        assert_eq!(vals, vec![10.0, 30.0, 50.0]);
    }

    #[test]
    fn partition_by_rejects_f64_key() {
        let store = grouped_store();
        let view = CollectionView::new(store);
        let f64_key = ColumnKey::new("x");
        let result = view.partition_by(&[f64_key]);
        assert_eq!(
            result.unwrap_err(),
            Error::NotDiscrete {
                key: Some(ColumnKey::new("x")),
                got: DType::F64,
            }
        );
    }

    #[test]
    fn partition_by_undefined_key() {
        let store = grouped_store();
        let view = CollectionView::new(store);
        let bad_key = ColumnKey::new("nonexistent");
        let result = view.partition_by(&[bad_key]);
        assert!(result.is_err());
    }

    #[test]
    fn partition_by_on_sliced_view() {
        let store = grouped_store();
        let view = CollectionView::new(store);
        let sliced = view.slice(0..3).unwrap();
        let group_key = ColumnKey::new("group");
        let groups = sliced.partition_by(&[group_key]).unwrap();
        assert_eq!(groups.len(), 2);
        assert_eq!(groups[0].1.len(), 2);
        assert_eq!(groups[1].1.len(), 1);
    }

    #[test]
    fn partition_by_empty_view() {
        let store = grouped_store();
        let view = CollectionView::new(store);
        let empty = view.slice(0..0).unwrap();
        let group_key = ColumnKey::new("group");
        let groups = empty.partition_by(&[group_key]).unwrap();
        assert!(groups.is_empty());
    }

    // --- concatenate fast path tests ---

    #[test]
    fn concatenate_same_store_preserves_order() {
        let store = grouped_store();
        let view = CollectionView::new(store);
        let v1 = view.select_indices(&[0, 2, 4]).unwrap();
        let v2 = view.select_indices(&[1, 3]).unwrap();
        let combined = CollectionView::concatenate(&[&v1, &v2]).unwrap();
        assert_eq!(combined.len(), 5);

        let x = TypedKey::<F64>::new("x");
        let combined_view = CollectionView::new(combined);
        let vals: Vec<f64> = combined_view.column_values(&x).unwrap();
        assert_eq!(vals, vec![10.0, 30.0, 50.0, 20.0, 40.0]);
    }

    #[test]
    fn to_store_range_preserves_data() {
        let store = test_store();
        let view = CollectionView::new(store);
        let sliced = view.slice(1..4).unwrap();
        let materialized = sliced.to_store().unwrap();
        assert_eq!(materialized.len(), 3);

        let x = TypedKey::<F64>::new("x");
        let result_view = CollectionView::new(materialized);
        let vals: Vec<f64> = result_view.column_values(&x).unwrap();
        assert_eq!(vals, vec![20.0, 30.0, 40.0]);
    }

    // --- partition_by_sorted tests ---

    #[test]
    fn partition_by_sorted_empty_keys() {
        let store = grouped_store();
        let view = CollectionView::new(store);
        let groups = view.partition_by_sorted(&[]).unwrap();
        assert_eq!(groups.len(), 1);
        assert!(groups[0].0.is_empty());
        assert_eq!(groups[0].1.len(), 5);
    }

    #[test]
    fn partition_by_sorted_empty_view() {
        let store = grouped_store();
        let view = CollectionView::new(store);
        let empty = view.slice(0..0).unwrap();
        let groups = empty
            .partition_by_sorted(&[ColumnKey::new("group")])
            .unwrap();
        assert!(groups.is_empty());
    }

    #[test]
    fn partition_by_sorted_non_contiguous_error() {
        let store = grouped_store();
        let view = CollectionView::new(store);
        let result = view.partition_by_sorted(&[ColumnKey::new("group")]);
        assert!(result.is_err());
        assert!(matches!(result, Err(Error::NotSortedByGroup { group }) if group == "group 1"));
    }

    // --- select_columns tests ---

    #[test]
    fn select_columns_basic_projection() {
        let store = test_store();
        let view = CollectionView::new(store);
        let projected = view
            .select_columns(&[ColumnKey::new("timestamp"), ColumnKey::new("x")])
            .unwrap();
        let keys: Vec<&ColumnKey> = projected.keys();
        assert_eq!(keys.len(), 2);
        assert!(keys.iter().any(|k| k.as_str() == "timestamp"));
        assert!(keys.iter().any(|k| k.as_str() == "x"));
        assert!(!keys.iter().any(|k| k.as_str() == "identity"));
    }

    #[test]
    fn select_columns_removed_column_inaccessible() {
        let store = test_store();
        let view = CollectionView::new(store);
        let projected = view.select_columns(&[ColumnKey::new("timestamp")]).unwrap();
        let x_key = TypedKey::<F64>::new("x");
        assert!(projected.column(&x_key).is_err());
    }

    #[test]
    fn select_columns_preserves_len() {
        let store = test_store();
        let view = CollectionView::new(store);
        let projected = view.select_columns(&[ColumnKey::new("x")]).unwrap();
        assert_eq!(projected.len(), 5);
    }

    #[test]
    fn select_columns_preserves_selector_all() {
        let store = test_store();
        let view = CollectionView::new(store);
        let projected = view.select_columns(&[ColumnKey::new("x")]).unwrap();
        assert!(projected.selector().is_all());
    }

    #[test]
    fn select_columns_preserves_selector_range() {
        let store = test_store();
        let view = CollectionView::new(Arc::clone(&store));
        let sliced = view.slice(1..4).unwrap();
        let projected = sliced.select_columns(&[ColumnKey::new("x")]).unwrap();
        assert!(projected.selector().as_range().is_some());
        assert_eq!(projected.len(), 3);
    }

    #[test]
    fn select_columns_preserves_selector_indices() {
        let store = test_store();
        let view = CollectionView::new(Arc::clone(&store));
        let indexed = view.select_indices(&[0, 2, 4]).unwrap();
        let projected = indexed.select_columns(&[ColumnKey::new("x")]).unwrap();
        assert!(projected.selector().as_indices().is_some());
        assert_eq!(projected.len(), 3);
    }

    #[test]
    fn select_columns_preserves_selector_ranges() {
        let store = test_store();
        let view = CollectionView::new(Arc::clone(&store));
        let ranged = view.select_ranges(&[0..2, 3..5]).unwrap();
        let projected = ranged.select_columns(&[ColumnKey::new("x")]).unwrap();
        assert!(projected.selector().as_ranges().is_some());
        assert_eq!(projected.len(), 4);
    }

    #[test]
    fn select_columns_data_accessible_after_projection() {
        let store = test_store();
        let view = CollectionView::new(store);
        let sliced = view.slice(1..4).unwrap();
        let projected = sliced.select_columns(&[ColumnKey::new("x")]).unwrap();
        let x_key = TypedKey::<F64>::new("x");
        let vals: Vec<f64> = projected.column_values(&x_key).unwrap();
        assert_eq!(vals, vec![20.0, 30.0, 40.0]);
    }

    #[test]
    fn select_columns_unknown_key_errors() {
        let store = test_store();
        let view = CollectionView::new(store);
        match view.select_columns(&[ColumnKey::new("x"), ColumnKey::new("nonexistent")]) {
            Err(Error::MissingKey(missing)) => assert_eq!(missing.as_str(), "nonexistent"),
            other => panic!("expected MissingKey, got {other:?}"),
        }
    }

    // --- Ranges tests ---

    #[test]
    fn view_select_ranges() {
        let store = test_store();
        let view = CollectionView::new(store);
        let ranged = view.select_ranges(&[0..2, 3..5]).unwrap();
        assert_eq!(ranged.len(), 4);

        let x = TypedKey::<F64>::new("x");
        let col = ranged.column(&x).unwrap();
        let vals: Vec<f64> = col.iter().unwrap().collect();
        assert_eq!(vals, vec![10.0, 20.0, 40.0, 50.0]);
    }

    #[test]
    fn view_select_ranges_to_store() {
        let store = test_store();
        let view = CollectionView::new(store);
        let ranged = view.select_ranges(&[1..3, 4..5]).unwrap();
        let materialized = ranged.to_store().unwrap();
        assert_eq!(materialized.len(), 3);

        let x = TypedKey::<F64>::new("x");
        let result_view = CollectionView::new(materialized);
        let vals: Vec<f64> = result_view.column_values(&x).unwrap();
        assert_eq!(vals, vec![20.0, 30.0, 50.0]);
    }

    #[test]
    fn view_select_ranges_single_row_access() {
        let store = test_store();
        let view = CollectionView::new(store);
        let ranged = view.select_ranges(&[0..2, 3..5]).unwrap();
        let r = ranged.row(2).unwrap();
        match r.get(&ColumnKey::new("x")).unwrap() {
            crate::types::CellValue::Scalar(crate::types::Scalar::F64(v)) => {
                assert_eq!(v, 40.0)
            }
            other => panic!("expected Scalar(F64), got {other:?}"),
        }
    }

    #[test]
    fn view_select_ranges_empty() {
        let store = test_store();
        let view = CollectionView::new(store);
        let ranged = view.select_ranges(&[]).unwrap();
        assert_eq!(ranged.len(), 0);
        assert!(ranged.is_empty());
    }

    #[test]
    fn view_select_ranges_nested_slice() {
        let store = test_store();
        let view = CollectionView::new(store);
        let ranged = view.select_ranges(&[0..2, 3..5]).unwrap();
        let sliced = ranged.slice(1..3).unwrap();
        assert_eq!(sliced.len(), 2);

        let x = TypedKey::<F64>::new("x");
        let vals: Vec<f64> = sliced.column(&x).unwrap().iter().unwrap().collect();
        assert_eq!(vals, vec![20.0, 40.0]);
    }

    #[test]
    fn view_select_ranges_on_indices_selector() {
        let store = test_store();
        let view = CollectionView::new(store);
        let indexed = view.select_indices(&[0, 2, 3, 4]).unwrap();
        let ranged = indexed.select_ranges(&[0..1, 2..4]).unwrap();
        assert_eq!(ranged.len(), 3);

        let x = TypedKey::<F64>::new("x");
        let vals: Vec<f64> = ranged.column_values(&x).unwrap();
        assert_eq!(vals, vec![10.0, 40.0, 50.0]);
    }

    #[test]
    fn view_select_ranges_on_ranges_selector() {
        let store = test_store();
        let view = CollectionView::new(store);
        let ranged = view.select_ranges(&[0..2, 3..5]).unwrap();
        let nested = ranged.select_ranges(&[0..1, 2..4]).unwrap();
        assert_eq!(nested.len(), 3);

        let x = TypedKey::<F64>::new("x");
        let vals: Vec<f64> = nested.column_values(&x).unwrap();
        assert_eq!(vals, vec![10.0, 40.0, 50.0]);
    }

    // --- Validation error tests ---

    #[test]
    fn with_selector_rejects_oob_selector() {
        let store = test_store();
        let sel = Selector {
            repr: SelectorRepr::Range(0..10),
        };
        let err = CollectionView::with_selector(store, sel).unwrap_err();
        assert_eq!(err, Error::StopOutOfBounds { stop: 10, len: 5 });
    }

    #[test]
    fn slice_rejects_oob_range() {
        let store = test_store();
        let view = CollectionView::new(store);
        let err = view.slice(0..6).unwrap_err();
        assert_eq!(err, Error::StopOutOfBounds { stop: 6, len: 5 });
    }

    #[test]
    fn select_indices_rejects_oob() {
        let store = test_store();
        let view = CollectionView::new(store);
        let err = view.select_indices(&[0, 5]).unwrap_err();
        assert_eq!(err, Error::IndexOutOfBounds { index: 5, len: 5 });
    }

    #[test]
    fn select_ranges_rejects_oob() {
        let store = test_store();
        let view = CollectionView::new(store);
        let err = view.select_ranges(&[0..3, 4..6]).unwrap_err();
        assert_eq!(err, Error::StopOutOfBounds { stop: 6, len: 5 });
    }

    #[test]
    fn select_mask_rejects_length_mismatch() {
        let store = test_store();
        let view = CollectionView::new(store);
        let err = view.select_mask(&[true, false]).unwrap_err();
        assert_eq!(
            err,
            Error::LengthMismatch {
                data: "mask".to_string(),
                expected: 5,
                got: 2
            }
        );
    }

    // --- select_composed tests ---

    #[test]
    fn select_composed_basic() {
        // Store: 9 rows, x = [10, 20, 30, 40, 50, 60, 70, 80, 90]
        // 3 children of 3 rows each: [0..3], [3..6], [6..9]
        // Keep child 0 and child 2 → rows [0,1,2, 6,7,8] → x = [10,20,30, 70,80,90]
        let schema = Arc::new(
            Schema::new()
                .column("x", DType::F64, ColumnShape::Scalar)
                .unwrap(),
        );
        let store = Arc::new(
            DataStore::new(schema)
                .with_column(
                    "x",
                    Column::from_vec_f64(vec![
                        10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0,
                    ]),
                )
                .unwrap(),
        );
        let view = CollectionView::new(store);

        let child0 = Selector::range(0..3, view.len()).unwrap();
        let child2 = Selector::range(6..9, view.len()).unwrap();
        let result = view.select_composed(&[&child0, &child2]).unwrap();

        assert_eq!(result.len(), 6);
        let x = TypedKey::<F64>::new("x");
        let vals: Vec<f64> = result.column(&x).unwrap().iter().unwrap().collect();
        assert_eq!(vals, vec![10.0, 20.0, 30.0, 70.0, 80.0, 90.0]);
    }

    #[test]
    fn select_composed_nested_view() {
        // Store: 12 rows, x = [0..12] * 10
        // Parent view: slice(2..10) → 8 visible rows, x = [20,30,40,50,60,70,80,90]
        // Child 0: Range(0..3) → view rows 0-2 → store rows 2-4 → x = [20,30,40]
        // Child 1: Range(5..8) → view rows 5-7 → store rows 7-9 → x = [70,80,90]
        // Result: x = [20,30,40, 70,80,90]
        let schema = Arc::new(
            Schema::new()
                .column("x", DType::F64, ColumnShape::Scalar)
                .unwrap(),
        );
        let data: Vec<f64> = (0..12).map(|i| (i as f64) * 10.0).collect();
        let store = Arc::new(
            DataStore::new(schema)
                .with_column("x", Column::from_vec_f64(data))
                .unwrap(),
        );
        let parent = CollectionView::new(store).slice(2..10).unwrap();
        assert_eq!(parent.len(), 8);

        let child0 = Selector::range(0..3, parent.len()).unwrap();
        let child1 = Selector::range(5..8, parent.len()).unwrap();
        let result = parent.select_composed(&[&child0, &child1]).unwrap();

        assert_eq!(result.len(), 6);
        let x = TypedKey::<F64>::new("x");
        let vals: Vec<f64> = result.column(&x).unwrap().iter().unwrap().collect();
        assert_eq!(vals, vec![20.0, 30.0, 40.0, 70.0, 80.0, 90.0]);
    }

    #[test]
    fn select_composed_mixed_selector_types() {
        // Store: 10 rows, x = [0,10,20,...,90]
        // Child 0: Range(0..2) → rows 0,1
        // Child 1: Indices([4, 5]) → rows 4,5
        // Child 2: Ranges([7..8, 9..10]) → rows 7,9
        // Result: rows [0,1,4,5,7,9] → x = [0,10,40,50,70,90]
        let schema = Arc::new(
            Schema::new()
                .column("x", DType::F64, ColumnShape::Scalar)
                .unwrap(),
        );
        let data: Vec<f64> = (0..10).map(|i| (i as f64) * 10.0).collect();
        let store = Arc::new(
            DataStore::new(schema)
                .with_column("x", Column::from_vec_f64(data))
                .unwrap(),
        );
        let view = CollectionView::new(store);

        let child0 = Selector::range(0..2, view.len()).unwrap();
        let child1 = Selector::indices(vec![4_usize, 5], view.len()).unwrap();
        let child2 = Selector::ranges(vec![7..8, 9..10], view.len()).unwrap();
        let result = view.select_composed(&[&child0, &child1, &child2]).unwrap();

        assert_eq!(result.len(), 6);
        let x = TypedKey::<F64>::new("x");
        let vals: Vec<f64> = result.column(&x).unwrap().iter().unwrap().collect();
        assert_eq!(vals, vec![0.0, 10.0, 40.0, 50.0, 70.0, 90.0]);
    }

    #[test]
    fn select_composed_single_child() {
        let store = test_store(); // 5 rows, x = [10,20,30,40,50]
        let view = CollectionView::new(store);

        let child = Selector::range(1..4, view.len()).unwrap();
        let result = view.select_composed(&[&child]).unwrap();

        assert_eq!(result.len(), 3);
        let x = TypedKey::<F64>::new("x");
        let vals: Vec<f64> = result.column(&x).unwrap().iter().unwrap().collect();
        assert_eq!(vals, vec![20.0, 30.0, 40.0]);
    }

    #[test]
    fn select_composed_empty_children() {
        let store = test_store();
        let view = CollectionView::new(store);

        let result = view.select_composed(&[]).unwrap();
        assert_eq!(result.len(), 0);
    }

    #[test]
    fn select_composed_rejects_oob_child() {
        let store = test_store(); // 5 rows
        let view = CollectionView::new(store);

        // Child range exceeds view length
        let child = Selector::range(3..6, 10).unwrap(); // valid for store_len=10, but OOB for view_len=5
        let err = view.select_composed(&[&child]).unwrap_err();
        assert_eq!(err, Error::StopOutOfBounds { stop: 6, len: 5 });
    }

    #[test]
    fn select_composed_all_child() {
        let store = test_store(); // 5 rows, x = [10,20,30,40,50]
        let view = CollectionView::new(store);

        // Selector::all() as a child selects all rows of the parent view
        let child = Selector::all();
        let result = view.select_composed(&[&child]).unwrap();

        assert_eq!(result.len(), 5);
        let x = TypedKey::<F64>::new("x");
        let vals: Vec<f64> = result.column(&x).unwrap().iter().unwrap().collect();
        assert_eq!(vals, vec![10.0, 20.0, 30.0, 40.0, 50.0]);
    }

    #[test]
    fn select_composed_overlapping_children_duplicates_rows() {
        let store = test_store(); // 5 rows, x = [10,20,30,40,50]
        let view = CollectionView::new(store);

        // Overlapping children: row 2 appears in both
        let child0 = Selector::range(0..3, view.len()).unwrap(); // rows 0,1,2
        let child1 = Selector::range(2..5, view.len()).unwrap(); // rows 2,3,4
        let result = view.select_composed(&[&child0, &child1]).unwrap();

        // Row 2 appears twice — children are concatenated, not unioned
        assert_eq!(result.len(), 6);
        let x = TypedKey::<F64>::new("x");
        let vals: Vec<f64> = result.column(&x).unwrap().iter().unwrap().collect();
        assert_eq!(vals, vec![10.0, 20.0, 30.0, 30.0, 40.0, 50.0]);
    }

    #[test]
    fn select_composed_range_children_produce_ranges() {
        // Two disjoint Range children should produce a Ranges selector,
        // not Indices. This verifies the fast path avoids index materialization.
        let store = test_store_n(100);
        let view = CollectionView::new(store);

        let child0 = Selector::range(0..10, 100).unwrap();
        let child1 = Selector::range(50..60, 100).unwrap();
        let result = view.select_composed(&[&child0, &child1]).unwrap();

        assert_eq!(result.len(), 20);
        // Must be Ranges (not Indices)
        let ranges = result
            .selector()
            .as_ranges()
            .expect("expected Ranges selector");
        assert_eq!(ranges.len(), 2);
        assert_eq!(ranges[0], 0..10);
        assert_eq!(ranges[1], 50..60);
    }

    #[test]
    fn select_composed_range_children_on_range_parent() {
        // Parent: Range(100..200). Children: Range(0..10), Range(50..60).
        // Composed: Ranges([100..110, 150..160]).
        let store = test_store_n(500);
        let parent = CollectionView::new(store).slice(100..200).unwrap();

        let child0 = Selector::range(0..10, 100).unwrap();
        let child1 = Selector::range(50..60, 100).unwrap();
        let result = parent.select_composed(&[&child0, &child1]).unwrap();

        assert_eq!(result.len(), 20);
        let ranges = result
            .selector()
            .as_ranges()
            .expect("expected Ranges selector");
        assert_eq!(ranges.len(), 2);
        assert_eq!(ranges[0], 100..110);
        assert_eq!(ranges[1], 150..160);
    }

    #[test]
    fn select_composed_adjacent_range_children_merge() {
        // Adjacent ranges should merge: Range(0..5), Range(5..10) → Range(0..10)
        let store = test_store_n(20);
        let view = CollectionView::new(store);

        let child0 = Selector::range(0..5, 20).unwrap();
        let child1 = Selector::range(5..10, 20).unwrap();
        let result = view.select_composed(&[&child0, &child1]).unwrap();

        assert_eq!(result.len(), 10);
        assert_eq!(result.selector().as_range(), Some(&(0..10)));
    }

    #[test]
    fn select_composed_mixed_indices_falls_back() {
        // Mixed children (one Indices) falls back to index path — still correct.
        let store = test_store_n(20);
        let view = CollectionView::new(store);

        let child0 = Selector::range(0..3, 20).unwrap();
        let child1 = Selector::indices(vec![5, 10, 15], 20).unwrap();
        let result = view.select_composed(&[&child0, &child1]).unwrap();

        assert_eq!(result.len(), 6);
        let x = TypedKey::<F64>::new("x");
        let vals: Vec<f64> = result.column(&x).unwrap().iter().unwrap().collect();
        assert_eq!(vals, vec![0.0, 10.0, 20.0, 50.0, 100.0, 150.0]);
    }

    #[test]
    fn select_composed_ranges_child_in_fast_path() {
        // A Ranges child should also take the fast path.
        let store = test_store_n(100);
        let view = CollectionView::new(store);

        let child0 = Selector::ranges(vec![0..5, 10..15], 100).unwrap();
        let child1 = Selector::range(50..60, 100).unwrap();
        let result = view.select_composed(&[&child0, &child1]).unwrap();

        assert_eq!(result.len(), 20);
        let ranges = result
            .selector()
            .as_ranges()
            .expect("expected Ranges selector");
        assert_eq!(ranges.len(), 3);
        assert_eq!(ranges[0], 0..5);
        assert_eq!(ranges[1], 10..15);
        assert_eq!(ranges[2], 50..60);
    }

    #[test]
    fn select_composed_overlapping_range_children_falls_back() {
        // Overlapping range-like children must fall back to the index path
        // to avoid producing a Ranges selector that violates the non-overlapping
        // invariant. Row duplication is preserved via index materialization.
        let store = test_store_n(10);
        let view = CollectionView::new(store);

        let child0 = Selector::range(0..3, 10).unwrap();
        let child1 = Selector::range(2..5, 10).unwrap();
        let result = view.select_composed(&[&child0, &child1]).unwrap();

        // Row 2 appears twice (duplication preserved)
        assert_eq!(result.len(), 6);
        let x = TypedKey::<F64>::new("x");
        let vals: Vec<f64> = result.column(&x).unwrap().iter().unwrap().collect();
        assert_eq!(vals, vec![0.0, 10.0, 20.0, 20.0, 30.0, 40.0]);
    }

    // --- relative_selector helpers ---

    fn test_store_n(n: usize) -> Arc<DataStore> {
        let schema = Arc::new(
            Schema::new()
                .column("x", DType::F64, ColumnShape::Scalar)
                .unwrap(),
        );
        Arc::new(
            DataStore::new(schema)
                .with_column(
                    "x",
                    Column::from_vec_f64((0..n).map(|i| i as f64 * 10.0).collect()),
                )
                .unwrap(),
        )
    }

    // --- relative_selector tests ---

    #[test]
    fn relative_selector_basic() {
        // Store: 10 rows. Parent view: Range(2..8). Child view: Range(4..6).
        // Child physical indices: [4,5]. Parent logical positions: [2,3].
        // → Selector::Range(2..4)
        let store = test_store_n(10);
        let parent = CollectionView::new(Arc::clone(&store)).slice(2..8).unwrap();
        let child =
            CollectionView::with_selector(Arc::clone(&store), Selector::range(4..6, 10).unwrap())
                .unwrap();
        let rel = parent.relative_selector(&child).unwrap();
        assert_eq!(rel.as_range(), Some(&(2..4)));
    }

    #[test]
    fn relative_selector_different_stores_errors() {
        let store1 = test_store_n(10);
        let store2 = test_store_n(10);
        let parent = CollectionView::new(store1);
        let child = CollectionView::new(store2);
        let err = parent.relative_selector(&child).unwrap_err();
        assert_eq!(err, Error::StoreMismatch);
    }

    #[test]
    fn relative_selector_nested_views() {
        // Grandparent: All over 20 rows
        // Parent: Range(5..15) → 10 logical rows
        // Child: Range(8..12) → store-relative
        // grandparent.relative_selector(child) → Range(8..12)
        // parent.relative_selector(child) → Range(3..7)
        let store = test_store_n(20);
        let grandparent = CollectionView::new(Arc::clone(&store));
        let parent = grandparent.slice(5..15).unwrap();
        let child =
            CollectionView::with_selector(Arc::clone(&store), Selector::range(8..12, 20).unwrap())
                .unwrap();

        let rel_gp = grandparent.relative_selector(&child).unwrap();
        assert_eq!(rel_gp.as_range(), Some(&(8..12)));

        let rel_p = parent.relative_selector(&child).unwrap();
        assert_eq!(rel_p.as_range(), Some(&(3..7)));
    }
}
