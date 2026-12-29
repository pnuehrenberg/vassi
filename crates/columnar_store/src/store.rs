use std::collections::HashMap;
use std::sync::Arc;

use ndarray::{ArrayView, Axis, IxDyn};

use crate::categorical::CategoricalDtype;
use crate::error::{Error, MissingColumn, Result};
use crate::schema::Schema;
use crate::selector::{check_indices, check_range};
use crate::storage::arrow_backed_array::{ArrowBackedArray, ArrowElement};
use crate::storage::{CategoricalColumnBuffer, ColumnBuffer, MmapPolicy};
use crate::types::{Column, ColumnKey, DType};

// ---------------------------------------------------------------------------
// DataStore
// ---------------------------------------------------------------------------

/// Immutable columnar data store. The single source of truth for data.
///
/// Constructed via `DataStore::new(schema).with_column(...)...`.
/// After construction, data is read-only. Shared across threads via `Arc<DataStore>`.
#[derive(Debug)]
pub struct DataStore {
    schema: Arc<Schema>,
    columns: HashMap<ColumnKey, Column>,
    len: usize,
    mmap_policy: Option<MmapPolicy>,
    extra_metadata: HashMap<String, String>,
}

impl DataStore {
    // --- Construction ---

    /// Create an empty DataStore with the given schema.
    pub fn new(schema: Arc<Schema>) -> Self {
        Self {
            schema,
            columns: HashMap::new(),
            len: 0,
            mmap_policy: None,
            extra_metadata: HashMap::new(),
        }
    }

    /// Add a column. Validates:
    /// - Key exists in schema.keys
    /// - DType matches schema expectation
    /// - Shape matches schema expectation
    /// - Length matches existing columns (if any)
    pub fn with_column(&self, key: impl Into<ColumnKey>, data: Column) -> Result<Self> {
        let key = key.into();
        self.check_against_schema(&key, &data)?;

        let mut store = Self {
            schema: Arc::clone(&self.schema),
            columns: self.columns.clone(),
            len: self.len,
            mmap_policy: self.mmap_policy.clone(),
            extra_metadata: self.extra_metadata.clone(),
        };

        // Incremental length validation
        if store.columns.is_empty() {
            store.len = data.len();
        } else if data.len() != store.len {
            return Err(Error::LengthMismatch {
                data: format!("column '{key}'"),
                expected: store.len,
                got: data.len(),
            });
        }

        store.columns.insert(key, data);
        Ok(store)
    }

    /// Replace an existing column with new data. Validates that:
    /// - Key already exists in the current columns
    /// - DType matches schema expectation
    /// - Shape matches schema expectation
    /// - Length matches the store's length
    pub fn with_replaced_column(&self, key: impl Into<ColumnKey>, data: Column) -> Result<Self> {
        let key = key.into();

        // Must already exist
        if !self.columns.contains_key(&key) {
            return Err(self.missing(&key));
        }

        self.check_against_schema(&key, &data)?;

        // Length must match
        if data.len() != self.len {
            return Err(Error::LengthMismatch {
                data: format!("column '{key}'"),
                expected: self.len,
                got: data.len(),
            });
        }

        let mut columns = self.columns.clone();
        columns.insert(key, data);
        Ok(Self {
            schema: Arc::clone(&self.schema),
            columns,
            len: self.len,
            mmap_policy: self.mmap_policy.clone(),
            extra_metadata: self.extra_metadata.clone(),
        })
    }

    /// Return a new DataStore with a different (superset) schema.
    /// Validates that `new_schema` is a superset of the current schema.
    /// Existing columns are preserved. New keys defined in the schema
    /// are allowed but have no column data yet (ready for `with_column`).
    pub fn with_schema(&self, new_schema: Arc<Schema>) -> Result<Self> {
        if let Some(difference) = self.schema.first_unmet(&new_schema) {
            return Err(Error::SchemaNotSuperset { difference });
        }
        Ok(Self {
            schema: new_schema,
            columns: self.columns.clone(),
            len: self.len,
            mmap_policy: self.mmap_policy.clone(),
            extra_metadata: self.extra_metadata.clone(),
        })
    }

    // --- Extra metadata ---

    /// Set extra metadata key-value pairs. Returns a new DataStore.
    pub fn with_extra_metadata(&self, metadata: HashMap<String, String>) -> Self {
        Self {
            schema: Arc::clone(&self.schema),
            columns: self.columns.clone(),
            len: self.len,
            mmap_policy: self.mmap_policy.clone(),
            extra_metadata: metadata,
        }
    }

    /// Get the extra metadata.
    pub fn extra_metadata(&self) -> &HashMap<String, String> {
        &self.extra_metadata
    }

    // --- Read-only accessors ---

    pub fn schema(&self) -> &Schema {
        &self.schema
    }

    pub fn schema_arc(&self) -> &Arc<Schema> {
        &self.schema
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Get a column by key.
    pub fn column(&self, key: &ColumnKey) -> Result<&Column> {
        self.columns.get(key).ok_or_else(|| self.missing(key))
    }

    /// The error for a column without data in this store.
    fn missing(&self, key: &ColumnKey) -> Error {
        Error::MissingKey(MissingColumn {
            key: key.clone(),
            owner: "store",
            declared: self.schema.keys.contains(key),
            columns: self.keys().into_iter().cloned().collect(),
        })
    }

    /// All column keys (sorted for deterministic iteration).
    pub fn keys(&self) -> Vec<&ColumnKey> {
        let mut keys: Vec<&ColumnKey> = self.columns.keys().collect();
        keys.sort();
        keys
    }

    // --- Persistence ---

    /// Write this `DataStore` to an Arrow IPC file.
    pub fn to_file(&self, path: impl AsRef<std::path::Path>) -> Result<()> {
        crate::storage::ipc_writer::write_datastore(self, path)
    }

    /// Read a `DataStore` from an Arrow IPC file.
    ///
    /// Returns [`Error::RecordBatchCount`] unless the file holds exactly one
    /// record batch and [`Error::NullValues`] when a column holds a null.
    pub fn from_file(
        path: impl AsRef<std::path::Path>,
        options: crate::storage::ipc_reader::ReadOptions,
    ) -> Result<Arc<DataStore>> {
        crate::storage::ipc_reader::read_datastore(path, options)
    }

    // --- Mmap policy ---

    /// Set or clear the mmap policy. Returns a new DataStore.
    /// Columns are Arc-backed, so cloning the column map is shallow.
    pub fn with_mmap_policy(&self, policy: Option<MmapPolicy>) -> Self {
        Self {
            schema: Arc::clone(&self.schema),
            columns: self.columns.clone(),
            len: self.len,
            mmap_policy: policy,
            extra_metadata: self.extra_metadata.clone(),
        }
    }

    /// Get the mmap policy, if any.
    pub fn mmap_policy(&self) -> Option<&MmapPolicy> {
        self.mmap_policy.as_ref()
    }

    /// Create a pre-allocated buffer for a column with the given shape.
    pub fn buffer<A: ArrowElement>(
        &self,
        shape: &[usize],
        policy_override: Option<&MmapPolicy>,
    ) -> Result<ColumnBuffer<A>> {
        let policy = policy_override.or(self.mmap_policy.as_ref());
        ColumnBuffer::new(shape, policy)
    }

    /// Create a pre-allocated categorical column buffer.
    /// Policy derived from self.mmap_policy.
    pub fn categorical_buffer(
        &self,
        shape: &[usize],
        dtype: Arc<CategoricalDtype>,
    ) -> Result<CategoricalColumnBuffer> {
        CategoricalColumnBuffer::new(shape, dtype, self.mmap_policy.as_ref())
    }

    /// Copy all mmap-backed columns to heap, releasing file dependencies.
    ///
    /// Returns [`Error::ShapeTooLarge`] if a column does not fit into memory.
    pub fn pin_to_memory(&self) -> Result<Arc<DataStore>> {
        let columns = self
            .columns
            .iter()
            .map(|(key, col)| {
                let pinned = match col {
                    Column::F64(arr) => Column::F64(arr.to_heap()?),
                    Column::I64(arr) => Column::I64(arr.to_heap()?),
                    Column::Categorical { codes, dtype } => Column::Categorical {
                        codes: codes.to_heap()?,
                        dtype: Arc::clone(dtype),
                    },
                };
                Ok((key.clone(), pinned))
            })
            .collect::<Result<_>>()?;
        Ok(Arc::new(DataStore {
            schema: Arc::clone(&self.schema),
            columns,
            len: self.len,
            mmap_policy: None,
            extra_metadata: self.extra_metadata.clone(),
        }))
    }

    // --- Derivation (produces new DataStore) ---

    /// Reorder all columns by the given permutation indices.
    ///
    /// # Errors
    ///
    /// Returns [`Error::IndexOutOfBounds`] for the first index `>= len()`.
    pub fn reorder(&self, indices: &[usize]) -> Result<Arc<DataStore>> {
        check_indices(indices, self.len)?;
        let columns = self.gather_columns(indices)?;
        Ok(Arc::new(DataStore {
            schema: Arc::clone(&self.schema),
            columns,
            len: indices.len(),
            mmap_policy: self.mmap_policy.clone(),
            extra_metadata: self.extra_metadata.clone(),
        }))
    }

    /// Select rows by indices, producing a new store.
    pub fn gather(&self, indices: &[usize]) -> Result<Arc<DataStore>> {
        self.reorder(indices)
    }

    /// Slice all columns along axis 0 by a contiguous range. Zero-copy.
    ///
    /// The resulting DataStore shares backing memory with the original.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReversedRange`] if `range.start > range.end` and
    /// [`Error::StopOutOfBounds`] if `range.end > len()`.
    pub fn slice_range(&self, range: std::ops::Range<usize>) -> Result<Arc<DataStore>> {
        check_range(&range, self.len)?;
        let columns = self
            .columns
            .iter()
            .map(|(key, col)| (key.clone(), slice_column_range(col, range.clone())))
            .collect();
        Ok(Arc::new(DataStore {
            schema: Arc::clone(&self.schema),
            columns,
            len: range.len(),
            mmap_policy: self.mmap_policy.clone(),
            extra_metadata: self.extra_metadata.clone(),
        }))
    }

    /// Return a new `DataStore` containing only the specified columns.
    ///
    /// `len` and the extra metadata are preserved, including entries that name a
    /// dropped column. Column data is Arc-bumped (zero-copy).
    ///
    /// # Errors
    ///
    /// Returns [`Error::MissingKey`] for the first requested key that is
    /// not in the schema.
    pub fn select_columns(&self, keys: &[ColumnKey]) -> Result<Arc<DataStore>> {
        let key_set: std::collections::BTreeSet<ColumnKey> = keys.iter().cloned().collect();
        let new_schema = Arc::new(self.schema.select_keys(&key_set)?);
        let columns = self
            .columns
            .iter()
            .filter(|(k, _)| key_set.contains(*k))
            .map(|(k, col)| (k.clone(), col.clone()))
            .collect();
        Ok(Arc::new(DataStore {
            schema: new_schema,
            columns,
            len: self.len,
            mmap_policy: self.mmap_policy.clone(),
            extra_metadata: self.extra_metadata.clone(),
        }))
    }

    /// Concatenate multiple stores (all must share equal schemas).
    pub fn concatenate(stores: &[&DataStore]) -> Result<Arc<DataStore>> {
        if stores.is_empty() {
            return Err(Error::Empty);
        }

        let schema = Arc::clone(&stores[0].schema);
        let total_len: usize = stores.iter().map(|s| s.len).sum();

        // Verify all schemas are equal
        for (item, store) in stores.iter().enumerate().skip(1) {
            if let Some(difference) = schema.differences(&store.schema).next() {
                return Err(Error::SchemaMismatch { difference, item });
            }
        }

        let policy =
            MmapPolicy::most_conservative(stores.iter().filter_map(|s| s.mmap_policy.as_ref()));

        let columns: HashMap<ColumnKey, Column> = schema
            .keys
            .iter()
            .map(|key| concat_column(stores, key, policy.as_ref()).map(|col| (key.clone(), col)))
            .collect::<Result<HashMap<_, _>>>()?;

        Ok(Arc::new(DataStore {
            schema,
            columns,
            len: total_len,
            mmap_policy: policy,
            extra_metadata: stores[0].extra_metadata.clone(),
        }))
    }

    // --- Internal helpers ---

    /// Check that a column has the element type and shape its schema declares.
    fn check_against_schema(&self, key: &ColumnKey, data: &Column) -> Result<()> {
        let expected_dtype = self.schema.dtype_for(key)?;
        if data.dtype() != *expected_dtype {
            return Err(Error::DTypeMismatch {
                key: key.clone(),
                expected: expected_dtype.clone(),
                actual: data.dtype(),
            });
        }
        let expected_shape = self.schema.shape_for(key)?;
        // An array without axes has no rows, yet its trailing shape is that of a scalar column.
        if data.ndim() == 0 || *expected_shape != data.column_shape() {
            return Err(Error::ShapeMismatch {
                key: key.clone(),
                expected: expected_shape.full_shape(data.len()),
                actual: data.shape().to_vec(),
            });
        }
        Ok(())
    }

    fn gather_columns(&self, indices: &[usize]) -> Result<HashMap<ColumnKey, Column>> {
        self.columns
            .iter()
            .map(|(key, col)| {
                gather_column(col, indices, self.mmap_policy.as_ref()).map(|c| (key.clone(), c))
            })
            .collect()
    }
}

/// Gather rows from an ArrowBackedArray by index, returning a new ArrowBackedArray.
/// Uses ColumnBuffer to respect MmapPolicy when provided.
fn gather_numeric<T: ArrowElement>(
    data: &ArrowBackedArray<T, IxDyn>,
    indices: &[usize],
    policy: Option<&MmapPolicy>,
) -> Result<ArrowBackedArray<T, IxDyn>> {
    let view = data.view();
    if view.ndim() == 1 {
        let shape = [indices.len()];
        let mut buf = ColumnBuffer::new(&shape, policy)?;
        for &i in indices {
            buf.push(view[[i]])?;
        }
        buf.finish(IxDyn(&shape))
    } else {
        let trailing_shape = &view.shape()[1..];
        let mut output_shape = vec![indices.len()];
        output_shape.extend(trailing_shape);
        let mut buf = ColumnBuffer::new(&output_shape, policy)?;
        for &i in indices {
            let row = view.index_axis(Axis(0), i);
            if let Some(slice) = row.as_slice() {
                buf.extend_from_slice(slice)?;
            } else {
                for &v in row.iter() {
                    buf.push(v)?;
                }
            }
        }
        buf.finish(IxDyn(&output_shape))
    }
}

fn gather_column(col: &Column, indices: &[usize], policy: Option<&MmapPolicy>) -> Result<Column> {
    match col {
        Column::F64(data) => Ok(Column::F64(gather_numeric(data, indices, policy)?)),
        Column::I64(data) => Ok(Column::I64(gather_numeric(data, indices, policy)?)),
        Column::Categorical { codes, dtype } => Ok(Column::Categorical {
            codes: gather_numeric(codes, indices, policy)?,
            dtype: Arc::clone(dtype),
        }),
    }
}

fn slice_column_range(col: &Column, range: std::ops::Range<usize>) -> Column {
    match col {
        Column::F64(data) => Column::F64(data.slice_axis0(range.start, range.end)),
        Column::I64(data) => Column::I64(data.slice_axis0(range.start, range.end)),
        Column::Categorical { codes, dtype } => Column::Categorical {
            codes: codes.slice_axis0(range.start, range.end),
            dtype: Arc::clone(dtype),
        },
    }
}

/// Concatenate numeric (ArrowBackedArray) columns from multiple stores along axis 0.
fn concat_numeric<T: ArrowElement>(
    stores: &[&DataStore],
    key: &ColumnKey,
    first_data: &ArrowBackedArray<T, IxDyn>,
    accessor: impl Fn(&Column) -> Result<ArrayView<'_, T, IxDyn>>,
    policy: Option<&MmapPolicy>,
) -> Result<ArrowBackedArray<T, IxDyn>> {
    let views: Result<Vec<_>> = stores.iter().map(|s| accessor(s.column(key)?)).collect();
    let views = views?;

    let total_len: usize = views.iter().map(|v| v.shape()[0]).sum();
    let trailing = &first_data.shape()[1..];
    let mut output_shape = vec![total_len];
    output_shape.extend(trailing);

    let mut buf = ColumnBuffer::new(&output_shape, policy)?;
    for view in &views {
        if let Some(slice) = view.as_slice() {
            buf.extend_from_slice(slice)?;
        } else {
            for &v in view.iter() {
                buf.push(v)?;
            }
        }
    }
    buf.finish(IxDyn(&output_shape))
}

fn concat_column(
    stores: &[&DataStore],
    key: &ColumnKey,
    policy: Option<&MmapPolicy>,
) -> Result<Column> {
    let first = stores[0].column(key)?;
    match first {
        Column::F64(first_data) => {
            let arr = concat_numeric(stores, key, first_data, |col| col.as_f64_view(), policy)?;
            Ok(Column::F64(arr))
        }
        Column::I64(first_data) => {
            let arr = concat_numeric(stores, key, first_data, |col| col.as_i64_view(), policy)?;
            Ok(Column::I64(arr))
        }
        Column::Categorical {
            codes: first_codes,
            dtype: first_dtype,
        } => {
            let mut all_codes = vec![first_codes.view()];
            for store in &stores[1..] {
                let col = store.column(key)?;
                let (codes, dtype) = col.as_categorical().map_err(|_| Error::DTypeMismatch {
                    key: key.clone(),
                    expected: DType::Categorical(Arc::clone(first_dtype)),
                    actual: col.dtype(),
                })?;
                if dtype != first_dtype {
                    return Err(Error::CategoricalDtypeMismatch {
                        column: key.clone(),
                    });
                }
                all_codes.push(codes);
            }
            let total_len: usize = all_codes.iter().map(|v| v.shape()[0]).sum();
            let trailing = &first_codes.shape()[1..];
            let mut output_shape = vec![total_len];
            output_shape.extend(trailing);
            let mut buf = ColumnBuffer::new(&output_shape, policy)?;
            for view in &all_codes {
                if let Some(slice) = view.as_slice() {
                    buf.extend_from_slice(slice)?;
                } else {
                    for &v in view.iter() {
                        buf.push(v)?;
                    }
                }
            }
            Ok(Column::Categorical {
                codes: buf.finish(IxDyn(&output_shape))?,
                dtype: Arc::clone(first_dtype),
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::categorical::CategoricalDtype;
    use crate::types::ColumnShape;

    fn test_schema() -> Arc<Schema> {
        Arc::new(
            Schema::new()
                .column("timestamp", DType::F64, ColumnShape::Scalar)
                .unwrap()
                .column("x", DType::F64, ColumnShape::Scalar)
                .unwrap()
                .column("y", DType::F64, ColumnShape::Scalar)
                .unwrap()
                .column("identity", DType::I64, ColumnShape::Scalar)
                .unwrap(),
        )
    }

    fn test_store() -> Arc<DataStore> {
        let schema = test_schema();
        Arc::new(
            DataStore::new(schema)
                .with_column("timestamp", Column::from_vec_f64(vec![1.0, 2.0, 3.0]))
                .unwrap()
                .with_column("x", Column::from_vec_f64(vec![10.0, 20.0, 30.0]))
                .unwrap()
                .with_column("y", Column::from_vec_f64(vec![100.0, 200.0, 300.0]))
                .unwrap()
                .with_column("identity", Column::from_vec_i64(vec![1i64, 1, 1]))
                .unwrap(),
        )
    }

    // --- Construction validation ---

    #[test]
    fn undefined_key_rejected() {
        let schema = test_schema();
        let result = DataStore::new(schema).with_column("unknown", Column::from_vec_f64(vec![1.0]));
        assert!(result.is_err());
        match result.unwrap_err() {
            Error::MissingKey(missing) => assert_eq!(missing.as_str(), "unknown"),
            e => panic!("expected MissingKey, got {e}"),
        }
    }

    #[test]
    fn length_mismatch_rejected() {
        let schema = test_schema();
        let result = DataStore::new(schema)
            .with_column("timestamp", Column::from_vec_f64(vec![1.0, 2.0]))
            .unwrap()
            .with_column("x", Column::from_vec_f64(vec![1.0]));
        assert!(result.is_err());
        match result.unwrap_err() {
            Error::LengthMismatch { .. } => {}
            e => panic!("expected LengthMismatch, got {e}"),
        }
    }

    #[test]
    fn dtype_mismatch_rejected() {
        let schema = test_schema();
        // x should be F64 but we give I64
        let result =
            DataStore::new(schema).with_column("x", Column::from_vec_i64(vec![1i64, 2, 3]));
        assert!(result.is_err());
        match result.unwrap_err() {
            Error::DTypeMismatch {
                key,
                expected,
                actual,
            } => {
                assert_eq!(key, ColumnKey::new("x"));
                assert_eq!(expected, DType::F64);
                assert_eq!(actual, DType::I64);
            }
            e => panic!("expected DTypeMismatch, got {e}"),
        }
    }

    #[test]
    fn shape_mismatch_rejected() {
        // Schema expects Scalar (1D) for x, but we provide 2D
        let schema = test_schema();
        let col_2d =
            Column::from_shape_vec_f64(&[3, 2], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let result = DataStore::new(schema).with_column("x", col_2d);
        assert!(result.is_err());
        match result.unwrap_err() {
            Error::ShapeMismatch { key, .. } => {
                assert_eq!(key, ColumnKey::new("x"));
            }
            e => panic!("expected ShapeMismatch, got {e}"),
        }
    }

    // --- Round-trip access ---

    #[test]
    fn store_round_trip_access() {
        let store = test_store();
        assert_eq!(store.len(), 3);
        assert!(!store.is_empty());

        let ts = store.column(&ColumnKey::new("timestamp")).unwrap();
        assert_eq!(
            ts.as_f64_view().unwrap().as_slice().unwrap(),
            &[1.0, 2.0, 3.0]
        );

        let x = store.column(&ColumnKey::new("x")).unwrap();
        assert_eq!(
            x.as_f64_view().unwrap().as_slice().unwrap(),
            &[10.0, 20.0, 30.0]
        );

        let id = store.column(&ColumnKey::new("identity")).unwrap();
        assert_eq!(id.as_i64_view().unwrap().as_slice().unwrap(), &[1, 1, 1]);
    }

    #[test]
    fn store_keys_sorted() {
        let store = test_store();
        let keys = store.keys();
        let key_strs: Vec<&str> = keys.iter().map(|k| k.as_str()).collect();
        let mut sorted = key_strs.clone();
        sorted.sort();
        assert_eq!(key_strs, sorted);
    }

    #[test]
    fn store_missing_column_error() {
        let store = test_store();
        let result = store.column(&ColumnKey::new("nonexistent"));
        assert!(result.is_err());
    }

    // --- Reorder + Gather ---

    #[test]
    fn store_reorder() {
        let store = test_store();
        let reordered = store.reorder(&[2, 0, 1]).unwrap();
        assert_eq!(reordered.len(), 3);

        let ts = reordered.column(&ColumnKey::new("timestamp")).unwrap();
        assert_eq!(
            ts.as_f64_view().unwrap().as_slice().unwrap(),
            &[3.0, 1.0, 2.0]
        );

        let x = reordered.column(&ColumnKey::new("x")).unwrap();
        assert_eq!(
            x.as_f64_view().unwrap().as_slice().unwrap(),
            &[30.0, 10.0, 20.0]
        );
    }

    #[test]
    fn store_gather_subset() {
        let store = test_store();
        let gathered = store.gather(&[0, 2]).unwrap();
        assert_eq!(gathered.len(), 2);

        let ts = gathered.column(&ColumnKey::new("timestamp")).unwrap();
        assert_eq!(ts.as_f64_view().unwrap().as_slice().unwrap(), &[1.0, 3.0]);
    }

    // --- Concatenation ---

    #[test]
    fn store_concatenate() {
        let store1 = test_store();
        let store2 = test_store();
        let combined = DataStore::concatenate(&[&store1, &store2]).unwrap();
        assert_eq!(combined.len(), 6);

        let ts = combined.column(&ColumnKey::new("timestamp")).unwrap();
        assert_eq!(
            ts.as_f64_view().unwrap().as_slice().unwrap(),
            &[1.0, 2.0, 3.0, 1.0, 2.0, 3.0]
        );
    }

    #[test]
    fn store_concatenate_empty_error() {
        let result = DataStore::concatenate(&[]);
        assert!(result.is_err());
        assert_eq!(result.unwrap_err(), Error::Empty);
    }

    #[test]
    fn store_concatenate_schema_mismatch() {
        let schema1 = Arc::new(
            Schema::new()
                .column("a", DType::F64, ColumnShape::Scalar)
                .unwrap(),
        );
        let schema2 = Arc::new(
            Schema::new()
                .column("b", DType::F64, ColumnShape::Scalar)
                .unwrap(),
        );
        let store1 = DataStore::new(schema1)
            .with_column("a", Column::from_vec_f64(vec![1.0]))
            .unwrap();
        let store2 = DataStore::new(schema2)
            .with_column("b", Column::from_vec_f64(vec![2.0]))
            .unwrap();
        let result = DataStore::concatenate(&[&store1, &store2]);
        assert!(result.is_err());
        assert!(matches!(result, Err(Error::SchemaMismatch { .. })));
    }

    // --- with_replaced_column ---

    #[test]
    fn with_replaced_column_replaces_data() {
        let store = test_store();
        let replaced = store
            .with_replaced_column("x", Column::from_vec_f64(vec![99.0, 88.0, 77.0]))
            .unwrap();
        assert_eq!(replaced.len(), 3);
        let x = replaced.column(&ColumnKey::new("x")).unwrap();
        assert_eq!(
            x.as_f64_view().unwrap().as_slice().unwrap(),
            &[99.0, 88.0, 77.0]
        );
        // Other columns unchanged
        let ts = replaced.column(&ColumnKey::new("timestamp")).unwrap();
        assert_eq!(
            ts.as_f64_view().unwrap().as_slice().unwrap(),
            &[1.0, 2.0, 3.0]
        );
    }

    #[test]
    fn with_replaced_column_missing_key() {
        let store = test_store();
        let result = store.with_replaced_column("nonexistent", Column::from_vec_f64(vec![1.0]));
        assert!(matches!(result.unwrap_err(), Error::MissingKey(_)));
    }

    #[test]
    fn with_replaced_column_dtype_mismatch() {
        let store = test_store();
        let result = store.with_replaced_column("x", Column::from_vec_i64(vec![1_i64, 2, 3]));
        assert!(matches!(result.unwrap_err(), Error::DTypeMismatch { .. }));
    }

    #[test]
    fn with_replaced_column_length_mismatch() {
        let store = test_store();
        let result = store.with_replaced_column("x", Column::from_vec_f64(vec![1.0, 2.0]));
        assert!(matches!(result.unwrap_err(), Error::LengthMismatch { .. }));
    }

    // --- with_schema ---

    #[test]
    fn with_schema_extend_and_add_column() {
        let store = test_store();
        let new_schema = Arc::new(
            store
                .schema()
                .column("extra", DType::F64, ColumnShape::Scalar)
                .unwrap(),
        );
        let extended = store
            .with_schema(new_schema)
            .unwrap()
            .with_column("extra", Column::from_vec_f64(vec![7.0, 8.0, 9.0]))
            .unwrap();
        assert_eq!(extended.len(), 3);
        let extra = extended.column(&ColumnKey::new("extra")).unwrap();
        assert_eq!(
            extra.as_f64_view().unwrap().as_slice().unwrap(),
            &[7.0, 8.0, 9.0]
        );
        // Original columns still accessible
        let ts = extended.column(&ColumnKey::new("timestamp")).unwrap();
        assert_eq!(
            ts.as_f64_view().unwrap().as_slice().unwrap(),
            &[1.0, 2.0, 3.0]
        );
    }

    #[test]
    fn with_schema_rejects_non_superset() {
        let store = test_store();
        // Schema that is missing "x" from the original
        let bad_schema = Arc::new(
            Schema::new()
                .column("timestamp", DType::F64, ColumnShape::Scalar)
                .unwrap()
                .column("y", DType::F64, ColumnShape::Scalar)
                .unwrap()
                .column("identity", DType::I64, ColumnShape::Scalar)
                .unwrap(),
        );
        let result = store.with_schema(bad_schema);
        assert!(result.is_err());
        assert!(matches!(result, Err(Error::SchemaNotSuperset { .. })));
    }

    #[test]
    fn with_schema_same_schema_is_ok() {
        let store = test_store();
        let same_schema = Arc::clone(store.schema_arc());
        let result = store.with_schema(same_schema);
        assert!(result.is_ok());
    }

    // --- Send + Sync ---

    #[test]
    fn store_is_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<DataStore>();
        assert_send_sync::<Arc<DataStore>>();
    }

    // --- Empty store ---

    #[test]
    fn empty_store() {
        let schema = Arc::new(Schema::new());
        let store = DataStore::new(schema);
        assert!(store.is_empty());
        assert_eq!(store.len(), 0);
    }

    // --- N-D Column tests ---

    #[test]
    fn store_with_nd_column() {
        let schema = Arc::new(
            Schema::new()
                .column("timestamp", DType::F64, ColumnShape::Scalar)
                .unwrap()
                .column("keypoints", DType::F64, ColumnShape::Fixed(vec![2, 3]))
                .unwrap(),
        );

        // 2 timestamps, keypoints shape is (2, 3) per timestamp
        let kp_data: Vec<f64> = (0..12).map(|i| i as f64).collect();
        let kp_col = Column::from_shape_vec_f64(&[2, 2, 3], kp_data).unwrap();

        let store = DataStore::new(schema)
            .with_column("timestamp", Column::from_vec_f64(vec![1.0, 2.0]))
            .unwrap()
            .with_column("keypoints", kp_col)
            .unwrap();

        assert_eq!(store.len(), 2);
        let kp = store.column(&ColumnKey::new("keypoints")).unwrap();
        assert_eq!(kp.shape(), &[2, 2, 3]);
    }

    #[test]
    fn store_gather_nd_column() {
        let schema = Arc::new(
            Schema::new()
                .column("timestamp", DType::F64, ColumnShape::Scalar)
                .unwrap()
                .column("kp", DType::F64, ColumnShape::Fixed(vec![2]))
                .unwrap(),
        );

        // 4 timestamps, 2 values each
        let kp_data: Vec<f64> = (0..8).map(|i| i as f64).collect();
        let kp_col = Column::from_shape_vec_f64(&[4, 2], kp_data).unwrap();

        let store = DataStore::new(schema)
            .with_column("timestamp", Column::from_vec_f64(vec![1.0, 2.0, 3.0, 4.0]))
            .unwrap()
            .with_column("kp", kp_col)
            .unwrap();

        let gathered = store.gather(&[3, 1]).unwrap();
        assert_eq!(gathered.len(), 2);
        let kp_col = gathered.column(&ColumnKey::new("kp")).unwrap();
        assert_eq!(kp_col.shape(), &[2, 2]);
        let arr = kp_col.as_f64_view().unwrap();
        // Row 3 (indices 6,7) then row 1 (indices 2,3)
        assert_eq!(arr[[0, 0]], 6.0);
        assert_eq!(arr[[0, 1]], 7.0);
        assert_eq!(arr[[1, 0]], 2.0);
        assert_eq!(arr[[1, 1]], 3.0);
    }

    #[test]
    fn store_concatenate_nd_column() {
        let schema = Arc::new(
            Schema::new()
                .column("ts", DType::F64, ColumnShape::Scalar)
                .unwrap()
                .column("data", DType::F64, ColumnShape::Fixed(vec![2]))
                .unwrap(),
        );

        let store1 = DataStore::new(Arc::clone(&schema))
            .with_column("ts", Column::from_vec_f64(vec![1.0, 2.0]))
            .unwrap()
            .with_column(
                "data",
                Column::from_shape_vec_f64(&[2, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap(),
            )
            .unwrap();

        let store2 = DataStore::new(schema)
            .with_column("ts", Column::from_vec_f64(vec![3.0, 4.0]))
            .unwrap()
            .with_column(
                "data",
                Column::from_shape_vec_f64(&[2, 2], vec![5.0, 6.0, 7.0, 8.0]).unwrap(),
            )
            .unwrap();

        let combined = DataStore::concatenate(&[&store1, &store2]).unwrap();
        assert_eq!(combined.len(), 4);
        let data_col = combined.column(&ColumnKey::new("data")).unwrap();
        assert_eq!(data_col.shape(), &[4, 2]);
        let arr = data_col.as_f64_view().unwrap();
        assert_eq!(arr[[0, 0]], 1.0);
        assert_eq!(arr[[2, 0]], 5.0);
        assert_eq!(arr[[3, 1]], 8.0);
    }

    // --- Categorical column tests ---

    /// Helper: build a Schema with a timestamp (f64) column and a categorical "side" column.
    fn categorical_schema(cat_dtype: &Arc<CategoricalDtype>) -> Arc<Schema> {
        let mut schema = Schema::new()
            .column("timestamp", DType::F64, ColumnShape::Scalar)
            .unwrap();

        let side_key = ColumnKey::new("side");
        schema.keys.insert(side_key.clone());
        schema
            .column_dtypes
            .insert(side_key.clone(), DType::Categorical(Arc::clone(cat_dtype)));
        schema.column_shapes.insert(side_key, ColumnShape::Scalar);

        Arc::new(schema)
    }

    /// Helper: build a store with timestamp + categorical "side" column.
    fn categorical_store(
        cat_dtype: &Arc<CategoricalDtype>,
        timestamps: Vec<f64>,
        labels: &[&str],
    ) -> Arc<DataStore> {
        let schema = categorical_schema(cat_dtype);
        Arc::new(
            DataStore::new(schema)
                .with_column("timestamp", Column::from_vec_f64(timestamps))
                .unwrap()
                .with_column(
                    "side",
                    Column::from_categorical(Arc::clone(cat_dtype), labels).unwrap(),
                )
                .unwrap(),
        )
    }

    #[test]
    fn store_with_categorical_column() {
        let cat_dtype = Arc::new(
            CategoricalDtype::new(vec!["left".into(), "right".into(), "center".into()]).unwrap(),
        );
        let store = categorical_store(
            &cat_dtype,
            vec![0.0, 1.0, 2.0, 3.0],
            &["left", "right", "left", "center"],
        );

        assert_eq!(store.len(), 4);

        let side = store.column(&ColumnKey::new("side")).unwrap();
        assert_eq!(side.len(), 4);
        assert_eq!(side.shape(), &[4]);
        assert_eq!(side.dtype(), DType::Categorical(Arc::clone(&cat_dtype)));
    }

    #[test]
    fn gather_categorical_column() {
        let cat_dtype = Arc::new(
            CategoricalDtype::new(vec!["left".into(), "right".into(), "center".into()]).unwrap(),
        );
        let store = categorical_store(
            &cat_dtype,
            vec![0.0, 1.0, 2.0, 3.0],
            &["left", "right", "left", "center"],
        );

        let gathered = store.gather(&[2, 0]).unwrap();
        assert_eq!(gathered.len(), 2);

        let side = gathered.column(&ColumnKey::new("side")).unwrap();
        assert_eq!(side.len(), 2);

        // Codes should be reordered: index 2 was "left" (code 0), index 0 was "left" (code 0)
        let codes = side.as_u8_view().unwrap();
        assert_eq!(codes[[0]], cat_dtype.encode("left").unwrap()); // index 2 -> "left"
        assert_eq!(codes[[1]], cat_dtype.encode("left").unwrap()); // index 0 -> "left"

        // CategoricalDtype should be preserved
        assert_eq!(side.dtype(), DType::Categorical(Arc::clone(&cat_dtype)));
    }

    #[test]
    fn concatenate_categorical_column() {
        let cat_dtype = Arc::new(
            CategoricalDtype::new(vec!["left".into(), "right".into(), "center".into()]).unwrap(),
        );
        let store1 = categorical_store(&cat_dtype, vec![0.0, 1.0], &["left", "right"]);
        let store2 = categorical_store(&cat_dtype, vec![2.0, 3.0], &["center", "left"]);

        let combined = DataStore::concatenate(&[&store1, &store2]).unwrap();
        assert_eq!(combined.len(), 4);

        let side = combined.column(&ColumnKey::new("side")).unwrap();
        assert_eq!(side.len(), 4);

        // Codes should be concatenated
        let codes = side.as_u8_view().unwrap();
        assert_eq!(codes[[0]], cat_dtype.encode("left").unwrap());
        assert_eq!(codes[[1]], cat_dtype.encode("right").unwrap());
        assert_eq!(codes[[2]], cat_dtype.encode("center").unwrap());
        assert_eq!(codes[[3]], cat_dtype.encode("left").unwrap());

        // CategoricalDtype should be shared
        assert_eq!(side.dtype(), DType::Categorical(Arc::clone(&cat_dtype)));
    }

    #[test]
    fn concatenate_categorical_nd_column() {
        let cat_dtype = Arc::new(CategoricalDtype::new(vec!["a".into(), "b".into()]).unwrap());
        let schema = Arc::new(
            Schema::new()
                .column(
                    "codes",
                    DType::Categorical(Arc::clone(&cat_dtype)),
                    ColumnShape::Fixed(vec![2]),
                )
                .unwrap(),
        );

        // Store1: 2 rows × 2 trailing = shape [2, 2]
        let store1 = DataStore::new(Arc::clone(&schema))
            .with_column(
                "codes",
                Column::Categorical {
                    codes: crate::storage::arrow_backed_array::ArrowBackedArray::from_vec(
                        vec![0u8, 1, 1, 0],
                        IxDyn(&[2, 2]),
                    ),
                    dtype: Arc::clone(&cat_dtype),
                },
            )
            .unwrap();
        // Store2: 3 rows × 2 trailing = shape [3, 2]
        let store2 = DataStore::new(Arc::clone(&schema))
            .with_column(
                "codes",
                Column::Categorical {
                    codes: crate::storage::arrow_backed_array::ArrowBackedArray::from_vec(
                        vec![0u8, 0, 1, 1, 0, 1],
                        IxDyn(&[3, 2]),
                    ),
                    dtype: Arc::clone(&cat_dtype),
                },
            )
            .unwrap();

        let combined = DataStore::concatenate(&[&store1, &store2]).unwrap();
        assert_eq!(combined.len(), 5);

        let col = combined.column(&ColumnKey::new("codes")).unwrap();
        assert_eq!(col.shape(), &[5, 2]);

        let codes = col.as_u8_view().unwrap();
        // Store1 rows
        assert_eq!(codes[[0, 0]], 0);
        assert_eq!(codes[[0, 1]], 1);
        assert_eq!(codes[[1, 0]], 1);
        assert_eq!(codes[[1, 1]], 0);
        // Store2 rows
        assert_eq!(codes[[2, 0]], 0);
        assert_eq!(codes[[2, 1]], 0);
        assert_eq!(codes[[4, 1]], 1);
    }

    #[test]
    fn concatenate_categorical_dtype_mismatch() {
        // To trigger CategoricalDtypeMismatch (not SchemaMismatch), both stores
        // must share the same Schema but have columns with different CategoricalDtype.
        // We construct the second store directly to bypass builder dtype validation.
        let dtype_a = Arc::new(CategoricalDtype::new(vec!["left".into(), "right".into()]).unwrap());
        let dtype_b = Arc::new(CategoricalDtype::new(vec!["up".into(), "down".into()]).unwrap());

        let store1 = categorical_store(&dtype_a, vec![0.0], &["left"]);
        let schema = Arc::clone(store1.schema_arc());

        // Build store2 with same schema but a column using dtype_b
        let mut columns = HashMap::new();
        columns.insert(ColumnKey::new("timestamp"), Column::from_vec_f64(vec![1.0]));
        columns.insert(
            ColumnKey::new("side"),
            Column::from_categorical(Arc::clone(&dtype_b), &["up"]).unwrap(),
        );
        let store2 = Arc::new(DataStore {
            schema,
            columns,
            len: 1,
            mmap_policy: None,
            extra_metadata: HashMap::new(),
        });

        let result = DataStore::concatenate(&[&store1, &store2]);
        assert!(result.is_err());
        match result.unwrap_err() {
            Error::CategoricalDtypeMismatch { column } => {
                assert_eq!(column, ColumnKey::new("side"));
            }
            e => panic!("expected CategoricalDtypeMismatch, got {e}"),
        }
    }

    // --- select_columns ---

    #[test]
    fn select_columns_returns_subset() {
        let store = test_store();
        let result = store
            .select_columns(&[ColumnKey::new("x"), ColumnKey::new("y")])
            .unwrap();
        assert_eq!(result.len(), 3);
        assert!(result.column(&ColumnKey::new("x")).is_ok());
        assert!(result.column(&ColumnKey::new("y")).is_ok());
        assert!(result.column(&ColumnKey::new("timestamp")).is_err());
        assert!(result.column(&ColumnKey::new("identity")).is_err());
    }

    #[test]
    fn select_columns_preserves_len() {
        let store = test_store();
        let result = store
            .select_columns(&[ColumnKey::new("timestamp"), ColumnKey::new("x")])
            .unwrap();
        assert_eq!(result.len(), store.len());
    }

    #[test]
    fn select_columns_schema_matches() {
        let store = test_store();
        let result = store
            .select_columns(&[ColumnKey::new("x"), ColumnKey::new("y")])
            .unwrap();
        assert!(result.schema().keys.contains(&ColumnKey::new("x")));
        assert!(result.schema().keys.contains(&ColumnKey::new("y")));
        assert!(!result.schema().keys.contains(&ColumnKey::new("timestamp")));
        assert!(!result.schema().keys.contains(&ColumnKey::new("identity")));
    }

    #[test]
    fn select_columns_zero_copy() {
        let store = test_store();
        let result = store.select_columns(&[ColumnKey::new("x")]).unwrap();
        // The backing array pointer should be shared (Arc bump, not a copy)
        let orig_ptr = store
            .column(&ColumnKey::new("x"))
            .unwrap()
            .as_f64_view()
            .unwrap()
            .as_ptr();
        let new_ptr = result
            .column(&ColumnKey::new("x"))
            .unwrap()
            .as_f64_view()
            .unwrap()
            .as_ptr();
        assert_eq!(orig_ptr, new_ptr);
    }

    #[test]
    fn select_columns_unknown_key_errors() {
        let store = test_store();
        match store.select_columns(&[ColumnKey::new("x"), ColumnKey::new("nonexistent")]) {
            Err(Error::MissingKey(missing)) => assert_eq!(missing.as_str(), "nonexistent"),
            other => panic!("expected MissingKey, got {other:?}"),
        }
    }

    #[test]
    fn select_columns_empty_keys() {
        let store = test_store();
        let result = store.select_columns(&[]).unwrap();
        assert_eq!(result.len(), store.len());
        assert!(result.schema().keys.is_empty());
    }

    // --- slice_range ---

    #[test]
    fn slice_range_basic() {
        let store = test_store();
        let sliced = store.slice_range(1..3).unwrap();
        assert_eq!(sliced.len(), 2);

        let ts = sliced.column(&ColumnKey::new("timestamp")).unwrap();
        assert_eq!(ts.as_f64_view().unwrap().as_slice().unwrap(), &[2.0, 3.0]);
        let x = sliced.column(&ColumnKey::new("x")).unwrap();
        assert_eq!(x.as_f64_view().unwrap().as_slice().unwrap(), &[20.0, 30.0]);
    }

    #[test]
    fn slice_range_full() {
        let store = test_store();
        let sliced = store.slice_range(0..3).unwrap();
        assert_eq!(sliced.len(), 3);

        let ts = sliced.column(&ColumnKey::new("timestamp")).unwrap();
        assert_eq!(
            ts.as_f64_view().unwrap().as_slice().unwrap(),
            &[1.0, 2.0, 3.0]
        );
    }

    #[test]
    fn slice_range_empty() {
        let store = test_store();
        let sliced = store.slice_range(1..1).unwrap();
        assert_eq!(sliced.len(), 0);
        assert!(sliced.is_empty());
    }

    #[test]
    fn slice_range_nd_column() {
        let schema = Arc::new(
            Schema::new()
                .column("ts", DType::F64, ColumnShape::Scalar)
                .unwrap()
                .column("kp", DType::F64, ColumnShape::Fixed(vec![2]))
                .unwrap(),
        );
        let store = DataStore::new(schema)
            .with_column("ts", Column::from_vec_f64(vec![1.0, 2.0, 3.0, 4.0]))
            .unwrap()
            .with_column(
                "kp",
                Column::from_shape_vec_f64(&[4, 2], vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
                    .unwrap(),
            )
            .unwrap();

        let sliced = store.slice_range(1..3).unwrap();
        assert_eq!(sliced.len(), 2);
        let kp = sliced.column(&ColumnKey::new("kp")).unwrap();
        assert_eq!(kp.shape(), &[2, 2]);
        let arr = kp.as_f64_view().unwrap();
        assert_eq!(arr[[0, 0]], 2.0);
        assert_eq!(arr[[1, 1]], 5.0);
    }

    #[test]
    fn slice_range_categorical() {
        let cat_dtype =
            Arc::new(CategoricalDtype::new(vec!["a".into(), "b".into(), "c".into()]).unwrap());
        let store = categorical_store(&cat_dtype, vec![0.0, 1.0, 2.0, 3.0], &["a", "b", "c", "a"]);
        let sliced = store.slice_range(1..3).unwrap();
        assert_eq!(sliced.len(), 2);
        let side = sliced.column(&ColumnKey::new("side")).unwrap();
        let codes = side.as_u8_view().unwrap();
        assert_eq!(codes[[0]], cat_dtype.encode("b").unwrap());
        assert_eq!(codes[[1]], cat_dtype.encode("c").unwrap());
    }

    #[test]
    fn gather_respects_mmap_policy() {
        let policy = MmapPolicy {
            threshold_bytes: 10,
            scratch_dir: None,
        };
        let schema = Arc::new(
            Schema::new()
                .column("x", DType::F64, ColumnShape::Scalar)
                .unwrap(),
        );
        let store = Arc::new(
            DataStore::new(schema)
                .with_mmap_policy(Some(policy))
                .with_column("x", Column::from_vec_f64(vec![1.0, 2.0, 3.0, 4.0, 5.0]))
                .unwrap(),
        );
        let gathered = store.gather(&[0, 1, 2, 3, 4]).unwrap();
        assert!(gathered.column(&ColumnKey::new("x")).unwrap().is_mmap());
    }

    #[test]
    fn gather_below_threshold_stays_heap() {
        let policy = MmapPolicy {
            threshold_bytes: 1_000_000,
            scratch_dir: None,
        };
        let schema = Arc::new(
            Schema::new()
                .column("x", DType::F64, ColumnShape::Scalar)
                .unwrap(),
        );
        let store = Arc::new(
            DataStore::new(schema)
                .with_mmap_policy(Some(policy))
                .with_column("x", Column::from_vec_f64(vec![1.0, 2.0, 3.0]))
                .unwrap(),
        );
        let gathered = store.gather(&[0, 1, 2]).unwrap();
        assert!(!gathered.column(&ColumnKey::new("x")).unwrap().is_mmap());
    }

    #[test]
    fn concatenate_respects_mmap_policy() {
        let policy = MmapPolicy {
            threshold_bytes: 10,
            scratch_dir: None,
        };
        let schema = Arc::new(
            Schema::new()
                .column("x", DType::F64, ColumnShape::Scalar)
                .unwrap(),
        );
        let s1 = DataStore::new(Arc::clone(&schema))
            .with_mmap_policy(Some(policy.clone()))
            .with_column("x", Column::from_vec_f64(vec![1.0, 2.0, 3.0]))
            .unwrap();
        let s2 = DataStore::new(schema)
            .with_column("x", Column::from_vec_f64(vec![4.0, 5.0, 6.0]))
            .unwrap();
        let combined = DataStore::concatenate(&[&s1, &s2]).unwrap();
        // 6 * 8 = 48 > 10 -> mmap
        assert!(combined.column(&ColumnKey::new("x")).unwrap().is_mmap());
        // Policy should be the most conservative
        assert!(combined.mmap_policy().is_some());
    }

    #[test]
    fn concatenate_below_threshold_stays_heap() {
        let policy = MmapPolicy {
            threshold_bytes: 1_000_000,
            scratch_dir: None,
        };
        let schema = Arc::new(
            Schema::new()
                .column("x", DType::F64, ColumnShape::Scalar)
                .unwrap(),
        );
        let s1 = DataStore::new(Arc::clone(&schema))
            .with_mmap_policy(Some(policy))
            .with_column("x", Column::from_vec_f64(vec![1.0, 2.0]))
            .unwrap();
        let s2 = DataStore::new(schema)
            .with_column("x", Column::from_vec_f64(vec![3.0]))
            .unwrap();
        let combined = DataStore::concatenate(&[&s1, &s2]).unwrap();
        assert!(!combined.column(&ColumnKey::new("x")).unwrap().is_mmap());
    }

    #[test]
    fn with_mmap_policy_on_existing_store_applies_to_derivations() {
        let schema = Arc::new(
            Schema::new()
                .column("x", DType::F64, ColumnShape::Scalar)
                .unwrap(),
        );
        // Build without policy
        let store = Arc::new(
            DataStore::new(schema)
                .with_column("x", Column::from_vec_f64(vec![1.0, 2.0, 3.0, 4.0, 5.0]))
                .unwrap(),
        );
        assert!(!store.column(&ColumnKey::new("x")).unwrap().is_mmap());

        // Apply policy after construction — derive via gather
        let policy = MmapPolicy {
            threshold_bytes: 10,
            scratch_dir: None,
        };
        let with_policy = Arc::new(store.with_mmap_policy(Some(policy)));
        let gathered = with_policy.gather(&[0, 1, 2, 3, 4]).unwrap();
        assert!(
            gathered.column(&ColumnKey::new("x")).unwrap().is_mmap(),
            "derived column should be mmap-backed after applying policy"
        );
    }
}
