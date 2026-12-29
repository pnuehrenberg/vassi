//  @pyi-doc:__module__:python/vassi/columnar_store/store/__init__.pyi

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::PyList;

use crate::store::DataStore;
use crate::types::{Column, ColumnKey};

use super::collection::PyCollectionView;
use super::column::PyColumn;
use super::column_buffer::PyColumnBuffer;
use super::convert::{
    column_to_numpy, mmap_policy, numpy_to_column, read_options, row_range, shape_lengths,
};
use super::schema::PySchema;
use super::types::dtype_from_pyany;

//  @pyi-doc:DataStore:python/vassi/columnar_store/store/__init__.pyi
/// Immutable container for tabular data, with one array per column.
#[pyclass(name = "DataStore")]
pub struct PyDataStore {
    pub(crate) inner: Arc<DataStore>,
}

impl PyDataStore {
    fn wrap(store: Arc<DataStore>) -> Self {
        Self { inner: store }
    }

    /// The data of column `key`: a `Column` as it is, an array with the element
    /// type that the schema declares.
    fn column_data(&self, key: &ColumnKey, data: &Bound<'_, PyAny>) -> PyResult<Column> {
        if let Ok(column) = data.cast::<PyColumn>() {
            return Ok(column.borrow().inner.clone());
        }
        let schema = self.inner.schema();
        numpy_to_column(data, schema.dtype_for(key)?, key.as_str())
    }

    /// The Rust store, for other crates.
    pub fn inner_arc(&self) -> &Arc<DataStore> {
        &self.inner
    }

    /// Construct from an existing `Arc<DataStore>`, for other crates.
    pub fn from_arc(store: &Arc<DataStore>) -> Self {
        Self {
            inner: Arc::clone(store),
        }
    }
}

#[pymethods]
impl PyDataStore {
    //  @pyi-doc:DataStore.__init__:python/vassi/columnar_store/store/__init__.pyi
    /// Create an empty store with the given schema.
    #[new]
    fn new(schema: &PySchema) -> Self {
        let mut store = DataStore::new(Arc::clone(&schema.inner));
        if !schema.extra_metadata.is_empty() {
            store = store.with_extra_metadata(schema.extra_metadata.clone());
        }
        Self {
            inner: Arc::new(store),
        }
    }

    /// Return the number of rows.
    fn __len__(&self) -> usize {
        self.inner.len()
    }

    // -----------------------------------------------------------------------
    // Accessors
    // -----------------------------------------------------------------------

    //  @pyi-doc:DataStore.schema:python/vassi/columnar_store/store/__init__.pyi
    /// Schema of the store, including its extra metadata.
    #[getter]
    fn schema(&self) -> PySchema {
        PySchema::from_arc_with_metadata(
            self.inner.schema_arc(),
            self.inner.extra_metadata().clone(),
        )
    }

    //  @pyi-doc:DataStore.extra_metadata:python/vassi/columnar_store/store/__init__.pyi
    /// Extra metadata of the store, a dictionary of strings.
    #[getter]
    fn extra_metadata(&self) -> HashMap<String, String> {
        self.inner.extra_metadata().clone()
    }

    //  @pyi-doc:DataStore.keys:python/vassi/columnar_store/store/__init__.pyi
    /// Return the sorted names of all columns with data.
    fn keys(&self) -> Vec<String> {
        self.inner
            .keys()
            .into_iter()
            .map(|k| k.as_str().to_owned())
            .collect()
    }

    //  @pyi-doc:DataStore.column:python/vassi/columnar_store/store/__init__.pyi
    /// Return a column as a read-only numpy array.
    fn column<'py>(&self, py: Python<'py>, key: &str) -> PyResult<Bound<'py, PyAny>> {
        let col_key = ColumnKey::new(key);
        let col = self.inner.column(&col_key).map_err(PyErr::from)?;
        column_to_numpy(py, col)
    }

    // -----------------------------------------------------------------------
    // Builder methods
    // -----------------------------------------------------------------------

    //  @pyi-doc:DataStore.with_column:python/vassi/columnar_store/store/__init__.pyi
    /// Add a column to the store under ``key``.
    fn with_column(&self, key: &str, data: &Bound<'_, PyAny>) -> PyResult<Self> {
        let col_key = ColumnKey::new(key);
        let column = self.column_data(&col_key, data)?;
        let store = self
            .inner
            .with_column(col_key, column)
            .map_err(PyErr::from)?;
        Ok(Self::wrap(Arc::new(store)))
    }

    //  @pyi-doc:DataStore.with_replaced_column:python/vassi/columnar_store/store/__init__.pyi
    /// Replace an existing column with new data.
    fn with_replaced_column(&self, key: &str, data: &Bound<'_, PyAny>) -> PyResult<Self> {
        let col_key = ColumnKey::new(key);
        // The store has to have the column already.
        self.inner.column(&col_key)?;
        let column = self.column_data(&col_key, data)?;
        let store = self
            .inner
            .with_replaced_column(col_key, column)
            .map_err(PyErr::from)?;
        Ok(Self::wrap(Arc::new(store)))
    }

    //  @pyi-doc:DataStore.with_schema:python/vassi/columnar_store/store/__init__.pyi
    /// Return a copy of the store with a schema that declares more columns.
    fn with_schema(&self, schema: &PySchema) -> PyResult<Self> {
        let store = self
            .inner
            .with_schema(Arc::clone(&schema.inner))
            .map_err(PyErr::from)?;
        Ok(Self::wrap(Arc::new(store)))
    }

    //  @pyi-doc:DataStore.with_mmap_policy:python/vassi/columnar_store/store/__init__.pyi
    /// Set the size above which new columns are kept in temp files.
    #[pyo3(signature = (threshold, *, scratch_dir = None))]
    fn with_mmap_policy(
        &self,
        threshold: Option<i128>,
        scratch_dir: Option<PathBuf>,
    ) -> PyResult<Self> {
        let policy = mmap_policy("threshold", threshold, scratch_dir)?;
        Ok(Self::wrap(Arc::new(self.inner.with_mmap_policy(policy))))
    }

    //  @pyi-doc:DataStore.with_extra_metadata:python/vassi/columnar_store/store/__init__.pyi
    /// Replace the extra metadata of the store, a dictionary of strings.
    fn with_extra_metadata(&self, metadata: HashMap<String, String>) -> PyResult<Self> {
        Ok(Self::wrap(Arc::new(
            self.inner.with_extra_metadata(metadata),
        )))
    }

    //  @pyi-doc:DataStore.buffer:python/vassi/columnar_store/store/__init__.pyi
    /// Create a column buffer with as many rows as this store.
    #[pyo3(signature = (dtype, shape = None))]
    fn buffer(
        &self,
        dtype: &Bound<'_, PyAny>,
        shape: Option<Vec<i128>>,
    ) -> PyResult<PyColumnBuffer> {
        let mut full_shape = vec![self.inner.len()];
        full_shape.extend(shape_lengths(shape.unwrap_or_default())?);

        PyColumnBuffer::from_rust_dtype(
            dtype_from_pyany(dtype)?,
            full_shape,
            self.inner.mmap_policy().cloned(),
        )
    }

    // -----------------------------------------------------------------------
    // Persistence
    // -----------------------------------------------------------------------

    //  @pyi-doc:DataStore.to_file:python/vassi/columnar_store/store/__init__.pyi
    /// Write the store to an Arrow IPC file.
    fn to_file(&self, path: PathBuf) -> PyResult<()> {
        self.inner.to_file(path).map_err(PyErr::from)
    }

    //  @pyi-doc:DataStore.from_file:python/vassi/columnar_store/store/__init__.pyi
    /// Read a data store from an Arrow IPC file.
    #[staticmethod]
    #[pyo3(signature = (path, *, mmap_threshold = 0))]
    fn from_file(path: PathBuf, mmap_threshold: Option<i128>) -> PyResult<Self> {
        let store = DataStore::from_file(path, read_options(mmap_threshold)?)?;
        Ok(Self::wrap(store))
    }

    // -----------------------------------------------------------------------
    // Derivation
    // -----------------------------------------------------------------------

    //  @pyi-doc:DataStore.reorder:python/vassi/columnar_store/store/__init__.pyi
    /// Reorder the rows by an array of row indices.
    fn reorder(&self, indices: &Bound<'_, PyAny>) -> PyResult<Self> {
        let idx = py_backed_ndarray::extract_indices(indices, "indices")?;
        let store = self.inner.reorder(&idx).map_err(PyErr::from)?;
        Ok(Self::wrap(store))
    }

    //  @pyi-doc:DataStore.gather:python/vassi/columnar_store/store/__init__.pyi
    /// Select rows by an array of row indices, with duplicates allowed.
    fn gather(&self, indices: &Bound<'_, PyAny>) -> PyResult<Self> {
        let idx = py_backed_ndarray::extract_indices(indices, "indices")?;
        let store = self.inner.gather(&idx).map_err(PyErr::from)?;
        Ok(Self::wrap(store))
    }

    //  @pyi-doc:DataStore.slice:python/vassi/columnar_store/store/__init__.pyi
    /// Return the rows from ``start`` to ``stop``.
    fn slice(&self, start: i128, stop: i128) -> PyResult<Self> {
        Ok(Self::wrap(self.inner.slice_range(row_range(start, stop)?)?))
    }

    //  @pyi-doc:DataStore.select_columns:python/vassi/columnar_store/store/__init__.pyi
    /// Return a copy of the store with only the given columns.
    fn select_columns(&self, keys: Vec<String>) -> PyResult<Self> {
        let col_keys: Vec<ColumnKey> = keys.into_iter().map(ColumnKey::new).collect();
        Ok(Self::wrap(self.inner.select_columns(&col_keys)?))
    }

    //  @pyi-doc:DataStore.concatenate:python/vassi/columnar_store/store/__init__.pyi
    /// Concatenate the rows of several stores.
    #[staticmethod]
    fn concatenate(stores: &Bound<'_, PyList>) -> PyResult<Self> {
        let bound_stores: Vec<Bound<'_, PyDataStore>> = stores
            .iter()
            .map(|item| item.cast::<PyDataStore>().cloned().map_err(PyErr::from))
            .collect::<PyResult<_>>()?;
        // Keep borrowed guards alive for the duration of the call.
        let borrows: Vec<PyRef<'_, PyDataStore>> =
            bound_stores.iter().map(|b| b.borrow()).collect();
        let refs: Vec<&DataStore> = borrows.iter().map(|b| b.inner.as_ref()).collect();
        let store = DataStore::concatenate(&refs).map_err(PyErr::from)?;
        Ok(Self::wrap(store))
    }

    //  @pyi-doc:DataStore.pin_to_memory:python/vassi/columnar_store/store/__init__.pyi
    /// Copy all memory-mapped columns into memory.
    fn pin_to_memory(&self) -> PyResult<Self> {
        Ok(Self::wrap(self.inner.pin_to_memory()?))
    }

    // -----------------------------------------------------------------------
    // View
    // -----------------------------------------------------------------------

    //  @pyi-doc:DataStore.as_view:python/vassi/columnar_store/store/__init__.pyi
    /// Return a ``CollectionView`` of all rows of the store.
    fn as_view(&self) -> PyResult<PyCollectionView> {
        Ok(PyCollectionView::new(Arc::clone(&self.inner)))
    }
}
