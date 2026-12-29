use std::collections::{BTreeSet, HashMap};
use std::path::PathBuf;
use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::PyTuple;

use crate::schema::Schema;
use crate::types::ColumnKey;

use super::column_buffer::PyColumnBuffer;
use super::convert::{mmap_policy, non_negative, shape_lengths, shape_to_rust};
use super::types::dtype_from_pyany;

//  @pyi-doc:Schema:python/vassi/columnar_store/__init__.pyi
/// Column schema of a ``DataStore``, the immutable container for tabular data.
#[pyclass(name = "Schema", subclass, skip_from_py_object)]
#[derive(Clone)]
pub struct PySchema {
    pub(crate) inner: Arc<Schema>,
    pub(crate) extra_metadata: HashMap<String, String>,
}

impl PySchema {
    /// Wrap an existing `Arc<Schema>` into a `PySchema` with no extra metadata.
    pub fn from_arc(arc: &Arc<Schema>) -> Self {
        Self {
            inner: Arc::clone(arc),
            extra_metadata: HashMap::new(),
        }
    }

    /// Wrap an existing `Arc<Schema>` with associated extra metadata.
    ///
    /// Crates that extend `PySchema` via `#[pyclass(extends)]` add their metadata here.
    /// Every `DataStore` constructed from the schema gets it.
    pub fn from_arc_with_metadata(
        arc: &Arc<Schema>,
        extra_metadata: HashMap<String, String>,
    ) -> Self {
        Self {
            inner: Arc::clone(arc),
            extra_metadata,
        }
    }

    /// The Rust schema, for crates that extend `PySchema` via `#[pyclass(extends)]`.
    pub fn inner_arc(&self) -> &Arc<Schema> {
        &self.inner
    }

    /// The extra metadata, for other crates.
    pub fn extra_metadata_ref(&self) -> &HashMap<String, String> {
        &self.extra_metadata
    }
}

#[pymethods]
impl PySchema {
    /// Create an empty column schema.
    #[new]
    fn new() -> Self {
        Self {
            inner: Arc::new(Schema::new()),
            extra_metadata: HashMap::new(),
        }
    }

    //  @pyi-doc:Schema.from_file:python/vassi/columnar_store/__init__.pyi
    /// Read a ``Schema`` from an Arrow IPC file.
    #[staticmethod]
    fn from_file(path: PathBuf) -> PyResult<Self> {
        let (schema, extra_metadata) =
            Schema::from_file_with_metadata(path).map_err(PyErr::from)?;
        Ok(Self {
            inner: Arc::new(schema),
            extra_metadata,
        })
    }

    //  @pyi-doc:Schema.column:python/vassi/columnar_store/__init__.pyi
    /// Add a column with the given name, element type, and trailing shape.
    fn column(
        &self,
        name: &str,
        dtype: &Bound<'_, PyAny>,
        shape: Option<Vec<i128>>,
    ) -> PyResult<Self> {
        let rs_dtype = dtype_from_pyany(dtype)?;
        let rs_shape = shape_to_rust(shape.map(shape_lengths).transpose()?);
        let schema = self
            .inner
            .column(name, rs_dtype, rs_shape)
            .map_err(PyErr::from)?;
        Ok(Self {
            inner: Arc::new(schema),
            extra_metadata: self.extra_metadata.clone(),
        })
    }

    //  @pyi-doc:Schema.keys:python/vassi/columnar_store/__init__.pyi
    /// Return the sorted names of all declared columns.
    fn keys(&self) -> Vec<String> {
        self.inner
            .keys
            .iter()
            .map(|k| k.as_str().to_owned())
            .collect()
    }

    //  @pyi-doc:Schema.dtype_for:python/vassi/columnar_store/__init__.pyi
    /// Look up the element type of a column.
    fn dtype_for<'py>(&self, py: Python<'py>, key: &str) -> PyResult<Bound<'py, PyAny>> {
        let col_key = ColumnKey::new(key);
        let dtype = self.inner.dtype_for(&col_key)?;
        super::convert::dtype_to_python(py, dtype)
    }

    //  @pyi-doc:Schema.shape_for:python/vassi/columnar_store/__init__.pyi
    /// Look up the trailing shape of a column.
    fn shape_for<'py>(&self, py: Python<'py>, key: &str) -> PyResult<Bound<'py, PyTuple>> {
        let col_key = ColumnKey::new(key);
        let shape = self.inner.shape_for(&col_key)?;
        use crate::types::ColumnShape;
        let dims: &[usize] = match shape {
            ColumnShape::Scalar => &[],
            ColumnShape::Fixed(v) => v.as_slice(),
        };
        PyTuple::new(py, dims)
    }

    //  @pyi-doc:Schema.select_keys:python/vassi/columnar_store/__init__.pyi
    /// Return a copy of the schema with only the given columns.
    fn select_keys(&self, keys: Vec<String>) -> PyResult<Self> {
        let key_set: BTreeSet<ColumnKey> = keys.into_iter().map(ColumnKey::new).collect();
        Ok(Self {
            inner: Arc::new(self.inner.select_keys(&key_set)?),
            extra_metadata: self.extra_metadata.clone(),
        })
    }

    //  @pyi-doc:Schema.is_superset_of:python/vassi/columnar_store/__init__.pyi
    /// Test whether this schema declares every column of ``other``.
    fn is_superset_of(&self, other: &PySchema) -> bool {
        self.inner.is_superset_of(&other.inner)
    }

    //  @pyi-doc:Schema.buffer:python/vassi/columnar_store/__init__.pyi
    /// Create a pre-allocated column buffer for a declared column.
    #[pyo3(signature = (column, length, *, mmap_threshold=None, scratch_dir=None))]
    fn buffer(
        &self,
        column: &str,
        length: i128,
        mmap_threshold: Option<i128>,
        scratch_dir: Option<PathBuf>,
    ) -> PyResult<PyColumnBuffer> {
        let key = ColumnKey::new(column);
        let dtype = self.inner.dtype_for(&key)?;
        let shape = self.inner.shape_for(&key)?;
        let mut full_shape = vec![non_negative("length", length)?];
        full_shape.extend(shape.trailing_dims());
        PyColumnBuffer::from_rust_dtype(
            dtype.clone(),
            full_shape,
            mmap_policy("mmap_threshold", mmap_threshold, scratch_dir)?,
        )
    }

    fn __repr__(&self) -> String {
        let keys: Vec<&str> = self.inner.keys.iter().map(|k| k.as_str()).collect();
        format!("Schema(keys={keys:?})")
    }

    /// Two schemas are equal iff they have the same column names, dtypes,
    /// and trailing shapes.
    ///
    /// This is the equality used by ``DataStore.concatenate`` and
    /// ``CollectionView.concatenate``. ``extra_metadata`` is store-level
    /// state and is intentionally excluded from the comparison.
    ///
    /// Returns ``False`` for comparisons against non-``Schema`` objects.
    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        match other.extract::<PyRef<'_, PySchema>>() {
            Ok(other_schema) => *self.inner == *other_schema.inner,
            Err(_) => false,
        }
    }
}
