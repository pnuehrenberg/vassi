//! Python DType class hierarchy.
//!
//! Exposes `DType` (base), `FloatDType`, `IntDType`, and `CategoricalDType`
//! to Python using PyO3's `extends` subclassing pattern.
//
//  @pyi-doc:__module__:python/vassi/columnar_store/dtype/__init__.pyi

use numpy::{PyArray1, PyArrayMethods};
use py_backed_ndarray::{cast_array, describe_array_like, python_type_name};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyList, PyString, PyTuple, PyType};

use crate::categorical::CategoricalDtype;
use crate::error::fmt_names;
use crate::types::DType;

use super::convert::CategoryCode;

// ---------------------------------------------------------------------------
// PyDType — base class
// ---------------------------------------------------------------------------

//  @pyi-doc:DType:python/vassi/columnar_store/dtype/__init__.pyi
/// Element type of a column.
#[pyclass(name = "DType", subclass, skip_from_py_object)]
#[derive(Clone)]
pub struct PyDType;

#[pymethods]
impl PyDType {
    // `DType(float)` gets the same error as `DType()`.
    #[new]
    #[pyo3(signature = (*_arguments))]
    fn new(_arguments: &Bound<'_, PyTuple>) -> PyResult<Self> {
        Err(PyTypeError::new_err(
            "DType is the base class of the dtypes and cannot be created; \
             use float, int or CategoricalDType([...])",
        ))
    }

    //  @pyi-doc:DType.float64:python/vassi/columnar_store/dtype/__init__.pyi
    /// Build a 64-bit floating point dtype.
    #[staticmethod]
    fn float64(py: Python<'_>) -> PyResult<Py<PyAny>> {
        let obj = Py::new(py, (PyFloatDType, PyDType))?;
        Ok(obj.into_any())
    }

    //  @pyi-doc:DType.int64:python/vassi/columnar_store/dtype/__init__.pyi
    /// Build a 64-bit signed integer dtype.
    #[staticmethod]
    fn int64(py: Python<'_>) -> PyResult<Py<PyAny>> {
        let obj = Py::new(py, (PyIntDType, PyDType))?;
        Ok(obj.into_any())
    }

    //  @pyi-doc:DType.categorical:python/vassi/columnar_store/dtype/__init__.pyi
    /// Build a categorical dtype with the given category labels.
    #[staticmethod]
    fn categorical(py: Python<'_>, categories: Vec<String>) -> PyResult<Py<PyAny>> {
        let inner = CategoricalDtype::new(categories).map_err(PyErr::from)?;
        let obj = Py::new(py, (PyCategoricalDType { inner }, PyDType))?;
        Ok(obj.into_any())
    }

    /// Two DType instances are equal iff they have the same concrete type.
    /// CategoricalDType additionally compares categories.
    fn __eq__(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> bool {
        // Must be the exact same Python type.
        if !slf.get_type().is(other.get_type()) {
            return false;
        }
        // For CategoricalDType, also compare categories.
        if let (Ok(lhs), Ok(rhs)) = (
            slf.as_any().cast::<PyCategoricalDType>(),
            other.cast::<PyCategoricalDType>(),
        ) {
            return lhs.borrow().inner == rhs.borrow().inner;
        }
        true
    }
}

// ---------------------------------------------------------------------------
// PyFloatDType
// ---------------------------------------------------------------------------

//  @pyi-doc:FloatDType:python/vassi/columnar_store/dtype/__init__.pyi
/// Element type of a column of 64-bit floating point numbers.
#[pyclass(name = "FloatDType", extends = PyDType, skip_from_py_object)]
#[derive(Clone)]
pub struct PyFloatDType;

#[pymethods]
impl PyFloatDType {
    #[new]
    fn new() -> (Self, PyDType) {
        (PyFloatDType, PyDType)
    }

    fn __repr__(&self) -> &'static str {
        "DType.Float64"
    }
}

// ---------------------------------------------------------------------------
// PyIntDType
// ---------------------------------------------------------------------------

//  @pyi-doc:IntDType:python/vassi/columnar_store/dtype/__init__.pyi
/// Element type of a column of 64-bit signed integers.
#[pyclass(name = "IntDType", extends = PyDType, skip_from_py_object)]
#[derive(Clone)]
pub struct PyIntDType;

#[pymethods]
impl PyIntDType {
    #[new]
    fn new() -> (Self, PyDType) {
        (PyIntDType, PyDType)
    }

    fn __repr__(&self) -> &'static str {
        "DType.Int64"
    }
}

// ---------------------------------------------------------------------------
// PyCategoricalDType
// ---------------------------------------------------------------------------

//  @pyi-doc:CategoricalDType:python/vassi/columnar_store/dtype/__init__.pyi
/// Element type of a column with a fixed set of string labels.
#[pyclass(name = "CategoricalDType", extends = PyDType, skip_from_py_object)]
#[derive(Clone)]
pub struct PyCategoricalDType {
    pub(crate) inner: CategoricalDtype,
}

impl PyCategoricalDType {
    /// The code of `label`, or an error that lists the categories.
    fn code_of(&self, label: &str) -> PyResult<u8> {
        self.inner.encode(label).map_err(|_| {
            let allowed = match self.inner.categories() {
                [] => "the list of categories is empty".to_string(),
                categories => format!("the categories are {}", fmt_names(categories)),
            };
            PyValueError::new_err(format!("'{label}' is no category; {allowed}"))
        })
    }
}

#[pymethods]
impl PyCategoricalDType {
    //  @pyi-doc:CategoricalDType.__init__:python/vassi/columnar_store/dtype/__init__.pyi
    /// Create a categorical dtype from an ordered list of labels.
    #[new]
    fn new(categories: Vec<String>) -> PyResult<(Self, PyDType)> {
        let inner = CategoricalDtype::new(categories).map_err(PyErr::from)?;
        Ok((PyCategoricalDType { inner }, PyDType))
    }

    //  @pyi-doc:CategoricalDType.discover:python/vassi/columnar_store/dtype/__init__.pyi
    /// Build a categorical dtype from the labels that occur in the data.
    #[staticmethod]
    fn discover(py: Python<'_>, labels: Vec<String>) -> PyResult<Py<PyCategoricalDType>> {
        let refs: Vec<&str> = labels.iter().map(|s| s.as_str()).collect();
        let inner = CategoricalDtype::discover(&refs).map_err(PyErr::from)?;
        Py::new(py, (PyCategoricalDType { inner }, PyDType))
    }

    //  @pyi-doc:CategoricalDType.categories:python/vassi/columnar_store/dtype/__init__.pyi
    /// Category labels in the order of their codes.
    #[getter]
    fn categories(&self) -> Vec<String> {
        self.inner.categories().to_vec()
    }

    /// Return the number of categories.
    fn __len__(&self) -> usize {
        self.inner.len()
    }

    //  @pyi-doc:CategoricalDType.encode:python/vassi/columnar_store/dtype/__init__.pyi
    /// Encode a single label to its integer code.
    fn encode(&self, label: &str) -> PyResult<u8> {
        self.code_of(label)
    }

    //  @pyi-doc:CategoricalDType.decode:python/vassi/columnar_store/dtype/__init__.pyi
    /// Decode a single integer code to its label.
    fn decode(&self, code: CategoryCode) -> PyResult<String> {
        self.inner
            .decode(code.0)
            .map(|s| s.to_string())
            .map_err(Into::into)
    }

    //  @pyi-doc:CategoricalDType.encode_array:python/vassi/columnar_store/dtype/__init__.pyi
    /// Encode an array of labels to ``np.uint8`` codes.
    fn encode_array<'py>(
        &self,
        py: Python<'py>,
        labels: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<u8>>> {
        let not_strings = |got: String| {
            PyTypeError::new_err(format!("labels must be a 1-D array of strings, got {got}"))
        };
        let list = labels
            .call_method0("tolist")
            .ok()
            .and_then(|list| list.cast_into::<PyList>().ok())
            .ok_or_else(|| not_strings(describe_array_like(labels)))?;
        let codes = list
            .iter()
            .enumerate()
            .map(|(index, item)| match item.cast::<PyString>() {
                Ok(label) => self.code_of(label.to_str()?),
                Err(_) if item.is_instance_of::<PyList>() => {
                    Err(not_strings(describe_array_like(labels)))
                }
                Err(_) => Err(not_strings(format!(
                    "{} at index {index}",
                    python_type_name(&item)
                ))),
            })
            .collect::<PyResult<Vec<u8>>>()?;
        Ok(PyArray1::from_vec(py, codes))
    }

    //  @pyi-doc:CategoricalDType.decode_array:python/vassi/columnar_store/dtype/__init__.pyi
    /// Decode a ``np.uint8`` array of codes to labels.
    fn decode_array<'py>(
        &self,
        py: Python<'py>,
        codes: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let codes = cast_array::<u8, ndarray::IxDyn>(codes, "codes")?;
        let readonly = codes.try_readonly()?;
        let view = readonly.as_array();
        let shape: Vec<usize> = view.shape().to_vec();
        let strings: Vec<String> = view
            .iter()
            .map(|&code| {
                self.inner
                    .decode(code)
                    .map(|s| s.to_string())
                    .map_err(PyErr::from)
            })
            .collect::<PyResult<_>>()?;
        // Build a Python list then call np.array(...) to get a Unicode array,
        // reshaped to match the input array's shape.
        let np = py.import("numpy")?;
        let py_list = PyList::new(py, &strings)?;
        // numpy types an empty list as float64 unless told otherwise.
        let arr = np.call_method1("array", (py_list, py.get_type::<PyString>()))?;
        let arr = arr.call_method1("reshape", (shape,))?;
        Ok(arr)
    }

    fn __repr__(&self) -> String {
        format!("CategoricalDType({:?})", self.inner.categories())
    }
}

// ---------------------------------------------------------------------------
// DType extraction helper
// ---------------------------------------------------------------------------

/// Extract the Rust [`DType`] from a Python dtype specification.
///
/// Accepts any of:
/// - `float` or `int` (Python builtin types)
/// - `FloatDType` or `IntDType` (the class itself, not an instance)
/// - A `DType` subclass instance (`FloatDType()`, `IntDType()`, `CategoricalDType(...)`)
///
/// Returns `TypeError` for unrecognised types.
pub fn dtype_from_pyany(obj: &Bound<'_, PyAny>) -> PyResult<DType> {
    // Check for Python builtin types: float, int
    let py = obj.py();
    let builtins = py.import("builtins")?;
    if obj.is(&builtins.getattr("float")?) {
        return Ok(DType::F64);
    }
    if obj.is(&builtins.getattr("int")?) {
        return Ok(DType::I64);
    }

    // Check for DType subclass types (the class itself, not an instance)
    let float_type = py.get_type::<PyFloatDType>();
    let int_type = py.get_type::<PyIntDType>();
    if obj.is(&float_type) {
        return Ok(DType::F64);
    }
    if obj.is(&int_type) {
        return Ok(DType::I64);
    }

    // Check for DType subclass instances
    if let Ok(cat) = obj.extract::<PyRef<'_, PyCategoricalDType>>() {
        return Ok(DType::Categorical(std::sync::Arc::new(cat.inner.clone())));
    }
    if obj.is_instance_of::<PyFloatDType>() {
        return Ok(DType::F64);
    }
    if obj.is_instance_of::<PyIntDType>() {
        return Ok(DType::I64);
    }

    let got = match obj.cast::<PyType>() {
        Ok(class) => {
            let stands_for_labels = class.is_subclass_of::<PyString>()?
                || class.is(py.get_type::<PyCategoricalDType>());
            let advice = if stands_for_labels {
                "; labels need a CategoricalDType with a list of them, for example \
                 CategoricalDType(['a', 'b'])"
            } else {
                ""
            };
            format!("the type {}{advice}", class.qualname()?)
        }
        Err(_) => python_type_name(obj),
    };
    Err(PyTypeError::new_err(format!(
        "expected a dtype (float, int, FloatDType, IntDType, or CategoricalDType), got {got}"
    )))
}
