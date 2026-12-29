use std::sync::Arc;

use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;

use crate::CategoryConfig;

//  @pyi-doc:CategoryConfig:python/vassi/containers/__init__.pyi
/// Ordered list of behavior categories, one of which is the background.
#[pyclass(name = "CategoryConfig", frozen, skip_from_py_object)]
#[derive(Clone)]
pub struct PyCategoryConfig {
    pub(crate) inner: Arc<CategoryConfig>,
}

impl PyCategoryConfig {
    pub fn from_arc(arc: &Arc<CategoryConfig>) -> Self {
        Self {
            inner: Arc::clone(arc),
        }
    }

    pub fn inner_arc(&self) -> &Arc<CategoryConfig> {
        &self.inner
    }
}

#[pymethods]
impl PyCategoryConfig {
    #[new]
    fn new(categories: Vec<String>, background: &str) -> PyResult<Self> {
        let inner = CategoryConfig::new(categories, background).map_err(PyErr::from)?;
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    //  @pyi-doc:CategoryConfig.from_dtype:python/vassi/containers/__init__.pyi
    /// Create a configuration from the categories of a dtype and a background.
    #[staticmethod]
    pub(crate) fn from_dtype(dtype: &Bound<'_, PyAny>, background: &str) -> PyResult<Self> {
        let Ok(categories) = dtype.getattr("categories") else {
            return Err(PyTypeError::new_err(format!(
                "dtype must be a CategoricalDType, got {}",
                dtype.repr()?
            )));
        };
        let categories: Vec<String> = categories.extract()?;
        let inner = CategoryConfig::new(categories, background).map_err(PyErr::from)?;
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    //  @pyi-doc:CategoryConfig.categories:python/vassi/containers/__init__.pyi
    /// Names of all categories, including the background, in the order of the codes.
    #[getter]
    fn categories(&self) -> Vec<String> {
        self.inner.categories().to_vec()
    }

    //  @pyi-doc:CategoryConfig.background:python/vassi/containers/__init__.pyi
    /// Name of the background category.
    #[getter]
    fn background(&self) -> &str {
        self.inner.background()
    }

    //  @pyi-doc:CategoryConfig.foreground:python/vassi/containers/__init__.pyi
    /// Names of all categories except the background, in the order of the codes.
    #[getter]
    fn foreground(&self) -> PyResult<Vec<String>> {
        self.inner
            .foreground_categories()
            .map(|v| v.into_iter().map(|s| s.to_owned()).collect())
            .map_err(PyErr::from)
    }

    fn __repr__(&self) -> String {
        format!(
            "CategoryConfig(categories={:?}, background={:?})",
            self.inner.categories(),
            self.inner.background(),
        )
    }

    fn __eq__(&self, other: &PyCategoryConfig) -> bool {
        *self.inner == *other.inner
    }
}
