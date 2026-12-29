use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::types::TimestampTransform;

//  @pyi-doc:TimestampTransform:python/vassi/trajectory/__init__.pyi
/// Linear transform of timestamps, ``new_t = (old_t - offset) * scale``.
#[pyclass(name = "TimestampTransform", eq, from_py_object)]
#[derive(Clone, PartialEq)]
pub struct PyTimestampTransform {
    pub(crate) inner: TimestampTransform,
}

#[pymethods]
impl PyTimestampTransform {
    //  @pyi-doc:TimestampTransform.__init__:python/vassi/trajectory/__init__.pyi
    /// Create the transform ``new_t = (old_t - offset) * scale``.
    #[new]
    #[pyo3(signature = (offset, scale))]
    fn new(offset: f64, scale: f64) -> Self {
        Self {
            inner: TimestampTransform::new(offset, scale),
        }
    }

    //  @pyi-doc:TimestampTransform.identity:python/vassi/trajectory/__init__.pyi
    /// Build the identity transform, which leaves timestamps unchanged.
    #[staticmethod]
    fn identity() -> Self {
        Self {
            inner: TimestampTransform::identity(),
        }
    }

    //  @pyi-doc:TimestampTransform.grid:python/vassi/trajectory/__init__.pyi
    /// Build the transform that maps evenly spaced timestamps to 0, 1, 2 and so on.
    #[staticmethod]
    fn grid(start: f64, timestep: f64) -> PyResult<Self> {
        if timestep == 0.0 || !timestep.is_finite() {
            return Err(PyValueError::new_err(format!(
                "timestep must be finite and not zero, got {timestep}"
            )));
        }
        Ok(Self {
            inner: TimestampTransform::grid(start, timestep),
        })
    }

    //  @pyi-doc:TimestampTransform.offset:python/vassi/trajectory/__init__.pyi
    /// Value subtracted from each timestamp before scaling.
    #[getter]
    fn offset(&self) -> f64 {
        self.inner.offset
    }

    //  @pyi-doc:TimestampTransform.scale:python/vassi/trajectory/__init__.pyi
    /// Multiplier applied to each timestamp after the offset is subtracted.
    #[getter]
    fn scale(&self) -> f64 {
        self.inner.scale
    }

    //  @pyi-doc:TimestampTransform.apply:python/vassi/trajectory/__init__.pyi
    /// Apply the forward transform to a single timestamp.
    fn apply(&self, t: f64) -> f64 {
        self.inner.apply(t)
    }

    //  @pyi-doc:TimestampTransform.apply_inverse:python/vassi/trajectory/__init__.pyi
    /// Apply the inverse transform to a single timestamp.
    fn apply_inverse(&self, t: f64) -> f64 {
        self.inner.apply_inverse(t)
    }

    //  @pyi-doc:TimestampTransform.then:python/vassi/trajectory/__init__.pyi
    /// Chain two transforms, this one first.
    fn then(&self, other: &PyTimestampTransform) -> Self {
        Self {
            inner: self.inner.then(&other.inner),
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "TimestampTransform(offset={}, scale={})",
            self.inner.offset, self.inner.scale
        )
    }
}
