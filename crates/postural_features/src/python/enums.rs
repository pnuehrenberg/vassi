use pyo3::Borrowed;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;

use crate::primitives::FillMode;

/// A `fill` is the string 'edge' or a number:
///
/// ```python
/// shifted.finalize_shift('edge')
/// shifted.finalize_shift(0.0)
/// ```
impl<'a, 'py> FromPyObject<'a, 'py> for FillMode {
    type Error = PyErr;

    fn extract(ob: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        if let Ok(s) = ob.extract::<String>() {
            if s == "edge" {
                return Ok(FillMode::Edge);
            } else {
                return Err(PyValueError::new_err(format!(
                    "Invalid fill mode: '{s}'. Expected 'edge' or a float value."
                )));
            }
        }

        if let Ok(f) = ob.extract::<f64>() {
            return Ok(FillMode::Constant(f));
        }

        Err(PyTypeError::new_err(
            "fill must be either 'edge' or a float value",
        ))
    }
}
