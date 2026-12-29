use pyo3::create_exception;
use pyo3::exceptions::{PyIOError, PyKeyError, PyTypeError, PyValueError};
use pyo3::prelude::*;

use crate::error::Error;

//  @pyi-doc:DTypeError:python/vassi/columnar_store/__init__.pyi
create_exception!(
    vassi.columnar_store,
    DTypeError,
    PyValueError,
    "Raised when a column's dtype or shape is unsuitable for an operation, \
     such as a non-discrete column passed where a discrete partition key is \
     required. Subclass of ValueError."
);

impl From<Error> for PyErr {
    fn from(err: Error) -> Self {
        match &err {
            // Key errors → KeyError
            Error::MissingKey(_) => PyKeyError::new_err(err.to_string()),

            // Type/shape errors → TypeError
            Error::TypeMismatch { .. }
            | Error::DTypeMismatch { .. }
            | Error::ShapeMismatch { .. }
            | Error::ExpectedCategorical { .. } => PyTypeError::new_err(err.to_string()),

            // Dtype/shape unsuitable for a discrete partition key → DTypeError
            Error::NotDiscrete { .. } | Error::NonScalarKeyColumn { .. } => {
                DTypeError::new_err(err.to_string())
            }

            // IO errors → IOError
            Error::Io(_) | Error::ArrowError(_) => PyIOError::new_err(err.to_string()),

            // Everything else → ValueError
            _ => PyValueError::new_err(err.to_string()),
        }
    }
}
