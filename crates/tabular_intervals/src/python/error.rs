use columnar_store::python::DTypeError;
use pyo3::exceptions::{PyIOError, PyTypeError, PyValueError};
use pyo3::prelude::*;

use crate::error::Error;

impl From<Error> for PyErr {
    fn from(err: Error) -> Self {
        match err {
            Error::Data(e) => e.into(),
            // Both report a value whose element type does not match the
            // column's, the same mismatch the constructors raise TypeError for.
            Error::ValueTypeMismatch { .. }
            | Error::BoundColumnTypeMismatch { .. }
            | Error::CsvTrailingShape { .. } => PyTypeError::new_err(err.to_string()),
            Error::ColumnNotScalar { .. } => DTypeError::new_err(err.to_string()),
            Error::Io(_) => PyIOError::new_err(err.to_string()),
            _ => PyValueError::new_err(err.to_string()),
        }
    }
}
