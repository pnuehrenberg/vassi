use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::error::Error;

impl From<Error> for PyErr {
    fn from(err: Error) -> Self {
        match err {
            // Delegate store errors to columnar_store's mapping
            Error::Store(e) => e.into(),
            // Everything else → ValueError
            _ => PyValueError::new_err(err.to_string()),
        }
    }
}
