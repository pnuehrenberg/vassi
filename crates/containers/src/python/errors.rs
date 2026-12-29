//! Maps `crate::Error` to Python exceptions.

use pyo3::exceptions::{PyIndexError, PyKeyError, PyTypeError, PyValueError};
use pyo3::prelude::*;

use crate::error::Error;

impl From<Error> for PyErr {
    fn from(err: Error) -> Self {
        let msg = err.to_string();
        match err {
            Error::Data(e) => e.into(),
            Error::Intervals(e) => e.into(),
            Error::Trajectory(e) => e.into(),

            Error::ActorNotFound { .. } | Error::UnknownIndividual(_) => PyKeyError::new_err(msg),

            Error::PythonError(e) => e,

            Error::TemporalOutOfBounds { .. } | Error::IndexOutOfRange { .. } => {
                PyIndexError::new_err(msg)
            }

            Error::InIndividual { individual, source } => {
                raised_with(*source, msg, &format!("raised for individual {individual}"))
            }
            Error::InGroup { group, source } => {
                raised_with(*source, msg, &format!("raised for group {group}"))
            }
            Error::InTarget { target, source } => {
                raised_with(*source, msg, &format!("raised for target {target:?}"))
            }
            Error::InColumn { column, source } => {
                raised_with(*source, msg, &format!("raised for column {column}"))
            }
            Error::InFold { fold, source } => {
                raised_with(*source, msg, &format!("raised in fold {fold}"))
            }
            Error::InDyad {
                dyad: [actor, recipient],
                source,
            } => raised_with(
                *source,
                msg,
                &format!("raised for dyad ({actor}, {recipient})"),
            ),
            Error::InExtractor { extractor, source } => {
                raised_with(*source, msg, &format!("raised for extractor '{extractor}'"))
            }

            _ => PyValueError::new_err(msg),
        }
    }
}

/// `source` as an exception with the message `msg`. An exception raised in
/// Python stays as it is and gets `note`.
fn raised_with(source: Error, msg: String, note: &str) -> PyErr {
    let raised_in_python = source.is_raised_in_python();
    let error = PyErr::from(source);
    Python::attach(|py| {
        if raised_in_python {
            add_note(py, &error, note);
            return error;
        }
        PyErr::from_type(error.get_type(py), msg)
    })
}

/// Add a line to the traceback of `error`. An exception that takes no note is
/// left without one.
pub(super) fn add_note(py: Python<'_>, error: &PyErr, note: &str) {
    let _ = error.value(py).call_method1("add_note", (note,));
}

/// Name the target of a value that cannot be read.
pub(super) fn name_target(py: Python<'_>, target: &str, error: PyErr) -> PyErr {
    name_part(py, &format!("target {target:?}"), error)
}

/// Name the part of a `CombinedExtractor` that does not fit a container.
pub(super) fn name_extractor(py: Python<'_>, name: &str, error: PyErr) -> PyErr {
    name_part(py, &format!("extractor '{name}'"), error)
}

/// Write `part` in front of the message. Any other exception than a plain
/// `TypeError` or `ValueError` stays as it is.
pub(super) fn name_part(py: Python<'_>, part: &str, error: PyErr) -> PyErr {
    let class = error.get_type(py);
    if !class.is(py.get_type::<PyTypeError>()) && !class.is(py.get_type::<PyValueError>()) {
        return error;
    }
    PyErr::from_type(class, format!("{part}: {}", error.value(py)))
}
