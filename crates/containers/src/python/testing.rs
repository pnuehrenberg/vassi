//! Shared helpers of the unit tests.

/// Start the Python interpreter. A second call has no effect.
pub(crate) fn init_python() {
    pyo3::Python::initialize();
}
