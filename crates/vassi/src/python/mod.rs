use pyo3::prelude::*;

mod clipboard;

pub fn register_classes(m: &Bound<'_, PyModule>) -> PyResult<()> {
    containers::python::register_classes(m)?;
    clipboard::register(m)?;
    Ok(())
}

#[cfg(feature = "pymodule")]
#[pymodule(name = "core")]
fn vassi(m: &Bound<'_, PyModule>) -> PyResult<()> {
    register_classes(m)
}
