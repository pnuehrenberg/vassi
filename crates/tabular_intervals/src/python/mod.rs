pub(crate) mod convert;
mod error;
pub mod inner_table;
pub(crate) mod repr;
pub mod table;

use pyo3::prelude::*;

//  @pyi-doc:__module__:python/vassi/tabular_intervals/__init__.pyi
/// Add the Python classes of this crate to `m`.
pub fn register_classes(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<table::PyIntervalTableBase>()?;
    m.add_class::<table::PyIntervalTable>()?;
    m.add_class::<table::PyQuantizedIntervalTable>()?;
    Ok(())
}
