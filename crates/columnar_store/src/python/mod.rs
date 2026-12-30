pub mod collection;
pub mod column;
pub mod column_buffer;
pub mod convert;
mod error;
mod files;
pub mod row;
pub mod schema;
pub mod store;
pub mod types;

use pyo3::prelude::*;

use collection::{PyCollectionView, PyCollectionViewIter};
use column::PyColumn;
use column_buffer::PyColumnBuffer;
// Other crates raise the same Python exception.
pub use error::DTypeError;
use row::PyRow;
use schema::PySchema;
use store::PyDataStore;
use types::{PyCategoricalDType, PyDType, PyFloatDType, PyIntDType};

//  @pyi-doc:__module__:python/vassi/columnar_store/__init__.pyi
/// Add the Python classes and functions of this crate to `m`.
pub fn register_classes(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyDType>()?;
    m.add_class::<PyFloatDType>()?;
    m.add_class::<PyIntDType>()?;
    m.add_class::<PyCategoricalDType>()?;
    m.add_class::<PySchema>()?;
    m.add_class::<PyColumn>()?;
    m.add_class::<PyColumnBuffer>()?;
    m.add_class::<PyDataStore>()?;
    m.add_class::<PyCollectionView>()?;
    m.add_class::<PyCollectionViewIter>()?;
    m.add_class::<PyRow>()?;
    m.add_function(wrap_pyfunction!(files::write_text, m)?)?;
    m.add("DTypeError", m.py().get_type::<DTypeError>())?;
    Ok(())
}
