use pyo3::prelude::*;

use columnar_store::python::row::PyRow;

//  @pyi-doc:Instance:python/vassi/trajectory/view/__init__.pyi
/// One row of a timestamped view.
#[pyclass(name = "Instance", extends = PyRow)]
pub struct PyInstance;
