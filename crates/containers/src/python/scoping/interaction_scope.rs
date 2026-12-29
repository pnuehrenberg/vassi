use pyo3::prelude::*;

//  @pyi-doc:ThisDyad:python/vassi/containers/scoping/interaction_scope/__init__.pyi
/// Match timestamps by the annotations of the dyad itself.
#[pyclass(
    name = "ThisDyad",
    module = "vassi.containers.scoping.interaction_scope",
    frozen,
    skip_from_py_object
)]
#[derive(Clone, Debug)]
pub struct PyThisDyad {
    pub(crate) categories: Vec<String>,
}

#[pymethods]
impl PyThisDyad {
    #[new]
    #[pyo3(signature = (*categories))]
    fn new(categories: Vec<String>) -> PyResult<Self> {
        if categories.is_empty() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "at least one category must be provided",
            ));
        }
        Ok(Self { categories })
    }

    fn __repr__(&self) -> String {
        let cats: Vec<&str> = self.categories.iter().map(|s| s.as_str()).collect();
        format!("ThisDyad({cats:?})")
    }

    fn __eq__(&self, other: &PyThisDyad) -> bool {
        self.categories == other.categories
    }
}

//  @pyi-doc:AnyDyad:python/vassi/containers/scoping/interaction_scope/__init__.pyi
/// Match timestamps by the annotations of all dyads with the same actor.
#[pyclass(
    name = "AnyDyad",
    module = "vassi.containers.scoping.interaction_scope",
    frozen,
    skip_from_py_object
)]
#[derive(Clone, Debug)]
pub struct PyAnyDyad {
    pub(crate) categories: Vec<String>,
}

#[pymethods]
impl PyAnyDyad {
    #[new]
    #[pyo3(signature = (*categories))]
    fn new(categories: Vec<String>) -> PyResult<Self> {
        if categories.is_empty() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "at least one category must be provided",
            ));
        }
        Ok(Self { categories })
    }

    fn __repr__(&self) -> String {
        let cats: Vec<&str> = self.categories.iter().map(|s| s.as_str()).collect();
        format!("AnyDyad({cats:?})")
    }

    fn __eq__(&self, other: &PyAnyDyad) -> bool {
        self.categories == other.categories
    }
}
