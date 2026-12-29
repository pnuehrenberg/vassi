// The macros are declared before the modules that use them, `source_scope` and
// `grouping_scope`.

/// Declare a scoping class built from a mapping keyed by a single id.
///
/// Keys are stored as raw Python objects; encoding to `Id` is deferred to use
/// time, against the consuming container's id dtype.
///
/// `getter` names a property that returns the mapping as a new dict, and makes
/// the class picklable. The stub declares the property.
///
/// `validate` is a function of the key and the value of an entry. The constructor
/// raises its error.
///
/// A trailing `generic` reaches the `#[pyclass]` attribute and gives the class
/// `__class_getitem__`. Omit it where the stub declares the class without a
/// type parameter.
macro_rules! id_keyed_scope {
    (
        $struct_name:ident,
        py_name = $py_name:literal,
        module = $module:literal,
        $(getter = $getter:ident,)?
        $(validate = $validate:path,)?
        doc = $doc:literal,
        empty_msg = $empty_msg:literal,
        repr_prefix = $repr_prefix:literal,
        repr_noun = $repr_noun:literal
        $(, $generic:ident)?
    ) => {
        #[doc = $doc]
        #[pyclass(name = $py_name, module = $module, frozen $(, $generic)?)]
        #[derive(Debug)]
        pub struct $struct_name {
            pub(crate) mapping: Vec<(Py<PyAny>, Py<PyAny>)>,
        }

        #[pymethods]
        impl $struct_name {
            #[new]
            fn new(mapping: &Bound<'_, PyMapping>) -> PyResult<Self> {
                let mut entries = Vec::new();
                for item in mapping.items()?.iter() {
                    let (key, value) = item.extract::<(Bound<'_, PyAny>, Bound<'_, PyAny>)>()?;
                    $($validate(&key, &value)?;)?
                    entries.push((key.unbind(), value.unbind()));
                }
                if entries.is_empty() {
                    return Err(pyo3::exceptions::PyValueError::new_err($empty_msg));
                }
                Ok(Self { mapping: entries })
            }

            fn __repr__(&self) -> String {
                format!(
                    "{}({{...}} {} {})",
                    $repr_prefix,
                    self.mapping.len(),
                    $repr_noun
                )
            }

            fn __len__(&self) -> usize {
                self.mapping.len()
            }

            $(
                /// The mapping, as a new dict.
                #[getter]
                fn $getter<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
                    let mapping = PyDict::new(py);
                    for (key, value) in &self.mapping {
                        mapping.set_item(key, value)?;
                    }
                    Ok(mapping)
                }

                /// Pickle by the constructor argument.
                fn __reduce__<'py>(
                    slf: &Bound<'py, Self>,
                ) -> PyResult<(Bound<'py, PyType>, (Bound<'py, PyDict>,))> {
                    Ok((slf.get_type(), (slf.get().$getter(slf.py())?,)))
                }
            )?
        }
    };
}

/// Declare a scoping class built from a mapping keyed by an ordered
/// `(actor, recipient)` pair.
///
/// `getter` names a property that returns the mapping as a new dict, and makes
/// the class picklable. The stub declares the property.
///
/// `validate` is a function of the key and the value of an entry. The constructor
/// raises its error.
///
/// A trailing `generic` reaches the `#[pyclass]` attribute and gives the class
/// `__class_getitem__`. Omit it where the stub declares the class without a
/// type parameter.
macro_rules! pair_keyed_scope {
    (
        $struct_name:ident,
        py_name = $py_name:literal,
        module = $module:literal,
        $(getter = $getter:ident,)?
        $(validate = $validate:path,)?
        doc = $doc:literal,
        key_msg = $key_msg:literal,
        pair_msg = $pair_msg:literal,
        empty_msg = $empty_msg:literal,
        repr_prefix = $repr_prefix:literal
        $(, $generic:ident)?
    ) => {
        #[doc = $doc]
        #[pyclass(name = $py_name, module = $module, frozen $(, $generic)?)]
        #[derive(Debug)]
        pub struct $struct_name {
            /// Stores (actor_key, recipient_key, value) triples. Keys are raw
            /// Python objects; encoding to (Id, Id) is deferred to use time.
            pub(crate) mapping: Vec<(Py<PyAny>, Py<PyAny>, Py<PyAny>)>,
        }

        #[pymethods]
        impl $struct_name {
            #[new]
            fn new(mapping: &Bound<'_, PyMapping>) -> PyResult<Self> {
                let mut entries = Vec::new();
                for item in mapping.items()?.iter() {
                    let (key, value) = item.extract::<(Bound<'_, PyAny>, Bound<'_, PyAny>)>()?;
                    let tuple = key
                        .cast::<PyTuple>()
                        .map_err(|_| pyo3::exceptions::PyTypeError::new_err($key_msg))?;
                    if tuple.len() != 2 {
                        return Err(pyo3::exceptions::PyTypeError::new_err($pair_msg));
                    }
                    $($validate(&key, &value)?;)?
                    entries.push((
                        tuple.get_item(0)?.unbind(),
                        tuple.get_item(1)?.unbind(),
                        value.unbind(),
                    ));
                }
                if entries.is_empty() {
                    return Err(pyo3::exceptions::PyValueError::new_err($empty_msg));
                }
                Ok(Self { mapping: entries })
            }

            fn __repr__(&self) -> String {
                format!("{}({{...}} {} entries)", $repr_prefix, self.mapping.len())
            }

            fn __len__(&self) -> usize {
                self.mapping.len()
            }

            $(
                /// The mapping, as a new dict.
                #[getter]
                fn $getter<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
                    let mapping = PyDict::new(py);
                    for (actor, recipient, value) in &self.mapping {
                        mapping.set_item((actor, recipient), value)?;
                    }
                    Ok(mapping)
                }

                /// Pickle by the constructor argument.
                fn __reduce__<'py>(
                    slf: &Bound<'py, Self>,
                ) -> PyResult<(Bound<'py, PyType>, (Bound<'py, PyDict>,))> {
                    Ok((slf.get_type(), (slf.get().$getter(slf.py())?,)))
                }
            )?
        }
    };
}

pub mod grouping_scope;
pub mod interaction_scope;
pub mod selection_scope;
pub mod source_scope;
pub mod subject_key;

pub use grouping_scope::{PyActorGrouping, PyDyadGrouping, PyGroupGrouping, PyRecipientGrouping};
pub use interaction_scope::{PyAnyDyad, PyThisDyad};
pub use selection_scope::{PyActor, PyGroupSelection, PySpecificActor};
pub use source_scope::{
    PyActorSource, PyDyadSource, PyGlobalSource, PyGroupSource, PyRecipientSource,
};
