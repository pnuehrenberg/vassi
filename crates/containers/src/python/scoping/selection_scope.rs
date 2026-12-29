use pyo3::prelude::*;
use pyo3::types::{PyAny, PyFrozenSet, PyMapping, PyString, PyType};

//  @pyi-doc:Actor:python/vassi/containers/scoping/selection_scope/__init__.pyi
/// An actor id that is selected in every group.
#[pyclass(
    name = "Actor",
    module = "vassi.containers.scoping.selection_scope",
    frozen
)]
#[derive(Debug)]
pub struct PyActor {
    pub(crate) value: Py<PyAny>,
}

#[pymethods]
impl PyActor {
    #[new]
    fn new(actor: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self {
            value: actor.clone().unbind(),
        })
    }

    //  @pyi-doc:Actor.actor:python/vassi/containers/scoping/selection_scope/__init__.pyi
    /// Actor id, as it was passed.
    #[getter]
    fn actor(&self, py: Python<'_>) -> Py<PyAny> {
        self.value.clone_ref(py)
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let v = self.value.bind(py).repr()?;
        Ok(format!("Actor(actor={v})"))
    }

    fn __eq__(&self, other: &PyActor, py: Python<'_>) -> PyResult<bool> {
        self.value.bind(py).eq(other.value.bind(py))
    }

    fn __hash__(&self, py: Python<'_>) -> PyResult<isize> {
        self.value.bind(py).hash()
    }

    /// Pickle by the constructor argument.
    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> (Bound<'py, PyType>, (Py<PyAny>,)) {
        (slf.get_type(), (slf.get().actor(slf.py()),))
    }
}

//  @pyi-doc:SpecificActor:python/vassi/containers/scoping/selection_scope/__init__.pyi
/// One actor of one group.
#[pyclass(
    name = "SpecificActor",
    module = "vassi.containers.scoping.selection_scope",
    frozen
)]
#[derive(Debug)]
pub struct PySpecificActor {
    pub(crate) group: Py<PyAny>,
    pub(crate) actor: Py<PyAny>,
}

#[pymethods]
impl PySpecificActor {
    #[new]
    fn new(group: &Bound<'_, PyAny>, actor: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self {
            group: group.clone().unbind(),
            actor: actor.clone().unbind(),
        })
    }

    //  @pyi-doc:SpecificActor.group:python/vassi/containers/scoping/selection_scope/__init__.pyi
    /// Group id, as it was passed.
    #[getter]
    fn group(&self, py: Python<'_>) -> Py<PyAny> {
        self.group.clone_ref(py)
    }

    //  @pyi-doc:SpecificActor.actor:python/vassi/containers/scoping/selection_scope/__init__.pyi
    /// Actor id, as it was passed.
    #[getter]
    fn actor(&self, py: Python<'_>) -> Py<PyAny> {
        self.actor.clone_ref(py)
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let g = self.group.bind(py).repr()?;
        let a = self.actor.bind(py).repr()?;
        Ok(format!("SpecificActor(group={g}, actor={a})"))
    }

    fn __eq__(&self, other: &PySpecificActor, py: Python<'_>) -> PyResult<bool> {
        Ok(self.group.bind(py).eq(other.group.bind(py))?
            && self.actor.bind(py).eq(other.actor.bind(py))?)
    }

    fn __hash__(&self, py: Python<'_>) -> PyResult<isize> {
        let g = self.group.bind(py).hash()?;
        let a = self.actor.bind(py).hash()?;
        Ok(g ^ a)
    }

    /// Pickle by the constructor arguments.
    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> (Bound<'py, PyType>, (Py<PyAny>, Py<PyAny>)) {
        let (py, specific) = (slf.py(), slf.get());
        (slf.get_type(), (specific.group(py), specific.actor(py)))
    }
}

/// The actor ids one entry of a [`PyGroupSelection`] names.
///
/// A value is one actor id, a [`PyActor`], or an iterable of either. A `str` id
/// is read whole rather than iterated, and a [`PyActor`] is read as the id it
/// wraps.
fn actors_of(value: &Bound<'_, PyAny>) -> PyResult<Py<PyFrozenSet>> {
    let py = value.py();
    let single = value.is_instance_of::<PyString>() || value.is_instance_of::<PyActor>();
    let items = if single { None } else { value.try_iter().ok() };
    let actors = match items {
        Some(items) => items
            .map(|item| Ok(actor_id(&item?)))
            .collect::<PyResult<_>>()?,
        None => vec![actor_id(value)],
    };
    Ok(PyFrozenSet::new(py, actors)?.unbind())
}

/// The id a [`PyActor`] wraps, or `actor` itself.
fn actor_id<'py>(actor: &Bound<'py, PyAny>) -> Bound<'py, PyAny> {
    match actor.cast::<PyActor>() {
        Ok(actor) => actor.get().value.bind(actor.py()).clone(),
        Err(_) => actor.clone(),
    }
}

//  @pyi-doc:Group:python/vassi/containers/scoping/selection_scope/__init__.pyi
/// Actors to select, listed by group.
#[pyclass(
    name = "Group",
    module = "vassi.containers.scoping.selection_scope",
    frozen
)]
#[derive(Debug)]
pub struct PyGroupSelection {
    /// `(group_key, actors)` pairs. Keys and actors are raw Python objects;
    /// encoding to `Id` is deferred to the `with_selection` call site.
    pub(crate) mapping: Vec<(Py<PyAny>, Py<PyFrozenSet>)>,
}

#[pymethods]
impl PyGroupSelection {
    #[new]
    fn new(mapping: &Bound<'_, PyMapping>) -> PyResult<Self> {
        let mut entries = Vec::new();
        for item in mapping.items()?.iter() {
            let (key, value) = item.extract::<(Bound<'_, PyAny>, Bound<'_, PyAny>)>()?;
            if value.is_instance_of::<PyGroupSelection>() {
                return Err(pyo3::exceptions::PyTypeError::new_err(
                    "selection_scope.Group nests one level: a value is an \
                     actor id, an Actor, or an iterable of either.",
                ));
            }
            entries.push((key.unbind(), actors_of(&value)?));
        }
        if entries.is_empty() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "selection_scope.Group mapping must not be empty",
            ));
        }
        let py = mapping.py();
        if entries.iter().all(|(_, actors)| actors.bind(py).is_empty()) {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "selection_scope.Group does not name an actor, got {}. Give at least one group an \
                 actor id",
                mapping.repr()?
            )));
        }
        Ok(Self { mapping: entries })
    }

    fn __repr__(&self) -> String {
        format!("Group({{...}} {} groups)", self.mapping.len())
    }

    fn __len__(&self) -> usize {
        self.mapping.len()
    }

    fn __eq__(&self, other: &PyGroupSelection, py: Python<'_>) -> PyResult<bool> {
        if self.mapping.len() != other.mapping.len() {
            return Ok(false);
        }
        for (key, actors) in &self.mapping {
            let mut matched = None;
            for (other_key, other_actors) in &other.mapping {
                if key.bind(py).eq(other_key.bind(py))? {
                    matched = Some(other_actors);
                    break;
                }
            }
            match matched {
                Some(other_actors) if actors.bind(py).eq(other_actors)? => {}
                _ => return Ok(false),
            }
        }
        Ok(true)
    }

    fn __hash__(&self, py: Python<'_>) -> PyResult<isize> {
        let mut hash = 0_isize;
        for (key, _) in &self.mapping {
            hash ^= key.bind(py).hash()?;
        }
        Ok(hash)
    }
}
