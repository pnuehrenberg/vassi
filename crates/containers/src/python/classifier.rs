//! Bridges Python classifiers by the scikit-learn convention into the traits
//! `Model` and `MultiTargetModel`.

use ndarray::{Array2, ArrayView2};
use py_backed_ndarray::python_type_name;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple, PyType};

use crate::error::{Error, PREDICT_PROBA_RESULT, Result};
use crate::model::Model;
use crate::multi_target::fit::MultiTargetModel;

use super::conversions::extract_proba_2d;
use super::errors::{add_note, name_target};

pub struct PyClassifier {
    obj: Py<PyAny>,
}

impl Clone for PyClassifier {
    fn clone(&self) -> Self {
        Python::attach(|py| Self {
            obj: self.obj.clone_ref(py),
        })
    }
}

impl PyClassifier {
    /// A classifier that `fit` is called on. Fails if it cannot take a seed or
    /// cannot be rebuilt from its parameters.
    pub(crate) fn to_fit(classifier: &Bound<'_, PyAny>) -> PyResult<Self> {
        let model = Self::new(classifier.clone().unbind())?;
        ensure_can_be_fitted(classifier)?;
        Ok(model)
    }

    pub fn new(obj: Py<PyAny>) -> PyResult<Self> {
        Python::attach(|py| {
            let bound = obj.bind(py);
            refuse_class(bound)?;
            for method in &["fit", "predict_proba", "get_params"] {
                if !bound.hasattr(*method)? {
                    return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                        "classifier object missing required method '{method}'"
                    )));
                }
            }
            Ok(Self { obj })
        })
    }

    pub(crate) fn into_object(self) -> Py<PyAny> {
        self.obj
    }
}

/// Fitting leaves `classes_` behind.
fn has_classes(classifier: &Bound<'_, PyAny>) -> bool {
    classifier.getattr("classes_").is_ok()
}

/// Fail for a class where an instance belongs.
fn refuse_class(classifier: &Bound<'_, PyAny>) -> PyResult<()> {
    let Ok(class) = classifier.cast::<PyType>() else {
        return Ok(());
    };
    let name = class.name()?;
    Err(PyTypeError::new_err(format!(
        "model must be a classifier, got the class {name}: pass an instance, as in {name}()"
    )))
}

/// Fail for a classifier that takes no seed or cannot be rebuilt from its
/// parameters.
fn ensure_can_be_fitted(classifier: &Bound<'_, PyAny>) -> PyResult<()> {
    let py = classifier.py();
    // Every fit copies the classifier with scikit-learn.
    py.import("sklearn.base")?;
    let protocols = py.import("vassi.containers.protocols")?;
    let check = |candidate: &Bound<'_, PyAny>| {
        let checked = protocols.call_method1("ensure_valid_classifier", (candidate,));
        checked.map(drop)
    };
    check(classifier).or_else(|error| {
        // Some classifiers report only the parameters that were set.
        let seeded = seeded_copy(classifier, 0).and_then(|copy| check(&copy));
        seeded.map_err(|_| error)
    })
}

/// Call `fit` of an unfitted copy and return the classifier that it returns.
fn call_fit<'py>(
    copy: &Bound<'py, PyAny>,
    x: ArrayView2<'_, f64>,
    y: Bound<'py, PyAny>,
    sample_weight: Option<Bound<'py, PyAny>>,
) -> Result<Py<PyAny>> {
    let py = copy.py();
    let weights = PyDict::new(py);
    if let Some(sample_weight) = sample_weight {
        weights
            .set_item("sample_weight", sample_weight)
            .map_err(Error::PythonError)?;
    }
    let x = numpy::PyArray2::from_array(py, &x);
    let fitted = copy
        .call_method("fit", (x, y), Some(&weights))
        .map_err(Error::PythonError)?;
    if !has_classes(&fitted) {
        return Err(Error::NoFittedClassifier);
    }
    Ok(fitted.unbind())
}

/// An unfitted copy with the same parameters.
fn clone_unfitted<'py>(classifier: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    classifier
        .py()
        .import("sklearn.base")?
        .call_method1("clone", (classifier,))
}

/// An unfitted copy with the same parameters and this random state.
fn seeded_copy<'py>(
    classifier: &Bound<'py, PyAny>,
    random_state: u32,
) -> PyResult<Bound<'py, PyAny>> {
    let copy = clone_unfitted(classifier)?;
    let seed = PyDict::new(copy.py());
    seed.set_item("random_state", random_state)?;
    copy.call_method("set_params", (), Some(&seed))?;
    Ok(copy)
}

impl Model for PyClassifier {
    fn with_random_state(&self, seed: u32) -> Result<Self> {
        Python::attach(|py| {
            let copy = seeded_copy(self.obj.bind(py), seed).map_err(Error::PythonError)?;
            Ok(Self { obj: copy.unbind() })
        })
    }

    fn fit(&self, x: ArrayView2<f64>, y: &[u8], sample_weight: Option<&[f64]>) -> Result<Self> {
        Python::attach(|py| {
            let cloned = clone_unfitted(self.obj.bind(py)).map_err(Error::PythonError)?;
            let y_vec: Vec<i64> = y.iter().map(|&c| c as i64).collect();
            let y_py = numpy::PyArray1::from_vec(py, y_vec).into_any();
            let weights = sample_weight.map(|w| numpy::PyArray1::from_slice(py, w).into_any());
            Ok(PyClassifier {
                obj: call_fit(&cloned, x, y_py, weights)?,
            })
        })
    }

    fn predict_proba(&self, x: ArrayView2<f64>) -> Result<Array2<f64>> {
        if !self.is_fitted() {
            return Err(Error::NotFitted);
        }
        Python::attach(|py| {
            let x_py = numpy::PyArray2::from_array(py, &x);
            let result = self
                .obj
                .bind(py)
                .call_method1("predict_proba", (x_py,))
                .map_err(Error::PythonError)?;
            let arc_arr =
                extract_proba_2d(&result, PREDICT_PROBA_RESULT).map_err(Error::PythonError)?;
            Ok(arc_arr.into_owned())
        })
    }

    fn is_fitted(&self) -> bool {
        Python::attach(|py| has_classes(self.obj.bind(py)))
    }
}

/// A Python classifier for several targets.
pub(crate) struct PyMultiTargetClassifier {
    obj: Py<PyAny>,
    targets: Vec<String>,
}

impl PyMultiTargetClassifier {
    /// A classifier that `fit` is called on. Fails if it cannot take a seed or
    /// cannot be rebuilt from its parameters.
    pub(crate) fn to_fit(classifier: &Bound<'_, PyAny>, targets: Vec<String>) -> PyResult<Self> {
        let model = Self::new(classifier, targets)?;
        ensure_can_be_fitted(classifier)?;
        Ok(model)
    }

    pub(crate) fn new(classifier: &Bound<'_, PyAny>, targets: Vec<String>) -> PyResult<Self> {
        refuse_class(classifier)?;
        Ok(Self {
            obj: classifier.clone().unbind(),
            targets,
        })
    }

    pub(crate) fn into_object(self) -> Py<PyAny> {
        self.obj
    }

    fn fit_copy(
        &self,
        py: Python<'_>,
        x: ArrayView2<'_, f64>,
        y: ArrayView2<'_, f32>,
        sample_weight: Option<ArrayView2<'_, f64>>,
        random_state: u32,
    ) -> Result<Py<PyAny>> {
        let copy = seeded_copy(self.obj.bind(py), random_state).map_err(Error::PythonError)?;
        let y = numpy::PyArray2::from_array(py, &y).into_any();
        let weights = sample_weight.map(|w| numpy::PyArray2::from_array(py, &w).into_any());
        call_fit(&copy, x, y, weights).inspect_err(|error| {
            if let Error::PythonError(error) = error {
                // A classifier knows its targets by position only.
                let positions = self.targets.iter().enumerate();
                let positions: Vec<String> = positions
                    .map(|(position, name)| format!("{position} is {name:?}"))
                    .collect();
                add_note(py, error, &format!("target {}", positions.join(", ")));
            }
        })
    }

    fn matrices(&self, py: Python<'_>, x: ArrayView2<'_, f64>) -> PyResult<Vec<Array2<f64>>> {
        let x = numpy::PyArray2::from_array(py, &x);
        let proba = self.obj.bind(py).call_method1("predict_proba", (x,))?;
        let is_sequence = proba.is_instance_of::<PyList>() || proba.is_instance_of::<PyTuple>();
        if !is_sequence {
            if self.targets.len() == 1 {
                return Ok(vec![
                    extract_proba_2d(&proba, PREDICT_PROBA_RESULT)?.into_owned(),
                ]);
            }
            return Err(PyTypeError::new_err(format!(
                "predict_proba must return a list with one matrix of shape (n_samples, \
                 n_categories) per target, got {}. OneClassifierPerTarget makes a classifier for \
                 several targets from any classifier for one",
                python_type_name(&proba)
            )));
        }
        let matrices = proba.try_iter()?.enumerate();
        matrices
            .map(|(position, matrix)| {
                let matrix = matrix?;
                let extracted =
                    extract_proba_2d(&matrix, PREDICT_PROBA_RESULT).map_err(|error| match self
                        .targets
                        .get(position)
                    {
                        Some(target) => name_target(py, target, error),
                        None => error,
                    })?;
                Ok(extracted.into_owned())
            })
            .collect()
    }
}

impl MultiTargetModel for PyMultiTargetClassifier {
    fn fit(
        &self,
        x: ArrayView2<'_, f64>,
        y: ArrayView2<'_, f32>,
        sample_weight: Option<ArrayView2<'_, f64>>,
        random_state: u32,
    ) -> Result<Self> {
        let fitted = Python::attach(|py| self.fit_copy(py, x, y, sample_weight, random_state));
        Ok(Self {
            obj: fitted?,
            targets: self.targets.clone(),
        })
    }

    fn predict_proba(&self, x: ArrayView2<'_, f64>) -> Result<Vec<Array2<f64>>> {
        if !self.is_fitted() {
            return Err(Error::NotFitted);
        }
        Python::attach(|py| self.matrices(py, x)).map_err(Error::PythonError)
    }

    fn is_fitted(&self) -> bool {
        Python::attach(|py| has_classes(self.obj.bind(py)))
    }

    fn supports_unlabeled(&self) -> bool {
        Python::attach(|py| {
            let supports = self.obj.bind(py).getattr("supports_unlabeled");
            supports.is_ok_and(|supports| supports.is_truthy().unwrap_or(false))
        })
    }
}

#[cfg(test)]
mod predict_proba_dtype_tests {
    use super::PyClassifier;
    use crate::model::Model;
    use crate::python::testing::init_python;
    use ndarray::array;
    use pyo3::prelude::*;
    use pyo3::types::PyDict;

    fn make_stub_classifier_returning_f32(py: Python<'_>) -> Py<PyAny> {
        let code = c"
import numpy as np
class StubF32:
    def __init__(self):
        self.classes_ = np.array([0, 1, 2], dtype=np.uint8)
    def fit(self, X, y):
        return self
    def predict_proba(self, X):
        return np.zeros((X.shape[0], 3), dtype=np.float32)
    def get_params(self, deep=True):
        return {}
";
        let globals = PyDict::new(py);
        py.run(code, Some(&globals), Some(&globals)).unwrap();
        py.eval(c"StubF32()", Some(&globals), Some(&globals))
            .unwrap()
            .unbind()
    }

    fn make_stub_classifier_returning_f64(py: Python<'_>) -> Py<PyAny> {
        let code = c"
import numpy as np
class StubF64:
    def __init__(self):
        self.classes_ = np.array([0, 1, 2], dtype=np.uint8)
    def fit(self, X, y):
        return self
    def predict_proba(self, X):
        return np.full((X.shape[0], 3), 0.25, dtype=np.float64)
    def get_params(self, deep=True):
        return {}
";
        let globals = PyDict::new(py);
        py.run(code, Some(&globals), Some(&globals)).unwrap();
        py.eval(c"StubF64()", Some(&globals), Some(&globals))
            .unwrap()
            .unbind()
    }

    #[test]
    fn predict_proba_accepts_f32_classifier_output() {
        init_python();
        Python::attach(|py| {
            let stub = make_stub_classifier_returning_f32(py);
            let classifier = PyClassifier::new(stub).expect("PyClassifier construction");
            let x = array![[0.0_f64, 1.0], [2.0, 3.0]];
            let result = classifier
                .predict_proba(x.view())
                .expect("f32 predict_proba should succeed");
            assert_eq!(result.shape(), &[2, 3]);
            for v in result.iter() {
                assert_eq!(*v, 0.0_f64);
            }
        });
    }

    #[test]
    fn predict_proba_accepts_f64_classifier_output() {
        init_python();
        Python::attach(|py| {
            let stub = make_stub_classifier_returning_f64(py);
            let classifier = PyClassifier::new(stub).expect("PyClassifier construction");
            let x = array![[0.0_f64, 1.0], [2.0, 3.0]];
            let result = classifier
                .predict_proba(x.view())
                .expect("f64 predict_proba should succeed");
            assert_eq!(result.shape(), &[2, 3]);
            for v in result.iter() {
                assert_eq!(*v, 0.25_f64);
            }
        });
    }
}
