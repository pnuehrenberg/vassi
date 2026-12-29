use std::sync::Arc;

use columnar_store::python::convert::contiguous_vec;
use ndarray::Ix1;
use numpy::{PyArray1, PyArray2, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;

use py_backed_ndarray::{read_array, rust_backed_numpy_array};

use crate::model::compute_balanced_weights;
use crate::multi_target::label_weights::compute_balanced_label_weights;
use crate::scoring::f1_score;

use super::conversions::{
    at_least_one, extract_category_codes, extract_target_codes, with_labels_hint,
};
use super::errors::name_part;

//  @pyi-doc:compute_balanced_weights:python/vassi/containers/scoring/__init__.pyi
/// Compute sample weights that give each category the same total weight.
#[pyfunction]
#[pyo3(name = "compute_balanced_weights", signature = (y, *, n_categories))]
pub fn py_compute_balanced_weights<'py>(
    py: Python<'py>,
    y: &Bound<'py, PyAny>,
    n_categories: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let in_argument = |error| name_part(py, "argument 'n_categories'", error);
    if n_categories.len().is_ok() {
        let counts: Vec<i64> = n_categories.extract().map_err(in_argument)?;
        return Ok(balanced_label_weights(y, &counts)?.into_any());
    }
    let n_categories = n_categories.extract().map_err(in_argument)?;
    let n_categories = at_least_one("n_categories", n_categories)?;
    let codes = extract_category_codes(y, "y").map_err(|error| {
        let is_matrix = y
            .cast::<PyUntypedArray>()
            .is_ok_and(|array| array.ndim() == 2);
        if !is_matrix {
            return error;
        }
        PyTypeError::new_err(format!(
            "{}. For the labels of several targets, n_categories must be a list with the number \
             of categories of each column",
            error.value(py)
        ))
    })?;
    if codes.is_empty() {
        return Err(PyValueError::new_err("y must not be empty"));
    }

    let weights = compute_balanced_weights(&codes, n_categories).map_err(PyErr::from)?;
    let len = weights.len();
    let arc: Arc<Vec<f64>> = Arc::new(weights);
    let ptr = arc.as_ptr();
    // SAFETY: ptr points into arc's Vec, shape and strides are valid for a 1-D
    // contiguous array. The Arc prevents deallocation while the numpy array exists.
    let arr = unsafe { rust_backed_numpy_array(py, arc, ptr, Ix1(len), Ix1(1))? };
    Ok(arr.into_any())
}

/// The weights for a label matrix. `counts` has the number of categories of each
/// column.
fn balanced_label_weights<'py>(
    y: &Bound<'py, PyAny>,
    counts: &[i64],
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let counts = counts.iter().enumerate();
    let counts: Vec<usize> = counts
        .map(|(column, &count)| at_least_one(&format!("n_categories[{column}]"), count))
        .collect::<PyResult<_>>()?;
    let labels = extract_target_codes(y, "y")?.into_labels();
    if labels.is_empty() {
        return Err(PyValueError::new_err("y must not be empty"));
    }
    let weights = compute_balanced_label_weights(labels.view(), &counts)?;
    Ok(PyArray2::from_owned_array(y.py(), weights))
}

/// The codes of an argument that takes a uint8 array of any memory layout.
fn uint8_codes(codes: &Bound<'_, PyAny>, parameter: &str) -> PyResult<Vec<u8>> {
    let array =
        read_array::<u8, Ix1>(codes, parameter).map_err(|error| with_labels_hint(error, codes))?;
    contiguous_vec(&array)
}

//  @pyi-doc:f1_score:python/vassi/containers/scoring/__init__.pyi
/// Compute the F1 score of each category from true and predicted codes.
#[pyfunction]
#[pyo3(name = "f1_score")]
#[pyo3(signature = (y_true, y_pred, n_categories, *, zero_division=0.0))]
pub fn py_f1_score<'py>(
    py: Python<'py>,
    y_true: &Bound<'py, PyAny>,
    y_pred: &Bound<'py, PyAny>,
    n_categories: i64,
    zero_division: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let n_categories = at_least_one("n_categories", n_categories)?;
    let y_true = uint8_codes(y_true, "y_true")?;
    let y_pred = uint8_codes(y_pred, "y_pred")?;

    if y_true.len() != y_pred.len() {
        return Err(PyValueError::new_err(format!(
            "length mismatch: y_true has {} elements, y_pred has {}",
            y_true.len(),
            y_pred.len()
        )));
    }
    if y_true.is_empty() {
        return Err(PyValueError::new_err("y_true and y_pred must not be empty"));
    }

    let scores = f1_score(&y_true, &y_pred, n_categories, zero_division).map_err(PyErr::from)?;
    let len = scores.len();
    let arc: Arc<Vec<f64>> = Arc::new(scores);
    let ptr = arc.as_ptr();
    // SAFETY: ptr points into arc's Vec, shape and strides are valid for a 1-D
    // contiguous array. The Arc prevents deallocation while the numpy array exists.
    let arr = unsafe { rust_backed_numpy_array(py, arc, ptr, Ix1(len), Ix1(1))? };
    Ok(arr)
}

//  @pyi-doc:extract_observations:python/vassi/containers/__init__.pyi
/// Convert a categorical trajectory column to a table of intervals.
#[pyfunction]
#[pyo3(name = "extract_observations", signature = (container, *, column, exclude=super::conversions::CategoryNames::default()))]
pub(crate) fn py_extract_observations(
    py: Python<'_>,
    container: &Bound<'_, PyAny>,
    column: &str,
    exclude: super::conversions::CategoryNames,
) -> PyResult<Py<PyAny>> {
    use super::dataset::{InnerDataset, PyDataset};
    use super::dyad::PyDyad;
    use super::group::{InnerGroup, PyGroup};
    use super::individual::PyIndividual;
    use super::inner_dyad::InnerDyad;
    use super::inner_individual::InnerIndividual;

    if let Ok(d) = container.extract::<PyRef<'_, PyDataset>>() {
        let obs = dataset_dispatch_all!(&d.inner, ds =>
            crate::observations::extract_observations(ds, column, &exclude)
                .map_err(PyErr::from)
        )?;
        return super::conversions::interval_table_to_python(py, obs.into_table());
    }

    if let Ok(g) = container.extract::<PyRef<'_, PyGroup>>() {
        let obs = group_dispatch_all!(g.inner.as_ref(), g =>
            crate::observations::extract_observations(g, column, &exclude)
                .map_err(PyErr::from)
        )?;
        return super::conversions::interval_table_to_python(py, obs.into_table());
    }

    if let Ok(i) = container.extract::<PyRef<'_, PyIndividual>>() {
        let obs = individual_dispatch_all!(i.inner.as_ref(), ind =>
            crate::observations::extract_observations(ind, column, &exclude)
                .map_err(PyErr::from)
        )?;
        return super::conversions::interval_table_to_python(py, obs.into_table());
    }

    if let Ok(d) = container.extract::<PyRef<'_, PyDyad>>() {
        let obs = dyad_dispatch_all!(d.inner.as_ref(), dy =>
            crate::observations::extract_observations(dy, column, &exclude)
                .map_err(PyErr::from)
        )?;
        return super::conversions::interval_table_to_python(py, obs.into_table());
    }

    Err(PyTypeError::new_err(
        "container must be an Individual, Dyad, Group, or Dataset instance",
    ))
}
