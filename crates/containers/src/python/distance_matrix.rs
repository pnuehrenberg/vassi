//! Python wrapper for `DistanceMatrix`.

use std::sync::Arc;

use columnar_store::{ColumnKey, DiscreteDType};
use postural_features::python::Point;
use py_backed_ndarray::python_type_name;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyString};

use crate::error::{Error, Result};
use crate::group_metrics::{
    DistanceMatrix, KeypointSource, nearest_neighbors, neighbor_rank_matrix,
};

use super::conversions;

/// Read the `keypoint_key` and `keypoint_key_other` of a call.
pub(super) fn keypoint_sources(
    keypoint_key: &Bound<'_, PyAny>,
    keypoint_key_other: Option<&Bound<'_, PyAny>>,
) -> PyResult<(KeypointSource, Option<KeypointSource>)> {
    let keypoints = keypoint_source("keypoint_key", keypoint_key)?;
    let keypoints_other = keypoint_key_other
        .map(|value| keypoint_source("keypoint_key_other", value))
        .transpose()?;
    Ok((keypoints, keypoints_other))
}

fn keypoint_source(argument: &str, value: &Bound<'_, PyAny>) -> PyResult<KeypointSource> {
    if let Ok(column) = value.cast::<PyString>() {
        return Ok(ColumnKey::new(column.to_cow()?.as_ref()).into());
    }
    let point = value.cast::<Point>().map_err(|_| {
        PyTypeError::new_err(format!(
            "{argument} must be a str or a Point, got {}",
            python_type_name(value)
        ))
    })?;
    let points = Point::source_points(point.borrow()).ok_or_else(|| {
        PyValueError::new_err(format!(
            "{argument} must be a Point of a trajectory column or a select() from one, \
             without define(), cache(), absolute(), fill_non_finite(), finalize_shift() or \
             cached_point()"
        ))
    })?;
    Ok(points.try_into()?)
}

//  @pyi-doc:DistanceMatrix:python/vassi/containers/sampling/__init__.pyi
/// Distances between the individuals of a group.
#[pyclass(name = "DistanceMatrix", module = "vassi.containers.sampling", frozen)]
pub struct PyDistanceMatrix {
    inner: Arc<DistanceMatrix>,
    /// The type of the ids in `individuals`.
    actor_dtype: DiscreteDType,
}

impl PyDistanceMatrix {
    /// The matrix of a container whose individuals have ids of this type.
    pub(super) fn new(inner: Arc<DistanceMatrix>, actor_dtype: DiscreteDType) -> Self {
        Self { inner, actor_dtype }
    }

    /// The matrix, for a container whose individuals have ids of this type. Fails if
    /// the matrix has ids of another type.
    pub(super) fn for_individuals(
        &self,
        actor_dtype: &DiscreteDType,
    ) -> Result<Arc<DistanceMatrix>> {
        if self.actor_dtype != *actor_dtype {
            return Err(Error::DistanceIdsMismatch {
                expected: actor_dtype.clone(),
                got: self.actor_dtype.clone(),
            });
        }
        Ok(Arc::clone(&self.inner))
    }
}

#[cfg(test)]
impl PyDistanceMatrix {
    /// The address of the matrix, for tests of whether two objects share it.
    pub(crate) fn arc_id(&self) -> usize {
        Arc::as_ptr(&self.inner) as usize
    }
}

#[pymethods]
impl PyDistanceMatrix {
    //  @pyi-doc:DistanceMatrix.matrix:python/vassi/containers/sampling/__init__.pyi
    /// Distances in an array of shape ``(T, N, N)``.
    #[getter]
    fn matrix<'py>(&self, py: Python<'py>) -> PyResult<Py<pyo3::PyAny>> {
        let arr = numpy::PyArray::from_array(py, &self.inner.matrix);
        Ok(arr.into_any().unbind())
    }

    //  @pyi-doc:DistanceMatrix.nearest:python/vassi/containers/sampling/__init__.pyi
    /// Return the ``k`` nearest neighbors of each actor and their distances.
    #[allow(clippy::type_complexity)]
    fn nearest<'py>(
        &self,
        py: Python<'py>,
        k: i64,
    ) -> PyResult<(
        Bound<'py, numpy::PyArray3<f64>>,
        Bound<'py, numpy::PyArray3<i32>>,
    )> {
        let k = conversions::non_negative("k", k)?;
        let (distances, partner_indices) = nearest_neighbors(&self.inner, k);
        Ok((
            numpy::PyArray3::from_owned_array(py, distances),
            numpy::PyArray3::from_owned_array(py, partner_indices),
        ))
    }

    //  @pyi-doc:DistanceMatrix.rank:python/vassi/containers/sampling/__init__.pyi
    /// Return the neighbor rank of every pair at every timestamp.
    fn rank<'py>(&self, py: Python<'py>) -> Bound<'py, numpy::PyArray3<i32>> {
        numpy::PyArray3::from_owned_array(py, neighbor_rank_matrix(&self.inner))
    }

    //  @pyi-doc:DistanceMatrix.start:python/vassi/containers/sampling/__init__.pyi
    /// First timestamp that the matrix covers.
    #[getter]
    fn start(&self) -> i64 {
        self.inner.start
    }

    //  @pyi-doc:DistanceMatrix.stop:python/vassi/containers/sampling/__init__.pyi
    /// Last timestamp that the matrix covers.
    #[getter]
    fn stop(&self) -> i64 {
        self.inner.stop
    }

    //  @pyi-doc:DistanceMatrix.individuals:python/vassi/containers/sampling/__init__.pyi
    /// Mapping from the id of each individual to its index in the matrix.
    #[getter]
    fn individuals<'py>(&self, py: Python<'py>) -> PyResult<Py<PyDict>> {
        let dict = PyDict::new(py);
        for (id, &idx) in &self.inner.individuals {
            let py_key = conversions::id_to_python(py, id, &self.actor_dtype)?;
            dict.set_item(py_key, idx)?;
        }
        Ok(dict.unbind())
    }

    fn __repr__(&self) -> String {
        let shape = self.inner.matrix.shape();
        format!(
            "DistanceMatrix(T={}, N={}, start={}, stop={})",
            shape[0], shape[1], self.inner.start, self.inner.stop
        )
    }
}
