use super::*;
use crate::logical::SourcePoints;

// ============================================================================
// Point (Unshifted)
// ============================================================================

//  @pyi-doc:Point:python/vassi/postural_features/expressions/temporal/__init__.pyi
/// Temporal expression for 2-D positions.
#[pyclass(from_py_object, name = "Point", extends=PyUnshiftedExpression)]
#[derive(Clone, Debug)]
pub struct Point;

#[pymethods]
impl Point {
    //  @pyi-doc:Point.__init__:python/vassi/postural_features/expressions/temporal/__init__.pyi
    /// Declare points that are read from a named source.
    #[new]
    #[pyo3(signature = (name, cardinality))]
    fn new(name: &str, cardinality: PyIntOrLayout<'_>) -> PyResult<PyClassInitializer<Self>> {
        Ok(
            PyClassInitializer::from(source_expression(name, cardinality, true, 2)?)
                .add_subclass(PyUnshiftedExpression)
                .add_subclass(Point),
        )
    }

    //  @pyi-doc:Point.select:python/vassi/postural_features/expressions/temporal/__init__.pyi
    /// Select points by position, by name or with a slice.
    #[pyo3(signature = (indices,))]
    fn select(slf: PyRef<'_, Self>, indices: PySelectIndices) -> PyResult<Py<Point>> {
        select_leaf(&slf.into_super().into_super(), indices)
    }

    //  @pyi-doc:Point.shift:python/vassi/postural_features/expressions/temporal/__init__.pyi
    /// Shift the points in time by one or more offsets.
    #[pyo3(signature = (shifts, *, cross))]
    fn shift(slf: PyRef<'_, Self>, shifts: Vec<i32>, cross: bool) -> PyResult<Py<ShiftedPoint>> {
        let expr = slf.into_super().into_super();
        let (node, layout) = make_shift(&expr.node, &expr.layout, shifts, cross)?;
        wrap_leaf(node, layout)
    }

    //  @pyi-doc:Point.to:python/vassi/postural_features/expressions/temporal/__init__.pyi
    /// Compute the displacement vectors from these points to target points.
    #[pyo3(signature = (target, *, cross))]
    fn to(
        slf: PyRef<'_, Self>,
        target: PyPointOrStaticPoint<'_>,
        cross: bool,
    ) -> PyResult<Py<Vector>> {
        let mode = BroadcastMode::from(cross);
        let node = Arc::clone(&slf.into_super().into_super().node)
            .displacement(target.into_node(), mode)
            .map_err(cardinality_err)?;
        wrap_vector(node)
    }

    //  @pyi-doc:Point.flatten:python/vassi/postural_features/expressions/temporal/__init__.pyi
    /// Return the x and y coordinates as separate scalar features.
    #[pyo3(signature = ())]
    fn flatten(slf: PyRef<'_, Self>) -> PyResult<Py<Scalar>> {
        let node = Arc::clone(&slf.into_super().into_super().node).flatten(false);
        wrap_scalar(node)
    }

    fn __repr__(_slf: PyRef<'_, Self>) -> String {
        "Point".to_string()
    }
}

impl Point {
    /// The points of a source that this expression reads. `None` if it computes
    /// them or reads them from a cache.
    pub fn source_points(slf: PyRef<'_, Self>) -> Option<SourcePoints> {
        slf.into_super().into_super().node.source_points()
    }
}

// ============================================================================
// ShiftedPoint
// ============================================================================

//  @pyi-doc:ShiftedPoint:python/vassi/postural_features/expressions/temporal/__init__.pyi
/// Temporal points with a shift in time.
#[pyclass(from_py_object, name = "ShiftedPoint", extends=PyShiftedExpression)]
#[derive(Clone, Debug)]
pub struct ShiftedPoint;

#[pymethods]
impl ShiftedPoint {
    //  @pyi-doc:ShiftedPoint.select:python/vassi/postural_features/expressions/temporal/__init__.pyi
    /// Select points by position, by name or with a slice.
    #[pyo3(signature = (indices,))]
    fn select(slf: PyRef<'_, Self>, indices: PySelectIndices) -> PyResult<Py<ShiftedPoint>> {
        select_leaf(&slf.into_super().into_super(), indices)
    }

    //  @pyi-doc:ShiftedPoint.to:python/vassi/postural_features/expressions/temporal/__init__.pyi
    /// Compute the displacement vectors from these points to target points.
    #[pyo3(signature = (target, *, cross))]
    fn to(
        slf: PyRef<'_, Self>,
        target: PyAnyPoint<'_>,
        cross: bool,
    ) -> PyResult<Py<ShiftedVector>> {
        let mode = BroadcastMode::from(cross);
        let node = Arc::clone(&slf.into_super().into_super().node)
            .displacement(target.into_node(), mode)
            .map_err(cardinality_err)?;
        wrap_shifted_vector(node)
    }

    //  @pyi-doc:ShiftedPoint.flatten:python/vassi/postural_features/expressions/temporal/__init__.pyi
    /// Return the x and y coordinates as separate scalar features.
    #[pyo3(signature = ())]
    fn flatten(slf: PyRef<'_, Self>) -> PyResult<Py<ShiftedScalar>> {
        let node = Arc::clone(&slf.into_super().into_super().node).flatten(false);
        wrap_shifted_scalar(node)
    }

    //  @pyi-doc:ShiftedPoint.shift:python/vassi/postural_features/expressions/temporal/__init__.pyi
    /// Shift the points in time by one or more further offsets.
    #[pyo3(signature = (shifts, *, cross))]
    fn shift(slf: PyRef<'_, Self>, shifts: Vec<i32>, cross: bool) -> PyResult<Py<ShiftedPoint>> {
        let expr = slf.into_super().into_super();
        let (node, layout) = make_shift(&expr.node, &expr.layout, shifts, cross)?;
        wrap_leaf(node, layout)
    }

    fn __repr__(_slf: PyRef<'_, Self>) -> String {
        "ShiftedPoint".to_string()
    }
}

// ============================================================================
// StaticPoint
// ============================================================================

//  @pyi-doc:StaticPoint:python/vassi/postural_features/expressions/static/__init__.pyi
/// Static expression for 2-D positions.
#[pyclass(from_py_object, name = "StaticPoint", extends=PyStaticExpression)]
#[derive(Clone, Debug)]
pub struct StaticPoint;

#[pymethods]
impl StaticPoint {
    //  @pyi-doc:StaticPoint.__init__:python/vassi/postural_features/expressions/static/__init__.pyi
    /// Declare points that are read from a named source.
    #[new]
    #[pyo3(signature = (name, cardinality))]
    fn new(name: &str, cardinality: PyIntOrLayout<'_>) -> PyResult<PyClassInitializer<Self>> {
        Ok(
            PyClassInitializer::from(source_expression(name, cardinality, false, 2)?)
                .add_subclass(PyStaticExpression)
                .add_subclass(StaticPoint),
        )
    }

    //  @pyi-doc:StaticPoint.select:python/vassi/postural_features/expressions/static/__init__.pyi
    /// Select points by position, by name or with a slice.
    #[pyo3(signature = (indices,))]
    fn select(slf: PyRef<'_, Self>, indices: PySelectIndices) -> PyResult<Py<StaticPoint>> {
        select_leaf(&slf.into_super().into_super(), indices)
    }

    //  @pyi-doc:StaticPoint.to:python/vassi/postural_features/expressions/static/__init__.pyi
    /// Compute the displacement vectors from these points to target points.
    #[pyo3(signature = (target, *, cross))]
    fn to(
        slf: PyRef<'_, Self>,
        target: PyStaticPointOrPoint<'_>,
        cross: bool,
    ) -> PyResult<Py<PyAny>> {
        let mode = BroadcastMode::from(cross);
        let is_temporal = target.is_temporal();
        let node = LogicalNode::displacement(
            Arc::clone(&slf.into_super().into_super().node),
            target.into_node(),
            mode,
        )
        .map_err(cardinality_err)?;
        if is_temporal {
            Ok(wrap_vector(Arc::new(node))?.into_any())
        } else {
            Ok(wrap_static_vector(Arc::new(node))?.into_any())
        }
    }

    //  @pyi-doc:StaticPoint.flatten:python/vassi/postural_features/expressions/static/__init__.pyi
    /// Return the x and y coordinates as separate scalar features.
    #[pyo3(signature = ())]
    fn flatten(slf: PyRef<'_, Self>) -> PyResult<Py<StaticScalar>> {
        let node = Arc::clone(&slf.into_super().into_super().node).flatten(false);
        wrap_static_scalar(node)
    }

    fn __repr__(_slf: PyRef<'_, Self>) -> String {
        "StaticPoint".to_string()
    }
}
