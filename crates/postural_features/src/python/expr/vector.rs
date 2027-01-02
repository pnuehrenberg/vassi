use super::*;

// ============================================================================
// Vector (Unshifted)
// ============================================================================

//  @pyi-doc:Vector:python/vassi/postural_features/expressions/temporal/__init__.pyi
/// Temporal expression for 2-D displacement vectors.
#[pyclass(from_py_object, name = "Vector", extends=PyUnshiftedExpression)]
#[derive(Clone, Debug)]
pub struct Vector;

#[pymethods]
impl Vector {
    //  @pyi-doc:Vector.__init__:python/vassi/postural_features/expressions/temporal/__init__.pyi
    /// Declare vectors that are read from a named source.
    #[new]
    #[pyo3(signature = (name, cardinality))]
    fn new(name: &str, cardinality: PyIntOrLayout<'_>) -> PyResult<PyClassInitializer<Self>> {
        Ok(
            PyClassInitializer::from(source_expression(name, cardinality, true, 2)?)
                .add_subclass(PyUnshiftedExpression)
                .add_subclass(Vector),
        )
    }

    //  @pyi-doc:Vector.select:python/vassi/postural_features/expressions/temporal/__init__.pyi
    /// Select vectors by position, by name or with a slice.
    #[pyo3(signature = (indices,))]
    fn select(slf: PyRef<'_, Self>, indices: PySelectIndices) -> PyResult<Py<Vector>> {
        select_leaf(&slf.into_super().into_super(), indices)
    }

    //  @pyi-doc:Vector.magnitude:python/vassi/postural_features/expressions/temporal/__init__.pyi
    /// Compute the Euclidean length of each vector.
    #[pyo3(signature = ())]
    fn magnitude(slf: PyRef<'_, Self>) -> PyResult<Py<Scalar>> {
        let node = Arc::clone(&slf.into_super().into_super().node).magnitude();
        wrap_scalar(node)
    }

    //  @pyi-doc:Vector.angle:python/vassi/postural_features/expressions/temporal/__init__.pyi
    /// Compute the signed angle from this vector to another.
    #[pyo3(signature = (other, *, cross))]
    fn angle(
        slf: PyRef<'_, Self>,
        other: PyVectorOrStaticVector<'_>,
        cross: bool,
    ) -> PyResult<Py<Scalar>> {
        let mode = BroadcastMode::from(cross);
        let node = Arc::clone(&slf.into_super().into_super().node)
            .angle(other.into_node(), mode)
            .map_err(cardinality_err)?;
        wrap_scalar(node)
    }

    //  @pyi-doc:Vector.alignment:python/vassi/postural_features/expressions/temporal/__init__.pyi
    /// Compute the cosine similarity of this vector and another.
    #[pyo3(signature = (other, *, cross))]
    fn alignment(
        slf: PyRef<'_, Self>,
        other: PyVectorOrStaticVector<'_>,
        cross: bool,
    ) -> PyResult<Py<Scalar>> {
        let mode = BroadcastMode::from(cross);
        let node = Arc::clone(&slf.into_super().into_super().node)
            .alignment(other.into_node(), mode)
            .map_err(cardinality_err)?;
        wrap_scalar(node)
    }

    //  @pyi-doc:Vector.project:python/vassi/postural_features/expressions/temporal/__init__.pyi
    /// Project this vector onto another vector.
    #[pyo3(signature = (onto, *, cross))]
    fn project(
        slf: PyRef<'_, Self>,
        onto: PyVectorOrStaticVector<'_>,
        cross: bool,
    ) -> PyResult<Py<Vector>> {
        let mode = BroadcastMode::from(cross);
        let node = Arc::clone(&slf.into_super().into_super().node)
            .project(onto.into_node(), mode)
            .map_err(cardinality_err)?;
        wrap_vector(node)
    }

    //  @pyi-doc:Vector.project_scalar:python/vassi/postural_features/expressions/temporal/__init__.pyi
    /// Compute the projection coefficient of this vector onto another.
    #[pyo3(signature = (onto, *, cross))]
    fn project_scalar(
        slf: PyRef<'_, Self>,
        onto: PyVectorOrStaticVector<'_>,
        cross: bool,
    ) -> PyResult<Py<Scalar>> {
        let mode = BroadcastMode::from(cross);
        let node = Arc::clone(&slf.into_super().into_super().node)
            .project_scalar(onto.into_node(), mode)
            .map_err(cardinality_err)?;
        wrap_scalar(node)
    }

    //  @pyi-doc:Vector.project_components:python/vassi/postural_features/expressions/temporal/__init__.pyi
    /// Compute the signed lengths of this vector along and across another.
    #[pyo3(signature = (onto, *, cross))]
    fn project_components(
        slf: PyRef<'_, Self>,
        onto: PyVectorOrStaticVector<'_>,
        cross: bool,
    ) -> PyResult<Py<Vector>> {
        let mode = BroadcastMode::from(cross);
        let node = Arc::clone(&slf.into_super().into_super().node)
            .project_components(onto.into_node(), mode)
            .map_err(cardinality_err)?;
        wrap_vector(node)
    }

    //  @pyi-doc:Vector.reject:python/vassi/postural_features/expressions/temporal/__init__.pyi
    /// Compute the part of this vector that is perpendicular to another.
    #[pyo3(signature = (onto, *, cross))]
    fn reject(
        slf: PyRef<'_, Self>,
        onto: PyVectorOrStaticVector<'_>,
        cross: bool,
    ) -> PyResult<Py<Vector>> {
        let mode = BroadcastMode::from(cross);
        let node = Arc::clone(&slf.into_super().into_super().node)
            .reject(onto.into_node(), mode)
            .map_err(cardinality_err)?;
        wrap_vector(node)
    }

    //  @pyi-doc:Vector.add:python/vassi/postural_features/expressions/temporal/__init__.pyi
    /// Add another vector.
    #[pyo3(signature = (other, *, cross))]
    fn add(
        slf: PyRef<'_, Self>,
        other: PyVectorOrStaticVector<'_>,
        cross: bool,
    ) -> PyResult<Py<Vector>> {
        let mode = BroadcastMode::from(cross);
        let node = Arc::clone(&slf.into_super().into_super().node)
            .binary_op(OpType::Add, other.into_node(), mode)
            .map_err(cardinality_err)?;
        wrap_vector(node)
    }

    //  @pyi-doc:Vector.subtract:python/vassi/postural_features/expressions/temporal/__init__.pyi
    /// Subtract another vector.
    #[pyo3(signature = (other, *, cross))]
    fn subtract(
        slf: PyRef<'_, Self>,
        other: PyVectorOrStaticVector<'_>,
        cross: bool,
    ) -> PyResult<Py<Vector>> {
        let mode = BroadcastMode::from(cross);
        let node = Arc::clone(&slf.into_super().into_super().node)
            .binary_op(OpType::Sub, other.into_node(), mode)
            .map_err(cardinality_err)?;
        wrap_vector(node)
    }

    //  @pyi-doc:Vector.multiply:python/vassi/postural_features/expressions/temporal/__init__.pyi
    /// Multiply each vector by a scalar.
    #[pyo3(signature = (scalar, *, cross = None))]
    fn multiply(
        slf: PyRef<'_, Self>,
        scalar: PyScalarOrStaticScalarOrFloat<'_>,
        cross: Option<bool>,
    ) -> PyResult<Py<Vector>> {
        let is_float = scalar.is_float();
        let mode = Python::attach(|py| resolve_cross_mode(is_float, cross, py))?;
        let expr = slf.into_super().into_super();
        let node = Arc::clone(&expr.node)
            .binary_op(OpType::Mul, scalar.into_node(), mode)
            .map_err(cardinality_err)?;
        wrap_leaf(node, layout_past_constant(&expr, is_float))
    }

    //  @pyi-doc:Vector.divide:python/vassi/postural_features/expressions/temporal/__init__.pyi
    /// Divide each vector by a scalar.
    #[pyo3(signature = (scalar, *, cross = None))]
    fn divide(
        slf: PyRef<'_, Self>,
        scalar: PyScalarOrStaticScalarOrFloat<'_>,
        cross: Option<bool>,
    ) -> PyResult<Py<Vector>> {
        let is_float = scalar.is_float();
        let mode = Python::attach(|py| resolve_cross_mode(is_float, cross, py))?;
        let expr = slf.into_super().into_super();
        let node = Arc::clone(&expr.node)
            .binary_op(OpType::Div, scalar.into_node(), mode)
            .map_err(cardinality_err)?;
        wrap_leaf(node, layout_past_constant(&expr, is_float))
    }

    //  @pyi-doc:Vector.shift:python/vassi/postural_features/expressions/temporal/__init__.pyi
    /// Shift the vectors in time by one or more offsets.
    #[pyo3(signature = (shifts, *, cross))]
    fn shift(slf: PyRef<'_, Self>, shifts: Vec<i32>, cross: bool) -> PyResult<Py<ShiftedVector>> {
        let expr = slf.into_super().into_super();
        let (node, layout) = make_shift(&expr.node, &expr.layout, shifts, cross)?;
        wrap_leaf(node, layout)
    }

    //  @pyi-doc:Vector.flatten:python/vassi/postural_features/expressions/temporal/__init__.pyi
    /// Return the dx and dy components as separate scalar features.
    #[pyo3(signature = ())]
    fn flatten(slf: PyRef<'_, Self>) -> PyResult<Py<Scalar>> {
        let node = Arc::clone(&slf.into_super().into_super().node).flatten(true);
        wrap_scalar(node)
    }

    fn __repr__(_slf: PyRef<'_, Self>) -> String {
        "Vector".to_string()
    }
}

// ============================================================================
// ShiftedVector
// ============================================================================

//  @pyi-doc:ShiftedVector:python/vassi/postural_features/expressions/temporal/__init__.pyi
/// Temporal vectors with a shift in time.
#[pyclass(from_py_object, name = "ShiftedVector", extends=PyShiftedExpression)]
#[derive(Clone, Debug)]
pub struct ShiftedVector;

#[pymethods]
impl ShiftedVector {
    //  @pyi-doc:ShiftedVector.select:python/vassi/postural_features/expressions/temporal/__init__.pyi
    /// Select vectors by position, by name or with a slice.
    #[pyo3(signature = (indices,))]
    fn select(slf: PyRef<'_, Self>, indices: PySelectIndices) -> PyResult<Py<ShiftedVector>> {
        select_leaf(&slf.into_super().into_super(), indices)
    }

    //  @pyi-doc:ShiftedVector.magnitude:python/vassi/postural_features/expressions/temporal/__init__.pyi
    /// Compute the Euclidean length of each vector.
    #[pyo3(signature = ())]
    fn magnitude(slf: PyRef<'_, Self>) -> PyResult<Py<ShiftedScalar>> {
        let node = LogicalNode::magnitude(Arc::clone(&slf.into_super().into_super().node));
        Python::attach(|py| {
            let init = PyClassInitializer::from(PyExpression {
                node: Arc::new(node),
                layout: None,
            })
            .add_subclass(PyShiftedExpression)
            .add_subclass(ShiftedScalar);
            Py::new(py, init)
        })
    }

    //  @pyi-doc:ShiftedVector.angle:python/vassi/postural_features/expressions/temporal/__init__.pyi
    /// Compute the signed angle from this vector to another.
    #[pyo3(signature = (other, *, cross))]
    fn angle(
        slf: PyRef<'_, Self>,
        other: PyAnyVector<'_>,
        cross: bool,
    ) -> PyResult<Py<ShiftedScalar>> {
        let mode = BroadcastMode::from(cross);
        let node = Arc::clone(&slf.into_super().into_super().node)
            .angle(other.into_node(), mode)
            .map_err(cardinality_err)?;
        wrap_shifted_scalar(node)
    }

    //  @pyi-doc:ShiftedVector.alignment:python/vassi/postural_features/expressions/temporal/__init__.pyi
    /// Compute the cosine similarity of this vector and another.
    #[pyo3(signature = (other, *, cross))]
    fn alignment(
        slf: PyRef<'_, Self>,
        other: PyAnyVector<'_>,
        cross: bool,
    ) -> PyResult<Py<ShiftedScalar>> {
        let mode = BroadcastMode::from(cross);
        let node = Arc::clone(&slf.into_super().into_super().node)
            .alignment(other.into_node(), mode)
            .map_err(cardinality_err)?;
        wrap_shifted_scalar(node)
    }

    //  @pyi-doc:ShiftedVector.project:python/vassi/postural_features/expressions/temporal/__init__.pyi
    /// Project this vector onto another vector.
    #[pyo3(signature = (onto, *, cross))]
    fn project(
        slf: PyRef<'_, Self>,
        onto: PyAnyVector<'_>,
        cross: bool,
    ) -> PyResult<Py<ShiftedVector>> {
        let mode = BroadcastMode::from(cross);
        let node = Arc::clone(&slf.into_super().into_super().node)
            .project(onto.into_node(), mode)
            .map_err(cardinality_err)?;
        wrap_shifted_vector(node)
    }

    //  @pyi-doc:ShiftedVector.project_scalar:python/vassi/postural_features/expressions/temporal/__init__.pyi
    /// Compute the projection coefficient of this vector onto another.
    #[pyo3(signature = (onto, *, cross))]
    fn project_scalar(
        slf: PyRef<'_, Self>,
        onto: PyAnyVector<'_>,
        cross: bool,
    ) -> PyResult<Py<ShiftedScalar>> {
        let mode = BroadcastMode::from(cross);
        let node = Arc::clone(&slf.into_super().into_super().node)
            .project_scalar(onto.into_node(), mode)
            .map_err(cardinality_err)?;
        wrap_shifted_scalar(node)
    }

    //  @pyi-doc:ShiftedVector.project_components:python/vassi/postural_features/expressions/temporal/__init__.pyi
    /// Compute the signed lengths of this vector along and across another.
    #[pyo3(signature = (onto, *, cross))]
    fn project_components(
        slf: PyRef<'_, Self>,
        onto: PyAnyVector<'_>,
        cross: bool,
    ) -> PyResult<Py<ShiftedVector>> {
        let mode = BroadcastMode::from(cross);
        let node = Arc::clone(&slf.into_super().into_super().node)
            .project_components(onto.into_node(), mode)
            .map_err(cardinality_err)?;
        wrap_shifted_vector(node)
    }

    //  @pyi-doc:ShiftedVector.reject:python/vassi/postural_features/expressions/temporal/__init__.pyi
    /// Compute the part of this vector that is perpendicular to another.
    #[pyo3(signature = (onto, *, cross))]
    fn reject(
        slf: PyRef<'_, Self>,
        onto: PyAnyVector<'_>,
        cross: bool,
    ) -> PyResult<Py<ShiftedVector>> {
        let mode = BroadcastMode::from(cross);
        let node = Arc::clone(&slf.into_super().into_super().node)
            .reject(onto.into_node(), mode)
            .map_err(cardinality_err)?;
        wrap_shifted_vector(node)
    }

    //  @pyi-doc:ShiftedVector.add:python/vassi/postural_features/expressions/temporal/__init__.pyi
    /// Add another vector.
    #[pyo3(signature = (other, *, cross))]
    fn add(
        slf: PyRef<'_, Self>,
        other: PyAnyVector<'_>,
        cross: bool,
    ) -> PyResult<Py<ShiftedVector>> {
        let mode = BroadcastMode::from(cross);
        let node = LogicalNode::binary_op(
            OpType::Add,
            Arc::clone(&slf.into_super().into_super().node),
            other.into_node(),
            mode,
        )
        .map_err(cardinality_err)?;
        wrap_shifted_vector(Arc::new(node))
    }

    //  @pyi-doc:ShiftedVector.subtract:python/vassi/postural_features/expressions/temporal/__init__.pyi
    /// Subtract another vector.
    #[pyo3(signature = (other, *, cross))]
    fn subtract(
        slf: PyRef<'_, Self>,
        other: PyAnyVector<'_>,
        cross: bool,
    ) -> PyResult<Py<ShiftedVector>> {
        let mode = BroadcastMode::from(cross);
        let node = LogicalNode::binary_op(
            OpType::Sub,
            Arc::clone(&slf.into_super().into_super().node),
            other.into_node(),
            mode,
        )
        .map_err(cardinality_err)?;
        wrap_shifted_vector(Arc::new(node))
    }

    //  @pyi-doc:ShiftedVector.multiply:python/vassi/postural_features/expressions/temporal/__init__.pyi
    /// Multiply each vector by a scalar.
    #[pyo3(signature = (scalar, *, cross = None))]
    fn multiply(
        slf: PyRef<'_, Self>,
        scalar: PyAnyScalarOrFloat<'_>,
        cross: Option<bool>,
    ) -> PyResult<Py<ShiftedVector>> {
        let is_float = scalar.is_float();
        let mode = Python::attach(|py| resolve_cross_mode(is_float, cross, py))?;
        let expr = slf.into_super().into_super();
        let node = LogicalNode::binary_op(
            OpType::Mul,
            Arc::clone(&expr.node),
            scalar.into_node(),
            mode,
        )
        .map_err(cardinality_err)?;
        wrap_leaf(Arc::new(node), layout_past_constant(&expr, is_float))
    }

    //  @pyi-doc:ShiftedVector.divide:python/vassi/postural_features/expressions/temporal/__init__.pyi
    /// Divide each vector by a scalar.
    #[pyo3(signature = (scalar, *, cross = None))]
    fn divide(
        slf: PyRef<'_, Self>,
        scalar: PyAnyScalarOrFloat<'_>,
        cross: Option<bool>,
    ) -> PyResult<Py<ShiftedVector>> {
        let is_float = scalar.is_float();
        let mode = Python::attach(|py| resolve_cross_mode(is_float, cross, py))?;
        let expr = slf.into_super().into_super();
        let node = LogicalNode::binary_op(
            OpType::Div,
            Arc::clone(&expr.node),
            scalar.into_node(),
            mode,
        )
        .map_err(cardinality_err)?;
        wrap_leaf(Arc::new(node), layout_past_constant(&expr, is_float))
    }

    //  @pyi-doc:ShiftedVector.shift:python/vassi/postural_features/expressions/temporal/__init__.pyi
    /// Shift the vectors in time by one or more further offsets.
    #[pyo3(signature = (shifts, *, cross))]
    fn shift(slf: PyRef<'_, Self>, shifts: Vec<i32>, cross: bool) -> PyResult<Py<ShiftedVector>> {
        let expr = slf.into_super().into_super();
        let (node, layout) = make_shift(&expr.node, &expr.layout, shifts, cross)?;
        wrap_leaf(node, layout)
    }

    //  @pyi-doc:ShiftedVector.divide_dt:python/vassi/postural_features/expressions/temporal/__init__.pyi
    /// Divide each feature by the time between the values that it reads.
    #[pyo3(signature = ())]
    fn divide_dt(slf: PyRef<'_, Self>) -> PyResult<Py<ShiftedVector>> {
        // The entries keep their positions.
        let expr = slf.into_super().into_super();
        let node = Arc::new(make_divide_dt(Arc::clone(&expr.node)));
        wrap_leaf(node, expr.layout.clone())
    }

    //  @pyi-doc:ShiftedVector.flatten:python/vassi/postural_features/expressions/temporal/__init__.pyi
    /// Return the dx and dy components as separate scalar features.
    #[pyo3(signature = ())]
    fn flatten(slf: PyRef<'_, Self>) -> PyResult<Py<ShiftedScalar>> {
        let node = Arc::clone(&slf.into_super().into_super().node).flatten(true);
        wrap_shifted_scalar(node)
    }

    fn __repr__(_slf: PyRef<'_, Self>) -> String {
        "ShiftedVector".to_string()
    }
}

// ============================================================================
// StaticVector
// ============================================================================

//  @pyi-doc:StaticVector:python/vassi/postural_features/expressions/static/__init__.pyi
/// Static expression for 2-D displacement vectors.
#[pyclass(from_py_object, name = "StaticVector", extends=PyStaticExpression)]
#[derive(Clone, Debug)]
pub struct StaticVector;

#[pymethods]
impl StaticVector {
    //  @pyi-doc:StaticVector.__init__:python/vassi/postural_features/expressions/static/__init__.pyi
    /// Declare vectors that are read from a named source.
    #[new]
    #[pyo3(signature = (name, cardinality))]
    fn new(name: &str, cardinality: PyIntOrLayout<'_>) -> PyResult<PyClassInitializer<Self>> {
        Ok(
            PyClassInitializer::from(source_expression(name, cardinality, false, 2)?)
                .add_subclass(PyStaticExpression)
                .add_subclass(StaticVector),
        )
    }

    //  @pyi-doc:StaticVector.select:python/vassi/postural_features/expressions/static/__init__.pyi
    /// Select vectors by position, by name or with a slice.
    #[pyo3(signature = (indices,))]
    fn select(slf: PyRef<'_, Self>, indices: PySelectIndices) -> PyResult<Py<StaticVector>> {
        select_leaf(&slf.into_super().into_super(), indices)
    }

    //  @pyi-doc:StaticVector.magnitude:python/vassi/postural_features/expressions/static/__init__.pyi
    /// Compute the Euclidean length of each vector.
    #[pyo3(signature = ())]
    fn magnitude(slf: PyRef<'_, Self>) -> PyResult<Py<StaticScalar>> {
        let node = LogicalNode::magnitude(Arc::clone(&slf.into_super().into_super().node));
        wrap_static_scalar(Arc::new(node))
    }

    //  @pyi-doc:StaticVector.angle:python/vassi/postural_features/expressions/static/__init__.pyi
    /// Compute the signed angle from this vector to another.
    #[pyo3(signature = (other, *, cross))]
    fn angle(
        slf: PyRef<'_, Self>,
        other: PyStaticVectorOrAny<'_>,
        cross: bool,
    ) -> PyResult<Py<PyAny>> {
        let mode = BroadcastMode::from(cross);
        let is_static = other.is_static();
        let is_shifted = other.is_shifted();
        let node = LogicalNode::angle(
            Arc::clone(&slf.into_super().into_super().node),
            other.into_node(),
            mode,
        )
        .map_err(cardinality_err)?;
        wrap_dynamic_scalar(Arc::new(node), is_shifted, is_static, None)
    }

    //  @pyi-doc:StaticVector.alignment:python/vassi/postural_features/expressions/static/__init__.pyi
    /// Compute the cosine similarity of this vector and another.
    #[pyo3(signature = (other, *, cross))]
    fn alignment(
        slf: PyRef<'_, Self>,
        other: PyStaticVectorOrAny<'_>,
        cross: bool,
    ) -> PyResult<Py<PyAny>> {
        let mode = BroadcastMode::from(cross);
        let is_static = other.is_static();
        let is_shifted = other.is_shifted();
        let node = LogicalNode::alignment(
            Arc::clone(&slf.into_super().into_super().node),
            other.into_node(),
            mode,
        )
        .map_err(cardinality_err)?;
        wrap_dynamic_scalar(Arc::new(node), is_shifted, is_static, None)
    }

    //  @pyi-doc:StaticVector.project:python/vassi/postural_features/expressions/static/__init__.pyi
    /// Project this vector onto another vector.
    #[pyo3(signature = (onto, *, cross))]
    fn project(
        slf: PyRef<'_, Self>,
        onto: PyStaticVectorOrAny<'_>,
        cross: bool,
    ) -> PyResult<Py<PyAny>> {
        let mode = BroadcastMode::from(cross);
        let is_static = onto.is_static();
        let is_shifted = onto.is_shifted();
        let node = LogicalNode::project(
            Arc::clone(&slf.into_super().into_super().node),
            onto.into_node(),
            mode,
        )
        .map_err(cardinality_err)?;
        wrap_dynamic_vector(Arc::new(node), is_shifted, is_static, None)
    }

    //  @pyi-doc:StaticVector.project_scalar:python/vassi/postural_features/expressions/static/__init__.pyi
    /// Compute the projection coefficient of this vector onto another.
    #[pyo3(signature = (onto, *, cross))]
    fn project_scalar(
        slf: PyRef<'_, Self>,
        onto: PyStaticVectorOrAny<'_>,
        cross: bool,
    ) -> PyResult<Py<PyAny>> {
        let mode = BroadcastMode::from(cross);
        let is_shifted = onto.is_shifted();
        let is_static = onto.is_static();
        let node = Arc::clone(&slf.into_super().into_super().node)
            .project_scalar(onto.into_node(), mode)
            .map_err(cardinality_err)?;
        wrap_dynamic_scalar(node, is_shifted, is_static, None)
    }

    //  @pyi-doc:StaticVector.project_components:python/vassi/postural_features/expressions/static/__init__.pyi
    /// Compute the signed lengths of this vector along and across another.
    #[pyo3(signature = (onto, *, cross))]
    fn project_components(
        slf: PyRef<'_, Self>,
        onto: PyStaticVectorOrAny<'_>,
        cross: bool,
    ) -> PyResult<Py<PyAny>> {
        let mode = BroadcastMode::from(cross);
        let is_static = onto.is_static();
        let is_shifted = onto.is_shifted();
        let node = LogicalNode::project_components(
            Arc::clone(&slf.into_super().into_super().node),
            onto.into_node(),
            mode,
        )
        .map_err(cardinality_err)?;
        wrap_dynamic_vector(Arc::new(node), is_shifted, is_static, None)
    }

    //  @pyi-doc:StaticVector.reject:python/vassi/postural_features/expressions/static/__init__.pyi
    /// Compute the part of this vector that is perpendicular to another.
    #[pyo3(signature = (onto, *, cross))]
    fn reject(
        slf: PyRef<'_, Self>,
        onto: PyStaticVectorOrAny<'_>,
        cross: bool,
    ) -> PyResult<Py<PyAny>> {
        let mode = BroadcastMode::from(cross);
        let is_static = onto.is_static();
        let is_shifted = onto.is_shifted();
        let node = LogicalNode::reject(
            Arc::clone(&slf.into_super().into_super().node),
            onto.into_node(),
            mode,
        )
        .map_err(cardinality_err)?;
        wrap_dynamic_vector(Arc::new(node), is_shifted, is_static, None)
    }

    //  @pyi-doc:StaticVector.add:python/vassi/postural_features/expressions/static/__init__.pyi
    /// Add another vector.
    #[pyo3(signature = (other, *, cross))]
    fn add(
        slf: PyRef<'_, Self>,
        other: PyStaticVectorOrAny<'_>,
        cross: bool,
    ) -> PyResult<Py<PyAny>> {
        let mode = BroadcastMode::from(cross);
        let is_static = other.is_static();
        let is_shifted = other.is_shifted();
        let node = LogicalNode::binary_op(
            OpType::Add,
            Arc::clone(&slf.into_super().into_super().node),
            other.into_node(),
            mode,
        )
        .map_err(cardinality_err)?;
        wrap_dynamic_vector(Arc::new(node), is_shifted, is_static, None)
    }

    //  @pyi-doc:StaticVector.subtract:python/vassi/postural_features/expressions/static/__init__.pyi
    /// Subtract another vector.
    #[pyo3(signature = (other, *, cross))]
    fn subtract(
        slf: PyRef<'_, Self>,
        other: PyStaticVectorOrAny<'_>,
        cross: bool,
    ) -> PyResult<Py<PyAny>> {
        let mode = BroadcastMode::from(cross);
        let is_static = other.is_static();
        let is_shifted = other.is_shifted();
        let node = LogicalNode::binary_op(
            OpType::Sub,
            Arc::clone(&slf.into_super().into_super().node),
            other.into_node(),
            mode,
        )
        .map_err(cardinality_err)?;
        wrap_dynamic_vector(Arc::new(node), is_shifted, is_static, None)
    }

    //  @pyi-doc:StaticVector.multiply:python/vassi/postural_features/expressions/static/__init__.pyi
    /// Multiply each vector by a scalar.
    #[pyo3(signature = (scalar, *, cross = None))]
    fn multiply(
        slf: PyRef<'_, Self>,
        scalar: PyStaticScalarOrAny<'_>,
        cross: Option<bool>,
    ) -> PyResult<Py<PyAny>> {
        let is_static = scalar.is_static();
        let is_shifted = scalar.is_shifted();
        let is_float = scalar.is_float();
        let mode = Python::attach(|py| resolve_cross_mode(is_float, cross, py))?;
        let expr = slf.into_super().into_super();
        let node = LogicalNode::binary_op(
            OpType::Mul,
            Arc::clone(&expr.node),
            scalar.into_node(),
            mode,
        )
        .map_err(cardinality_err)?;
        wrap_dynamic_vector(
            Arc::new(node),
            is_shifted,
            is_static,
            layout_past_constant(&expr, is_float),
        )
    }

    //  @pyi-doc:StaticVector.divide:python/vassi/postural_features/expressions/static/__init__.pyi
    /// Divide each vector by a scalar.
    #[pyo3(signature = (scalar, *, cross = None))]
    fn divide(
        slf: PyRef<'_, Self>,
        scalar: PyStaticScalarOrAny<'_>,
        cross: Option<bool>,
    ) -> PyResult<Py<PyAny>> {
        let is_static = scalar.is_static();
        let is_shifted = scalar.is_shifted();
        let is_float = scalar.is_float();
        let mode = Python::attach(|py| resolve_cross_mode(is_float, cross, py))?;
        let expr = slf.into_super().into_super();
        let node = LogicalNode::binary_op(
            OpType::Div,
            Arc::clone(&expr.node),
            scalar.into_node(),
            mode,
        )
        .map_err(cardinality_err)?;
        wrap_dynamic_vector(
            Arc::new(node),
            is_shifted,
            is_static,
            layout_past_constant(&expr, is_float),
        )
    }

    //  @pyi-doc:StaticVector.flatten:python/vassi/postural_features/expressions/static/__init__.pyi
    /// Return the dx and dy components as separate scalar features.
    #[pyo3(signature = ())]
    fn flatten(slf: PyRef<'_, Self>) -> PyResult<Py<StaticScalar>> {
        let node = Arc::clone(&slf.into_super().into_super().node).flatten(true);
        wrap_static_scalar(node)
    }

    fn __repr__(_slf: PyRef<'_, Self>) -> String {
        "StaticVector".to_string()
    }
}
