use super::*;

// ============================================================================
// Scalar (Unshifted)
// ============================================================================

//  @pyi-doc:Scalar:python/vassi/postural_features/expressions/temporal/__init__.pyi
/// Temporal expression for one-dimensional values.
#[pyclass(from_py_object, name = "Scalar", extends=PyUnshiftedExpression)]
#[derive(Clone, Debug)]
pub struct Scalar;

#[pymethods]
impl Scalar {
    //  @pyi-doc:Scalar.__init__:python/vassi/postural_features/expressions/temporal/__init__.pyi
    /// Declare scalars that are read from a named source.
    #[new]
    #[pyo3(signature = (name, cardinality))]
    fn new(name: &str, cardinality: PyIntOrLayout<'_>) -> PyResult<PyClassInitializer<Self>> {
        Ok(
            PyClassInitializer::from(source_expression(name, cardinality, true, 1)?)
                .add_subclass(PyUnshiftedExpression)
                .add_subclass(Scalar),
        )
    }

    //  @pyi-doc:Scalar.select:python/vassi/postural_features/expressions/temporal/__init__.pyi
    /// Select scalars by position, by name or with a slice.
    #[pyo3(signature = (indices,))]
    fn select(slf: PyRef<'_, Self>, indices: PySelectIndices) -> PyResult<Py<Scalar>> {
        select_leaf(&slf.into_super().into_super(), indices)
    }

    //  @pyi-doc:Scalar.add:python/vassi/postural_features/expressions/temporal/__init__.pyi
    /// Add another scalar or a number.
    #[pyo3(signature = (other, *, cross = None))]
    fn add(
        slf: PyRef<'_, Self>,
        other: PyScalarOrStaticScalarOrFloat<'_>,
        cross: Option<bool>,
    ) -> PyResult<Py<Scalar>> {
        let is_float = other.is_float();
        let expr = slf.into_super().into_super();
        let (node, layout) =
            make_binary_op(&expr, other.into_node(), is_float, cross, OpType::Add)?;
        wrap_leaf(node, layout)
    }

    //  @pyi-doc:Scalar.subtract:python/vassi/postural_features/expressions/temporal/__init__.pyi
    /// Subtract another scalar or a number.
    #[pyo3(signature = (other, *, cross = None))]
    fn subtract(
        slf: PyRef<'_, Self>,
        other: PyScalarOrStaticScalarOrFloat<'_>,
        cross: Option<bool>,
    ) -> PyResult<Py<Scalar>> {
        let is_float = other.is_float();
        let expr = slf.into_super().into_super();
        let (node, layout) =
            make_binary_op(&expr, other.into_node(), is_float, cross, OpType::Sub)?;
        wrap_leaf(node, layout)
    }

    //  @pyi-doc:Scalar.multiply:python/vassi/postural_features/expressions/temporal/__init__.pyi
    /// Multiply by another scalar or by a number.
    #[pyo3(signature = (other, *, cross = None))]
    fn multiply(
        slf: PyRef<'_, Self>,
        other: PyScalarOrStaticScalarOrFloat<'_>,
        cross: Option<bool>,
    ) -> PyResult<Py<Scalar>> {
        let is_float = other.is_float();
        let expr = slf.into_super().into_super();
        let (node, layout) =
            make_binary_op(&expr, other.into_node(), is_float, cross, OpType::Mul)?;
        wrap_leaf(node, layout)
    }

    //  @pyi-doc:Scalar.divide:python/vassi/postural_features/expressions/temporal/__init__.pyi
    /// Divide by another scalar or by a number.
    #[pyo3(signature = (other, *, cross = None))]
    fn divide(
        slf: PyRef<'_, Self>,
        other: PyScalarOrStaticScalarOrFloat<'_>,
        cross: Option<bool>,
    ) -> PyResult<Py<Scalar>> {
        let is_float = other.is_float();
        let expr = slf.into_super().into_super();
        let (node, layout) =
            make_binary_op(&expr, other.into_node(), is_float, cross, OpType::Div)?;
        wrap_leaf(node, layout)
    }

    // --- Reduction methods ---

    //  @pyi-doc:Scalar.min:python/vassi/postural_features/expressions/temporal/__init__.pyi
    /// Take the minimum of all features, or of this scalar and another.
    #[pyo3(signature = (other=None, *, cross=None, exclude_nan=true))]
    fn min(
        slf: PyRef<'_, Self>,
        other: Option<PyScalarOrStaticScalarOrFloat<'_>>,
        cross: Option<bool>,
        exclude_nan: bool,
    ) -> PyResult<Py<Scalar>> {
        let expr = slf.into_super().into_super();
        let (node, layout) = reduce_op_helper(&expr, other, cross, ReduceOp::Min { exclude_nan })?;
        wrap_leaf(node, layout)
    }

    //  @pyi-doc:Scalar.max:python/vassi/postural_features/expressions/temporal/__init__.pyi
    /// Take the maximum of all features, or of this scalar and another.
    #[pyo3(signature = (other=None, *, cross=None, exclude_nan=true))]
    fn max(
        slf: PyRef<'_, Self>,
        other: Option<PyScalarOrStaticScalarOrFloat<'_>>,
        cross: Option<bool>,
        exclude_nan: bool,
    ) -> PyResult<Py<Scalar>> {
        let expr = slf.into_super().into_super();
        let (node, layout) = reduce_op_helper(&expr, other, cross, ReduceOp::Max { exclude_nan })?;
        wrap_leaf(node, layout)
    }

    //  @pyi-doc:Scalar.sum:python/vassi/postural_features/expressions/temporal/__init__.pyi
    /// Sum all features at each timestamp.
    #[pyo3(signature = ())]
    fn sum(slf: PyRef<'_, Self>) -> PyResult<Py<Scalar>> {
        wrap_scalar(make_unary_reduce(
            &slf.into_super().into_super().node,
            ReduceOp::Sum,
        ))
    }

    //  @pyi-doc:Scalar.mean:python/vassi/postural_features/expressions/temporal/__init__.pyi
    /// Take the mean of all features, or of this scalar and another.
    #[pyo3(signature = (other=None, *, cross=None))]
    fn mean(
        slf: PyRef<'_, Self>,
        other: Option<PyScalarOrStaticScalarOrFloat<'_>>,
        cross: Option<bool>,
    ) -> PyResult<Py<Scalar>> {
        let expr = slf.into_super().into_super();
        let (node, layout) = reduce_op_helper(&expr, other, cross, ReduceOp::Mean)?;
        wrap_leaf(node, layout)
    }

    // --- Concatenation ---

    //  @pyi-doc:Scalar.concatenate:python/vassi/postural_features/expressions/temporal/__init__.pyi
    /// Concatenate the features of this scalar and another.
    #[pyo3(signature = (other))]
    fn concatenate(
        slf: PyRef<'_, Self>,
        other: PyScalarOrStaticScalarOrFloat<'_>,
    ) -> PyResult<Py<Scalar>> {
        let node = Arc::new(LogicalNode::concatenate(
            Arc::clone(&slf.into_super().into_super().node),
            other.into_node(),
        ));
        wrap_scalar(node)
    }

    //  @pyi-doc:Scalar.shift:python/vassi/postural_features/expressions/temporal/__init__.pyi
    /// Shift the scalars in time by one or more offsets.
    #[pyo3(signature = (shifts, *, cross))]
    fn shift(slf: PyRef<'_, Self>, shifts: Vec<i32>, cross: bool) -> PyResult<Py<ShiftedScalar>> {
        let expr = slf.into_super().into_super();
        let (node, layout) = make_shift(&expr.node, &expr.layout, shifts, cross)?;
        wrap_leaf(node, layout)
    }

    //  @pyi-doc:Scalar.flatten:python/vassi/postural_features/expressions/temporal/__init__.pyi
    /// Return this scalar unchanged.
    #[pyo3(signature = ())]
    fn flatten(slf: PyRef<'_, Self>) -> PyResult<Py<Scalar>> {
        let expr = slf.into_super().into_super();
        wrap_leaf(Arc::clone(&expr.node), expr.layout.clone())
    }

    fn __repr__(_slf: PyRef<'_, Self>) -> String {
        "Scalar".to_string()
    }
}

// ============================================================================
// ShiftedScalar
// ============================================================================

//  @pyi-doc:ShiftedScalar:python/vassi/postural_features/expressions/temporal/__init__.pyi
/// Temporal scalars with a shift in time.
#[pyclass(from_py_object, name = "ShiftedScalar", extends=PyShiftedExpression)]
#[derive(Clone, Debug)]
pub struct ShiftedScalar;

#[pymethods]
impl ShiftedScalar {
    //  @pyi-doc:ShiftedScalar.select:python/vassi/postural_features/expressions/temporal/__init__.pyi
    /// Select scalars by position, by name or with a slice.
    #[pyo3(signature = (indices,))]
    fn select(slf: PyRef<'_, Self>, indices: PySelectIndices) -> PyResult<Py<ShiftedScalar>> {
        select_leaf(&slf.into_super().into_super(), indices)
    }

    //  @pyi-doc:ShiftedScalar.add:python/vassi/postural_features/expressions/temporal/__init__.pyi
    /// Add another scalar or a number.
    #[pyo3(signature = (other, *, cross = None))]
    fn add(
        slf: PyRef<'_, Self>,
        other: PyAnyScalarOrFloat<'_>,
        cross: Option<bool>,
    ) -> PyResult<Py<ShiftedScalar>> {
        let is_float = other.is_float();
        let expr = slf.into_super().into_super();
        let (node, layout) =
            make_binary_op(&expr, other.into_node(), is_float, cross, OpType::Add)?;
        wrap_leaf(node, layout)
    }

    //  @pyi-doc:ShiftedScalar.subtract:python/vassi/postural_features/expressions/temporal/__init__.pyi
    /// Subtract another scalar or a number.
    #[pyo3(signature = (other, *, cross = None))]
    fn subtract(
        slf: PyRef<'_, Self>,
        other: PyAnyScalarOrFloat<'_>,
        cross: Option<bool>,
    ) -> PyResult<Py<ShiftedScalar>> {
        let is_float = other.is_float();
        let expr = slf.into_super().into_super();
        let (node, layout) =
            make_binary_op(&expr, other.into_node(), is_float, cross, OpType::Sub)?;
        wrap_leaf(node, layout)
    }

    //  @pyi-doc:ShiftedScalar.multiply:python/vassi/postural_features/expressions/temporal/__init__.pyi
    /// Multiply by another scalar or by a number.
    #[pyo3(signature = (other, *, cross = None))]
    fn multiply(
        slf: PyRef<'_, Self>,
        other: PyAnyScalarOrFloat<'_>,
        cross: Option<bool>,
    ) -> PyResult<Py<ShiftedScalar>> {
        let is_float = other.is_float();
        let expr = slf.into_super().into_super();
        let (node, layout) =
            make_binary_op(&expr, other.into_node(), is_float, cross, OpType::Mul)?;
        wrap_leaf(node, layout)
    }

    //  @pyi-doc:ShiftedScalar.divide:python/vassi/postural_features/expressions/temporal/__init__.pyi
    /// Divide by another scalar or by a number.
    #[pyo3(signature = (other, *, cross = None))]
    fn divide(
        slf: PyRef<'_, Self>,
        other: PyAnyScalarOrFloat<'_>,
        cross: Option<bool>,
    ) -> PyResult<Py<ShiftedScalar>> {
        let is_float = other.is_float();
        let expr = slf.into_super().into_super();
        let (node, layout) =
            make_binary_op(&expr, other.into_node(), is_float, cross, OpType::Div)?;
        wrap_leaf(node, layout)
    }

    //  @pyi-doc:ShiftedScalar.shift:python/vassi/postural_features/expressions/temporal/__init__.pyi
    /// Shift the scalars in time by one or more further offsets.
    #[pyo3(signature = (shifts, *, cross))]
    fn shift(slf: PyRef<'_, Self>, shifts: Vec<i32>, cross: bool) -> PyResult<Py<ShiftedScalar>> {
        let expr = slf.into_super().into_super();
        let (node, layout) = make_shift(&expr.node, &expr.layout, shifts, cross)?;
        wrap_leaf(node, layout)
    }

    //  @pyi-doc:ShiftedScalar.flatten:python/vassi/postural_features/expressions/temporal/__init__.pyi
    /// Return this scalar unchanged.
    #[pyo3(signature = ())]
    fn flatten(slf: PyRef<'_, Self>) -> PyResult<Py<ShiftedScalar>> {
        let expr = slf.into_super().into_super();
        wrap_leaf(Arc::clone(&expr.node), expr.layout.clone())
    }

    //  @pyi-doc:ShiftedScalar.divide_dt:python/vassi/postural_features/expressions/temporal/__init__.pyi
    /// Divide each feature by the time between the values that it reads.
    #[pyo3(signature = ())]
    fn divide_dt(slf: PyRef<'_, Self>) -> PyResult<Py<ShiftedScalar>> {
        // The entries keep their positions.
        let expr = slf.into_super().into_super();
        let node = Arc::new(make_divide_dt(Arc::clone(&expr.node)));
        wrap_leaf(node, expr.layout.clone())
    }

    // --- Reduction methods ---

    //  @pyi-doc:ShiftedScalar.min:python/vassi/postural_features/expressions/temporal/__init__.pyi
    /// Take the minimum of all features, or of this scalar and another.
    #[pyo3(signature = (other=None, *, cross=None, exclude_nan=true))]
    fn min(
        slf: PyRef<'_, Self>,
        other: Option<PyAnyScalarOrFloat<'_>>,
        cross: Option<bool>,
        exclude_nan: bool,
    ) -> PyResult<Py<ShiftedScalar>> {
        let expr = slf.into_super().into_super();
        let (node, layout) = reduce_op_helper(&expr, other, cross, ReduceOp::Min { exclude_nan })?;
        wrap_leaf(node, layout)
    }

    //  @pyi-doc:ShiftedScalar.max:python/vassi/postural_features/expressions/temporal/__init__.pyi
    /// Take the maximum of all features, or of this scalar and another.
    #[pyo3(signature = (other=None, *, cross=None, exclude_nan=true))]
    fn max(
        slf: PyRef<'_, Self>,
        other: Option<PyAnyScalarOrFloat<'_>>,
        cross: Option<bool>,
        exclude_nan: bool,
    ) -> PyResult<Py<ShiftedScalar>> {
        let expr = slf.into_super().into_super();
        let (node, layout) = reduce_op_helper(&expr, other, cross, ReduceOp::Max { exclude_nan })?;
        wrap_leaf(node, layout)
    }

    //  @pyi-doc:ShiftedScalar.sum:python/vassi/postural_features/expressions/temporal/__init__.pyi
    /// Sum all features at each timestamp.
    #[pyo3(signature = ())]
    fn sum(slf: PyRef<'_, Self>) -> PyResult<Py<ShiftedScalar>> {
        let self_node = Arc::clone(&slf.into_super().into_super().node);
        wrap_shifted_scalar(make_unary_reduce(&self_node, ReduceOp::Sum))
    }

    //  @pyi-doc:ShiftedScalar.mean:python/vassi/postural_features/expressions/temporal/__init__.pyi
    /// Take the mean of all features, or of this scalar and another.
    #[pyo3(signature = (other=None, *, cross=None))]
    fn mean(
        slf: PyRef<'_, Self>,
        other: Option<PyAnyScalarOrFloat<'_>>,
        cross: Option<bool>,
    ) -> PyResult<Py<ShiftedScalar>> {
        let expr = slf.into_super().into_super();
        let (node, layout) = reduce_op_helper(&expr, other, cross, ReduceOp::Mean)?;
        wrap_leaf(node, layout)
    }

    // --- Concatenation ---

    //  @pyi-doc:ShiftedScalar.concatenate:python/vassi/postural_features/expressions/temporal/__init__.pyi
    /// Concatenate the features of this scalar and another.
    #[pyo3(signature = (other))]
    fn concatenate(
        slf: PyRef<'_, Self>,
        other: PyRef<'_, ShiftedScalar>,
    ) -> PyResult<Py<ShiftedScalar>> {
        let node = Arc::new(LogicalNode::concatenate(
            Arc::clone(&slf.into_super().into_super().node),
            Arc::clone(&other.into_super().into_super().node),
        ));
        wrap_shifted_scalar(node)
    }

    fn __repr__(_slf: PyRef<'_, Self>) -> String {
        "ShiftedScalar".to_string()
    }
}

// ============================================================================
// StaticScalar
// ============================================================================

//  @pyi-doc:StaticScalar:python/vassi/postural_features/expressions/static/__init__.pyi
/// Static expression for one-dimensional values.
#[pyclass(from_py_object, name = "StaticScalar", extends=PyStaticExpression)]
#[derive(Clone, Debug)]
pub struct StaticScalar;

#[pymethods]
impl StaticScalar {
    //  @pyi-doc:StaticScalar.__init__:python/vassi/postural_features/expressions/static/__init__.pyi
    /// Declare scalars that are read from a named source.
    #[new]
    #[pyo3(signature = (name, cardinality))]
    fn new(name: &str, cardinality: PyIntOrLayout<'_>) -> PyResult<PyClassInitializer<Self>> {
        Ok(
            PyClassInitializer::from(source_expression(name, cardinality, false, 1)?)
                .add_subclass(PyStaticExpression)
                .add_subclass(StaticScalar),
        )
    }

    //  @pyi-doc:StaticScalar.select:python/vassi/postural_features/expressions/static/__init__.pyi
    /// Select scalars by position, by name or with a slice.
    #[pyo3(signature = (indices,))]
    fn select(slf: PyRef<'_, Self>, indices: PySelectIndices) -> PyResult<Py<StaticScalar>> {
        select_leaf(&slf.into_super().into_super(), indices)
    }

    //  @pyi-doc:StaticScalar.constant:python/vassi/postural_features/expressions/static/__init__.pyi
    /// Create a static scalar from a sequence of numbers.
    #[staticmethod]
    #[pyo3(signature = (values))]
    fn constant(values: Vec<f64>) -> PyResult<Py<StaticScalar>> {
        if values.is_empty() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "constant() requires at least one value",
            ));
        }
        if values.len() == 1 {
            return wrap_static_scalar(Arc::new(LogicalNode::Constant(values[0])));
        }
        let nodes: Vec<Arc<LogicalNode>> = values
            .into_iter()
            .map(|v| Arc::new(LogicalNode::Constant(v)))
            .collect();
        let node =
            LogicalNode::concatenate_all(nodes).map_err(pyo3::exceptions::PyValueError::new_err)?;
        wrap_static_scalar(node)
    }

    //  @pyi-doc:StaticScalar.add:python/vassi/postural_features/expressions/static/__init__.pyi
    /// Add another scalar or a number.
    #[pyo3(signature = (other, *, cross = None))]
    fn add(
        slf: PyRef<'_, Self>,
        other: PyStaticScalarOrAny<'_>,
        cross: Option<bool>,
    ) -> PyResult<Py<PyAny>> {
        let is_static = other.is_static();
        let is_shifted = other.is_shifted();
        let is_float = other.is_float();
        let expr = slf.into_super().into_super();
        let (node, layout) =
            make_binary_op(&expr, other.into_node(), is_float, cross, OpType::Add)?;
        wrap_dynamic_scalar(node, is_shifted, is_static, layout)
    }

    //  @pyi-doc:StaticScalar.subtract:python/vassi/postural_features/expressions/static/__init__.pyi
    /// Subtract another scalar or a number.
    #[pyo3(signature = (other, *, cross = None))]
    fn subtract(
        slf: PyRef<'_, Self>,
        other: PyStaticScalarOrAny<'_>,
        cross: Option<bool>,
    ) -> PyResult<Py<PyAny>> {
        let is_static = other.is_static();
        let is_shifted = other.is_shifted();
        let is_float = other.is_float();
        let expr = slf.into_super().into_super();
        let (node, layout) =
            make_binary_op(&expr, other.into_node(), is_float, cross, OpType::Sub)?;
        wrap_dynamic_scalar(node, is_shifted, is_static, layout)
    }

    //  @pyi-doc:StaticScalar.multiply:python/vassi/postural_features/expressions/static/__init__.pyi
    /// Multiply by another scalar or by a number.
    #[pyo3(signature = (other, *, cross = None))]
    fn multiply(
        slf: PyRef<'_, Self>,
        other: PyStaticScalarOrAny<'_>,
        cross: Option<bool>,
    ) -> PyResult<Py<PyAny>> {
        let is_static = other.is_static();
        let is_shifted = other.is_shifted();
        let is_float = other.is_float();
        let expr = slf.into_super().into_super();
        let (node, layout) =
            make_binary_op(&expr, other.into_node(), is_float, cross, OpType::Mul)?;
        wrap_dynamic_scalar(node, is_shifted, is_static, layout)
    }

    //  @pyi-doc:StaticScalar.divide:python/vassi/postural_features/expressions/static/__init__.pyi
    /// Divide by another scalar or by a number.
    #[pyo3(signature = (other, *, cross = None))]
    fn divide(
        slf: PyRef<'_, Self>,
        other: PyStaticScalarOrAny<'_>,
        cross: Option<bool>,
    ) -> PyResult<Py<PyAny>> {
        let is_static = other.is_static();
        let is_shifted = other.is_shifted();
        let is_float = other.is_float();
        let expr = slf.into_super().into_super();
        let (node, layout) =
            make_binary_op(&expr, other.into_node(), is_float, cross, OpType::Div)?;
        wrap_dynamic_scalar(node, is_shifted, is_static, layout)
    }

    // --- Reduction methods ---

    //  @pyi-doc:StaticScalar.min:python/vassi/postural_features/expressions/static/__init__.pyi
    /// Take the minimum of all features, or of this scalar and another.
    #[pyo3(signature = (other=None, *, cross=None, exclude_nan=true))]
    fn min(
        slf: PyRef<'_, Self>,
        other: Option<PyStaticScalarOrAny<'_>>,
        cross: Option<bool>,
        exclude_nan: bool,
    ) -> PyResult<Py<PyAny>> {
        static_reduce_op_helper(
            &slf.into_super().into_super(),
            other,
            cross,
            ReduceOp::Min { exclude_nan },
        )
    }

    //  @pyi-doc:StaticScalar.max:python/vassi/postural_features/expressions/static/__init__.pyi
    /// Take the maximum of all features, or of this scalar and another.
    #[pyo3(signature = (other=None, *, cross=None, exclude_nan=true))]
    fn max(
        slf: PyRef<'_, Self>,
        other: Option<PyStaticScalarOrAny<'_>>,
        cross: Option<bool>,
        exclude_nan: bool,
    ) -> PyResult<Py<PyAny>> {
        static_reduce_op_helper(
            &slf.into_super().into_super(),
            other,
            cross,
            ReduceOp::Max { exclude_nan },
        )
    }

    //  @pyi-doc:StaticScalar.sum:python/vassi/postural_features/expressions/static/__init__.pyi
    /// Sum all features.
    #[pyo3(signature = ())]
    fn sum(slf: PyRef<'_, Self>) -> PyResult<Py<StaticScalar>> {
        wrap_static_scalar(make_unary_reduce(
            &slf.into_super().into_super().node,
            ReduceOp::Sum,
        ))
    }

    //  @pyi-doc:StaticScalar.mean:python/vassi/postural_features/expressions/static/__init__.pyi
    /// Take the mean of all features, or of this scalar and another.
    #[pyo3(signature = (other=None, *, cross=None))]
    fn mean(
        slf: PyRef<'_, Self>,
        other: Option<PyStaticScalarOrAny<'_>>,
        cross: Option<bool>,
    ) -> PyResult<Py<PyAny>> {
        static_reduce_op_helper(&slf.into_super().into_super(), other, cross, ReduceOp::Mean)
    }

    // --- Concatenation ---

    //  @pyi-doc:StaticScalar.concatenate:python/vassi/postural_features/expressions/static/__init__.pyi
    /// Concatenate the features of this scalar and another.
    #[pyo3(signature = (other))]
    fn concatenate(
        slf: PyRef<'_, Self>,
        other: PyScalarOrStaticScalarOrFloat<'_>,
    ) -> PyResult<Py<PyAny>> {
        let is_static = other.is_static();
        let node = Arc::new(LogicalNode::concatenate(
            Arc::clone(&slf.into_super().into_super().node),
            other.into_node(),
        ));
        wrap_dynamic_scalar(node, false, is_static, None)
    }

    //  @pyi-doc:StaticScalar.flatten:python/vassi/postural_features/expressions/static/__init__.pyi
    /// Return this scalar unchanged.
    #[pyo3(signature = ())]
    fn flatten(slf: PyRef<'_, Self>) -> PyResult<Py<StaticScalar>> {
        let expr = slf.into_super().into_super();
        wrap_leaf(Arc::clone(&expr.node), expr.layout.clone())
    }

    fn __repr__(_slf: PyRef<'_, Self>) -> String {
        "StaticScalar".to_string()
    }
}
