//! The Python expression classes.
//!
//! ```text
//! Expression (base)
//! ├── UnshiftedExpression → Point, Vector, Scalar
//! ├── ShiftedExpression   → ShiftedPoint, ShiftedVector, ShiftedScalar
//! └── StaticExpression    → StaticPoint, StaticVector, StaticScalar
//! ```

mod point;
mod scalar;
mod vector;

pub use point::{Point, ShiftedPoint, StaticPoint};
pub use scalar::{Scalar, ShiftedScalar, StaticScalar};
pub use vector::{ShiftedVector, StaticVector, Vector};

use std::sync::Arc;

use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyInt, PySlice, PyString};
use pyo3::{Borrowed, PyClass};

use crate::kernel::build::{KernelBuildError, build_kernel};
use crate::kernel::{Kernel, StaticKernel};
use crate::layout::{
    Layout, SelectTerm, SliceBounds, layout_over, resolve_select_terms, select_sub_layout,
    select_term_type_error, slice_select_terms,
};
use crate::logical::{
    ABSOLUTE_DIM_OF_SCALAR, CacheReferencer, LogicalNode, LogicalNodeExt, ReduceOp, names,
};
use crate::primitives::{BroadcastMode, FillMode, OpType, below_minimum};

use super::kernel::{PyKernel, PyStaticKernel};
use super::layout::PyLayout;
use super::{int_at_least, name_limits};

// ============================================================================
// Error conversion helper
// ============================================================================

fn cardinality_err(e: String) -> PyErr {
    PyValueError::new_err(e)
}

/// Read a named source, for the constructors.
///
/// `dimensionality` is 2 for a source of points or vectors and 1 for a source of
/// scalars.
fn source_expression(
    name: &str,
    cardinality: PyIntOrLayout<'_>,
    temporal: bool,
    dimensionality: usize,
) -> PyResult<PyExpression> {
    let layout = cardinality.layout();
    let cardinality = cardinality.cardinality();
    let node = if temporal {
        LogicalNode::input(name, cardinality, dimensionality, layout.clone())
    } else {
        LogicalNode::static_input(name, cardinality, dimensionality, layout.clone())
    }
    .map_err(cardinality_err)?;
    Ok(PyExpression {
        node: Arc::new(node),
        layout,
    })
}

/// Warn that `cross` has no effect on a number.
fn warn_cross_ignored_for_float(py: Python<'_>) -> PyResult<()> {
    let warnings = py.import("warnings")?;
    // stacklevel=2 is the caller of the method. Level 1 is the wrapper that
    // gives the method its signature, and Python does not count Rust.
    let kwargs = pyo3::types::PyDict::new(py);
    kwargs.set_item("stacklevel", 2)?;
    warnings.call_method(
        "warn",
        ("cross has no effect with a number, which is applied to every feature",),
        Some(&kwargs),
    )?;
    Ok(())
}

/// The mode of an arithmetic operation. An expression needs `cross`, and a number
/// ignores it.
fn resolve_cross_mode(
    is_float: bool,
    cross: Option<bool>,
    py: Python<'_>,
) -> PyResult<BroadcastMode> {
    match (is_float, cross) {
        (true, Some(_)) => {
            warn_cross_ignored_for_float(py)?;
            Ok(BroadcastMode::ElementWise)
        }
        (true, None) => Ok(BroadcastMode::ElementWise),
        (false, None) => Err(PyTypeError::new_err(
            "missing the keyword argument 'cross'. With an expression as the operand, \
             cross=False combines the features one by one, and cross=True combines each \
             with each",
        )),
        (false, Some(true)) => Ok(BroadcastMode::Cross),
        (false, Some(false)) => Ok(BroadcastMode::ElementWise),
    }
}

// ============================================================================
// Union types for scalar operations
// ============================================================================

/// The message for an operand of the class `class` where `expected` lists the ones
/// that are accepted, such as "Scalar, StaticScalar or float".
///
/// A shifted expression whose unshifted class is accepted needs `finalize_shift()`.
fn operand_class_message(class: &str, expected: &str) -> String {
    let accepted_unshifted = class.strip_prefix("Shifted").is_some_and(|unshifted| {
        expected
            .split([',', ' '])
            .any(|accepted| accepted == unshifted)
    });
    let remedy = if accepted_unshifted {
        ". Call .finalize_shift(fill=...) on it first"
    } else {
        ""
    };
    format!("expected {expected}, got {class}{remedy}")
}

/// An operand of one of several classes.
///
/// It is not a derived extraction, because the error of one lists the variants of
/// the Rust enum.
macro_rules! operand_classes {
    ($name:ident, $expected:literal, $($variant:ident($class:ty)),+ $(,)?) => {
        pub enum $name<'py> {
            $($variant($class)),+
        }

        impl<'a, 'py> FromPyObject<'a, 'py> for $name<'py> {
            type Error = PyErr;

            fn extract(obj: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
                $(
                    if let Ok(operand) = obj.extract::<$class>() {
                        return Ok(Self::$variant(operand));
                    }
                )+
                let class = obj.get_type().name()?;
                Err(PyTypeError::new_err(operand_class_message(
                    &class.to_cow()?,
                    $expected,
                )))
            }
        }
    };
}

operand_classes!(
    PyAnyPoint,
    "Point, ShiftedPoint or StaticPoint",
    Shifted(PyRef<'py, ShiftedPoint>),
    Temporal(PyRef<'py, Point>),
    Static(PyRef<'py, StaticPoint>),
);

impl<'py> PyAnyPoint<'py> {
    fn into_node(self) -> Arc<LogicalNode> {
        match self {
            PyAnyPoint::Shifted(p) => Arc::clone(&p.into_super().into_super().node),
            PyAnyPoint::Temporal(p) => Arc::clone(&p.into_super().into_super().node),
            PyAnyPoint::Static(p) => Arc::clone(&p.into_super().into_super().node),
        }
    }
}

operand_classes!(
    PyPointOrStaticPoint,
    "Point or StaticPoint",
    Static(PyRef<'py, StaticPoint>),
    Temporal(PyRef<'py, Point>),
);

impl PyPointOrStaticPoint<'_> {
    fn into_node(self) -> Arc<LogicalNode> {
        match self {
            PyPointOrStaticPoint::Static(p) => Arc::clone(&p.into_super().into_super().node),
            PyPointOrStaticPoint::Temporal(p) => Arc::clone(&p.into_super().into_super().node),
        }
    }
}

operand_classes!(
    PyStaticPointOrPoint,
    "Point or StaticPoint",
    Temporal(PyRef<'py, Point>),
    Static(PyRef<'py, StaticPoint>),
);

impl<'py> PyStaticPointOrPoint<'py> {
    fn into_node(self) -> Arc<LogicalNode> {
        match self {
            PyStaticPointOrPoint::Temporal(p) => Arc::clone(&p.into_super().into_super().node),
            PyStaticPointOrPoint::Static(p) => Arc::clone(&p.into_super().into_super().node),
        }
    }

    fn is_temporal(&self) -> bool {
        matches!(self, PyStaticPointOrPoint::Temporal(_))
    }
}

/// A cardinality argument: a number of entries, or a `Layout` that names them.
///
/// It is extracted by hand: the error of a derived extraction lists the variants
/// of the Rust enum.
pub enum PyIntOrLayout<'py> {
    Layout(PyRef<'py, PyLayout>),
    Int(usize),
}

impl<'a, 'py> FromPyObject<'a, 'py> for PyIntOrLayout<'py> {
    type Error = PyErr;

    fn extract(obj: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        if let Ok(layout) = obj.cast::<PyLayout>() {
            return Ok(PyIntOrLayout::Layout(layout.try_borrow()?));
        }
        match obj.extract::<i64>() {
            Ok(cardinality) => int_at_least("cardinality", 1, cardinality).map(PyIntOrLayout::Int),
            // The conversion error says that the integer is too large.
            Err(too_wide) if obj.is_instance_of::<PyInt>() => Err(too_wide),
            Err(_) => Err(PyTypeError::new_err(format!(
                "cardinality must be an integer or Layout, got {}",
                obj.get_type().name()?.to_cow()?
            ))),
        }
    }
}

impl PyIntOrLayout<'_> {
    pub fn cardinality(&self) -> usize {
        match self {
            PyIntOrLayout::Int(n) => *n,
            PyIntOrLayout::Layout(l) => l.inner.cardinality(),
        }
    }

    pub fn layout(&self) -> Option<Arc<Layout>> {
        match self {
            PyIntOrLayout::Int(_) => None,
            PyIntOrLayout::Layout(l) => Some(Arc::clone(&l.inner)),
        }
    }
}

/// One element of a select list.
pub(crate) enum PySelectTerm {
    Position(i128),
    Name(String),
}

/// The argument of `select`: `list[int]`, `list[str]`, or a `slice`.
///
/// The elements of a list are extracted one by one: the error of a whole vector
/// names the Rust type.
pub enum PySelectIndices {
    Terms(Vec<PySelectTerm>),
    Slice(SliceBounds),
}

impl<'py> FromPyObject<'_, 'py> for PySelectIndices {
    type Error = PyErr;

    fn extract(obj: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        if let Ok(slice) = obj.cast::<PySlice>() {
            return Ok(PySelectIndices::Slice(SliceBounds {
                start: slice_bound(slice, "start")?,
                stop: slice_bound(slice, "stop")?,
                step: slice_bound(slice, "step")?,
            }));
        }
        let items: Vec<Bound<'py, PyAny>> = obj.extract()?;
        let terms = items
            .iter()
            .map(select_term)
            .collect::<PyResult<Vec<_>>>()?;
        Ok(PySelectIndices::Terms(terms))
    }
}

/// One bound of a slice, or None.
fn slice_bound(slice: Borrowed<'_, '_, PySlice>, name: &str) -> PyResult<Option<i64>> {
    let bound = slice.getattr(name)?;
    if bound.is_none() {
        return Ok(None);
    }
    bound
        .extract::<i64>()
        .map(Some)
        .map_err(|_| PyTypeError::new_err(format!("slice {name} must be an integer or None")))
}

/// Read one element of a select list as a name or an integer.
///
/// The shared resolver refuses an integer that is no position, and shows it as it
/// was written.
fn select_term(item: &Bound<'_, PyAny>) -> PyResult<PySelectTerm> {
    if let Ok(name) = item.cast::<PyString>() {
        return Ok(PySelectTerm::Name(name.to_cow()?.into_owned()));
    }
    match item.extract::<i128>() {
        Ok(index) => Ok(PySelectTerm::Position(index)),
        // The conversion error says that the integer is too large.
        Err(too_wide) if item.is_instance_of::<PyInt>() => Err(too_wide),
        Err(_) => Err(PyTypeError::new_err(select_term_type_error(
            &item.get_type().name()?.to_cow()?,
        ))),
    }
}

impl PySelectIndices {
    /// Resolve to positions along the feature axis.
    ///
    /// [`resolve_select_terms`] and [`slice_select_terms`] also serve the config
    /// interpreter, with the same errors.
    fn resolve(self, layout: Option<&Layout>, cardinality: usize) -> PyResult<Vec<usize>> {
        let terms: Vec<SelectTerm<'_>> = match &self {
            PySelectIndices::Terms(terms) => terms
                .iter()
                .map(|term| match term {
                    PySelectTerm::Position(index) => SelectTerm::Position(*index),
                    PySelectTerm::Name(name) => SelectTerm::Name(name.as_str()),
                })
                .collect(),
            PySelectIndices::Slice(bounds) => {
                slice_select_terms(*bounds, cardinality).map_err(PyValueError::new_err)?
            }
        };
        resolve_select_terms(&terms, layout, cardinality).map_err(PyValueError::new_err)
    }
}

// ============================================================================
// Expression Base Class
// ============================================================================

//  @pyi-doc:Expression:python/vassi/postural_features/expressions/__init__.pyi
/// Base class of all expressions.
#[pyclass(from_py_object, name = "Expression", subclass)]
#[derive(Clone, Debug)]
pub struct PyExpression {
    pub(crate) node: Arc<LogicalNode>,
    pub(crate) layout: Option<Arc<Layout>>,
}

#[pymethods]
impl PyExpression {
    //  @pyi-doc:Expression.cardinality:python/vassi/postural_features/expressions/__init__.pyi
    /// Number of output features.
    #[getter]
    fn cardinality(&self) -> usize {
        self.node.cardinality()
    }

    //  @pyi-doc:Expression.names:python/vassi/postural_features/expressions/__init__.pyi
    /// Return the names of the output features, one per feature.
    #[pyo3(signature = (*, depth=0, max_args=4, max_reduce_args=4))]
    fn names(
        &self,
        depth: Option<i64>,
        max_args: i64,
        max_reduce_args: i64,
    ) -> PyResult<Vec<String>> {
        let (depth, max_args, max_reduce_args) = name_limits(depth, max_args, max_reduce_args)?;
        let result = match depth {
            Some(0) => names::derive_names(&self.node, max_args, max_reduce_args),
            Some(n) => names::derive_names_at_depth(&self.node, n, max_args, max_reduce_args),
            None => names::derive_expanded_names(&self.node, max_args, max_reduce_args),
        };
        result.map_err(pyo3::exceptions::PyValueError::new_err)
    }

    //  @pyi-doc:Expression.compile:python/vassi/postural_features/expressions/__init__.pyi
    /// Compile this expression into a kernel.
    #[pyo3(signature = ())]
    fn compile(slf: &Bound<'_, Self>) -> PyResult<Py<PyAny>> {
        let expr = slf.borrow();
        if slf.is_instance_of::<PyStaticExpression>() {
            Ok(compile_static_node(&expr.node)?.into_any())
        } else {
            Ok(compile_node(&expr.node)?.into_any())
        }
    }

    //  @pyi-doc:Expression.define:python/vassi/postural_features/expressions/__init__.pyi
    /// Give this expression a name that is shown in the names of its features.
    #[pyo3(signature = (name,))]
    fn define(slf: &Bound<'_, Self>, name: String) -> PyResult<Py<PyAny>> {
        let (node, layout) = {
            let expr = slf.borrow();
            build_define_node(&expr.node, &expr.layout, name)
        };
        rewrap_like(slf.as_any(), node, layout)
    }

    //  @pyi-doc:Expression.absolute:python/vassi/postural_features/expressions/__init__.pyi
    /// Take the absolute value of all or of selected features or components.
    #[pyo3(signature = (indices=None, *, dim=0))]
    fn absolute(
        slf: &Bound<'_, Self>,
        indices: Option<Vec<i128>>,
        dim: i64,
    ) -> PyResult<Py<PyAny>> {
        let dim: usize = int_at_least("dim", 0, dim)?;
        if dim == 1 && is_scalar_leaf(slf.as_any()) {
            return Err(PyValueError::new_err(ABSOLUTE_DIM_OF_SCALAR));
        }
        // The entries keep their positions.
        let (node, layout) = {
            let expr = slf.borrow();
            let node =
                LogicalNode::absolute_from_written(Arc::clone(&expr.node), indices.as_deref(), dim)
                    .map_err(PyValueError::new_err)?;
            (node, expr.layout.clone())
        };
        rewrap_like(slf.as_any(), node, layout)
    }

    //  @pyi-doc:Expression.fill_non_finite:python/vassi/postural_features/expressions/__init__.pyi
    /// Replace NaN and infinite values with a finite number.
    #[pyo3(signature = (value,))]
    fn fill_non_finite(slf: &Bound<'_, Self>, value: f64) -> PyResult<Py<PyAny>> {
        // The entries keep their positions.
        let (node, layout) = {
            let expr = slf.borrow();
            let node = LogicalNode::fill_non_finite(Arc::clone(&expr.node), value)
                .map_err(PyValueError::new_err)?;
            (node, expr.layout.clone())
        };
        rewrap_like(slf.as_any(), node, layout)
    }
}

/// Whether `slf` is a Scalar, ShiftedScalar or StaticScalar.
fn is_scalar_leaf(slf: &Bound<'_, PyAny>) -> bool {
    slf.is_instance_of::<Scalar>()
        || slf.is_instance_of::<ShiftedScalar>()
        || slf.is_instance_of::<StaticScalar>()
}

/// An expression of the class of `slf`, for the base class methods that return `Self`.
fn rewrap_like(
    slf: &Bound<'_, PyAny>,
    node: Arc<LogicalNode>,
    layout: Option<Arc<Layout>>,
) -> PyResult<Py<PyAny>> {
    if slf.cast::<Point>().is_ok() {
        Ok(wrap_leaf::<Point>(node, layout)?.into_any())
    } else if slf.cast::<Vector>().is_ok() {
        Ok(wrap_leaf::<Vector>(node, layout)?.into_any())
    } else if slf.cast::<Scalar>().is_ok() {
        Ok(wrap_leaf::<Scalar>(node, layout)?.into_any())
    } else if slf.cast::<ShiftedPoint>().is_ok() {
        Ok(wrap_leaf::<ShiftedPoint>(node, layout)?.into_any())
    } else if slf.cast::<ShiftedVector>().is_ok() {
        Ok(wrap_leaf::<ShiftedVector>(node, layout)?.into_any())
    } else if slf.cast::<ShiftedScalar>().is_ok() {
        Ok(wrap_leaf::<ShiftedScalar>(node, layout)?.into_any())
    } else if slf.cast::<StaticPoint>().is_ok() {
        Ok(wrap_leaf::<StaticPoint>(node, layout)?.into_any())
    } else if slf.cast::<StaticVector>().is_ok() {
        Ok(wrap_leaf::<StaticVector>(node, layout)?.into_any())
    } else if slf.cast::<StaticScalar>().is_ok() {
        Ok(wrap_leaf::<StaticScalar>(node, layout)?.into_any())
    } else {
        Err(PyTypeError::new_err(
            "expression is not a concrete leaf type",
        ))
    }
}

fn build_define_node(
    node: &Arc<LogicalNode>,
    layout: &Option<Arc<Layout>>,
    name: String,
) -> (Arc<LogicalNode>, Option<Arc<Layout>>) {
    let new_node = Arc::new(LogicalNode::Named {
        parent: Arc::clone(node),
        name,
    });
    (new_node, layout.clone())
}

// ============================================================================
// ShiftedExpression Base Class
// ============================================================================

//  @pyi-doc:ShiftedExpression:python/vassi/postural_features/expressions/__init__.pyi
/// Base class of temporal expressions with a shift in time.
#[pyclass(from_py_object, name = "ShiftedExpression", extends=PyExpression, subclass)]
#[derive(Clone, Debug)]
pub struct PyShiftedExpression;

#[pymethods]
impl PyShiftedExpression {
    //  @pyi-doc:ShiftedExpression.finalize_shift:python/vassi/postural_features/expressions/__init__.pyi
    /// Fill the values that a shift reads outside the series.
    #[pyo3(signature = (fill,))]
    fn finalize_shift(slf: &Bound<'_, Self>, fill: FillMode) -> PyResult<Py<PyAny>> {
        // The entries keep their positions.
        let (node, layout) = {
            let expr = slf.borrow().into_super();
            (
                Arc::new(LogicalNode::finalize_shift(Arc::clone(&expr.node), fill)),
                expr.layout.clone(),
            )
        };
        let any = slf.as_any();
        if any.is_instance_of::<ShiftedPoint>() {
            Ok(wrap_leaf::<Point>(node, layout)?.into_any())
        } else if any.is_instance_of::<ShiftedVector>() {
            Ok(wrap_leaf::<Vector>(node, layout)?.into_any())
        } else if any.is_instance_of::<ShiftedScalar>() {
            Ok(wrap_leaf::<Scalar>(node, layout)?.into_any())
        } else {
            Err(PyTypeError::new_err(
                "expression is not a concrete shifted leaf type",
            ))
        }
    }
}

// ============================================================================
// UnshiftedExpression Base Class
// ============================================================================

//  @pyi-doc:UnshiftedExpression:python/vassi/postural_features/expressions/__init__.pyi
/// Base class of temporal expressions without a shift in time.
#[pyclass(from_py_object, name = "UnshiftedExpression", extends=PyExpression, subclass)]
#[derive(Clone, Debug)]
pub struct PyUnshiftedExpression;

#[pymethods]
impl PyUnshiftedExpression {
    //  @pyi-doc:UnshiftedExpression.cache:python/vassi/postural_features/expressions/__init__.pyi
    /// Cache this expression for reuse within the same kernel.
    #[pyo3(signature = (name,))]
    fn cache(slf: &Bound<'_, Self>, name: &str) -> PyResult<Py<PyAny>> {
        let (node, layout) = {
            let expr = slf.borrow().into_super();
            (make_cache_node(&expr.node, name)?, expr.layout.clone())
        };
        rewrap_like(slf.as_any(), node, layout)
    }
}

// ============================================================================
// StaticExpression Base Class
// ============================================================================

//  @pyi-doc:StaticExpression:python/vassi/postural_features/expressions/__init__.pyi
/// Base class of static expressions.
#[pyclass(from_py_object, name = "StaticExpression", extends=PyExpression, subclass)]
#[derive(Clone, Debug)]
pub struct PyStaticExpression;

#[pymethods]
impl PyStaticExpression {
    //  @pyi-doc:StaticExpression.cache:python/vassi/postural_features/expressions/__init__.pyi
    /// Cache this expression for reuse within the same kernel.
    #[pyo3(signature = (name,))]
    fn cache(slf: &Bound<'_, Self>, name: &str) -> PyResult<Py<PyAny>> {
        let (node, layout) = {
            let expr = slf.borrow().into_super();
            (make_cache_node(&expr.node, name)?, expr.layout.clone())
        };
        rewrap_like(slf.as_any(), node, layout)
    }
}

// ============================================================================
// Helper functions for shifted operations
// ============================================================================

fn make_divide_dt(node: Arc<LogicalNode>) -> LogicalNode {
    let time_delta = LogicalNode::time_delta(Arc::clone(&node));
    let cardinality = node.cardinality();
    LogicalNode::BinaryOp {
        op: OpType::Div,
        left: node,
        right: Arc::new(time_delta),
        mode: BroadcastMode::ElementWise,
        cardinality,
    }
}

fn make_shift(
    node: &Arc<LogicalNode>,
    layout: &Option<Arc<crate::layout::Layout>>,
    shifts: Vec<i32>,
    cross: bool,
) -> PyResult<(Arc<LogicalNode>, Option<Arc<crate::layout::Layout>>)> {
    let node = Arc::clone(node)
        .shift(shifts, BroadcastMode::from(cross))
        .map_err(cardinality_err)?;
    let layout = layout_over(layout.clone(), node.cardinality());
    Ok((node, layout))
}

/// The layout of the receiver, for a constant as the other operand. The features
/// of two expressions belong to neither layout.
fn layout_past_constant(
    receiver: &PyExpression,
    other_is_constant: bool,
) -> Option<Arc<crate::layout::Layout>> {
    if other_is_constant {
        receiver.layout.clone()
    } else {
        None
    }
}

fn make_binary_op(
    receiver: &PyExpression,
    other_node: Arc<LogicalNode>,
    is_float: bool,
    cross: Option<bool>,
    op: OpType,
) -> PyResult<(Arc<LogicalNode>, Option<Arc<crate::layout::Layout>>)> {
    let mode = Python::attach(|py| resolve_cross_mode(is_float, cross, py))?;
    let node = LogicalNode::binary_op(op, Arc::clone(&receiver.node), other_node, mode)
        .map_err(cardinality_err)?;
    Ok((Arc::new(node), layout_past_constant(receiver, is_float)))
}

fn make_unary_reduce(self_node: &Arc<LogicalNode>, op: ReduceOp) -> Arc<LogicalNode> {
    Arc::new(LogicalNode::reduce(Arc::clone(self_node), op))
}

/// A binary reduction. `cross` is required unless `is_float` is true.
fn make_binary_reduce(
    receiver: &PyExpression,
    other_node: Arc<LogicalNode>,
    is_float: bool,
    cross: Option<bool>,
    op: ReduceOp,
) -> PyResult<(Arc<LogicalNode>, Option<Arc<crate::layout::Layout>>)> {
    let mode = Python::attach(|py| resolve_cross_mode(is_float, cross, py))?;
    let node = LogicalNode::binary_reduce(op, Arc::clone(&receiver.node), other_node, mode)
        .map_err(cardinality_err)?;
    Ok((Arc::new(node), layout_past_constant(receiver, is_float)))
}

/// Without `other`, min, max and mean have no pairs that `cross` could make.
fn refuse_cross_without_other(cross: Option<bool>) -> PyResult<()> {
    match cross {
        Some(_) => Err(PyValueError::new_err(
            "cross is only allowed together with other",
        )),
        None => Ok(()),
    }
}

/// The other operand of a binary reduction.
trait ScalarOperand {
    fn is_float(&self) -> bool;
    fn into_node(self) -> Arc<LogicalNode>;
}

/// min, max or mean: without `other` over the features of the receiver, and with it
/// over pairs of features.
fn reduce_op_helper<T: ScalarOperand>(
    receiver: &PyExpression,
    other: Option<T>,
    cross: Option<bool>,
    op: ReduceOp,
) -> PyResult<(Arc<LogicalNode>, Option<Arc<crate::layout::Layout>>)> {
    match other {
        None => {
            refuse_cross_without_other(cross)?;
            // The one feature is none of the entries.
            Ok((make_unary_reduce(&receiver.node, op), None))
        }
        Some(other_scalar) => {
            let is_float = other_scalar.is_float();
            make_binary_reduce(receiver, other_scalar.into_node(), is_float, cross, op)
        }
    }
}

/// One of the nine classes, and how to make one of an expression.
pub(super) trait LeafExpression: PyClass {
    fn initializer(expr: PyExpression) -> PyClassInitializer<Self>;
}

macro_rules! leaf_expressions {
    ($($leaf:ident under $marker:ident),+ $(,)?) => {
        $(impl LeafExpression for $leaf {
            fn initializer(expr: PyExpression) -> PyClassInitializer<Self> {
                PyClassInitializer::from(expr)
                    .add_subclass($marker)
                    .add_subclass(Self)
            }
        })+
    };
}

leaf_expressions! {
    Point under PyUnshiftedExpression,
    Vector under PyUnshiftedExpression,
    Scalar under PyUnshiftedExpression,
    ShiftedPoint under PyShiftedExpression,
    ShiftedVector under PyShiftedExpression,
    ShiftedScalar under PyShiftedExpression,
    StaticPoint under PyStaticExpression,
    StaticVector under PyStaticExpression,
    StaticScalar under PyStaticExpression,
}

/// Make an expression of a node and the layout of its features.
///
/// The layout stays where the result has one feature per entry, in the order of
/// the entries, and no second expression is involved. All other results have
/// `None`.
///
/// `magnitude`, `gradient`, `velocity`, `speed`, `angular_change`,
/// `angular_speed` and `angular_velocity` also pass `None`, and the config
/// interpreter drops the layout for the same seven.
fn wrap_leaf<T: LeafExpression>(
    node: Arc<LogicalNode>,
    layout: Option<Arc<Layout>>,
) -> PyResult<Py<T>> {
    Python::attach(|py| Py::new(py, T::initializer(PyExpression { node, layout })))
}

/// The result of `select`, with the layout narrowed to the entries it kept.
fn select_leaf<T: LeafExpression>(
    expr: &PyExpression,
    indices: PySelectIndices,
) -> PyResult<Py<T>> {
    let resolved = indices.resolve(expr.layout.as_deref(), expr.node.cardinality())?;
    let layout = select_sub_layout(expr.layout.as_deref(), &resolved);
    let node = Arc::clone(&expr.node)
        .select(resolved)
        .map_err(cardinality_err)?;
    wrap_leaf(node, layout)
}

/// Make the reference of a `cached_*` function.
///
/// `referencer` is that function. It gives the number of values per feature and
/// the name for an error message. The compiler compares both, and the cardinality,
/// with the `cache()` of that name.
pub(super) fn cache_load_expression<T: LeafExpression>(
    name: &str,
    cardinality: PyIntOrLayout<'_>,
    referencer: CacheReferencer,
) -> PyResult<Py<T>> {
    if name.is_empty() {
        return Err(PyValueError::new_err("cache name must not be empty"));
    }
    let layout = cardinality.layout();
    let cardinality = cardinality.cardinality();
    if cardinality < 1 {
        return Err(PyValueError::new_err(below_minimum(
            "cardinality",
            1,
            cardinality,
        )));
    }
    let node = Arc::new(LogicalNode::CacheLoad {
        name: name.to_string(),
        cardinality,
        referencer,
    });
    wrap_leaf(node, layout)
}

fn wrap_scalar(node: Arc<LogicalNode>) -> PyResult<Py<Scalar>> {
    wrap_leaf(node, None)
}

fn wrap_shifted_scalar(node: Arc<LogicalNode>) -> PyResult<Py<ShiftedScalar>> {
    wrap_leaf(node, None)
}

fn wrap_vector(node: Arc<LogicalNode>) -> PyResult<Py<Vector>> {
    wrap_leaf(node, None)
}

fn wrap_shifted_vector(node: Arc<LogicalNode>) -> PyResult<Py<ShiftedVector>> {
    wrap_leaf(node, None)
}

fn wrap_static_scalar(node: Arc<LogicalNode>) -> PyResult<Py<StaticScalar>> {
    wrap_leaf(node, None)
}

fn wrap_static_vector(node: Arc<LogicalNode>) -> PyResult<Py<StaticVector>> {
    wrap_leaf(node, None)
}

/// A scalar of the class that fits the flags.
pub(crate) fn wrap_dynamic_scalar(
    node: Arc<LogicalNode>,
    is_shifted: bool,
    is_static: bool,
    layout: Option<Arc<crate::layout::Layout>>,
) -> PyResult<Py<PyAny>> {
    if is_shifted {
        Ok(wrap_leaf::<ShiftedScalar>(node, layout)?.into_any())
    } else if is_static {
        Ok(wrap_leaf::<StaticScalar>(node, layout)?.into_any())
    } else {
        Ok(wrap_leaf::<Scalar>(node, layout)?.into_any())
    }
}

/// A vector of the class that fits the flags.
pub(crate) fn wrap_dynamic_vector(
    node: Arc<LogicalNode>,
    is_shifted: bool,
    is_static: bool,
    layout: Option<Arc<crate::layout::Layout>>,
) -> PyResult<Py<PyAny>> {
    if is_shifted {
        Ok(wrap_leaf::<ShiftedVector>(node, layout)?.into_any())
    } else if is_static {
        Ok(wrap_leaf::<StaticVector>(node, layout)?.into_any())
    } else {
        Ok(wrap_leaf::<Vector>(node, layout)?.into_any())
    }
}

/// A point of the class that fits the flags, with the layout of its source.
pub(crate) fn wrap_dynamic_point(
    node: Arc<LogicalNode>,
    layout: Option<Arc<Layout>>,
    is_shifted: bool,
    is_static: bool,
) -> PyResult<Py<PyAny>> {
    if is_shifted {
        Ok(wrap_leaf::<ShiftedPoint>(node, layout)?.into_any())
    } else if is_static {
        Ok(wrap_leaf::<StaticPoint>(node, layout)?.into_any())
    } else {
        Ok(wrap_leaf::<Point>(node, layout)?.into_any())
    }
}

fn make_cache_node(parent: &Arc<LogicalNode>, name: &str) -> PyResult<Arc<LogicalNode>> {
    if name.is_empty() {
        return Err(PyValueError::new_err("cache name must not be empty"));
    }
    Ok(Arc::new(LogicalNode::Cache {
        parent: Arc::clone(parent),
        name: name.to_string(),
    }))
}

// ============================================================================
// Union types for mixed temporal/static operations
// ============================================================================

operand_classes!(
    PyVectorOrStaticVector,
    "Vector or StaticVector",
    Static(PyRef<'py, StaticVector>),
    Temporal(PyRef<'py, Vector>),
);

impl PyVectorOrStaticVector<'_> {
    fn into_node(self) -> Arc<LogicalNode> {
        match self {
            PyVectorOrStaticVector::Static(v) => Arc::clone(&v.into_super().into_super().node),
            PyVectorOrStaticVector::Temporal(v) => Arc::clone(&v.into_super().into_super().node),
        }
    }
}

operand_classes!(
    PyAnyVector,
    "Vector, ShiftedVector or StaticVector",
    Shifted(PyRef<'py, ShiftedVector>),
    Temporal(PyRef<'py, Vector>),
    Static(PyRef<'py, StaticVector>),
);

impl PyAnyVector<'_> {
    fn into_node(self) -> Arc<LogicalNode> {
        match self {
            PyAnyVector::Shifted(v) => Arc::clone(&v.into_super().into_super().node),
            PyAnyVector::Temporal(v) => Arc::clone(&v.into_super().into_super().node),
            PyAnyVector::Static(v) => Arc::clone(&v.into_super().into_super().node),
        }
    }
}

operand_classes!(
    PyScalarOrStaticScalarOrFloat,
    "Scalar, StaticScalar or float",
    Static(PyRef<'py, StaticScalar>),
    Temporal(PyRef<'py, Scalar>),
    Float(f64),
);

impl PyScalarOrStaticScalarOrFloat<'_> {
    fn into_node(self) -> Arc<LogicalNode> {
        match self {
            PyScalarOrStaticScalarOrFloat::Static(s) => {
                Arc::clone(&s.into_super().into_super().node)
            }
            PyScalarOrStaticScalarOrFloat::Temporal(s) => {
                Arc::clone(&s.into_super().into_super().node)
            }
            PyScalarOrStaticScalarOrFloat::Float(v) => Arc::new(LogicalNode::Constant(v)),
        }
    }

    fn is_float(&self) -> bool {
        matches!(self, PyScalarOrStaticScalarOrFloat::Float(_))
    }

    fn is_static(&self) -> bool {
        matches!(
            self,
            PyScalarOrStaticScalarOrFloat::Static(_) | PyScalarOrStaticScalarOrFloat::Float(_)
        )
    }
}

impl ScalarOperand for PyScalarOrStaticScalarOrFloat<'_> {
    fn is_float(&self) -> bool {
        self.is_float()
    }
    fn into_node(self) -> Arc<LogicalNode> {
        self.into_node()
    }
}

operand_classes!(
    PyAnyScalarOrFloat,
    "Scalar, ShiftedScalar, StaticScalar or float",
    Shifted(PyRef<'py, ShiftedScalar>),
    Temporal(PyRef<'py, Scalar>),
    Static(PyRef<'py, StaticScalar>),
    Float(f64),
);

impl PyAnyScalarOrFloat<'_> {
    fn into_node(self) -> Arc<LogicalNode> {
        match self {
            PyAnyScalarOrFloat::Shifted(s) => Arc::clone(&s.into_super().into_super().node),
            PyAnyScalarOrFloat::Temporal(s) => Arc::clone(&s.into_super().into_super().node),
            PyAnyScalarOrFloat::Static(s) => Arc::clone(&s.into_super().into_super().node),
            PyAnyScalarOrFloat::Float(v) => Arc::new(LogicalNode::Constant(v)),
        }
    }

    fn is_float(&self) -> bool {
        matches!(self, PyAnyScalarOrFloat::Float(_))
    }
}

impl ScalarOperand for PyAnyScalarOrFloat<'_> {
    fn is_float(&self) -> bool {
        self.is_float()
    }
    fn into_node(self) -> Arc<LogicalNode> {
        self.into_node()
    }
}

operand_classes!(
    PyStaticVectorOrAny,
    "Vector, ShiftedVector or StaticVector",
    Shifted(PyRef<'py, ShiftedVector>),
    Temporal(PyRef<'py, Vector>),
    Static(PyRef<'py, StaticVector>),
);

impl<'py> PyStaticVectorOrAny<'py> {
    fn into_node(self) -> Arc<LogicalNode> {
        match self {
            PyStaticVectorOrAny::Shifted(v) => Arc::clone(&v.into_super().into_super().node),
            PyStaticVectorOrAny::Temporal(v) => Arc::clone(&v.into_super().into_super().node),
            PyStaticVectorOrAny::Static(v) => Arc::clone(&v.into_super().into_super().node),
        }
    }

    fn is_static(&self) -> bool {
        matches!(self, PyStaticVectorOrAny::Static(_))
    }

    fn is_shifted(&self) -> bool {
        matches!(self, PyStaticVectorOrAny::Shifted(_))
    }
}

operand_classes!(
    PyStaticScalarOrAny,
    "Scalar, ShiftedScalar, StaticScalar or float",
    Shifted(PyRef<'py, ShiftedScalar>),
    Temporal(PyRef<'py, Scalar>),
    Static(PyRef<'py, StaticScalar>),
    Float(f64),
);

impl<'py> PyStaticScalarOrAny<'py> {
    fn into_node(self) -> Arc<LogicalNode> {
        match self {
            PyStaticScalarOrAny::Shifted(s) => Arc::clone(&s.into_super().into_super().node),
            PyStaticScalarOrAny::Temporal(s) => Arc::clone(&s.into_super().into_super().node),
            PyStaticScalarOrAny::Static(s) => Arc::clone(&s.into_super().into_super().node),
            PyStaticScalarOrAny::Float(v) => Arc::new(LogicalNode::Constant(v)),
        }
    }

    fn is_static(&self) -> bool {
        matches!(
            self,
            PyStaticScalarOrAny::Static(_) | PyStaticScalarOrAny::Float(_)
        )
    }

    fn is_shifted(&self) -> bool {
        matches!(self, PyStaticScalarOrAny::Shifted(_))
    }

    fn is_float(&self) -> bool {
        matches!(self, PyStaticScalarOrAny::Float(_))
    }
}

/// min, max or mean of a StaticScalar: static without `other`, and of the class of
/// `other` with it.
fn static_reduce_op_helper(
    receiver: &PyExpression,
    other: Option<PyStaticScalarOrAny<'_>>,
    cross: Option<bool>,
    op: ReduceOp,
) -> PyResult<Py<PyAny>> {
    match other {
        None => {
            refuse_cross_without_other(cross)?;
            let node = make_unary_reduce(&receiver.node, op);
            wrap_static_scalar(node).map(|p| p.into_any())
        }
        Some(other_scalar) => {
            let is_static = other_scalar.is_static();
            let is_shifted = other_scalar.is_shifted();
            let is_float = other_scalar.is_float();
            let (node, layout) =
                make_binary_reduce(receiver, other_scalar.into_node(), is_float, cross, op)?;
            wrap_dynamic_scalar(node, is_shifted, is_static, layout)
        }
    }
}

// ============================================================================
// Compile helpers
// ============================================================================

/// The message of a failed build.
///
/// `Display` explains the error, for example that `.cache()` is missing for a
/// name. A Rust test checks the message here, where no Python interpreter runs.
fn kernel_build_message(err: &KernelBuildError) -> String {
    format!("Compilation failed: {err}")
}

fn kernel_build_err(err: KernelBuildError) -> PyErr {
    let message = kernel_build_message(&err);
    match err {
        KernelBuildError::Depth(_) => PyValueError::new_err(message),
        _ => PyRuntimeError::new_err(message),
    }
}

fn compile_static_node(node: &LogicalNode) -> PyResult<Py<PyStaticKernel>> {
    let kernel: StaticKernel = build_kernel(Arc::new(node.clone())).map_err(kernel_build_err)?;
    Python::attach(|py| Py::new(py, PyStaticKernel::new(kernel)))
}

fn compile_node(node: &LogicalNode) -> PyResult<Py<PyKernel>> {
    let kernel: Kernel = build_kernel(Arc::new(node.clone())).map_err(kernel_build_err)?;
    Python::attach(|py| Py::new(py, PyKernel::new(kernel)))
}

#[cfg(test)]
mod tests {
    use super::kernel_build_message;
    use crate::kernel::CompileError;
    use crate::kernel::build::KernelBuildError;
    use crate::kernel::jit::JitError;
    use crate::physical::{ShiftArityMismatch, SlotKind, SlotOverflow};

    /// The message explains the error, as in
    /// `jit_error_reports_its_explanation_not_its_debug_form` of
    /// `src/config/compile.rs`.
    #[test]
    fn a_lowering_failure_reports_its_explanation_not_its_debug_form() {
        let message = kernel_build_message(&KernelBuildError::Compile(
            CompileError::DuplicateCacheName("c".to_string()),
        ));

        assert!(
            message.starts_with("Compilation failed: "),
            "expected the lowering prefix, got: {message}"
        );
        assert!(
            message.contains("cache names must be unique"),
            "expected the explanation, got: {message}"
        );
        assert!(
            !message.contains("DuplicateCacheName"),
            "expected no Rust variant name, got: {message}"
        );
    }

    #[test]
    fn a_jit_failure_reports_its_explanation_not_its_debug_form() {
        let message = kernel_build_message(&KernelBuildError::Jit(JitError::TooManySlots(
            SlotOverflow {
                kind: SlotKind::Load,
            },
        )));

        assert!(
            message.starts_with("Compilation failed: "),
            "expected the native-code prefix, got: {message}"
        );
        assert!(
            message.contains("too many loads"),
            "expected the explanation, got: {message}"
        );
        assert!(
            !message.contains("TooManySlots"),
            "expected no Rust variant name, got: {message}"
        );
    }

    #[test]
    fn an_unresolvable_shift_reports_its_explanation_not_its_debug_form() {
        let message = kernel_build_message(&KernelBuildError::Jit(JitError::UnresolvableShift(
            ShiftArityMismatch {
                source: "pose".to_string(),
                offsets: vec![-1, -2, -3],
                available: 1,
                requested: 1,
            },
        )));

        assert!(
            message.starts_with("Compilation failed: "),
            "expected the native-code prefix, got: {message}"
        );
        assert!(
            message.contains("read of 'pose'") && message.contains("shift by [-1, -2, -3]"),
            "expected the read and the offsets, got: {message}"
        );
        assert!(
            !message.contains("ShiftArityMismatch"),
            "expected no Rust variant name, got: {message}"
        );
    }

    /// An error of the lowering has the prefix of the lowering, once.
    ///
    /// A shift of a shift finds the mismatch before any native code is generated.
    #[test]
    fn a_lowering_time_unresolvable_shift_carries_one_prefix() {
        let message = kernel_build_message(&KernelBuildError::Compile(
            CompileError::UnresolvableShift(ShiftArityMismatch {
                source: "pose".to_string(),
                offsets: vec![-1, -2, -3],
                available: 1,
                requested: 1,
            }),
        ));

        assert!(
            message.starts_with("Compilation failed: The read of 'pose'"),
            "expected the lowering prefix and then the explanation, got: {message}"
        );
        assert!(
            !message.contains("JIT"),
            "expected no native-code stage to be named, got: {message}"
        );
        assert!(
            !message.contains("ShiftArityMismatch"),
            "expected no Rust variant name, got: {message}"
        );
    }
}
