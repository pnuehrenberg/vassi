//! Python bindings for the functions in `common`.

use std::sync::Arc;

use pyo3::prelude::*;

use crate::builder::ExprBuilder;
use crate::common;
use crate::primitives::{BroadcastMode, FillMode, GradientMode};
use crate::types::{Point, Scalar as ScalarType, Temporal, Unshifted, Vector};

use super::expr::{
    Point as PyPoint, PyUnshiftedExpression, ShiftedPoint as PyShiftedPoint,
    ShiftedScalar as PyShiftedScalar, ShiftedVector, StaticPoint as PyStaticPoint,
    StaticScalar as PyStaticScalar, StaticVector as PyStaticVector, Vector as PyVector,
    wrap_dynamic_point, wrap_dynamic_scalar, wrap_dynamic_vector,
};
use super::expr::{PyExpression, Scalar};
use super::int_at_least;

// ============================================================================
// Helper: classify expression "kind" for runtime return type dispatch
// ============================================================================

/// Whether an expression is static, temporal or shifted.
#[derive(Clone, Copy, Debug)]
pub(crate) enum ExprKind {
    Static,
    Temporal,
    Shifted,
}

/// The kind of a result: static if all operands are, shifted if one is, and temporal
/// otherwise.
fn combine_kinds(kinds: &[ExprKind]) -> ExprKind {
    if kinds.iter().any(|k| matches!(k, ExprKind::Shifted)) {
        ExprKind::Shifted
    } else if kinds.iter().all(|k| matches!(k, ExprKind::Static)) {
        ExprKind::Static
    } else {
        ExprKind::Temporal
    }
}

// ============================================================================
// Extract helpers
// ============================================================================

/// The node, the layout and the kind of an expression of one of three classes.
macro_rules! extract_expression_node {
    ($obj:expr, $shifted:ty, $temporal:ty, $static_:ty, $label:expr) => {{
        if let Ok(s) = $obj.cast::<$shifted>() {
            let base = s.borrow().into_super().into_super();
            return Ok((
                Arc::clone(&base.node),
                base.layout.clone(),
                ExprKind::Shifted,
            ));
        }
        if let Ok(t) = $obj.cast::<$temporal>() {
            let base = t.borrow().into_super().into_super();
            return Ok((
                Arc::clone(&base.node),
                base.layout.clone(),
                ExprKind::Temporal,
            ));
        }
        if let Ok(s) = $obj.cast::<$static_>() {
            let base = s.borrow().into_super().into_super();
            return Ok((
                Arc::clone(&base.node),
                base.layout.clone(),
                ExprKind::Static,
            ));
        }
        Err(pyo3::exceptions::PyTypeError::new_err(format!(
            "Expected {}, got {}",
            $label,
            $obj.get_type().name()?
        )))
    }};
}

fn extract_point_node(
    obj: &Bound<'_, PyAny>,
) -> PyResult<(
    Arc<crate::logical::LogicalNode>,
    Option<Arc<crate::layout::Layout>>,
    ExprKind,
)> {
    extract_expression_node!(
        obj,
        PyShiftedPoint,
        PyPoint,
        PyStaticPoint,
        "Point, ShiftedPoint, or StaticPoint"
    )
}

fn extract_vector_node(
    obj: &Bound<'_, PyAny>,
) -> PyResult<(
    Arc<crate::logical::LogicalNode>,
    Option<Arc<crate::layout::Layout>>,
    ExprKind,
)> {
    extract_expression_node!(
        obj,
        ShiftedVector,
        PyVector,
        PyStaticVector,
        "Vector, ShiftedVector, or StaticVector"
    )
}

fn extract_scalar_node(
    obj: &Bound<'_, PyAny>,
) -> PyResult<(
    Arc<crate::logical::LogicalNode>,
    Option<Arc<crate::layout::Layout>>,
    ExprKind,
)> {
    extract_expression_node!(
        obj,
        PyShiftedScalar,
        Scalar,
        PyStaticScalar,
        "Scalar, ShiftedScalar, or StaticScalar"
    )
}

// ============================================================================
// Segment class hierarchy
// ============================================================================

//  @pyi-doc:BaseSegment:python/vassi/postural_features/common/__init__.pyi
/// Directed line segments from one set of points to another.
#[pyclass(subclass, from_py_object, name = "BaseSegment")]
#[derive(Clone, Debug)]
pub struct PyBaseSegment {
    pub(crate) from_node: Arc<crate::logical::LogicalNode>,
    pub(crate) to_node: Arc<crate::logical::LogicalNode>,
    pub(crate) direction_node: Arc<crate::logical::LogicalNode>,
    pub(crate) from_layout: Option<Arc<crate::layout::Layout>>,
    pub(crate) to_layout: Option<Arc<crate::layout::Layout>>,
    pub(crate) from_kind: ExprKind,
    pub(crate) to_kind: ExprKind,
    pub(crate) cross: bool,
}

#[pymethods]
impl PyBaseSegment {
    //  @pyi-doc:Segment.direction:python/vassi/postural_features/common/__init__.pyi
    //  @pyi-doc:ShiftedSegment.direction:python/vassi/postural_features/common/__init__.pyi
    //  @pyi-doc:StaticSegment.direction:python/vassi/postural_features/common/__init__.pyi
    /// Compute the unit vectors that point from origin to target.
    fn direction(&self) -> PyResult<Py<PyAny>> {
        let (s, st) = kind_flags(self.segment_kind());
        let displacement: ExprBuilder<Vector, Unshifted, Temporal> =
            ExprBuilder::from_parts(self.direction_node.clone(), None);
        wrap_dynamic_vector(common::unit_direction(&displacement).n(), s, st, None)
    }

    //  @pyi-doc:BaseSegment.origin:python/vassi/postural_features/common/__init__.pyi
    /// Points at which the segments start, as passed to segment().
    #[getter]
    fn origin(&self) -> PyResult<Py<PyAny>> {
        let (s, st) = kind_flags(self.from_kind);
        wrap_dynamic_point(self.from_node.clone(), self.from_layout.clone(), s, st)
    }

    //  @pyi-doc:BaseSegment.target:python/vassi/postural_features/common/__init__.pyi
    /// Points at which the segments end, as passed to segment().
    #[getter]
    fn target(&self) -> PyResult<Py<PyAny>> {
        let (s, st) = kind_flags(self.to_kind);
        wrap_dynamic_point(self.to_node.clone(), self.to_layout.clone(), s, st)
    }

    //  @pyi-doc:Segment.magnitude:python/vassi/postural_features/common/__init__.pyi
    //  @pyi-doc:ShiftedSegment.magnitude:python/vassi/postural_features/common/__init__.pyi
    //  @pyi-doc:StaticSegment.magnitude:python/vassi/postural_features/common/__init__.pyi
    /// Compute the length of the segments, the distance from origin to target.
    fn magnitude(&self) -> PyResult<Py<PyAny>> {
        let mag_node = Arc::new(crate::logical::LogicalNode::Magnitude(
            self.direction_node.clone(),
        ));
        let (s, st) = kind_flags(self.segment_kind());
        wrap_dynamic_scalar(mag_node, s, st, None)
    }

    //  @pyi-doc:BaseSegment.cardinality:python/vassi/postural_features/common/__init__.pyi
    /// Number of segments, the cardinality (number of output features) of their direction and magnitude.
    #[getter]
    fn cardinality(&self) -> usize {
        self.direction_node.cardinality()
    }
}

impl PyBaseSegment {
    /// The kind of the segment.
    fn segment_kind(&self) -> ExprKind {
        combine_kinds(&[self.from_kind, self.to_kind])
    }
}

//  @pyi-doc:Segment:python/vassi/postural_features/common/__init__.pyi
/// Directed segments with at least one endpoint that changes over time.
#[pyclass(extends = PyBaseSegment, name = "Segment")]
pub struct PySegment;

//  @pyi-doc:ShiftedSegment:python/vassi/postural_features/common/__init__.pyi
/// Directed segments with at least one endpoint that is read at another timestamp.
#[pyclass(extends = PyBaseSegment, name = "ShiftedSegment")]
pub struct PyShiftedSegment;

//  @pyi-doc:StaticSegment:python/vassi/postural_features/common/__init__.pyi
/// Directed segments between static points.
#[pyclass(extends = PyBaseSegment, name = "StaticSegment")]
pub struct PyStaticSegment;

// ============================================================================
// segment
// ============================================================================

//  @pyi-doc:segment:python/vassi/postural_features/common/__init__.pyi
/// Build directed line segments from one set of points to another.
#[pyfunction]
#[pyo3(name = "segment", signature = (from_, to, *, cross=false))]
pub fn py_segment(
    from_: &Bound<'_, PyAny>,
    to: &Bound<'_, PyAny>,
    cross: bool,
) -> PyResult<Py<PyAny>> {
    let (from_node, from_layout, from_kind) = extract_point_node(from_)?;
    let (to_node, to_layout, to_kind) = extract_point_node(to)?;
    let combined_kind = combine_kinds(&[from_kind, to_kind]);

    let from_expr: ExprBuilder<Point, Unshifted, Temporal> =
        ExprBuilder::from_parts(Arc::clone(&from_node), from_layout.clone());
    let to_expr: ExprBuilder<Point, Unshifted, Temporal> =
        ExprBuilder::from_parts(Arc::clone(&to_node), to_layout.clone());

    let seg = common::segment(&from_expr, &to_expr, cross)
        .map_err(pyo3::exceptions::PyValueError::new_err)?;

    let base = PyBaseSegment {
        from_node,
        to_node,
        direction_node: seg.direction().n(),
        from_layout,
        to_layout,
        from_kind,
        to_kind,
        cross,
    };

    Python::attach(|py| match combined_kind {
        ExprKind::Shifted => {
            let init = pyo3::PyClassInitializer::from(base).add_subclass(PyShiftedSegment);
            Ok(Py::new(py, init)?.into_any())
        }
        ExprKind::Static => {
            let init = pyo3::PyClassInitializer::from(base).add_subclass(PyStaticSegment);
            Ok(Py::new(py, init)?.into_any())
        }
        ExprKind::Temporal => {
            let init = pyo3::PyClassInitializer::from(base).add_subclass(PySegment);
            Ok(Py::new(py, init)?.into_any())
        }
    })
}

/// The unit vector of a segment, or a vector as it is, with its kind.
fn extract_direction_node(
    obj: &Bound<'_, PyAny>,
) -> PyResult<(
    Arc<crate::logical::LogicalNode>,
    Option<Arc<crate::layout::Layout>>,
    ExprKind,
)> {
    if let Ok(bound) = obj.cast::<PyBaseSegment>() {
        let base = bound.borrow();
        let kind = combine_kinds(&[base.from_kind, base.to_kind]);
        return Ok((base.direction_node.clone(), None, kind));
    }
    extract_vector_node(obj)
}

fn extract_segment_base<'py>(obj: &'py Bound<'py, PyAny>) -> PyResult<PyRef<'py, PyBaseSegment>> {
    obj.cast::<PyBaseSegment>()
        .map(|b| b.borrow())
        .map_err(|_| {
            pyo3::exceptions::PyTypeError::new_err(
                "expected a Segment (use segment() to create one)",
            )
        })
}

// ============================================================================
// Return type constructors
// ============================================================================

/// The pair (is_shifted, is_static) of the `wrap_dynamic_*` functions.
fn kind_flags(kind: ExprKind) -> (bool, bool) {
    match kind {
        ExprKind::Shifted => (true, false),
        ExprKind::Static => (false, true),
        ExprKind::Temporal => (false, false),
    }
}

// ============================================================================
// distance
// ============================================================================

//  @pyi-doc:distance:python/vassi/postural_features/common/__init__.pyi
/// Compute the Euclidean distance between points.
#[pyfunction]
#[pyo3(name = "distance", signature = (from_, to, *, cross))]
pub fn py_distance(
    from_: &Bound<'_, PyAny>,
    to: &Bound<'_, PyAny>,
    cross: bool,
) -> PyResult<Py<PyAny>> {
    let (from_node, from_layout, from_kind) = extract_point_node(from_)?;
    let (to_node, to_layout, to_kind) = extract_point_node(to)?;

    let from_expr: ExprBuilder<Point, Unshifted, Temporal> =
        ExprBuilder::from_parts(from_node, from_layout);
    let to_expr: ExprBuilder<Point, Unshifted, Temporal> =
        ExprBuilder::from_parts(to_node, to_layout);

    let result = common::distance(&from_expr, &to_expr, cross)
        .map_err(pyo3::exceptions::PyValueError::new_err)?;

    let node = result.n();
    let kind = combine_kinds(&[from_kind, to_kind]);
    {
        let (s, st) = kind_flags(kind);
        wrap_dynamic_scalar(node, s, st, None)
    }
}

// ============================================================================
// velocity
// ============================================================================

//  @pyi-doc:velocity:python/vassi/postural_features/common/__init__.pyi
/// Compute the velocity of points as a vector.
#[pyfunction]
#[pyo3(name = "velocity", signature = (point, *, windows, fill, cross))]
pub fn py_velocity(
    point: PyRef<'_, PyPoint>,
    windows: Vec<i32>,
    fill: FillMode,
    cross: bool,
) -> PyResult<Py<PyVector>> {
    let base = point.into_super().into_super();
    let point_expr: ExprBuilder<Point, Unshifted, Temporal> =
        ExprBuilder::from_parts(Arc::clone(&base.node), base.layout.clone());

    let result = common::velocity(&point_expr, &windows, fill, cross.into())
        .map_err(pyo3::exceptions::PyValueError::new_err)?;

    let node = result.n();
    Python::attach(|py| {
        let init = pyo3::PyClassInitializer::from(PyExpression { node, layout: None })
            .add_subclass(PyUnshiftedExpression)
            .add_subclass(PyVector);
        Py::new(py, init)
    })
}

// ============================================================================
// speed
// ============================================================================

//  @pyi-doc:speed:python/vassi/postural_features/common/__init__.pyi
/// Compute how fast points move, without the direction of the movement.
#[pyfunction]
#[pyo3(name = "speed", signature = (point, *, windows, fill, cross))]
pub fn py_speed(
    point: PyRef<'_, PyPoint>,
    windows: Vec<i32>,
    fill: FillMode,
    cross: bool,
) -> PyResult<Py<Scalar>> {
    let base = point.into_super().into_super();
    let point_expr: ExprBuilder<Point, Unshifted, Temporal> =
        ExprBuilder::from_parts(Arc::clone(&base.node), base.layout.clone());

    let result = common::speed(&point_expr, &windows, fill, cross.into())
        .map_err(pyo3::exceptions::PyValueError::new_err)?;

    let node = result.n();
    Python::attach(|py| {
        let init = pyo3::PyClassInitializer::from(PyExpression { node, layout: None })
            .add_subclass(PyUnshiftedExpression)
            .add_subclass(Scalar);
        Py::new(py, init)
    })
}

// ============================================================================
// angle
// ============================================================================

//  @pyi-doc:angle:python/vassi/postural_features/common/__init__.pyi
/// Compute the signed angle from one direction to another, in radians.
#[pyfunction]
#[pyo3(name = "angle", signature = (left, right, *, cross))]
pub fn py_angle(
    left: &Bound<'_, PyAny>,
    right: &Bound<'_, PyAny>,
    cross: bool,
) -> PyResult<Py<PyAny>> {
    let (left_node, _left_layout, left_kind) = extract_direction_node(left)?;
    let (right_node, _right_layout, right_kind) = extract_direction_node(right)?;

    let left_expr: ExprBuilder<Vector, Unshifted, Temporal> =
        ExprBuilder::from_parts(left_node, None);
    let right_expr: ExprBuilder<Vector, Unshifted, Temporal> =
        ExprBuilder::from_parts(right_node, None);

    let result = common::angle(&left_expr, &right_expr, cross)
        .map_err(pyo3::exceptions::PyValueError::new_err)?;

    let node = result.n();
    let kind = combine_kinds(&[left_kind, right_kind]);
    let (s, st) = kind_flags(kind);
    wrap_dynamic_scalar(node, s, st, None)
}

// ============================================================================
// alignment
// ============================================================================

//  @pyi-doc:alignment:python/vassi/postural_features/common/__init__.pyi
/// Compute how well two directions agree, as the cosine of the angle between them.
#[pyfunction]
#[pyo3(name = "alignment", signature = (left, right, *, cross))]
pub fn py_alignment(
    left: &Bound<'_, PyAny>,
    right: &Bound<'_, PyAny>,
    cross: bool,
) -> PyResult<Py<PyAny>> {
    let (left_node, _left_layout, left_kind) = extract_direction_node(left)?;
    let (right_node, _right_layout, right_kind) = extract_direction_node(right)?;

    let left_expr: ExprBuilder<Vector, Unshifted, Temporal> =
        ExprBuilder::from_parts(left_node, None);
    let right_expr: ExprBuilder<Vector, Unshifted, Temporal> =
        ExprBuilder::from_parts(right_node, None);

    let result = common::alignment(&left_expr, &right_expr, cross)
        .map_err(pyo3::exceptions::PyValueError::new_err)?;

    let node = result.n();
    let kind = combine_kinds(&[left_kind, right_kind]);
    let (s, st) = kind_flags(kind);
    wrap_dynamic_scalar(node, s, st, None)
}

// ============================================================================
// clamped_projection
// ============================================================================

//  @pyi-doc:clamped_projection:python/vassi/postural_features/common/__init__.pyi
/// Compute how far one vector extends along another, as a fraction from 0 to 1.
#[pyfunction]
#[pyo3(name = "clamped_projection", signature = (target, onto, *, cross))]
pub fn py_clamped_projection(
    target: &Bound<'_, PyAny>,
    onto: &Bound<'_, PyAny>,
    cross: bool,
) -> PyResult<Py<PyAny>> {
    let (target_node, target_layout, target_kind) = extract_vector_node(target)?;
    let (onto_node, onto_layout, onto_kind) = extract_vector_node(onto)?;

    let target_expr: ExprBuilder<Vector, Unshifted, Temporal> =
        ExprBuilder::from_parts(target_node, target_layout);
    let onto_expr: ExprBuilder<Vector, Unshifted, Temporal> =
        ExprBuilder::from_parts(onto_node, onto_layout);

    let result = common::clamped_projection(&target_expr, &onto_expr, cross)
        .map_err(pyo3::exceptions::PyValueError::new_err)?;

    let node = result.n();
    let kind = combine_kinds(&[target_kind, onto_kind]);
    {
        let (s, st) = kind_flags(kind);
        wrap_dynamic_scalar(node, s, st, None)
    }
}

// ============================================================================
// segment_distance
// ============================================================================

//  @pyi-doc:segment_distance:python/vassi/postural_features/common/__init__.pyi
/// Compute the distance from points to the nearest position on segments.
#[pyfunction]
#[pyo3(name = "segment_distance", signature = (point, segment, *, cross))]
pub fn py_segment_distance(
    point: &Bound<'_, PyAny>,
    segment: &Bound<'_, PyAny>,
    cross: bool,
) -> PyResult<Py<PyAny>> {
    let (point_node, point_layout, point_kind) = extract_point_node(point)?;
    let seg = extract_segment_base(segment)?;

    let point_expr: ExprBuilder<Point, Unshifted, Temporal> =
        ExprBuilder::from_parts(point_node, point_layout);
    let from_expr: ExprBuilder<Point, Unshifted, Temporal> =
        ExprBuilder::from_parts(Arc::clone(&seg.from_node), seg.from_layout.clone());
    let to_expr: ExprBuilder<Point, Unshifted, Temporal> =
        ExprBuilder::from_parts(Arc::clone(&seg.to_node), seg.to_layout.clone());

    let rust_seg = common::segment(&from_expr, &to_expr, seg.cross)
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    let result = common::segment_distance(&point_expr, &rust_seg, cross)
        .map_err(pyo3::exceptions::PyValueError::new_err)?;

    let node = result.n();
    let seg_kind = combine_kinds(&[seg.from_kind, seg.to_kind]);
    let kind = combine_kinds(&[point_kind, seg_kind]);
    let (s, st) = kind_flags(kind);
    wrap_dynamic_scalar(node, s, st, None)
}

// ============================================================================
// angular_change, angular_velocity, angular_speed — shared helper
// ============================================================================

/// The error for a static or shifted expression where `name` needs a temporal one.
fn kind_err(name: &str, expected: &str, obj: &Bound<'_, PyAny>) -> PyErr {
    match obj.get_type().name() {
        Ok(class) => pyo3::exceptions::PyTypeError::new_err(format!(
            "{name} needs a temporal {expected} without a shift, got {class}"
        )),
        Err(err) => err,
    }
}

/// Take a direction that varies over time and has no shift. `name` is the
/// function the error is attributed to.
fn extract_temporal_direction(
    direction: &Bound<'_, PyAny>,
    name: &str,
) -> PyResult<ExprBuilder<Vector, Unshifted, Temporal>> {
    let (node, _layout, kind) = extract_direction_node(direction)?;
    match kind {
        ExprKind::Temporal => Ok(ExprBuilder::from_parts(node, None)),
        ExprKind::Static | ExprKind::Shifted => Err(kind_err(name, "Vector or Segment", direction)),
    }
}

type AngularFn = fn(
    &ExprBuilder<Vector, Unshifted, Temporal>,
    &[i32],
    FillMode,
    BroadcastMode,
) -> Result<ExprBuilder<ScalarType, Unshifted, Temporal>, String>;

fn call_angular_common(
    direction: &Bound<'_, PyAny>,
    windows: Vec<i32>,
    fill: FillMode,
    cross: bool,
    name: &str,
    f: AngularFn,
) -> PyResult<Py<Scalar>> {
    let dir_expr = extract_temporal_direction(direction, name)?;

    let mode: BroadcastMode = cross.into();
    let result =
        f(&dir_expr, &windows, fill, mode).map_err(pyo3::exceptions::PyValueError::new_err)?;

    let node = result.n();
    Python::attach(|py| {
        let init = pyo3::PyClassInitializer::from(PyExpression { node, layout: None })
            .add_subclass(PyUnshiftedExpression)
            .add_subclass(Scalar);
        Py::new(py, init)
    })
}

//  @pyi-doc:angular_change:python/vassi/postural_features/common/__init__.pyi
/// Compute the signed angle by which a direction turns within a window.
#[pyfunction]
#[pyo3(name = "angular_change", signature = (direction, *, windows, fill, cross))]
pub fn py_angular_change(
    direction: &Bound<'_, PyAny>,
    windows: Vec<i32>,
    fill: FillMode,
    cross: bool,
) -> PyResult<Py<Scalar>> {
    call_angular_common(
        direction,
        windows,
        fill,
        cross,
        "angular_change",
        common::angular_change,
    )
}

//  @pyi-doc:angular_velocity:python/vassi/postural_features/common/__init__.pyi
/// Compute how fast a direction turns, with a sign for the side of the turn.
#[pyfunction]
#[pyo3(name = "angular_velocity", signature = (direction, *, windows, fill, cross))]
pub fn py_angular_velocity(
    direction: &Bound<'_, PyAny>,
    windows: Vec<i32>,
    fill: FillMode,
    cross: bool,
) -> PyResult<Py<Scalar>> {
    call_angular_common(
        direction,
        windows,
        fill,
        cross,
        "angular_velocity",
        common::angular_velocity,
    )
}

//  @pyi-doc:angular_speed:python/vassi/postural_features/common/__init__.pyi
/// Compute how fast a direction turns, without a sign for the side of the turn.
#[pyfunction]
#[pyo3(name = "angular_speed", signature = (direction, *, windows, fill, cross))]
pub fn py_angular_speed(
    direction: &Bound<'_, PyAny>,
    windows: Vec<i32>,
    fill: FillMode,
    cross: bool,
) -> PyResult<Py<Scalar>> {
    call_angular_common(
        direction,
        windows,
        fill,
        cross,
        "angular_speed",
        common::angular_speed,
    )
}

// ============================================================================
// projected_velocity
// ============================================================================

//  @pyi-doc:projected_velocity:python/vassi/postural_features/common/__init__.pyi
/// Compute the velocity of points along and across a reference direction.
#[pyfunction]
#[pyo3(name = "projected_velocity", signature = (point, direction, *, windows, fill, cross))]
pub fn py_projected_velocity(
    point: PyRef<'_, PyPoint>,
    direction: &Bound<'_, PyAny>,
    windows: Vec<i32>,
    fill: FillMode,
    cross: bool,
) -> PyResult<Py<PyAny>> {
    let (dir_node, _dir_layout, dir_kind) = extract_direction_node(direction)?;

    let point_base = point.into_super().into_super();
    let point_expr: ExprBuilder<Point, Unshifted, Temporal> =
        ExprBuilder::from_parts(Arc::clone(&point_base.node), point_base.layout.clone());
    let dir_expr: ExprBuilder<Vector, Unshifted, Temporal> =
        ExprBuilder::from_parts(dir_node, None);

    let result = common::projected_velocity(&point_expr, &dir_expr, &windows, fill, cross)
        .map_err(pyo3::exceptions::PyValueError::new_err)?;

    let node = result.n();
    let kind = combine_kinds(&[ExprKind::Temporal, dir_kind]);
    let (s, st) = kind_flags(kind);
    wrap_dynamic_vector(node, s, st, None)
}

// ============================================================================
// target_angles
// ============================================================================

//  @pyi-doc:target_angles:python/vassi/postural_features/common/__init__.pyi
/// Compute the signed angle from the direction of a segment to a target point.
#[pyfunction]
#[pyo3(name = "target_angles", signature = (segment, target, *, cross))]
pub fn py_target_angles(
    segment: &Bound<'_, PyAny>,
    target: &Bound<'_, PyAny>,
    cross: bool,
) -> PyResult<Py<PyAny>> {
    let seg = extract_segment_base(segment)?;
    let (target_node, target_layout, target_kind) = extract_point_node(target)?;

    let from_expr: ExprBuilder<Point, Unshifted, Temporal> =
        ExprBuilder::from_parts(Arc::clone(&seg.from_node), seg.from_layout.clone());
    let to_expr: ExprBuilder<Point, Unshifted, Temporal> =
        ExprBuilder::from_parts(Arc::clone(&seg.to_node), seg.to_layout.clone());
    let target_expr: ExprBuilder<Point, Unshifted, Temporal> =
        ExprBuilder::from_parts(target_node, target_layout);

    let rust_seg = common::segment(&from_expr, &to_expr, seg.cross)
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    let result = common::target_angles(&rust_seg, &target_expr, cross)
        .map_err(pyo3::exceptions::PyValueError::new_err)?;

    let node = result.n();
    let seg_kind = combine_kinds(&[seg.from_kind, seg.to_kind]);
    let kind = combine_kinds(&[seg_kind, target_kind]);
    let (s, st) = kind_flags(kind);
    wrap_dynamic_scalar(node, s, st, None)
}

// ============================================================================
// gradient
// ============================================================================

//  @pyi-doc:gradient:python/vassi/postural_features/common/__init__.pyi
/// Compute the change over time of a point, vector, segment or scalar.
#[pyfunction]
#[pyo3(name = "gradient", signature = (expression, metric, *, windows, fill, mode="derivative", order=1, cross=false))]
pub fn py_gradient(
    expression: &Bound<'_, PyAny>,
    metric: &str,
    windows: Vec<i32>,
    fill: FillMode,
    mode: &str,
    order: i64,
    cross: bool,
) -> PyResult<Py<PyAny>> {
    let order: u32 = int_at_least("order", 1, order)?;
    let gradient_mode = match mode {
        "derivative" => GradientMode::Derivative,
        "change" => GradientMode::Change,
        _ => {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Invalid mode '{mode}'. Expected 'derivative' or 'change'"
            )));
        }
    };
    let broadcast = BroadcastMode::from(cross);

    match metric {
        "displacement" => {
            let (node, layout, kind) = extract_point_node(expression)?;
            if !matches!(kind, ExprKind::Temporal) {
                return Err(kind_err(
                    "gradient with metric='displacement'",
                    "Point",
                    expression,
                ));
            }
            let point_expr: ExprBuilder<Point, Unshifted, Temporal> =
                ExprBuilder::from_parts(node, layout);
            let result = common::gradient_displacement(
                &point_expr,
                &windows,
                fill,
                broadcast,
                gradient_mode,
                order,
            )
            .map_err(pyo3::exceptions::PyValueError::new_err)?;

            let node = result.n();
            Python::attach(|py| {
                let init = pyo3::PyClassInitializer::from(PyExpression { node, layout: None })
                    .add_subclass(PyUnshiftedExpression)
                    .add_subclass(PyVector);
                Ok(Py::new(py, init)?.into_any())
            })
        }
        "angle" => {
            let dir_expr = extract_temporal_direction(expression, "gradient with metric='angle'")?;
            let result =
                common::gradient_angle(&dir_expr, &windows, fill, broadcast, gradient_mode, order)
                    .map_err(pyo3::exceptions::PyValueError::new_err)?;

            let node = result.n();
            Python::attach(|py| {
                let init = pyo3::PyClassInitializer::from(PyExpression { node, layout: None })
                    .add_subclass(PyUnshiftedExpression)
                    .add_subclass(Scalar);
                Ok(Py::new(py, init)?.into_any())
            })
        }
        "diff" => {
            if let Ok((vec_node, _layout, kind)) = extract_vector_node(expression) {
                if !matches!(kind, ExprKind::Temporal) {
                    return Err(kind_err(
                        "gradient with metric='diff'",
                        "Vector or Scalar",
                        expression,
                    ));
                }
                let vec_expr: ExprBuilder<Vector, Unshifted, Temporal> =
                    ExprBuilder::from_parts(vec_node, None);
                let result = common::gradient_vector_diff(
                    &vec_expr,
                    &windows,
                    fill,
                    broadcast,
                    gradient_mode,
                    order,
                )
                .map_err(pyo3::exceptions::PyValueError::new_err)?;

                let node = result.n();
                Python::attach(|py| {
                    let init = pyo3::PyClassInitializer::from(PyExpression { node, layout: None })
                        .add_subclass(PyUnshiftedExpression)
                        .add_subclass(PyVector);
                    Ok(Py::new(py, init)?.into_any())
                })
            } else {
                let (scalar_node, _layout, kind) =
                    extract_scalar_node(expression).map_err(|_| {
                        pyo3::exceptions::PyTypeError::new_err(
                            "gradient with metric='diff' requires a Vector or Scalar expression",
                        )
                    })?;
                if !matches!(kind, ExprKind::Temporal) {
                    return Err(kind_err(
                        "gradient with metric='diff'",
                        "Vector or Scalar",
                        expression,
                    ));
                }
                let scalar_expr: ExprBuilder<ScalarType, Unshifted, Temporal> =
                    ExprBuilder::from_parts(scalar_node, None);
                let result = common::gradient_diff(
                    &scalar_expr,
                    &windows,
                    fill,
                    broadcast,
                    gradient_mode,
                    order,
                )
                .map_err(pyo3::exceptions::PyValueError::new_err)?;

                let node = result.n();
                Python::attach(|py| {
                    let init = pyo3::PyClassInitializer::from(PyExpression { node, layout: None })
                        .add_subclass(PyUnshiftedExpression)
                        .add_subclass(Scalar);
                    Ok(Py::new(py, init)?.into_any())
                })
            }
        }
        "wrapped_diff" => {
            let (scalar_node, _layout, kind) = extract_scalar_node(expression).map_err(|_| {
                pyo3::exceptions::PyTypeError::new_err(
                    "gradient with metric='wrapped_diff' requires a Scalar expression",
                )
            })?;
            if !matches!(kind, ExprKind::Temporal) {
                return Err(kind_err(
                    "gradient with metric='wrapped_diff'",
                    "Scalar",
                    expression,
                ));
            }
            let scalar_expr: ExprBuilder<ScalarType, Unshifted, Temporal> =
                ExprBuilder::from_parts(scalar_node, None);
            let result = common::gradient_wrapped(
                &scalar_expr,
                &windows,
                fill,
                broadcast,
                gradient_mode,
                order,
            )
            .map_err(pyo3::exceptions::PyValueError::new_err)?;

            let node = result.n();
            Python::attach(|py| {
                let init = pyo3::PyClassInitializer::from(PyExpression { node, layout: None })
                    .add_subclass(PyUnshiftedExpression)
                    .add_subclass(Scalar);
                Ok(Py::new(py, init)?.into_any())
            })
        }
        _ => Err(pyo3::exceptions::PyValueError::new_err(format!(
            "Invalid metric '{metric}'. Expected 'displacement', 'angle', 'diff', or 'wrapped_diff'"
        ))),
    }
}
