//! The values of a config file.
//!
//! The type parameters of `ExprBuilder<G, S, D>` are enums here, checked while a
//! config is interpreted.

use std::sync::Arc;

use crate::builder::ExprBuilder;
use crate::common::{self, SegmentExpr};
use crate::layout::{Layout, SliceBounds};
use crate::logical::{CacheReferencer, LogicalNode};
use crate::types::{Point, Temporal, Unshifted};

use super::builtins::Builtin;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GeomKind {
    Point,
    Vector,
    Scalar,
}

impl GeomKind {
    /// Values per feature.
    pub fn dimensionality(self) -> usize {
        match self {
            GeomKind::Scalar => 1,
            GeomKind::Point | GeomKind::Vector => 2,
        }
    }
}

impl std::fmt::Display for GeomKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GeomKind::Point => write!(f, "Point"),
            GeomKind::Vector => write!(f, "Vector"),
            GeomKind::Scalar => write!(f, "Scalar"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShiftKind {
    Unshifted,
    HasShift,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DimKind {
    Temporal,
    Static,
}

/// The type of an expression.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExprType {
    pub geom: GeomKind,
    pub shift: ShiftKind,
    pub dim: DimKind,
}

impl ExprType {
    /// Shifted if one of the two is.
    pub fn combine_shift(self, other: ExprType) -> ShiftKind {
        match (self.shift, other.shift) {
            (ShiftKind::Unshifted, ShiftKind::Unshifted) => ShiftKind::Unshifted,
            _ => ShiftKind::HasShift,
        }
    }

    /// Static if both are.
    pub fn combine_dim(self, other: ExprType) -> DimKind {
        match (self.dim, other.dim) {
            (DimKind::Static, DimKind::Static) => DimKind::Static,
            _ => DimKind::Temporal,
        }
    }

    /// The two rules for a point and the two ends of a segment.
    pub fn combine_three(a: ExprType, b: ExprType, c: ExprType) -> (ShiftKind, DimKind) {
        let shift = match (a.shift, b.shift, c.shift) {
            (ShiftKind::Unshifted, ShiftKind::Unshifted, ShiftKind::Unshifted) => {
                ShiftKind::Unshifted
            }
            _ => ShiftKind::HasShift,
        };
        let dim = match (a.dim, b.dim, c.dim) {
            (DimKind::Static, DimKind::Static, DimKind::Static) => DimKind::Static,
            _ => DimKind::Temporal,
        };
        (shift, dim)
    }
}

impl From<CacheReferencer> for ExprType {
    /// The type of a reference made by a `cached_*` function. It is always unshifted.
    fn from(referencer: CacheReferencer) -> Self {
        let (geom, dim) = match referencer {
            CacheReferencer::Point => (GeomKind::Point, DimKind::Temporal),
            CacheReferencer::Vector => (GeomKind::Vector, DimKind::Temporal),
            CacheReferencer::Scalar => (GeomKind::Scalar, DimKind::Temporal),
            CacheReferencer::StaticPoint => (GeomKind::Point, DimKind::Static),
            CacheReferencer::StaticVector => (GeomKind::Vector, DimKind::Static),
            CacheReferencer::StaticScalar => (GeomKind::Scalar, DimKind::Static),
        };
        ExprType {
            geom,
            shift: ShiftKind::Unshifted,
            dim,
        }
    }
}

/// A directed line segment: its ends, the vector between them and their types.
#[derive(Clone, Debug)]
pub struct SegmentValue {
    pub from_node: Arc<LogicalNode>,
    pub to_node: Arc<LogicalNode>,
    pub direction_node: Arc<LogicalNode>,
    pub from_layout: Option<Arc<Layout>>,
    pub to_layout: Option<Arc<Layout>>,
    pub from_ty: ExprType,
    pub to_ty: ExprType,
    pub cross: bool,
}

impl SegmentValue {
    /// The type of a result of the segment with the given geometry.
    pub fn combined_ty(&self, geom: GeomKind) -> ExprType {
        ExprType {
            geom,
            shift: self.from_ty.combine_shift(self.to_ty),
            dim: self.from_ty.combine_dim(self.to_ty),
        }
    }

    /// The segment as a [`SegmentExpr`] of the given types.
    pub fn to_segment_expr(
        &self,
    ) -> Result<SegmentExpr<Unshifted, Unshifted, Temporal, Temporal>, String> {
        let from_b: ExprBuilder<Point, Unshifted, Temporal> =
            ExprBuilder::from_parts(Arc::clone(&self.from_node), self.from_layout.clone());
        let to_b: ExprBuilder<Point, Unshifted, Temporal> =
            ExprBuilder::from_parts(Arc::clone(&self.to_node), self.to_layout.clone());
        common::segment(&from_b, &to_b, self.cross)
    }
}

#[derive(Clone, Debug)]
pub enum Value {
    Expr(ExprValue),
    Segment(SegmentValue),
    Layout(Arc<Layout>),
    Float(f64),
    Int(i64),
    Str(String),
    Bool(bool),
    List(Vec<Value>),
    /// A slice, for `select`.
    Slice(SliceBounds),
    /// The result of `.compile()`.
    Compiled(CompiledValue),
    /// An imported name or a builtin, such as Point.
    Builtin(String),
    None,
}

impl Value {
    /// The expression. Panics for another value.
    pub(crate) fn into_expr(self) -> ExprValue {
        match self {
            Value::Expr(e) => e,
            _ => panic!("expected Expr, got {}", self.type_name()),
        }
    }

    /// The segment. Panics for another value.
    pub(crate) fn into_segment(self) -> SegmentValue {
        match self {
            Value::Segment(s) => s,
            _ => panic!("expected Segment, got {}", self.type_name()),
        }
    }

    /// The layout. Panics for another value.
    pub(crate) fn into_layout(self) -> Arc<Layout> {
        match self {
            Value::Layout(l) => l,
            _ => panic!("expected Layout, got {}", self.type_name()),
        }
    }

    /// The number of a float or an int, or None for another value.
    pub(crate) fn as_f64(&self) -> Option<f64> {
        match self {
            Value::Float(f) => Some(*f),
            Value::Int(i) => Some(*i as f64),
            _ => None,
        }
    }

    /// A string in quotes, or the name of the type of another value, for error
    /// messages.
    pub(crate) fn shown(&self) -> String {
        match self {
            Value::Str(text) => format!("'{text}'"),
            other => other.type_name().to_string(),
        }
    }

    /// The name of the type, for error messages.
    pub fn type_name(&self) -> &'static str {
        match self {
            Value::Expr(e) => match e.ty.geom {
                GeomKind::Point => "Point",
                GeomKind::Vector => "Vector",
                GeomKind::Scalar => "Scalar",
            },
            Value::Segment(_) => "Segment",
            Value::Layout(_) => "Layout",
            Value::Float(_) => "float",
            Value::Int(_) => "int",
            Value::Str(_) => "str",
            Value::Bool(_) => "bool",
            Value::List(_) => "list",
            Value::Slice(_) => "slice",
            Value::Compiled(_) => "Kernel",
            Value::Builtin(name) => match name.as_str() {
                "Point" => "type[Point]",
                "Vector" => "type[Vector]",
                "Scalar" => "type[Scalar]",
                "StaticPoint" => "type[StaticPoint]",
                "StaticVector" => "type[StaticVector]",
                "StaticScalar" => "type[StaticScalar]",
                other => Builtin::from_name(other).map_or("builtin", Builtin::type_name),
            },
            Value::None => "None",
        }
    }
}

/// An expression with its type.
#[derive(Clone, Debug)]
pub struct ExprValue {
    pub node: Arc<LogicalNode>,
    pub layout: Option<Arc<Layout>>,
    pub ty: ExprType,
}

impl ExprValue {
    pub fn into_value(node: LogicalNode, layout: Option<Arc<Layout>>, ty: ExprType) -> Value {
        Value::Expr(ExprValue {
            node: Arc::new(node),
            layout,
            ty,
        })
    }

    pub fn into_value_arc(
        node: Arc<LogicalNode>,
        layout: Option<Arc<Layout>>,
        ty: ExprType,
    ) -> Value {
        Value::Expr(ExprValue { node, layout, ty })
    }
}

/// The result of `.compile()`. `into_kernel()` makes the kernel.
#[derive(Clone, Debug)]
pub struct CompiledValue;

#[cfg(test)]
mod tests {
    use super::*;

    /// [`CacheReferencer`] and [`GeomKind`] give the same number of values per feature.
    #[test]
    fn every_door_reads_at_the_width_its_geometry_does() {
        let doors = [
            CacheReferencer::Point,
            CacheReferencer::Vector,
            CacheReferencer::Scalar,
            CacheReferencer::StaticPoint,
            CacheReferencer::StaticVector,
            CacheReferencer::StaticScalar,
        ];
        for door in doors {
            assert_eq!(
                door.dimensionality(),
                ExprType::from(door).geom.dimensionality(),
                "{door} reads at a width its own geometry does not",
            );
        }
    }
}
