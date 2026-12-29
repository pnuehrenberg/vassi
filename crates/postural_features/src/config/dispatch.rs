//! Functions with the same arguments share an implementation here.

use std::sync::Arc;

use rustpython_parser::ast;

use crate::builder::ExprBuilder;
use crate::logical::LogicalNode;
use crate::primitives::{BroadcastMode, FillMode};
use crate::types::{Point, Scalar, Temporal, Unshifted, Vector};

use super::error::{ConfigError, ConfigErrorKind};
use super::interpreter::ConfigInterpreter;
use super::types::*;

type VectorPairFn = fn(
    &ExprBuilder<Vector, Unshifted, Temporal>,
    &ExprBuilder<Vector, Unshifted, Temporal>,
    bool,
) -> Result<ExprBuilder<Scalar, Unshifted, Temporal>, String>;

type PointPairFn = fn(
    &ExprBuilder<Point, Unshifted, Temporal>,
    &ExprBuilder<Point, Unshifted, Temporal>,
    bool,
) -> Result<ExprBuilder<Scalar, Unshifted, Temporal>, String>;

/// A function of two operands, by the geometry of the operands.
pub(crate) enum PairwiseFn {
    /// Two vectors or segments.
    Direction(VectorPairFn),
    /// Two vectors.
    Vector(VectorPairFn),
    /// Two points.
    Point(PointPairFn),
}

pub(crate) type AngularFn = fn(
    &ExprBuilder<Vector, Unshifted, Temporal>,
    &[i32],
    FillMode,
    BroadcastMode,
) -> Result<ExprBuilder<Scalar, Unshifted, Temporal>, String>;

impl ConfigInterpreter {
    /// velocity and speed, of a temporal point without a shift.
    pub(crate) fn call_temporal_point_fn(
        &mut self,
        call: &ast::ExprCall,
        name: &str,
        result_geom: GeomKind,
        f: impl FnOnce(
            &ExprBuilder<Point, Unshifted, Temporal>,
            &[i32],
            FillMode,
            BroadcastMode,
        ) -> Result<Arc<LogicalNode>, String>,
    ) -> Result<Value, ConfigError> {
        let bound = self.bind_positional(call, name, &["point"], 1)?;
        let point_expr = bound[0].expect("point is required");
        let point = self.eval_expr_as_point(point_expr, name)?;
        self.check_unshifted_temporal(point.ty, name, "point", call)?;

        let windows = self.require_windows(call, name)?;
        let fill = self.require_fill(call, name)?;
        let mode = self.require_cross(call, name)?;

        let point_b = Self::wrap_as_temporal_point(&point);
        let node = f(&point_b, &windows, fill, mode)
            .map_err(|e| self.error(ConfigErrorKind::CardinalityMismatch(e), call))?;

        Ok(ExprValue::into_value_arc(
            node,
            None,
            ExprType {
                geom: result_geom,
                shift: ShiftKind::Unshifted,
                dim: DimKind::Temporal,
            },
        ))
    }

    /// angle, alignment, clamped_projection and distance.
    pub(crate) fn call_pairwise_fn(
        &mut self,
        call: &ast::ExprCall,
        name: &str,
        params: &[&str; 2],
        pf: PairwiseFn,
    ) -> Result<Value, ConfigError> {
        let bound = self.bind_positional(call, name, params, 2)?;
        let left_expr = bound[0].expect("left is required");
        let right_expr = bound[1].expect("right is required");

        let (left, right) = match &pf {
            PairwiseFn::Direction(_) => (
                self.eval_expr_as_direction(left_expr, name)?,
                self.eval_expr_as_direction(right_expr, name)?,
            ),
            PairwiseFn::Vector(_) => (
                self.eval_expr_as_vector(left_expr, name)?,
                self.eval_expr_as_vector(right_expr, name)?,
            ),
            PairwiseFn::Point(_) => (
                self.eval_expr_as_point(left_expr, name)?,
                self.eval_expr_as_point(right_expr, name)?,
            ),
        };
        let cross = self.require_cross(call, name)? == BroadcastMode::Cross;

        let result_node = match pf {
            PairwiseFn::Direction(f) | PairwiseFn::Vector(f) => {
                let lb = Self::wrap_as_temporal_vector(&left);
                let rb = Self::wrap_as_temporal_vector(&right);
                f(&lb, &rb, cross).map(|r| r.n())
            }
            PairwiseFn::Point(f) => {
                let lb = Self::wrap_as_temporal_point(&left);
                let rb = Self::wrap_as_temporal_point(&right);
                f(&lb, &rb, cross).map(|r| r.n())
            }
        }
        .map_err(|e| self.error(ConfigErrorKind::CardinalityMismatch(e), call))?;

        Ok(ExprValue::into_value_arc(
            result_node,
            None,
            ExprType {
                geom: GeomKind::Scalar,
                shift: left.ty.combine_shift(right.ty),
                dim: left.ty.combine_dim(right.ty),
            },
        ))
    }

    /// angular_change, angular_velocity and angular_speed, of a vector or a segment.
    pub(crate) fn call_angular_fn(
        &mut self,
        call: &ast::ExprCall,
        name: &str,
        f: AngularFn,
    ) -> Result<Value, ConfigError> {
        let bound = self.bind_positional(call, name, &["direction"], 1)?;
        let direction_expr = bound[0].expect("direction is required");
        let direction = self.eval_expr_as_direction(direction_expr, name)?;
        self.check_unshifted_temporal(direction.ty, name, "direction", call)?;

        let windows = self.require_windows(call, name)?;
        let fill = self.require_fill(call, name)?;
        let mode = self.require_cross(call, name)?;

        let dir_b = Self::wrap_as_temporal_vector(&direction);
        let result = f(&dir_b, &windows, fill, mode)
            .map_err(|e| self.error(ConfigErrorKind::CardinalityMismatch(e), call))?;

        Ok(ExprValue::into_value_arc(
            result.n(),
            None,
            ExprType {
                geom: GeomKind::Scalar,
                shift: ShiftKind::Unshifted,
                dim: DimKind::Temporal,
            },
        ))
    }
}
