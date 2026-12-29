//! Projection functions: clamped_projection, projected_velocity, target_angles.

use crate::common;
use crate::config::callable::{ConfigModule, config_function};
use crate::config::dispatch::PairwiseFn;
use crate::config::error::ConfigErrorKind;
use crate::config::interpreter::ConfigInterpreter;
use crate::config::types::*;
use crate::primitives::BroadcastMode;

// =========================================================================
// clamped_projection
// =========================================================================

config_function!(
    ClampedProjection,
    "clamped_projection",
    ConfigModule::Common,
    params = ["target", "onto"],
    keyword_only = ["cross"],
    |interp, call| interp.call_pairwise_fn(
        call,
        "clamped_projection()",
        &["target", "onto"],
        PairwiseFn::Vector(common::clamped_projection),
    )
);

// =========================================================================
// projected_velocity
// =========================================================================

config_function!(
    ProjectedVelocity,
    "projected_velocity",
    ConfigModule::Common,
    params = ["point", "direction"],
    keyword_only = ["windows", "fill", "cross"],
    |interp, call| {
        let bound =
            interp.bind_positional(call, "projected_velocity()", &["point", "direction"], 2)?;
        let point_expr = bound[0].expect("point is required");
        let direction_expr = bound[1].expect("direction is required");
        let point = interp.eval_expr_as_point(point_expr, "projected_velocity()")?;
        interp.check_unshifted_temporal(point.ty, "projected_velocity()", "point", call)?;
        let direction = interp.eval_expr_as_direction(direction_expr, "projected_velocity()")?;

        let windows = interp.require_windows(call, "projected_velocity()")?;
        let fill = interp.require_fill(call, "projected_velocity()")?;
        let cross = interp.require_cross(call, "projected_velocity()")? == BroadcastMode::Cross;

        let point_b = ConfigInterpreter::wrap_as_temporal_point(&point);
        let dir_b = ConfigInterpreter::wrap_as_temporal_vector(&direction);
        let result = common::projected_velocity(&point_b, &dir_b, &windows, fill, cross)
            .map_err(|e| interp.error(ConfigErrorKind::CardinalityMismatch(e), call))?;

        Ok(ExprValue::into_value_arc(
            result.n(),
            None,
            ExprType {
                geom: GeomKind::Vector,
                shift: point.ty.combine_shift(direction.ty),
                dim: point.ty.combine_dim(direction.ty),
            },
        ))
    }
);

// =========================================================================
// target_angles
// =========================================================================

config_function!(
    TargetAngles,
    "target_angles",
    ConfigModule::Common,
    params = ["segment", "target"],
    keyword_only = ["cross"],
    |interp, call| {
        let bound = interp.bind_positional(call, "target_angles()", &["segment", "target"], 2)?;
        let segment_expr = bound[0].expect("segment is required");
        let target_expr = bound[1].expect("target is required");
        let seg = interp.eval_expr_as_segment(segment_expr, "target_angles()")?;
        let target = interp.eval_expr_as_point(target_expr, "target_angles()")?;
        let mode = interp.require_cross(call, "target_angles()")?;
        let cross = mode == BroadcastMode::Cross;

        let target_b = ConfigInterpreter::wrap_as_temporal_point(&target);
        let rust_seg = seg
            .to_segment_expr()
            .map_err(|e| interp.error(ConfigErrorKind::CardinalityMismatch(e), call))?;
        let result = common::target_angles(&rust_seg, &target_b, cross)
            .map_err(|e| interp.error(ConfigErrorKind::CardinalityMismatch(e), call))?;

        let (shift, dim) = ExprType::combine_three(seg.from_ty, seg.to_ty, target.ty);

        Ok(ExprValue::into_value_arc(
            result.n(),
            None,
            ExprType {
                geom: GeomKind::Scalar,
                shift,
                dim,
            },
        ))
    }
);
