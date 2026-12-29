//! Spatial functions: distance, segment, segment_distance.

use std::sync::Arc;

use crate::common;
use crate::config::callable::{ConfigModule, config_function};
use crate::config::error::ConfigErrorKind;
use crate::config::interpreter::ConfigInterpreter;
use crate::config::types::*;
use crate::primitives::BroadcastMode;

// =========================================================================
// distance
// =========================================================================

config_function!(
    Distance,
    "distance",
    ConfigModule::Common,
    params = ["from_", "to"],
    keyword_only = ["cross"],
    |interp, call| interp.call_pairwise_fn(
        call,
        "distance()",
        &["from_", "to"],
        crate::config::dispatch::PairwiseFn::Point(common::distance),
    )
);

// =========================================================================
// segment
// =========================================================================

config_function!(
    Segment,
    "segment",
    ConfigModule::Common,
    params = ["from_", "to"],
    keyword_only = ["cross"],
    |interp, call| {
        let bound = interp.bind_positional(call, "segment()", &["from_", "to"], 2)?;
        let from_expr = bound[0].expect("from_ is required");
        let to_expr = bound[1].expect("to is required");
        let from = interp.eval_expr_as_point(from_expr, "segment()")?;
        let to = interp.eval_expr_as_point(to_expr, "segment()")?;
        let mode = interp.extract_cross_optional(call, BroadcastMode::ElementWise)?;
        let cross = mode == BroadcastMode::Cross;

        let from_b = ConfigInterpreter::wrap_as_temporal_point(&from);
        let to_b = ConfigInterpreter::wrap_as_temporal_point(&to);
        let seg = common::segment(&from_b, &to_b, cross)
            .map_err(|e| interp.error(ConfigErrorKind::CardinalityMismatch(e), call))?;

        Ok(Value::Segment(SegmentValue {
            from_node: Arc::clone(&from.node),
            to_node: Arc::clone(&to.node),
            direction_node: seg.direction().n(),
            from_layout: from.layout.clone(),
            to_layout: to.layout.clone(),
            from_ty: from.ty,
            to_ty: to.ty,
            cross,
        }))
    }
);

// =========================================================================
// segment_distance
// =========================================================================

config_function!(
    SegmentDistance,
    "segment_distance",
    ConfigModule::Common,
    params = ["point", "segment"],
    keyword_only = ["cross"],
    |interp, call| {
        let bound = interp.bind_positional(call, "segment_distance()", &["point", "segment"], 2)?;
        let point_expr = bound[0].expect("point is required");
        let segment_expr = bound[1].expect("segment is required");
        let point = interp.eval_expr_as_point(point_expr, "segment_distance()")?;
        let seg = interp.eval_expr_as_segment(segment_expr, "segment_distance()")?;
        let mode = interp.require_cross(call, "segment_distance()")?;
        let cross = mode == BroadcastMode::Cross;

        let point_b = ConfigInterpreter::wrap_as_temporal_point(&point);
        let rust_seg = seg
            .to_segment_expr()
            .map_err(|e| interp.error(ConfigErrorKind::CardinalityMismatch(e), call))?;
        let result = common::segment_distance(&point_b, &rust_seg, cross)
            .map_err(|e| interp.error(ConfigErrorKind::CardinalityMismatch(e), call))?;

        let (shift, dim) = ExprType::combine_three(point.ty, seg.from_ty, seg.to_ty);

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
