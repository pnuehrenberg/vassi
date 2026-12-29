//! Methods and properties of a segment.

use std::sync::Arc;

use crate::common;
use crate::config::callable::{ReceiverKind, config_method, config_property};
use crate::config::error::ConfigErrorKind;
use crate::config::interpreter::ConfigInterpreter;
use crate::config::types::*;
use crate::logical::LogicalNode;

// =========================================================================
// direction (method)
// =========================================================================

config_method!(
    SegDirection,
    "direction",
    ReceiverKind::Segment,
    |interp, receiver, call| {
        let seg = receiver.into_segment();
        interp.check_no_extra_kwargs(call, &[])?;
        interp.check_arg_count(call, 0, "direction() takes no arguments")?;
        let ty = seg.combined_ty(GeomKind::Vector);
        let displacement = ConfigInterpreter::wrap_as_temporal_vector(&ExprValue {
            node: seg.direction_node,
            layout: None,
            ty,
        });
        Ok(ExprValue::into_value_arc(
            common::unit_direction(&displacement).n(),
            None,
            ty,
        ))
    }
);

// =========================================================================
// origin (property)
// =========================================================================

config_property!(
    SegOrigin,
    "origin",
    ReceiverKind::Segment,
    |_interp, receiver| {
        let seg = receiver.into_segment();
        Ok(ExprValue::into_value_arc(
            seg.from_node,
            seg.from_layout,
            seg.from_ty,
        ))
    }
);

// =========================================================================
// target (property)
// =========================================================================

config_property!(
    SegTarget,
    "target",
    ReceiverKind::Segment,
    |_interp, receiver| {
        let seg = receiver.into_segment();
        Ok(ExprValue::into_value_arc(
            seg.to_node,
            seg.to_layout,
            seg.to_ty,
        ))
    }
);

// =========================================================================
// magnitude (method)
// =========================================================================

config_method!(
    SegMagnitude,
    "magnitude",
    ReceiverKind::Segment,
    |interp, receiver, call| {
        let seg = receiver.into_segment();
        interp.check_no_extra_kwargs(call, &[])?;
        interp.check_arg_count(call, 0, "magnitude() takes no arguments")?;
        let ty = seg.combined_ty(GeomKind::Scalar);
        let mag_node = Arc::new(LogicalNode::Magnitude(seg.direction_node));
        Ok(ExprValue::into_value_arc(mag_node, None, ty))
    }
);

// =========================================================================
// cardinality (property)
// =========================================================================

config_property!(
    SegCardinality,
    "cardinality",
    ReceiverKind::Segment,
    |_interp, receiver| {
        let seg = receiver.into_segment();
        Ok(Value::Int(seg.direction_node.cardinality() as i64))
    }
);

// =========================================================================
// define (segment)
// =========================================================================

config_method!(
    SegDefine,
    "define",
    ReceiverKind::Segment,
    params = ["name"],
    |interp, receiver, call| {
        let seg = receiver.into_segment();
        let bound = interp.bind_positional(call, "define()", &["name"], 1)?;
        let name_expr = bound[0].expect("name is required");
        let name = interp.require_string_arg(name_expr, "define()", false)?;
        Ok(Value::Segment(SegmentValue {
            direction_node: Arc::new(LogicalNode::Named {
                parent: seg.direction_node,
                name,
            }),
            ..seg
        }))
    }
);

// =========================================================================
// compile (segment — error sentinel)
// =========================================================================

config_method!(
    SegCompile,
    "compile",
    ReceiverKind::Segment,
    |interp, _receiver, call| {
        Err(interp.error(
            ConfigErrorKind::TypeMismatch(
                "Segment cannot be compiled directly; extract .magnitude() or .direction() first"
                    .to_string(),
            ),
            call,
        ))
    }
);
