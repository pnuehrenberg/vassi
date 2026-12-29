//! Point methods: select, shift, to, flatten, finalize_shift.

use std::sync::Arc;

use crate::config::callable::{ReceiverKind, config_method};
use crate::config::error::ConfigErrorKind;
use crate::config::types::*;
use crate::layout::{layout_over, select_sub_layout};
use crate::logical::LogicalNode;

// =========================================================================
// select
// =========================================================================

config_method!(
    Select,
    "select",
    ReceiverKind::Expr,
    params = ["indices"],
    |interp, receiver, call| {
        let receiver = receiver.into_expr();
        let bound = interp.bind_positional(call, "select()", &["indices"], 1)?;
        let indices_expr = bound[0].expect("indices is required");
        let indices_val = interp.eval_expr(indices_expr)?;
        let indices = interp.value_to_select_indices(
            &indices_val,
            &receiver.layout,
            receiver.node.cardinality(),
            indices_expr,
        )?;
        let layout = select_sub_layout(receiver.layout.as_deref(), &indices);
        let node = LogicalNode::select(Arc::clone(&receiver.node), indices)
            .map_err(|e| interp.error(ConfigErrorKind::ArgumentError(e), call))?;
        Ok(ExprValue::into_value(node, layout, receiver.ty))
    }
);

// =========================================================================
// shift
// =========================================================================

config_method!(
    Shift,
    "shift",
    ReceiverKind::Expr,
    params = ["shifts"],
    keyword_only = ["cross"],
    |interp, receiver, call| {
        let receiver = receiver.into_expr();
        if receiver.ty.dim != DimKind::Temporal {
            return Err(interp.error(
                ConfigErrorKind::TypeMismatch(
                    "shift() is only available on temporal expressions".to_string(),
                ),
                call,
            ));
        }
        let bound = interp.bind_positional(call, "shift()", &["shifts"], 1)?;
        let shifts_expr = bound[0].expect("shifts is required");
        let shifts_val = interp.eval_expr(shifts_expr)?;
        let shifts = interp.value_to_int_list(&shifts_val, shifts_expr)?;
        let mode = interp.require_cross(call, "shift()")?;
        let node = LogicalNode::shift(Arc::clone(&receiver.node), shifts, mode)
            .map_err(|e| interp.error(ConfigErrorKind::ArgumentError(e), call))?;
        let layout = layout_over(receiver.layout, node.cardinality());
        Ok(ExprValue::into_value(
            node,
            layout,
            ExprType {
                geom: receiver.ty.geom,
                shift: ShiftKind::HasShift,
                dim: DimKind::Temporal,
            },
        ))
    }
);

// =========================================================================
// to
// =========================================================================

config_method!(
    To,
    "to",
    ReceiverKind::Expr,
    params = ["target"],
    keyword_only = ["cross"],
    |interp, receiver, call| {
        let receiver = receiver.into_expr();
        interp.check_geom(&receiver, GeomKind::Point, "to()", call)?;
        let bound = interp.bind_positional(call, "to()", &["target"], 1)?;
        let target_expr = bound[0].expect("target is required");
        let target_val = interp.eval_expr(target_expr)?;
        let target = match &target_val {
            Value::Expr(e) if e.ty.geom == GeomKind::Point => e.clone(),
            _ => {
                return Err(interp.error(
                    ConfigErrorKind::TypeMismatch(format!(
                        "to() target must be a Point, got {}",
                        target_val.type_name()
                    )),
                    target_expr,
                ));
            }
        };
        if receiver.ty.shift == ShiftKind::Unshifted && target.ty.shift == ShiftKind::HasShift {
            return Err(interp.shifted_operand_error(
                receiver.ty,
                target.ty,
                "to()",
                "target",
                false,
                call,
            ));
        }
        let mode = interp.require_cross(call, "to()")?;
        let node =
            LogicalNode::displacement(Arc::clone(&receiver.node), Arc::clone(&target.node), mode)
                .map_err(|e| interp.error(ConfigErrorKind::CardinalityMismatch(e), call))?;
        Ok(ExprValue::into_value(
            node,
            None,
            ExprType {
                geom: GeomKind::Vector,
                shift: receiver.ty.combine_shift(target.ty),
                dim: receiver.ty.combine_dim(target.ty),
            },
        ))
    }
);

// =========================================================================
// flatten
// =========================================================================

config_method!(
    Flatten,
    "flatten",
    ReceiverKind::Expr,
    |interp, receiver, call| {
        let receiver = receiver.into_expr();
        interp.check_no_extra_kwargs(call, &[])?;
        interp.check_arg_count(call, 0, "flatten() takes no arguments")?;
        // The components of a point or vector are two features per entry, and no
        // layout names them. A scalar is returned as it is.
        let (node, layout) = match receiver.ty.geom {
            GeomKind::Scalar => (Arc::clone(&receiver.node), receiver.layout),
            geom => (
                Arc::new(LogicalNode::flatten(
                    Arc::clone(&receiver.node),
                    geom == GeomKind::Vector,
                )),
                None,
            ),
        };
        Ok(ExprValue::into_value_arc(
            node,
            layout,
            ExprType {
                geom: GeomKind::Scalar,
                shift: receiver.ty.shift,
                dim: receiver.ty.dim,
            },
        ))
    }
);

// =========================================================================
// finalize_shift
// =========================================================================

config_method!(
    FinalizeShift,
    "finalize_shift",
    ReceiverKind::Expr,
    params = ["fill"],
    |interp, receiver, call| {
        let receiver = receiver.into_expr();
        interp.check_shift(&receiver, ShiftKind::HasShift, "finalize_shift()", call)?;
        let bound = interp.bind_positional(call, "finalize_shift()", &["fill"], 1)?;
        let fill_expr = bound[0].expect("fill is required");
        let fill = interp.extract_fill_value(fill_expr)?;
        let node = LogicalNode::finalize_shift(Arc::clone(&receiver.node), fill);
        Ok(ExprValue::into_value(
            node,
            receiver.layout,
            ExprType {
                geom: receiver.ty.geom,
                shift: ShiftKind::Unshifted,
                dim: receiver.ty.dim,
            },
        ))
    }
);
