//! Arithmetic methods: add, subtract, multiply, divide, absolute,
//! fill_non_finite, divide_dt.

use std::sync::Arc;

use crate::config::callable::{ReceiverKind, config_method};
use crate::config::error::ConfigErrorKind;
use crate::config::types::*;
use crate::logical::{ABSOLUTE_DIM_OF_SCALAR, LogicalNode};
use crate::primitives::{BroadcastMode, OpType};

// =========================================================================
// add
// =========================================================================

config_method!(
    Add,
    "add",
    ReceiverKind::Expr,
    params = ["other"],
    keyword_only = ["cross"],
    |interp, receiver, call| {
        let receiver = receiver.into_expr();
        interp.method_binary_arith(receiver, OpType::Add, call)
    }
);

// =========================================================================
// subtract
// =========================================================================

config_method!(
    Subtract,
    "subtract",
    ReceiverKind::Expr,
    params = ["other"],
    keyword_only = ["cross"],
    |interp, receiver, call| {
        let receiver = receiver.into_expr();
        interp.method_binary_arith(receiver, OpType::Sub, call)
    }
);

// =========================================================================
// multiply
// =========================================================================

config_method!(
    Multiply,
    "multiply",
    ReceiverKind::Expr,
    params = ["other", "scalar"],
    keyword_only = ["cross"],
    |interp, receiver, call| {
        let receiver = receiver.into_expr();
        interp.method_binary_arith(receiver, OpType::Mul, call)
    }
);

// =========================================================================
// divide
// =========================================================================

config_method!(
    Divide,
    "divide",
    ReceiverKind::Expr,
    params = ["other", "scalar"],
    keyword_only = ["cross"],
    |interp, receiver, call| {
        let receiver = receiver.into_expr();
        interp.method_binary_arith(receiver, OpType::Div, call)
    }
);

// =========================================================================
// absolute
// =========================================================================

config_method!(
    Absolute,
    "absolute",
    ReceiverKind::Expr,
    params = ["indices"],
    keyword_only = ["dim"],
    |interp, receiver, call| {
        let receiver = receiver.into_expr();
        let bound = interp.bind_positional(call, "absolute()", &["indices"], 0)?;
        let dim = interp
            .extract_kwarg_int::<usize>(call, "dim", 0)?
            .unwrap_or(0);
        if dim == 1 && receiver.ty.geom == GeomKind::Scalar {
            return Err(interp.error(
                ConfigErrorKind::ArgumentError(ABSOLUTE_DIM_OF_SCALAR.to_string()),
                call,
            ));
        }
        // `None` means all, as without the argument.
        let indices = match bound[0] {
            Some(expr) => match interp.eval_expr(expr)? {
                Value::None => None,
                val => Some(interp.value_to_int_list(&val, expr)?),
            },
            None => None,
        };
        let node =
            LogicalNode::absolute_from_written(Arc::clone(&receiver.node), indices.as_deref(), dim)
                .map_err(|e| interp.error(ConfigErrorKind::ArgumentError(e), call))?;
        Ok(ExprValue::into_value_arc(
            node,
            receiver.layout,
            receiver.ty,
        ))
    }
);

// =========================================================================
// fill_non_finite
// =========================================================================

config_method!(
    FillNonFinite,
    "fill_non_finite",
    ReceiverKind::Expr,
    params = ["value"],
    |interp, receiver, call| {
        let receiver = receiver.into_expr();
        let bound = interp.bind_positional(call, "fill_non_finite()", &["value"], 1)?;
        let value_expr = bound[0].expect("value is required");
        let value = interp.require_float_arg(value_expr, "fill_non_finite()")?;
        // The entries keep their positions.
        let node = LogicalNode::fill_non_finite(Arc::clone(&receiver.node), value)
            .map_err(|e| interp.error(ConfigErrorKind::ArgumentError(e), call))?;
        Ok(ExprValue::into_value_arc(
            node,
            receiver.layout,
            receiver.ty,
        ))
    }
);

// =========================================================================
// divide_dt
// =========================================================================

config_method!(
    DivideDt,
    "divide_dt",
    ReceiverKind::Expr,
    |interp, receiver, call| {
        let receiver = receiver.into_expr();
        interp.check_shift(&receiver, ShiftKind::HasShift, "divide_dt()", call)?;
        if receiver.ty.dim != DimKind::Temporal {
            return Err(interp.error(
                ConfigErrorKind::TypeMismatch(
                    "divide_dt() is only available on temporal expressions".to_string(),
                ),
                call,
            ));
        }
        match receiver.ty.geom {
            GeomKind::Vector | GeomKind::Scalar => {}
            GeomKind::Point => {
                return Err(interp.error(
                    ConfigErrorKind::TypeMismatch(
                        "divide_dt() is not available on Point".to_string(),
                    ),
                    call,
                ));
            }
        }
        interp.check_no_extra_kwargs(call, &[])?;
        interp.check_arg_count(call, 0, "divide_dt() takes no arguments")?;
        // As in `ExprBuilder::divide_dt()`
        let time_delta = Arc::new(LogicalNode::time_delta(Arc::clone(&receiver.node)));
        let cardinality = receiver.node.cardinality();
        let node = LogicalNode::BinaryOp {
            op: OpType::Div,
            left: Arc::clone(&receiver.node),
            right: time_delta,
            mode: BroadcastMode::ElementWise,
            cardinality,
        };
        Ok(ExprValue::into_value(node, receiver.layout, receiver.ty))
    }
);
