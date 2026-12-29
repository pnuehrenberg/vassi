//! Universal methods and properties on any expression receiver.
//!
//! Methods: define, cache, compile.
//! Properties: cardinality.

use std::sync::Arc;

use crate::config::callable::{ReceiverKind, config_method, config_property};
use crate::config::error::ConfigErrorKind;
use crate::config::types::*;
use crate::logical::LogicalNode;

// =========================================================================
// define
// =========================================================================

config_method!(
    Define,
    "define",
    ReceiverKind::Expr,
    params = ["name"],
    |interp, receiver, call| {
        let receiver = receiver.into_expr();
        let bound = interp.bind_positional(call, "define()", &["name"], 1)?;
        let name_expr = bound[0].expect("name is required");
        let name = interp.require_string_arg(name_expr, "define()", true)?;
        Ok(ExprValue::into_value(
            LogicalNode::Named {
                parent: Arc::clone(&receiver.node),
                name,
            },
            receiver.layout,
            receiver.ty,
        ))
    }
);

// =========================================================================
// cache
// =========================================================================

config_method!(
    Cache,
    "cache",
    ReceiverKind::Expr,
    params = ["name"],
    |interp, receiver, call| {
        let receiver = receiver.into_expr();
        interp.check_shift(&receiver, ShiftKind::Unshifted, "cache()", call)?;
        let bound = interp.bind_positional(call, "cache()", &["name"], 1)?;
        let name_expr = bound[0].expect("name is required");
        let name = interp.require_string_arg(name_expr, "cache()", true)?;
        if name.is_empty() {
            return Err(interp.error(
                ConfigErrorKind::ArgumentError("cache name must not be empty".to_string()),
                name_expr,
            ));
        }
        Ok(ExprValue::into_value(
            LogicalNode::Cache {
                parent: Arc::clone(&receiver.node),
                name,
            },
            receiver.layout,
            receiver.ty,
        ))
    }
);

// =========================================================================
// compile
// =========================================================================

config_method!(
    Compile,
    "compile",
    ReceiverKind::Expr,
    |interp, receiver, call| {
        let receiver = receiver.into_expr();
        interp.check_no_extra_kwargs(call, &[])?;
        interp.check_arg_count(call, 0, "compile() takes no arguments")?;
        let (line, _) = interp.node_loc(call);
        interp.compile_calls.push((line, receiver));

        Ok(Value::Compiled(CompiledValue))
    }
);

// =========================================================================
// cardinality (property)
// =========================================================================

config_property!(
    ExprCardinality,
    "cardinality",
    ReceiverKind::Expr,
    |_interp, receiver| {
        let receiver = receiver.into_expr();
        Ok(Value::Int(receiver.node.cardinality() as i64))
    }
);
