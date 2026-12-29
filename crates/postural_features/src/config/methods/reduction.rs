//! Reduction methods: min, max, mean, sum, concatenate (binary).

use crate::config::callable::{ReceiverKind, config_method};
use crate::logical::ReduceOp;

// =========================================================================
// min
// =========================================================================

config_method!(
    Min,
    "min",
    ReceiverKind::Expr,
    params = ["other"],
    keyword_only = ["cross", "exclude_nan"],
    |interp, receiver, call| {
        let receiver = receiver.into_expr();
        interp.method_reduce_or_binary(receiver, ReduceOp::Min { exclude_nan: true }, call)
    }
);

// =========================================================================
// max
// =========================================================================

config_method!(
    Max,
    "max",
    ReceiverKind::Expr,
    params = ["other"],
    keyword_only = ["cross", "exclude_nan"],
    |interp, receiver, call| {
        let receiver = receiver.into_expr();
        interp.method_reduce_or_binary(receiver, ReduceOp::Max { exclude_nan: true }, call)
    }
);

// =========================================================================
// mean
// =========================================================================

config_method!(
    Mean,
    "mean",
    ReceiverKind::Expr,
    params = ["other"],
    keyword_only = ["cross"],
    |interp, receiver, call| {
        let receiver = receiver.into_expr();
        interp.method_reduce_or_binary(receiver, ReduceOp::Mean, call)
    }
);

// =========================================================================
// sum
// =========================================================================

config_method!(Sum, "sum", ReceiverKind::Expr, |interp, receiver, call| {
    let receiver = receiver.into_expr();
    interp.method_reduce_sum(receiver, call)
});

// =========================================================================
// concatenate (binary method)
// =========================================================================

config_method!(
    ConcatenateBinary,
    "concatenate",
    ReceiverKind::Expr,
    params = ["other"],
    |interp, receiver, call| {
        let receiver = receiver.into_expr();
        interp.method_concatenate_binary(receiver, call)
    }
);
