//! Vector methods: magnitude, angle, alignment, project, project_scalar, project_components, reject.

use std::sync::Arc;

use crate::config::callable::{ReceiverKind, config_method};
use crate::config::types::*;
use crate::logical::LogicalNode;
use crate::primitives::BroadcastMode;

// =========================================================================
// magnitude
// =========================================================================

config_method!(
    Magnitude,
    "magnitude",
    ReceiverKind::Expr,
    |interp, receiver, call| {
        let receiver = receiver.into_expr();
        interp.check_geom(&receiver, GeomKind::Vector, "magnitude()", call)?;
        interp.check_no_extra_kwargs(call, &[])?;
        interp.check_arg_count(call, 0, "magnitude() takes no arguments")?;
        let node = LogicalNode::magnitude(Arc::clone(&receiver.node));
        Ok(ExprValue::into_value(
            node,
            None,
            ExprType {
                geom: GeomKind::Scalar,
                shift: receiver.ty.shift,
                dim: receiver.ty.dim,
            },
        ))
    }
);

// =========================================================================
// angle
// =========================================================================

config_method!(
    MethodAngle,
    "angle",
    ReceiverKind::Expr,
    params = ["other"],
    keyword_only = ["cross"],
    |interp, receiver, call| {
        let receiver = receiver.into_expr();
        interp.method_vector_binary_op(
            receiver,
            call,
            "angle()",
            "other",
            GeomKind::Scalar,
            |r, o, m| LogicalNode::angle(r.n(), o.n(), m).map(Arc::new),
        )
    }
);

// =========================================================================
// alignment
// =========================================================================

config_method!(
    MethodAlignment,
    "alignment",
    ReceiverKind::Expr,
    params = ["other"],
    keyword_only = ["cross"],
    |interp, receiver, call| {
        let receiver = receiver.into_expr();
        interp.method_vector_binary_op(
            receiver,
            call,
            "alignment()",
            "other",
            GeomKind::Scalar,
            |r, o, m| LogicalNode::alignment(r.n(), o.n(), m).map(Arc::new),
        )
    }
);

// =========================================================================
// project
// =========================================================================

config_method!(
    Project,
    "project",
    ReceiverKind::Expr,
    params = ["onto"],
    keyword_only = ["cross"],
    |interp, receiver, call| {
        let receiver = receiver.into_expr();
        interp.method_vector_binary_op(
            receiver,
            call,
            "project()",
            "onto",
            GeomKind::Vector,
            |r, o, m| LogicalNode::project(r.n(), o.n(), m).map(Arc::new),
        )
    }
);

// =========================================================================
// project_scalar
// =========================================================================

config_method!(
    ProjectScalar,
    "project_scalar",
    ReceiverKind::Expr,
    params = ["onto"],
    keyword_only = ["cross"],
    |interp, receiver, call| {
        let receiver = receiver.into_expr();
        interp.method_vector_binary_op(
            receiver,
            call,
            "project_scalar()",
            "onto",
            GeomKind::Scalar,
            |r, o, m| LogicalNode::project_scalar(r.n(), o.n(), m).map(Arc::new),
        )
    }
);

// =========================================================================
// project_components
// =========================================================================

config_method!(
    ProjectComponents,
    "project_components",
    ReceiverKind::Expr,
    params = ["onto"],
    keyword_only = ["cross"],
    |interp, receiver, call| {
        let receiver = receiver.into_expr();
        interp.method_vector_binary_op(
            receiver,
            call,
            "project_components()",
            "onto",
            GeomKind::Vector,
            |r, o, m| {
                let cross = m == BroadcastMode::Cross;
                r.project_components(o, cross).map(|res| res.n())
            },
        )
    }
);

// =========================================================================
// reject
// =========================================================================

config_method!(
    Reject,
    "reject",
    ReceiverKind::Expr,
    params = ["onto"],
    keyword_only = ["cross"],
    |interp, receiver, call| {
        let receiver = receiver.into_expr();
        interp.method_vector_binary_op(
            receiver,
            call,
            "reject()",
            "onto",
            GeomKind::Vector,
            |r, o, m| {
                let cross = m == BroadcastMode::Cross;
                r.reject(o, cross).map(|res| res.n())
            },
        )
    }
);
