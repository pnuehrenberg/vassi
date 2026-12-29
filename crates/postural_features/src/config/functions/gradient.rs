//! Gradient function for the config interpreter.

use crate::common;
use crate::config::callable::{ConfigModule, config_function};
use crate::config::error::ConfigErrorKind;
use crate::config::interpreter::ConfigInterpreter;
use crate::config::types::*;
use crate::primitives::{BroadcastMode, GradientMode};

config_function!(
    Gradient,
    "gradient",
    ConfigModule::Common,
    params = ["expression", "metric"],
    keyword_only = ["windows", "fill", "mode", "order", "cross"],
    |interp, call| {
        let bound = interp.bind_positional(call, "gradient()", &["expression", "metric"], 2)?;
        let expression_expr = bound[0].expect("expression is required");
        let metric_expr = bound[1].expect("metric is required");

        let metric_val = interp.eval_expr(metric_expr)?;
        let metric_str = match &metric_val {
            Value::Str(s) => s.clone(),
            _ => {
                return Err(interp.error(
                    ConfigErrorKind::ArgumentError(format!(
                        "gradient() metric must be a string, got {}",
                        metric_val.type_name()
                    )),
                    metric_expr,
                ));
            }
        };

        let windows = interp.require_windows(call, "gradient()")?;
        let fill = interp.require_fill(call, "gradient()")?;
        let broadcast = interp.extract_cross_optional(call, BroadcastMode::ElementWise)?;

        let gradient_mode = {
            let mut mode = GradientMode::Derivative;
            for kw in &call.keywords {
                if kw.arg.as_ref().map(|id| id.as_str()) == Some("mode") {
                    let val = interp.eval_expr(&kw.value)?;
                    match &val {
                        Value::Str(s) if s == "derivative" => mode = GradientMode::Derivative,
                        Value::Str(s) if s == "change" => mode = GradientMode::Change,
                        _ => {
                            return Err(interp.error(
                                ConfigErrorKind::TypeMismatch(format!(
                                    "gradient() mode must be 'derivative' or 'change', got {}",
                                    val.shown()
                                )),
                                &kw.value,
                            ));
                        }
                    }
                }
            }
            mode
        };

        let order: u32 = interp.extract_kwarg_int(call, "order", 1)?.unwrap_or(1);

        match metric_str.as_str() {
        "displacement" => {
            let point = interp.eval_expr_as_point(expression_expr, "gradient()")?;
            interp.check_unshifted_temporal(
                point.ty,
                "gradient() with 'displacement'",
                "point",
                call,
            )?;
            let point_b = ConfigInterpreter::wrap_as_temporal_point(&point);
            let result = common::gradient_displacement(
                &point_b, &windows, fill, broadcast, gradient_mode, order,
            )
            .map_err(|e| interp.error(ConfigErrorKind::CardinalityMismatch(e), call))?;
            Ok(ExprValue::into_value_arc(
                result.n(),
                None,
                ExprType {
                    geom: GeomKind::Vector,
                    shift: ShiftKind::Unshifted,
                    dim: DimKind::Temporal,
                },
            ))
        }
        "angle" => {
            let direction =
                interp.eval_expr_as_direction(expression_expr, "gradient()")?;
            interp.check_unshifted_temporal(
                direction.ty,
                "gradient() with 'angle'",
                "direction",
                call,
            )?;
            let dir_b = ConfigInterpreter::wrap_as_temporal_vector(&direction);
            let result = common::gradient_angle(
                &dir_b, &windows, fill, broadcast, gradient_mode, order,
            )
            .map_err(|e| interp.error(ConfigErrorKind::CardinalityMismatch(e), call))?;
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
        "diff" => {
            let expr = interp.eval_expr(expression_expr)?;
            match &expr {
                Value::Expr(e) if e.ty.geom == GeomKind::Scalar => {
                    interp.check_unshifted_temporal(
                        e.ty,
                        "gradient() with 'diff'",
                        "scalar",
                        call,
                    )?;
                    let scalar_b = ConfigInterpreter::wrap_as_temporal_scalar(e);
                    let result = common::gradient_diff(
                        &scalar_b, &windows, fill, broadcast, gradient_mode, order,
                    )
                    .map_err(|e| {
                        interp.error(ConfigErrorKind::CardinalityMismatch(e), call)
                    })?;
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
                Value::Expr(e) if e.ty.geom == GeomKind::Vector => {
                    interp.check_unshifted_temporal(
                        e.ty,
                        "gradient() with 'diff'",
                        "vector",
                        call,
                    )?;
                    let vec_b = ConfigInterpreter::wrap_as_temporal_vector(e);
                    let result = common::gradient_vector_diff(
                        &vec_b, &windows, fill, broadcast, gradient_mode, order,
                    )
                    .map_err(|e| {
                        interp.error(ConfigErrorKind::CardinalityMismatch(e), call)
                    })?;
                    Ok(ExprValue::into_value_arc(
                        result.n(),
                        None,
                        ExprType {
                            geom: GeomKind::Vector,
                            shift: ShiftKind::Unshifted,
                            dim: DimKind::Temporal,
                        },
                    ))
                }
                _ => Err(interp.error(
                    ConfigErrorKind::TypeMismatch(
                        "gradient() with 'diff' requires a Scalar or Vector expression".into(),
                    ),
                    call,
                )),
            }
        }
        "wrapped_diff" => {
            let expr = interp.eval_expr(expression_expr)?;
            match &expr {
                Value::Expr(e) if e.ty.geom == GeomKind::Scalar => {
                    interp.check_unshifted_temporal(
                        e.ty,
                        "gradient() with 'wrapped_diff'",
                        "scalar",
                        call,
                    )?;
                    let scalar_b = ConfigInterpreter::wrap_as_temporal_scalar(e);
                    let result = common::gradient_wrapped(
                        &scalar_b, &windows, fill, broadcast, gradient_mode, order,
                    )
                    .map_err(|e| {
                        interp.error(ConfigErrorKind::CardinalityMismatch(e), call)
                    })?;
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
                _ => Err(interp.error(
                    ConfigErrorKind::TypeMismatch(
                        "gradient() with 'wrapped_diff' requires a Scalar expression".into(),
                    ),
                    call,
                )),
            }
        }
        _ => Err(interp.error(
            ConfigErrorKind::TypeMismatch(format!(
                "Invalid metric '{metric_str}'. Expected 'displacement', 'angle', 'diff', or 'wrapped_diff'"
            )),
            call,
        )),
    }
    }
);
