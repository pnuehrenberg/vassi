//! Methods that several receivers share: vector pairs, arithmetic, reductions and
//! concatenation.

use std::sync::Arc;

use rustpython_parser::ast;

use crate::builder::ExprBuilder;
use crate::logical::{LogicalNode, ReduceOp};
use crate::primitives::{BroadcastMode, OpType};
use crate::types::{Temporal, Unshifted, Vector};

use super::error::{ConfigError, ConfigErrorKind};
use super::interpreter::ConfigInterpreter;
use super::types::*;

/// Whether an operand is shifted and the temporal expression it is passed to is not,
/// which the methods in Python refuse.
fn refuses_shift(receiver: ExprType, operand: ExprType) -> bool {
    receiver.dim == DimKind::Temporal
        && receiver.shift == ShiftKind::Unshifted
        && operand.shift == ShiftKind::HasShift
}

/// The name of the method, for error messages.
fn reduce_method_name(op: ReduceOp) -> &'static str {
    match op {
        ReduceOp::Min { .. } => "min",
        ReduceOp::Max { .. } => "max",
        ReduceOp::Sum => "sum",
        ReduceOp::Mean => "mean",
    }
}

impl ConfigInterpreter {
    /// angle, alignment, project, project_scalar, project_components and reject.
    pub(crate) fn method_vector_binary_op(
        &mut self,
        receiver: ExprValue,
        call: &ast::ExprCall,
        name: &str,
        param: &str,
        result_geom: GeomKind,
        op: impl FnOnce(
            &ExprBuilder<Vector, Unshifted, Temporal>,
            &ExprBuilder<Vector, Unshifted, Temporal>,
            BroadcastMode,
        ) -> Result<Arc<LogicalNode>, String>,
    ) -> Result<Value, ConfigError> {
        if receiver.ty.geom != GeomKind::Vector {
            return Err(self.error(
                ConfigErrorKind::TypeMismatch(format!(
                    "{name} is only available on Vector, not {}",
                    receiver.ty.geom
                )),
                call,
            ));
        }
        let bound = self.bind_positional(call, name, &[param], 1)?;
        let arg_expr = bound[0].expect("vector argument is required");
        let onto = self.eval_expr_as_vector(arg_expr, name)?;
        if refuses_shift(receiver.ty, onto.ty) {
            return Err(self.shifted_operand_error(receiver.ty, onto.ty, name, param, false, call));
        }
        let mode = self.require_cross(call, name)?;

        let recv_b = Self::wrap_as_temporal_vector(&receiver);
        let onto_b = Self::wrap_as_temporal_vector(&onto);
        let node = op(&recv_b, &onto_b, mode)
            .map_err(|e| self.error(ConfigErrorKind::CardinalityMismatch(e), call))?;

        Ok(ExprValue::into_value_arc(
            node,
            None,
            ExprType {
                geom: result_geom,
                shift: receiver.ty.combine_shift(onto.ty),
                dim: receiver.ty.combine_dim(onto.ty),
            },
        ))
    }

    /// add, subtract, multiply and divide, for vectors and scalars.
    pub(crate) fn method_binary_arith(
        &mut self,
        receiver: ExprValue,
        op: OpType,
        call: &ast::ExprCall,
    ) -> Result<Value, ConfigError> {
        let op_name = match op {
            OpType::Add => "add",
            OpType::Sub => "subtract",
            OpType::Mul => "multiply",
            OpType::Div => "divide",
        };

        match receiver.ty.geom {
            GeomKind::Vector | GeomKind::Scalar => {}
            GeomKind::Point => {
                return Err(self.error(
                    ConfigErrorKind::TypeMismatch(format!("{op_name}() is not available on Point")),
                    call,
                ));
            }
        }

        let op_paren = format!("{op_name}()");
        // The registry declares both names for multiply and divide, and a class of
        // Python has one of them.
        let (param, of_another_class) = match (receiver.ty.geom, op) {
            (GeomKind::Vector, OpType::Mul | OpType::Div) => ("scalar", "other"),
            _ => ("other", "scalar"),
        };
        if let Some(keyword) = call
            .keywords
            .iter()
            .find(|kw| kw.arg.as_deref() == Some(of_another_class))
        {
            return Err(self.error(
                ConfigErrorKind::ArgumentError(format!(
                    "{op_paren} got an unexpected keyword argument '{of_another_class}'; for \
                     a {} the argument is '{param}'",
                    receiver.ty.geom
                )),
                keyword,
            ));
        }
        let bound = self.bind_positional(call, &op_paren, &[param], 1)?;
        let arg_expr = bound[0].expect("operand is required");
        let arg_val = self.eval_expr(arg_expr)?;

        match &arg_val {
            Value::Float(f) => {
                // `cross` has no effect on a number, as in Python.
                let right = Arc::new(LogicalNode::Constant(*f));
                let node = LogicalNode::binary_op(
                    op,
                    Arc::clone(&receiver.node),
                    right,
                    BroadcastMode::ElementWise,
                )
                .map_err(|e| self.error(ConfigErrorKind::CardinalityMismatch(e), call))?;
                Ok(ExprValue::into_value(node, receiver.layout, receiver.ty))
            }
            Value::Int(i) => {
                let right = Arc::new(LogicalNode::Constant(*i as f64));
                let node = LogicalNode::binary_op(
                    op,
                    Arc::clone(&receiver.node),
                    right,
                    BroadcastMode::ElementWise,
                )
                .map_err(|e| self.error(ConfigErrorKind::CardinalityMismatch(e), call))?;
                Ok(ExprValue::into_value(node, receiver.layout, receiver.ty))
            }
            Value::Expr(other) => {
                // An expression needs `cross`.

                match (receiver.ty.geom, other.ty.geom) {
                    (GeomKind::Vector, GeomKind::Scalar)
                        if matches!(op, OpType::Mul | OpType::Div) => {}
                    (GeomKind::Vector, GeomKind::Vector)
                        if matches!(op, OpType::Add | OpType::Sub) => {}
                    (GeomKind::Scalar, GeomKind::Scalar) => {}
                    (recv_g, other_g) => {
                        return Err(self.error(
                            ConfigErrorKind::TypeMismatch(format!(
                                "{op_name}(): cannot {op_name} {recv_g} with {other_g}"
                            )),
                            call,
                        ));
                    }
                }

                if refuses_shift(receiver.ty, other.ty) {
                    return Err(self.shifted_operand_error(
                        receiver.ty,
                        other.ty,
                        &op_paren,
                        param,
                        false,
                        call,
                    ));
                }
                let mode = self.require_cross(call, &op_paren)?;
                let node = LogicalNode::binary_op(
                    op,
                    Arc::clone(&receiver.node),
                    Arc::clone(&other.node),
                    mode,
                )
                .map_err(|e| self.error(ConfigErrorKind::CardinalityMismatch(e), call))?;
                Ok(ExprValue::into_value(
                    node,
                    None,
                    ExprType {
                        geom: receiver.ty.geom,
                        shift: receiver.ty.combine_shift(other.ty),
                        dim: receiver.ty.combine_dim(other.ty),
                    },
                ))
            }
            _ => Err(self.error(
                ConfigErrorKind::TypeMismatch(format!(
                    "{op_name}() argument must be a number or expression, got {}",
                    arg_val.type_name()
                )),
                arg_expr,
            )),
        }
    }

    /// min, max and mean: over the features, or over pairs with one argument.
    pub(crate) fn method_reduce_or_binary(
        &mut self,
        receiver: ExprValue,
        op: ReduceOp,
        call: &ast::ExprCall,
    ) -> Result<Value, ConfigError> {
        if receiver.ty.geom != GeomKind::Scalar {
            return Err(self.error(
                ConfigErrorKind::TypeMismatch(format!(
                    "{}() is only available on Scalar, not {}",
                    reduce_method_name(op),
                    receiver.ty.geom
                )),
                call,
            ));
        }
        // `cross` is valid for an expression alone. The branches for a number and
        // for no operand accept fewer keywords than the registry declares.
        let op_paren = format!("{}()", reduce_method_name(op));
        let takes_nan_flag = matches!(op, ReduceOp::Min { .. } | ReduceOp::Max { .. });
        let bound = self.bind_positional(call, &op_paren, &["other"], 0)?;
        let op = match (op, self.extract_kwarg_bool(call, "exclude_nan")?) {
            (ReduceOp::Min { .. }, Some(exclude_nan)) => ReduceOp::Min { exclude_nan },
            (ReduceOp::Max { .. }, Some(exclude_nan)) => ReduceOp::Max { exclude_nan },
            (op, _) => op,
        };
        let nan_flag: &[&str] = if takes_nan_flag {
            &["exclude_nan"]
        } else {
            &[]
        };
        match bound[0] {
            None => {
                self.check_no_extra_kwargs(call, nan_flag)?;
                let node = LogicalNode::reduce(Arc::clone(&receiver.node), op);
                Ok(ExprValue::into_value(node, None, receiver.ty))
            }
            Some(other_expr) => {
                let other_val = self.eval_expr(other_expr)?;
                let is_literal = matches!(other_val, Value::Float(_) | Value::Int(_));
                let (other_node, other_ty) = match Self::value_to_scalar_node(&other_val) {
                    Some(pair) => pair,
                    None => {
                        return Err(self.error(
                            ConfigErrorKind::TypeMismatch(format!(
                                "{}() argument must be a Scalar or number, got {}",
                                reduce_method_name(op),
                                other_val.type_name()
                            )),
                            other_expr,
                        ));
                    }
                };
                if refuses_shift(receiver.ty, other_ty) {
                    return Err(self.shifted_operand_error(
                        receiver.ty,
                        other_ty,
                        &op_paren,
                        "other",
                        true,
                        call,
                    ));
                }
                let mode = if is_literal {
                    let allowed: Vec<&str> = ["other"].iter().chain(nan_flag).copied().collect();
                    self.check_no_extra_kwargs(call, &allowed)?;
                    BroadcastMode::ElementWise
                } else {
                    self.require_cross(call, &op_paren)?
                };
                let node =
                    LogicalNode::binary_reduce(op, Arc::clone(&receiver.node), other_node, mode)
                        .map_err(|e| self.error(ConfigErrorKind::CardinalityMismatch(e), call))?;
                // The features of two expressions belong to neither layout.
                let layout = if is_literal { receiver.layout } else { None };
                Ok(ExprValue::into_value(
                    node,
                    layout,
                    ExprType {
                        geom: GeomKind::Scalar,
                        shift: receiver.ty.combine_shift(other_ty),
                        dim: receiver.ty.combine_dim(other_ty),
                    },
                ))
            }
        }
    }

    /// sum, over the features.
    pub(crate) fn method_reduce_sum(
        &self,
        receiver: ExprValue,
        call: &ast::ExprCall,
    ) -> Result<Value, ConfigError> {
        if receiver.ty.geom != GeomKind::Scalar {
            return Err(self.error(
                ConfigErrorKind::TypeMismatch(format!(
                    "sum() is only available on Scalar, not {}",
                    receiver.ty.geom
                )),
                call,
            ));
        }
        self.check_no_extra_kwargs(call, &[])?;
        if !call.args.is_empty() {
            return Err(self.error(
                ConfigErrorKind::ArgumentError("sum() takes no arguments".to_string()),
                call,
            ));
        }
        let node = LogicalNode::reduce(Arc::clone(&receiver.node), ReduceOp::Sum);
        Ok(ExprValue::into_value(node, None, receiver.ty))
    }

    /// The method `concatenate(other)`.
    pub(crate) fn method_concatenate_binary(
        &mut self,
        receiver: ExprValue,
        call: &ast::ExprCall,
    ) -> Result<Value, ConfigError> {
        if receiver.ty.geom != GeomKind::Scalar {
            return Err(self.error(
                ConfigErrorKind::TypeMismatch(format!(
                    "concatenate() method is only available on Scalar, not {}",
                    receiver.ty.geom
                )),
                call,
            ));
        }
        let bound = self.bind_positional(call, "concatenate()", &["other"], 1)?;
        let other_expr = bound[0].expect("other is required");
        let other_val = self.eval_expr(other_expr)?;
        let other = match Self::value_to_scalar_node(&other_val) {
            Some((node, ty)) => ExprValue {
                node,
                layout: None,
                ty,
            },
            None => {
                return Err(self.error(
                    ConfigErrorKind::TypeMismatch(format!(
                        "concatenate() argument must be a Scalar or number, got {}",
                        other_val.type_name()
                    )),
                    other_expr,
                ));
            }
        };
        if receiver.ty.shift != other.ty.shift {
            return Err(self.error(
                ConfigErrorKind::TypeMismatch(
                    "concatenate() cannot mix shifted and unshifted expressions; \
                     finalize_shift() the shifted input first"
                        .to_string(),
                ),
                call,
            ));
        }
        let node = LogicalNode::concatenate(Arc::clone(&receiver.node), Arc::clone(&other.node));
        Ok(ExprValue::into_value(
            node,
            None,
            ExprType {
                geom: GeomKind::Scalar,
                shift: receiver.ty.combine_shift(other.ty),
                dim: receiver.ty.combine_dim(other.ty),
            },
        ))
    }
}
