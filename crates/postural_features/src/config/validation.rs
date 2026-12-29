//! Reads and checks the arguments of a call.

use std::sync::Arc;

use rustpython_parser::ast;

use crate::layout::{SelectTerm, resolve_select_terms, select_term_type_error, slice_select_terms};
use crate::logical::LogicalNode;
use crate::primitives::{BroadcastMode, FillMode, below_minimum};

use super::error::{ConfigError, ConfigErrorKind};
use super::interpreter::ConfigInterpreter;
use super::parser::ErrorSite;
use super::types::*;

/// The message for a shifted `what` where `symbol` needs one without a shift.
fn unshifted_required(symbol: &str, what: &str) -> String {
    format!(
        "{symbol} requires {what} without a shift. Finalize the shift with \
         .finalize_shift(fill=...) first"
    )
}

impl ConfigInterpreter {
    /// An `ArgumentError` with `msg` unless `call` has `expected` positional arguments.
    pub(crate) fn check_arg_count(
        &self,
        call: &ast::ExprCall,
        expected: usize,
        msg: &str,
    ) -> Result<(), ConfigError> {
        if call.args.len() != expected {
            return Err(self.error(ConfigErrorKind::ArgumentError(msg.to_string()), call));
        }
        Ok(())
    }

    /// A string argument. `const_eval` accepts a literal or a name alone, for define
    /// and cache.
    pub(crate) fn require_string_arg(
        &mut self,
        expr: &ast::Expr,
        name: &str,
        const_eval: bool,
    ) -> Result<String, ConfigError> {
        let val = if const_eval {
            self.eval_expr_const(expr)?
        } else {
            self.eval_expr(expr)?
        };
        match &val {
            Value::Str(s) => Ok(s.clone()),
            _ => Err(self.error(
                ConfigErrorKind::ArgumentError(format!(
                    "{name} requires a string, got {}",
                    val.type_name()
                )),
                expr,
            )),
        }
    }

    /// A number, which can be an int literal, as in Python.
    pub(crate) fn require_float_arg(
        &mut self,
        expr: &ast::Expr,
        name: &str,
    ) -> Result<f64, ConfigError> {
        let val = self.eval_expr(expr)?;
        val.as_f64().ok_or_else(|| {
            self.error(
                ConfigErrorKind::ArgumentError(format!(
                    "{name} requires a number, got {}",
                    val.type_name()
                )),
                expr,
            )
        })
    }

    pub(crate) fn check_geom(
        &self,
        receiver: &ExprValue,
        expected: GeomKind,
        method_name: &str,
        call: &ast::ExprCall,
    ) -> Result<(), ConfigError> {
        if receiver.ty.geom != expected {
            return Err(self.error(
                ConfigErrorKind::TypeMismatch(format!(
                    "{method_name} is only available on {expected}, not {}",
                    receiver.ty.geom
                )),
                call,
            ));
        }
        Ok(())
    }

    pub(crate) fn check_shift(
        &self,
        receiver: &ExprValue,
        expected: ShiftKind,
        method_name: &str,
        call: &ast::ExprCall,
    ) -> Result<(), ConfigError> {
        if receiver.ty.shift != expected {
            return Err(self.error(
                ConfigErrorKind::TypeMismatch(match expected {
                    ShiftKind::Unshifted => unshifted_required(method_name, "an expression"),
                    // A static expression has no `shift()`.
                    ShiftKind::HasShift if receiver.ty.dim == DimKind::Static => {
                        format!("{method_name} is not available on static expressions")
                    }
                    ShiftKind::HasShift => format!(
                        "{method_name} requires a shifted expression. Call \
                         .shift([...], cross=...) first"
                    ),
                }),
                call,
            ));
        }
        Ok(())
    }

    /// Refuse a shifted or static `what`, such as "point", where `symbol` computes a
    /// change over time.
    pub(crate) fn check_unshifted_temporal(
        &self,
        ty: ExprType,
        symbol: &str,
        what: &str,
        call: &ast::ExprCall,
    ) -> Result<(), ConfigError> {
        let message = match (ty.shift, ty.dim) {
            (ShiftKind::Unshifted, DimKind::Temporal) => return Ok(()),
            (ShiftKind::Unshifted, DimKind::Static) => {
                format!("{symbol} requires a temporal {what}")
            }
            (ShiftKind::HasShift, _) => unshifted_required(symbol, &format!("a {what}")),
        };
        Err(self.error(ConfigErrorKind::TypeMismatch(message), call))
    }

    /// The error for a shifted operand of an expression without a shift. `swappable`
    /// says that the method pairs its operands in either order with the same values.
    pub(crate) fn shifted_operand_error(
        &self,
        receiver: ExprType,
        operand: ExprType,
        method_name: &str,
        param: &str,
        swappable: bool,
        call: &ast::ExprCall,
    ) -> ConfigError {
        let ExprType { geom, dim, .. } = receiver;
        let shifted = operand.geom;
        let kind = match dim {
            DimKind::Static => "a static",
            DimKind::Temporal => "an unshifted",
        };
        let alternative = match dim {
            // A static expression has no `shift()`.
            DimKind::Static => String::new(),
            // `divide_dt()` has no single time after a reduction with `.shift([0])`.
            DimKind::Temporal if swappable => format!(
                ", or call {method_name} on the shifted {shifted}, with the unshifted {geom} \
                 as '{param}'"
            ),
            DimKind::Temporal => {
                format!(", or shift the unshifted {geom} too, with .shift([0], cross=False)")
            }
        };
        self.error(
            ConfigErrorKind::TypeMismatch(format!(
                "{method_name} on {kind} {geom} does not accept a shifted {shifted} as \
                 '{param}'. Finalize the shift of '{param}' with \
                 .finalize_shift(fill=...){alternative}"
            )),
            call,
        )
    }

    /// The keyword argument `name` as a bool, or None if the call does not have it.
    pub(crate) fn extract_kwarg_bool(
        &self,
        call: &ast::ExprCall,
        name: &str,
    ) -> Result<Option<bool>, ConfigError> {
        for kw in &call.keywords {
            if kw.arg.as_ref().map(|id| id.as_str()) == Some(name) {
                if let ast::Expr::Constant(constant) = &kw.value
                    && let ast::Constant::Bool(flag) = constant.value
                {
                    return Ok(Some(flag));
                }
                return Err(self.error(
                    ConfigErrorKind::ArgumentError(format!(
                        "{name} must be True or False, written directly in the call"
                    )),
                    &kw.value,
                ));
            }
        }
        Ok(None)
    }

    /// The keyword argument `name` as an integer of at least `minimum`, or None if
    /// the call does not have it.
    pub(crate) fn extract_kwarg_int<T: TryFrom<i64>>(
        &mut self,
        call: &ast::ExprCall,
        name: &str,
        minimum: u32,
    ) -> Result<Option<T>, ConfigError> {
        for kw in &call.keywords {
            if kw.arg.as_ref().map(|id| id.as_str()) == Some(name) {
                let value = self.eval_expr(&kw.value)?;
                let message = match value {
                    Value::Int(n) if n < i64::from(minimum) => below_minimum(name, minimum, n),
                    Value::Int(n) => match T::try_from(n) {
                        Ok(number) => return Ok(Some(number)),
                        Err(_) => format!("{name} is too large, got {n}"),
                    },
                    _ => format!("{name} must be an integer, got {}", value.type_name()),
                };
                return Err(self.error(ConfigErrorKind::ArgumentError(message), &kw.value));
            }
        }
        Ok(None)
    }

    /// The mode of the keyword `cross`, or the default of `segment` and `gradient`.
    pub(crate) fn extract_cross_optional(
        &self,
        call: &ast::ExprCall,
        default: BroadcastMode,
    ) -> Result<BroadcastMode, ConfigError> {
        match self.extract_kwarg_bool(call, "cross")? {
            Some(true) => Ok(BroadcastMode::Cross),
            Some(false) => Ok(BroadcastMode::ElementWise),
            None => Ok(default),
        }
    }

    /// Reject any keyword the registry does not declare for `symbol`.
    ///
    /// Runs before the handler, so a handler can narrow further but can never
    /// accept a keyword the registry left undeclared. That makes the
    /// `params`/`keyword_only` declarations the enforced surface, which is what
    /// the registry parity test compares against the `.pyi` signatures.
    pub(crate) fn check_declared_keywords(
        &self,
        call: &ast::ExprCall,
        symbol: &str,
        positional: &[&str],
        keyword_only: &[&str],
    ) -> Result<(), ConfigError> {
        for kw in &call.keywords {
            let Some(arg) = &kw.arg else {
                return Err(self.error(
                    ConfigErrorKind::UnsupportedSyntax(
                        "**kwargs is not supported in config files".to_string(),
                    ),
                    kw,
                ));
            };
            let name = arg.as_str();
            if !positional.contains(&name) && !keyword_only.contains(&name) {
                return Err(self.error(
                    ConfigErrorKind::ArgumentError(format!(
                        "{symbol}() got an unexpected keyword argument '{name}'"
                    )),
                    kw,
                ));
            }
        }
        Ok(())
    }

    pub(crate) fn check_no_extra_kwargs(
        &self,
        call: &ast::ExprCall,
        allowed: &[&str],
    ) -> Result<(), ConfigError> {
        for kw in &call.keywords {
            if let Some(arg) = &kw.arg {
                if !allowed.contains(&arg.as_str()) {
                    return Err(self.error(
                        ConfigErrorKind::ArgumentError(format!(
                            "unexpected keyword argument '{}'",
                            arg.as_str()
                        )),
                        kw,
                    ));
                }
            } else {
                return Err(self.error(
                    ConfigErrorKind::UnsupportedSyntax(
                        "**kwargs is not supported in config files".to_string(),
                    ),
                    kw,
                ));
            }
        }
        Ok(())
    }

    /// A fill: "edge" or a number.
    pub(crate) fn extract_fill_value(&mut self, expr: &ast::Expr) -> Result<FillMode, ConfigError> {
        let value = self.eval_expr(expr)?;
        if matches!(&value, Value::Str(spelling) if spelling == "edge") {
            return Ok(FillMode::Edge);
        }
        value.as_f64().map(FillMode::Constant).ok_or_else(|| {
            self.error(
                ConfigErrorKind::ArgumentError(format!(
                    "fill must be \"edge\" or a float, got {}",
                    value.shown()
                )),
                expr,
            )
        })
    }

    /// A list of integers of the type `T`. An integer that does not fit is an error.
    pub(crate) fn value_to_int_list<T: TryFrom<i64>>(
        &self,
        value: &Value,
        range: &impl ErrorSite,
    ) -> Result<Vec<T>, ConfigError> {
        match value {
            Value::List(items) => {
                let mut result = Vec::with_capacity(items.len());
                for item in items {
                    match item {
                        Value::Int(n) => result.push(T::try_from(*n).map_err(|_| {
                            self.error(
                                ConfigErrorKind::ArgumentError(format!(
                                    "integer {n} is out of range"
                                )),
                                range,
                            )
                        })?),
                        _ => {
                            return Err(self.error(
                                ConfigErrorKind::ArgumentError(format!(
                                    "expected list of integers, got {} in list",
                                    item.type_name()
                                )),
                                range,
                            ));
                        }
                    }
                }
                Ok(result)
            }
            _ => Err(self.error(
                ConfigErrorKind::ArgumentError(format!(
                    "expected a list, got {}",
                    value.type_name()
                )),
                range,
            )),
        }
    }

    /// The positions of a `select`, from integers, names or a slice.
    pub(crate) fn value_to_select_indices(
        &self,
        value: &Value,
        layout: &Option<Arc<crate::layout::Layout>>,
        parent_cardinality: usize,
        range: &impl ErrorSite,
    ) -> Result<Vec<usize>, ConfigError> {
        let terms = match value {
            Value::List(items) => items
                .iter()
                .map(|item| match item {
                    Value::Int(n) => Ok(SelectTerm::Position(i128::from(*n))),
                    Value::Str(name) => Ok(SelectTerm::Name(name.as_str())),
                    _ => Err(self.error(
                        ConfigErrorKind::ArgumentError(select_term_type_error(item.type_name())),
                        range,
                    )),
                })
                .collect::<Result<Vec<_>, ConfigError>>()?,
            Value::Slice(bounds) => slice_select_terms(*bounds, parent_cardinality)
                .map_err(|e| self.error(ConfigErrorKind::ArgumentError(e), range))?,
            _ => {
                return Err(self.error(
                    ConfigErrorKind::ArgumentError(format!(
                        "select() requires a list or a slice, got {}",
                        value.type_name()
                    )),
                    range,
                ));
            }
        };
        resolve_select_terms(&terms, layout.as_deref(), parent_cardinality)
            .map_err(|e| self.error(ConfigErrorKind::ArgumentError(e), range))
    }

    /// The node and type of a scalar or a number, or None for another value.
    pub(crate) fn value_to_scalar_node(value: &Value) -> Option<(Arc<LogicalNode>, ExprType)> {
        if let Value::Expr(e) = value
            && e.ty.geom == GeomKind::Scalar
        {
            return Some((Arc::clone(&e.node), e.ty));
        }
        value.as_f64().map(|f| {
            (
                Arc::new(LogicalNode::Constant(f)),
                ExprType {
                    geom: GeomKind::Scalar,
                    shift: ShiftKind::Unshifted,
                    dim: DimKind::Temporal,
                },
            )
        })
    }

    pub(crate) fn extract_kwarg_int_list(
        &mut self,
        call: &ast::ExprCall,
        name: &str,
    ) -> Result<Option<Vec<i32>>, ConfigError> {
        for kw in &call.keywords {
            if kw.arg.as_ref().map(|id| id.as_str()) == Some(name) {
                let val = self.eval_expr(&kw.value)?;
                let list = self.value_to_int_list(&val, &kw.value)?;
                return Ok(Some(list));
            }
        }
        Ok(None)
    }

    pub(crate) fn extract_kwarg_fill(
        &mut self,
        call: &ast::ExprCall,
    ) -> Result<Option<FillMode>, ConfigError> {
        for kw in &call.keywords {
            if kw.arg.as_ref().map(|id| id.as_str()) == Some("fill") {
                let fill = self.extract_fill_value(&kw.value)?;
                return Ok(Some(fill));
            }
        }
        Ok(None)
    }

    /// The error of a call of `name` without the keyword argument `keyword`.
    fn missing_keyword(&self, call: &ast::ExprCall, name: &str, keyword: &str) -> ConfigError {
        self.error(
            ConfigErrorKind::ArgumentError(format!("{name} requires '{keyword}' keyword argument")),
            call,
        )
    }

    /// The mode of the keyword `cross`, or an error if it is missing.
    pub(crate) fn require_cross(
        &self,
        call: &ast::ExprCall,
        name: &str,
    ) -> Result<BroadcastMode, ConfigError> {
        match self.extract_kwarg_bool(call, "cross")? {
            Some(true) => Ok(BroadcastMode::Cross),
            Some(false) => Ok(BroadcastMode::ElementWise),
            None => Err(self.missing_keyword(call, name, "cross")),
        }
    }

    /// The keyword `windows`, or an error if it is missing or invalid.
    pub(crate) fn require_windows(
        &mut self,
        call: &ast::ExprCall,
        name: &str,
    ) -> Result<Vec<i32>, ConfigError> {
        let windows = self
            .extract_kwarg_int_list(call, "windows")?
            .ok_or_else(|| self.missing_keyword(call, name, "windows"))?;
        crate::common::validate_windows(&windows)
            .map_err(|e| self.error(ConfigErrorKind::ArgumentError(e), call))?;
        Ok(windows)
    }

    /// The keyword `fill`, or an error if it is missing.
    pub(crate) fn require_fill(
        &mut self,
        call: &ast::ExprCall,
        name: &str,
    ) -> Result<FillMode, ConfigError> {
        self.extract_kwarg_fill(call)?
            .ok_or_else(|| self.missing_keyword(call, name, "fill"))
    }
}
