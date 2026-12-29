//! The Python builtins a config file can call.
//!
//! They mean what they mean in Python and need no import. A config gives the same
//! kernel when Python imports it as a module.

use rustpython_parser::ast;

use crate::layout::SliceBounds;

use super::binding::too_many_positional_arguments;
use super::error::{ConfigError, ConfigErrorKind};
use super::interpreter::ConfigInterpreter;
use super::types::Value;

/// What one argument of `range` or `slice` can be.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BoundKind {
    /// For `range`.
    Int,
    /// For `slice`, where `None` runs to the end of the axis.
    IntOrNone,
}

impl BoundKind {
    /// The kinds, for an error message.
    fn expected(self) -> &'static str {
        match self {
            BoundKind::Int => "int",
            BoundKind::IntOrNone => "int or None",
        }
    }
}

/// Python builtins that a config might call and cannot use.
pub(crate) const UNAVAILABLE_BUILTINS: [&str; 20] = [
    "abs",
    "all",
    "any",
    "bool",
    "dict",
    "enumerate",
    "int",
    "len",
    "list",
    "map",
    "max",
    "min",
    "print",
    "round",
    "set",
    "sorted",
    "str",
    "sum",
    "tuple",
    "zip",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Builtin {
    Float,
    Range,
    Slice,
}

impl Builtin {
    pub(crate) const ALL: [Builtin; 3] = [Builtin::Float, Builtin::Range, Builtin::Slice];

    /// The builtin of this name.
    pub(crate) fn from_name(name: &str) -> Option<Self> {
        Builtin::ALL.into_iter().find(|b| b.name() == name)
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            Builtin::Float => "float",
            Builtin::Range => "range",
            Builtin::Slice => "slice",
        }
    }

    /// The type of the builtin itself, for an error message.
    pub(crate) fn type_name(self) -> &'static str {
        match self {
            Builtin::Float => "type[float]",
            Builtin::Range => "type[range]",
            Builtin::Slice => "type[slice]",
        }
    }
}

/// The number of a string, as `float()` reads it in Python: spaces around it and
/// single underscores between digits do not count.
fn parse_float(spelling: &str) -> Option<f64> {
    let bytes = spelling.trim().as_bytes();
    let is_digit = |i: usize| bytes.get(i).is_some_and(u8::is_ascii_digit);
    let separates_digits = |i: usize| i > 0 && is_digit(i - 1) && is_digit(i + 1);
    if (0..bytes.len()).any(|i| bytes[i] == b'_' && !separates_digits(i)) {
        return None;
    }
    spelling.trim().replace('_', "").parse().ok()
}

impl ConfigInterpreter {
    /// Evaluate a call to a builtin.
    pub(crate) fn call_builtin(
        &mut self,
        builtin: Builtin,
        call: &ast::ExprCall,
    ) -> Result<Value, ConfigError> {
        // As in Python, no builtin takes a keyword.
        self.check_declared_keywords(call, builtin.name(), &[], &[])?;
        match builtin {
            Builtin::Float => self.call_float(call),
            Builtin::Range => self.call_range(call),
            Builtin::Slice => self.call_slice(call),
        }
    }

    /// Evaluate `float(x)` of a number, a bool or a string.
    ///
    /// `"nan"`, `"inf"`, `"-inf"` and `"infinity"` are valid in any case.
    fn call_float(&mut self, call: &ast::ExprCall) -> Result<Value, ConfigError> {
        let bound = self.bind_positional(call, "float()", &["x"], 1)?;
        let arg = bound[0].expect("x is required");
        let value = self.eval_expr(arg)?;
        if let Value::Bool(flag) = value {
            return Ok(Value::Float(f64::from(u8::from(flag))));
        }
        if let Value::Str(spelling) = &value {
            return parse_float(spelling).map(Value::Float).ok_or_else(|| {
                self.error(
                    ConfigErrorKind::ArgumentError(format!(
                        "float() could not parse '{spelling}' as a number"
                    )),
                    arg,
                )
            });
        }
        value.as_f64().map(Value::Float).ok_or_else(|| {
            self.error(
                ConfigErrorKind::ArgumentError(format!(
                    "float() requires a number or a numeric string, got {}",
                    value.type_name()
                )),
                arg,
            )
        })
    }

    /// The `start`, `stop` and `step` of a call: one argument is the stop, two are
    /// start and stop.
    fn bind_bounds(
        &mut self,
        call: &ast::ExprCall,
        symbol: &str,
        kind: BoundKind,
    ) -> Result<SliceBounds, ConfigError> {
        let (start, stop, step) = match call.args.as_slice() {
            [stop] => (None, Some(stop), None),
            [start, stop] => (Some(start), Some(stop), None),
            [start, stop, step] => (Some(start), Some(stop), Some(step)),
            [] => {
                return Err(self.error(
                    ConfigErrorKind::ArgumentError(format!(
                        "{symbol} takes at least 1 positional argument (0 given)"
                    )),
                    call,
                ));
            }
            args => {
                return Err(self.error(
                    ConfigErrorKind::ArgumentError(too_many_positional_arguments(
                        symbol,
                        3,
                        args.len(),
                    )),
                    call,
                ));
            }
        };
        Ok(SliceBounds {
            start: self.bind_bound(start, symbol, kind)?,
            stop: self.bind_bound(stop, symbol, kind)?,
            step: self.bind_bound(step, symbol, kind)?,
        })
    }

    /// One bound as an integer, or None.
    fn bind_bound(
        &mut self,
        expr: Option<&ast::Expr>,
        symbol: &str,
        kind: BoundKind,
    ) -> Result<Option<i64>, ConfigError> {
        let Some(expr) = expr else {
            return Ok(None);
        };
        let value = self.eval_expr(expr)?;
        match value {
            Value::Int(n) => Ok(Some(n)),
            Value::None if kind == BoundKind::IntOrNone => Ok(None),
            _ => Err(self.error(
                ConfigErrorKind::ArgumentError(format!(
                    "{symbol} arguments must be {}, got {}",
                    kind.expected(),
                    value.type_name()
                )),
                expr,
            )),
        }
    }

    /// Evaluate `range(...)` to a list.
    fn call_range(&mut self, call: &ast::ExprCall) -> Result<Value, ConfigError> {
        let SliceBounds { start, stop, step } =
            self.bind_bounds(call, "range()", BoundKind::Int)?;
        let step = i128::from(step.unwrap_or(1));
        if step == 0 {
            return Err(self.error(
                ConfigErrorKind::ArgumentError("range() step must not be zero".to_string()),
                call,
            ));
        }
        let stop = i128::from(stop.unwrap_or(0));
        let mut current = i128::from(start.unwrap_or(0));
        let mut items = Vec::new();
        while (step > 0 && current < stop) || (step < 0 && current > stop) {
            // The value lies between two bounds that are both `i64`.
            items.push(Value::Int(current as i64));
            current += step;
        }
        Ok(Value::List(items))
    }

    fn call_slice(&mut self, call: &ast::ExprCall) -> Result<Value, ConfigError> {
        Ok(Value::Slice(self.bind_bounds(
            call,
            "slice()",
            BoundKind::IntOrNone,
        )?))
    }
}
