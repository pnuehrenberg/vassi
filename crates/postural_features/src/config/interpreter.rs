//! Interprets the parsed Python of a config file and builds the expression graph.

use std::collections::HashMap;

use rustpython_parser::ast;

use super::builtins::{Builtin, UNAVAILABLE_BUILTINS};
use super::callable::{CONFIG_PACKAGE, ReceiverKind};
use super::error::{ConfigError, ConfigErrorKind, suggest_name};
use super::parser::{ErrorSite, offset_to_line_col};
use super::registry;
use super::types::*;

pub struct ConfigInterpreter {
    /// Source text, for the lines and columns of errors.
    pub(crate) source: String,
    /// Source name (file path or "<config>").
    pub(crate) source_name: String,
    pub(crate) scope: HashMap<String, Value>,
    /// The expressions `.compile()` was called on, with the line of the call.
    pub(crate) compile_calls: Vec<(usize, ExprValue)>,
}

impl ConfigInterpreter {
    pub fn new(source: &str, source_name: &str) -> Self {
        Self {
            source: source.to_string(),
            source_name: source_name.to_string(),
            scope: Builtin::ALL
                .iter()
                .map(|builtin| {
                    (
                        builtin.name().to_string(),
                        Value::Builtin(builtin.name().to_string()),
                    )
                })
                .collect(),
            compile_calls: Vec::new(),
        }
    }

    pub(crate) fn loc(&self, offset: u32) -> (usize, usize) {
        offset_to_line_col(&self.source, offset)
    }

    pub(crate) fn node_loc(&self, node: &impl ErrorSite) -> (usize, usize) {
        self.loc(node.error_offset().into())
    }

    pub(crate) fn error(&self, kind: ConfigErrorKind, node: &impl ErrorSite) -> ConfigError {
        let (line, col) = self.node_loc(node);
        ConfigError::new(kind, &self.source_name).with_location(line, col)
    }

    /// Execute all statements in the config file.
    pub fn execute(&mut self, stmts: &[ast::Stmt]) -> Result<(), ConfigError> {
        if stmts.is_empty() {
            return Err(ConfigError::new(
                ConfigErrorKind::ImportValidation(
                    "config file is empty; expected import statements".to_string(),
                ),
                &self.source_name,
            ));
        }

        // A module docstring may come before the imports.
        let start = usize::from(is_module_docstring(&stmts[0]));

        match stmts.get(start) {
            Some(ast::Stmt::ImportFrom(_)) => {}
            Some(ast::Stmt::Import(import)) => return Err(self.module_import_error(import)),
            other => {
                return Err(self.error(
                    ConfigErrorKind::ImportValidation(format!(
                        "first statement must be an import (e.g., {})",
                        self.example_import(),
                    )),
                    other.unwrap_or(&stmts[0]),
                ));
            }
        }

        let mut body_start = start;
        for (i, stmt) in stmts.iter().enumerate().skip(start) {
            if matches!(stmt, ast::Stmt::ImportFrom(_)) {
                self.validate_import(stmt)?;
                body_start = i + 1;
            } else {
                break;
            }
        }

        for stmt in &stmts[body_start..] {
            self.execute_stmt(stmt)?;
        }

        Ok(())
    }

    fn example_import(&self) -> String {
        format!("'from {CONFIG_PACKAGE}.expressions.temporal import Point'")
    }

    /// The error for `import module`.
    fn module_import_error(&self, import: &ast::StmtImport) -> ConfigError {
        let module = import.names.first().map_or("", |alias| alias.name.as_str());
        self.error(
            ConfigErrorKind::ImportValidation(format!(
                "'import {module}' is not allowed; a config can only import functions and \
                 classes of {CONFIG_PACKAGE}, for example with {}",
                self.example_import(),
            )),
            import,
        )
    }

    /// The error for a name that `module` does not have in a config.
    fn missing_import_message(&self, name: &str, module: &str, available: &[&str]) -> String {
        if let Some(func) = registry::lookup_function(name) {
            let home = func.module().path();
            return format!("'{name}' is not in {module}; import it from {home}");
        }
        let hint = match suggest_name(name, available.iter().copied()) {
            Some(close) => format!(" (did you mean '{close}'?)"),
            None => format!("; it can import {}", available.join(", ")),
        };
        format!("a config cannot import '{name}' from {module}{hint}")
    }

    /// The error for a name that the config does not define.
    fn undefined_name_error(&self, name: &str, node: &impl ErrorSite) -> ConfigError {
        let hint = if let Some(func) = registry::lookup_function(name) {
            let home = func.module().path();
            Some(format!("add 'from {home} import {name}' to the imports"))
        } else if UNAVAILABLE_BUILTINS.contains(&name) {
            Some(format!(
                "the Python builtins that a config can use are {}",
                Builtin::ALL.map(Builtin::name).join(", ")
            ))
        } else {
            suggest_name(name, self.scope.keys().map(|s| s.as_str()))
                .map(|close| format!("did you mean '{close}'?"))
        };
        self.error(
            ConfigErrorKind::UndefinedVariable {
                name: name.to_string(),
                hint,
            },
            node,
        )
    }

    /// Check an import and put its names in the scope.
    ///
    /// A star import and an alias are errors.
    pub(crate) fn validate_import(&mut self, stmt: &ast::Stmt) -> Result<(), ConfigError> {
        let allowed = registry::allowed_imports();
        match stmt {
            ast::Stmt::ImportFrom(import) => {
                let module = import.module.as_ref().map(|id| id.as_str()).unwrap_or("");

                let allowed_names = allowed
                    .iter()
                    .find(|(m, _)| m.as_str() == module)
                    .map(|(_, names)| names.as_slice())
                    .ok_or_else(|| {
                        let modules: Vec<&str> = allowed.iter().map(|(m, _)| m.as_str()).collect();
                        self.error(
                            ConfigErrorKind::ImportValidation(format!(
                                "unknown module '{module}'; allowed modules: {}",
                                modules.join(", ")
                            )),
                            stmt,
                        )
                    })?;

                if import.names.len() == 1 && import.names[0].name.as_str() == "*" {
                    return Err(self.error(
                        ConfigErrorKind::ImportValidation(
                            "star imports ('import *') are not allowed; \
                             import names explicitly"
                                .to_string(),
                        ),
                        stmt,
                    ));
                }

                for alias in &import.names {
                    let name = alias.name.as_str();

                    if alias.asname.is_some() {
                        return Err(self.error(
                            ConfigErrorKind::ImportValidation(format!(
                                "import aliases are not supported: 'import {name} as ...'"
                            )),
                            stmt,
                        ));
                    }

                    if !allowed_names.contains(&name) {
                        return Err(self.error(
                            ConfigErrorKind::ImportValidation(self.missing_import_message(
                                name,
                                module,
                                allowed_names,
                            )),
                            stmt,
                        ));
                    }

                    self.scope
                        .insert(name.to_string(), Value::Builtin(name.to_string()));
                }

                Ok(())
            }
            _ => Err(self.error(
                ConfigErrorKind::ImportValidation(
                    "expected 'from <module> import ...' statement".to_string(),
                ),
                stmt,
            )),
        }
    }

    /// Execute a single statement.
    fn execute_stmt(&mut self, stmt: &ast::Stmt) -> Result<(), ConfigError> {
        match stmt {
            ast::Stmt::Assign(assign) => {
                if assign.targets.len() != 1 {
                    return Err(self.error(
                        ConfigErrorKind::UnsupportedSyntax(
                            "only single assignment targets are supported (e.g., x = ...)".to_string(),
                        ),
                        stmt,
                    ));
                }
                let target = &assign.targets[0];
                let name = match target {
                    ast::Expr::Name(n) => n.id.to_string(),
                    _ => {
                        return Err(self.error(
                            ConfigErrorKind::UnsupportedSyntax(
                                "only simple name assignments are supported (e.g., x = ..., not a.b = ... or a[0] = ...)"
                                    .to_string(),
                            ),
                            target,
                        ));
                    }
                };
                if registry::is_builtin_name(&name) {
                    return Err(self.error(
                        ConfigErrorKind::BuiltinReassignment(name),
                        target,
                    ));
                }
                let value = self.eval_expr(&assign.value)?;
                self.scope.insert(name, value);
                Ok(())
            }
            ast::Stmt::Expr(expr_stmt) => {
                // Usually `.compile()`
                let _value = self.eval_expr(&expr_stmt.value)?;
                Ok(())
            }
            ast::Stmt::Import(import) => Err(self.module_import_error(import)),
            ast::Stmt::ImportFrom(_) => Err(self.error(
                ConfigErrorKind::UnsupportedSyntax(
                    "import statements must appear at the top of the file, before any other statements".to_string()
                ),
                stmt,
            )),
            other => {
                let kind = unsupported_stmt_kind(other);
                Err(self.error(
                    ConfigErrorKind::UnsupportedSyntax(format!(
                        "{kind} are not allowed in config files"
                    )),
                    other,
                ))
            }
        }
    }

    // =========================================================================
    // Expression evaluation
    // =========================================================================

    pub(crate) fn eval_expr(&mut self, expr: &ast::Expr) -> Result<Value, ConfigError> {
        match expr {
            ast::Expr::Name(name) => self.eval_name(name),
            ast::Expr::Call(call) => self.eval_call(call),
            ast::Expr::Constant(constant) => self.eval_constant(constant),
            ast::Expr::List(list) => self.eval_list(list),
            ast::Expr::UnaryOp(unary) => self.eval_unary(unary),
            ast::Expr::Attribute(attr) => self.eval_attribute(attr),
            other => Err(self.error(
                ConfigErrorKind::UnsupportedSyntax(
                    unsupported_syntax(other)
                        .unwrap_or("this syntax is not supported in config files")
                        .to_string(),
                ),
                other,
            )),
        }
    }

    pub(crate) fn eval_name(&self, name: &ast::ExprName) -> Result<Value, ConfigError> {
        let id = name.id.as_str();
        match self.scope.get(id) {
            Some(value) => Ok(value.clone()),
            None => Err(self.undefined_name_error(id, name)),
        }
    }

    pub(crate) fn eval_constant(&self, constant: &ast::ExprConstant) -> Result<Value, ConfigError> {
        match &constant.value {
            ast::Constant::Int(n) => {
                let val = n.to_string().parse::<i64>().map_err(|_| {
                    self.error(
                        ConfigErrorKind::ArgumentError(format!("integer literal too large: {n}")),
                        constant,
                    )
                })?;
                Ok(Value::Int(val))
            }
            ast::Constant::Float(f) => Ok(Value::Float(*f)),
            ast::Constant::Str(s) => Ok(Value::Str(s.clone())),
            ast::Constant::Bool(b) => Ok(Value::Bool(*b)),
            ast::Constant::None => Ok(Value::None),
            ast::Constant::Bytes(_) => Err(self.unsupported_literal("bytes literals", constant)),
            ast::Constant::Complex { .. } => {
                Err(self.unsupported_literal("complex numbers", constant))
            }
            ast::Constant::Ellipsis => Err(self.unsupported_literal("'...' literals", constant)),
            ast::Constant::Tuple(_) => Err(self.unsupported_literal("tuples", constant)),
        }
    }

    fn unsupported_literal(&self, kind: &str, constant: &ast::ExprConstant) -> ConfigError {
        self.error(
            ConfigErrorKind::UnsupportedSyntax(format!("{kind} are not supported in config files")),
            constant,
        )
    }

    fn eval_list(&mut self, list: &ast::ExprList) -> Result<Value, ConfigError> {
        let items: Vec<Value> = list
            .elts
            .iter()
            .map(|e| self.eval_expr(e))
            .collect::<Result<_, _>>()?;
        Ok(Value::List(items))
    }

    /// The kind of a value that has methods and properties, or an error.
    fn receiver_kind(
        &self,
        receiver: &Value,
        name: &str,
        action: &str,
        node: &impl ErrorSite,
    ) -> Result<ReceiverKind, ConfigError> {
        match receiver {
            Value::Expr(_) => Ok(ReceiverKind::Expr),
            Value::Segment(_) => Ok(ReceiverKind::Segment),
            Value::Layout(_) => Ok(ReceiverKind::Layout),
            _ => Err(self.error(
                ConfigErrorKind::TypeMismatch(format!(
                    "cannot {action} '{name}' on {}",
                    receiver.type_name()
                )),
                node,
            )),
        }
    }

    /// Read a property. The name of a method gives an error that says the
    /// parentheses are missing.
    fn eval_attribute(&mut self, attr: &ast::ExprAttribute) -> Result<Value, ConfigError> {
        let receiver = self.eval_expr(&attr.value)?;
        let attr_name = attr.attr.as_str();
        let recv_kind = self.receiver_kind(&receiver, attr_name, "read attribute", attr)?;
        if let Some(prop) = registry::lookup_property(recv_kind, attr_name) {
            return prop.get(self, receiver, attr);
        }
        if registry::lookup_method(recv_kind, attr_name).is_some() {
            return Err(self.error(
                ConfigErrorKind::UnsupportedSyntax(format!(
                    "{}.{attr_name} is a method; write .{attr_name}() with parentheses",
                    receiver.type_name()
                )),
                attr,
            ));
        }
        Err(self.error(
            ConfigErrorKind::TypeMismatch(format!(
                "{} has no attribute '{attr_name}'",
                receiver.type_name()
            )),
            attr,
        ))
    }

    /// Evaluate a unary operation, which is the minus of a number.
    fn eval_unary(&mut self, unary: &ast::ExprUnaryOp) -> Result<Value, ConfigError> {
        let symbol = match unary.op {
            ast::UnaryOp::USub => {
                let operand = self.eval_expr(&unary.operand)?;
                return match operand {
                    Value::Int(n) => Ok(Value::Int(-n)),
                    Value::Float(f) => Ok(Value::Float(-f)),
                    _ => Err(self.error(
                        ConfigErrorKind::TypeMismatch(format!(
                            "unary minus requires int or float, got {}",
                            operand.type_name()
                        )),
                        unary,
                    )),
                };
            }
            ast::UnaryOp::UAdd => "+",
            ast::UnaryOp::Not => "not",
            ast::UnaryOp::Invert => "~",
        };
        Err(self.error(
            ConfigErrorKind::UnsupportedSyntax(format!(
                "the operator '{symbol}' is not supported in config files"
            )),
            unary,
        ))
    }

    // =========================================================================
    // Call evaluation — registry-based dispatch
    // =========================================================================

    fn eval_call(&mut self, call: &ast::ExprCall) -> Result<Value, ConfigError> {
        // The number of positional arguments is known without evaluating them.
        if let Some(unpacked) = call
            .args
            .iter()
            .find(|arg| matches!(arg, ast::Expr::Starred(_)))
        {
            return self.eval_expr(unpacked);
        }
        match call.func.as_ref() {
            ast::Expr::Attribute(attr) => {
                // `StaticScalar` is a class name here and no value with methods.
                // `constant` is the one method that is called on a class.
                if let ast::Expr::Name(name) = attr.value.as_ref() {
                    let id = name.id.as_str();
                    if id == "StaticScalar" && attr.attr.as_str() == "constant" {
                        if !self.scope.contains_key(id) {
                            return Err(self.undefined_name_error(id, call));
                        }
                        return self.dispatch_scalar_constant(call);
                    }
                }

                let receiver = self.eval_expr(&attr.value)?;
                let method_name = attr.attr.as_str();
                let recv_kind = self.receiver_kind(&receiver, method_name, "call method", call)?;
                match registry::lookup_method(recv_kind, method_name) {
                    Some(method) => {
                        self.check_declared_keywords(
                            call,
                            method_name,
                            method.positional_params(),
                            method.keyword_only_params(),
                        )?;
                        method.call(self, receiver, call)
                    }
                    None => {
                        if registry::lookup_property(recv_kind, method_name).is_some() {
                            return Err(self.error(
                                ConfigErrorKind::TypeMismatch(format!(
                                    "{}.{method_name} is a property; write .{method_name} without parentheses",
                                    receiver.type_name()
                                )),
                                call,
                            ));
                        }
                        Err(self.error(
                            ConfigErrorKind::TypeMismatch(format!(
                                "{} has no method '{method_name}'",
                                receiver.type_name()
                            )),
                            call,
                        ))
                    }
                }
            }
            ast::Expr::Name(name) => {
                let fn_name = name.id.as_str();

                // The Python builtins need no import.
                if let Some(builtin) = Builtin::from_name(fn_name) {
                    return self.call_builtin(builtin, call);
                }

                if !self.scope.contains_key(fn_name) {
                    return Err(self.undefined_name_error(fn_name, call));
                }

                match registry::lookup_function(fn_name) {
                    Some(func) => {
                        self.check_declared_keywords(
                            call,
                            fn_name,
                            func.positional_params(),
                            func.keyword_only_params(),
                        )?;
                        func.call(self, call)
                    }
                    None => Err(self.error(
                        ConfigErrorKind::TypeMismatch(format!("'{fn_name}' is not callable")),
                        call,
                    )),
                }
            }
            _ => Err(self.error(
                ConfigErrorKind::UnsupportedSyntax(
                    "only named function calls and method calls are supported".to_string(),
                ),
                call,
            )),
        }
    }

    /// Handle `StaticScalar.constant(values)`.
    fn dispatch_scalar_constant(&mut self, call: &ast::ExprCall) -> Result<Value, ConfigError> {
        // The registry checks the keywords of every other call.
        self.check_declared_keywords(call, "constant", &["values"], &[])?;
        let bound = self.bind_positional(call, "constant()", &["values"], 1)?;
        let values_expr = bound[0].expect("values is required");
        let value = self.eval_expr(values_expr)?;

        let items = match &value {
            Value::List(items) => items,
            _ => {
                return Err(self.error(
                    ConfigErrorKind::ArgumentError(format!(
                        "constant() requires a list of numbers, got {}",
                        value.type_name()
                    )),
                    values_expr,
                ));
            }
        };

        if items.is_empty() {
            return Err(self.error(
                ConfigErrorKind::ArgumentError(
                    "constant() requires at least one value".to_string(),
                ),
                values_expr,
            ));
        }

        let nodes: Vec<std::sync::Arc<crate::logical::LogicalNode>> = items
            .iter()
            .map(|item| match item {
                Value::Float(f) => Ok(std::sync::Arc::new(crate::logical::LogicalNode::Constant(
                    *f,
                ))),
                Value::Int(i) => Ok(std::sync::Arc::new(crate::logical::LogicalNode::Constant(
                    *i as f64,
                ))),
                _ => Err(self.error(
                    ConfigErrorKind::ArgumentError(format!(
                        "constant() list items must be numbers, got {}",
                        item.type_name()
                    )),
                    values_expr,
                )),
            })
            .collect::<Result<Vec<_>, _>>()?;

        let node = if nodes.len() == 1 {
            nodes.into_iter().next().expect("the list has one node")
        } else {
            crate::logical::LogicalNode::concatenate_all(nodes)
                .map_err(|e| self.error(ConfigErrorKind::ArgumentError(e), values_expr))?
        };

        Ok(ExprValue::into_value_arc(
            node,
            None,
            ExprType {
                geom: GeomKind::Scalar,
                shift: ShiftKind::Unshifted,
                dim: DimKind::Static,
            },
        ))
    }
}

/// Whether a statement is a string alone, which is a docstring.
fn is_module_docstring(stmt: &ast::Stmt) -> bool {
    matches!(
        stmt,
        ast::Stmt::Expr(expr)
            if matches!(
                expr.value.as_ref(),
                ast::Expr::Constant(c) if matches!(c.value, ast::Constant::Str(_))
            )
    )
}

/// Why a config cannot contain an expression, and what to write in its place. `None`
/// for an expression that it can contain.
pub(crate) fn unsupported_syntax(expr: &ast::Expr) -> Option<&'static str> {
    Some(match expr {
        ast::Expr::Name(_)
        | ast::Expr::Call(_)
        | ast::Expr::Constant(_)
        | ast::Expr::List(_)
        | ast::Expr::UnaryOp(_)
        | ast::Expr::Attribute(_) => return None,
        ast::Expr::BoolOp(_) | ast::Expr::BinOp(_) | ast::Expr::Compare(_) => {
            "operators (+, -, *, /, ==, etc.) are not allowed; use method calls like .add(), \
             .subtract()"
        }
        ast::Expr::Tuple(_) => {
            "tuples are not supported in config files; use a list, such as [1, 2]"
        }
        ast::Expr::ListComp(_)
        | ast::Expr::SetComp(_)
        | ast::Expr::DictComp(_)
        | ast::Expr::GeneratorExp(_) => {
            "comprehensions are not supported in config files; write out the list or use range()"
        }
        ast::Expr::JoinedStr(_) | ast::Expr::FormattedValue(_) => {
            "f-strings are not supported in config files; write out the text"
        }
        ast::Expr::Subscript(_) | ast::Expr::Slice(_) => {
            "indexing with [...] is not supported in config files; write out the value, or \
             select features with .select([...])"
        }
        ast::Expr::Starred(_) => {
            "unpacking with * is not supported in config files; write out the values"
        }
        ast::Expr::Dict(_) => "dictionaries are not supported in config files",
        ast::Expr::Set(_) => "sets are not supported in config files",
        ast::Expr::Lambda(_) => "lambda functions are not supported in config files",
        ast::Expr::IfExp(_) => "'if' expressions are not supported in config files",
        ast::Expr::NamedExpr(_) => {
            "assignments with := are not supported in config files; assign on a separate line"
        }
        ast::Expr::Await(_) => "'await' is not supported in config files",
        ast::Expr::Yield(_) | ast::Expr::YieldFrom(_) => "'yield' is not supported in config files",
    })
}

/// The name of a statement that a config cannot contain.
fn unsupported_stmt_kind(stmt: &ast::Stmt) -> &'static str {
    match stmt {
        ast::Stmt::If(_) => "'if' statements",
        ast::Stmt::For(_) | ast::Stmt::AsyncFor(_) => "'for' loops",
        ast::Stmt::While(_) => "'while' loops",
        ast::Stmt::FunctionDef(_) => "function definitions",
        ast::Stmt::AsyncFunctionDef(_) => "async function definitions",
        ast::Stmt::ClassDef(_) => "class definitions",
        ast::Stmt::Try(_) | ast::Stmt::TryStar(_) => "'try' statements",
        ast::Stmt::With(_) | ast::Stmt::AsyncWith(_) => "'with' statements",
        ast::Stmt::Match(_) => "'match' statements",
        ast::Stmt::AugAssign(_) => "augmented assignments (+=, -=, etc.)",
        ast::Stmt::AnnAssign(_) => "annotated assignments",
        ast::Stmt::Pass(_) => "'pass' statements",
        ast::Stmt::Delete(_) => "'del' statements",
        ast::Stmt::Return(_) => "'return' statements",
        ast::Stmt::Raise(_) => "'raise' statements",
        ast::Stmt::Assert(_) => "'assert' statements",
        ast::Stmt::Global(_) => "'global' statements",
        ast::Stmt::Nonlocal(_) => "'nonlocal' statements",
        ast::Stmt::Break(_) => "'break' statements",
        ast::Stmt::Continue(_) => "'continue' statements",
        ast::Stmt::TypeAlias(_) => "type aliases",
        ast::Stmt::Assign(_)
        | ast::Stmt::Expr(_)
        | ast::Stmt::Import(_)
        | ast::Stmt::ImportFrom(_) => "these statements",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::error::ConfigErrorKind;

    #[test]
    fn import_from_another_package_is_refused() {
        let src = "from postural_features.common import distance\n";
        let mut interp = ConfigInterpreter::new(src, "<test>");
        let stmts = crate::config::parser::parse_source(src, "<test>").unwrap();
        let err = interp.validate_import(&stmts[0]).unwrap_err();
        match err.kind {
            ConfigErrorKind::ImportValidation(msg) => assert_eq!(
                msg,
                "unknown module 'postural_features.common'; allowed modules: \
                 vassi.postural_features, vassi.postural_features.common, \
                 vassi.postural_features.expressions.static, \
                 vassi.postural_features.expressions.temporal"
            ),
            other => panic!("expected ImportValidation, got {other:?}"),
        }
    }

    #[test]
    fn leading_docstring_is_skipped_before_import_check() {
        let src =
            "\"\"\"module docstring\"\"\"\nfrom vassi.postural_features.common import distance\n";
        let mut interp = ConfigInterpreter::new(src, "<test>");
        let stmts = crate::config::parser::parse_source(src, "<test>").unwrap();
        interp
            .execute(&stmts)
            .expect("a leading module docstring should be allowed before the imports");
    }

    #[test]
    fn docstring_only_file_still_requires_an_import() {
        let src = "\"\"\"only a docstring, no import\"\"\"\n";
        let mut interp = ConfigInterpreter::new(src, "<test>");
        let stmts = crate::config::parser::parse_source(src, "<test>").unwrap();
        let err = interp.execute(&stmts).unwrap_err();
        assert!(
            err.to_string()
                .contains("first statement must be an import"),
            "msg: {err}"
        );
    }

    #[test]
    fn leading_non_docstring_statement_still_rejected() {
        let src = "x = 1\nfrom vassi.postural_features.common import distance\n";
        let mut interp = ConfigInterpreter::new(src, "<test>");
        let stmts = crate::config::parser::parse_source(src, "<test>").unwrap();
        let err = interp.execute(&stmts).unwrap_err();
        assert!(
            err.to_string()
                .contains("first statement must be an import"),
            "msg: {err}"
        );
    }

    #[test]
    fn first_statement_error_shows_an_import() {
        let src = "x = 1\n";
        let mut interp = ConfigInterpreter::new(src, "<test>");
        let stmts = crate::config::parser::parse_source(src, "<test>").unwrap();
        let err = interp.execute(&stmts).unwrap_err();
        assert!(
            err.to_string()
                .contains("'from vassi.postural_features.expressions.temporal import Point'"),
            "msg: {err}"
        );
    }
}
