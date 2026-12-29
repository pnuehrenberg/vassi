//! Binds the arguments of a call to parameters, as Python does.
//!
//! A parameter before the `*` of the `.pyi` signature can be given by position or
//! by keyword. [`ConfigInterpreter::check_declared_keywords`] has already refused
//! every keyword the function does not declare.

use rustpython_parser::ast;

use super::error::{ConfigError, ConfigErrorKind};
use super::interpreter::ConfigInterpreter;

/// The error of a call with too many positional arguments.
pub(crate) fn too_many_positional_arguments(symbol: &str, at_most: usize, given: usize) -> String {
    format!(
        "{symbol} takes at most {at_most} positional argument{} ({given} given)",
        if at_most == 1 { "" } else { "s" }
    )
}

impl ConfigInterpreter {
    /// The expression of each parameter in `params`, or `None` for one that is
    /// omitted. The first `required` parameters cannot be omitted.
    ///
    /// The errors come in the order of Python:
    /// - too many positional arguments
    /// - a parameter given by position and by keyword
    /// - a required parameter that is missing
    pub(crate) fn bind_positional<'a>(
        &self,
        call: &'a ast::ExprCall,
        symbol: &str,
        params: &[&str],
        required: usize,
    ) -> Result<Vec<Option<&'a ast::Expr>>, ConfigError> {
        debug_assert!(required <= params.len());

        if call.args.len() > params.len() {
            return Err(self.error(
                ConfigErrorKind::ArgumentError(too_many_positional_arguments(
                    symbol,
                    params.len(),
                    call.args.len(),
                )),
                call,
            ));
        }

        let mut bound: Vec<Option<&ast::Expr>> = Vec::with_capacity(params.len());
        for (i, &param) in params.iter().enumerate() {
            let positional = call.args.get(i);
            let keyword = call
                .keywords
                .iter()
                .find(|kw| kw.arg.as_ref().map(|id| id.as_str()) == Some(param))
                .map(|kw| &kw.value);

            let slot = match (positional, keyword) {
                (Some(_), Some(_)) => {
                    return Err(self.error(
                        ConfigErrorKind::ArgumentError(format!(
                            "{symbol} got multiple values for argument '{param}'"
                        )),
                        call,
                    ));
                }
                (Some(expr), None) => Some(expr),
                (None, Some(expr)) => Some(expr),
                (None, None) => {
                    if i < required {
                        return Err(self.error(
                            ConfigErrorKind::ArgumentError(format!(
                                "{symbol} missing required argument '{param}'"
                            )),
                            call,
                        ));
                    }
                    None
                }
            };
            bound.push(slot);
        }

        Ok(bound)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::parser::parse_source;

    fn parse_call(src: &str) -> ast::ExprCall {
        let wrapped = format!("{src}\n");
        let stmts = parse_source(&wrapped, "<test>").expect("parse");
        match &stmts[0] {
            ast::Stmt::Expr(e) => match e.value.as_ref() {
                ast::Expr::Call(c) => c.clone(),
                other => panic!("expected call, got {other:?}"),
            },
            other => panic!("expected expr stmt, got {other:?}"),
        }
    }

    fn interp() -> ConfigInterpreter {
        ConfigInterpreter::new("", "<test>")
    }

    /// The source text of each bound expression, or "None".
    fn slot_names(bound: &[Option<&ast::Expr>]) -> Vec<String> {
        bound
            .iter()
            .map(|slot| match slot {
                Some(ast::Expr::Name(n)) => n.id.to_string(),
                Some(_) => "<expr>".to_string(),
                None => "None".to_string(),
            })
            .collect()
    }

    #[test]
    fn positional_only_binds_in_order() {
        let i = interp();
        let call = parse_call("f(a, b)");
        let bound = i
            .bind_positional(&call, "f()", &["left", "right"], 2)
            .expect("bind");
        assert_eq!(slot_names(&bound), vec!["a", "b"]);
    }

    #[test]
    fn all_keyword_binds_by_name() {
        let i = interp();
        let call = parse_call("f(right=b, left=a)");
        let bound = i
            .bind_positional(&call, "f()", &["left", "right"], 2)
            .expect("bind");
        assert_eq!(slot_names(&bound), vec!["a", "b"]);
    }

    #[test]
    fn mixed_positional_and_keyword() {
        let i = interp();
        let call = parse_call("f(a, right=b)");
        let bound = i
            .bind_positional(&call, "f()", &["left", "right"], 2)
            .expect("bind");
        assert_eq!(slot_names(&bound), vec!["a", "b"]);
    }

    #[test]
    fn duplicate_positional_and_keyword_is_error() {
        let i = interp();
        let call = parse_call("f(a, left=b)");
        let err = i
            .bind_positional(&call, "f()", &["left", "right"], 2)
            .unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("got multiple values for argument 'left'"),
            "msg: {msg}"
        );
    }

    #[test]
    fn missing_required_is_error() {
        let i = interp();
        let call = parse_call("f(a)");
        let err = i
            .bind_positional(&call, "f()", &["left", "right"], 2)
            .unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("missing required argument 'right'"),
            "msg: {msg}"
        );
    }

    #[test]
    fn excess_positional_is_error() {
        let i = interp();
        let call = parse_call("f(a, b, c)");
        let err = i
            .bind_positional(&call, "f()", &["left", "right"], 2)
            .unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("at most 2 positional arguments"), "msg: {msg}");
    }

    #[test]
    fn unknown_keyword_is_error() {
        let i = interp();
        let call = parse_call("f(a, b, nope=1)");
        let err = i
            .check_declared_keywords(&call, "f", &["left", "right"], &["cross"])
            .unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("unexpected keyword argument 'nope'"),
            "msg: {msg}"
        );
    }

    #[test]
    fn keyword_only_name_is_not_unexpected() {
        let i = interp();
        let call = parse_call("f(a, b, cross=True)");
        // The check accepts the keyword-only `cross`, and the binder leaves it out.
        i.check_declared_keywords(&call, "f", &["left", "right"], &["cross"])
            .expect("cross is declared");
        let bound = i
            .bind_positional(&call, "f()", &["left", "right"], 2)
            .expect("bind");
        assert_eq!(slot_names(&bound), vec!["a", "b"]);
    }

    #[test]
    fn kwargs_splat_is_unsupported() {
        let i = interp();
        let call = parse_call("f(a, **rest)");
        let err = i
            .check_declared_keywords(&call, "f", &["left", "right"], &[])
            .unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("**kwargs"), "msg: {msg}");
    }

    #[test]
    fn optional_slot_returns_none_when_omitted() {
        let i = interp();
        let call = parse_call("f()");
        let bound = i
            .bind_positional(&call, "f()", &["other"], 0)
            .expect("bind");
        assert_eq!(slot_names(&bound), vec!["None"]);
    }

    #[test]
    fn optional_slot_binds_by_keyword() {
        let i = interp();
        let call = parse_call("f(other=a)");
        let bound = i
            .bind_positional(&call, "f()", &["other"], 0)
            .expect("bind");
        assert_eq!(slot_names(&bound), vec!["a"]);
    }
}
