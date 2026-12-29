//! Evaluates an argument to a value of one kind.

use std::sync::Arc;

use rustpython_parser::ast;

use crate::builder::ExprBuilder;
use crate::types::{Point, Scalar, Temporal, Unshifted, Vector};

use super::error::{ConfigError, ConfigErrorKind};
use super::interpreter::{ConfigInterpreter, unsupported_syntax};
use super::types::*;

impl ConfigInterpreter {
    pub(crate) fn wrap_as_temporal_point(
        ev: &ExprValue,
    ) -> ExprBuilder<Point, Unshifted, Temporal> {
        ExprBuilder::from_parts(Arc::clone(&ev.node), ev.layout.clone())
    }

    pub(crate) fn wrap_as_temporal_vector(
        ev: &ExprValue,
    ) -> ExprBuilder<Vector, Unshifted, Temporal> {
        ExprBuilder::from_parts(Arc::clone(&ev.node), ev.layout.clone())
    }

    pub(crate) fn wrap_as_temporal_scalar(
        ev: &ExprValue,
    ) -> ExprBuilder<Scalar, Unshifted, Temporal> {
        ExprBuilder::from_parts(Arc::clone(&ev.node), ev.layout.clone())
    }

    pub(crate) fn eval_expr_as_point(
        &mut self,
        expr: &ast::Expr,
        ctx: &str,
    ) -> Result<ExprValue, ConfigError> {
        let val = self.eval_expr(expr)?;
        match &val {
            Value::Expr(e) if e.ty.geom == GeomKind::Point => Ok(e.clone()),
            _ => Err(self.error(
                ConfigErrorKind::TypeMismatch(format!(
                    "{ctx} expects Point, got {}",
                    val.type_name()
                )),
                expr,
            )),
        }
    }

    pub(crate) fn eval_expr_as_vector(
        &mut self,
        expr: &ast::Expr,
        ctx: &str,
    ) -> Result<ExprValue, ConfigError> {
        let val = self.eval_expr(expr)?;
        match &val {
            Value::Expr(e) if e.ty.geom == GeomKind::Vector => Ok(e.clone()),
            _ => Err(self.error(
                ConfigErrorKind::TypeMismatch(format!(
                    "{ctx} expects Vector, got {}",
                    val.type_name()
                )),
                expr,
            )),
        }
    }

    /// A vector, or the unit vector of a segment, as [`extract_direction_node()`](crate::python::common)
    /// does in Python.
    pub(crate) fn eval_expr_as_direction(
        &mut self,
        expr: &ast::Expr,
        ctx: &str,
    ) -> Result<ExprValue, ConfigError> {
        let val = self.eval_expr(expr)?;
        match val {
            Value::Expr(e) if e.ty.geom == GeomKind::Vector => Ok(e),
            Value::Segment(seg) => {
                let ty = seg.combined_ty(GeomKind::Vector);
                Ok(ExprValue {
                    node: seg.direction_node,
                    layout: None,
                    ty,
                })
            }
            _ => Err(self.error(
                ConfigErrorKind::TypeMismatch(format!(
                    "{ctx} expects Vector or Segment, got {}",
                    val.type_name()
                )),
                expr,
            )),
        }
    }

    pub(crate) fn eval_expr_as_segment(
        &mut self,
        expr: &ast::Expr,
        ctx: &str,
    ) -> Result<SegmentValue, ConfigError> {
        let val = self.eval_expr(expr)?;
        match val {
            Value::Segment(seg) => Ok(seg),
            _ => Err(self.error(
                ConfigErrorKind::TypeMismatch(format!(
                    "{ctx} expects Segment, got {}",
                    val.type_name()
                )),
                expr,
            )),
        }
    }

    /// Evaluate a literal or a name.
    pub(crate) fn eval_expr_const(&self, expr: &ast::Expr) -> Result<Value, ConfigError> {
        match expr {
            ast::Expr::Constant(c) => self.eval_constant(c),
            ast::Expr::Name(n) => self.eval_name(n),
            _ => Err(self.error(
                ConfigErrorKind::UnsupportedSyntax(
                    unsupported_syntax(expr)
                        .unwrap_or("expected a literal, such as \"name\", or a variable")
                        .to_string(),
                ),
                expr,
            )),
        }
    }
}
