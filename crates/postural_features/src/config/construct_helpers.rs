//! Sources, layouts, `concatenate()` and the `cached_*()` functions.

use std::sync::Arc;

use rustpython_parser::ast;

use crate::layout::Layout;
use crate::logical::{CacheReferencer, LogicalNode};
use crate::primitives::below_minimum;

use super::error::{ConfigError, ConfigErrorKind};
use super::interpreter::ConfigInterpreter;
use super::types::*;

impl ConfigInterpreter {
    /// The arguments `(name, cardinality)` of the source constructors and of the
    /// `cached_*` functions, the second one not yet evaluated.
    fn bind_source_arguments<'a>(
        &mut self,
        call: &'a ast::ExprCall,
        symbol: &str,
    ) -> Result<(String, &'a ast::Expr), ConfigError> {
        let bound =
            self.bind_positional(call, &format!("{symbol}()"), &["name", "cardinality"], 2)?;
        let name_expr = bound[0].expect("name is required");
        let card_expr = bound[1].expect("cardinality is required");
        let name_val = self.eval_expr(name_expr)?;
        let Value::Str(name) = &name_val else {
            return Err(self.error(
                ConfigErrorKind::ArgumentError(format!(
                    "name must be a string, got {}",
                    name_val.type_name()
                )),
                name_expr,
            ));
        };
        if name.is_empty() {
            return Err(self.error(
                ConfigErrorKind::ArgumentError("name must not be empty".to_string()),
                name_expr,
            ));
        }
        Ok((name.clone(), card_expr))
    }

    /// A cardinality of at least 1, from an integer or from a [`Layout`].
    fn eval_cardinality(
        &mut self,
        card_expr: &ast::Expr,
    ) -> Result<(usize, Option<Arc<Layout>>), ConfigError> {
        let card_val = self.eval_expr(card_expr)?;
        let (written, layout) = match &card_val {
            Value::Int(n) => (*n, None),
            Value::Layout(layout) => (layout.cardinality() as i64, Some(Arc::clone(layout))),
            _ => {
                return Err(self.error(
                    ConfigErrorKind::ArgumentError(format!(
                        "cardinality must be an integer or Layout, got {}",
                        card_val.type_name()
                    )),
                    card_expr,
                ));
            }
        };
        match usize::try_from(written) {
            Ok(cardinality) if cardinality >= 1 => Ok((cardinality, layout)),
            _ => Err(self.error(
                ConfigErrorKind::ArgumentError(below_minimum("cardinality", 1, written)),
                card_expr,
            )),
        }
    }

    /// Read a named source: `Point`, `Vector`, `Scalar` and their static forms.
    pub(crate) fn construct_source(
        &mut self,
        call: &ast::ExprCall,
        symbol: &str,
        geom: GeomKind,
        dim: DimKind,
    ) -> Result<Value, ConfigError> {
        let (name, card_expr) = self.bind_source_arguments(call, symbol)?;
        let (cardinality, layout) = self.eval_cardinality(card_expr)?;
        let dimensionality = geom.dimensionality();
        let node = match dim {
            DimKind::Temporal => {
                LogicalNode::input(&name, cardinality, dimensionality, layout.clone())
            }
            DimKind::Static => {
                LogicalNode::static_input(&name, cardinality, dimensionality, layout.clone())
            }
        };
        let node = node.map_err(|e| self.error(ConfigErrorKind::ArgumentError(e), call))?;
        Ok(ExprValue::into_value(
            node,
            layout,
            ExprType {
                geom,
                shift: ShiftKind::Unshifted,
                dim,
            },
        ))
    }

    pub(crate) fn construct_layout(&self, call: &ast::ExprCall) -> Result<Value, ConfigError> {
        self.check_no_extra_kwargs(call, &[])?;
        if !call.args.is_empty() {
            return Err(self.error(
                ConfigErrorKind::ArgumentError(
                    "Layout() takes no arguments; use .entry() to add entries".to_string(),
                ),
                call,
            ));
        }
        Ok(Value::Layout(Arc::new(Layout::new())))
    }

    /// `concatenate([expr1, expr2, ...])`
    pub(crate) fn call_concatenate(&mut self, call: &ast::ExprCall) -> Result<Value, ConfigError> {
        let bound = self.bind_positional(call, "concatenate()", &["items"], 1)?;
        let items_expr = bound[0].expect("items is required");
        let list_val = self.eval_expr(items_expr)?;
        let items = match list_val {
            Value::List(items) => items,
            _ => {
                return Err(self.error(
                    ConfigErrorKind::ArgumentError(format!(
                        "concatenate() requires a list, got {}",
                        list_val.type_name()
                    )),
                    items_expr,
                ));
            }
        };
        if items.is_empty() {
            return Err(self.error(
                ConfigErrorKind::ArgumentError(
                    "concatenate() requires at least one item".to_string(),
                ),
                call,
            ));
        }

        let mut nodes = Vec::with_capacity(items.len());
        let mut result_shift = ShiftKind::Unshifted;
        let mut result_dim = DimKind::Static;
        let mut has_unshifted = false;
        for item in &items {
            match Self::value_to_scalar_node(item) {
                Some((node, ty)) => {
                    nodes.push(node);
                    has_unshifted |= ty.shift == ShiftKind::Unshifted;
                    let running = ExprType {
                        geom: GeomKind::Scalar,
                        shift: result_shift,
                        dim: result_dim,
                    };
                    result_shift = running.combine_shift(ty);
                    result_dim = running.combine_dim(ty);
                }
                None => {
                    return Err(self.error(
                        ConfigErrorKind::ArgumentError(format!(
                            "concatenate() items must be Scalar expressions or numbers, got {}",
                            item.type_name()
                        )),
                        items_expr,
                    ));
                }
            }
        }
        if result_shift == ShiftKind::HasShift && has_unshifted {
            return Err(self.error(
                ConfigErrorKind::TypeMismatch(
                    "concatenate() cannot mix ShiftedScalar with Scalar, StaticScalar, or a \
                     number; finalize_shift() the shifted input(s) first"
                        .to_string(),
                ),
                call,
            ));
        }
        let result = LogicalNode::concatenate_all(nodes)
            .map_err(|e| self.error(ConfigErrorKind::ArgumentError(e), call))?;
        Ok(ExprValue::into_value_arc(
            result,
            None,
            ExprType {
                geom: GeomKind::Scalar,
                shift: result_shift,
                dim: result_dim,
            },
        ))
    }

    /// Read a cache by its name.
    ///
    /// `referencer` gives the name for errors, the type of the expression and the
    /// number of values per feature. The names of a [`Layout`] work as on a source.
    pub(crate) fn call_cached(
        &mut self,
        call: &ast::ExprCall,
        referencer: CacheReferencer,
    ) -> Result<Value, ConfigError> {
        let (name, card_expr) = self.bind_source_arguments(call, referencer.name())?;
        let (cardinality, layout) = self.eval_cardinality(card_expr)?;
        Ok(ExprValue::into_value(
            LogicalNode::CacheLoad {
                name,
                cardinality,
                referencer,
            },
            layout,
            ExprType::from(referencer),
        ))
    }
}
