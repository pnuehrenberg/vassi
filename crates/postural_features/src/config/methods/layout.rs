//! Layout methods and properties.
//!
//! Methods: entry, get.
//! Properties: cardinality, entry_names.

use std::sync::Arc;

use crate::config::callable::{ReceiverKind, config_method, config_property};
use crate::config::error::ConfigErrorKind;
use crate::config::types::*;

// =========================================================================
// entry
// =========================================================================

config_method!(
    LayoutEntry,
    "entry",
    ReceiverKind::Layout,
    params = ["name"],
    |interp, receiver, call| {
        let layout = receiver.into_layout();
        let bound = interp.bind_positional(call, "Layout.entry()", &["name"], 1)?;
        let name_expr = bound[0].expect("name is required");
        let name = interp.require_string_arg(name_expr, "Layout.entry()", false)?;
        let new_layout = (*layout).clone().entry(&name).map_err(|e| {
            interp.error(
                ConfigErrorKind::ArgumentError(format!("Layout.entry() error: {e}")),
                call,
            )
        })?;
        Ok(Value::Layout(Arc::new(new_layout)))
    }
);

// =========================================================================
// get
// =========================================================================

config_method!(
    LayoutGet,
    "get",
    ReceiverKind::Layout,
    params = ["name"],
    |interp, receiver, call| {
        let layout = receiver.into_layout();
        let bound = interp.bind_positional(call, "Layout.get()", &["name"], 1)?;
        let name_expr = bound[0].expect("name is required");
        let name = interp.require_string_arg(name_expr, "Layout.get()", false)?;
        let idx = layout.get(&name).map_err(|e| {
            interp.error(
                ConfigErrorKind::ArgumentError(format!("Layout.get() error: {e}")),
                call,
            )
        })?;
        Ok(Value::Int(idx as i64))
    }
);

// =========================================================================
// cardinality (property)
// =========================================================================

config_property!(
    LayoutCardinality,
    "cardinality",
    ReceiverKind::Layout,
    |_interp, receiver| {
        let layout = receiver.into_layout();
        Ok(Value::Int(layout.cardinality() as i64))
    }
);

// =========================================================================
// entry_names (property)
// =========================================================================

config_property!(
    LayoutEntryNames,
    "entry_names",
    ReceiverKind::Layout,
    |_interp, receiver| {
        let layout = receiver.into_layout();
        let names = layout
            .entry_names()
            .iter()
            .map(|n| Value::Str(n.clone()))
            .collect();
        Ok(Value::List(names))
    }
);
