//! The traits of the functions, methods and properties a config file can use.

use rustpython_parser::ast;

use super::error::ConfigError;
use super::interpreter::ConfigInterpreter;
use super::types::Value;

/// The package that a config file imports from.
pub(crate) const CONFIG_PACKAGE: &str = "vassi.postural_features";

#[derive(Clone, Copy, Debug, Hash, Eq, PartialEq)]
pub enum ConfigModule {
    Root,
    Temporal,
    Static,
    Common,
}

impl ConfigModule {
    /// The module path in an import of a config file.
    pub fn path(self) -> String {
        let suffix = match self {
            ConfigModule::Root => "",
            ConfigModule::Temporal => ".expressions.temporal",
            ConfigModule::Static => ".expressions.static",
            ConfigModule::Common => ".common",
        };
        format!("{CONFIG_PACKAGE}{suffix}")
    }
}

/// The kind of value a method or property belongs to.
#[derive(Clone, Copy, Debug, Hash, Eq, PartialEq)]
pub enum ReceiverKind {
    Expr,
    Segment,
    Layout,
}

impl ReceiverKind {
    /// The name of the kind, as Python shows it.
    #[cfg(feature = "python")]
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            ReceiverKind::Expr => "Expr",
            ReceiverKind::Segment => "Segment",
            ReceiverKind::Layout => "Layout",
        }
    }
}

/// A function, such as `distance()`.
pub trait ConfigFunction: Send + Sync {
    fn name(&self) -> &'static str;

    fn module(&self) -> ConfigModule;

    /// The parameters before the `*` of the `.pyi` signature, in order.
    ///
    /// `check_declared_keywords` accepts them as keywords.
    #[cfg_attr(not(feature = "python"), allow(dead_code))]
    fn positional_params(&self) -> &'static [&'static str] {
        &[]
    }

    /// The parameters after the `*` of the `.pyi` signature.
    /// [`ConfigInterpreter::check_declared_keywords`] accepts them and the ones
    /// before it.
    fn keyword_only_params(&self) -> &'static [&'static str] {
        &[]
    }

    fn call(
        &self,
        interp: &mut ConfigInterpreter,
        call: &ast::ExprCall,
    ) -> Result<Value, ConfigError>;
}

/// A method, such as `.magnitude()`.
pub trait ConfigMethod: Send + Sync {
    fn name(&self) -> &'static str;

    fn receiver_kind(&self) -> ReceiverKind;

    /// The parameters before the `*` of the `.pyi` signature, in order, without `self`.
    #[cfg_attr(not(feature = "python"), allow(dead_code))]
    fn positional_params(&self) -> &'static [&'static str] {
        &[]
    }

    /// The parameters after the `*` of the `.pyi` signature.
    fn keyword_only_params(&self) -> &'static [&'static str] {
        &[]
    }

    fn call(
        &self,
        interp: &mut ConfigInterpreter,
        receiver: Value,
        call: &ast::ExprCall,
    ) -> Result<Value, ConfigError>;
}

/// A property, such as `segment.origin`.
pub trait ConfigProperty: Send + Sync {
    fn name(&self) -> &'static str;

    fn receiver_kind(&self) -> ReceiverKind;

    /// Read the property. `attr` gives the location for an error.
    fn get(
        &self,
        interp: &ConfigInterpreter,
        receiver: Value,
        attr: &ast::ExprAttribute,
    ) -> Result<Value, ConfigError>;
}

/// A unit struct with an impl of `ConfigFunction`.
macro_rules! config_function {
    ($struct_name:ident, $name:literal, $module:expr,
     params = [$($param:literal),* $(,)?],
     keyword_only = [$($kw:literal),* $(,)?],
     |$interp:ident, $call:ident| $body:expr) => {
        pub struct $struct_name;
        impl $crate::config::callable::ConfigFunction for $struct_name {
            fn name(&self) -> &'static str {
                $name
            }
            fn module(&self) -> $crate::config::callable::ConfigModule {
                $module
            }
            fn positional_params(&self) -> &'static [&'static str] {
                &[$($param),*]
            }
            fn keyword_only_params(&self) -> &'static [&'static str] {
                &[$($kw),*]
            }
            fn call(
                &self,
                $interp: &mut $crate::config::interpreter::ConfigInterpreter,
                $call: &rustpython_parser::ast::ExprCall,
            ) -> Result<$crate::config::types::Value, $crate::config::error::ConfigError> {
                $body
            }
        }
    };
    ($struct_name:ident, $name:literal, $module:expr,
     params = [$($param:literal),* $(,)?],
     |$interp:ident, $call:ident| $body:expr) => {
        config_function!($struct_name, $name, $module, params = [$($param),*],
                         keyword_only = [], |$interp, $call| $body);
    };
    ($struct_name:ident, $name:literal, $module:expr,
     keyword_only = [$($kw:literal),* $(,)?],
     |$interp:ident, $call:ident| $body:expr) => {
        config_function!($struct_name, $name, $module, params = [],
                         keyword_only = [$($kw),*], |$interp, $call| $body);
    };
    ($struct_name:ident, $name:literal, $module:expr,
     |$interp:ident, $call:ident| $body:expr) => {
        config_function!($struct_name, $name, $module, params = [],
                         keyword_only = [], |$interp, $call| $body);
    };
}

/// A unit struct with an impl of `ConfigMethod`.
macro_rules! config_method {
    ($struct_name:ident, $name:literal, $kind:expr,
     params = [$($param:literal),* $(,)?],
     keyword_only = [$($kw:literal),* $(,)?],
     |$interp:ident, $receiver:ident, $call:ident| $body:expr) => {
        pub struct $struct_name;
        impl $crate::config::callable::ConfigMethod for $struct_name {
            fn name(&self) -> &'static str {
                $name
            }
            fn receiver_kind(&self) -> $crate::config::callable::ReceiverKind {
                $kind
            }
            fn positional_params(&self) -> &'static [&'static str] {
                &[$($param),*]
            }
            fn keyword_only_params(&self) -> &'static [&'static str] {
                &[$($kw),*]
            }
            fn call(
                &self,
                $interp: &mut $crate::config::interpreter::ConfigInterpreter,
                $receiver: $crate::config::types::Value,
                $call: &rustpython_parser::ast::ExprCall,
            ) -> Result<$crate::config::types::Value, $crate::config::error::ConfigError> {
                $body
            }
        }
    };
    ($struct_name:ident, $name:literal, $kind:expr,
     params = [$($param:literal),* $(,)?],
     |$interp:ident, $receiver:ident, $call:ident| $body:expr) => {
        config_method!($struct_name, $name, $kind, params = [$($param),*],
                       keyword_only = [], |$interp, $receiver, $call| $body);
    };
    ($struct_name:ident, $name:literal, $kind:expr,
     keyword_only = [$($kw:literal),* $(,)?],
     |$interp:ident, $receiver:ident, $call:ident| $body:expr) => {
        config_method!($struct_name, $name, $kind, params = [],
                       keyword_only = [$($kw),*], |$interp, $receiver, $call| $body);
    };
    ($struct_name:ident, $name:literal, $kind:expr,
     |$interp:ident, $receiver:ident, $call:ident| $body:expr) => {
        config_method!($struct_name, $name, $kind, params = [],
                       keyword_only = [], |$interp, $receiver, $call| $body);
    };
}

/// A unit struct with an impl of `ConfigProperty`. Its body does not get `attr`.
macro_rules! config_property {
    ($struct_name:ident, $name:literal, $kind:expr, |$interp:ident, $receiver:ident| $body:expr) => {
        pub struct $struct_name;
        impl $crate::config::callable::ConfigProperty for $struct_name {
            fn name(&self) -> &'static str {
                $name
            }
            fn receiver_kind(&self) -> $crate::config::callable::ReceiverKind {
                $kind
            }
            fn get(
                &self,
                $interp: &$crate::config::interpreter::ConfigInterpreter,
                $receiver: $crate::config::types::Value,
                _attr: &rustpython_parser::ast::ExprAttribute,
            ) -> Result<$crate::config::types::Value, $crate::config::error::ConfigError> {
                $body
            }
        }
    };
}

pub(crate) use config_function;
pub(crate) use config_method;
pub(crate) use config_property;
