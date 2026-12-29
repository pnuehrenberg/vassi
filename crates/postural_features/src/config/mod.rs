//! Loads a config file and compiles it to a kernel.
//!
//! A config file has Python syntax. It is parsed and interpreted in Rust, and no
//! Python runs.
//!
//! # Example
//!
//! ```ignore
//! use postural_features::config::{load_config, ConfigKernel};
//!
//! let kernel = load_config("configs/features.py")?;
//! ```

mod binding;
mod builtins;
mod callable;
mod compile;
mod construct_helpers;
pub(crate) mod dispatch;
mod error;
mod eval;
pub(crate) mod functions;
mod interpreter;
mod method_dispatch;
pub(crate) mod methods;
mod parser;
mod registry;
mod types;
mod validation;

pub use error::{ConfigError, ConfigErrorKind};
#[cfg(feature = "python")]
pub(crate) use registry::{
    iter_function_keywords, iter_function_names, iter_function_params, iter_method_keywords,
    iter_method_names, iter_method_params, iter_property_names,
};

use std::path::Path;

use crate::kernel::{Kernel, StaticKernel};

use interpreter::ConfigInterpreter;

/// The kernel of a config file.
pub enum ConfigKernel {
    Temporal(Kernel),
    Static(StaticKernel),
}

impl std::fmt::Debug for ConfigKernel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ConfigKernel::Temporal(k) => write!(
                f,
                "ConfigKernel::Temporal(features={}, dim={})",
                k.num_features(),
                k.dimensionality()
            ),
            ConfigKernel::Static(k) => write!(
                f,
                "ConfigKernel::Static(features={}, dim={})",
                k.num_features(),
                k.dimensionality()
            ),
        }
    }
}

/// What a config compiles to, found out without generating native code.
pub struct ConfigInfo {
    pub num_features: usize,
    pub dimensionality: usize,
    pub required_sources: Vec<String>,
    pub required_static_sources: Vec<String>,
    pub is_static: bool,
    pub names: Vec<String>,
    /// Bytecode instructions the graph compiles to.
    ///
    /// A sub-expression in a cache counts once, plus one load per reference. Any
    /// other counts every time it is emitted, and so does everything below it.
    pub num_instructions: usize,
    /// Source reads, temporal and static.
    pub num_loads: usize,
    /// Reads from cached sub-expressions.
    pub num_cache_loads: usize,
    /// Concatenate, flatten and absolute-value selections.
    pub num_selects: usize,
}

/// Load a config file, parse, interpret, and compile to a kernel.
pub fn load_config(path: &Path) -> Result<ConfigKernel, ConfigError> {
    let (source, name) = read_source(path)?;
    load_config_str(&source, &name)
}

/// Load a config from a source string, interpret, and compile to a kernel.
pub fn load_config_str(source: &str, name: &str) -> Result<ConfigKernel, ConfigError> {
    interpret(source, name)?.into_kernel()
}

/// Validate a config file without JIT compilation.
pub fn validate_config(path: &Path) -> Result<ConfigInfo, ConfigError> {
    let (source, name) = read_source(path)?;
    validate_config_str(&source, &name)
}

/// Validate a config source string without JIT compilation.
pub fn validate_config_str(source: &str, name: &str) -> Result<ConfigInfo, ConfigError> {
    interpret(source, name)?.into_config_info()
}

fn read_source(path: &Path) -> Result<(String, String), ConfigError> {
    let source = std::fs::read_to_string(path).map_err(|e| ConfigError::io(path, e))?;
    Ok((source, path.display().to_string()))
}

fn interpret(source: &str, name: &str) -> Result<ConfigInterpreter, ConfigError> {
    let stmts = parser::parse_source(source, name)?;
    let mut interp = ConfigInterpreter::new(source, name);
    interp.execute(&stmts)?;
    Ok(interp)
}
