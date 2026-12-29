//! Lowers, compiles and computes graphs.

pub(crate) mod build;
mod compiler;
pub(crate) mod cse;
mod executor;
pub mod jit;
pub(crate) mod slots;

pub use crate::physical::compile_bytecode;
pub use compiler::{
    CompileContext, CompileError, CompiledExpression, CompiledNode, compile, compile_with_caches,
};
pub use executor::{ComputeError, Kernel, StaticKernel};
