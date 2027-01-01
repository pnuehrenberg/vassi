//! The graph of an expression, and what follows from it before it is lowered.

pub(crate) mod depth;
pub mod names;
mod node;
pub(crate) mod time_span;

pub(crate) use node::ABSOLUTE_DIM_OF_SCALAR;
pub use node::{CacheReferencer, Children, LogicalNode, LogicalNodeExt, ReduceOp, SourcePoints};
