//! The number of instructions and slots of a graph: the main program and all caches.

use std::sync::Arc;

use crate::kernel::{CompileContext, CompileError, compile, compile_with_caches};
use crate::logical::LogicalNode;
use crate::physical::{SlotCounts, SlotOverflow, count_bytecode_slots};

/// The compilation failed, or the bytecode has more slots than a table can index.
#[derive(Debug)]
pub(crate) enum SlotCountError {
    Compile(CompileError),
    Overflow(SlotOverflow),
}

/// Count what `node` compiles to, without generating native code.
///
/// The elimination pass does not run here. A caller that wants the cost of the
/// kernel passes the rewritten graph.
pub(crate) fn slot_counts_of(
    node: &Arc<LogicalNode>,
    ctx: &CompileContext,
) -> Result<SlotCounts, SlotCountError> {
    if crate::builder::has_cache_nodes(node) {
        let compiled = compile_with_caches(node, ctx).map_err(SlotCountError::Compile)?;
        let mut total =
            count_bytecode_slots(&compiled.main.op_node).map_err(SlotCountError::Overflow)?;
        for cache_def in &compiled.cache_kernels {
            total = total
                + count_bytecode_slots(&cache_def.compiled.op_node)
                    .map_err(SlotCountError::Overflow)?;
        }
        Ok(total)
    } else {
        let compiled = compile(node, ctx).map_err(SlotCountError::Compile)?;
        count_bytecode_slots(&compiled.op_node).map_err(SlotCountError::Overflow)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builder::{ExprBuilder, concatenate};
    use crate::types::Point;

    #[test]
    fn sums_the_main_program_and_every_cache_section() {
        let pose = ExprBuilder::<Point>::new("pose", 4);
        let anchor = ExprBuilder::<Point>::new("pose", 4)
            .select(&[0])
            .expect("select");
        let cached = pose.to(&anchor, true).expect("to").magnitude().cache("c");
        let graph = concatenate([&cached, &cached]).n();

        let ctx = CompileContext::from_ast(&graph);
        let total = slot_counts_of(&graph, &ctx).expect("count");

        // 4 in the cache, two cache loads and one select.
        assert_eq!(total.cache_loads, 2);
        assert!(total.instructions >= 6);
    }
}
