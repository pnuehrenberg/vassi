//! Automatic common-subexpression elimination.
//!
//! Rewrites a graph before `compile()`: a sub-expression with many references
//! becomes one shared `Cache` and is lowered once.

#[cfg(test)]
pub(crate) mod equivalence;
#[cfg(test)]
pub(crate) mod testing;

pub(crate) mod admit;
pub(crate) mod cost;
pub(crate) mod multiplicity;
pub(crate) mod rewrite;

use std::collections::HashMap;
use std::sync::Arc;

use crate::logical::LogicalNode;

/// Rewrite `root` so that a sub-expression with many references is lowered once.
///
/// [`admit::choose`] decides what is worth a cache, and [`rewrite::substitute`]
/// puts it in place. A graph with nothing to cache comes back as the same `Arc`.
///
/// The callers are [`build_kernel`] for every kernel, and
/// `ConfigInterpreter::count_slots` for the cost of a config. Both call it before
/// `CompileContext::from_ast` and `has_cache_nodes`, which have to see the caches
/// it adds.
///
/// [`build_kernel`]: crate::kernel::build::build_kernel
pub(crate) fn eliminate_common_subexpressions(root: &Arc<LogicalNode>) -> Arc<LogicalNode> {
    rewrite::substitute(root, &admit::choose(root))
}

/// Instructions a cache costs besides its loads.
pub(crate) const ALPHA: usize = 0;

/// Instructions per cache load.
pub(crate) const BETA: usize = 1;

/// The smallest subtree that is cached, in instructions.
///
/// With `ALPHA = 0` and `BETA = 1` the rule in [`admit::admits`] needs `S >= 3`
/// at two references and `S >= 2` at more. A floor of 4 declines displacements, which
/// are two loads and their difference, and kernels that use one several times need
/// more time. The nested reuse in `benches/cache.rs` has half as many caches with it,
/// and needs a quarter less time. A floor of 5 also declines distances, which have 4
/// instructions.
pub(crate) const FLOOR: usize = 3;

/// A value per node and scope: whether an edge fill moves the rows the node is
/// computed at.
///
/// A cache buffer contains the timestamp being computed, and an edge fill asks for
/// another row. The caches inside one are lowered in place, and a cache serves the
/// references outside.
#[derive(Debug)]
pub(crate) struct ScopeKeyed<V> {
    by_node: HashMap<(*const LogicalNode, bool), V>,
}

impl<V> Default for ScopeKeyed<V> {
    fn default() -> Self {
        Self {
            by_node: HashMap::new(),
        }
    }
}

impl<V> ScopeKeyed<V> {
    pub(crate) fn is_empty(&self) -> bool {
        self.by_node.is_empty()
    }

    pub(crate) fn get(&self, node: &Arc<LogicalNode>, moved_rows: bool) -> Option<&V> {
        self.by_node.get(&(Arc::as_ptr(node), moved_rows))
    }

    pub(crate) fn insert(&mut self, node: &Arc<LogicalNode>, moved_rows: bool, value: V) {
        self.by_node.insert((Arc::as_ptr(node), moved_rows), value);
    }

    pub(crate) fn get_mut(&mut self, node: &Arc<LogicalNode>, moved_rows: bool) -> Option<&mut V> {
        self.by_node.get_mut(&(Arc::as_ptr(node), moved_rows))
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.by_node.len()
    }
}

/// The `(node, scope)` pairs the pass decided to cache.
#[derive(Debug, Default)]
pub(crate) struct ChosenSet {
    members: ScopeKeyed<()>,
}

impl ChosenSet {
    pub(crate) fn empty() -> Self {
        Self::default()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.members.is_empty()
    }

    /// Whether `node` was chosen in this scope.
    pub(crate) fn contains(&self, node: &Arc<LogicalNode>, moved_rows: bool) -> bool {
        self.members.get(node, moved_rows).is_some()
    }

    pub(crate) fn insert(&mut self, node: &Arc<LogicalNode>, moved_rows: bool) {
        self.members.insert(node, moved_rows, ());
    }

    /// How many candidates were chosen.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.members.len()
    }
}

/// How many times `compile()` emits each node, per scope.
#[derive(Debug, Default)]
pub(crate) struct ReferenceCounts {
    counts: ScopeKeyed<usize>,
}

impl ReferenceCounts {
    /// How many times `node` is emitted. Zero if never.
    pub(crate) fn get(&self, node: &Arc<LogicalNode>, moved_rows: bool) -> usize {
        self.counts.get(node, moved_rows).copied().unwrap_or(0)
    }

    pub(crate) fn add(&mut self, node: &Arc<LogicalNode>, moved_rows: bool, n: usize) {
        match self.counts.get_mut(node, moved_rows) {
            Some(count) => *count = count.saturating_add(n),
            None => self.counts.insert(node, moved_rows, n),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::validate_config_str;
    use crate::kernel::CompileContext;
    use crate::kernel::slots::slot_counts_of;

    /// The counters of a config describe the graph that is compiled.
    /// `Kernel::bytecode()` contains the main program alone, and the caches are
    /// counted by `slot_counts_of`.
    #[test]
    fn the_reported_cost_describes_the_graph_that_is_compiled() {
        let original = testing::nested_reuse_graph(8);
        let rewritten = eliminate_common_subexpressions(&original);

        let ctx = CompileContext::from_ast(&rewritten);
        let actual = slot_counts_of(&rewritten, &ctx).expect("count");

        let src = testing::nested_reuse_config(8);
        let info = validate_config_str(&src, "<test>").expect("validate");

        assert_eq!(
            info.num_instructions, actual.instructions,
            "the reported cost must describe the rewritten graph, not the original",
        );
        assert!(
            info.num_cache_loads > 0,
            "nested reuse at depth 8 must produce caches",
        );
    }
}
