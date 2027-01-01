//! A stack for the walks over a graph.
//!
//! Derivation of names, lowering and code generation call themselves for the nodes below
//! a node. A chain such as `x = x.add(1.0)` has one level per step, and a thread can have
//! a stack of only 512 kB. The walks over a deep graph run on a thread whose stack fits it.

use std::collections::HashMap;
use std::ptr::from_ref;
use std::sync::Arc;
use std::{panic, thread};

use super::LogicalNode;

/// The most operations on a path of a graph that is walked. The deletion of a graph also
/// calls itself for each of them. With this number, it fits on a stack of 512 kB.
const MAX_OPERATIONS: usize = 2_500;

/// Bytes of stack per level. The function with the largest frames lowers a node. It needs
/// 41 kB without optimization and 4 kB with it.
const STACK_PER_LEVEL: usize = if cfg!(debug_assertions) { 64 } else { 8 } << 10;

/// Bytes of stack that a walk can use on the thread of its caller. Small kernels are
/// compiled there, because a new thread adds about a tenth to their time.
const CALLER_STACK: usize = 256 << 10;

/// Bytes of stack for everything that does not depend on the depth, such as LLVM.
const BASE_STACK: usize = 8 << 20;

/// Return the depth of a graph, or an error if it is too deep.
pub(crate) fn checked_depth(root: &LogicalNode) -> Result<usize, String> {
    let depth = depth(root);
    if depth <= MAX_OPERATIONS + 1 {
        return Ok(depth);
    }
    Err(format!(
        "the expression is a chain of more than {MAX_OPERATIONS} operations. Write \
         concatenate([a, b, c]) in place of a.concatenate(b).concatenate(c), and \
         concatenate([a, b, c]).sum() in place of a long sum"
    ))
}

/// Run `walk` on a stack that fits a graph with this depth.
///
/// # Errors
/// Returns an error if the system does not start a thread.
pub(crate) fn with_stack_of<R: Send>(
    depth: usize,
    walk: impl FnOnce() -> R + Send,
) -> Result<R, String> {
    let stack = depth * STACK_PER_LEVEL;
    if stack <= CALLER_STACK {
        return Ok(walk());
    }
    thread::scope(|scope| {
        let walker = thread::Builder::new()
            .stack_size(BASE_STACK + stack)
            .spawn_scoped(scope, walk)
            .map_err(|err| format!("cannot start a thread: {err}"))?;
        Ok(walker
            .join()
            .unwrap_or_else(|panic| panic::resume_unwind(panic)))
    })
}

/// The expressions of each cache. More than one is an error of `compile`.
type Definitions<'a> = HashMap<&'a str, Vec<&'a LogicalNode>>;

/// The nodes that a walk visits from `node`: its children, and for a `CacheLoad` the
/// expression of the cache.
fn below<'a>(
    node: &'a LogicalNode,
    definitions: &Definitions<'a>,
) -> impl Iterator<Item = &'a LogicalNode> {
    let expressions = match node {
        LogicalNode::CacheLoad { name, .. } => definitions.get(name.as_str()),
        _ => None,
    };
    let children = node.children().iter().map(Arc::as_ref);
    children.chain(expressions.into_iter().flatten().copied())
}

/// The number of nodes on the longest path that starts at `root`.
pub(crate) fn depth(root: &LogicalNode) -> usize {
    let mut definitions = Definitions::new();
    for node in root.distinct_nodes() {
        if let LogicalNode::Cache { parent, name } = node {
            definitions.entry(name).or_default().push(parent);
        }
    }
    let mut depths: HashMap<*const LogicalNode, usize> = HashMap::new();
    let mut stack = vec![(root, false)];
    while let Some((node, below_is_done)) = stack.pop() {
        if below_is_done {
            let deepest = below(node, &definitions).map(|child| depths[&from_ref(child)]);
            depths.insert(node, 1 + deepest.max().unwrap_or(0));
        } else if !depths.contains_key(&from_ref(node)) {
            // A cache that refers to itself reads this depth. The compiler refuses it.
            depths.insert(node, 0);
            stack.push((node, true));
            stack.extend(below(node, &definitions).map(|child| (child, false)));
        }
    }
    depths[&from_ref(root)]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builder::{ExprBuilder, cached_scalar, concatenate};
    use crate::types::Scalar;

    #[test]
    fn the_depth_is_that_of_the_longest_path() {
        let source = ExprBuilder::<Scalar>::new("a", 1);
        assert_eq!(depth(source.node()), 1);

        let chain = source.add(1.0).unwrap().add(1.0).unwrap();
        assert_eq!(depth(chain.node()), 3);
        assert_eq!(depth(concatenate([&source, &chain, &source]).node()), 5);
    }

    #[test]
    fn the_source_of_a_chain_does_not_count_as_an_operation() {
        let mut chain = ExprBuilder::<Scalar>::new("a", 1);
        for _ in 0..MAX_OPERATIONS {
            chain = chain.add(1.0).unwrap();
        }
        assert_eq!(checked_depth(chain.node()), Ok(MAX_OPERATIONS + 1));
        assert!(checked_depth(chain.add(1.0).unwrap().node()).is_err());
    }

    #[test]
    fn a_node_with_many_paths_is_counted_once() {
        let mut shared = ExprBuilder::<Scalar>::new("a", 1);
        for _ in 0..100 {
            shared = shared.add(&shared).unwrap();
        }
        assert_eq!(depth(shared.node()), 101);
    }

    #[test]
    fn a_path_continues_in_the_expression_of_a_cache() {
        let source = ExprBuilder::<Scalar>::new("a", 1);
        let cache = source.add(1.0).unwrap().cache("c");
        let read = cached_scalar("c", 1).add(1.0).unwrap();
        // The concatenation, the sum, the reference, and the two nodes of the cache.
        assert_eq!(depth(concatenate([&read, &cache]).node()), 5);
    }

    #[test]
    fn a_cache_that_refers_to_itself_has_a_depth() {
        let cache = cached_scalar("c", 1).add(1.0).unwrap().cache("c");
        assert!(depth(cache.node()) >= 3);
    }

    #[test]
    fn a_panic_of_the_walk_reaches_the_caller() {
        let caught = panic::catch_unwind(|| with_stack_of(100, || panic!("the reason")));
        let reason = caught.expect_err("the walk panics");
        assert_eq!(reason.downcast_ref(), Some(&"the reason"));
    }
}
