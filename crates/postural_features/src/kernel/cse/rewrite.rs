//! The rewrite: one shared `Cache` in place of every reference to a chosen node.
//!
//! `discover_cache_definitions` treats one `Arc` as one definition, and every
//! reference to it becomes a cache load.

use std::collections::HashSet;
use std::sync::Arc;

use crate::logical::{Children, LogicalNode};

use super::cost::descend_scope;
use super::{ChosenSet, ScopeKeyed};

/// Prefix of the cache names the pass creates.
///
/// A name written by hand can start the same way. [`CacheNamer`] avoids the names
/// that are already in the graph.
const GENERATED_CACHE_PREFIX: &str = "cse#";

/// Rewrite `root` so that every reference to a chosen sub-expression points at
/// one shared `Cache` node.
///
/// The graph is rebuilt from the leaves up, with a memo keyed on
/// `(node pointer, scope)`. The memo rebuilds a shared subtree once and keeps it
/// shared. The scope keeps a new cache out of an edge fill, where `compile` would
/// lower it in place and never read it. Below a `Cache` that is already in the
/// graph, [`rewrite_scope`] gives one scope to both sides of an edge fill.
///
/// A subtree without a change is reused, and an empty `chosen` returns the input
/// `Arc`. The walk uses a worklist in place of recursion, which overflows the
/// stack on a chain of a few hundred operations.
pub(crate) fn substitute(root: &Arc<LogicalNode>, chosen: &ChosenSet) -> Arc<LogicalNode> {
    if chosen.is_empty() {
        return Arc::clone(root);
    }

    enum Frame {
        /// Rewrite the children of this node first.
        Enter(Arc<LogicalNode>, bool),
        /// Rebuild this node around its rewritten children.
        Exit(Arc<LogicalNode>, bool),
    }

    let mut namer = CacheNamer::over(root);
    let mut memo: ScopeKeyed<Arc<LogicalNode>> = ScopeKeyed::default();
    let mut stack = vec![Frame::Enter(Arc::clone(root), false)];

    while let Some(frame) = stack.pop() {
        match frame {
            Frame::Enter(node, moved_rows) => {
                if memo.get(&node, moved_rows).is_some() {
                    continue;
                }
                let child_scope = rewrite_scope(&node, moved_rows);
                match node.children() {
                    Children::Leaf => {
                        let rewritten = Arc::clone(&node);
                        let rewritten =
                            cache_if_chosen(&node, moved_rows, rewritten, chosen, &mut namer);
                        memo.insert(&node, moved_rows, rewritten);
                    }
                    Children::Unary(child) => {
                        let child = Arc::clone(child);
                        stack.push(Frame::Exit(Arc::clone(&node), moved_rows));
                        stack.push(Frame::Enter(child, child_scope));
                    }
                    Children::Binary(left, right) => {
                        let left = Arc::clone(left);
                        let right = Arc::clone(right);
                        stack.push(Frame::Exit(Arc::clone(&node), moved_rows));
                        // The left subtree is popped first: the generated names
                        // count from left to right, and an error message can show
                        // them.
                        stack.push(Frame::Enter(right, child_scope));
                        stack.push(Frame::Enter(left, child_scope));
                    }
                }
            }
            Frame::Exit(node, moved_rows) => {
                if memo.get(&node, moved_rows).is_some() {
                    // Enter pushes one Exit per (node, scope).
                    continue;
                }
                let child_scope = rewrite_scope(&node, moved_rows);
                let rewritten = match node.children() {
                    // Enter handles a leaf without an Exit.
                    Children::Leaf => Arc::clone(&node),
                    Children::Unary(child) => {
                        let new_child = memo
                            .get(child, child_scope)
                            .cloned()
                            .expect("a child is rewritten before its parent's Exit frame runs");
                        if Arc::ptr_eq(&new_child, child) {
                            Arc::clone(&node)
                        } else {
                            Arc::new(
                                with_children(&node, new_child, None)
                                    .expect("children() reported a unary node"),
                            )
                        }
                    }
                    Children::Binary(left, right) => {
                        let new_left = memo.get(left, child_scope).cloned().expect(
                            "the left child is rewritten before its parent's Exit frame runs",
                        );
                        let new_right = memo.get(right, child_scope).cloned().expect(
                            "the right child is rewritten before its parent's Exit frame runs",
                        );
                        if Arc::ptr_eq(&new_left, left) && Arc::ptr_eq(&new_right, right) {
                            Arc::clone(&node)
                        } else {
                            Arc::new(
                                with_children(&node, new_left, Some(new_right))
                                    .expect("children() reported a binary node"),
                            )
                        }
                    }
                };
                let rewritten = cache_if_chosen(&node, moved_rows, rewritten, chosen, &mut namer);
                memo.insert(&node, moved_rows, rewritten);
            }
        }
    }

    memo.get(root, false)
        .cloned()
        .expect("the root is rewritten by the walk above")
}

/// The scope the children of `node` are rewritten in.
///
/// A cache has one body, which its program computes at the row itself. An edge fill
/// that reads the cache lowers the same body in place.
///
/// `choose` admits nothing inside a fill, so a part of the body is cached only where
/// it is also used outside.
fn rewrite_scope(node: &LogicalNode, moved_rows: bool) -> bool {
    !matches!(node, LogicalNode::Cache { .. }) && descend_scope(node, moved_rows)
}

/// `rewritten` in a new `Cache` when `(node, scope)` was chosen, and `rewritten`
/// itself otherwise.
fn cache_if_chosen(
    node: &Arc<LogicalNode>,
    moved_rows: bool,
    rewritten: Arc<LogicalNode>,
    chosen: &ChosenSet,
    namer: &mut CacheNamer,
) -> Arc<LogicalNode> {
    if !chosen.contains(node, moved_rows) {
        return rewritten;
    }
    Arc::new(LogicalNode::Cache {
        parent: rewritten,
        name: namer.next_name(),
    })
}

/// `node` with its child pointers replaced by `first`, and by `second` for a
/// binary node.
///
/// A `Cache` has the cardinality of its body, and every other field stays valid.
///
/// Returns `None` when the number of children does not match the variant.
fn with_children(
    node: &LogicalNode,
    first: Arc<LogicalNode>,
    second: Option<Arc<LogicalNode>>,
) -> Option<LogicalNode> {
    use LogicalNode as N;

    let mut rebuilt = node.clone();
    match (&mut rebuilt, second) {
        (
            N::Select { parent, .. }
            | N::Shift { parent, .. }
            | N::TimeDelta { parent }
            | N::FinalizeShift { parent, .. }
            | N::Magnitude(parent)
            | N::WrapAngle(parent)
            | N::Reduce { parent, .. }
            | N::Flatten { parent, .. }
            | N::Absolute { parent, .. }
            | N::FillNonFinite { parent, .. }
            | N::Cache { parent, .. }
            | N::Named { parent, .. },
            None,
        ) => *parent = first,
        (N::Displacement { from, to, .. } | N::Angle { from, to, .. }, Some(second)) => {
            *from = first;
            *to = second;
        }
        (
            N::Project { target, onto, .. }
            | N::ProjectScalar { target, onto, .. }
            | N::ProjectComponents { target, onto, .. }
            | N::Reject { target, onto, .. },
            Some(second),
        ) => {
            *target = first;
            *onto = second;
        }
        (
            N::Alignment { left, right, .. }
            | N::BinaryOp { left, right, .. }
            | N::BinaryReduce { left, right, .. }
            | N::Concatenate { left, right, .. },
            Some(second),
        ) => {
            *left = first;
            *right = second;
        }
        _ => return None,
    }
    Some(rebuilt)
}

/// Names for the caches the pass creates.
///
/// `DuplicateCacheName` and `CacheNotFound` show them, and the same graph gets the
/// same names in every run.
struct CacheNamer {
    /// Every cache name in the input graph, of `Cache` and of `CacheLoad` nodes.
    ///
    /// A generated name that matched a `CacheLoad` without a definition would bind
    /// it to a cache nobody wrote, and compute wrong values where
    /// `CacheNotFound` belongs.
    taken: HashSet<String>,
    /// Number of the next name.
    next_index: usize,
}

impl CacheNamer {
    /// A namer that avoids every cache name in `root`.
    fn over(root: &Arc<LogicalNode>) -> Self {
        let mut taken: HashSet<String> = HashSet::new();
        let mut visited: HashSet<*const LogicalNode> = HashSet::new();
        let mut worklist = vec![Arc::clone(root)];

        while let Some(node) = worklist.pop() {
            if !visited.insert(Arc::as_ptr(&node)) {
                continue;
            }
            if let LogicalNode::Cache { name, .. } | LogicalNode::CacheLoad { name, .. } =
                node.as_ref()
            {
                taken.insert(name.clone());
            }
            match node.children() {
                Children::Leaf => {}
                Children::Unary(child) => worklist.push(Arc::clone(child)),
                Children::Binary(left, right) => {
                    worklist.push(Arc::clone(left));
                    worklist.push(Arc::clone(right));
                }
            }
        }

        Self {
            taken,
            next_index: 0,
        }
    }

    /// The next unused name.
    ///
    /// The numbers count candidates in the order the rebuild finishes them, which
    /// the shape of the graph fixes. A node chosen under two fills gets two names:
    /// one name on two `Cache` nodes is a `DuplicateCacheName`.
    fn next_name(&mut self) -> String {
        loop {
            let name = format!("{GENERATED_CACHE_PREFIX}{}", self.next_index);
            self.next_index += 1;
            if !self.taken.contains(&name) {
                return name;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    use std::sync::Arc;

    use super::{GENERATED_CACHE_PREFIX, substitute};
    use crate::builder::{ExprBuilder, cached_scalar, concatenate, concatenate_shifted};
    use crate::kernel::cse::admit::choose;
    use crate::kernel::cse::{ChosenSet, testing};
    use crate::logical::{Children, LogicalNode};
    use crate::primitives::{BroadcastMode, FillMode};
    use crate::types::Point;

    fn cache_name(node: &Arc<LogicalNode>) -> String {
        match node.as_ref() {
            LogicalNode::Cache { name, .. } => name.clone(),
            other => panic!("expected a Cache node, got {other:?}"),
        }
    }

    /// How many distinct allocations `root` reaches. A rebuild that duplicates a
    /// shared subtree has more of them for the same tree of references.
    fn distinct_nodes(root: &Arc<LogicalNode>) -> usize {
        let mut count = 0usize;
        testing::for_each_distinct_node(root, |_| count += 1);
        count
    }

    /// Every generated cache name in walk order, which shows the candidate that got
    /// each name.
    fn generated_cache_names(graph: &Arc<LogicalNode>) -> Vec<String> {
        let out = substitute(graph, &choose(graph));
        testing::collect_cache_arcs(&out)
            .iter()
            .map(cache_name)
            .collect()
    }

    /// An empty choice returns the input `Arc`.
    #[test]
    fn preserves_sharing_rather_than_duplicating_it() {
        let (graph, _shared) = testing::diamond_graph();
        let chosen = ChosenSet::empty();
        let out = substitute(&graph, &chosen);
        assert!(
            Arc::ptr_eq(&out, &graph),
            "an empty choice returns the input unchanged"
        );
    }

    #[test]
    fn substitutes_one_shared_cache_at_every_reference() {
        let (graph, _shared) = testing::diamond_graph();
        let chosen = choose(&graph);
        let out = substitute(&graph, &chosen);

        let caches = testing::collect_cache_arcs(&out);
        assert_eq!(caches.len(), 1, "one definition, however many references");
        assert_eq!(
            testing::count_cache_reference_edges(&out),
            2,
            "every reference substituted, and no reference invented",
        );
    }

    /// A shared node that is not chosen stays one allocation. `outer` has two
    /// references and is declined. A rebuild without a memo would make a second
    /// `WrapAngle` and a second `Cache` under it.
    #[test]
    fn rebuilds_a_shared_but_unchosen_parent_once() {
        let pose = ExprBuilder::<Point>::new("pose", 4);
        let a = pose
            .select(&[0])
            .expect("select")
            .to(&pose.select(&[1]).expect("select"), false)
            .expect("to")
            .magnitude();
        let b = pose
            .select(&[2])
            .expect("select")
            .to(&pose.select(&[3]).expect("select"), false)
            .expect("to")
            .magnitude();
        let big = concatenate([&a, &b]);
        let outer = big.wrap_angle();
        let graph = concatenate([&outer, &outer, &big]).n();

        let chosen = choose(&graph);
        assert_eq!(chosen.len(), 1, "only `big` is admissible here");

        let before = distinct_nodes(&graph);
        let out = substitute(&graph, &chosen);

        assert_eq!(
            distinct_nodes(&out),
            before + 1,
            "one new Cache, every other allocation reused or replaced one for one",
        );

        let caches = testing::collect_cache_arcs(&out);
        assert_eq!(caches.len(), 1, "one definition, however many references");
        let Children::Unary(body) = caches[0].children() else {
            panic!("a Cache node has exactly one child");
        };
        assert!(
            Arc::ptr_eq(body, &big.n()),
            "a subtree the rewrite does not touch is reused, not rebuilt",
        );
    }

    /// A node inside and outside an edge fill is two candidates, and the outside
    /// one alone is cached. A memo keyed on the pointer alone would put that cache
    /// inside the edge fill as well.
    #[test]
    fn caches_a_node_for_its_references_outside_an_edge_fill_alone() {
        let pose = ExprBuilder::<Point>::new("pose", 4);
        let anchor = ExprBuilder::<Point>::new("pose", 4)
            .select(&[0])
            .expect("select");
        let shifted = pose
            .to(&anchor, true)
            .expect("to")
            .magnitude()
            .shift(&[-1], BroadcastMode::ElementWise)
            .expect("shift");
        // Both references to `shifted` sit inside each fill. Two references to
        // one `FinalizeShift` would leave `shifted` at one reference per scope.
        let pair = concatenate_shifted([&shifted, &shifted]);
        // One node under both fills: the edge fill moves its rows and the
        // constant one does not.
        let edge = pair.finalize_shift(FillMode::Edge);
        let zero = pair.finalize_shift(FillMode::Constant(0.0));
        let graph = concatenate([&edge, &zero]).n();

        let chosen = choose(&graph);
        assert!(
            chosen.contains(&shifted.n(), false),
            "the shared node must be admitted for the references outside the edge fill",
        );
        assert!(
            !chosen.contains(&shifted.n(), true),
            "a cache inside an edge fill would be built and never read",
        );
        assert_eq!(chosen.len(), 1, "one candidate, not one per fill");

        let out = substitute(&graph, &chosen);
        let caches = testing::collect_cache_arcs(&out);
        assert_eq!(caches.len(), 1, "one cache for the references outside");

        let names: HashSet<String> = caches.iter().map(cache_name).collect();
        assert_eq!(names.len(), 1, "one Cache allocation, one name");
    }

    /// The compiler compares the bodies of a cache name by their pointers, and two
    /// bodies are a `DuplicateCacheName`.
    #[test]
    fn a_cache_inside_and_outside_an_edge_fill_keeps_one_body() {
        let pose = ExprBuilder::<Point>::new("pose", 4);
        let anchor = ExprBuilder::<Point>::new("pose", 4)
            .select(&[0])
            .expect("select");
        // The reduction reads the magnitude once per feature, and the pass caches it.
        let magnitude = pose.to(&anchor, true).expect("to").magnitude();
        let cached = magnitude.reduce_sum().cache("sum");
        let edge = cached
            .shift(&[-1], BroadcastMode::ElementWise)
            .expect("shift")
            .finalize_shift(FillMode::Edge);
        let graph = concatenate([&edge, &cached]).n();

        let chosen = choose(&graph);
        assert!(
            chosen.contains(&magnitude.n(), false),
            "the pass must rewrite the body of the cache",
        );

        let out = substitute(&graph, &chosen);
        let bodies: HashSet<*const LogicalNode> = testing::collect_cache_arcs(&out)
            .iter()
            .filter(|cache| cache_name(cache) == "sum")
            .map(|cache| match cache.children() {
                Children::Unary(body) => Arc::as_ptr(body),
                _ => panic!("a Cache node has exactly one child"),
            })
            .collect();
        assert_eq!(bodies.len(), 1, "one body on both sides of the edge fill");
    }

    /// The names depend on the shape of the graph alone. Two equal constructions
    /// have different addresses and hash states.
    #[test]
    fn generates_the_same_names_for_two_identical_graphs() {
        let first = generated_cache_names(&testing::nested_reuse_graph(4));
        let second = generated_cache_names(&testing::nested_reuse_graph(4));
        assert!(
            first.len() > 1,
            "nested reuse at depth 4 must admit more than one candidate",
        );
        assert_eq!(first, second, "the same graph must generate the same names");
    }

    /// A generated name avoids the names in the graph, of a `Cache` (index 0) and of
    /// a `CacheLoad` without a definition (index 1).
    #[test]
    fn avoids_a_cache_name_the_user_already_used() {
        let squatted_definition = format!("{GENERATED_CACHE_PREFIX}0");
        let squatted_reference = format!("{GENERATED_CACHE_PREFIX}1");
        let pose = ExprBuilder::<Point>::new("pose", 4);
        let anchor = ExprBuilder::<Point>::new("pose", 4)
            .select(&[0])
            .expect("select");
        let shared = pose.to(&anchor, true).expect("to").magnitude();
        let squatter = pose
            .select(&[1])
            .expect("select")
            .to(&pose.select(&[2]).expect("select"), false)
            .expect("to")
            .magnitude()
            .cache(&squatted_definition);
        // A `CacheLoad` without a definition.
        let dangling = cached_scalar(&squatted_reference, 1);
        let graph = concatenate([&shared, &shared, &squatter, &dangling]).n();

        let chosen = choose(&graph);
        assert_eq!(
            chosen.len(),
            1,
            "only the twice-referenced magnitude is admissible",
        );

        let out = substitute(&graph, &chosen);
        let names: Vec<String> = testing::collect_cache_arcs(&out)
            .iter()
            .map(cache_name)
            .collect();

        assert_eq!(names.len(), 2, "the user's cache and the generated one");
        assert!(
            names.contains(&squatted_definition),
            "the user's own cache name is left alone",
        );
        assert_eq!(
            names.iter().collect::<HashSet<_>>().len(),
            2,
            "the generated name must not reuse the definition name already taken",
        );
        let generated = names
            .iter()
            .find(|name| **name != squatted_definition)
            .expect("one of the two caches is the generated one");
        assert_ne!(
            generated, &squatted_reference,
            "a dangling CacheLoad's name must be avoided too, or the pass turns \
             its CacheNotFound into a silent bind to the generated cache",
        );
    }

    /// The names count from left to right through the expression.
    #[test]
    fn numbers_candidates_left_to_right_through_the_expression() {
        let pose = ExprBuilder::<Point>::new("pose", 4);
        let anchor = ExprBuilder::<Point>::new("pose", 4)
            .select(&[0])
            .expect("select");
        let leftmost = pose.to(&anchor, true).expect("to").magnitude();
        let rightmost = pose
            .select(&[1])
            .expect("select")
            .to(&pose.select(&[2]).expect("select"), false)
            .expect("to")
            .magnitude()
            .wrap_angle()
            .wrap_angle()
            .wrap_angle();
        let graph = concatenate([&leftmost, &leftmost, &rightmost, &rightmost]).n();

        let chosen = choose(&graph);
        assert_eq!(chosen.len(), 2, "both shared subtrees are admissible");

        let out = substitute(&graph, &chosen);
        let caches = testing::collect_cache_arcs(&out);
        let name_over = |body: &Arc<LogicalNode>| -> String {
            caches
                .iter()
                .find(|cache| match cache.children() {
                    Children::Unary(parent) => Arc::ptr_eq(parent, body),
                    _ => false,
                })
                .map(cache_name)
                .expect("a cache was substituted over that body")
        };

        assert_eq!(
            name_over(&leftmost.n()),
            format!("{GENERATED_CACHE_PREFIX}0"),
            "the leftmost candidate is numbered first",
        );
        assert_eq!(
            name_over(&rightmost.n()),
            format!("{GENERATED_CACHE_PREFIX}1"),
            "the rightmost candidate is numbered second",
        );
    }
}
