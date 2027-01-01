//! The admission rule: which sub-expressions are worth caching.
//!
//! One sweep over the `(node, scope)` pairs reachable from the root, children
//! before parents, applies this rule to each:
//!
//! ```text
//! cache v  when  R_v >= 2
//!           and  S_v >= FLOOR
//! ```
//!
//! - `R_v`: the references to the node, from `multiplicity::reference_counts`
//! - `S_v`: the instructions of the subtree, from `cost::subtree_cost`
//!
//! Both conditions save instructions, and with them compile time. A cache computes the
//! entries that something reads, however wide the node is. It adds a store for each of
//! these entries and a load for each read.

use std::sync::Arc;

use crate::logical::{Children, LogicalNode};

use super::cost::{descend_scope, subtree_cost};
use super::multiplicity::reference_counts;
use super::{ChosenSet, FLOOR, ScopeKeyed};

/// A node, and whether an edge fill moves the rows it is computed at.
///
/// The caches inside an edge fill are lowered in place. The same node inside
/// and outside one is two candidates, priced and admitted separately.
type Candidate = (Arc<LogicalNode>, bool);

/// Decide which sub-expressions to cache.
///
/// `S_v` counts a chosen cache below the node as one cache load. Children are
/// decided before their parents for that reason: a sweep from the root would
/// overestimate every parent. Admitting a node changes no `R_v`, and one sweep
/// is enough.
pub(crate) fn choose(root: &Arc<LogicalNode>) -> ChosenSet {
    let counts = reference_counts(root);
    let mut chosen = ChosenSet::empty();

    for (node, moved_rows) in reverse_topological_order(root) {
        // A cache buffer contains the timestamp being computed. An edge fill
        // computes its subtree at another row and lowers the caches there in
        // place, and a cache made inside one would never be read.
        if moved_rows {
            continue;
        }
        let references = counts.get(&node, moved_rows);
        // Skipping the node here saves `subtree_cost` for most of the graph, where
        // the sum of the subtree sizes is quadratic in the length of a
        // concatenation chain.
        if references < 2 {
            continue;
        }
        // `.0` is the instruction count, `.1` the slots.
        let subtree = subtree_cost(&node, moved_rows, &chosen).0;
        if subtree >= FLOOR {
            chosen.insert(&node, moved_rows);
        }
    }

    chosen
}

/// Every `(node, scope)` pair reachable from `root`, children before parents.
///
/// [`descend_scope`] takes the scope down, as in `subtree_cost` and
/// `reference_counts`.
fn reverse_topological_order(root: &Arc<LogicalNode>) -> Vec<Candidate> {
    enum Frame {
        /// Visit the children of this node first.
        Enter(Arc<LogicalNode>, bool),
        /// The subtree is done: this is the position of the node.
        Exit(Arc<LogicalNode>, bool),
    }

    let mut order: Vec<Candidate> = Vec::new();
    let mut visited: ScopeKeyed<()> = ScopeKeyed::default();
    let mut stack = vec![Frame::Enter(Arc::clone(root), false)];

    while let Some(frame) = stack.pop() {
        match frame {
            Frame::Enter(node, moved_rows) => {
                if visited.get(&node, moved_rows).is_some() {
                    continue;
                }
                visited.insert(&node, moved_rows, ());
                let child_scope = descend_scope(&node, moved_rows);
                let children = match node.children() {
                    Children::Leaf => [None, None],
                    Children::Unary(child) => [Some(Arc::clone(child)), None],
                    Children::Binary(left, right) => {
                        [Some(Arc::clone(left)), Some(Arc::clone(right))]
                    }
                };
                stack.push(Frame::Exit(node, moved_rows));
                for child in children.into_iter().flatten() {
                    stack.push(Frame::Enter(child, child_scope));
                }
            }
            Frame::Exit(node, moved_rows) => order.push((node, moved_rows)),
        }
    }

    order
}

#[cfg(test)]
mod tests {
    use super::choose;
    use crate::builder::{ExprBuilder, concatenate};
    use crate::kernel::cse::BETA;
    use crate::kernel::cse::testing::{self, instructions_for, shared_graph_with_references};
    use crate::logical::Children;
    use crate::primitives::{BroadcastMode, FillMode};
    use crate::types::{Point, Scalar, Vector};

    /// The number of caches follows the reuse in the graph and not its size.
    ///
    /// With `FLOOR = 3`:
    ///
    /// ```text
    /// graph              reused  chosen
    /// linear                  1       0
    /// diamond                 1       1
    /// wide reduction          0       1
    /// two fills               2       1
    /// divide_dt               3       1
    /// nested reuse 4          5       4
    /// nested reuse 8          9       8
    /// nested reuse 12        13      12
    /// deep and wide 8x4      10       9
    /// deep and wide 12x32    14      13
    /// ```
    ///
    /// `wide_reduction_graph` shares no node, and its one cache comes from a
    /// `Reduce` that reads its body once per feature.
    ///
    /// The bound of ten times the reuse fails when each reference or each path
    /// gets a cache of its own. It cannot fail when the rule admits every
    /// candidate, which the narrower bound beside it catches on `linear`.
    #[test]
    fn admits_a_cache_count_that_tracks_reuse_rather_than_graph_volume() {
        let corpus = [
            ("linear", testing::linear_graph()),
            ("diamond", testing::diamond_graph().0),
            ("wide reduction", testing::wide_reduction_graph()),
            ("two fills", testing::two_fill_graph()),
            ("divide_dt", testing::divide_dt_graph()),
            ("nested reuse 4", testing::nested_reuse_graph(4)),
            ("nested reuse 8", testing::nested_reuse_graph(8)),
            ("nested reuse 12", testing::nested_reuse_graph(12)),
            ("deep and wide 8x4", testing::deep_and_wide_graph(8, 4)),
            ("deep and wide 12x32", testing::deep_and_wide_graph(12, 32)),
        ];

        for (label, graph) in corpus.iter() {
            let reused = testing::distinct_reused_subexpressions(graph);
            let chosen = choose(graph).len();
            assert!(
                chosen <= 10 * reused.max(1),
                "{label}: {chosen} caches admitted against {reused} reused sub-expressions",
            );
            assert!(
                chosen <= 2 * reused.max(1),
                "{label}: {chosen} caches admitted against {reused} reused \
                 sub-expressions; the order-of-magnitude bound above cannot \
                 fail for over-firing, so this is the one that catches it",
            );
        }

        let deep = choose(&testing::nested_reuse_graph(12)).len();
        let deep_and_wide = choose(&testing::deep_and_wide_graph(12, 32)).len();
        assert!(
            deep_and_wide < 2 * deep,
            "widening a graph 32-fold must not multiply its cache count \
             ({deep} caches deep, {deep_and_wide} deep and wide)",
        );
    }

    #[test]
    fn declines_a_graph_whose_reuse_is_below_threshold() {
        // linear_config's pose InputSource has R = 4 but S = 1.
        let chosen = choose(&testing::linear_graph());
        assert!(chosen.is_empty());
    }

    #[test]
    fn admits_a_reduction_parent_despite_a_single_reference() {
        let reduced = testing::wide_reduction_graph(); // 4-point source, body S = 4, R = 4
        let Children::Unary(body) = reduced.children() else {
            panic!("wide_reduction_graph must produce a Reduce over exactly one body");
        };

        let chosen = choose(&reduced);

        assert!(
            chosen.contains(body, false),
            "a reduction multiplies its parent by its cardinality",
        );
        // Every other node has one parent edge.
        assert_eq!(chosen.len(), 1, "the reduction body is the only candidate");
    }

    /// A node below a `Shift` is a candidate like any other. The buffer has an
    /// entry for each time offset. Two reductions read the shifted body in full.
    #[test]
    fn admits_a_body_that_is_only_reached_below_a_shift() {
        let pose = ExprBuilder::<Point>::new("pose", 33);
        let anchor = ExprBuilder::<Point>::new("pose", 33)
            .select(&[0])
            .expect("select");
        let shifted = pose
            .shift(&[-1], BroadcastMode::ElementWise)
            .expect("shift")
            .to(&anchor, true)
            .expect("to")
            .magnitude();
        let body = shifted.finalize_shift(FillMode::Edge);
        let graph = concatenate([&body, &body.reduce_min(true), &body.reduce_max(true)]).n();

        let chosen = choose(&graph);
        assert!(
            !chosen.is_empty(),
            "a body reached only below a Shift must be a candidate like any other",
        );
    }

    /// The width of a body does not count. Two of its features are read here.
    #[test]
    fn caches_a_wide_body_with_narrow_readers() {
        let values = ExprBuilder::<Scalar>::new("values", 100_000);
        let body = values.add(1.0).expect("add");
        let first = body.select(&[0]).expect("select");
        let last = body.select(&[99_999]).expect("select");
        let chosen = choose(&concatenate([&first, &last]).n());
        assert!(chosen.contains(&body.n(), false));
    }

    /// Nothing smaller than a displacement is cached, however often it is used. The length
    /// of a vector source has two instructions.
    #[test]
    fn the_smallest_cached_expression_is_a_displacement() {
        let pose = ExprBuilder::<Point>::new("pose", 2);
        let select = |point| pose.select(&[point]).expect("select");
        let displacement = select(0).to(&select(1), false).expect("to");
        let length = ExprBuilder::<Vector>::new("velocity", 1).magnitude();

        let used_twice = concatenate([&displacement.magnitude(), &displacement.flatten()]).n();
        assert!(choose(&used_twice).contains(&displacement.n(), false));
        let used_often = concatenate([&length; 5]).n();
        assert!(choose(&used_often).is_empty());
    }

    /// Children are decided before their parents.
    ///
    /// `big` has `S = 9` and two references, and is admitted. `outer` is a
    /// `WrapAngle` over it with two references. With `big` chosen its cost is
    /// `1 + BETA = 2`, below `FLOOR`. A sweep from the root would price it at
    /// `1 + 9 = 10` and admit it.
    #[test]
    fn prices_a_parent_against_the_children_already_chosen_below_it() {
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

        assert!(
            chosen.contains(&big.n(), false),
            "the reused subtree itself must be admitted",
        );
        assert!(
            !chosen.contains(&outer.n(), false),
            "its parent is worth caching only if the child below it was not",
        );
        assert_eq!(chosen.len(), 1, "one cache, not one per level");
    }

    #[test]
    fn beta_is_one_instruction_per_reference_net_of_the_consumer() {
        // A further reference adds the cache load and the select of the
        // concatenation. The select is emitted with and without a cache and is
        // not part of BETA.
        let two = instructions_for(&shared_graph_with_references(2));
        let three = instructions_for(&shared_graph_with_references(3));
        assert_eq!(
            three - two,
            BETA + 1,
            "one cache load plus one concatenate select per further reference",
        );
    }
}
