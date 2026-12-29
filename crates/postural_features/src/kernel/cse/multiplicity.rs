//! How many times `compile()` emits each node, `R_v`.
//!
//! Each parent edge adds the factor of the parent's
//! [`NodeRule`](super::cost::NodeRule).

use std::sync::Arc;

use crate::logical::{Children, LogicalNode};

use super::cost::{NodeRule, descend_scope, node_cost};
use super::{ReferenceCounts, ScopeKeyed};

/// Count for every node how many times its direct parents emit it, per scope.
///
/// A node that is both children of a binary parent counts twice. A parent that is
/// itself emitted several times counts once, and `R_v` is a lower bound.
///
/// The walk uses a worklist in place of recursion, which overflows the stack on a
/// chain of a few hundred operations.
pub(crate) fn reference_counts(root: &Arc<LogicalNode>) -> ReferenceCounts {
    let mut counts = ReferenceCounts::default();
    let mut visited: ScopeKeyed<()> = ScopeKeyed::default();
    let mut worklist: Vec<(Arc<LogicalNode>, bool)> = vec![(Arc::clone(root), false)];

    while let Some((node, moved_rows)) = worklist.pop() {
        if visited.get(&node, moved_rows).is_some() {
            continue;
        }
        visited.insert(&node, moved_rows, ());

        let factor = match node_cost(&node).rule {
            NodeRule::Discarding => 0,
            NodeRule::Multiplicative(n) => n,
            NodeRule::Additive | NodeRule::PassThrough => 1,
        };
        let child_scope = descend_scope(&node, moved_rows);

        match node.children() {
            Children::Leaf => {}
            Children::Unary(child) => {
                counts.add(child, child_scope, factor);
                worklist.push((Arc::clone(child), child_scope));
            }
            Children::Binary(left, right) => {
                counts.add(left, child_scope, factor);
                counts.add(right, child_scope, factor);
                worklist.push((Arc::clone(left), child_scope));
                worklist.push((Arc::clone(right), child_scope));
            }
        }
    }

    counts
}

#[cfg(test)]
mod tests {
    use crate::builder::ExprBuilder;
    use crate::primitives::{BroadcastMode, FillMode};
    use crate::types::Point;

    use super::reference_counts;

    #[test]
    fn a_time_delta_edge_contributes_no_references() {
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
        let speed = shifted.divide_dt().finalize_shift(FillMode::Edge);

        // `divide_dt` puts this Arc on the left of the division and in the TimeDelta.
        let numerator = shifted.n();
        let counts = reference_counts(&speed.n());

        // The edge fill at the root moves the rows of everything below it.
        assert_eq!(
            counts.get(&numerator, true),
            1,
            "the numerator is emitted once; the TimeDelta discards its copy",
        );
    }

    #[test]
    fn a_reduction_edge_contributes_its_cardinality() {
        let pose = ExprBuilder::<Point>::new("pose", 10);
        let anchor = ExprBuilder::<Point>::new("pose", 10)
            .select(&[0])
            .expect("select");
        let body = pose.to(&anchor, true).expect("to").magnitude();
        let reduced = body.reduce_sum();

        let counts = reference_counts(&reduced.n());
        assert_eq!(counts.get(&body.n(), false), 10);
    }

    #[test]
    fn a_node_referenced_by_two_edges_sums_their_factors() {
        // Two edges of one Concatenate, a factor of 1 each.
        let (graph, shared) = super::super::testing::diamond_graph();

        let counts = reference_counts(&graph);
        assert_eq!(
            counts.get(&shared, false),
            2,
            "two Additive edges into the same node must accumulate to 2",
        );
    }
}
