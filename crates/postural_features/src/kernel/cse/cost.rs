//! The cost of each variant and the predicted cost of a graph.
//!
//! `compile()` emits a number of instructions and slots per node that follows from
//! the `LogicalNode` alone. [`node_cost`] is the table, and [`subtree_cost`] the
//! walk that adds it up. `multiplicity::reference_counts` reads the same table.

use std::sync::Arc;

use crate::logical::{Children, LogicalNode, ReduceOp};
use crate::physical::SlotCounts;
use crate::primitives::FillMode;

use super::{ChosenSet, ScopeKeyed};

/// How a node combines its own cost with that of its children.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NodeRule {
    /// Every child is emitted once.
    Additive,
    /// `Reduce` emits its child `N` times (`build_reduction_tree`), with `N - 1`
    /// instructions to combine them.
    Multiplicative(usize),
    /// The child is compiled and the result thrown away (`TimeDelta`, `Cache`,
    /// `CacheLoad`).
    Discarding,
    /// The node emits nothing, and its child is emitted once.
    PassThrough,
}

/// The instructions and slots of a node alone, and how its children add to them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct NodeCost {
    pub instr: usize,
    pub slots: SlotCounts,
    pub rule: NodeRule,
}

/// The row of the cost table for `node`.
///
/// The arithmetic and geometry nodes are one instruction, no slot and additive.
pub(crate) fn node_cost(node: &LogicalNode) -> NodeCost {
    use LogicalNode as N;
    let zero = SlotCounts::default();
    match node {
        N::InputSource { .. } => NodeCost {
            instr: 1,
            slots: SlotCounts { loads: 1, ..zero },
            rule: NodeRule::Additive,
        },
        N::StaticInputSource { .. } => NodeCost {
            instr: 1,
            slots: SlotCounts {
                static_loads: 1,
                ..zero
            },
            rule: NodeRule::Additive,
        },
        N::Constant(_) => NodeCost {
            instr: 1,
            slots: zero,
            rule: NodeRule::Additive,
        },
        N::Select { .. } | N::Shift { .. } | N::Named { .. } => NodeCost {
            instr: 0,
            slots: zero,
            rule: NodeRule::PassThrough,
        },
        // The mask over the boundary rows, and the scope of an edge fill.
        N::FinalizeShift { fill, .. } => NodeCost {
            instr: if matches!(fill, FillMode::Edge) { 2 } else { 1 },
            slots: zero,
            rule: NodeRule::PassThrough,
        },
        N::TimeDelta { .. } => NodeCost {
            instr: 1,
            slots: zero,
            rule: NodeRule::Discarding,
        },
        N::Cache { .. } | N::CacheLoad { .. } => NodeCost {
            instr: 1,
            slots: SlotCounts {
                cache_loads: 1,
                ..zero
            },
            rule: NodeRule::Discarding,
        },
        N::Concatenate { .. } | N::Flatten { .. } => NodeCost {
            instr: 1,
            slots: SlotCounts { selects: 1, ..zero },
            rule: NodeRule::Additive,
        },
        N::Absolute { indices, dim, .. } => NodeCost {
            instr: 1,
            slots: if *dim == 0 && indices.is_some() {
                SlotCounts { selects: 1, ..zero }
            } else {
                zero
            },
            rule: NodeRule::Additive,
        },
        N::BinaryReduce { op, .. } => NodeCost {
            instr: if matches!(op, ReduceOp::Mean) { 3 } else { 1 },
            slots: zero,
            rule: NodeRule::Additive,
        },
        N::Reduce { parent, op } => {
            let n = parent.cardinality();
            NodeCost {
                // `compile` returns the parent of a reduction over one feature, also for Mean.
                instr: if n > 1 && matches!(op, ReduceOp::Mean) {
                    2
                } else {
                    0
                },
                slots: zero,
                rule: NodeRule::Multiplicative(n),
            }
        }
        _ => NodeCost {
            instr: 1,
            slots: zero,
            rule: NodeRule::Additive,
        },
    }
}

/// Whether the children of `node` are computed at a row an edge fill picked.
///
/// It stays on below an edge fill: a fill further in starts from the moved row.
pub(crate) fn descend_scope(node: &LogicalNode, moved_rows: bool) -> bool {
    moved_rows
        || matches!(
            node,
            LogicalNode::FinalizeShift {
                fill: FillMode::Edge,
                ..
            }
        )
}

/// Add two `SlotCounts` without overflow. A few levels of nested `Reduce` exceed
/// `usize`, and the `Add` impl of `SlotCounts` panics there.
fn saturating_add_slots(a: SlotCounts, b: SlotCounts) -> SlotCounts {
    SlotCounts {
        instructions: a.instructions.saturating_add(b.instructions),
        loads: a.loads.saturating_add(b.loads),
        static_loads: a.static_loads.saturating_add(b.static_loads),
        cache_loads: a.cache_loads.saturating_add(b.cache_loads),
        selects: a.selects.saturating_add(b.selects),
    }
}

/// Multiply every field of `counts` by `factor` without overflow.
fn saturating_scale(counts: SlotCounts, factor: usize) -> SlotCounts {
    SlotCounts {
        instructions: counts.instructions.saturating_mul(factor),
        loads: counts.loads.saturating_mul(factor),
        static_loads: counts.static_loads.saturating_mul(factor),
        cache_loads: counts.cache_loads.saturating_mul(factor),
        selects: counts.selects.saturating_mul(factor),
    }
}

/// The cost of a node and its child.
fn combine_unary(own: NodeCost, child: (usize, SlotCounts)) -> (usize, SlotCounts) {
    let (child_instr, child_slots) = child;
    match own.rule {
        NodeRule::Discarding => (own.instr, own.slots),
        NodeRule::Multiplicative(n) => {
            let instr = own
                .instr
                .saturating_add(n.saturating_mul(child_instr))
                .saturating_add(n.saturating_sub(1));
            let slots = saturating_add_slots(own.slots, saturating_scale(child_slots, n));
            (instr, slots)
        }
        NodeRule::Additive | NodeRule::PassThrough => (
            own.instr.saturating_add(child_instr),
            saturating_add_slots(own.slots, child_slots),
        ),
    }
}

/// The cost of a node and its two children, each emitted once.
fn combine_binary(
    own: NodeCost,
    left: (usize, SlotCounts),
    right: (usize, SlotCounts),
) -> (usize, SlotCounts) {
    let (left_instr, left_slots) = left;
    let (right_instr, right_slots) = right;
    let instr = own
        .instr
        .saturating_add(left_instr)
        .saturating_add(right_instr);
    let slots = saturating_add_slots(saturating_add_slots(own.slots, left_slots), right_slots);
    (instr, slots)
}

/// The instructions and slots `compile()` emits for `root`, with every node in
/// `chosen` as a cache load.
///
/// `moved_rows` says whether an edge fill above `root` moves the rows it is
/// computed at. A node inside and outside an edge fill is priced for each.
pub(crate) fn subtree_cost(
    root: &Arc<LogicalNode>,
    moved_rows: bool,
    chosen: &ChosenSet,
) -> (usize, SlotCounts) {
    enum Frame {
        /// Price this node, or its children first.
        Enter(Arc<LogicalNode>, bool),
        /// The children are priced: combine them with this node.
        Exit(Arc<LogicalNode>, bool),
    }

    let mut memo: ScopeKeyed<(usize, SlotCounts)> = ScopeKeyed::default();
    let mut stack = vec![Frame::Enter(Arc::clone(root), moved_rows)];

    while let Some(frame) = stack.pop() {
        match frame {
            Frame::Enter(node, moved_rows) => {
                if memo.get(&node, moved_rows).is_some() {
                    continue;
                }
                if chosen.contains(&node, moved_rows) {
                    // A load of the shared `Cache`, whose body is priced once.
                    let cache_load_cost = (
                        super::BETA,
                        SlotCounts {
                            cache_loads: 1,
                            ..SlotCounts::default()
                        },
                    );
                    memo.insert(&node, moved_rows, cache_load_cost);
                    continue;
                }
                let child_scope = descend_scope(&node, moved_rows);
                match node.children() {
                    Children::Leaf => {
                        let cost = node_cost(&node);
                        memo.insert(&node, moved_rows, (cost.instr, cost.slots));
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
                        stack.push(Frame::Enter(left, child_scope));
                        stack.push(Frame::Enter(right, child_scope));
                    }
                }
            }
            Frame::Exit(node, moved_rows) => {
                if memo.get(&node, moved_rows).is_some() {
                    // Enter pushes one Exit per (node, scope).
                    continue;
                }
                let cost = node_cost(&node);
                let child_scope = descend_scope(&node, moved_rows);
                let total = match node.children() {
                    Children::Leaf => (cost.instr, cost.slots),
                    Children::Unary(child) => {
                        let child_cost = memo
                            .get(child, child_scope)
                            .copied()
                            .expect("child cost is memoized before its parent's Exit frame runs");
                        combine_unary(cost, child_cost)
                    }
                    Children::Binary(left, right) => {
                        let left_cost = memo.get(left, child_scope).copied().expect(
                            "left child cost is memoized before its parent's Exit frame runs",
                        );
                        let right_cost = memo.get(right, child_scope).copied().expect(
                            "right child cost is memoized before its parent's Exit frame runs",
                        );
                        combine_binary(cost, left_cost, right_cost)
                    }
                };
                memo.insert(&node, moved_rows, total);
            }
        }
    }

    memo.get(root, moved_rows)
        .copied()
        .expect("root cost is memoized by the walk above")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builder::{ExprBuilder, StaticPoint, cached_scalar, concatenate};
    use crate::kernel::slots::slot_counts_of;
    use crate::kernel::{CompileContext, compile};
    use crate::physical::count_bytecode_slots;
    use crate::primitives::{BroadcastMode, FillMode};
    use crate::types::{Point, Scalar};

    fn predicted_matches_actual(node: &Arc<LogicalNode>) {
        let ctx = CompileContext::from_ast(node);
        let compiled = compile(node, &ctx).expect("compile");
        let actual = count_bytecode_slots(&compiled.op_node).expect("count");
        let (instr, slots) = subtree_cost(node, false, &ChosenSet::empty());
        // `compile` closes a graph with open shifts with a mask at the root,
        // which belongs to no node.
        let root_mask = usize::from(matches!(
            compiled.op_node,
            crate::physical::OpNode::RowMask { fill: None, .. }
        ));

        assert_eq!(
            instr + root_mask,
            actual.instructions,
            "instruction count for {node:?}"
        );
        assert_eq!(slots.loads, actual.loads, "loads for {node:?}");
        assert_eq!(slots.cache_loads, actual.cache_loads, "cache loads");
        assert_eq!(slots.static_loads, actual.static_loads, "static loads");
        assert_eq!(slots.selects, actual.selects, "selects for {node:?}");
    }

    /// The rows of `Cache` and `CacheLoad` describe the main program alone. Both
    /// sides add up the main program and every cache.
    fn predicted_matches_actual_with_caches(
        main: &Arc<LogicalNode>,
        cache_bodies: &[Arc<LogicalNode>],
    ) {
        let ctx = CompileContext::from_ast(main);
        let actual = slot_counts_of(main, &ctx).expect("slot count");

        let (mut instr, mut slots) = subtree_cost(main, false, &ChosenSet::empty());
        for body in cache_bodies {
            let (body_instr, body_slots) = subtree_cost(body, false, &ChosenSet::empty());
            instr += body_instr;
            slots = slots + body_slots;
        }

        assert_eq!(instr, actual.instructions, "instruction count for {main:?}");
        assert_eq!(slots.loads, actual.loads, "loads for {main:?}");
        assert_eq!(slots.cache_loads, actual.cache_loads, "cache loads");
        assert_eq!(slots.static_loads, actual.static_loads, "static loads");
        assert_eq!(slots.selects, actual.selects, "selects for {main:?}");
    }

    #[test]
    fn predicts_a_reduction_which_multiplies_its_parent() {
        let pose = ExprBuilder::<Point>::new("pose", 10);
        let anchor = ExprBuilder::<Point>::new("pose", 10)
            .select(&[0])
            .expect("select");
        let node = pose
            .to(&anchor, true)
            .expect("to")
            .magnitude()
            .reduce_sum()
            .n();
        predicted_matches_actual(&node);
    }

    #[test]
    fn predicts_an_input_source_leaf() {
        let node = ExprBuilder::<Point>::new("pose", 4).n();
        predicted_matches_actual(&node);
    }

    #[test]
    fn predicts_a_static_input_source_leaf() {
        let node = StaticPoint::new("pts", 4).n();
        predicted_matches_actual(&node);
    }

    #[test]
    fn predicts_a_constant_leaf() {
        let node = ExprBuilder::<Scalar>::constant(2.0).n();
        predicted_matches_actual(&node);
    }

    #[test]
    fn predicts_select_folding_into_its_parent_load() {
        let pose = ExprBuilder::<Point>::new("pose", 4);
        let node = pose.select(&[0, 1]).expect("select").n();
        predicted_matches_actual(&node);
    }

    #[test]
    fn predicts_shift_over_a_load_chain() {
        // A shift over a select of a source.
        let node = super::super::testing::graph_with_a_shift();
        predicted_matches_actual(&node);
    }

    #[test]
    fn predicts_a_multi_offset_shift_over_a_derived_subtree() {
        // The shifted subtree is emitted once for all offsets. Two offsets over a
        // derived parent differ from a cost per offset.
        let pose = ExprBuilder::<Point>::new("pose", 4);
        let anchor = ExprBuilder::<Point>::new("pose", 4)
            .select(&[0])
            .expect("select");
        let node = pose
            .to(&anchor, true)
            .expect("to")
            .magnitude()
            .shift(&[-1, -2], BroadcastMode::Cross)
            .expect("shift")
            .finalize_shift(FillMode::Edge)
            .n();
        predicted_matches_actual(&node);
    }

    #[test]
    fn predicts_time_delta_discarding_its_parent_edge() {
        let pose = ExprBuilder::<Point>::new("pose", 4);
        let current = pose.select(&[0, 1, 2]).expect("select");
        let previous = current
            .shift(&[-1], BroadcastMode::ElementWise)
            .expect("shift");
        // `divide_dt` shares one Arc between the division and the TimeDelta.
        let node = current
            .to(&previous, false)
            .expect("to")
            .magnitude()
            .divide_dt()
            .n();
        predicted_matches_actual(&node);
    }

    #[test]
    fn predicts_finalize_shift_as_a_pass_through() {
        let pose = ExprBuilder::<Point>::new("pose", 4);
        let anchor = ExprBuilder::<Point>::new("pose", 4)
            .select(&[0])
            .expect("select");
        let node = pose
            .to(&anchor, false)
            .expect("to")
            .magnitude()
            .shift(&[-1], BroadcastMode::ElementWise)
            .expect("shift")
            .finalize_shift(FillMode::Edge)
            .n();
        predicted_matches_actual(&node);
    }

    #[test]
    fn predicts_angle() {
        let pose = ExprBuilder::<Point>::new("pose", 4);
        let v1 = pose
            .select(&[0])
            .expect("select")
            .to(&pose.select(&[1]).expect("select"), false)
            .expect("to");
        let v2 = pose
            .select(&[1])
            .expect("select")
            .to(&pose.select(&[2]).expect("select"), false)
            .expect("to");
        let node = v1.angle(&v2, false).expect("angle").n();
        predicted_matches_actual(&node);
    }

    #[test]
    fn predicts_alignment() {
        let pose = ExprBuilder::<Point>::new("pose", 4);
        let v1 = pose
            .select(&[0])
            .expect("select")
            .to(&pose.select(&[1]).expect("select"), false)
            .expect("to");
        let v2 = pose
            .select(&[1])
            .expect("select")
            .to(&pose.select(&[2]).expect("select"), false)
            .expect("to");
        let node = v1.alignment(&v2, false).expect("alignment").n();
        predicted_matches_actual(&node);
    }

    #[test]
    fn predicts_project() {
        let pose = ExprBuilder::<Point>::new("pose", 4);
        let v1 = pose
            .select(&[0])
            .expect("select")
            .to(&pose.select(&[1]).expect("select"), false)
            .expect("to");
        let v2 = pose
            .select(&[1])
            .expect("select")
            .to(&pose.select(&[2]).expect("select"), false)
            .expect("to");
        let node = v1.project(&v2, false).expect("project").n();
        predicted_matches_actual(&node);
    }

    #[test]
    fn predicts_project_scalar() {
        let pose = ExprBuilder::<Point>::new("pose", 4);
        let v1 = pose
            .select(&[0])
            .expect("select")
            .to(&pose.select(&[1]).expect("select"), false)
            .expect("to");
        let v2 = pose
            .select(&[1])
            .expect("select")
            .to(&pose.select(&[2]).expect("select"), false)
            .expect("to");
        let node = v1.project_scalar(&v2, false).expect("project_scalar").n();
        predicted_matches_actual(&node);
    }

    #[test]
    fn predicts_project_components() {
        let pose = ExprBuilder::<Point>::new("pose", 4);
        let v1 = pose
            .select(&[0])
            .expect("select")
            .to(&pose.select(&[1]).expect("select"), false)
            .expect("to");
        let v2 = pose
            .select(&[1])
            .expect("select")
            .to(&pose.select(&[2]).expect("select"), false)
            .expect("to");
        let node = v1
            .project_components(&v2, false)
            .expect("project_components")
            .n();
        predicted_matches_actual(&node);
    }

    #[test]
    fn predicts_reject() {
        let pose = ExprBuilder::<Point>::new("pose", 4);
        let v1 = pose
            .select(&[0])
            .expect("select")
            .to(&pose.select(&[1]).expect("select"), false)
            .expect("to");
        let v2 = pose
            .select(&[1])
            .expect("select")
            .to(&pose.select(&[2]).expect("select"), false)
            .expect("to");
        let node = v1.reject(&v2, false).expect("reject").n();
        predicted_matches_actual(&node);
    }

    #[test]
    fn predicts_binary_op() {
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
        let node = a.add(&b).expect("add").n();
        predicted_matches_actual(&node);
    }

    #[test]
    fn predicts_binary_reduce_min() {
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
        let node = a
            .min(&b, BroadcastMode::ElementWise, true)
            .expect("min")
            .n();
        predicted_matches_actual(&node);
    }

    #[test]
    fn predicts_binary_reduce_mean_expands_to_three_instructions() {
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
        let node = a.mean(&b, BroadcastMode::ElementWise).expect("mean").n();
        predicted_matches_actual(&node);
    }

    #[test]
    fn predicts_reduce_min() {
        let pose = ExprBuilder::<Point>::new("pose", 10);
        let anchor = ExprBuilder::<Point>::new("pose", 10)
            .select(&[0])
            .expect("select");
        let node = pose
            .to(&anchor, true)
            .expect("to")
            .magnitude()
            .reduce_min(true)
            .n();
        predicted_matches_actual(&node);
    }

    #[test]
    fn predicts_reduce_mean_adds_two_instructions_for_the_divide() {
        let pose = ExprBuilder::<Point>::new("pose", 10);
        let anchor = ExprBuilder::<Point>::new("pose", 10)
            .select(&[0])
            .expect("select");
        let node = pose
            .to(&anchor, true)
            .expect("to")
            .magnitude()
            .reduce_mean()
            .n();
        predicted_matches_actual(&node);
    }

    #[test]
    fn predicts_reduce_over_a_single_element_returns_the_parent_untouched() {
        let pose = ExprBuilder::<Point>::new("pose", 1);
        let anchor = ExprBuilder::<Point>::new("pose", 1)
            .select(&[0])
            .expect("select");
        let node = pose
            .to(&anchor, false)
            .expect("to")
            .magnitude()
            .reduce_sum()
            .n();
        predicted_matches_actual(&node);
    }

    #[test]
    fn predicts_a_shared_subtree_referenced_twice_without_caching() {
        // The same Arc in both branches counts twice.
        let (graph, _shared) = super::super::testing::diamond_graph();
        predicted_matches_actual(&graph);
    }

    #[test]
    fn predicts_flatten() {
        let pose = ExprBuilder::<Point>::new("pose", 4);
        let v = pose
            .select(&[0])
            .expect("select")
            .to(&pose.select(&[1]).expect("select"), false)
            .expect("to");
        let node = v.flatten().n();
        predicted_matches_actual(&node);
    }

    #[test]
    fn predicts_absolute_with_selective_indices_uses_a_select_slot() {
        let pose = ExprBuilder::<Point>::new("pose", 4);
        let v = pose
            .select(&[0])
            .expect("select")
            .to(&pose.select(&[1]).expect("select"), false)
            .expect("to");
        let node = v.absolute(Some(&[0]), Some(0)).expect("absolute").n();
        predicted_matches_actual(&node);
    }

    #[test]
    fn predicts_absolute_with_no_indices_needs_no_select_slot() {
        let pose = ExprBuilder::<Point>::new("pose", 4);
        let v = pose
            .select(&[0])
            .expect("select")
            .to(&pose.select(&[1]).expect("select"), false)
            .expect("to");
        let node = v.absolute(None, Some(0)).expect("absolute").n();
        predicted_matches_actual(&node);
    }

    #[test]
    fn predicts_absolute_on_the_spatial_axis_never_uses_a_select() {
        let pose = ExprBuilder::<Point>::new("pose", 4);
        let v = pose
            .select(&[0])
            .expect("select")
            .to(&pose.select(&[1]).expect("select"), false)
            .expect("to");
        // dim=1 has no mask, also with indices.
        let node = v.absolute(Some(&[1]), Some(1)).expect("absolute").n();
        predicted_matches_actual(&node);
    }

    #[test]
    fn predicts_absolute_on_a_scalar_parent() {
        let pose = ExprBuilder::<Point>::new("pose", 4);
        let d = pose
            .select(&[0, 1])
            .expect("select")
            .to(&pose.select(&[2, 3]).expect("select"), false)
            .expect("to")
            .magnitude();
        let node = d.absolute(Some(&[0]), Some(0)).expect("absolute").n();
        predicted_matches_actual(&node);
    }

    #[test]
    fn predicts_wrap_angle() {
        let pose = ExprBuilder::<Point>::new("pose", 2);
        let s = pose
            .select(&[0])
            .expect("select")
            .to(&pose.select(&[1]).expect("select"), false)
            .expect("to")
            .magnitude();
        let node = s.wrap_angle().n();
        predicted_matches_actual(&node);
    }

    #[test]
    fn predicts_named_as_a_pass_through() {
        let pose = ExprBuilder::<Point>::new("pose", 4);
        let s = pose
            .select(&[0])
            .expect("select")
            .to(&pose.select(&[1]).expect("select"), false)
            .expect("to")
            .magnitude();
        let node = s.define("distance").n();
        predicted_matches_actual(&node);
    }

    #[test]
    fn predicts_a_cache_definition_and_its_load_sites_by_summing_programs() {
        let pose = ExprBuilder::<Point>::new("pose", 4);
        let anchor = ExprBuilder::<Point>::new("pose", 4)
            .select(&[0])
            .expect("select");
        let body = pose.to(&anchor, true).expect("to").magnitude();
        let cached = body.cache("c");
        let main = concatenate([&cached, &cached]).n();
        predicted_matches_actual_with_caches(&main, &[body.n()]);
    }

    #[test]
    fn predicts_a_cache_load_reference_by_summing_programs() {
        let pose = ExprBuilder::<Point>::new("pose", 4);
        let anchor = ExprBuilder::<Point>::new("pose", 4)
            .select(&[0])
            .expect("select");
        let body = pose.to(&anchor, true).expect("to").magnitude();
        let cached = body.cache("c");
        let via_load = cached_scalar("c", cached.cardinality());
        let main = concatenate([&cached, &via_load]).n();
        predicted_matches_actual_with_caches(&main, &[body.n()]);
    }

    /// A chosen node counts as a cache load in the scope it was chosen in alone.
    ///
    /// The body of the cache in `testing::filled_cache_graph()` gets an edge fill of
    /// its own. Its cost as a node and as a cache load differ there.
    #[test]
    fn subtree_cost_consults_the_descended_scope_for_the_chosen_lookup() {
        let fixture = super::super::testing::filled_cache_graph();
        let descend = |node: &Arc<LogicalNode>, what: &str| match node.children() {
            Children::Unary(child) => Arc::clone(child),
            _ => panic!("{what} must have exactly one child"),
        };
        let shift_node = descend(&fixture, "the finalize");
        let cache_node = descend(&shift_node, "the shift");
        let body = descend(&cache_node, "the cache definition");
        let root = Arc::new(LogicalNode::FinalizeShift {
            parent: Arc::clone(&body),
            fill: FillMode::Edge,
        });

        // The scope of the edge fill, and its mask.
        let finalize_cost = 2;
        let cache_load_cost = (
            finalize_cost + super::super::BETA,
            SlotCounts {
                cache_loads: 1,
                ..SlotCounts::default()
            },
        );
        // Chosen in the scope below the edge fill.
        let mut chosen_under_moved_rows = ChosenSet::empty();
        chosen_under_moved_rows.insert(&body, true);
        assert_eq!(
            subtree_cost(&root, false, &chosen_under_moved_rows),
            cache_load_cost,
            "descend_scope must turn the moved rows on through FinalizeShift{{Edge}}, \
             and the chosen lookup at `body` must use that descended scope"
        );

        // Chosen in the scope above the fill, which does not match.
        let mut chosen_above = ChosenSet::empty();
        chosen_above.insert(&body, false);
        let priced_under_wrong_scope = subtree_cost(&root, false, &chosen_above);
        assert_ne!(
            priced_under_wrong_scope, cache_load_cost,
            "an entry recorded under the wrong scope must not collapse the body"
        );
        assert_eq!(
            priced_under_wrong_scope,
            (
                finalize_cost + 4,
                SlotCounts {
                    loads: 2,
                    ..SlotCounts::default()
                }
            ),
            "the body's normal cost: two loads, a displacement, a magnitude"
        );
    }
}
