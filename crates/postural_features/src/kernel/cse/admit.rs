//! The admission rule: which sub-expressions are worth caching.
//!
//! One sweep over the `(node, scope)` pairs reachable from the root, children
//! before parents, applies this rule to each:
//!
//! ```text
//! cache v  when  S_v >= FLOOR
//!           and  S_v * (R_v - 1) > ALPHA + BETA * R_v
//!           and  C_v <= R_v * K_v
//! ```
//!
//! - `S_v`: the instructions of the subtree, from `cost::subtree_cost`
//! - `R_v`: the references to the node, from `multiplicity::reference_counts`
//! - `C_v`: the entries a cache over the node would have, its cardinality times
//!   the time offsets it is read at (`compiler::offset_multiplicity`)
//! - `K_v`: the width of the section its references are lowered into, from
//!   [`section_widths`]
//!
//! The first two conditions save instructions, and with them compile time. The
//! third keeps the pass from making a graph slower to compute.

use std::sync::Arc;

use crate::kernel::compiler::offset_multiplicity;
use crate::logical::{Children, LogicalNode};

use super::cost::{descend_scope, subtree_cost};
use super::multiplicity::reference_counts;
use super::{ALPHA, BETA, ChosenSet, FLOOR, ReferenceCounts, ScopeKeyed};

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
    let order = reverse_topological_order(root);
    let sections = section_widths(root, &order, &counts);
    let entries = offset_multiplicity(root);
    let mut chosen = ChosenSet::empty();

    for (node, moved_rows) in order {
        // A cache buffer contains the timestamp being computed. An edge fill
        // computes its subtree at another row and lowers the caches there in
        // place, and a cache made inside one would never be read.
        if moved_rows {
            continue;
        }
        let references = counts.get(&node, moved_rows);
        // The rule cannot hold for a single reference. Skipping it here saves
        // `subtree_cost` for most of the graph, where the sum of the subtree
        // sizes is quadratic in the length of a concatenation chain.
        if references < 2 {
            continue;
        }
        // `.0` is the instruction count, `.1` the slots.
        let subtree = subtree_cost(&node, moved_rows, &chosen).0;
        // Every candidate has an entry. 0 would decline a missing one.
        let section = sections.get(&node, moved_rows).copied().unwrap_or(0);
        // The buffer has an entry per feature and time offset, and
        // `offset_multiplicity` is the walk that lays them out.
        let body = node.cardinality().saturating_mul(entries.of(&node));
        if admits(subtree, references, body, section) {
            chosen.insert(&node, moved_rows);
        }
    }

    chosen
}

/// The width of the section each candidate's references are lowered into, `K_v`.
///
/// The compiled output is a set of sections: the main program with the
/// cardinality of the root, and one per cache with the cardinality of its body.
/// `emit_batch_loop` runs every instruction of a section once per feature of that
/// section, also where a consumer keeps only a few of the features. The
/// references to a node cost `S_v * R_v * K_v` inlined.
///
/// The width starts at the root and is pushed down along each parent edge:
///
/// ```text
/// K_c = min over parent edges p of ( min(C_p, K_p) if p may be cached else K_p )
/// ```
///
/// A parent may be cached in two cases:
///
/// - It is a `Cache`, which is a section at any reference count. Its other reads
///   are `CacheLoad` leaves, and a cache written by hand sits at `R = 1`.
/// - It has at least two references. The decision itself is not known here:
///   [`choose`] takes children before parents, and this pass takes parents first.
///
/// The second case also covers parents the rule declines later. Their references
/// land in the section of the parent, `K_p`. The smaller of `C_p` and `K_p` is
/// safe for both outcomes: a `K` that is too small can only decline a candidate.
fn section_widths(
    root: &Arc<LogicalNode>,
    order: &[Candidate],
    counts: &ReferenceCounts,
) -> ScopeKeyed<usize> {
    let root_width = root.cardinality();
    let mut widths: ScopeKeyed<usize> = ScopeKeyed::default();
    // The root has no parent edge. Its section is the main program.
    widths.insert(root, false, root_width);

    for (node, moved_rows) in order.iter().rev() {
        // Every pair has an entry. 0 would decline what is below a missing one.
        let here = widths.get(node, *moved_rows).copied().unwrap_or(0);
        // A cached parent puts its children inside a section of its own.
        let below = if counts.get(node, *moved_rows) >= 2
            || matches!(node.as_ref(), LogicalNode::Cache { .. })
        {
            node.cardinality().min(here)
        } else {
            here
        };
        let child_scope = descend_scope(node, *moved_rows);
        let children = match node.children() {
            Children::Leaf => [None, None],
            Children::Unary(child) => [Some(child), None],
            Children::Binary(left, right) => [Some(left), Some(right)],
        };
        for child in children.into_iter().flatten() {
            match widths.get_mut(child, child_scope) {
                Some(width) => *width = (*width).min(below),
                None => widths.insert(child, child_scope, below),
            }
        }
    }

    widths
}

/// The admission rule for `S_v`, `R_v`, `C_v` and `K_v`.
///
/// `R_v` is 0 for the body of a cache written by hand, and `S_v` reaches
/// millions on deeply nested graphs. All arithmetic saturates.
///
/// `section` does not contain the time offsets below a shift, which `body` does.
/// A candidate under a shift can be declined where inlining costs more.
fn admits(subtree: usize, references: usize, body: usize, section: usize) -> bool {
    // No test depends on this condition, see [`FLOOR`].
    subtree >= FLOOR
        && subtree.saturating_mul(references.saturating_sub(1))
            > ALPHA.saturating_add(BETA.saturating_mul(references))
        // A cache section computes its body once per entry of the buffer. The
        // inlined copies compute it once per feature of the section that holds
        // them. Equality is admitted: a `Reduce` reads its whole body per
        // feature, and `R_v * K_v` equals `C_v` for a body it alone reads.
        && body <= references.saturating_mul(section)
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
    use crate::builder::{ExprBuilder, concatenate, concatenate_shifted};
    use crate::kernel::cse::testing::{
        self, body_graph, cached_body_graph, instructions_for, shared_graph_with_references,
    };
    use crate::kernel::cse::{ALPHA, BETA};
    use crate::logical::Children;
    use crate::primitives::{BroadcastMode, FillMode};
    use crate::types::Point;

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

    /// The magnitude of `narrowing_graph(33)` has `C = 33` and `R = 2`, and its
    /// references sit in the root's section of `K = 2` features. A cache computes
    /// 33 lanes per timestamp and inlining `R * K = 4`. In `benches/cache.rs`
    /// (`cse_throughput`) the cache is 4 times slower for this shape and 36 times
    /// for a width of 1089. The first two conditions of the rule admit it.
    #[test]
    fn declines_a_wide_body_whose_references_narrow_it() {
        let chosen = choose(&testing::narrowing_graph(33));
        assert!(
            chosen.is_empty(),
            "a body 33 wide reached from a 2-feature section must not be cached",
        );
    }

    /// `K_v` is not the width of the root where a cached ancestor sits between.
    ///
    /// The 2-feature `pair` has 32 references and becomes a section of its own,
    /// and the 33-wide body below it is read only there: `33 > 2 * 2` declines
    /// it. Against the 64 features of the root it would be admitted
    /// (`33 <= 2 * 64`), and cost 136 lane operations per timestamp where
    /// inlining costs 16.
    #[test]
    fn prices_a_body_against_the_cached_ancestor_that_narrows_it() {
        let points: Vec<usize> = (0..33).collect();
        let pose = ExprBuilder::<Point>::new("pose", 33)
            .select(&points)
            .expect("select");
        let anchor = ExprBuilder::<Point>::new("pose", 33)
            .select(&[0])
            .expect("select");
        let body = pose.to(&anchor, true).expect("to").magnitude();
        let pair = concatenate([
            &body.select(&[0]).expect("select"),
            &body.select(&[1]).expect("select"),
        ]);
        let graph = concatenate(vec![&pair; 32]).n();

        let chosen = choose(&graph);

        assert!(
            chosen.contains(&pair.n(), false),
            "the 32-times-referenced pair is what creates the narrow section",
        );
        assert!(
            !chosen.contains(&body.n(), false),
            "the body's references sit inside the pair's 2-feature section, \
             not the root's 64-feature one",
        );
        assert_eq!(chosen.len(), 1, "the pair is the only admitted candidate");
    }

    /// A `Cache` written by hand is a section at `R = 1`.
    ///
    /// The reference count alone gives the body `K = 66` and admits it
    /// (`33 <= 2 * 66`). The section of the cache gives `K = 2` and declines it
    /// (`33 > 2 * 2`), at 136 lane operations per timestamp against 16 inlined.
    #[test]
    fn declines_a_wide_body_inside_a_hand_written_cache_that_narrows_it() {
        let points: Vec<usize> = (0..33).collect();
        let pose = ExprBuilder::<Point>::new("pose", 33)
            .select(&points)
            .expect("select");
        let anchor = ExprBuilder::<Point>::new("pose", 33)
            .select(&[0])
            .expect("select");
        let body = pose.to(&anchor, true).expect("to").magnitude();
        let inner = concatenate([
            &body.select(&[0]).expect("select"),
            &body.select(&[1]).expect("select"),
        ]);
        // R = 1: further reads would be `CacheLoad` leaves.
        let cached = inner.cache("u");
        // A wide sibling makes the enclosing section wider than the cache body.
        let spread = ExprBuilder::<Point>::new("pose", 33)
            .select(&(0..32).collect::<Vec<_>>())
            .expect("select");
        let against = ExprBuilder::<Point>::new("pose", 33)
            .select(&[0, 1])
            .expect("select");
        let wide = spread.to(&against, true).expect("to").magnitude();
        let graph = concatenate([&cached, &wide]).n();

        let chosen = choose(&graph);

        assert!(
            !chosen.contains(&body.n(), false),
            "a hand-written cache is a section whatever its reference count, \
             so the body's references land in its 2 features, not the root's 66",
        );
        assert!(chosen.is_empty(), "nothing in this graph is worth caching");
    }

    /// A parent with two references that the rule declines is no section.
    ///
    /// The 66-wide `wide` is declined (`66 > 2 * 2`) and inlined into the
    /// 2-feature section of the root, and the references to the 33-wide `d` land
    /// there. The width of `wide` would give `K = 66` and admit `d`
    /// (`33 <= 2 * 66`). The smaller width `K = 2` declines it, at 136 lane
    /// operations per timestamp with a cache against 16 inlined.
    #[test]
    fn declines_a_wide_body_under_a_parent_the_rule_itself_declines() {
        let points: Vec<usize> = (0..33).collect();
        let pose = ExprBuilder::<Point>::new("pose", 33)
            .select(&points)
            .expect("select");
        let anchor = ExprBuilder::<Point>::new("pose", 33)
            .select(&[0])
            .expect("select");
        let d = pose.to(&anchor, true).expect("to").magnitude();
        // `concatenate` shares the `Arc` and gives `d` two references. The scalar
        // arithmetic of the builder clones the node, and `d.add(&d)` leaves `d`
        // at one reference each.
        let wide = concatenate([&d, &d]);
        let graph = concatenate([
            &wide.select(&[0]).expect("select"),
            &wide.select(&[1]).expect("select"),
        ])
        .n();

        let chosen = choose(&graph);

        assert!(
            !chosen.contains(&wide.n(), false),
            "the 66-wide parent is itself narrowed to a 2-feature section",
        );
        assert!(
            !chosen.contains(&d.n(), false),
            "a declined parent does not become a section: its children's \
             references still land where its own do",
        );
        assert!(chosen.is_empty(), "nothing in this graph is worth caching");
    }

    /// A wide body that its consumers read in full is cached.
    ///
    /// The 33-wide body has `R = 67` in a section of `K = 35` features:
    /// `33 <= 67 * 35`.
    #[test]
    fn still_admits_a_body_no_wider_than_the_section_that_holds_it() {
        let chosen = choose(&testing::wide_shared_graph(33));
        assert!(
            !chosen.is_empty(),
            "shared reuse at section width must stay admitted"
        );
    }

    #[test]
    fn declines_a_graph_whose_reuse_is_below_threshold() {
        // linear_config's pose InputSource has R = 4 but S = 1, so 1*(4-1) > 1*4 is false.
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

    /// A body below a shift of `m` offsets has `C * m` entries.
    ///
    /// `wide` has 3 features and two references below a shift of 3 offsets, and
    /// the two `select` calls above narrow the root to `K = 2` features. Its
    /// cardinality alone is admissible (`3 <= 2 * 2`), and its entries are not
    /// (`3 * 3 > 2 * 2`): 9 lane operations per timestamp against 4 inlined.
    #[test]
    fn declines_a_body_the_offsets_above_it_would_widen_past_its_section() {
        let pose = ExprBuilder::<Point>::new("pose", 4);
        let anchor = ExprBuilder::<Point>::new("pose", 4)
            .select(&[0])
            .expect("select");
        let wide = pose
            .select(&[0, 1, 2])
            .expect("select")
            .to(&anchor, true)
            .expect("to")
            .magnitude();
        // `concatenate` shares the `Arc`: two references to `wide`.
        let shifted = concatenate([&wide, &wide])
            .shift(&[-1, -2, -3], BroadcastMode::Cross)
            .expect("shift");
        let graph = concatenate_shifted([
            &shifted.select(&[0]).expect("select"),
            &shifted.select(&[1]).expect("select"),
        ])
        .finalize_shift(FillMode::Constant(0.0))
        .n();

        let chosen = choose(&graph);

        assert!(
            !chosen.contains(&wide.n(), false),
            "a 3-feature body read at 3 offsets holds 9 buffer entries, which \
             the 2-feature section its references sit in cannot pay for",
        );
        assert!(chosen.is_empty(), "nothing in this graph is worth caching");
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

    #[test]
    fn alpha_is_zero_whatever_the_body_size() {
        // One cache read once costs its load, at every size of the body.
        for depth in [0, 1, 2, 4, 8] {
            let bare = instructions_for(&body_graph(depth));
            let cached = instructions_for(&cached_body_graph(depth));
            assert_eq!(
                cached - bare,
                BETA + ALPHA,
                "per-cache scaffolding must not grow with body size (depth {depth})",
            );
        }
    }
}
