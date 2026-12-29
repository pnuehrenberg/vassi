//! Graphs, data and comparisons for the tests of the elimination pass.
//!
//! The pass is private to the crate, and its tests run here and not in `tests/`.
//!
//! The graphs read a 4-point `"pose"` source, and the static ones a static source
//! `"pts"`: `test_data(8, 4)` and `static_test_data(4)` serve all of them.
//! [`narrowing_graph`] and [`wide_shared_graph`] have a source as wide as their
//! body, and no test computes them.
#![allow(dead_code)]

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use ndarray::{Array2, Array3};

use crate::builder::{
    ExprBuilder, StaticPoint, concatenate, concatenate_shifted, concatenate_static,
};
use crate::kernel::CompileContext;
use crate::kernel::slots::slot_counts_of;
use crate::logical::{Children, LogicalNode};
use crate::primitives::{BroadcastMode, FillMode};
use crate::types::{Point, Scalar, Static, Temporal, Unshifted};

/// The least distance at which [`displacements_differ`] takes two displacements
/// as different. The comparisons of kernel outputs are exact.
pub(crate) const EPSILON: f64 = 1e-10;

/// Compare two outputs exactly, with the boundary rows. NaN never compares equal.
///
/// The pass places a shared `Cache` and leaves the arithmetic alone. Both outputs
/// have the same bits.
pub(crate) fn kernel_outputs_equal(left: &Array3<f64>, right: &Array3<f64>) -> bool {
    left.shape() == right.shape() && left.iter().zip(right.iter()).all(|(a, b)| a == b)
}

/// [`kernel_outputs_equal`] for static kernels.
pub(crate) fn static_outputs_equal(left: &Array2<f64>, right: &Array2<f64>) -> bool {
    left.shape() == right.shape() && left.iter().zip(right.iter()).all(|(a, b)| a == b)
}

/// Coordinates that show a wrongly connected cache:
///
/// - x = 0.1t + 0.5n + 0.03tn
/// - y = 0.2t − 0.3n² + 0.01t²
///
/// The graphs compare displacements between points. With coordinates linear in
/// `n`, every equally spaced pair has the same displacement, and a cache of the
/// wrong lane goes unseen. With coordinates linear in `t`, no displacement varies
/// over time, and a cache read at the wrong timestamp goes unseen. The terms
/// `n²`, `tn` and `t²` prevent both.
pub(crate) fn test_data(t_len: usize, n_points: usize) -> Array3<f64> {
    let mut data = Array3::<f64>::zeros((t_len, n_points, 2));
    for step in 0..t_len {
        for point in 0..n_points {
            let (t, n) = (step as f64, point as f64);
            data[[step, point, 0]] = 0.1 * t + 0.5 * n + 0.03 * t * n;
            data[[step, point, 1]] = 0.2 * t - 0.3 * n * n + 0.01 * t * t;
        }
    }
    data
}

/// The coordinates of [`test_data`] at `t = 0`:
///
/// - x = 0.5n
/// - y = −0.3n²
pub(crate) fn static_test_data(n_points: usize) -> Array2<f64> {
    let mut data = Array2::<f64>::zeros((n_points, 2));
    for point in 0..n_points {
        let n = point as f64;
        data[[point, 0]] = 0.5 * n;
        data[[point, 1]] = -0.3 * n * n;
    }
    data
}

/// A graph with one shared node referenced twice, and nothing else to cache.
///
/// Returns the graph and the shared node.
pub(crate) fn diamond_graph() -> (Arc<LogicalNode>, Arc<LogicalNode>) {
    let pose = ExprBuilder::<Point>::new("pose", 4);
    let anchor = ExprBuilder::<Point>::new("pose", 4)
        .select(&[0])
        .expect("select");
    // S = 4: two loads, a displacement, a magnitude. It clears FLOOR = 3 and
    // satisfies 4 * (2 - 1) > ALPHA + BETA * 2.
    let shared = pose.to(&anchor, true).expect("to").magnitude();
    let graph = concatenate([&shared, &shared]).n();
    (graph, shared.n())
}

/// Every sub-expression is used once, as in `linear_config` of
/// `tests/config_cost.rs`. The `pose` source has `R = 4` and `S = 1`, which the
/// rule declines.
pub(crate) fn linear_graph() -> Arc<LogicalNode> {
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
    concatenate([&a, &b]).n()
}

/// `reduce_sum` over a body of `S = 4` and cardinality 4. A `Reduce` emits its
/// parent once per feature of it: the body has one reference site and `R = 4`.
pub(crate) fn wide_reduction_graph() -> Arc<LogicalNode> {
    let pose = ExprBuilder::<Point>::new("pose", 4);
    let anchor = ExprBuilder::<Point>::new("pose", 4)
        .select(&[0])
        .expect("select");
    let body = pose.to(&anchor, true).expect("to").magnitude();
    body.reduce_sum().n()
}

/// A shift of one offset over a load, which `LogicalNode::shift` folds into the
/// load.
pub(crate) fn graph_with_a_shift() -> Arc<LogicalNode> {
    let pose = ExprBuilder::<Point>::new("pose", 4);
    let current = pose.select(&[0, 1, 2]).expect("select");
    current
        .shift(&[-1], BroadcastMode::ElementWise)
        .expect("shift")
        .n()
}

/// An expression of 2 features that uses the level below twice, `depth` levels
/// deep. The two `.select()` calls of a level share one `Arc`.
pub(crate) fn nested_reuse_builder(depth: usize) -> ExprBuilder<Scalar, Unshifted, Temporal> {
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
    let mut v = concatenate([&a, &b]);
    for _ in 0..depth {
        v = concatenate([
            &v.select(&[0]).expect("select"),
            &v.select(&[1]).expect("select"),
        ]);
    }
    v
}

/// [`nested_reuse_builder`] as a bare graph.
pub(crate) fn nested_reuse_graph(depth: usize) -> Arc<LogicalNode> {
    nested_reuse_builder(depth).n()
}

/// [`nested_reuse_builder`] over the static source `"pts"`.
pub(crate) fn static_nested_reuse_builder(depth: usize) -> ExprBuilder<Scalar, Unshifted, Static> {
    let pts = StaticPoint::new("pts", 4);
    let a = pts
        .select(&[0])
        .expect("select")
        .to(&pts.select(&[1]).expect("select"), false)
        .expect("to")
        .magnitude();
    let b = pts
        .select(&[2])
        .expect("select")
        .to(&pts.select(&[3]).expect("select"), false)
        .expect("to")
        .magnitude();
    let mut v = concatenate_static([&a, &b]);
    for _ in 0..depth {
        v = concatenate_static([
            &v.select(&[0]).expect("select"),
            &v.select(&[1]).expect("select"),
        ]);
    }
    v
}

/// One node below two fills, of which the edge fill moves its rows.
///
/// Both references to `shifted` sit inside one `concatenate_shifted`, which gives
/// it `R = 2` under each fill. `R_v` counts direct parent edges. Two references to
/// each `FinalizeShift` would leave `shifted` at `R = 1`.
pub(crate) fn two_fill_graph() -> Arc<LogicalNode> {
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
    let pair = concatenate_shifted([&shifted, &shifted]);
    let edge = pair.finalize_shift(FillMode::Edge);
    let zero = pair.finalize_shift(FillMode::Constant(0.0));
    concatenate([&edge, &zero]).n()
}

/// A cache written by hand and a candidate the pass admits, in one graph.
///
/// `shared` starts at point 0 and is referenced twice. The cache written by hand
/// goes from point 1 to point 2 and is referenced once.
pub(crate) fn user_cache_composition_graph() -> Arc<LogicalNode> {
    let pose = ExprBuilder::<Point>::new("pose", 4);
    let anchor = ExprBuilder::<Point>::new("pose", 4)
        .select(&[0])
        .expect("select");
    let shared = pose.to(&anchor, true).expect("to").magnitude();
    let user_cache = pose
        .select(&[1])
        .expect("select")
        .to(&pose.select(&[2]).expect("select"), false)
        .expect("to")
        .magnitude()
        .cache("user");
    concatenate([&shared, &shared, &user_cache]).n()
}

/// [`nested_reuse_builder`] at `depth`, concatenated `width` times.
///
/// Each cache adds a level to the walks through a `Cache` body, which are recursive
/// in `compile()`.
pub(crate) fn deep_and_wide_graph(depth: usize, width: usize) -> Arc<LogicalNode> {
    let deep = nested_reuse_builder(depth);
    concatenate(vec![&deep; width]).n()
}

/// A body of `width` features whose two references keep one feature each.
///
/// The magnitude has `C = width` and `R = 2` in the root's section of `K = 2`
/// features. A cache computes `width` lanes per timestamp and inlining 4. The
/// same shape is `build_narrowing_consumers(width, 1)` in `benches/cache.rs`.
pub(crate) fn narrowing_graph(width: usize) -> Arc<LogicalNode> {
    let points: Vec<usize> = (0..width).collect();
    let pose = ExprBuilder::<Point>::new("pose", width)
        .select(&points)
        .expect("select");
    let anchor = ExprBuilder::<Point>::new("pose", width)
        .select(&[0])
        .expect("select");
    let wide = pose.to(&anchor, true).expect("to").magnitude();
    concatenate([
        &wide.select(&[0]).expect("select"),
        &wide.select(&[1]).expect("select"),
    ])
    .n()
}

/// The body of [`narrowing_graph`], read in full by every consumer.
///
/// At `width = 33` the magnitude has `C = 33` and `R = 67`, one from the
/// concatenation and 33 from each of the two reductions, in a section of `K = 35`
/// features. The same shape is `build_wide_shared(width)` in `benches/cache.rs`.
pub(crate) fn wide_shared_graph(width: usize) -> Arc<LogicalNode> {
    let points: Vec<usize> = (0..width).collect();
    let pose = ExprBuilder::<Point>::new("pose", width)
        .select(&points)
        .expect("select");
    let anchor = ExprBuilder::<Point>::new("pose", width)
        .select(&[0])
        .expect("select");
    let wide = pose.to(&anchor, true).expect("to").magnitude();
    concatenate([&wide, &wide.reduce_min(true), &wide.reduce_max(true)]).n()
}

/// [`nested_reuse_graph`] as config source. A name that is used twice shares one
/// `Arc`.
pub(crate) fn nested_reuse_config(depth: usize) -> String {
    let mut src = String::from(
        "from vassi.postural_features.expressions.temporal import Point\n\
         from vassi.postural_features import concatenate\n\
         pose = Point(\"pose\", 4)\n\
         v0 = concatenate([pose.select([0]).to(pose.select([1]), cross=False).magnitude(), \
         pose.select([2]).to(pose.select([3]), cross=False).magnitude()])\n",
    );
    for level in 0..depth {
        src.push_str(&format!(
            "v{} = concatenate([v{level}.select([0]), v{level}.select([1])])\n",
            level + 1
        ));
    }
    src.push_str(&format!("v{depth}.compile()\n"));
    src
}

/// A static graph with one shared node, over the source `"pts"`.
pub(crate) fn static_graph() -> Arc<LogicalNode> {
    let pts = StaticPoint::new("pts", 4);
    let anchor = StaticPoint::new("pts", 4).select(&[0]).expect("select");
    // S = 4 and two references, as in `diamond_graph`.
    let shared = pts.to(&anchor, true).expect("to").magnitude();
    concatenate_static([&shared, &shared]).n()
}

/// `divide_dt` puts one `Arc` on both sides of the division: as the dividend and
/// inside the `TimeDelta` of the divisor.
///
/// The shift sits on one operand of the displacement, and the walk below the
/// `TimeDelta` goes through the displacement to find it.
///
/// The quotient is referenced twice. A `TimeDelta` edge counts no reference, and
/// the numerator alone would leave the pass nothing to cache.
pub(crate) fn divide_dt_graph() -> Arc<LogicalNode> {
    let pose = ExprBuilder::<Point>::new("pose", 4);
    let previous = pose
        .shift(&[-1], BroadcastMode::ElementWise)
        .expect("shift");
    let speed = previous
        .to(&pose, false)
        .expect("to")
        .magnitude()
        .divide_dt();
    // A cache inside an edge fill would be lowered in place.
    concatenate_shifted([&speed, &speed])
        .finalize_shift(FillMode::Constant(0.0))
        .n()
}

/// A `FinalizeShift` above a shift above a `Cache`: the buffer has an entry for
/// the shifted reads, and the fill resolves their boundary rows.
pub(crate) fn filled_cache_graph() -> Arc<LogicalNode> {
    let pose = ExprBuilder::<Point>::new("pose", 4);
    let anchor = ExprBuilder::<Point>::new("pose", 4)
        .select(&[0])
        .expect("select");
    let base = pose.to(&anchor, true).expect("to").magnitude();
    base.cache("c")
        .shift(&[-1], BroadcastMode::ElementWise)
        .expect("shift")
        .finalize_shift(FillMode::Edge)
        .n()
}

/// A scalar body whose cost grows by one instruction per `depth`.
///
/// `depth = 0` is two loads, a displacement and a magnitude, `S = 4`. Each level
/// adds a `WrapAngle`, which is one instruction and no slot.
fn scalar_body(depth: usize) -> ExprBuilder<Scalar, Unshifted, Temporal> {
    let pose = ExprBuilder::<Point>::new("pose", 4);
    let mut body = pose
        .select(&[0])
        .expect("select")
        .to(&pose.select(&[1]).expect("select"), false)
        .expect("to")
        .magnitude();
    for _ in 0..depth {
        body = body.wrap_angle();
    }
    body
}

/// [`scalar_body`] without a cache.
pub(crate) fn body_graph(depth: usize) -> Arc<LogicalNode> {
    scalar_body(depth).n()
}

/// [`scalar_body`] in one cache that is read once.
pub(crate) fn cached_body_graph(depth: usize) -> Arc<LogicalNode> {
    scalar_body(depth).cache("body").n()
}

/// One cache definition, read `n` times by a concatenation.
pub(crate) fn shared_graph_with_references(n: usize) -> Arc<LogicalNode> {
    let cached = scalar_body(0).cache("shared");
    concatenate(vec![&cached; n]).n()
}

/// The instructions `graph` lowers to, in the main program and all caches.
pub(crate) fn instructions_for(graph: &Arc<LogicalNode>) -> usize {
    let ctx = CompileContext::from_ast(graph);
    slot_counts_of(graph, &ctx)
        .expect("the corpus graphs compile")
        .instructions
}

/// Visit every distinct allocation reachable from `root` once.
pub(crate) fn for_each_distinct_node(
    root: &Arc<LogicalNode>,
    mut visit: impl FnMut(&Arc<LogicalNode>),
) {
    let mut seen: HashSet<*const LogicalNode> = HashSet::new();
    let mut worklist: Vec<Arc<LogicalNode>> = vec![Arc::clone(root)];
    while let Some(node) = worklist.pop() {
        if !seen.insert(Arc::as_ptr(&node)) {
            continue;
        }
        visit(&node);
        match node.children() {
            Children::Leaf => {}
            Children::Unary(child) => worklist.push(Arc::clone(child)),
            Children::Binary(left, right) => {
                worklist.push(Arc::clone(left));
                worklist.push(Arc::clone(right));
            }
        }
    }
}

/// How many nodes have more than one parent edge. A node below a shared ancestor
/// has one parent edge and does not count.
pub(crate) fn distinct_reused_subexpressions(root: &Arc<LogicalNode>) -> usize {
    let mut parent_edges: HashMap<*const LogicalNode, usize> = HashMap::new();
    for_each_distinct_node(root, |node| {
        let mut count_edge = |child: &Arc<LogicalNode>| {
            *parent_edges.entry(Arc::as_ptr(child)).or_default() += 1;
        };
        match node.children() {
            Children::Leaf => {}
            Children::Unary(child) => count_edge(child),
            Children::Binary(left, right) => {
                count_edge(left);
                count_edge(right);
            }
        }
    });
    parent_edges.values().filter(|&&edges| edges > 1).count()
}

/// Every distinct `Cache` node reachable from `root`, one per definition.
pub(crate) fn collect_cache_arcs(root: &Arc<LogicalNode>) -> Vec<Arc<LogicalNode>> {
    let mut caches: Vec<Arc<LogicalNode>> = Vec::new();
    for_each_distinct_node(root, |node| {
        if matches!(node.as_ref(), LogicalNode::Cache { .. }) {
            caches.push(Arc::clone(node));
        }
    });
    caches
}

/// How many parent edges in `root` point at a `Cache` node.
pub(crate) fn count_cache_reference_edges(root: &Arc<LogicalNode>) -> usize {
    let mut count = 0usize;
    for_each_distinct_node(root, |node| {
        let mut count_edge = |child: &Arc<LogicalNode>| {
            if matches!(child.as_ref(), LogicalNode::Cache { .. }) {
                count += 1;
            }
        };
        match node.children() {
            Children::Leaf => {}
            Children::Unary(child) => count_edge(child),
            Children::Binary(left, right) => {
                count_edge(left);
                count_edge(right);
            }
        }
    });
    count
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The displacement from the point `from` to the point `to` at time `t`.
    fn displacement(data: &Array3<f64>, t: usize, from: usize, to: usize) -> (f64, f64) {
        (
            data[[t, to, 0]] - data[[t, from, 0]],
            data[[t, to, 1]] - data[[t, from, 1]],
        )
    }

    /// Whether two displacements differ by more than [`EPSILON`] in a component.
    ///
    /// `assert_ne!` would accept rounding: two displacements that are equal by their
    /// formula come out as `(0.5, −0.3)` and `(0.5, −0.29999999999999993)`.
    fn displacements_differ(left: (f64, f64), right: (f64, f64)) -> bool {
        (left.0 - right.0).abs() > EPSILON || (left.1 - right.1).abs() > EPSILON
    }

    #[test]
    fn the_data_separates_both_point_pairs_and_timesteps() {
        let data = test_data(8, 4);

        // The two lanes of `nested_reuse_builder`, equally spaced points.
        assert!(
            displacements_differ(displacement(&data, 3, 0, 1), displacement(&data, 3, 2, 3)),
            "an affine layout makes every displacement equal and hollows out the corpus",
        );

        // The same pair at two timestamps.
        assert!(
            displacements_differ(displacement(&data, 0, 0, 1), displacement(&data, 5, 0, 1)),
            "a displacement that cancels t leaves every row, boundary included, equal",
        );
    }

    /// The displacement from the point `from` to the point `to`.
    fn static_displacement(data: &Array2<f64>, from: usize, to: usize) -> (f64, f64) {
        (
            data[[to, 0]] - data[[from, 0]],
            data[[to, 1]] - data[[from, 1]],
        )
    }

    /// The two lanes of [`static_nested_reuse_builder`], equally spaced points.
    #[test]
    fn the_static_data_separates_point_pairs() {
        let data = static_test_data(4);

        assert!(
            displacements_differ(
                static_displacement(&data, 0, 1),
                static_displacement(&data, 2, 3)
            ),
            "an affine layout makes every equally separated displacement equal \
             and hollows out the static corpus",
        );
    }

    #[test]
    fn a_nan_never_compares_equal() {
        let clean = Array3::<f64>::zeros((2, 2, 1));
        let mut leaked = clean.clone();
        leaked[[0, 0, 0]] = f64::NAN;
        assert!(kernel_outputs_equal(&clean, &clean));
        assert!(
            !kernel_outputs_equal(&clean, &leaked),
            "must catch a boundary NaN"
        );
    }

    /// A difference below any tolerance is a difference. The outputs of the pass
    /// have the same bits and do not show whether the comparison is exact.
    #[test]
    fn a_difference_of_one_ulp_is_a_difference() {
        let one = Array3::<f64>::ones((2, 2, 1));
        let mut nudged = one.clone();
        nudged[[1, 1, 0]] = 1.0 + f64::EPSILON;
        assert!(
            (nudged[[1, 1, 0]] - one[[1, 1, 0]]).abs() < EPSILON,
            "the nudge must be below EPSILON, or a comparison with this \
             tolerance would pass as well",
        );
        assert!(
            !kernel_outputs_equal(&one, &nudged),
            "a one-ulp difference must fail: it is what a reordered sum looks \
             like",
        );

        let flat = Array2::<f64>::ones((2, 2));
        let mut flat_nudged = flat.clone();
        flat_nudged[[1, 1]] = 1.0 + f64::EPSILON;
        assert!(!static_outputs_equal(&flat, &flat_nudged));
    }
}
