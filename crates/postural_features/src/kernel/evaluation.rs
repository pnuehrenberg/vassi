//! The work of a kernel for one row, and the values that it stores.
//!
//! Each instruction is computed once for each feature that needs it.

use std::sync::Arc;

use ndarray::ArrayViewMut3;

use super::Kernel;
use super::cse::{equivalence, testing};
use crate::builder::{ExprBuilder, concatenate, concatenate_shifted};
use crate::input::InputData;
use crate::logical::LogicalNode;
use crate::primitives::{BroadcastMode, FillMode};
use crate::types::{Point, Scalar, Temporal, Unshifted, Vector};

type Expression = ExprBuilder<Scalar, Unshifted, Temporal>;

const POINTS: usize = 10;

/// `n` displacements, each from a point to the next one.
fn displacements(n: usize) -> ExprBuilder<Vector, Unshifted, Temporal> {
    let pose = ExprBuilder::<Point>::new("pose", POINTS);
    let from: Vec<usize> = (0..n).collect();
    let to: Vec<usize> = (1..=n).collect();
    pose.select(&from)
        .expect("select")
        .to(&pose.select(&to).expect("select"), false)
        .expect("to")
}

/// The lengths of [`displacements`]. Each takes two loads, a displacement and a
/// magnitude.
fn distances(n: usize) -> Expression {
    displacements(n).magnitude()
}

fn evaluated_values(graph: &Arc<LogicalNode>) -> usize {
    equivalence::compile_without_pass(graph).evaluated_values()
}

#[test]
fn the_last_batch_has_a_lane_for_each_feature() {
    let kernel = distances(5)
        .cache("distances")
        .reduce_min(true)
        .compile()
        .expect("compile");

    // 4 instructions for each distance, then 5 loads and 4 minima.
    assert_eq!(kernel.evaluated_values(), 5 * 4 + 5 + 4);
}

#[test]
fn the_programs_of_a_kernel_with_caches_are_divided() {
    let joined = concatenate([&distances(1), &distances(1)]).cache("joined");
    let kernel = joined.reduce_min(true).compile().expect("compile");
    // 4 instructions for each distance, then 2 loads and a minimum.
    assert_eq!(kernel.evaluated_values(), 2 * 4 + 3);

    let cached = distances(2).cache("cached");
    let kernel = concatenate([&cached, &cached.reduce_min(true)])
        .compile()
        .expect("compile");
    // The cache, a load for each of its features, and the minimum as above.
    assert_eq!(kernel.evaluated_values(), 2 * 4 + 2 + 3);
}

#[test]
fn each_instruction_runs_once_for_each_feature_that_needs_it() {
    let one_by_one = concatenate(vec![distances(1); 64]);
    assert_eq!(evaluated_values(&one_by_one.n()), 64 * 4);

    let blocks = concatenate([&distances(5), &distances(5)]);
    assert_eq!(evaluated_values(&blocks.n()), 2 * 5 * 4);
}

#[test]
fn a_concatenation_below_another_node_is_divided() {
    let pair = concatenate([&distances(1), &distances(1)]);
    let before = pair
        .shift(&[-1], BroadcastMode::ElementWise)
        .expect("shift");
    for (node, graph, needed) in [
        // A constant and a multiplication for each distance.
        (
            "multiply",
            pair.multiply(2.0).expect("multiply"),
            2 * (4 + 2),
        ),
        // A scope and a mask for each distance.
        ("shift", before.finalize_shift(FillMode::Edge), 2 * (4 + 2)),
        ("reduce_min", pair.reduce_min(true), 2 * 4 + 1),
        // Two loads, a displacement and a select for each component.
        (
            "flatten",
            concatenate([&displacements(1).flatten(), &distances(1)]),
            2 * 4 + 4,
        ),
    ] {
        assert_eq!(evaluated_values(&graph.n()), needed, "{node}");
    }
}

#[test]
fn a_cache_computes_only_the_entries_that_are_read() {
    let wide = distances(9);
    let select = |cached: &Expression, entries: &[usize]| cached.select(entries).expect("select");
    let square = |entry: usize| {
        let distance = select(&wide, &[entry]);
        distance.multiply(&distance).expect("multiply")
    };
    let cached = wide.cache("cached");
    let doubled = cached.multiply(2.0).expect("multiply").cache("doubled");
    let steps = cached
        .shift(&[-1, 0, 2], BroadcastMode::Cross)
        .expect("shift")
        .finalize_shift(FillMode::Constant(0.0));

    let (kernels, needed): (Vec<_>, Vec<_>) = [
        // Two distances and a load for each.
        (select(&cached, &[7, 2]), 2 * (4 + 1)),
        // A distance, then a load, a constant and a multiplication, then a load.
        (select(&doubled, &[3]), 4 + 3 + 1),
        // The distances of two rows, then a load and a mask for each.
        (select(&steps, &[0, 5]), 2 * (4 + 2)),
        // The pass adds a cache. Three distances, then two loads and a multiplication for
        // each square.
        (concatenate([1, 4, 7].map(square)), 3 * (4 + 3)),
    ]
    .into_iter()
    .map(|(graph, needed)| (graph.compile().expect("compile"), needed))
    .unzip();

    let evaluated: Vec<usize> = kernels.iter().map(Kernel::evaluated_values).collect();
    assert_eq!(evaluated, needed);
}

/// The pass caches a body with more features than its readers need. The cache computes the
/// entries that something reads, and adds one value for each read. Its stores are not
/// instructions of the bytecode, and do not count here.
#[test]
fn a_cache_adds_at_most_a_load_for_each_read() {
    let three = distances(3);
    let steps = concatenate([&three, &three])
        .shift(&[-1, -2, -3], BroadcastMode::Cross)
        .expect("shift");
    let two_steps = concatenate_shifted([0, 1].map(|i| steps.select(&[i]).expect("select")))
        .finalize_shift(FillMode::Constant(0.0));

    for (reads, graph, loads) in [
        ("two of 33 entries", testing::narrowing_graph(33), 2),
        // A distance is a feature, and an operand of the minimum and of the maximum.
        ("all entries", testing::wide_shared_graph(33), 3 * 33),
        // The pass also caches the concatenation, which reads the distances.
        ("two steps of a distance", two_steps.n(), 2 * 2),
        // Each level reads the two entries of the one below.
        ("nested pairs", testing::nested_reuse_graph(4), 4 * 2),
    ] {
        let cached = equivalence::assert_rewritten(reads, &graph);
        let (with, without) = (evaluated_values(&cached), evaluated_values(&graph));
        assert!(
            with <= without + loads,
            "{reads}: {with}, without a cache {without}"
        );
    }
}

#[test]
fn a_function_stores_only_its_lanes() {
    for n in 1..POINTS {
        assert_stores_only_its_features(&distances(n).compile().expect("compile"));
        assert_stores_only_its_features(&displacements(n).compile().expect("compile"));
    }
}

/// `kernel` writes each value of its output, and leaves the memory behind it unchanged.
fn assert_stores_only_its_features(kernel: &Kernel) {
    const MARK: f64 = -12345.0;

    let data = testing::test_data(1, POINTS);
    let inputs = InputData::new().add("pose", data.view()).expect("add");
    let shape = kernel.output_shape(1);
    let len = shape.0 * shape.1 * shape.2;
    let mut memory = vec![MARK; len + 4];

    let mut output = ArrayViewMut3::from_shape(shape, &mut memory[..len]).expect("shape");
    kernel
        .compute_into(&inputs, None, &mut output)
        .expect("compute");

    assert!(
        memory[..len].iter().all(|value| *value != MARK),
        "{shape:?}"
    );
    assert_eq!(memory[len..], [MARK; 4], "{shape:?}");
}
