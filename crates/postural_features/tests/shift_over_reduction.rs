//! A multi-offset shift over a reduction samples the reduced series once per
//! offset.
//!
//! `shift(reduce(x), S)` is the reduced quantity read at each offset in `S`,
//! so it is `S.len()` features wide -- the same width every other
//! one-feature-wide expression takes under the same shift, and the width
//! `compute_output_cardinality` declares for it. It is never one feature
//! holding the reduction over every offset at once: that value corresponds to
//! no expression a caller can write, and the two readings of what the caller
//! asked for agree, because reducing the feature axis and translating time
//! commute.
//!
//! The x-component at `(t, n)` is `t * 100 + n` and y is zero, so summing a
//! flattened point axis sums the x components alone and the result decodes
//! back to the exact time it was read from.

use ndarray::Array3;
use postural_features::builder::ExprBuilder;
use postural_features::input::InputData;
use postural_features::kernel::Kernel;
use postural_features::primitives::{BroadcastMode, FillMode};
use postural_features::types::Point;

const T: usize = 40;
const N: usize = 4;

/// The time every assertion samples: far from both edges, so no
/// `FillMode::Edge` substitution is in play and every value is a genuine read.
const SAMPLE: usize = T - 1;

fn encoded_pose() -> Array3<f64> {
    let mut pose = Array3::<f64>::zeros((T, N, 2));
    for t in 0..T {
        for n in 0..N {
            pose[[t, n, 0]] = (t * 100 + n) as f64;
        }
    }
    pose
}

fn values_at(kernel: &Kernel, t: usize) -> Vec<f64> {
    let pose = encoded_pose();
    let data = InputData::new().add("pose", pose.view()).expect("add pose");
    let out = kernel.compute(&data, None).expect("compute");
    (0..kernel.num_features()).map(|k| out[[t, k, 0]]).collect()
}

/// The sum over every point's x component at time `t`.
fn all_points_at(t: i64) -> f64 {
    (0..N as i64).map(|n| (t * 100 + n) as f64).sum()
}

/// One point's x component at time `t`.
fn point_at(t: i64, n: i64) -> f64 {
    (t * 100 + n) as f64
}

#[test]
fn a_multi_offset_shift_over_a_reduction_yields_one_feature_per_offset() {
    let reduced = ExprBuilder::<Point>::new("pose", N).flatten().reduce_sum();
    assert_eq!(reduced.cardinality(), 1, "a reduction is one feature wide");

    let shifted = reduced
        .shift(&[-1, -2, -3, -4], BroadcastMode::Cross)
        .expect("shift");

    assert_eq!(
        shifted.cardinality(),
        4,
        "four offsets over a one-feature expression is a four-wide axis"
    );

    let kernel = shifted
        .finalize_shift(FillMode::Edge)
        .compile()
        .expect("compile");
    assert_eq!(
        kernel.num_features(),
        4,
        "the compiled kernel must be as wide as the builder declared"
    );
}

#[test]
fn each_feature_is_the_reduction_read_at_its_own_offset() {
    let kernel = ExprBuilder::<Point>::new("pose", N)
        .flatten()
        .reduce_sum()
        .shift(&[-1, -2, -3, -4], BroadcastMode::Cross)
        .expect("shift")
        .finalize_shift(FillMode::Edge)
        .compile()
        .expect("compile");

    // Not sorted: the offsets are laid out in the order they were given, which
    // is parent-slow/new-fast over a parent one feature wide.
    let t = SAMPLE as i64;
    assert_eq!(
        values_at(&kernel, SAMPLE),
        vec![
            all_points_at(t - 1),
            all_points_at(t - 2),
            all_points_at(t - 3),
            all_points_at(t - 4),
        ],
        "each feature is the whole reduction at one offset, not a share of one \
         reduction over all of them"
    );
}

#[test]
fn the_offsets_of_a_reduction_do_not_multiply_into_each_other() {
    let kernel = ExprBuilder::<Point>::new("pose", N)
        .flatten()
        .reduce_sum()
        .shift(&[-1, -2, -3, -4], BroadcastMode::Cross)
        .expect("shift")
        .finalize_shift(FillMode::Edge)
        .compile()
        .expect("compile");

    let collapsed: f64 = (1..=4).map(|o| all_points_at(SAMPLE as i64 - o)).sum();
    let values = values_at(&kernel, SAMPLE);
    assert!(
        !values.contains(&collapsed),
        "no feature may hold the reduction summed over every offset at once, \
         got: {values:?}"
    );
}

#[test]
fn a_reduction_over_a_shifted_parent_composes_with_the_new_offsets() {
    // Three parent offsets, reduced away, then four new ones. The result is
    // four features -- not one holding the reduction over all twelve pairs.
    //
    // The deepest read is `SAMPLE - 16 - 3`, which keeps every one of the
    // twelve in bounds, so no value here is an edge substitution.
    let kernel = ExprBuilder::<Point>::new("pose", N)
        .select(&[0])
        .expect("select")
        .shift(&[-1, -2, -3], BroadcastMode::Cross)
        .expect("parent shift")
        .finalize_shift(FillMode::Edge)
        .flatten()
        .reduce_sum()
        .shift(&[-4, -8, -12, -16], BroadcastMode::Cross)
        .expect("new shift")
        .finalize_shift(FillMode::Edge)
        .compile()
        .expect("compile");

    assert_eq!(kernel.num_features(), 4, "four new offsets, four features");

    let t = SAMPLE as i64;
    let window_at = |new: i64| -> f64 {
        [-1, -2, -3]
            .iter()
            .map(|parent| point_at(t + new + parent, 0))
            .sum()
    };
    assert_eq!(
        values_at(&kernel, SAMPLE),
        vec![window_at(-4), window_at(-8), window_at(-12), window_at(-16)],
        "each feature reduces the parent's own offsets at one new offset"
    );
}

#[test]
fn an_element_wise_shift_over_a_reduction_matches_the_cross_one() {
    // A reduction is one feature wide, so element-wise broadcasts it across the
    // offsets and cross multiplies it by them. Both are the same four reads.
    let build = |mode| {
        ExprBuilder::<Point>::new("pose", N)
            .flatten()
            .reduce_sum()
            .shift(&[-1, -2, -3, -4], mode)
            .expect("shift")
            .finalize_shift(FillMode::Edge)
            .compile()
            .expect("compile")
    };

    let element_wise = build(BroadcastMode::ElementWise);
    let cross = build(BroadcastMode::Cross);

    assert_eq!(element_wise.num_features(), 4);
    assert_eq!(
        values_at(&element_wise, SAMPLE),
        values_at(&cross, SAMPLE),
        "the two modes cannot differ over a parent one feature wide"
    );
}

#[test]
fn a_single_offset_shift_over_a_reduction_stays_one_feature() {
    let kernel = ExprBuilder::<Point>::new("pose", N)
        .flatten()
        .reduce_sum()
        .shift(&[-3], BroadcastMode::Cross)
        .expect("shift")
        .finalize_shift(FillMode::Edge)
        .compile()
        .expect("compile");

    assert_eq!(
        kernel.num_features(),
        1,
        "one offset creates no axis to widen"
    );
    assert_eq!(
        values_at(&kernel, SAMPLE),
        vec![all_points_at(SAMPLE as i64 - 3)]
    );
}

#[test]
fn every_feature_name_describes_the_offset_that_feature_reads() {
    let kernel = ExprBuilder::<Point>::new("pose", N)
        .flatten()
        .reduce_sum()
        .shift(&[-1, -2], BroadcastMode::Cross)
        .expect("shift")
        .finalize_shift(FillMode::Edge)
        .compile()
        .expect("compile");

    let names = kernel.names(None, 8, 8).expect("names");
    assert_eq!(names.len(), 2, "one name per feature");
    assert!(
        names[0].contains("t(-1)") && !names[0].contains("t(-2)"),
        "the first feature reads only at -1, got: {names:?}"
    );
    assert!(
        names[1].contains("t(-2)") && !names[1].contains("t(-1)"),
        "the second feature reads only at -2, got: {names:?}"
    );
}
