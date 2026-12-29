//! A shift stacked on an already-shifted expression must compose with the
//! offset axis underneath it, not collapse it onto its first offset.
//!
//! Each input value encodes `timestamp * 100 + point_index`, so an output
//! decodes back to the exact `(offset, point)` it was read from. The
//! assertions are on decoded offsets, which is what makes them evidence about
//! values rather than about shapes.
//!
//! Every combination of broadcast modes composes, and each has its own test
//! here. Where a test pins the layout it compares unsorted, because the
//! parent-slow/new-fast ordering is a contract, pinned by the literal ordered
//! sequences in `the_composed_axis_is_laid_out_parent_slow_and_new_fast`
//! below and by `broadcast_expand_cross_is_left_slow_right_fast` and
//! `broadcast_expand_cross_is_not_right_slow` in `src/primitives.rs`.
//! `assert_names_match_values`, used throughout this file, does not guard
//! that ordering: names and values flow through separate calls to the same
//! `broadcast_expand` function, so a transposition would move them together
//! and that assertion would still pass. It proves only that names and values
//! agree with each other.

use ndarray::Array3;
use postural_features::builder::ExprBuilder;
use postural_features::input::InputData;
use postural_features::kernel::Kernel;
use postural_features::primitives::{BroadcastMode, FillMode};
use postural_features::types::Point;

const T: usize = 40;
const N: usize = 4;

/// Input where the x-component at (t, n) is `t * 100 + n`.
fn encoded_pose() -> Array3<f64> {
    let mut pose = Array3::<f64>::zeros((T, N, 2));
    for t in 0..T {
        for n in 0..N {
            pose[[t, n, 0]] = (t * 100 + n) as f64;
        }
    }
    pose
}

/// Decode every feature's x-component at `t` into `(offset, point)`.
///
/// Sampled at `t = T - 1`, far from every edge, so no `FillMode::Edge`
/// substitution is in play and every value is a genuine read.
fn decode_at(kernel: &Kernel, t: usize) -> Vec<(i64, i64)> {
    let pose = encoded_pose();
    let data = InputData::new().add("pose", pose.view()).expect("add pose");
    let out = kernel.compute(&data, None).expect("compute");
    (0..kernel.num_features())
        .map(|k| {
            let raw = out[[t, k, 0]] as i64;
            (raw / 100 - t as i64, raw % 100)
        })
        .collect()
}

/// Read each derived name back as the `(offset, point)` it claims to be.
///
/// A name is `pose.<point>.t(<offset>).t(<offset>)...`; the offsets a stacked
/// shift accumulates appear as one `t(..)` segment each, and the read they
/// describe is at their sum.
fn decode_names(kernel: &Kernel) -> Vec<(i64, i64)> {
    kernel
        .names(None, 4, 4)
        .expect("names")
        .iter()
        .map(|name| {
            let mut parts = name.split('.');
            let source = parts.next().expect("source segment");
            assert_eq!(source, "pose", "unexpected source in {name}");
            let point: i64 = parts
                .next()
                .expect("point segment")
                .parse()
                .unwrap_or_else(|_| panic!("unexpected point segment in {name}"));
            let offset: i64 = parts
                .map(|segment| {
                    segment
                        .strip_prefix("t(")
                        .and_then(|rest| rest.strip_suffix(')'))
                        .unwrap_or_else(|| panic!("unexpected offset segment in {name}"))
                        .parse::<i64>()
                        .unwrap_or_else(|_| panic!("unparseable offset in {name}"))
                })
                .sum();
            (offset, point)
        })
        .collect()
}

/// Every feature's name must describe the read that feature actually performs.
///
/// Names come from `broadcast_expand` in the logical layer and values from
/// the composition in the compiler, which calls the same function, so this
/// proves names and values agree with each other -- not that either is
/// correctly ordered. The ordering itself is pinned by the literal sequences
/// in `the_composed_axis_is_laid_out_parent_slow_and_new_fast` and by
/// `broadcast_expand_cross_is_left_slow_right_fast` and
/// `broadcast_expand_cross_is_not_right_slow` in `src/primitives.rs`.
fn assert_names_match_values(kernel: &Kernel) {
    assert_eq!(
        decode_names(kernel),
        decode_at(kernel, T - 1),
        "each derived name must describe the read its feature performs"
    );
}

#[test]
fn stacked_cross_shifts_compose_into_an_outer_product() {
    let kernel = ExprBuilder::<Point>::new("pose", N)
        .select(&[0])
        .expect("select")
        .shift(&[-1, -2], BroadcastMode::Cross)
        .expect("inner shift")
        .shift(&[-10, -20], BroadcastMode::Cross)
        .expect("outer shift")
        .finalize_shift(FillMode::Edge)
        .compile()
        .expect("stacked cross shifts must compile");

    assert_eq!(
        kernel.num_features(),
        4,
        "two offsets stacked on two offsets over one point is a 4-wide axis"
    );

    let mut decoded = decode_at(&kernel, T - 1);
    decoded.sort();
    assert_eq!(
        decoded,
        vec![(-22, 0), (-21, 0), (-12, 0), (-11, 0)],
        "every combination of an inner and an outer offset must be computed"
    );
    assert_names_match_values(&kernel);
}

/// The layout, pinned unsorted: parent slow, new offsets fast.
///
/// `broadcast_expand` lays out both the composed offsets and the derived
/// names, and transposing its two loops yields the identical *set* of offsets.
/// Every sorted assertion in this file would still pass; this one would not,
/// and neither would the name comparison beside it.
#[test]
fn the_composed_axis_is_laid_out_parent_slow_and_new_fast() {
    let kernel = ExprBuilder::<Point>::new("pose", N)
        .select(&[0, 1])
        .expect("select")
        .shift(&[-1, -2], BroadcastMode::Cross)
        .expect("inner shift")
        .shift(&[-10, -20], BroadcastMode::Cross)
        .expect("outer shift")
        .finalize_shift(FillMode::Edge)
        .compile()
        .expect("must compile");

    assert_eq!(kernel.num_features(), 8, "2 points x 2 inner x 2 outer");

    // Not sorted. Point slowest, then the inner offset, then the outer offset
    // fastest -- the order `broadcast_expand` produces at every level.
    assert_eq!(
        decode_at(&kernel, T - 1),
        vec![
            (-11, 0),
            (-21, 0),
            (-12, 0),
            (-22, 0),
            (-11, 1),
            (-21, 1),
            (-12, 1),
            (-22, 1),
        ]
    );

    assert_eq!(
        kernel.names(None, 4, 4).expect("names"),
        vec![
            "pose.0.t(-1).t(-10)",
            "pose.0.t(-1).t(-20)",
            "pose.0.t(-2).t(-10)",
            "pose.0.t(-2).t(-20)",
            "pose.1.t(-1).t(-10)",
            "pose.1.t(-1).t(-20)",
            "pose.1.t(-2).t(-10)",
            "pose.1.t(-2).t(-20)",
        ],
        "names are laid out by the same expansion as the values"
    );
    assert_names_match_values(&kernel);
}

#[test]
fn a_stacked_shift_computes_more_than_a_single_shift_by_its_first_composition() {
    let stacked = ExprBuilder::<Point>::new("pose", N)
        .select(&[0])
        .expect("select")
        .shift(&[-1, -2], BroadcastMode::Cross)
        .expect("inner shift")
        .shift(&[-10, -20], BroadcastMode::Cross)
        .expect("outer shift")
        .finalize_shift(FillMode::Edge)
        .compile()
        .expect("stacked must compile");

    let single = ExprBuilder::<Point>::new("pose", N)
        .select(&[0])
        .expect("select")
        .shift(&[-11, -21], BroadcastMode::Cross)
        .expect("single shift")
        .finalize_shift(FillMode::Edge)
        .compile()
        .expect("single must compile");

    let mut stacked_offsets = decode_at(&stacked, T - 1);
    let mut single_offsets = decode_at(&single, T - 1);
    stacked_offsets.sort();
    single_offsets.sort();

    assert_eq!(single_offsets, vec![(-21, 0), (-11, 0)]);

    // Comparing the two vectors directly would pass on their differing lengths
    // alone and could not fail for the reason that matters, so the relationship
    // is asserted in both directions: the stacked expression computes every
    // read the single one does, and more besides.
    assert!(
        single_offsets
            .iter()
            .all(|read| stacked_offsets.contains(read)),
        "the stacked expression must compute every read the single one does: \
         stacked={stacked_offsets:?} single={single_offsets:?}"
    );
    assert!(
        stacked_offsets
            .iter()
            .any(|read| !single_offsets.contains(read)),
        "the stacked expression must compute reads the single one does not: \
         stacked={stacked_offsets:?} single={single_offsets:?}"
    );
}

#[test]
fn asymmetric_axis_widths_compose_in_both_orders() {
    // 3 inner x 2 outer, and 2 inner x 3 outer: both 6-wide, both containing
    // every sum. Catches a mapper that hardcodes one axis as the fast one.
    for (inner, outer) in [
        (vec![-1, -2, -3], vec![-10, -20]),
        (vec![-1, -2], vec![-10, -20, -30]),
    ] {
        let kernel = ExprBuilder::<Point>::new("pose", N)
            .select(&[0])
            .expect("select")
            .shift(&inner, BroadcastMode::Cross)
            .expect("inner shift")
            .shift(&outer, BroadcastMode::Cross)
            .expect("outer shift")
            .finalize_shift(FillMode::Edge)
            .compile()
            .expect("must compile");

        assert_eq!(kernel.num_features(), inner.len() * outer.len());

        // Unsorted: inner slow, outer fast, for either set of widths.
        let expected: Vec<(i64, i64)> = inner
            .iter()
            .flat_map(|i| outer.iter().map(move |o| ((*i + *o) as i64, 0)))
            .collect();
        assert_eq!(
            decode_at(&kernel, T - 1),
            expected,
            "inner={inner:?} outer={outer:?}"
        );
        assert_names_match_values(&kernel);
    }
}

#[test]
fn a_stacked_shift_over_several_points_keeps_point_identity() {
    // Cardinality comes from both the keypoint axis and the two shift axes; a
    // mapper that mixes them up shows up here and nowhere else.
    let kernel = ExprBuilder::<Point>::new("pose", N)
        .select(&[1, 2])
        .expect("select")
        .shift(&[-1, -2], BroadcastMode::Cross)
        .expect("inner shift")
        .shift(&[-10, -20], BroadcastMode::Cross)
        .expect("outer shift")
        .finalize_shift(FillMode::Edge)
        .compile()
        .expect("must compile");

    assert_eq!(kernel.num_features(), 8, "2 points x 2 inner x 2 outer");

    let mut decoded = decode_at(&kernel, T - 1);
    decoded.sort();

    let mut expected: Vec<(i64, i64)> = [1_i64, 2]
        .iter()
        .flat_map(|&p| [-11_i64, -21, -12, -22].iter().map(move |&o| (o, p)))
        .collect();
    expected.sort();

    assert_eq!(decoded, expected);
    assert_names_match_values(&kernel);
}

/// A cross shift over an element-wise parent.
///
/// The parent ties offset k to point k. A cross shift must move that whole
/// pairing, once per new offset. A lowering that keeps only the parent's *first*
/// offset reads points 1 and 2 at -5 and -9. Every such read is in bounds and
/// raises no error.
#[test]
fn a_cross_shift_over_an_element_wise_parent_keeps_each_point_at_its_own_offset() {
    let kernel = ExprBuilder::<Point>::new("pose", N)
        .select(&[0, 1, 2])
        .expect("select")
        .shift(&[-1, -2, -3], BroadcastMode::ElementWise)
        .expect("element-wise shift")
        .shift(&[-4, -8], BroadcastMode::Cross)
        .expect("cross shift")
        .finalize_shift(FillMode::Edge)
        .compile()
        .expect("a cross shift over an element-wise parent must compile");

    assert_eq!(kernel.num_features(), 6, "3 points x 2 offsets");

    // Unsorted: each point carries its own offset into both new ones.
    assert_eq!(
        decode_at(&kernel, T - 1),
        vec![(-5, 0), (-9, 0), (-6, 1), (-10, 1), (-7, 2), (-11, 2),],
        "point k must be read at its own offset plus each of the new ones"
    );
    assert_names_match_values(&kernel);
}

/// An element-wise shift over a cross parent: offset paired with offset.
///
/// The parent spreads two offsets over one point. An element-wise shift pairs
/// its offsets with those features one to one.
#[test]
fn an_element_wise_shift_over_a_cross_parent_pairs_each_offset_with_one_feature() {
    let kernel = ExprBuilder::<Point>::new("pose", N)
        .select(&[0])
        .expect("select")
        .shift(&[-1, -2], BroadcastMode::Cross)
        .expect("cross shift")
        .shift(&[-10, -20], BroadcastMode::ElementWise)
        .expect("element-wise shift")
        .finalize_shift(FillMode::Edge)
        .compile()
        .expect("an element-wise shift over a cross parent must compile");

    assert_eq!(kernel.num_features(), 2);

    assert_eq!(
        decode_at(&kernel, T - 1),
        vec![(-11, 0), (-22, 0)],
        "feature k takes the parent's offset k and the new offset k"
    );
    assert_names_match_values(&kernel);
}

/// Two element-wise shifts: the offsets add, feature by feature.
#[test]
fn an_element_wise_shift_over_an_element_wise_parent_adds_offset_to_offset() {
    let kernel = ExprBuilder::<Point>::new("pose", N)
        .select(&[0, 1, 2])
        .expect("select")
        .shift(&[-1, -2, -3], BroadcastMode::ElementWise)
        .expect("inner element-wise shift")
        .shift(&[-10, -20, -30], BroadcastMode::ElementWise)
        .expect("outer element-wise shift")
        .finalize_shift(FillMode::Edge)
        .compile()
        .expect("stacked element-wise shifts must compile");

    assert_eq!(kernel.num_features(), 3);

    assert_eq!(
        decode_at(&kernel, T - 1),
        vec![(-11, 0), (-22, 1), (-33, 2)],
        "feature k adds the parent's offset k to the new offset k"
    );
    assert_names_match_values(&kernel);
}

#[test]
fn a_single_shift_moves_every_offset_of_an_element_wise_parent() {
    // An element-wise multi-shift ties offset k to feature k. A following single
    // shift must move all of them, leaving the pairing intact.
    let kernel = ExprBuilder::<Point>::new("pose", N)
        .select(&[0, 1, 2])
        .expect("select")
        .shift(&[-1, -2, -3], BroadcastMode::ElementWise)
        .expect("element-wise shift")
        .shift(&[-10], BroadcastMode::Cross)
        .expect("single shift")
        .finalize_shift(FillMode::Edge)
        .compile()
        .expect("a single shift over an element-wise parent must compile");

    assert_eq!(kernel.num_features(), 3);

    let decoded = decode_at(&kernel, T - 1);
    assert_eq!(
        decoded,
        vec![(-11, 0), (-12, 1), (-13, 2)],
        "feature k must read point k at its own offset plus the single shift"
    );
    assert_names_match_values(&kernel);
}

/// A `Select` that is not a prefix must take each surviving feature's own
/// offset, not the offset that sat at its new position.
///
/// Under an `Identity` mapper a load is paired per feature: feature k reads
/// `source_indices[k]` at `shifts[k]`. Narrowing such a load therefore has to
/// gather both tables. Every other `Select` over an `Identity` load in this
/// suite selects a prefix, and for a prefix the gather and a plain
/// pass-through of the offsets are the same list -- so only a non-prefix
/// selection can tell them apart.
///
/// Bypassing the gather leaves points 1 and 2 read at -1 and -2 instead of at
/// -2 and -3, in bounds, with the names still claiming -2 and -3.
#[test]
fn a_non_prefix_select_keeps_each_feature_paired_with_its_own_offset() {
    let kernel = ExprBuilder::<Point>::new("pose", N)
        .select(&[0, 1, 2])
        .expect("select")
        .shift(&[-1, -2, -3], BroadcastMode::ElementWise)
        .expect("element-wise shift")
        .select(&[1, 2])
        .expect("narrowing select")
        .finalize_shift(FillMode::Edge)
        .compile()
        .expect("a non-prefix select over an element-wise shift must compile");

    assert_eq!(kernel.num_features(), 2);

    assert_eq!(
        decode_at(&kernel, T - 1),
        vec![(-2, 1), (-3, 2)],
        "each surviving feature must keep the offset it was paired with"
    );
    assert_eq!(
        kernel.names(None, 4, 4).expect("names"),
        vec!["pose.1.t(-2)", "pose.2.t(-3)"],
    );
    assert_names_match_values(&kernel);
}

/// The inner shift reads one selected point at three offsets.
#[test]
fn a_cross_shift_composes_with_one_point_at_several_offsets() {
    let kernel = ExprBuilder::<Point>::new("pose", N)
        .select(&[1])
        .expect("select")
        .shift(&[-1, -2, -3], BroadcastMode::ElementWise)
        .expect("element-wise shift")
        .shift(&[-10, -20], BroadcastMode::Cross)
        .expect("cross shift")
        .finalize_shift(FillMode::Edge)
        .compile()
        .expect("one point pairs with every offset");

    assert_eq!(
        decode_at(&kernel, T - 1),
        [(-11, 1), (-21, 1), (-12, 1), (-22, 1), (-13, 1), (-23, 1)]
    );
    assert_names_match_values(&kernel);
}
