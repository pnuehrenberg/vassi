//! How shifts are lowered, one test per kind of expression. Values decode back to
//! the time they were read from: x at (t, n) is `t * 100 + n`, y is its negative.

use ndarray::{Array2, Array3};
use postural_features::builder::ExprBuilder;
use postural_features::input::InputData;
use postural_features::kernel::{CompileContext, Kernel, compile};
use postural_features::primitives::{BroadcastMode, FillMode};
use postural_features::types::Point;

const T: usize = 40;
const SAMPLE: usize = T - 1;

fn encoded(n_points: usize) -> Array3<f64> {
    let mut a = Array3::<f64>::zeros((T, n_points, 2));
    for t in 0..T {
        for n in 0..n_points {
            a[[t, n, 0]] = (t * 100 + n) as f64;
            a[[t, n, 1]] = -((t * 100 + n) as f64);
        }
    }
    a
}

fn values(kernel: &Kernel, n_points: usize) -> Vec<f64> {
    let pose = encoded(n_points);
    let data = InputData::new().add("pose", pose.view()).expect("add pose");
    let out = kernel.compute(&data, None).expect("compute");
    (0..kernel.num_features())
        .map(|k| out[[SAMPLE, k, 0]])
        .collect()
}

/// The four features of `pose.select([0,1]).shift([-1,-2], Cross)`, in order.
fn shifted_pair_expected() -> Vec<f64> {
    let t = SAMPLE as f64;
    vec![
        (t - 1.0) * 100.0,       // pose.0.t(-1)
        (t - 2.0) * 100.0,       // pose.0.t(-2)
        (t - 1.0) * 100.0 + 1.0, // pose.1.t(-1)
        (t - 2.0) * 100.0 + 1.0, // pose.1.t(-2)
    ]
}

fn shifted_pair() -> postural_features::builder::ExprBuilder<
    Point,
    postural_features::types::HasShift,
    postural_features::types::Temporal,
> {
    ExprBuilder::<Point>::new("pose", 4)
        .select(&[0, 1])
        .expect("select")
        .shift(&[-1, -2], BroadcastMode::Cross)
        .expect("shift")
}

#[test]
fn select_past_the_source_table_does_not_panic() {
    let parent = shifted_pair();
    assert_eq!(parent.cardinality(), 4);

    for indices in [vec![0usize, 2], vec![3], vec![2, 3]] {
        let selected = parent.select(&indices).expect("select is in range");
        let kernel = selected
            .finalize_shift(FillMode::Edge)
            .compile()
            .expect("a selection of a shifted read must compile");
        assert_eq!(kernel.num_features(), indices.len());
    }
}

#[test]
fn select_returns_the_features_it_names() {
    let parent = shifted_pair();
    let flat = shifted_pair_expected();

    for indices in [vec![1usize], vec![1, 0], vec![0, 2], vec![3], vec![3, 1, 0]] {
        let kernel = parent
            .select(&indices)
            .expect("select")
            .finalize_shift(FillMode::Edge)
            .compile()
            .expect("compile");
        let got = values(&kernel, 4);
        let want: Vec<f64> = indices.iter().map(|&i| flat[i]).collect();
        assert_eq!(
            got, want,
            "select({indices:?}) must return flat features {indices:?}"
        );
    }
}

#[test]
fn selecting_the_whole_shifted_axis_is_the_identity() {
    let parent = shifted_pair();
    let kernel = parent
        .select(&[0, 1, 2, 3])
        .expect("select")
        .finalize_shift(FillMode::Edge)
        .compile()
        .expect("compile");
    assert_eq!(values(&kernel, 4), shifted_pair_expected());
}

fn names_of<G, S, D>(b: &ExprBuilder<G, S, D>) -> Vec<String>
where
    G: postural_features::types::GeometricType,
    S: postural_features::types::ShiftState,
    D: postural_features::types::Dimensionality,
{
    b.names(Some(0), 8, 8).expect("names")
}

/// Every `src/common/` function reaches the compiler through this shape: a
/// derived expression built from load chains under element-wise binaries,
/// shifted by several offsets. Its layout is feature-slow, offset-fast, and
/// the order of the output features depends on it.
#[test]
fn a_derived_element_wise_expression_lays_the_offset_axis_out_last() {
    let p = ExprBuilder::<Point>::new("pose", 6);
    let dist = p
        .select(&[0, 1, 2])
        .expect("select")
        .to(&p.select(&[3, 4, 5]).expect("select"), false)
        .expect("to")
        .magnitude();
    assert_eq!(dist.cardinality(), 3);

    let shifted = dist.shift(&[-1, -2], BroadcastMode::Cross).expect("shift");
    assert_eq!(shifted.cardinality(), 6);

    // The offset annotates the expression the caller shifted, so it reads as a
    // suffix on the derived name rather than folded into each leaf argument.
    let names = names_of(&shifted);
    for feature in 0..3usize {
        for (offset_index, offset) in [-1i32, -2].iter().enumerate() {
            let k = feature * 2 + offset_index;
            assert!(
                names[k].contains(&format!("pose.{feature}")),
                "k={k} must be feature {feature}, got {}",
                names[k]
            );
            assert!(
                names[k].ends_with(&format!(".t({offset})")),
                "k={k} must read at offset {offset}, got {}",
                names[k]
            );
        }
    }
}

/// Writing the shift before the flatten keeps the component axis innermost.
#[test]
fn shifting_before_flattening_keeps_the_component_axis_innermost() {
    let shifted = ExprBuilder::<Point>::new("pose", 2)
        .shift(&[-1, -2], BroadcastMode::Cross)
        .expect("shift")
        .flatten();
    assert_eq!(shifted.cardinality(), 8);
    assert_eq!(
        names_of(&shifted),
        vec![
            "pose.0.t(-1).x",
            "pose.0.t(-1).y",
            "pose.0.t(-2).x",
            "pose.0.t(-2).y",
            "pose.1.t(-1).x",
            "pose.1.t(-1).y",
            "pose.1.t(-2).x",
            "pose.1.t(-2).y",
        ]
    );
}

/// A stacked shift composes parent-slow, new-fast.
#[test]
fn a_stacked_shift_composes_parent_slow_and_new_fast() {
    let stacked = ExprBuilder::<Point>::new("pose", 1)
        .shift(&[-1, -2], BroadcastMode::Cross)
        .expect("inner shift")
        .shift(&[-10, -20], BroadcastMode::Cross)
        .expect("outer shift");
    assert_eq!(stacked.cardinality(), 4);
    // Name derivation nests the annotations rather than summing the offsets --
    // `derive_inner`'s Shift arm formats `{n}.t({s:+})` over whatever the parent
    // already rendered. The composed offsets are -11, -21, -12, -22, and the
    // ordering is parent-slow/new-fast, which is what this pins.
    assert_eq!(
        names_of(&stacked),
        vec![
            "pose.0.t(-1).t(-10)",
            "pose.0.t(-1).t(-20)",
            "pose.0.t(-2).t(-10)",
            "pose.0.t(-2).t(-20)",
        ]
    );
}

/// A shift over a reduction reads the reduced quantity at each offset. The
/// reduction does not run over the offsets.
#[test]
fn a_shift_over_a_reduction_yields_one_feature_per_offset() {
    let reduced = ExprBuilder::<Point>::new("pose", 4)
        .flatten()
        .select(&[0, 2, 4, 6])
        .expect("the x components")
        .reduce_sum();
    assert_eq!(reduced.cardinality(), 1);

    let shifted = reduced
        .shift(&[-1, -2, -3, -4], BroadcastMode::Cross)
        .expect("shift");
    assert_eq!(shifted.cardinality(), 4, "four offsets, four features");

    let kernel = shifted
        .finalize_shift(FillMode::Edge)
        .compile()
        .expect("compile");
    assert_eq!(kernel.num_features(), 4);

    let t = SAMPLE as f64;
    let want: Vec<f64> = [1.0, 2.0, 3.0, 4.0]
        .iter()
        .map(|d| (0..4).map(|n| (t - d) * 100.0 + n as f64).sum())
        .collect();
    assert_eq!(values(&kernel, 4), want);
}

/// One shift above a Cross binary creates one axis.
#[test]
fn a_shift_above_a_cross_binary_creates_one_axis() {
    let wide = ExprBuilder::<Point>::new("pose", 8).flatten();
    let narrow = ExprBuilder::<Point>::new("pose", 8)
        .flatten()
        .select(&[0])
        .expect("select");
    let combined = wide.min(&narrow, BroadcastMode::Cross, true).expect("min");
    assert_eq!(combined.cardinality(), 16);

    for offsets in [&[-1i32][..], &[-1, -2][..], &[-1, -2, -3, -4][..]] {
        let shifted = combined
            .shift(offsets, BroadcastMode::Cross)
            .expect("shift");
        assert_eq!(
            shifted.cardinality(),
            16 * offsets.len(),
            "{} offsets over 16 features is {} features",
            offsets.len(),
            16 * offsets.len()
        );

        let kernel = shifted
            .finalize_shift(FillMode::Edge)
            .compile()
            .expect("a shift above a cross binary must compile");
        assert_eq!(kernel.num_features(), 16 * offsets.len());

        // k = flat_feature * |offsets| + offset, over the 16 features of the
        // binary. `narrow` is p0.x, the largest x at any row, so an even flat
        // feature 2n is `min(pn.x, p0.x) = p0.x` -- the row alone -- and an odd
        // one 2n+1 is `min(pn.y, p0.x) = pn.y`, which is negative.
        let want: Vec<f64> = (0..16usize)
            .flat_map(|feature| {
                offsets.iter().map(move |&offset| {
                    let row = SAMPLE as f64 + f64::from(offset);
                    if feature % 2 == 0 {
                        row * 100.0
                    } else {
                        -(row * 100.0 + (feature / 2) as f64)
                    }
                })
            })
            .collect();
        assert_eq!(
            values(&kernel, 8),
            want,
            "{} offsets over the binary",
            offsets.len()
        );
    }
}

/// The mask follows the features it was written against.
#[test]
fn an_absolute_mask_follows_its_features_across_offsets() {
    // Feature 1 of the flattened pair is p0.y, which is negative everywhere.
    let masked = ExprBuilder::<Point>::new("pose", 2)
        .flatten()
        .absolute(Some(&[1]), None)
        .expect("absolute");
    let shifted = masked
        .shift(&[-1, -2], BroadcastMode::Cross)
        .expect("shift");
    assert_eq!(shifted.cardinality(), 8);

    let kernel = shifted
        .finalize_shift(FillMode::Edge)
        .compile()
        .expect("compile");
    let got = values(&kernel, 2);

    // k = flat_feature * 2 + offset. Feature 1 is p0.y, so k = 2 and k = 3.
    assert!(
        got[2] > 0.0,
        "p0.y at the first offset must be absolute, got {}",
        got[2]
    );
    assert!(
        got[3] > 0.0,
        "p0.y at the second offset must be absolute, got {}",
        got[3]
    );
    // Feature 3 is p1.y, unmasked, so k = 6 and k = 7 stay negative.
    assert!(got[6] < 0.0, "p1.y must not be made absolute");
    assert!(got[7] < 0.0, "p1.y must not be made absolute");
}

/// An element-wise multi-offset shift over a one-wide derived expression is
/// the same broadcast the direct form gets.
#[test]
fn an_element_wise_shift_over_a_one_wide_derived_expression() {
    let p = ExprBuilder::<Point>::new("pose", 4);
    let one_wide = p
        .select(&[0])
        .expect("select")
        .to(&p.select(&[1]).expect("select"), false)
        .expect("to")
        .magnitude();
    assert_eq!(one_wide.cardinality(), 1);

    let shifted = one_wide
        .shift(&[-1, -2, -3], BroadcastMode::ElementWise)
        .expect("a one-wide expression broadcasts across three offsets");
    assert_eq!(shifted.cardinality(), 3);

    let kernel = shifted
        .finalize_shift(FillMode::Edge)
        .compile()
        .expect("an element-wise broadcast over a derived expression must compile");
    assert_eq!(kernel.num_features(), 3);
    // Consecutive points are one apart in x and one apart in y at every row, so
    // this distance is sqrt(2) whichever row an offset reads.
    assert_eq!(values(&kernel, 4), vec![f64::sqrt(2.0); 3]);

    // That distance is constant in time, so it cannot show that the three
    // offsets read three different rows. A one-wide derived expression that
    // does vary shows it.
    let varying = p
        .select(&[0])
        .expect("select")
        .flatten()
        .select(&[0])
        .expect("the x component");
    assert_eq!(varying.cardinality(), 1);

    let kernel = varying
        .shift(&[-1, -2, -3], BroadcastMode::ElementWise)
        .expect("a one-wide expression broadcasts across three offsets")
        .finalize_shift(FillMode::Edge)
        .compile()
        .expect("compile");
    let t = SAMPLE as f64;
    assert_eq!(
        values(&kernel, 4),
        vec![(t - 1.0) * 100.0, (t - 2.0) * 100.0, (t - 3.0) * 100.0],
        "each offset reads its own row"
    );
}

/// A selection under a flatten addresses the features it named.
#[test]
fn a_selection_below_a_flatten_survives_a_shift() {
    let x_components = ExprBuilder::<Point>::new("pose", 4)
        .flatten()
        .select(&[0, 2, 4, 6])
        .expect("the x components");
    let shifted = x_components
        .shift(&[-1, -2], BroadcastMode::Cross)
        .expect("shift");
    assert_eq!(shifted.cardinality(), 8);

    let kernel = shifted
        .finalize_shift(FillMode::Edge)
        .compile()
        .expect("compile");
    // Every selected feature is an x component, so every value is positive.
    for (k, v) in values(&kernel, 4).iter().enumerate() {
        assert!(*v > 0.0, "k={k} must be an x component, got {v}");
    }
}

/// A select over a flatten is a builder-accepted expression and must compile.
#[test]
fn a_select_that_is_not_a_load_chain_compiles() {
    let kernel = ExprBuilder::<Point>::new("pose", 1)
        .flatten()
        .select(&[0])
        .expect("select")
        .shift(&[-1, -2], BroadcastMode::Cross)
        .expect("shift")
        .finalize_shift(FillMode::Edge)
        .compile()
        .expect("a select over a flatten must compile");
    assert_eq!(kernel.num_features(), 2);

    let t = SAMPLE as f64;
    assert_eq!(
        values(&kernel, 1),
        vec![(t - 1.0) * 100.0, (t - 2.0) * 100.0]
    );
}

/// A cache under a shift computes shifted values, and does so under a name of
/// its own so two definitions cannot collide.
#[test]
fn a_shift_over_a_cache_materialises_the_shifted_series() {
    let cached = ExprBuilder::<Point>::new("pose", 2).flatten().cache("c");
    let kernel = cached
        .shift(&[-1, -2], BroadcastMode::Cross)
        .expect("shift")
        .finalize_shift(FillMode::Edge)
        .compile()
        .expect("compile");
    assert_eq!(kernel.num_features(), 8);

    let t = SAMPLE as f64;
    // k = flat_feature * 2 + offset; feature 0 is p0.x.
    let got = values(&kernel, 2);
    assert_eq!(got[0], (t - 1.0) * 100.0, "a cached read must be shifted");
    assert_eq!(got[1], (t - 2.0) * 100.0, "a cached read must be shifted");
}

/// A shift over a concatenation of two temporal expressions is unchanged: the
/// legs are laid end to end and each is widened by the offsets.
#[test]
fn a_shift_over_a_temporal_concatenation_keeps_its_block_order() {
    let a = ExprBuilder::<Point>::new("pose", 1).flatten();
    let b = ExprBuilder::<Point>::new("pose", 2).flatten();
    let joined = a.concatenate(&b);
    assert_eq!(joined.cardinality(), 6);

    let shifted = joined
        .shift(&[-1, -2], BroadcastMode::Cross)
        .expect("shift");
    assert_eq!(shifted.cardinality(), 12);

    let names = names_of(&shifted);
    assert!(
        names[0].starts_with("pose.0.x"),
        "the left block comes first, got {}",
        names[0]
    );
    assert!(
        names[4].starts_with("pose.0.x"),
        "the right block follows, got {}",
        names[4]
    );
}

/// A shift over a concatenation containing a static leg multiplies the whole
/// concatenation: 6 features and 2 offsets give 12.
#[test]
fn a_shift_over_a_concatenation_with_a_static_leg_multiplies_the_whole() {
    use postural_features::builder::StaticPoint;

    let temporal = ExprBuilder::<Point>::new("pose", 1).flatten();
    let fixed = StaticPoint::new("ref", 2).flatten();
    let joined = temporal.concatenate(&fixed);
    assert_eq!(joined.cardinality(), 6);

    let shifted = joined
        .shift(&[-1, -2], BroadcastMode::Cross)
        .expect("shift");
    assert_eq!(
        shifted.cardinality(),
        12,
        "the whole concatenation takes both lags"
    );

    let kernel = shifted
        .finalize_shift(FillMode::Edge)
        .compile()
        .expect("a shift over a mixed concatenation must compile");
    assert_eq!(kernel.num_features(), 12);

    let pose = encoded(1);
    let mut reference = Array2::<f64>::zeros((2, 2));
    reference[[0, 0]] = 1000.0;
    reference[[0, 1]] = 2000.0;
    reference[[1, 0]] = 3000.0;
    reference[[1, 1]] = 4000.0;
    let data = InputData::new()
        .add("pose", pose.view())
        .expect("add pose")
        .add_static("ref", reference.view())
        .expect("add ref");
    let out = kernel.compute(&data, None).expect("compute");
    let got: Vec<f64> = (0..kernel.num_features())
        .map(|k| out[[SAMPLE, k, 0]])
        .collect();

    let t = SAMPLE as f64;
    assert_eq!(
        got,
        vec![
            (t - 1.0) * 100.0,    // pose.0.x at the first lag
            (t - 2.0) * 100.0,    // pose.0.x at the second lag
            -((t - 1.0) * 100.0), // pose.0.y
            -((t - 2.0) * 100.0),
            1000.0, // ref.0.x, carried once per lag rather than once in total
            1000.0,
            2000.0, // ref.0.y
            2000.0,
            3000.0, // ref.1.x
            3000.0,
            4000.0, // ref.1.y
            4000.0,
        ],
        "the static leg is replicated across the offsets, not appended once"
    );
}

/// Whether lowering this expression builds an `OpNode::ShiftAxis` — the node a
/// `Shift` compiles to when its subtree is not something the compiler can fold
/// the offsets into. Read off the debug rendering so the walk does not have to
/// enumerate every `OpNode` variant's child fields.
fn lowers_through_a_shift_axis<G, S, D>(b: &ExprBuilder<G, S, D>) -> bool
where
    G: postural_features::types::GeometricType,
    S: postural_features::types::ShiftState,
    D: postural_features::types::Dimensionality,
{
    let node = b.node();
    let compiled = compile(node, &CompileContext::from_ast(node)).expect("compile");
    format!("{:?}", compiled.op_node).contains("ShiftAxis")
}

/// `gradient_*` is the crate's own producer of `Shift{derived}` — it shifts its
/// argument twice and divides by the offset difference, so an argument that is
/// itself derived is what reaches the offset-axis lowering. Its layout is
/// feature-slow, offset-fast.
#[test]
fn a_windows_function_over_a_derived_argument_keeps_its_layout() {
    use postural_features::common::{gradient_angle, speed};
    use postural_features::primitives::GradientMode;

    // A direction between two selected pairs, not an input source: the shifts
    // `gradient_angle` applies have no load to fold into.
    let p = ExprBuilder::<Point>::new("pose", 4);
    let direction = p
        .select(&[0, 1])
        .expect("select")
        .to(&p.select(&[2, 3]).expect("select"), false)
        .expect("to");
    assert_eq!(direction.cardinality(), 2);

    let g = gradient_angle(
        &direction,
        &[-3, -5],
        FillMode::Edge,
        BroadcastMode::Cross,
        GradientMode::Derivative,
        1,
    )
    .expect("gradient_angle");
    assert_eq!(g.cardinality(), 4);
    assert!(
        lowers_through_a_shift_axis(&g),
        "a shift over a derived direction must lower through an offset axis"
    );

    // k = direction feature * 2 + window: the pair of points is slow, the
    // window is fast.
    let names = names_of(&g);
    for (feature, points) in [(0usize, ["pose.0", "pose.2"]), (1, ["pose.1", "pose.3"])] {
        for (window_index, dt) in ["dt(2)", "dt(4)"].iter().enumerate() {
            let k = feature * 2 + window_index;
            for point in points {
                assert!(
                    names[k].contains(point),
                    "k={k} must read {point}, got {}",
                    names[k]
                );
            }
            assert!(
                names[k].contains(dt),
                "k={k} must span {dt}, got {}",
                names[k]
            );
        }
    }

    let kernel = g
        .compile()
        .expect("a windows function over a derived argument must compile");
    assert_eq!(kernel.num_features(), 4);

    // The same layout over a bare input source, which takes the other path:
    // there the shift folds into the load and no offset axis is built.
    let s = speed(
        &ExprBuilder::<Point>::new("pose", 2),
        &[-3, -5],
        FillMode::Edge,
        BroadcastMode::Cross,
    )
    .expect("speed");
    assert_eq!(s.cardinality(), 4);
    assert!(
        !lowers_through_a_shift_axis(&s),
        "a shift over an input source still folds into the load"
    );

    let names = names_of(&s);
    assert!(
        names[0].contains("pose.0") && names[0].contains("dt(2)"),
        "got {}",
        names[0]
    );
    assert!(
        names[1].contains("pose.0") && names[1].contains("dt(4)"),
        "got {}",
        names[1]
    );
    assert!(
        names[2].contains("pose.1") && names[2].contains("dt(2)"),
        "got {}",
        names[2]
    );

    s.compile().expect("a windows function must compile");
}

/// A cross-product displacement has a leaf of one point. Four element-wise offsets
/// match the four features of the expression, not that leaf.
#[test]
fn an_element_wise_shift_over_a_cross_product_with_a_narrow_leaf_compiles() {
    let pose = ExprBuilder::<Point>::new("pose", 4);
    let anchor = ExprBuilder::<Point>::new("pose", 4)
        .select(&[0])
        .expect("select the anchor");

    let distances = pose
        .to(&anchor, true)
        .expect("cross displacement")
        .magnitude();
    assert_eq!(distances.cardinality(), 4, "four points against one anchor");

    let shifted = distances
        .shift(&[-4, -3, -2, -1], BroadcastMode::ElementWise)
        .expect("four offsets against four features is the diagonal");
    assert_eq!(shifted.cardinality(), 4);

    let kernel = shifted
        .finalize_shift(FillMode::Edge)
        .compile()
        .expect("four features pair with four offsets");
    assert_eq!(kernel.num_features(), 4);
}
