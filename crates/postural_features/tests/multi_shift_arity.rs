//! What a multi-offset shift does with the source read it is folded into. The
//! cross cases must compose with the offset axis already there. They pin shapes
//! only; value-level evidence that the composition reads the right offsets lives
//! in `tests/stacked_shift_composition.rs`.

use postural_features::builder::ExprBuilder;
use postural_features::config::{ConfigKernel, load_config_str};
use postural_features::input::InputData;
use postural_features::primitives::{BroadcastMode, FillMode};
use postural_features::types::Point;

/// Shift, finalize, reduce, then shift again.
///
/// A sliding min over a windowed path sum -- "the quietest contiguous stretch
/// anywhere in the window". The second shift composes with the axis the first
/// one created rather than collapsing it.
#[test]
fn a_sliding_window_over_a_shifted_reduction_compiles() {
    let src = r#"from vassi.postural_features.expressions.temporal import Point
pose = Point("pose", 4)
prev = pose.shift([-1], cross=False)
step = prev.to(pose, cross=False).finalize_shift(fill="edge").magnitude().sum()
path_w5 = step.shift([-4, -3, -2, -1, 0], cross=True).finalize_shift(fill="edge").sum()
path_w5.shift([-4, -2, 0, 2, 4], cross=True).finalize_shift(fill="edge").min().compile()
"#;

    let config_kernel =
        load_config_str(src, "<test>").expect("the sliding-window shape must compile");
    let ConfigKernel::Temporal(kernel) = config_kernel else {
        panic!("expected a temporal kernel");
    };
    assert_eq!(
        kernel.num_features(),
        1,
        "the outer min reduces the sliding axis to a single feature"
    );

    let mut pose = ndarray::Array3::<f64>::zeros((40, 4, 2));
    for t in 0..40 {
        for n in 0..4 {
            // A moving pose, so the sliding minimum has something to choose between.
            pose[[t, n, 0]] = (t as f64) * (1.0 + n as f64) * 0.5;
            pose[[t, n, 1]] = ((t * n) % 7) as f64;
        }
    }
    let data = InputData::new().add("pose", pose.view()).expect("add pose");
    let out = kernel.compute(&data, None).expect("compute");

    let values: Vec<f64> = (0..40).map(|t| out[[t, 0, 0]]).collect();
    assert!(
        values.iter().all(|v| v.is_finite()),
        "no NaN may survive finalize_shift(fill=edge): {values:?}"
    );
    assert!(
        values.iter().any(|v| *v != values[0]),
        "a sliding minimum over a moving pose must vary over time: {values:?}"
    );
}

/// The anchor side of a cross-product displacement is a single point, but the
/// magnitude above it is four features wide, so four element-wise offsets pair
/// with it one for one. The offsets annotate the expression they were written
/// on, not the narrow leaf.
#[test]
fn an_element_wise_shift_over_a_cross_anchor_pairs_each_feature_with_one_offset() {
    let pose = ExprBuilder::<Point>::new("pose", 4);
    let anchor = ExprBuilder::<Point>::new("pose", 4)
        .select(&[0])
        .expect("select");

    let kernel = pose
        .to(&anchor, true)
        .expect("to")
        .magnitude()
        .shift(&[-4, -3, -2, -1], BroadcastMode::ElementWise)
        .expect("shift")
        .finalize_shift(FillMode::Edge)
        .compile()
        .expect("four features pair with four offsets");
    assert_eq!(kernel.num_features(), 4);

    // x at (t, n) is (t + 1) * n and y is 0, so the distance from point n to
    // point 0 at time t is (t + 1) * n -- which varies with the offset, so the
    // values below pin which offset each feature read.
    let mut pose_data = ndarray::Array3::<f64>::zeros((40, 4, 2));
    for t in 0..40 {
        for n in 0..4 {
            pose_data[[t, n, 0]] = ((t + 1) * n) as f64;
        }
    }
    let data = InputData::new()
        .add("pose", pose_data.view())
        .expect("add pose");
    let out = kernel.compute(&data, None).expect("compute");
    let got: Vec<f64> = (0..4).map(|k| out[[39, k, 0]]).collect();

    // Feature k is read at offset -4 + k, so at t = 39 it is (40 - 4 + k) * k.
    let want: Vec<f64> = (0..4).map(|k| ((40 - 4 + k) * k) as f64).collect();
    assert_eq!(got, want, "feature k must be read at offset -4 + k");
}

#[test]
fn an_element_wise_shift_of_one_selected_point_reads_it_at_every_offset() {
    let point = ExprBuilder::<Point>::new("pose", 4)
        .select(&[2])
        .expect("select");
    let pose = ndarray::Array3::from_shape_fn((6, 4, 2), |(t, n, d)| (100 * t + 10 * n + d) as f64);
    let data = InputData::new().add("pose", pose.view()).expect("add pose");
    let computed = |mode| {
        point
            .shift(&[-1, -2, -3], mode)
            .expect("shift")
            .compile()
            .expect("one point pairs with every offset")
            .compute(&data, Some(&[5]))
            .expect("compute")
    };

    let element_wise = computed(BroadcastMode::ElementWise);
    assert_eq!(
        element_wise,
        ndarray::array![[[420.0, 421.0], [320.0, 321.0], [220.0, 221.0]]]
    );
    assert_eq!(element_wise, computed(BroadcastMode::Cross));
}

/// Two stacked cross shifts compose into an outer product over both axes.
#[test]
fn a_cross_shift_stacked_on_another_cross_shift_composes() {
    let kernel = ExprBuilder::<Point>::new("pose", 4)
        .shift(&[-1, -2], BroadcastMode::Cross)
        .expect("shift")
        .shift(&[-10, -20], BroadcastMode::Cross)
        .expect("shift")
        .finalize_shift(FillMode::Edge)
        .compile()
        .expect("stacked cross shifts must compose");

    assert_eq!(
        kernel.num_features(),
        16,
        "4 points x 2 inner offsets x 2 outer offsets"
    );
}

#[test]
fn a_select_narrows_a_shift_over_several_offsets() {
    let narrowed = ExprBuilder::<Point>::new("pose", 4)
        .select(&[0])
        .expect("select")
        .shift(&[-1, -2, -3], BroadcastMode::ElementWise)
        .expect("shift")
        .select(&[0])
        .expect("select")
        .finalize_shift(FillMode::Edge)
        .compile()
        .expect("an element-wise shift narrowed to one feature must compile");
    assert_eq!(narrowed.num_features(), 1);

    // The first two of 16 features: 4 points x 2 inner x 2 outer offsets.
    let stacked = ExprBuilder::<Point>::new("pose", 4)
        .shift(&[-1, -2], BroadcastMode::Cross)
        .expect("shift")
        .shift(&[-10, -20], BroadcastMode::Cross)
        .expect("shift")
        .select(&[0, 1])
        .expect("select")
        .finalize_shift(FillMode::Edge)
        .compile()
        .expect("stacked cross shifts narrowed to two features must compile");
    assert_eq!(stacked.num_features(), 2);

    let crossed = ExprBuilder::<Point>::new("pose", 4)
        .select(&[0])
        .expect("select")
        .shift(&[-1, -2, -3], BroadcastMode::Cross)
        .expect("shift")
        .finalize_shift(FillMode::Edge)
        .compile()
        .expect("a cross shift over one feature must compile");
    assert_eq!(crossed.num_features(), 3);
}
