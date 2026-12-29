//! Integration tests for feature name derivation.
//!
//! Tests the public API: ExprBuilder::names() and Kernel::names().

use postural_features::builder::cached_scalar;
use postural_features::common::{alignment, angle, angular_change, gradient_diff};
use postural_features::prelude::*;
use postural_features::primitives::{FillMode, GradientMode};

// =========================================================================
// A normalized vector keeps its endpoint pair
// =========================================================================

/// Dividing a vector by its own length rescales it and reads from nothing
/// else, so the pair survives into the name of whatever consumes it. This is
/// the form the Python and config surfaces publish as a segment's
/// `direction()`.
#[test]
fn test_names_of_a_normalized_vector_keep_its_endpoint_pair() {
    let p = ExprBuilder::<Point>::new("pose", 4);
    let first = p
        .select(&[0])
        .unwrap()
        .to(&p.select(&[1]).unwrap(), false)
        .unwrap();
    let second = p
        .select(&[2])
        .unwrap()
        .to(&p.select(&[3]).unwrap(), false)
        .unwrap();
    let unit_first = first.divide(&first.magnitude()).unwrap();
    let unit_second = second.divide(&second.magnitude()).unwrap();

    assert_eq!(
        angle(&unit_first, &unit_second, false)
            .unwrap()
            .names(Some(0), 4, 4)
            .unwrap(),
        vec!["angle(<pose.0, pose.1>, <pose.2, pose.3>)"]
    );
    assert_eq!(
        alignment(&unit_first, &unit_second, false)
            .unwrap()
            .names(Some(0), 4, 4)
            .unwrap(),
        vec!["alignment(<pose.0, pose.1>, <pose.2, pose.3>)"]
    );
    assert_eq!(
        angular_change(
            &unit_first,
            &[-3],
            FillMode::Edge,
            BroadcastMode::ElementWise
        )
        .unwrap()
        .names(Some(0), 4, 4)
        .unwrap(),
        vec!["angular_change(<pose.0.t(-1), pose.1.t(-1)>, <pose.0.t(+1), pose.1.t(+1)>)"]
    );
}

// =========================================================================
// ExprBuilder::names() — basic operations
// =========================================================================

#[test]
fn test_expr_names_input_source() {
    let p = ExprBuilder::<Point>::new("pose", 3);
    assert_eq!(
        p.names(Some(0), 4, 4).unwrap(),
        vec!["pose.0", "pose.1", "pose.2"]
    );
    assert_eq!(
        p.names(None, 4, 4).unwrap(),
        vec!["pose.0", "pose.1", "pose.2"]
    );
}

#[test]
fn test_expr_names_with_layout() {
    let layout = Layout::new()
        .entry("nose")
        .unwrap()
        .entry("left_eye")
        .unwrap()
        .entry("right_eye")
        .unwrap();
    let p = ExprBuilder::<Point>::new("pose", &layout);
    assert_eq!(
        p.names(Some(0), 4, 4).unwrap(),
        vec!["pose.nose", "pose.left_eye", "pose.right_eye"]
    );
}

#[test]
fn test_expr_names_displacement() {
    let p = ExprBuilder::<Point>::new("pose", 3);
    let a = p.select(&[0]).unwrap();
    let b = p.select(&[1]).unwrap();
    let disp = a.to(&b, false).unwrap();
    assert_eq!(
        disp.names(Some(0), 4, 4).unwrap(),
        vec!["displacement(pose.0, pose.1)"]
    );
}

#[test]
fn test_expr_names_magnitude() {
    let p = ExprBuilder::<Point>::new("pose", 2);
    let a = p.select(&[0]).unwrap();
    let b = p.select(&[1]).unwrap();
    let dist = a.to(&b, false).unwrap().magnitude();
    assert_eq!(
        dist.names(Some(0), 4, 4).unwrap(),
        vec!["magnitude(displacement(pose.0, pose.1))"]
    );
}

#[test]
fn test_expr_names_cross_product() {
    let p = ExprBuilder::<Point>::new("pose", 3);
    let a = p.select(&[0, 1]).unwrap();
    let b = p.select(&[2]).unwrap();
    let disp = a.to(&b, true).unwrap();
    assert_eq!(
        disp.names(Some(0), 4, 4).unwrap(),
        vec![
            "displacement(pose.0, pose.2)",
            "displacement(pose.1, pose.2)",
        ]
    );
}

#[test]
fn test_expr_names_shift() {
    let p = ExprBuilder::<Point>::new("pose", 2);
    let shifted = p.shift(&[-1], BroadcastMode::ElementWise).unwrap();
    assert_eq!(
        shifted.names(Some(0), 4, 4).unwrap(),
        vec!["pose.0.t(-1)", "pose.1.t(-1)"]
    );
}

#[test]
fn test_expr_names_concatenate() {
    let p = ExprBuilder::<Point>::new("pose", 2);
    let q = ExprBuilder::<Point>::new("ref", 1);
    let d1 = p
        .select(&[0])
        .unwrap()
        .to(&p.select(&[1]).unwrap(), false)
        .unwrap()
        .magnitude();
    let d2 = q
        .select(&[0])
        .unwrap()
        .to(&p.select(&[0]).unwrap(), false)
        .unwrap()
        .magnitude();
    let concat = d1.concatenate(&d2);
    assert_eq!(
        concat.names(Some(0), 4, 4).unwrap(),
        vec![
            "magnitude(displacement(pose.0, pose.1))",
            "magnitude(displacement(ref.0, pose.0))",
        ]
    );
}

// =========================================================================
// ExprBuilder::define() + names()
// =========================================================================

#[test]
fn test_define_basic() {
    let p = ExprBuilder::<Point>::new("pose", 3);
    let a = p.select(&[0]).unwrap();
    let b = p.select(&[1]).unwrap();
    let dist = a.to(&b, false).unwrap().magnitude();
    let named = dist.define("hip_knee_dist");

    // Short names: use auto-generated alias
    assert_eq!(
        named.names(Some(0), 4, 4).unwrap(),
        vec!["hip_knee_dist(<pose.0, pose.1>)"]
    );
    // Expanded: recurse through Named
    assert_eq!(
        named.names(None, 4, 4).unwrap(),
        vec!["magnitude(displacement(pose.0, pose.1))"]
    );
}

#[test]
fn test_define_multi_feature() {
    let p = ExprBuilder::<Point>::new("pose", 4);
    let from = p.select(&[0, 1]).unwrap();
    let to = p.select(&[2, 3]).unwrap();
    let distances = from.to(&to, false).unwrap().magnitude();

    let named = distances.define("dist");

    assert_eq!(
        named.names(Some(0), 4, 4).unwrap(),
        vec!["dist(<pose.0, pose.2>)", "dist(<pose.1, pose.3>)",]
    );
    assert_eq!(
        named.names(None, 4, 4).unwrap(),
        vec![
            "magnitude(displacement(pose.0, pose.2))",
            "magnitude(displacement(pose.1, pose.3))",
        ]
    );
}

#[test]
fn test_define_preserves_type() {
    let p = ExprBuilder::<Point>::new("pose", 3);
    let from = p.select(&[0]).unwrap();
    let to = p.select(&[1]).unwrap();
    let dist = from.to(&to, false).unwrap().magnitude();

    // define returns same geometric type
    let named = dist.define("my_dist");
    assert_eq!(named.cardinality(), 1);

    // Can compile
    let kernel = named.compile().unwrap();
    assert_eq!(kernel.num_features(), 1);
    assert_eq!(kernel.dimensionality(), 1);
}

#[test]
fn test_define_in_concatenation() {
    let p = ExprBuilder::<Point>::new("pose", 3);
    let d1 = p
        .select(&[0])
        .unwrap()
        .to(&p.select(&[1]).unwrap(), false)
        .unwrap()
        .magnitude();
    let d2 = p
        .select(&[1])
        .unwrap()
        .to(&p.select(&[2]).unwrap(), false)
        .unwrap()
        .magnitude();

    let a1 = d1.define("dist_01");
    let a2 = d2.define("dist_12");
    let concat = a1.concatenate(&a2);

    assert_eq!(
        concat.names(Some(0), 4, 4).unwrap(),
        vec!["dist_01(<pose.0, pose.1>)", "dist_12(<pose.1, pose.2>)",]
    );
    assert_eq!(
        concat.names(None, 4, 4).unwrap(),
        vec![
            "magnitude(displacement(pose.0, pose.1))",
            "magnitude(displacement(pose.1, pose.2))",
        ]
    );
}

#[test]
fn test_define_further_ops() {
    // Operations on top of defined expressions
    let p = ExprBuilder::<Point>::new("pose", 3);
    let distances = p
        .select(&[0, 1])
        .unwrap()
        .to(&p.select(&[2]).unwrap(), true)
        .unwrap()
        .magnitude();

    let named = distances.define("d");

    // reduce_min on named
    let min = named.reduce_min(true);
    // The reduce should wrap the named children
    let min_names = min.names(Some(0), 4, 4).unwrap();
    assert_eq!(min_names.len(), 1);
    assert!(min_names[0].starts_with("min("));
    assert_eq!(
        min.names(None, 4, 4).unwrap(),
        vec![
            "min(magnitude(displacement(pose.0, pose.2)), magnitude(displacement(pose.1, pose.2)))",
        ]
    );
}

// =========================================================================
// Parentheses around nested arithmetic
// =========================================================================

/// The name of an expression with one feature.
fn name_of<G: GeometricType, S: ShiftState>(
    expr: &ExprBuilder<G, S>,
    depth: Option<usize>,
) -> String {
    let names = expr.names(depth, 4, 4).unwrap();
    assert_eq!(names.len(), 1);
    names[0].clone()
}

#[test]
fn test_an_operand_that_binds_less_tightly_gets_parentheses() {
    let [a, b, c] = ["a", "b", "c"].map(|name| ExprBuilder::<Scalar>::new(name, 1));
    let sum = a.add(&b).unwrap();
    let difference = a.subtract(&b).unwrap();
    let product = a.multiply(&b).unwrap();
    let quotient = a.divide(&b).unwrap();

    for (expr, expected) in [
        (sum.multiply(&c), "(a.0 + b.0) * c.0"),
        (difference.divide(&c), "(a.0 - b.0) / c.0"),
        (c.multiply(&sum), "c.0 * (a.0 + b.0)"),
        (c.divide(&difference), "c.0 / (a.0 - b.0)"),
        // The right side of a subtraction and of a division.
        (c.subtract(&sum), "c.0 - (a.0 + b.0)"),
        (c.subtract(&difference), "c.0 - (a.0 - b.0)"),
        (c.divide(&product), "c.0 / (a.0 * b.0)"),
        (c.divide(&quotient), "c.0 / (a.0 / b.0)"),
    ] {
        assert_eq!(name_of(&expr.unwrap(), Some(0)), expected);
    }
}

#[test]
fn test_an_operand_without_need_gets_no_parentheses() {
    let [a, b, c] = ["a", "b", "c"].map(|name| ExprBuilder::<Scalar>::new(name, 1));
    let sum = a.add(&b).unwrap();
    let difference = a.subtract(&b).unwrap();
    let product = a.multiply(&b).unwrap();
    let quotient = a.divide(&b).unwrap();

    for (expr, expected) in [
        (sum.add(&c), "a.0 + b.0 + c.0"),
        (sum.subtract(&c), "a.0 + b.0 - c.0"),
        (c.add(&sum), "c.0 + a.0 + b.0"),
        (c.add(&difference), "c.0 + a.0 - b.0"),
        (product.divide(&c), "a.0 * b.0 / c.0"),
        (c.multiply(&quotient), "c.0 * a.0 / b.0"),
        (product.add(&c), "a.0 * b.0 + c.0"),
        (c.subtract(&quotient), "c.0 - a.0 / b.0"),
        (a.multiply(-1.0), "a.0 * -1"),
        (a.subtract(-0.5), "a.0 - -0.5"),
    ] {
        assert_eq!(name_of(&expr.unwrap(), Some(0)), expected);
    }
}

#[test]
fn test_a_shift_and_a_component_refer_to_the_whole_arithmetic() {
    let [a, b] = ["a", "b"].map(|name| ExprBuilder::<Scalar>::new(name, 1));
    let shifted = a
        .add(&b)
        .unwrap()
        .shift(&[-2], BroadcastMode::ElementWise)
        .unwrap();
    assert_eq!(name_of(&shifted, Some(0)), "(a.0 + b.0).t(-2)");
    assert_eq!(
        name_of(&shifted.multiply(3.0).unwrap(), Some(0)),
        "(a.0 + b.0).t(-2) * 3"
    );

    let doubled = ExprBuilder::<Vector>::new("v", 1).multiply(2.0).unwrap();
    assert_eq!(
        doubled.flatten().names(Some(0), 4, 4).unwrap(),
        ["(v.0 * 2).dx", "(v.0 * 2).dy"]
    );
}

#[test]
fn test_parentheses_follow_the_operations_that_the_depth_shows() {
    let [a, b] = ["a", "b"].map(|name| ExprBuilder::<Scalar>::new(name, 1));
    let total = a.add(&b).unwrap().define("total");
    let scaled = total.multiply(3.0).unwrap();
    assert_eq!(name_of(&scaled, Some(0)), "total(a.0, b.0) * 3");
    assert_eq!(name_of(&scaled, Some(1)), "(a.0 + b.0) * 3");
    assert_eq!(name_of(&scaled, None), "(a.0 + b.0) * 3");
    assert_eq!(
        scaled.names(Some(0), 1, 4).unwrap(),
        ["total(2 inputs) * 3"]
    );
    assert_eq!(scaled.names(Some(0), 0, 4).unwrap(), ["total * 3"]);

    let labeled = scaled.define("scaled");
    assert_eq!(name_of(&labeled, Some(0)), "scaled(a.0, b.0)");
    assert_eq!(name_of(&labeled, Some(1)), "total(a.0, b.0) * 3");
}

#[test]
fn test_operations_without_a_name_keep_the_parentheses_of_their_operand() {
    let [a, b] = ["a", "b"].map(|name| ExprBuilder::<Scalar>::new(name, 1));
    let sum = a.add(&b).unwrap();
    for hidden in [
        sum.absolute(None, None).unwrap(),
        sum.fill_non_finite(0.0).unwrap(),
        sum.cache("sum"),
        sum.concatenate(&a).select(&[0]).unwrap(),
    ] {
        assert_eq!(
            name_of(&hidden.divide(2.0).unwrap(), Some(0)),
            "(a.0 + b.0) / 2"
        );
    }

    let read = cached_scalar("sum", 1).multiply(2.0).unwrap();
    assert_eq!(
        sum.cache("sum")
            .concatenate(&read)
            .names(Some(0), 4, 4)
            .unwrap(),
        ["a.0 + b.0", "(a.0 + b.0) * 2"]
    );
}

#[test]
fn test_arithmetic_with_reductions_shows_the_whole_divisor() {
    let [gap, left, right] =
        ["gap", "left", "right"].map(|name| ExprBuilder::<Scalar>::new(name, 6));
    let scale = left
        .reduce_max(true)
        .add(&right.reduce_max(true))
        .unwrap()
        .multiply(0.5)
        .unwrap()
        .add(0.01)
        .unwrap();
    let relative = gap.reduce_min(true).divide(&scale).unwrap();
    assert_eq!(
        relative.names(Some(0), 4, 2).unwrap(),
        ["min(gap.0, +5 more) / ((max(left.0, +5 more) + max(right.0, +5 more)) * 0.5 + 0.01)"]
    );
    assert_eq!(
        relative.names(Some(0), 4, 0).unwrap(),
        ["min / ((max + max) * 0.5 + 0.01)"]
    );
    assert_eq!(
        relative
            .reduce_max(true)
            .define("largest")
            .names(Some(0), 4, 1)
            .unwrap(),
        ["largest(min(6 inputs) / ((max(6 inputs) + max(6 inputs)) * 0.5 + 0.01))"]
    );
}

// =========================================================================
// Kernel::names()
// =========================================================================

#[test]
fn test_kernel_names_basic() {
    let p = ExprBuilder::<Point>::new("pose", 3);
    let from = p.select(&[0, 1]).unwrap();
    let to = p.select(&[2]).unwrap();
    let dist = from.to(&to, true).unwrap().magnitude();

    let kernel = dist.compile().unwrap();

    assert_eq!(
        kernel.names(Some(0), 4, 4).unwrap(),
        vec![
            "magnitude(displacement(pose.0, pose.2))",
            "magnitude(displacement(pose.1, pose.2))",
        ]
    );
    // Without Named nodes, depth=0 and depth=None should be the same
    assert_eq!(
        kernel.names(Some(0), 4, 4).unwrap(),
        kernel.names(None, 4, 4).unwrap()
    );
}

#[test]
fn test_kernel_names_with_define() {
    let p = ExprBuilder::<Point>::new("pose", 3);
    let from = p.select(&[0]).unwrap();
    let to = p.select(&[1]).unwrap();
    let dist = from.to(&to, false).unwrap().magnitude();
    let named = dist.define("hip_knee");

    let kernel = named.compile().unwrap();

    assert_eq!(
        kernel.names(Some(0), 4, 4).unwrap(),
        vec!["hip_knee(<pose.0, pose.1>)"]
    );
    assert_eq!(
        kernel.names(None, 4, 4).unwrap(),
        vec!["magnitude(displacement(pose.0, pose.1))"]
    );
}

#[test]
fn test_kernel_names_concatenated_defined() {
    let p = ExprBuilder::<Point>::new("pose", 4);
    let d1 = p
        .select(&[0])
        .unwrap()
        .to(&p.select(&[1]).unwrap(), false)
        .unwrap()
        .magnitude()
        .define("dist_01");
    let d2 = p
        .select(&[2])
        .unwrap()
        .to(&p.select(&[3]).unwrap(), false)
        .unwrap()
        .magnitude()
        .define("dist_23");

    let concat = d1.concatenate(&d2);
    let kernel = concat.compile().unwrap();

    assert_eq!(
        kernel.names(Some(0), 4, 4).unwrap(),
        vec!["dist_01(<pose.0, pose.1>)", "dist_23(<pose.2, pose.3>)",]
    );
    assert_eq!(
        kernel.names(None, 4, 4).unwrap(),
        vec![
            "magnitude(displacement(pose.0, pose.1))",
            "magnitude(displacement(pose.2, pose.3))",
        ]
    );
}

#[test]
fn test_kernel_names_count_matches_features() {
    let p = ExprBuilder::<Point>::new("pose", 5);
    let from = p.select(&[0, 1, 2]).unwrap();
    let to = p.select(&[3, 4]).unwrap();
    let dist = from.to(&to, true).unwrap().magnitude(); // 3 x 2 = 6

    let kernel = dist.compile().unwrap();
    assert_eq!(kernel.num_features(), 6);
    assert_eq!(kernel.names(Some(0), 4, 4).unwrap().len(), 6);
    assert_eq!(kernel.names(None, 4, 4).unwrap().len(), 6);
}

// =========================================================================
// StaticKernel::names()
// =========================================================================

#[test]
fn test_static_kernel_names() {
    let p = StaticPoint::new("ref", 3);
    let from = p.select(&[0]).unwrap();
    let to = p.select(&[1]).unwrap();
    let dist = from.to(&to, false).unwrap().magnitude();

    let kernel = dist.compile().unwrap();

    assert_eq!(
        kernel.names(Some(0), 4, 4).unwrap(),
        vec!["magnitude(displacement(ref.0, ref.1))"]
    );
    assert_eq!(
        kernel.names(Some(0), 4, 4).unwrap(),
        kernel.names(None, 4, 4).unwrap()
    );
}

#[test]
fn test_static_kernel_names_defined() {
    let p = StaticPoint::new("ref", 3);
    let from = p.select(&[0]).unwrap();
    let to = p.select(&[1]).unwrap();
    let dist = from.to(&to, false).unwrap().magnitude();
    let named = dist.define("ref_dist");

    let kernel = named.compile().unwrap();

    assert_eq!(
        kernel.names(Some(0), 4, 4).unwrap(),
        vec!["ref_dist(<ref.0, ref.1>)"]
    );
    assert_eq!(
        kernel.names(None, 4, 4).unwrap(),
        vec!["magnitude(displacement(ref.0, ref.1))"]
    );
}

// =========================================================================
// Kernel correctness: defined expressions compute correctly
// =========================================================================

#[test]
fn test_defined_does_not_affect_computation() {
    use approx::assert_relative_eq;
    use ndarray::array;

    let data = array![[[0.0, 0.0], [3.0, 4.0]], [[1.0, 1.0], [4.0, 5.0]],];
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    let p = ExprBuilder::<Point>::new("pose", 2);
    let from = p.select(&[0]).unwrap();
    let to = p.select(&[1]).unwrap();
    let dist = from.to(&to, false).unwrap().magnitude();

    // Compile without define
    let kernel_plain = dist.compile().unwrap();
    let result_plain = kernel_plain.compute(&inputs, None).unwrap();

    // Compile with define
    let named = dist.define("my_dist");
    let kernel_named = named.compile().unwrap();
    let result_named = kernel_named.compute(&inputs, None).unwrap();

    // Results must be identical
    assert_eq!(result_plain.shape(), result_named.shape());
    for t in 0..2 {
        assert_relative_eq!(
            result_plain[[t, 0, 0]],
            result_named[[t, 0, 0]],
            epsilon = 1e-10
        );
    }

    // t=0: distance from (0,0) to (3,4) = 5.0
    assert_relative_eq!(result_named[[0, 0, 0]], 5.0, epsilon = 1e-10);
}

// =========================================================================
// Time tokens on an argument: one per operation, in the order applied
// =========================================================================

/// A one-entry layout, so every name below carries a single argument and the
/// token chain is the only thing that varies.
fn actor() -> ExprBuilder<Point> {
    let layout = Layout::new().entry("centroid").unwrap();
    ExprBuilder::<Point>::new("actor", &layout)
}

/// Speeds over two windows, the source of every multi-window case below.
fn speeds() -> ExprBuilder<Scalar> {
    speed(&actor(), &[-3, -9], FillMode::Edge, BroadcastMode::Cross)
        .unwrap()
        .define("speed")
}

#[test]
fn test_a_window_divided_by_dt_reads_as_one_signed_span() {
    let forward = speed(&actor(), &[-3], FillMode::Edge, BroadcastMode::Cross)
        .unwrap()
        .define("speed");
    let reversed = speed(&actor(), &[3], FillMode::Edge, BroadcastMode::Cross)
        .unwrap()
        .define("speed");

    assert_eq!(
        forward.names(Some(0), 4, 4).unwrap(),
        vec!["speed(actor.centroid.dt(2))"]
    );
    assert_eq!(
        reversed.names(Some(0), 4, 4).unwrap(),
        vec!["speed(actor.centroid.dt(-2))"]
    );
    assert_eq!(
        forward.names(Some(4), 4, 4).unwrap(),
        vec!["magnitude(displacement(actor.centroid.t(-1), actor.centroid.t(+1)) / dt(2))"]
    );
}

#[test]
fn test_a_printed_divisor_carries_the_span_sign_the_argument_carries() {
    let reversed = speed(&actor(), &[3], FillMode::Edge, BroadcastMode::Cross)
        .unwrap()
        .define("speed");

    assert_eq!(
        reversed.names(Some(0), 4, 4).unwrap(),
        vec!["speed(actor.centroid.dt(-2))"]
    );
    assert_eq!(
        reversed.names(Some(4), 4, 4).unwrap(),
        vec!["magnitude(displacement(actor.centroid.t(+1), actor.centroid.t(-1)) / dt(-2))"]
    );
}

#[test]
fn test_each_speed_window_keeps_its_own_span() {
    assert_eq!(
        speeds().names(Some(0), 4, 4).unwrap(),
        vec!["speed(actor.centroid.dt(2))", "speed(actor.centroid.dt(8))",]
    );
}

#[test]
fn test_a_gradient_of_a_speed_appends_its_own_span() {
    let accel = gradient_diff(
        &speeds(),
        &[-3],
        FillMode::Edge,
        BroadcastMode::Cross,
        GradientMode::Derivative,
        1,
    )
    .unwrap()
    .define("accel");

    let names = accel.names(Some(0), 4, 4).unwrap();
    assert_eq!(
        names,
        vec![
            "accel(actor.centroid.dt(2).dt(2))",
            "accel(actor.centroid.dt(8).dt(2))",
        ]
    );
    assert_ne!(names[0], names[1]);

    assert_eq!(
        accel.names(Some(1), 4, 4).unwrap(),
        vec![
            "gradient(actor.centroid.dt(2).dt(2))",
            "gradient(actor.centroid.dt(8).dt(2))",
        ]
    );
    assert_eq!(
        accel.names(Some(2), 4, 4).unwrap()[0],
        "(speed(actor.centroid.dt(2)).t(+1) - speed(actor.centroid.dt(2)).t(-1)) / dt(2)"
    );
}

#[test]
fn test_a_reversed_window_negates_the_span_it_appends() {
    let forward_then_back = gradient_diff(
        &speed(&actor(), &[3], FillMode::Edge, BroadcastMode::Cross)
            .unwrap()
            .define("speed"),
        &[-3],
        FillMode::Edge,
        BroadcastMode::Cross,
        GradientMode::Derivative,
        1,
    )
    .unwrap()
    .define("accel");
    let back_then_forward = gradient_diff(
        &speed(&actor(), &[-3], FillMode::Edge, BroadcastMode::Cross)
            .unwrap()
            .define("speed"),
        &[3],
        FillMode::Edge,
        BroadcastMode::Cross,
        GradientMode::Derivative,
        1,
    )
    .unwrap()
    .define("accel");

    assert_eq!(
        forward_then_back.names(Some(0), 4, 4).unwrap(),
        vec!["accel(actor.centroid.dt(-2).dt(2))"]
    );
    assert_eq!(
        back_then_forward.names(Some(0), 4, 4).unwrap(),
        vec!["accel(actor.centroid.dt(2).dt(-2))"]
    );
}

#[test]
fn test_a_second_order_gradient_appends_one_span_per_order() {
    let jerk = gradient_diff(
        &speeds(),
        &[-5],
        FillMode::Edge,
        BroadcastMode::Cross,
        GradientMode::Derivative,
        2,
    )
    .unwrap()
    .define("jerk");

    let names = jerk.names(Some(0), 4, 4).unwrap();
    assert_eq!(
        names,
        vec![
            "jerk(actor.centroid.dt(2).dt(4).dt(4))",
            "jerk(actor.centroid.dt(8).dt(4).dt(4))",
        ]
    );
    assert_ne!(names[0], names[1]);
}

#[test]
fn test_a_shift_of_a_defined_expression_appends_a_shift_token() {
    let lagged = speeds()
        .shift(&[-2], BroadcastMode::Cross)
        .unwrap()
        .finalize_shift(FillMode::Edge)
        .define("lagged");

    let names = lagged.names(Some(0), 4, 4).unwrap();
    assert_eq!(
        names,
        vec![
            "lagged(actor.centroid.dt(2).t(-2))",
            "lagged(actor.centroid.dt(8).t(-2))",
        ]
    );
    assert_ne!(names[0], names[1]);

    let accel = gradient_diff(
        &lagged,
        &[-3],
        FillMode::Edge,
        BroadcastMode::Cross,
        GradientMode::Derivative,
        1,
    )
    .unwrap()
    .define("accel");
    assert_eq!(
        accel.names(Some(0), 4, 4).unwrap(),
        vec![
            "accel(actor.centroid.dt(2).t(-2).dt(2))",
            "accel(actor.centroid.dt(8).t(-2).dt(2))",
        ]
    );
}

#[test]
fn test_a_shift_of_a_source_reads_as_a_shift_not_a_span() {
    let previous = actor()
        .shift(&[-2], BroadcastMode::Cross)
        .unwrap()
        .finalize_shift(FillMode::Edge)
        .define("prev");
    assert_eq!(
        previous.names(Some(0), 4, 4).unwrap(),
        vec!["prev(actor.centroid.t(-2))"]
    );
}

#[test]
fn test_two_shifts_differenced_without_a_divide_stay_two_operands() {
    let before = actor()
        .shift(&[-1], BroadcastMode::Cross)
        .unwrap()
        .finalize_shift(FillMode::Edge);
    let after = actor()
        .shift(&[1], BroadcastMode::Cross)
        .unwrap()
        .finalize_shift(FillMode::Edge);
    let displaced = before.to(&after, false).unwrap().define("displacement");

    assert_eq!(
        displaced.names(Some(0), 4, 4).unwrap(),
        vec!["displacement(actor.centroid.t(-1), actor.centroid.t(+1))"]
    );
}

/// The previous and the next sample of one speed, shifted the way a gradient
/// shifts a point: one shift node each.
fn neighbouring_speeds() -> (
    ExprBuilder<Scalar, HasShift, Temporal>,
    ExprBuilder<Scalar, HasShift, Temporal>,
) {
    let base = speed(&actor(), &[-3], FillMode::Edge, BroadcastMode::Cross).unwrap();
    let earlier = base.shift(&[-1], BroadcastMode::Cross).unwrap();
    let later = base.shift(&[1], BroadcastMode::Cross).unwrap();
    (earlier, later)
}

/// The difference between the next and the previous sample of a speed, with
/// the later sample on the left. Dividing it by the time delta is the
/// gradient of that speed.
fn later_minus_earlier() -> ExprBuilder<Scalar, HasShift, Temporal> {
    let (earlier, later) = neighbouring_speeds();
    later.subtract(&earlier).unwrap()
}

/// The same difference with the operands swapped, which runs to the earlier
/// sample and divides by a negative span.
fn earlier_minus_later() -> ExprBuilder<Scalar, HasShift, Temporal> {
    let (earlier, later) = neighbouring_speeds();
    earlier.subtract(&later).unwrap()
}

/// The names of a difference divided by its time delta, asserted to be the
/// names the compiled kernel carries.
fn rate_names(difference: &ExprBuilder<Scalar, HasShift, Temporal>) -> Vec<String> {
    let rate = difference
        .divide_dt()
        .finalize_shift(FillMode::Edge)
        .define("rate");
    let names = rate.names(Some(0), 4, 4).unwrap();
    assert_eq!(rate.compile().unwrap().names(Some(0), 4, 4).unwrap(), names);
    names
}

#[test]
fn test_a_swapped_difference_divides_by_the_span_it_runs_across() {
    assert_eq!(
        rate_names(&later_minus_earlier()),
        vec!["rate(actor.centroid.dt(2).dt(2))"]
    );
    assert_eq!(
        rate_names(&earlier_minus_later()),
        vec!["rate(actor.centroid.dt(2).dt(-2))"]
    );
}

#[test]
fn test_a_gather_before_the_divide_keeps_the_span_sign() {
    let difference = later_minus_earlier();

    assert_eq!(
        rate_names(&difference.select(&[0]).unwrap()),
        vec!["rate(actor.centroid.dt(2).dt(2))"]
    );
}

#[test]
fn test_a_concatenation_before_the_divide_resolves_each_leg_on_its_own() {
    let both = later_minus_earlier().concatenate(&earlier_minus_later());

    assert_eq!(
        rate_names(&both),
        vec![
            "rate(actor.centroid.dt(2).dt(2))",
            "rate(actor.centroid.dt(2).dt(-2))",
        ]
    );
}

#[test]
fn test_a_gather_over_a_concatenation_follows_each_leg() {
    let both = later_minus_earlier().concatenate(&earlier_minus_later());

    assert_eq!(
        rate_names(&both.select(&[1, 0]).unwrap()),
        vec![
            "rate(actor.centroid.dt(2).dt(-2))",
            "rate(actor.centroid.dt(2).dt(2))",
        ]
    );
    assert_eq!(
        rate_names(&both.select(&[0, 0]).unwrap()),
        vec![
            "rate(actor.centroid.dt(2).dt(2))",
            "rate(actor.centroid.dt(2).dt(2))",
        ]
    );
    assert_eq!(
        rate_names(&both.select(&[1]).unwrap()),
        vec!["rate(actor.centroid.dt(2).dt(-2))"]
    );
}

/// The numerator of a speed: the displacement from the previous sample of a
/// point to the next one, which names the sample it runs from first.
fn earlier_to_later() -> ExprBuilder<Scalar, HasShift, Temporal> {
    let earlier = actor().shift(&[-1], BroadcastMode::Cross).unwrap();
    let later = actor().shift(&[1], BroadcastMode::Cross).unwrap();
    earlier.to(&later, false).unwrap().magnitude()
}

#[test]
fn test_a_concatenation_reads_each_legs_own_operand_order() {
    let mixed = earlier_to_later().concatenate(&later_minus_earlier());

    assert_eq!(
        rate_names(&mixed),
        vec![
            "rate(actor.centroid.dt(2))",
            "rate(actor.centroid.dt(2).dt(2))",
        ]
    );
    assert_eq!(
        rate_names(&mixed.select(&[1, 0]).unwrap()),
        vec![
            "rate(actor.centroid.dt(2).dt(2))",
            "rate(actor.centroid.dt(2))",
        ]
    );
}
