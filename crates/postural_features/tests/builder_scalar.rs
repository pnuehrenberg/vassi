//! Integration tests for scalar operations in the builder API.

use postural_features::builder::{
    ExprBuilder, StaticPoint, concatenate, concatenate_shifted, concatenate_static,
};
use postural_features::concatenate;
use postural_features::logical::LogicalNode;
use postural_features::primitives::{BroadcastMode, FillMode, OpType};
use postural_features::types::{HasShift, Point, Scalar, Static, Temporal, Unshifted};

#[test]
fn test_scalar_constant() {
    let s = ExprBuilder::<Scalar>::constant(1.23);
    match s.node() {
        LogicalNode::Constant(v) => assert_eq!(*v, 1.23),
        _ => panic!("Expected Constant"),
    }
}

#[test]
fn test_scalar_add() {
    let a = ExprBuilder::<Scalar>::constant(2.0);
    let b = ExprBuilder::<Scalar>::constant(3.0);
    let sum: ExprBuilder<Scalar, Unshifted, Temporal> = a.add(&b).unwrap();
    match sum.node() {
        LogicalNode::BinaryOp { op, .. } => assert_eq!(op, &OpType::Add),
        _ => panic!("Expected BinaryOp"),
    }
}

#[test]
fn test_scalar_subtract() {
    let a = ExprBuilder::<Scalar>::constant(5.0);
    let b = ExprBuilder::<Scalar>::constant(3.0);
    let diff: ExprBuilder<Scalar, Unshifted, Temporal> = a.subtract(&b).unwrap();
    match diff.node() {
        LogicalNode::BinaryOp { op, .. } => assert_eq!(op, &OpType::Sub),
        _ => panic!("Expected BinaryOp"),
    }
}

#[test]
fn test_scalar_multiply() {
    let a = ExprBuilder::<Scalar>::constant(2.0);
    let b = ExprBuilder::<Scalar>::constant(3.0);
    let prod: ExprBuilder<Scalar, Unshifted, Temporal> = a.multiply(&b).unwrap();
    match prod.node() {
        LogicalNode::BinaryOp { op, .. } => assert_eq!(op, &OpType::Mul),
        _ => panic!("Expected BinaryOp"),
    }
}

#[test]
fn test_scalar_divide() {
    let a = ExprBuilder::<Scalar>::constant(6.0);
    let b = ExprBuilder::<Scalar>::constant(2.0);
    let quot: ExprBuilder<Scalar, Unshifted, Temporal> = a.divide(&b).unwrap();
    match quot.node() {
        LogicalNode::BinaryOp { op, .. } => assert_eq!(op, &OpType::Div),
        _ => panic!("Expected BinaryOp"),
    }
}

#[test]
fn test_scalar_add_constant() {
    let a = ExprBuilder::<Scalar>::constant(2.0);
    let sum = a.add(5.0).unwrap();
    match sum.node() {
        LogicalNode::BinaryOp { op, right, .. } => {
            assert_eq!(op, &OpType::Add);
            assert!(matches!(right.as_ref(), LogicalNode::Constant(v) if *v == 5.0));
        }
        _ => panic!("Expected BinaryOp"),
    }
}

#[test]
fn test_scalar_chain() {
    let a = ExprBuilder::<Scalar>::constant(10.0);
    let _result: ExprBuilder<Scalar, Unshifted, Temporal> = a
        .add(5.0)
        .unwrap()
        .multiply(2.0)
        .unwrap()
        .divide(3.0)
        .unwrap();
    // Verify chain compiles
}

#[test]
fn test_scalar_divide_dt() {
    let coords = ExprBuilder::<Point>::new("pose", 10);
    let current = coords.select(&[0, 1, 2]).unwrap();
    let previous: ExprBuilder<Point, HasShift, Temporal> =
        current.shift(&[-1], BroadcastMode::ElementWise).unwrap();
    let distance: ExprBuilder<Scalar, HasShift, Temporal> =
        current.to(&previous, false).unwrap().magnitude();

    // divide_dt is only available on HasShift scalars
    let speed: ExprBuilder<Scalar, HasShift, Temporal> = distance.divide_dt();
    match speed.node() {
        LogicalNode::BinaryOp { op, right, .. } => {
            assert_eq!(op, &OpType::Div);
            assert!(matches!(right.as_ref(), LogicalNode::TimeDelta { .. }));
        }
        _ => panic!("Expected BinaryOp with TimeDelta"),
    }
}

#[test]
fn test_scalar_shift_state_preserved() {
    let coords = ExprBuilder::<Point>::new("pose", 10);
    let current = coords.select(&[0, 1, 2]).unwrap();
    let previous: ExprBuilder<Point, HasShift, Temporal> =
        current.shift(&[-1], BroadcastMode::ElementWise).unwrap();

    // magnitude preserves HasShift
    let distance: ExprBuilder<Scalar, HasShift, Temporal> =
        current.to(&previous, false).unwrap().magnitude();

    // arithmetic operations preserve HasShift
    let scaled: ExprBuilder<Scalar, HasShift, Temporal> = distance.multiply(2.0).unwrap();
    let offset: ExprBuilder<Scalar, HasShift, Temporal> = scaled.add(1.0).unwrap();
    assert!(matches!(offset.node(), LogicalNode::BinaryOp { .. }));
}

#[test]
fn test_scalar_finalize_shift() {
    let coords = ExprBuilder::<Point>::new("pose", 10);
    let current = coords.select(&[0, 1, 2]).unwrap();
    let previous: ExprBuilder<Point, HasShift, Temporal> =
        current.shift(&[-1], BroadcastMode::ElementWise).unwrap();
    let distance: ExprBuilder<Scalar, HasShift, Temporal> =
        current.to(&previous, false).unwrap().magnitude();

    // finalize_shift transitions from HasShift to Unshifted
    let finalized: ExprBuilder<Scalar, Unshifted, Temporal> =
        distance.finalize_shift(FillMode::Constant(0.0));
    match finalized.node() {
        LogicalNode::FinalizeShift { fill, .. } => {
            assert_eq!(fill, &FillMode::Constant(0.0));
        }
        _ => panic!("Expected FinalizeShift"),
    }
}

// --- Reduction Tests ---

#[test]
fn test_binary_min_elementwise() {
    let p = ExprBuilder::<Point>::new("pose", 3);
    let target1 = ExprBuilder::<Point>::new("t1", 3);
    let target2 = ExprBuilder::<Point>::new("t2", 3);

    let d1 = p.to(&target1, false).unwrap().magnitude();
    let d2 = p.to(&target2, false).unwrap().magnitude();

    let result = d1.min(&d2, BroadcastMode::ElementWise, true).unwrap();
    assert_eq!(result.cardinality(), 3);
}

#[test]
fn test_binary_min_cross() {
    let d1 = ExprBuilder::<Scalar>::constant(1.0);
    let d2 = ExprBuilder::<Scalar>::constant(2.0);

    // Constants have cardinality 1, cross gives 1*1=1
    let result = d1.min(&d2, BroadcastMode::Cross, true).unwrap();
    assert_eq!(result.cardinality(), 1);
}

#[test]
fn test_binary_min_cardinality_mismatch() {
    let p1 = ExprBuilder::<Point>::new("p1", 3);
    let p2 = ExprBuilder::<Point>::new("p2", 5);
    let t = ExprBuilder::<Point>::new("t", 1);

    let d1 = p1.to(&t, true).unwrap().magnitude(); // cardinality 3
    let d2 = p2.to(&t, true).unwrap().magnitude(); // cardinality 5

    let result = d1.min(&d2, BroadcastMode::ElementWise, true);
    assert!(result.is_err());
}

#[test]
fn test_binary_max_basic() {
    let a = ExprBuilder::<Scalar>::constant(3.0);
    let b = ExprBuilder::<Scalar>::constant(7.0);

    let result = a.max(&b, BroadcastMode::ElementWise, true).unwrap();
    assert_eq!(result.cardinality(), 1);
}

#[test]
fn test_reduce_min_basic() {
    let p = ExprBuilder::<Point>::new("pose", 4);
    let t = ExprBuilder::<Point>::new("target", 1);
    let distances = p.to(&t, true).unwrap().magnitude();
    assert_eq!(distances.cardinality(), 4);

    let min = distances.reduce_min(true);
    assert_eq!(min.cardinality(), 1);
}

#[test]
fn test_reduce_min_cardinality_1() {
    let c = ExprBuilder::<Scalar>::constant(42.0);
    let min = c.reduce_min(true);
    assert_eq!(min.cardinality(), 1);
}

#[test]
fn test_reduce_max_basic() {
    let p = ExprBuilder::<Point>::new("pose", 4);
    let t = ExprBuilder::<Point>::new("target", 1);
    let distances = p.to(&t, true).unwrap().magnitude();

    let max = distances.reduce_max(true);
    assert_eq!(max.cardinality(), 1);
}

#[test]
fn test_reduce_sum_basic() {
    let p = ExprBuilder::<Point>::new("pose", 4);
    let t = ExprBuilder::<Point>::new("target", 1);
    let distances = p.to(&t, true).unwrap().magnitude();

    let sum = distances.reduce_sum();
    assert_eq!(sum.cardinality(), 1);
}

#[test]
fn test_reduce_mean_basic() {
    let p = ExprBuilder::<Point>::new("pose", 4);
    let t = ExprBuilder::<Point>::new("target", 1);
    let distances = p.to(&t, true).unwrap().magnitude();

    let mean = distances.reduce_mean();
    assert_eq!(mean.cardinality(), 1);
}

#[test]
fn test_reduce_preserves_shift_state() {
    // HasShift scalar should remain HasShift after reduction
    let p = ExprBuilder::<Point>::new("pose", 3);
    let shifted = p.shift(&[-1], BroadcastMode::ElementWise).unwrap();
    let velocity = shifted.to(&p, false).unwrap().magnitude();
    // velocity is HasShift, cardinality 3

    let max_velocity: ExprBuilder<Scalar, HasShift, Temporal> = velocity.reduce_max(true);
    // Should still be HasShift, cardinality 1
    assert_eq!(max_velocity.cardinality(), 1);
}

#[test]
fn test_reduce_preserves_dimensionality() {
    let sp = StaticPoint::new("ref", 3);
    let target = StaticPoint::new("origin", 1);
    let distances = sp.to(&target, true).unwrap().magnitude();

    let min: ExprBuilder<Scalar, Unshifted, Static> = distances.reduce_min(true);
    assert_eq!(min.cardinality(), 1);
}

#[test]
fn test_chained_reductions() {
    // Reduce, then do more operations
    let p = ExprBuilder::<Point>::new("pose", 4);
    let t = ExprBuilder::<Point>::new("target", 1);
    let distances = p.to(&t, true).unwrap().magnitude();

    let min = distances.reduce_min(true);
    let scaled = min.multiply(2.0).unwrap();

    assert_eq!(scaled.cardinality(), 1);
}

// --- Concatenation Tests ---

#[test]
fn test_concatenate_basic() {
    let s1 = ExprBuilder::<Scalar>::constant(1.0);
    let s2 = ExprBuilder::<Scalar>::constant(2.0);

    let result = s1.concatenate(&s2);
    assert_eq!(result.cardinality(), 2);
}

#[test]
fn test_concatenate_different_cardinalities() {
    let p1 = ExprBuilder::<Point>::new("p1", 3);
    let p2 = ExprBuilder::<Point>::new("p2", 2);
    let target = ExprBuilder::<Point>::new("target", 1);

    let d1 = p1.to(&target, true).unwrap().magnitude(); // cardinality 3
    let d2 = p2.to(&target, true).unwrap().magnitude(); // cardinality 2

    let result = d1.concatenate(&d2);
    assert_eq!(result.cardinality(), 5);
}

#[test]
fn test_concatenate_chained() {
    let s1 = ExprBuilder::<Scalar>::constant(1.0);
    let s2 = ExprBuilder::<Scalar>::constant(2.0);
    let s3 = ExprBuilder::<Scalar>::constant(3.0);

    let result = s1.concatenate(&s2).concatenate(&s3);
    assert_eq!(result.cardinality(), 3);
}

#[test]
fn test_concatenate_with_constant() {
    let p = ExprBuilder::<Point>::new("p", 3);
    let target = ExprBuilder::<Point>::new("target", 1);
    let distances = p.to(&target, true).unwrap().magnitude(); // cardinality 3

    let result = distances.concatenate(1.5); // concatenate with f64 constant
    assert_eq!(result.cardinality(), 4);
}

#[test]
fn test_concatenate_then_reduce() {
    let p = ExprBuilder::<Point>::new("p", 3);
    let target = ExprBuilder::<Point>::new("target", 1);
    let distances = p.to(&target, true).unwrap().magnitude(); // cardinality 3

    let combined = distances.concatenate(0.0); // cardinality 4
    let min = combined.reduce_min(true); // cardinality 1

    assert_eq!(min.cardinality(), 1);
}

#[test]
fn test_concatenate_function_basic() {
    let s1 = ExprBuilder::<Scalar>::constant(1.0);
    let s2 = ExprBuilder::<Scalar>::constant(2.0);
    let s3 = ExprBuilder::<Scalar>::constant(3.0);

    let result = concatenate([&s1, &s2, &s3]);
    assert_eq!(result.cardinality(), 3);
}

#[test]
fn test_concatenate_method_with_constant() {
    let p = ExprBuilder::<Point>::new("p", 3);
    let target = ExprBuilder::<Point>::new("target", 1);
    let distances = p.to(&target, true).unwrap().magnitude();

    // Unshifted scalars can concatenate with constants via method
    let result = distances.concatenate(1.5);
    assert_eq!(result.cardinality(), 4);
}

#[test]
fn test_concatenate_function_pure_constants() {
    // Concatenate function with homogeneous array of floats
    let result = concatenate([1.0, 2.0, 3.0]);
    assert_eq!(result.cardinality(), 3);
}

#[test]
fn test_concatenate_function_pure_expressions() {
    let p = ExprBuilder::<Point>::new("p", 3);
    let target = ExprBuilder::<Point>::new("target", 1);
    let d1 = p.to(&target, true).unwrap().magnitude();
    let d2 = p.to(&target, true).unwrap().magnitude();

    // Concatenate function with homogeneous array of expressions
    let result = concatenate([&d1, &d2]);
    assert_eq!(result.cardinality(), 6);
}

#[test]
fn test_concatenate_shifted_function() {
    let p = ExprBuilder::<Point>::new("pose", 3);
    let shifted = p.shift(&[-1], BroadcastMode::ElementWise).unwrap();
    let speed1 = shifted.to(&p, false).unwrap().magnitude();
    let speed2 = shifted.to(&p, false).unwrap().magnitude();

    // ConcatenateShifted for shifted scalars
    let combined = concatenate_shifted([&speed1, &speed2]);
    assert_eq!(combined.cardinality(), 6);
}

#[test]
fn test_concatenate_static_function() {
    let ref_pt = StaticPoint::new("ref", 2);
    let origin = StaticPoint::new("origin", 1);
    let d1 = ref_pt.to(&origin, true).unwrap().magnitude();
    let d2 = ref_pt.to(&origin, true).unwrap().magnitude();

    // ConcatenateStatic for static scalars (homogeneous array)
    let combined = concatenate_static([&d1, &d2]);
    assert_eq!(combined.cardinality(), 4);
}

#[test]
fn test_concatenate_static_pure_constants() {
    // ConcatenateStatic with pure floats
    let combined = concatenate_static([1.0, 2.0, 3.0]);
    assert_eq!(combined.cardinality(), 3);
}

#[test]
fn test_concatenate_temporal_with_static() {
    // Create a temporal scalar
    let temporal = ExprBuilder::<Scalar>::constant(1.0);

    // Create a static scalar via StaticPoint
    let sp = StaticPoint::new("ref", 1);
    let origin = StaticPoint::new("origin", 1);
    let static_s: ExprBuilder<Scalar, Unshifted, Static> =
        sp.to(&origin, false).unwrap().magnitude();

    // Unshifted temporal can concatenate with static
    let combined = temporal.concatenate(&static_s);
    // Result is temporal (Unshifted, Temporal) since we started with temporal
    assert_eq!(combined.cardinality(), 2);
}

#[test]
fn test_concatenate_preserves_shift_state() {
    let p = ExprBuilder::<Point>::new("pose", 3);
    let shifted = p.shift(&[-1], BroadcastMode::ElementWise).unwrap();
    let speed1: ExprBuilder<Scalar, HasShift, Temporal> =
        shifted.to(&p, false).unwrap().magnitude();
    let speed2: ExprBuilder<Scalar, HasShift, Temporal> =
        shifted.to(&p, false).unwrap().magnitude();

    // Concatenating two HasShift scalars should produce HasShift
    let combined: ExprBuilder<Scalar, HasShift, Temporal> = speed1.concatenate(&speed2);
    assert_eq!(combined.cardinality(), 6);
}

// --- Concatenate! Macro Tests ---

#[test]
fn test_concatenate_macro_basic() {
    let p = ExprBuilder::<Point>::new("p", 3);
    let target = ExprBuilder::<Point>::new("target", 1);
    let distances = p.to(&target, true).unwrap().magnitude();

    // Use macro to mix expression with constants
    let result = concatenate!(&distances, 1.0, 2.0);
    assert_eq!(result.cardinality(), 5); // 3 + 1 + 1
}

#[test]
fn test_concatenate_macro_all_constants() {
    // Macro with all constants
    let result = concatenate!(1.0, 2.0, 3.0);
    assert_eq!(result.cardinality(), 3);
}

#[test]
fn test_concatenate_macro_all_expressions() {
    let s1 = ExprBuilder::<Scalar>::constant(1.0);
    let s2 = ExprBuilder::<Scalar>::constant(2.0);
    let s3 = ExprBuilder::<Scalar>::constant(3.0);

    // Macro with all expressions
    let result = concatenate!(&s1, &s2, &s3);
    assert_eq!(result.cardinality(), 3);
}

#[test]
fn test_concatenate_macro_single_item() {
    let s = ExprBuilder::<Scalar>::constant(1.0);

    // Macro with single item should return the item itself
    let result = concatenate!(&s);
    assert_eq!(result.cardinality(), 1);
}

#[test]
fn test_concatenate_macro_trailing_comma() {
    // Macro with trailing comma
    let result = concatenate!(1.0, 2.0, 3.0,);
    assert_eq!(result.cardinality(), 3);
}

#[test]
fn test_concatenate_macro_mixed_types() {
    let p = ExprBuilder::<Point>::new("p", 2);
    let target = ExprBuilder::<Point>::new("target", 1);
    let d1 = p.to(&target, true).unwrap().magnitude(); // cardinality 2
    let s1 = ExprBuilder::<Scalar>::constant(5.0); // cardinality 1

    // Mix different expression types and constants
    let result = concatenate!(&d1, &s1, 10.0, 20.0);
    assert_eq!(result.cardinality(), 5); // 2 + 1 + 1 + 1
}

#[test]
fn test_concatenate_macro_with_shifted() {
    let p = ExprBuilder::<Point>::new("pose", 3);
    let shifted = p.shift(&[-1], BroadcastMode::ElementWise).unwrap();
    let speed1 = shifted.to(&p, false).unwrap().magnitude(); // HasShift
    let speed2 = shifted.to(&p, false).unwrap().magnitude(); // HasShift

    // Macro works with shifted expressions too
    let result = concatenate!(&speed1, &speed2);
    assert_eq!(result.cardinality(), 6);
}
