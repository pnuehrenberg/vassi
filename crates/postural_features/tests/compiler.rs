//! Integration tests for the compiler (LogicalNode → OpNode transformation).

use std::sync::Arc;

use postural_features::kernel::{CompileContext, CompileError, compile};
use postural_features::logical::{LogicalNode, LogicalNodeExt, ReduceOp};
use postural_features::physical::OpNode;
use postural_features::primitives::{BroadcastMode, FillMode, OpType};

fn ctx() -> CompileContext {
    CompileContext::new()
}

// Helper to create Arc-wrapped input node
fn input(name: &str, cardinality: usize) -> Arc<LogicalNode> {
    Arc::new(LogicalNode::input(name, cardinality, 2, None).unwrap())
}

// Helper to create Arc-wrapped constant node
fn constant(value: f64) -> Arc<LogicalNode> {
    Arc::new(LogicalNode::constant(value))
}

#[test]
fn test_compile_input_source() {
    let node = LogicalNode::input("pose", 10, 2, None).unwrap();
    let result = compile(&node, &ctx()).unwrap();

    assert_eq!(result.cardinality, 10);
    assert_eq!(result.dimensionality, 2);
}

#[test]
fn test_compile_constant() {
    let node = LogicalNode::constant(1.23);
    let result = compile(&node, &ctx()).unwrap();

    assert_eq!(result.cardinality, 1);
    assert_eq!(result.dimensionality, 1);
}

#[test]
fn test_compile_select() {
    let node = input("pose", 10).select(vec![1, 3, 5]).unwrap();
    let result = compile(&node, &ctx()).unwrap();

    assert_eq!(result.cardinality, 3);
    assert_eq!(result.dimensionality, 2);
}

#[test]
fn test_compile_empty_select_error() {
    let node = input("pose", 10).select(vec![]).unwrap();
    let result = compile(&node, &ctx());

    assert!(matches!(result, Err(CompileError::EmptySelection)));
}

#[test]
fn test_compile_shift() {
    let node = input("pose", 10)
        .select(vec![0, 1, 2])
        .unwrap()
        .shift(vec![-5], BroadcastMode::ElementWise)
        .unwrap();
    let result = compile(&node, &ctx()).unwrap();

    assert_eq!(result.cardinality, 3);
    assert_eq!(result.dimensionality, 2);

    // An unresolved shift. The load takes the offset, and the mask over it
    // leaves NaN in the rows it cannot compute.
    match result.op_node {
        OpNode::RowMask { parent, fill } => {
            assert!(fill.is_none());
            match *parent {
                OpNode::Load { shifts, .. } => assert_eq!(shifts, vec![-5]),
                other => panic!("Expected a Load under the mask, got {other:?}"),
            }
        }
        other => panic!("Expected a RowMask node, got {other:?}"),
    }
}

#[test]
fn test_compile_displacement_elementwise() {
    let pose = input("pose", 10);
    let from = pose.clone().select(vec![0, 1, 2]).unwrap();
    let to = pose.select(vec![3, 4, 5]).unwrap();
    let node = from.displacement(to, BroadcastMode::ElementWise).unwrap();

    let result = compile(&node, &ctx()).unwrap();

    assert_eq!(result.cardinality, 3);
    assert_eq!(result.dimensionality, 2);
}

#[test]
fn test_compile_displacement_cross() {
    let pose = input("pose", 10);
    let from = pose.clone().select(vec![0, 1, 2]).unwrap();
    let to = pose.select(vec![3, 4, 5]).unwrap();
    let node = from.displacement(to, BroadcastMode::Cross).unwrap();

    let result = compile(&node, &ctx()).unwrap();

    assert_eq!(result.cardinality, 9); // 3 x 3
    assert_eq!(result.dimensionality, 2);
}

#[test]
fn test_displacement_cardinality_mismatch_at_construction() {
    // The number of features is checked when the node is made.
    let pose = input("pose", 10);
    let from = pose.clone().select(vec![0, 1]).unwrap();
    let to = pose.select(vec![3, 4, 5]).unwrap();
    let result = from.displacement(to, BroadcastMode::ElementWise);

    assert!(result.is_err());
    assert!(result.unwrap_err().contains("cannot be paired one by one"));
}

#[test]
fn test_compile_magnitude() {
    let pose = input("pose", 10);
    let p0 = pose.clone().select(vec![0]).unwrap();
    let p1 = pose.select(vec![1]).unwrap();
    let node = p0
        .displacement(p1, BroadcastMode::ElementWise)
        .unwrap()
        .magnitude();

    let result = compile(&node, &ctx()).unwrap();

    assert_eq!(result.cardinality, 1);
    assert_eq!(result.dimensionality, 1); // Scalar
}

#[test]
fn test_compile_angle() {
    let pose = input("pose", 10);
    let p0 = pose.clone().select(vec![0]).unwrap();
    let p1 = pose.clone().select(vec![1]).unwrap();
    let p2 = pose.select(vec![2]).unwrap();
    let v1 = p0
        .displacement(p1.clone(), BroadcastMode::ElementWise)
        .unwrap();
    let v2 = p1.displacement(p2, BroadcastMode::ElementWise).unwrap();
    let node = v1.angle(v2, BroadcastMode::ElementWise).unwrap();

    let result = compile(&node, &ctx()).unwrap();

    assert_eq!(result.cardinality, 1);
    assert_eq!(result.dimensionality, 1); // Scalar angle
}

#[test]
fn test_compile_alignment() {
    let pose = input("pose", 10);
    let p0 = pose.clone().select(vec![0]).unwrap();
    let p1 = pose.clone().select(vec![1]).unwrap();
    let p2 = pose.select(vec![2]).unwrap();
    let v1 = p0
        .displacement(p1.clone(), BroadcastMode::ElementWise)
        .unwrap();
    let v2 = p1.displacement(p2, BroadcastMode::ElementWise).unwrap();
    let node = v1.alignment(v2, BroadcastMode::ElementWise).unwrap();

    let result = compile(&node, &ctx()).unwrap();

    assert_eq!(result.cardinality, 1);
    assert_eq!(result.dimensionality, 1); // Scalar (cosine similarity)
}

#[test]
fn test_compile_project() {
    let pose = input("pose", 10);
    let p0 = pose.clone().select(vec![0]).unwrap();
    let p1 = pose.clone().select(vec![1]).unwrap();
    let p2 = pose.select(vec![2]).unwrap();
    let target = p0
        .displacement(p1.clone(), BroadcastMode::ElementWise)
        .unwrap();
    let onto = p1.displacement(p2, BroadcastMode::ElementWise).unwrap();
    let node = target.project(onto, BroadcastMode::ElementWise).unwrap();

    let result = compile(&node, &ctx()).unwrap();

    assert_eq!(result.cardinality, 1);
    assert_eq!(result.dimensionality, 2); // Vector
}

#[test]
fn test_compile_binary_scalar() {
    let node = constant(2.0)
        .binary_op(OpType::Mul, constant(3.0), BroadcastMode::ElementWise)
        .unwrap();

    let result = compile(&node, &ctx()).unwrap();

    assert_eq!(result.cardinality, 1);
    assert_eq!(result.dimensionality, 1);
}

#[test]
fn test_compile_vector_divide_scalar() {
    let pose = input("pose", 10);
    let from = pose.clone().select(vec![0, 1, 2]).unwrap();
    let to = pose.select(vec![3, 4, 5]).unwrap();
    let vec_node = from.displacement(to, BroadcastMode::ElementWise).unwrap();
    let node = vec_node
        .binary_op(OpType::Div, constant(5.0), BroadcastMode::ElementWise)
        .unwrap();

    let result = compile(&node, &ctx()).unwrap();

    assert_eq!(result.cardinality, 3);
    assert_eq!(result.dimensionality, 2); // Still vector
}

#[test]
fn test_compile_complex_velocity() {
    // velocity = magnitude(current - previous) / dt
    let pose = input("pose", 10);
    let current = pose.clone().select(vec![0, 1, 2]).unwrap();
    let previous = pose
        .select(vec![0, 1, 2])
        .unwrap()
        .shift(vec![-1], BroadcastMode::ElementWise)
        .unwrap();
    let displacement = current
        .displacement(previous, BroadcastMode::ElementWise)
        .unwrap();
    let magnitude = displacement.magnitude();
    let node = magnitude
        .binary_op(
            OpType::Div,
            constant(1.0 / 30.0),
            BroadcastMode::ElementWise,
        )
        .unwrap();

    let result = compile(&node, &ctx()).unwrap();

    assert_eq!(result.cardinality, 3);
    assert_eq!(result.dimensionality, 1); // Scalar velocity
}

#[test]
fn test_compile_multi_shift_cross() {
    let node = input("pose", 10)
        .select(vec![0, 1, 2])
        .unwrap()
        .shift(vec![-1, -2, -3], BroadcastMode::Cross)
        .unwrap();

    let result = compile(&node, &ctx()).unwrap();

    // 3 points x 3 shifts = 9 features
    assert_eq!(result.cardinality, 9);
    assert_eq!(result.dimensionality, 2);

    // Nothing finalizes the shift, so the root is the mask that leaves NaN in
    // the rows it cannot compute.
    match result.op_node {
        OpNode::RowMask { parent, fill } => {
            assert!(fill.is_none());
            match *parent {
                OpNode::Load { shifts, .. } => assert_eq!(shifts, vec![-1, -2, -3]),
                other => panic!("Expected a Load under the mask, got {other:?}"),
            }
        }
        other => panic!("Expected a RowMask node, got {other:?}"),
    }
}

#[test]
fn test_compile_multi_shift_elementwise() {
    let node = input("pose", 10)
        .select(vec![0, 1, 2])
        .unwrap()
        .shift(vec![-1, -2, -3], BroadcastMode::ElementWise)
        .unwrap();

    let result = compile(&node, &ctx()).unwrap();

    // ElementWise: cardinality matches parent
    assert_eq!(result.cardinality, 3);
    assert_eq!(result.dimensionality, 2);
}

#[test]
fn test_shift_elementwise_mismatch_at_construction() {
    // 3 points but only 2 shifts - should error at construction time
    let result = input("pose", 10)
        .select(vec![0, 1, 2])
        .unwrap()
        .shift(vec![-1, -2], BroadcastMode::ElementWise);

    assert!(result.is_err());
    assert!(result.unwrap_err().contains("cannot be paired one by one"));
}

#[test]
fn test_compile_time_delta_single_shift() {
    let pose = input("pose", 10);
    let current = pose.clone().select(vec![0, 1, 2]).unwrap();
    let previous = pose
        .select(vec![0, 1, 2])
        .unwrap()
        .shift(vec![-5], BroadcastMode::ElementWise)
        .unwrap();
    let displacement = current
        .displacement(previous, BroadcastMode::ElementWise)
        .unwrap();
    let node = displacement.time_delta();

    let result = compile(&node, &ctx()).unwrap();

    assert_eq!(result.cardinality, 3);
    assert_eq!(result.dimensionality, 1); // Scalar

    match result.op_node {
        OpNode::ShiftValue { shifts, .. } => {
            assert_eq!(shifts, vec![-5]);
        }
        _ => panic!("Expected ShiftValue node"),
    }
}

#[test]
fn test_compile_time_delta_multi_shift() {
    let points = input("pose", 10).select(vec![0, 1, 2]).unwrap();
    let shifted = points
        .clone()
        .shift(vec![-1, -2, -3], BroadcastMode::Cross)
        .unwrap();
    let displacement = points.displacement(shifted, BroadcastMode::Cross).unwrap();
    let node = displacement.time_delta();

    let result = compile(&node, &ctx()).unwrap();

    // 3 points x (3 points x 3 shifts) = 27 features from Cross x Cross
    // But the cardinality matches the parent's cardinality
    assert_eq!(result.dimensionality, 1); // Scalar

    match result.op_node {
        OpNode::ShiftValue { shifts, mapper } => {
            // The offset is the fast axis of the cross.
            let spans: Vec<i32> = (0..27).map(|k| shifts[mapper.resolve(k).1]).collect();
            assert_eq!(spans, [-1, -2, -3].repeat(9));
        }
        _ => panic!("Expected ShiftValue node"),
    }
}

#[test]
fn test_compile_time_delta_no_shift_error() {
    let pose = input("pose", 10);
    let p0 = pose.clone().select(vec![0]).unwrap();
    let p1 = pose.select(vec![1]).unwrap();
    let displacement = p0.displacement(p1, BroadcastMode::ElementWise).unwrap();
    let node = displacement.time_delta();

    let result = compile(&node, &ctx());
    assert!(matches!(result, Err(CompileError::NoShiftInAncestry)));
}

#[test]
fn test_compile_divide_dt() {
    // velocity = displacement / time_delta
    let pose = input("pose", 10);
    let current = pose.clone().select(vec![0, 1, 2]).unwrap();
    let previous = pose
        .select(vec![0, 1, 2])
        .unwrap()
        .shift(vec![-1], BroadcastMode::ElementWise)
        .unwrap();
    let displacement = current
        .displacement(previous, BroadcastMode::ElementWise)
        .unwrap();
    let time_delta = displacement.clone().time_delta();
    let node = displacement
        .binary_op(OpType::Div, time_delta, BroadcastMode::ElementWise)
        .unwrap();

    let result = compile(&node, &ctx()).unwrap();

    assert_eq!(result.cardinality, 3);
    assert_eq!(result.dimensionality, 2); // Vector velocity
}

#[test]
fn test_compile_finalize_shift() {
    let node = input("pose", 10)
        .select(vec![0, 1, 2])
        .unwrap()
        .shift(vec![-1], BroadcastMode::ElementWise)
        .unwrap()
        .finalize_shift(FillMode::Edge);

    let result = compile(&node, &ctx()).unwrap();

    assert_eq!(result.cardinality, 3);
    assert_eq!(result.dimensionality, 2);

    // The fill resolves the rows of the finalized expression, so it sits in a
    // mask over the load. The load itself takes no fill.
    match result.op_node {
        OpNode::RowMask { parent, fill } => {
            assert_eq!(fill, Some(FillMode::Edge));
            assert!(
                matches!(*parent, OpNode::Load { .. }),
                "Expected a Load under the mask",
            );
        }
        other => panic!("Expected a RowMask node, got {other:?}"),
    }
}

#[test]
fn test_compile_finalize_shift_constant() {
    let pose = input("pose", 10);
    let current = pose.clone().select(vec![0, 1, 2]).unwrap();
    let previous = pose
        .select(vec![0, 1, 2])
        .unwrap()
        .shift(vec![-1], BroadcastMode::ElementWise)
        .unwrap();
    let displacement = current
        .displacement(previous, BroadcastMode::ElementWise)
        .unwrap();
    let node = displacement.finalize_shift(FillMode::Constant(0.0));

    let result = compile(&node, &ctx()).unwrap();

    assert_eq!(result.cardinality, 3);
    assert_eq!(result.dimensionality, 2);
}

#[test]
fn test_compile_zero_time_delta_error() {
    // shift([0]) should error as it would cause division by zero
    let pose = input("pose", 10);
    let current = pose.clone().select(vec![0, 1, 2]).unwrap();
    let same = pose
        .select(vec![0, 1, 2])
        .unwrap()
        .shift(vec![0], BroadcastMode::ElementWise)
        .unwrap();
    let displacement = current
        .displacement(same, BroadcastMode::ElementWise)
        .unwrap();
    let node = displacement.time_delta();

    let result = compile(&node, &ctx());
    assert!(matches!(result, Err(CompileError::ZeroTimeDelta)));
}

#[test]
fn test_compile_both_shifted_time_delta() {
    // Both branches shifted with different values: the step from -1 to -3
    let points = input("pose", 10).select(vec![0, 1, 2]).unwrap();
    let prev_1 = points
        .clone()
        .shift(vec![-1], BroadcastMode::ElementWise)
        .unwrap();
    let prev_3 = points
        .clone()
        .shift(vec![-3], BroadcastMode::ElementWise)
        .unwrap();
    let displacement = prev_1
        .displacement(prev_3, BroadcastMode::ElementWise)
        .unwrap();
    let node = displacement.time_delta();

    let result = compile(&node, &ctx()).unwrap();

    assert_eq!(result.cardinality, 3);
    assert_eq!(result.dimensionality, 1);

    match result.op_node {
        OpNode::ShiftValue { shifts, .. } => {
            assert_eq!(shifts, vec![-2]);
        }
        _ => panic!("Expected ShiftValue node"),
    }
}

#[test]
fn test_compile_both_shifted_same_value_error() {
    // Both branches shifted with the same value: dt = 0 -> error
    let points = input("pose", 10).select(vec![0, 1, 2]).unwrap();
    let prev_1a = points
        .clone()
        .shift(vec![-1], BroadcastMode::ElementWise)
        .unwrap();
    let prev_1b = points
        .clone()
        .shift(vec![-1], BroadcastMode::ElementWise)
        .unwrap();
    let displacement = prev_1a
        .displacement(prev_1b, BroadcastMode::ElementWise)
        .unwrap();
    let node = displacement.time_delta();

    let result = compile(&node, &ctx());
    assert!(matches!(result, Err(CompileError::ZeroTimeDelta)));
}

// ========================================================================
// Unary Reduce Tests
// ========================================================================

#[test]
fn test_compile_reduce_min_cardinality_1() {
    // Trivial case: cardinality 1 should return unchanged (no tree needed)
    let node = constant(42.0).reduce(ReduceOp::Min { exclude_nan: true });

    let result = compile(&node, &ctx()).unwrap();
    assert_eq!(result.cardinality, 1);
    assert_eq!(result.dimensionality, 1);
}

#[test]
fn test_compile_reduce_min_cardinality_2() {
    // Simple case: 2 features -> single min operation
    let pose = input("pose", 10);
    let from = pose.clone().select(vec![0, 1]).unwrap();
    let to = pose.select(vec![2]).unwrap();
    let distances = from
        .displacement(to, BroadcastMode::Cross)
        .unwrap()
        .magnitude();
    assert_eq!(distances.cardinality(), 2);

    let node = distances.reduce(ReduceOp::Min { exclude_nan: true });

    let result = compile(&node, &ctx()).unwrap();
    assert_eq!(result.cardinality, 1);
    assert_eq!(result.dimensionality, 1);
}

#[test]
fn test_compile_reduce_min_cardinality_4() {
    // Cardinality 4: should produce balanced tree min(min(d0,d1), min(d2,d3))
    let pose = input("pose", 10);
    let from = pose.clone().select(vec![0, 1, 2, 3]).unwrap();
    let to = pose.select(vec![4]).unwrap();
    let distances = from
        .displacement(to, BroadcastMode::Cross)
        .unwrap()
        .magnitude();
    assert_eq!(distances.cardinality(), 4);

    let node = distances.reduce(ReduceOp::Min { exclude_nan: true });

    let result = compile(&node, &ctx()).unwrap();
    assert_eq!(result.cardinality, 1);
    assert_eq!(result.dimensionality, 1);

    // Verify tree structure: should be BinaryReduce at root
    match result.op_node {
        OpNode::BinaryReduce { op, .. } => {
            assert_eq!(op, ReduceOp::Min { exclude_nan: true });
        }
        _ => panic!("Expected BinaryReduce at root"),
    }
}

#[test]
fn test_compile_reduce_min_cardinality_5() {
    // Odd cardinality: 5 features
    let pose = input("pose", 10);
    let from = pose.clone().select(vec![0, 1, 2, 3, 4]).unwrap();
    let to = pose.select(vec![5]).unwrap();
    let distances = from
        .displacement(to, BroadcastMode::Cross)
        .unwrap()
        .magnitude();
    assert_eq!(distances.cardinality(), 5);

    let node = distances.reduce(ReduceOp::Min { exclude_nan: true });

    let result = compile(&node, &ctx()).unwrap();
    assert_eq!(result.cardinality, 1);
    assert_eq!(result.dimensionality, 1);
}

#[test]
fn test_compile_reduce_max_basic() {
    let pose = input("pose", 10);
    let from = pose.clone().select(vec![0, 1, 2]).unwrap();
    let to = pose.select(vec![3]).unwrap();
    let distances = from
        .displacement(to, BroadcastMode::Cross)
        .unwrap()
        .magnitude();

    let node = distances.reduce(ReduceOp::Max { exclude_nan: true });

    let result = compile(&node, &ctx()).unwrap();
    assert_eq!(result.cardinality, 1);
    assert_eq!(result.dimensionality, 1);

    match result.op_node {
        OpNode::BinaryReduce { op, .. } => {
            assert_eq!(op, ReduceOp::Max { exclude_nan: true });
        }
        _ => panic!("Expected BinaryReduce at root"),
    }
}

#[test]
fn test_compile_reduce_sum_basic() {
    let pose = input("pose", 10);
    let from = pose.clone().select(vec![0, 1, 2]).unwrap();
    let to = pose.select(vec![3]).unwrap();
    let distances = from
        .displacement(to, BroadcastMode::Cross)
        .unwrap()
        .magnitude();

    let node = distances.reduce(ReduceOp::Sum);

    let result = compile(&node, &ctx()).unwrap();
    assert_eq!(result.cardinality, 1);
    assert_eq!(result.dimensionality, 1);

    // Sum uses BinaryScalar with Add, not BinaryReduce
    match result.op_node {
        OpNode::BinaryScalar { op, .. } => {
            assert_eq!(op, OpType::Add);
        }
        _ => panic!("Expected BinaryScalar at root for Sum reduction"),
    }
}

#[test]
fn test_compile_reduce_large_cardinality() {
    // Test with cardinality 16 to verify tree depth
    let pose = input("pose", 20);
    let from = pose.clone().select((0..16).collect()).unwrap();
    let to = pose.select(vec![16]).unwrap();
    let distances = from
        .displacement(to, BroadcastMode::Cross)
        .unwrap()
        .magnitude();
    assert_eq!(distances.cardinality(), 16);

    let node = distances.reduce(ReduceOp::Min { exclude_nan: true });

    let result = compile(&node, &ctx()).unwrap();
    assert_eq!(result.cardinality, 1);
    assert_eq!(result.dimensionality, 1);
}
