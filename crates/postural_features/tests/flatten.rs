//! Integration tests for the flatten feature.

mod common;

use std::sync::Arc;

use ndarray::array;
use postural_features::kernel::{CompileContext, Kernel, compile};
use postural_features::logical::{LogicalNode, LogicalNodeExt};
use postural_features::prelude::*;
use postural_features::primitives::BroadcastMode;

use common::EPSILON;

/// Helper to compile a LogicalNode to a Kernel
fn compile_to_kernel(node: &LogicalNode) -> Kernel {
    let ctx = CompileContext::from_ast(node);
    let compiled = compile(node, &ctx).expect("compilation should succeed");
    Kernel::new(
        compiled.op_node,
        compiled.cardinality,
        compiled.dimensionality,
        ctx.required_sources(),
        ctx.required_static_sources(),
    )
    .expect("kernel creation should succeed")
}

#[test]
fn test_flatten_cardinality() {
    // Input with 3 points -> flatten produces 6 scalars
    let input = Arc::new(LogicalNode::input("pose", 3, 2, None).unwrap());
    let flat = LogicalNode::flatten(Arc::clone(&input), false);
    assert_eq!(flat.cardinality(), 6);
}

#[test]
fn test_flatten_cardinality_single_point() {
    // Input with 1 point -> flatten produces 2 scalars
    let input = Arc::new(LogicalNode::input("pose", 1, 2, None).unwrap());
    let flat = LogicalNode::flatten(Arc::clone(&input), false);
    assert_eq!(flat.cardinality(), 2);
}

#[test]
fn test_flatten_via_trait() {
    // Test using the LogicalNodeExt trait
    let input = Arc::new(LogicalNode::input("pose", 4, 2, None).unwrap());
    let flat = input.flatten(false);
    assert_eq!(flat.cardinality(), 8);
}

#[test]
fn test_flatten_after_displacement() {
    // Displacement produces vectors, flatten should double the cardinality
    let p1 = Arc::new(LogicalNode::input("a", 3, 2, None).unwrap());
    let p2 = Arc::new(LogicalNode::input("b", 3, 2, None).unwrap());
    let disp = Arc::new(
        LogicalNode::displacement(p1, p2, BroadcastMode::ElementWise)
            .expect("displacement should succeed"),
    );
    let flat = LogicalNode::flatten(disp, true);
    assert_eq!(flat.cardinality(), 6);
}

#[test]
fn test_flatten_after_cross() {
    // 2 sources x 3 targets = 6 vectors -> flatten produces 12 scalars
    let p1 = Arc::new(LogicalNode::input("a", 2, 2, None).unwrap());
    let p2 = Arc::new(LogicalNode::input("b", 3, 2, None).unwrap());
    let disp = Arc::new(
        LogicalNode::displacement(p1, p2, BroadcastMode::Cross)
            .expect("displacement should succeed"),
    );
    assert_eq!(disp.cardinality(), 6);
    let flat = LogicalNode::flatten(disp, true);
    assert_eq!(flat.cardinality(), 12);
}

#[test]
fn test_flatten_compiles_to_opnode() {
    // Test that a flatten expression compiles successfully
    let input = Arc::new(LogicalNode::input("pose", 3, 2, None).unwrap());
    let flat = LogicalNode::flatten(input, false);
    let ctx = CompileContext::from_ast(&flat);
    let compiled = compile(&flat, &ctx).expect("compilation should succeed");

    assert_eq!(compiled.cardinality, 6);
    assert_eq!(compiled.dimensionality, 1); // Flatten produces scalars
}

#[test]
fn test_flatten_after_displacement_compiles() {
    // Test flattening a vector (displacement result)
    let p1 = Arc::new(LogicalNode::input("a", 2, 2, None).unwrap());
    let p2 = Arc::new(LogicalNode::input("b", 2, 2, None).unwrap());
    let disp = Arc::new(
        LogicalNode::displacement(p1, p2, BroadcastMode::ElementWise)
            .expect("displacement should succeed"),
    );
    let flat = LogicalNode::flatten(disp, true);
    let ctx = CompileContext::from_ast(&flat);
    let compiled = compile(&flat, &ctx).expect("compilation should succeed");

    assert_eq!(compiled.cardinality, 4); // 2 vectors * 2 components
    assert_eq!(compiled.dimensionality, 1);
}

#[test]
fn test_flatten_point_execution() {
    // 2 points: p0=(1,2), p1=(3,4)
    // Flatten should produce: [1, 2, 3, 4] (interleaved x, y, x, y)
    let input = Arc::new(LogicalNode::input("pose", 2, 2, None).unwrap());
    let flat = LogicalNode::flatten(input, false);

    let kernel = compile_to_kernel(&flat);

    // Create input data: 1 timestep, 2 points, 2D
    let pose_data = array![[[1.0, 2.0], [3.0, 4.0]]]; // T=1, N=2, D=2
    let inputs = InputData::new().add("pose", pose_data.view()).unwrap();

    let result = kernel
        .compute(&inputs, None)
        .expect("compute should succeed");

    // Check output shape: (T=1, K=4, D=1)
    assert_eq!(result.shape(), &[1, 4, 1]);

    // Check values: [x0, y0, x1, y1] = [1, 2, 3, 4]
    assert!((result[[0, 0, 0]] - 1.0).abs() < EPSILON);
    assert!((result[[0, 1, 0]] - 2.0).abs() < EPSILON);
    assert!((result[[0, 2, 0]] - 3.0).abs() < EPSILON);
    assert!((result[[0, 3, 0]] - 4.0).abs() < EPSILON);
}

#[test]
fn test_flatten_vector_execution() {
    // 2 points with displacement (vector)
    // from=(0,0), (0,0), to=(1,2), (3,4)
    // Displacement: (1,2), (3,4)
    // Flatten: [1, 2, 3, 4]
    let from = Arc::new(LogicalNode::input("from", 2, 2, None).unwrap());
    let to = Arc::new(LogicalNode::input("to", 2, 2, None).unwrap());
    let disp = Arc::new(
        LogicalNode::displacement(from, to, BroadcastMode::ElementWise)
            .expect("displacement should succeed"),
    );
    let flat = LogicalNode::flatten(disp, true);

    let kernel = compile_to_kernel(&flat);

    let from_data = array![[[0.0, 0.0], [0.0, 0.0]]];
    let to_data = array![[[1.0, 2.0], [3.0, 4.0]]];
    let inputs = InputData::new()
        .add("from", from_data.view())
        .unwrap()
        .add("to", to_data.view())
        .unwrap();

    let result = kernel
        .compute(&inputs, None)
        .expect("compute should succeed");

    assert_eq!(result.shape(), &[1, 4, 1]);

    assert!((result[[0, 0, 0]] - 1.0).abs() < EPSILON);
    assert!((result[[0, 1, 0]] - 2.0).abs() < EPSILON);
    assert!((result[[0, 2, 0]] - 3.0).abs() < EPSILON);
    assert!((result[[0, 3, 0]] - 4.0).abs() < EPSILON);
}

// ============================================================================
// Builder API tests
// ============================================================================

#[test]
fn test_builder_point_flatten() {
    use postural_features::builder::ExprBuilder;
    use postural_features::types::Point;

    let coords = ExprBuilder::<Point>::new("pose", 3);
    let flat = coords.flatten();
    assert_eq!(flat.cardinality(), 6); // 3 points × 2 components
}

#[test]
fn test_builder_vector_flatten() {
    use postural_features::builder::ExprBuilder;
    use postural_features::types::Point;

    let coords = ExprBuilder::<Point>::new("pose", 4);
    let vec = coords
        .select(&[0, 1])
        .unwrap()
        .to(&coords.select(&[2, 3]).unwrap(), false)
        .unwrap();
    let flat = vec.flatten();
    assert_eq!(flat.cardinality(), 4); // 2 vectors × 2 components
}

#[test]
fn test_builder_flatten_compiles_and_executes() {
    use postural_features::builder::ExprBuilder;
    use postural_features::types::Point;

    let coords = ExprBuilder::<Point>::new("pose", 2);
    let flat = coords.flatten();
    let kernel = flat.compile().expect("should compile");

    let pose_data = array![[[1.0, 2.0], [3.0, 4.0]]];
    let inputs = InputData::new().add("pose", pose_data.view()).unwrap();

    let result = kernel.compute(&inputs, None).expect("should compute");
    assert_eq!(result.shape(), &[1, 4, 1]);

    // Check values: [x0, y0, x1, y1] = [1, 2, 3, 4]
    assert!((result[[0, 0, 0]] - 1.0).abs() < EPSILON);
    assert!((result[[0, 1, 0]] - 2.0).abs() < EPSILON);
    assert!((result[[0, 2, 0]] - 3.0).abs() < EPSILON);
    assert!((result[[0, 3, 0]] - 4.0).abs() < EPSILON);
}
