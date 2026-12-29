//! Integration tests for LogicalNode AST construction.

use postural_features::logical::{
    CacheReferencer, LogicalNode, LogicalNodeExt, ReduceOp, SourcePoints,
};
use postural_features::primitives::{BroadcastMode, FillMode, OpType};
use std::sync::Arc;

// Helper to wrap a node in Arc
fn arc(node: LogicalNode) -> Arc<LogicalNode> {
    Arc::new(node)
}

#[test]
fn test_input_source_creation() {
    let node = LogicalNode::input("pose", 17, 2, None).unwrap();
    match node {
        LogicalNode::InputSource {
            name, cardinality, ..
        } => {
            assert_eq!(name, "pose");
            assert_eq!(cardinality, 17);
        }
        _ => panic!("Expected InputSource"),
    }
}

#[test]
fn test_input_source_zero_cardinality_error() {
    let result = LogicalNode::input("pose", 0, 2, None);
    assert!(result.is_err());
    assert!(result.unwrap_err().contains("cardinality must be >= 1"));
}

#[test]
fn test_constant_creation() {
    let node = LogicalNode::constant(1.23);
    match node {
        LogicalNode::Constant(v) => assert_eq!(v, 1.23),
        _ => panic!("Expected Constant"),
    }
}

#[test]
fn test_static_input_source_creation() {
    let node = LogicalNode::static_input("reference", 3, 2, None).unwrap();
    match node {
        LogicalNode::StaticInputSource {
            name, cardinality, ..
        } => {
            assert_eq!(name, "reference");
            assert_eq!(cardinality, 3);
        }
        _ => panic!("Expected StaticInputSource"),
    }
}

#[test]
fn test_static_input_source_zero_cardinality_error() {
    let result = LogicalNode::static_input("reference", 0, 2, None);
    assert!(result.is_err());
    assert!(result.unwrap_err().contains("cardinality must be >= 1"));
}

#[test]
fn test_select() {
    let parent = arc(LogicalNode::input("pose", 10, 2, None).unwrap());
    let node = LogicalNode::select(parent, vec![1, 2, 3]).unwrap();
    match node {
        LogicalNode::Select { indices, .. } => {
            assert_eq!(indices, vec![1, 2, 3]);
        }
        _ => panic!("Expected Select"),
    }
}

#[test]
fn test_select_index_out_of_bounds_error() {
    let parent = arc(LogicalNode::input("pose", 5, 2, None).unwrap());
    let result = LogicalNode::select(parent, vec![0, 5]); // Index 5 is out of bounds for cardinality 5
    assert!(result.is_err());
    assert!(result.unwrap_err().contains("out of bounds"));
}

#[test]
fn test_shift() {
    let parent = arc(LogicalNode::select(
        arc(LogicalNode::input("pose", 10, 2, None).unwrap()),
        vec![0],
    )
    .unwrap());
    let node = LogicalNode::shift(parent, vec![-5], BroadcastMode::ElementWise).unwrap();
    match node {
        LogicalNode::Shift { shifts, .. } => {
            assert_eq!(shifts, vec![-5]);
        }
        _ => panic!("Expected Shift"),
    }
}

#[test]
fn test_shift_empty_error() {
    let parent = arc(LogicalNode::select(
        arc(LogicalNode::input("pose", 10, 2, None).unwrap()),
        vec![0],
    )
    .unwrap());
    let result = LogicalNode::shift(parent, vec![], BroadcastMode::ElementWise);
    assert!(result.is_err());
    assert!(result.unwrap_err().contains("shifts must not be empty"));
}

#[test]
fn test_displacement() {
    let from = arc(LogicalNode::select(
        arc(LogicalNode::input("pose", 10, 2, None).unwrap()),
        vec![0],
    )
    .unwrap());
    let to = arc(LogicalNode::select(
        arc(LogicalNode::input("pose", 10, 2, None).unwrap()),
        vec![1],
    )
    .unwrap());
    let node = LogicalNode::displacement(from, to, BroadcastMode::ElementWise).unwrap();
    match node {
        LogicalNode::Displacement { mode, .. } => {
            assert_eq!(mode, BroadcastMode::ElementWise);
        }
        _ => panic!("Expected Displacement"),
    }
}

#[test]
fn test_magnitude() {
    let from = arc(LogicalNode::select(
        arc(LogicalNode::input("pose", 10, 2, None).unwrap()),
        vec![0],
    )
    .unwrap());
    let to = arc(LogicalNode::select(
        arc(LogicalNode::input("pose", 10, 2, None).unwrap()),
        vec![1],
    )
    .unwrap());
    let vec_node = LogicalNode::displacement(from, to, BroadcastMode::ElementWise).unwrap();
    let mag = LogicalNode::magnitude(arc(vec_node));
    assert!(matches!(mag, LogicalNode::Magnitude(_)));
}

#[test]
fn test_angle() {
    let from1 = arc(LogicalNode::select(
        arc(LogicalNode::input("pose", 10, 2, None).unwrap()),
        vec![0],
    )
    .unwrap());
    let to1 = arc(LogicalNode::select(
        arc(LogicalNode::input("pose", 10, 2, None).unwrap()),
        vec![1],
    )
    .unwrap());
    let v1 = arc(LogicalNode::displacement(from1, to1, BroadcastMode::ElementWise).unwrap());

    let from2 = arc(LogicalNode::select(
        arc(LogicalNode::input("pose", 10, 2, None).unwrap()),
        vec![1],
    )
    .unwrap());
    let to2 = arc(LogicalNode::select(
        arc(LogicalNode::input("pose", 10, 2, None).unwrap()),
        vec![2],
    )
    .unwrap());
    let v2 = arc(LogicalNode::displacement(from2, to2, BroadcastMode::ElementWise).unwrap());

    let angle = LogicalNode::angle(v1, v2, BroadcastMode::ElementWise).unwrap();
    match angle {
        LogicalNode::Angle { mode, .. } => assert_eq!(mode, BroadcastMode::ElementWise),
        _ => panic!("Expected Angle"),
    }
}

#[test]
fn test_project() {
    let from1 = arc(LogicalNode::select(
        arc(LogicalNode::input("pose", 10, 2, None).unwrap()),
        vec![0],
    )
    .unwrap());
    let to1 = arc(LogicalNode::select(
        arc(LogicalNode::input("pose", 10, 2, None).unwrap()),
        vec![1],
    )
    .unwrap());
    let v1 = arc(LogicalNode::displacement(from1, to1, BroadcastMode::ElementWise).unwrap());

    let from2 = arc(LogicalNode::select(
        arc(LogicalNode::input("pose", 10, 2, None).unwrap()),
        vec![1],
    )
    .unwrap());
    let to2 = arc(LogicalNode::select(
        arc(LogicalNode::input("pose", 10, 2, None).unwrap()),
        vec![2],
    )
    .unwrap());
    let v2 = arc(LogicalNode::displacement(from2, to2, BroadcastMode::ElementWise).unwrap());

    let proj = LogicalNode::project(v1, v2, BroadcastMode::ElementWise).unwrap();
    match proj {
        LogicalNode::Project { mode, .. } => assert_eq!(mode, BroadcastMode::ElementWise),
        _ => panic!("Expected Project"),
    }
}

#[test]
fn test_binary_op_add() {
    let left = arc(LogicalNode::constant(1.0));
    let right = arc(LogicalNode::constant(2.0));
    let node =
        LogicalNode::binary_op(OpType::Add, left, right, BroadcastMode::ElementWise).unwrap();
    match node {
        LogicalNode::BinaryOp { op, mode, .. } => {
            assert_eq!(op, OpType::Add);
            assert_eq!(mode, BroadcastMode::ElementWise);
        }
        _ => panic!("Expected BinaryOp"),
    }
}

#[test]
fn test_cross_broadcast_mode() {
    let from = arc(LogicalNode::select(
        arc(LogicalNode::input("pose", 10, 2, None).unwrap()),
        vec![0, 1, 2],
    )
    .unwrap());
    let to = arc(LogicalNode::select(
        arc(LogicalNode::input("pose", 10, 2, None).unwrap()),
        vec![0, 1, 2],
    )
    .unwrap());
    let node = LogicalNode::displacement(from, to, BroadcastMode::Cross).unwrap();
    match node {
        LogicalNode::Displacement {
            mode, cardinality, ..
        } => {
            assert_eq!(mode, BroadcastMode::Cross);
            assert_eq!(cardinality, 9); // 3 x 3
        }
        _ => panic!("Expected Displacement"),
    }
}

#[test]
fn test_cardinality_mismatch_error() {
    let from = arc(LogicalNode::select(
        arc(LogicalNode::input("pose", 10, 2, None).unwrap()),
        vec![0, 1],
    )
    .unwrap());
    let to = arc(LogicalNode::select(
        arc(LogicalNode::input("pose", 10, 2, None).unwrap()),
        vec![0, 1, 2],
    )
    .unwrap());
    let result = LogicalNode::displacement(from, to, BroadcastMode::ElementWise);
    assert!(result.is_err());
    assert!(result.unwrap_err().contains("cannot be paired one by one"));
}

#[test]
fn test_node_clone() {
    let node = LogicalNode::select(
        arc(LogicalNode::input("pose", 10, 2, None).unwrap()),
        vec![1, 2, 3],
    )
    .unwrap();
    let cloned = node.clone();
    match (node, cloned) {
        (LogicalNode::Select { indices: i1, .. }, LogicalNode::Select { indices: i2, .. }) => {
            assert_eq!(i1, i2)
        }
        _ => panic!("Clone failed"),
    }
}

#[test]
fn test_shift_with_cross_mode() {
    let parent = arc(LogicalNode::select(
        arc(LogicalNode::input("pose", 10, 2, None).unwrap()),
        vec![0, 1, 2],
    )
    .unwrap());
    let node = LogicalNode::shift(parent, vec![-1, -2, -3], BroadcastMode::Cross).unwrap();
    match node {
        LogicalNode::Shift {
            shifts,
            mode,
            cardinality,
            ..
        } => {
            assert_eq!(shifts, vec![-1, -2, -3]);
            assert_eq!(mode, BroadcastMode::Cross);
            assert_eq!(cardinality, 9); // 3 x 3
        }
        _ => panic!("Expected Shift"),
    }
}

#[test]
fn test_time_delta() {
    let parent = arc(LogicalNode::select(
        arc(LogicalNode::input("pose", 10, 2, None).unwrap()),
        vec![0, 1, 2],
    )
    .unwrap());
    let shifted = arc(LogicalNode::shift(parent, vec![-1], BroadcastMode::ElementWise).unwrap());
    let node = LogicalNode::time_delta(shifted);
    assert!(matches!(node, LogicalNode::TimeDelta { .. }));
}

#[test]
fn test_finalize_shift() {
    let parent = arc(LogicalNode::select(
        arc(LogicalNode::input("pose", 10, 2, None).unwrap()),
        vec![0, 1, 2],
    )
    .unwrap());
    let shifted = arc(LogicalNode::shift(parent, vec![-1], BroadcastMode::ElementWise).unwrap());
    let node = LogicalNode::finalize_shift(shifted, FillMode::Edge);
    match node {
        LogicalNode::FinalizeShift { fill, .. } => {
            assert_eq!(fill, FillMode::Edge);
        }
        _ => panic!("Expected FinalizeShift"),
    }
}

#[test]
fn test_cardinality_method() {
    let input = LogicalNode::input("pose", 17, 2, None).unwrap();
    assert_eq!(input.cardinality(), 17);

    let selected = LogicalNode::select(arc(input), vec![0, 1, 2]).unwrap();
    assert_eq!(selected.cardinality(), 3);

    let constant = LogicalNode::constant(1.0);
    assert_eq!(constant.cardinality(), 1);
}

// =========================================================================
// BinaryReduce tests
// =========================================================================

#[test]
fn test_binary_reduce_min_elementwise() {
    let left = arc(LogicalNode::constant(1.0));
    let right = arc(LogicalNode::constant(2.0));
    let node = LogicalNode::binary_reduce(
        ReduceOp::Min { exclude_nan: true },
        left,
        right,
        BroadcastMode::ElementWise,
    )
    .unwrap();
    match node {
        LogicalNode::BinaryReduce {
            op,
            mode,
            cardinality,
            ..
        } => {
            assert_eq!(op, ReduceOp::Min { exclude_nan: true });
            assert_eq!(mode, BroadcastMode::ElementWise);
            assert_eq!(cardinality, 1);
        }
        _ => panic!("Expected BinaryReduce"),
    }
}

#[test]
fn test_binary_reduce_max_elementwise() {
    let left = arc(LogicalNode::constant(3.0));
    let right = arc(LogicalNode::constant(7.0));
    let node = LogicalNode::binary_reduce(
        ReduceOp::Max { exclude_nan: true },
        left,
        right,
        BroadcastMode::ElementWise,
    )
    .unwrap();
    match node {
        LogicalNode::BinaryReduce {
            op,
            mode,
            cardinality,
            ..
        } => {
            assert_eq!(op, ReduceOp::Max { exclude_nan: true });
            assert_eq!(mode, BroadcastMode::ElementWise);
            assert_eq!(cardinality, 1);
        }
        _ => panic!("Expected BinaryReduce"),
    }
}

#[test]
fn test_binary_reduce_cross_mode() {
    // Create two scalar expressions with different cardinalities via magnitude
    let input1 = arc(LogicalNode::input("a", 2, 2, None).unwrap());
    let input2 = arc(LogicalNode::input("b", 3, 2, None).unwrap());
    let mag1 = arc(LogicalNode::Magnitude(input1));
    let mag2 = arc(LogicalNode::Magnitude(input2));

    let node = LogicalNode::binary_reduce(
        ReduceOp::Min { exclude_nan: true },
        mag1,
        mag2,
        BroadcastMode::Cross,
    )
    .unwrap();
    match node {
        LogicalNode::BinaryReduce {
            cardinality, mode, ..
        } => {
            assert_eq!(mode, BroadcastMode::Cross);
            assert_eq!(cardinality, 6); // 2 * 3
        }
        _ => panic!("Expected BinaryReduce"),
    }
}

#[test]
fn test_binary_reduce_cardinality_mismatch() {
    let input1 = arc(LogicalNode::input("a", 3, 2, None).unwrap());
    let input2 = arc(LogicalNode::input("b", 5, 2, None).unwrap());
    let mag1 = arc(LogicalNode::Magnitude(input1));
    let mag2 = arc(LogicalNode::Magnitude(input2));

    let result = LogicalNode::binary_reduce(
        ReduceOp::Min { exclude_nan: true },
        mag1,
        mag2,
        BroadcastMode::ElementWise,
    );
    assert!(result.is_err());
    assert!(result.unwrap_err().contains("cannot be paired one by one"));
}

#[test]
fn test_binary_reduce_constant_broadcast() {
    // Constant (cardinality 1) should broadcast to match non-constant
    let input = arc(LogicalNode::input("a", 3, 2, None).unwrap());
    let mag = arc(LogicalNode::Magnitude(input)); // cardinality 3
    let constant = arc(LogicalNode::constant(5.0)); // cardinality 1

    let node = LogicalNode::binary_reduce(
        ReduceOp::Min { exclude_nan: true },
        mag,
        constant,
        BroadcastMode::ElementWise,
    )
    .unwrap();
    match node {
        LogicalNode::BinaryReduce { cardinality, .. } => {
            assert_eq!(cardinality, 3); // Should be 3, not error
        }
        _ => panic!("Expected BinaryReduce"),
    }
}

#[test]
fn test_binary_reduce_cardinality() {
    let left = arc(LogicalNode::constant(1.0));
    let right = arc(LogicalNode::constant(2.0));
    let node = LogicalNode::binary_reduce(
        ReduceOp::Min { exclude_nan: true },
        left,
        right,
        BroadcastMode::ElementWise,
    )
    .unwrap();
    assert_eq!(node.cardinality(), 1);
}

// =========================================================================
// Concatenate tests
// =========================================================================

#[test]
fn test_concatenate_cardinality() {
    let a = arc(LogicalNode::input("a", 3, 2, None).unwrap());
    let b = arc(LogicalNode::input("b", 2, 2, None).unwrap());
    let mag_a = arc(LogicalNode::Magnitude(a));
    let mag_b = arc(LogicalNode::Magnitude(b));
    let concat = LogicalNode::concatenate(mag_a, mag_b);

    assert_eq!(concat.cardinality(), 5);
}

#[test]
fn test_concatenate_chained() {
    let a = arc(LogicalNode::input("a", 2, 2, None).unwrap());
    let b = arc(LogicalNode::input("b", 2, 2, None).unwrap());
    let c = arc(LogicalNode::input("c", 2, 2, None).unwrap());
    let mag_a = arc(LogicalNode::Magnitude(a));
    let mag_b = arc(LogicalNode::Magnitude(b));
    let mag_c = arc(LogicalNode::Magnitude(c));

    let concat = mag_a.concatenate(mag_b).concatenate(mag_c);
    assert_eq!(concat.cardinality(), 6);
}

#[test]
fn test_concatenate_then_reduce() {
    let a = arc(LogicalNode::input("a", 3, 2, None).unwrap());
    let b = arc(LogicalNode::input("b", 2, 2, None).unwrap());
    let mag_a = arc(LogicalNode::Magnitude(a));
    let mag_b = arc(LogicalNode::Magnitude(b));
    let concat = mag_a.concatenate(mag_b);
    let reduced = concat.reduce(ReduceOp::Min { exclude_nan: true });

    assert_eq!(reduced.cardinality(), 1);
}

#[test]
fn test_concatenate_with_constant() {
    let input = arc(LogicalNode::input("pose", 3, 2, None).unwrap());
    let mag = arc(LogicalNode::Magnitude(input));
    let constant = arc(LogicalNode::constant(1.0));

    let concat = mag.concatenate(constant);
    assert_eq!(concat.cardinality(), 4); // 3 + 1
}

fn pose() -> Arc<LogicalNode> {
    arc(LogicalNode::input("pose", 5, 2, None).unwrap())
}

#[test]
fn a_source_gives_its_points_without_a_selection() {
    assert_eq!(
        pose().source_points(),
        Some(SourcePoints {
            name: "pose".into(),
            cardinality: 5,
            indices: None,
        })
    );
}

#[test]
fn nested_selections_give_indices_into_the_source() {
    let selected = pose()
        .select(vec![4, 2, 2, 0])
        .and_then(|node| node.select(vec![3, 0, 1]))
        .unwrap();
    assert_eq!(
        selected.source_points(),
        Some(SourcePoints {
            name: "pose".into(),
            cardinality: 5,
            indices: Some(vec![0, 4, 2]),
        })
    );
}

#[test]
fn an_empty_selection_gives_no_index() {
    let nothing = pose().select(vec![]).unwrap();
    let points = nothing.source_points().unwrap();
    assert_eq!((points.cardinality, points.indices), (5, Some(vec![])));
}

#[test]
fn computed_points_have_no_source_points() {
    let scalars = arc(LogicalNode::input("speed", 5, 1, None).unwrap());
    let static_pose = arc(LogicalNode::static_input("arena", 5, 2, None).unwrap());
    let shifted = pose()
        .shift(vec![-1], BroadcastMode::ElementWise)
        .unwrap()
        .finalize_shift(FillMode::Edge);
    let named = arc(LogicalNode::Named {
        parent: pose(),
        name: "body".into(),
    });
    let cached = arc(LogicalNode::Cache {
        parent: pose(),
        name: "body".into(),
    });
    let cached_point = arc(LogicalNode::CacheLoad {
        name: "body".into(),
        cardinality: 5,
        referencer: CacheReferencer::Point,
    });
    let absolute = pose().absolute(None, 0).unwrap();
    let filled = arc(LogicalNode::FillNonFinite {
        parent: pose(),
        value: 0.0,
    });
    for node in [
        scalars,
        static_pose,
        shifted,
        named,
        cached,
        cached_point,
        absolute,
        filled,
    ] {
        assert_eq!(node.source_points(), None, "{node:?}");
        let selected = node.select(vec![0]).unwrap();
        assert_eq!(selected.source_points(), None, "{selected:?}");
    }
}
