//! Integration tests for concatenation functionality.

mod common;

use postural_features::kernel::{CompileContext, compile, compile_bytecode};
use postural_features::prelude::*;

use common::{EPSILON, compute_one, make_test_data};

#[test]
fn test_concatenate_scalars_execution() {
    let data = make_test_data(100, 10);
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    // Two groups of points, compute distances to a common target
    let coords = ExprBuilder::<Point>::new("pose", 10);
    let d1 = coords
        .select(&[0, 1, 2])
        .unwrap()
        .to(&coords.select(&[9]).unwrap(), true)
        .unwrap()
        .magnitude(); // cardinality 3
    let d2 = coords
        .select(&[3, 4])
        .unwrap()
        .to(&coords.select(&[9]).unwrap(), true)
        .unwrap()
        .magnitude(); // cardinality 2

    // Concatenate: [d1[0], d1[1], d1[2], d2[0], d2[1]]
    let combined = d1.concatenate(&d2);
    assert_eq!(combined.cardinality(), 5);

    let kernel = combined.compile().unwrap();
    let result = kernel.compute(&inputs, None).unwrap();

    // Verify shape
    assert_eq!(result.shape(), &[100, 5, 1]);

    // Verify values by computing separately and comparing
    let k1 = coords
        .select(&[0, 1, 2])
        .unwrap()
        .to(&coords.select(&[9]).unwrap(), true)
        .unwrap()
        .magnitude()
        .compile()
        .unwrap();
    let k2 = coords
        .select(&[3, 4])
        .unwrap()
        .to(&coords.select(&[9]).unwrap(), true)
        .unwrap()
        .magnitude()
        .compile()
        .unwrap();

    let r1 = k1.compute(&inputs, None).unwrap();
    let r2 = k2.compute(&inputs, None).unwrap();

    // First 3 features should match d1
    for t in 0..100 {
        for k in 0..3 {
            let combined_val = result[[t, k, 0]];
            let d1_val = r1[[t, k, 0]];
            assert!(
                (combined_val - d1_val).abs() < EPSILON,
                "t={t}, k={k}: concatenated {combined_val} vs d1 {d1_val}"
            );
        }
        // Next 2 features should match d2
        for k in 0..2 {
            let combined_val = result[[t, k + 3, 0]];
            let d2_val = r2[[t, k, 0]];
            assert!(
                (combined_val - d2_val).abs() < EPSILON,
                "t={t}, k={}: concatenated {combined_val} vs d2 {d2_val}",
                k + 3
            );
        }
    }
}

#[test]
fn test_concatenate_with_constant_execution() {
    let data = make_test_data(50, 5);
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    let coords = ExprBuilder::<Point>::new("pose", 5);
    let distances = coords
        .select(&[0, 1])
        .unwrap()
        .to(&coords.select(&[4]).unwrap(), true)
        .unwrap()
        .magnitude(); // cardinality 2

    // Concatenate distance features with a constant
    let combined = distances.concatenate(42.0);
    assert_eq!(combined.cardinality(), 3);

    let kernel = combined.compile().unwrap();
    let result = kernel.compute(&inputs, None).unwrap();

    // Verify shape
    assert_eq!(result.shape(), &[50, 3, 1]);

    // Third feature should be the constant 42.0 for all timesteps
    for t in 0..50 {
        let val = result[[t, 2, 0]];
        assert!(
            (val - 42.0).abs() < EPSILON,
            "t={t}: constant feature {val} != 42.0"
        );
    }
}

#[test]
fn test_concatenate_then_reduce_execution() {
    let data = make_test_data(50, 5);
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    let coords = ExprBuilder::<Point>::new("pose", 5);
    let d1 = coords
        .select(&[0])
        .unwrap()
        .to(&coords.select(&[4]).unwrap(), true)
        .unwrap()
        .magnitude(); // cardinality 1
    let d2 = coords
        .select(&[1, 2])
        .unwrap()
        .to(&coords.select(&[4]).unwrap(), true)
        .unwrap()
        .magnitude(); // cardinality 2

    // Concatenate and then reduce
    let combined = d1.concatenate(&d2); // cardinality 3
    let min_dist = combined.reduce_min(true); // cardinality 1

    assert_eq!(min_dist.cardinality(), 1);

    let kernel = min_dist.compile().unwrap();
    let result = kernel.compute(&inputs, None).unwrap();

    // Verify shape
    assert_eq!(result.shape(), &[50, 1, 1]);

    // Compute separately and verify min
    let k1 = coords
        .select(&[0])
        .unwrap()
        .to(&coords.select(&[4]).unwrap(), true)
        .unwrap()
        .magnitude()
        .compile()
        .unwrap();
    let k2 = coords
        .select(&[1, 2])
        .unwrap()
        .to(&coords.select(&[4]).unwrap(), true)
        .unwrap()
        .magnitude()
        .compile()
        .unwrap();

    let r1 = k1.compute(&inputs, None).unwrap();
    let r2 = k2.compute(&inputs, None).unwrap();

    for t in 0..50 {
        let min_val = result[[t, 0, 0]];
        let d1_val = r1[[t, 0, 0]];
        let d2_0_val = r2[[t, 0, 0]];
        let d2_1_val = r2[[t, 1, 0]];
        let expected_min = d1_val.min(d2_0_val).min(d2_1_val);
        assert!(
            (min_val - expected_min).abs() < EPSILON,
            "t={t}: min {min_val} != expected {expected_min}"
        );
    }
}

/// It stops before the native code, which is made from a flat list of instructions
/// and takes seconds at this width.
#[test]
fn three_thousand_items_compile_on_a_thread_with_a_small_stack() {
    const ITEMS: usize = 3000;

    let (names, instructions) = std::thread::Builder::new()
        .stack_size(1024 * 1024)
        .spawn(|| {
            let wide = concatenate_static((0..ITEMS).map(|i| i as f64));
            let lowered = compile(wide.node(), &CompileContext::from_ast(wide.node())).unwrap();
            let bytecode = compile_bytecode(&lowered.op_node, lowered.cardinality).unwrap();
            (
                wide.names(Some(0), 4, 4).unwrap(),
                bytecode.instructions().len(),
            )
        })
        .unwrap()
        .join()
        .unwrap();

    let expected: Vec<String> = (0..ITEMS).map(|i| i.to_string()).collect();
    assert_eq!(names, expected);
    assert_eq!(
        instructions,
        2 * ITEMS - 1,
        "a value per item and a select per join"
    );
}

/// A list gives the features of its items, as a chain of `.concatenate()` does.
#[test]
fn a_list_of_items_gives_the_features_of_the_chained_items() {
    let pose = ExprBuilder::<Point>::new("pose", 6);
    let anchor = pose.select(&[5]).unwrap();
    // One to four features per item, and every second item has a name of its own.
    let mut items: Vec<ExprBuilder<Scalar>> = (0..13)
        .map(|i| {
            let points: Vec<usize> = (0..=i % 4).collect();
            let distances = pose
                .select(&points)
                .unwrap()
                .to(&anchor, true)
                .unwrap()
                .magnitude();
            match i % 2 {
                0 => distances,
                _ => distances.define(&format!("reach_{i}")),
            }
        })
        .collect();
    items.push(speed(&pose, &[-5, -3], FillMode::Edge, BroadcastMode::Cross).unwrap());

    let listed = concatenate(&items);
    let chained = items[1..]
        .iter()
        .fold(items[0].clone(), |chain, item| chain.concatenate(item));

    for depth in [Some(0), Some(1), None] {
        assert_eq!(
            listed.names(depth, 4, 4).unwrap(),
            chained.names(depth, 4, 4).unwrap(),
        );
    }

    let (listed, chained) = (listed.compile().unwrap(), chained.compile().unwrap());
    assert_eq!(
        listed.bytecode().instructions().len(),
        chained.bytecode().instructions().len(),
    );

    let data = make_test_data(20, 6);
    let bits = |kernel: &Kernel| compute_one(kernel, "pose", data.view()).mapv(f64::to_bits);
    assert_eq!(bits(&listed), bits(&chained));
}
