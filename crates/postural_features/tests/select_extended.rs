//! Integration tests for extended select functionality:
//! - Select on CacheLoad
//! - Select on Vector expressions
//! - Select on Scalar expressions

mod common;

use common::{EPSILON, make_test_data};
use ndarray::Array2;
use postural_features::builder::{ExprBuilder, cached_point, cached_scalar, cached_vector};
use postural_features::concatenate;
use postural_features::prelude::*;

// ============================================================================
// Select on CacheLoad
// ============================================================================

#[test]
fn test_select_on_cached_point() {
    let data = make_test_data(20, 5);
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    let coords = ExprBuilder::<Point>::new("pose", 5);
    let target = coords.select(&[4]).unwrap();

    // Cache all 5 points, then select a subset from the cache
    let result = concatenate![
        &coords.cache("pts").to(&target, true).unwrap().magnitude(),
        &cached_point("pts", 5)
            .select(&[0, 1])
            .unwrap()
            .to(&target, true)
            .unwrap()
            .magnitude(),
    ];

    let kernel = result.compile().unwrap();
    let output = kernel.compute(&inputs, None).unwrap();

    // 5 (all × 1 target) + 2 (selected × 1 target) = 7
    assert_eq!(output.shape(), &[20, 7, 1]);

    // Features 5..7 should match features 0..2 (selected indices 0, 1 from cache)
    for t in 0..20 {
        for k in 0..2 {
            let from_full = output[[t, k, 0]];
            let from_cached_select = output[[t, k + 5, 0]];
            assert!(
                (from_full - from_cached_select).abs() < EPSILON,
                "t={t}, k={k}: full {from_full} vs cached_select {from_cached_select}"
            );
        }
    }
}

#[test]
fn test_select_on_cached_scalar() {
    let data = make_test_data(20, 5);
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    let coords = ExprBuilder::<Point>::new("pose", 5);
    let target = coords.select(&[4]).unwrap();
    let distances = coords.to(&target, true).unwrap().magnitude();

    // Cache 5 scalar distances, then select 2
    let result = concatenate![
        &distances.cache("d"),
        &cached_scalar("d", 5).select(&[1, 3]).unwrap(),
    ];

    let kernel = result.compile().unwrap();
    let output = kernel.compute(&inputs, None).unwrap();

    // 5 + 2 = 7
    assert_eq!(output.shape(), &[20, 7, 1]);

    // Features 5,6 should match features 1,3 respectively
    for t in 0..20 {
        let d1_full = output[[t, 1, 0]];
        let d1_selected = output[[t, 5, 0]];
        assert!(
            (d1_full - d1_selected).abs() < EPSILON,
            "t={t}: d[1] {d1_full} vs selected[0] {d1_selected}"
        );

        let d3_full = output[[t, 3, 0]];
        let d3_selected = output[[t, 6, 0]];
        assert!(
            (d3_full - d3_selected).abs() < EPSILON,
            "t={t}: d[3] {d3_full} vs selected[1] {d3_selected}"
        );
    }
}

#[test]
fn test_select_on_cached_vector() {
    let data = make_test_data(20, 5);
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    let coords = ExprBuilder::<Point>::new("pose", 5);
    let target = coords.select(&[4]).unwrap();

    // Cache 5 displacement vectors, then select 2
    let result = concatenate![
        &coords.cache("pts").to(&target, true).unwrap().magnitude(),
        &cached_vector("disp", 5)
            .select(&[0, 2])
            .unwrap()
            .magnitude(),
        // Also define the disp cache
        &coords.to(&target, true).unwrap().cache("disp").magnitude(),
    ];

    let kernel = result.compile().unwrap();
    let output = kernel.compute(&inputs, None).unwrap();

    // 5 + 2 + 5 = 12
    assert_eq!(output.shape(), &[20, 12, 1]);

    // Features 5,6 (from cached_vector select [0,2]) should match features 7,9 (from full disp cache)
    for t in 0..20 {
        let cached_select_0 = output[[t, 5, 0]];
        let full_0 = output[[t, 7, 0]];
        assert!(
            (cached_select_0 - full_0).abs() < EPSILON,
            "t={t}: cached_select[0] {cached_select_0} vs full[0] {full_0}"
        );

        let cached_select_2 = output[[t, 6, 0]];
        let full_2 = output[[t, 9, 0]];
        assert!(
            (cached_select_2 - full_2).abs() < EPSILON,
            "t={t}: cached_select[2] {cached_select_2} vs full[2] {full_2}"
        );
    }
}

// ============================================================================
// Select on Vector
// ============================================================================

#[test]
fn test_select_vector() {
    let data = make_test_data(20, 5);
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    let coords = ExprBuilder::<Point>::new("pose", 5);
    let p1 = coords.select(&[0, 1, 2]).unwrap();
    let p2 = coords.select(&[2, 3, 4]).unwrap();
    let vecs = p1.to(&p2, false).unwrap(); // 3 vectors

    // Select first and third vectors, compute magnitude
    let selected = vecs.select(&[0, 2]).unwrap();
    assert_eq!(selected.cardinality(), 2);

    let result = concatenate![&vecs.magnitude(), &selected.magnitude(),];

    let kernel = result.compile().unwrap();
    let output = kernel.compute(&inputs, None).unwrap();

    // 3 + 2 = 5
    assert_eq!(output.shape(), &[20, 5, 1]);

    // Features 3,4 should match features 0,2
    for t in 0..20 {
        let full_0 = output[[t, 0, 0]];
        let sel_0 = output[[t, 3, 0]];
        assert!(
            (full_0 - sel_0).abs() < EPSILON,
            "t={t}: full[0] {full_0} vs sel[0] {sel_0}"
        );

        let full_2 = output[[t, 2, 0]];
        let sel_1 = output[[t, 4, 0]];
        assert!(
            (full_2 - sel_1).abs() < EPSILON,
            "t={t}: full[2] {full_2} vs sel[1] {sel_1}"
        );
    }
}

#[test]
fn test_select_scalar() {
    let data = make_test_data(20, 5);
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    let coords = ExprBuilder::<Point>::new("pose", 5);
    let p1 = coords.select(&[0, 1, 2]).unwrap();
    let p2 = coords.select(&[2, 3, 4]).unwrap();
    let distances = p1.to(&p2, false).unwrap().magnitude(); // 3 scalars

    // Select a subset
    let selected = distances.select(&[1]).unwrap();
    assert_eq!(selected.cardinality(), 1);

    let result = concatenate![&distances, &selected,];

    let kernel = result.compile().unwrap();
    let output = kernel.compute(&inputs, None).unwrap();

    // 3 + 1 = 4
    assert_eq!(output.shape(), &[20, 4, 1]);

    // Feature 3 should match feature 1
    for t in 0..20 {
        let full_1 = output[[t, 1, 0]];
        let sel_0 = output[[t, 3, 0]];
        assert!(
            (full_1 - sel_0).abs() < EPSILON,
            "t={t}: full[1] {full_1} vs sel[0] {sel_0}"
        );
    }
}

#[test]
fn test_select_shifted_vector() {
    let data = make_test_data(20, 5);
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    let coords = ExprBuilder::<Point>::new("pose", 5);
    let current = coords.select(&[0, 1, 2]).unwrap();
    let previous = current.shift(&[-1], BroadcastMode::ElementWise).unwrap();
    let displacement = current.to(&previous, false).unwrap(); // 3 shifted vectors

    // Select first and third shifted vectors
    let selected = displacement.select(&[0, 2]).unwrap();
    assert_eq!(selected.cardinality(), 2);

    let result = concatenate![
        &displacement.magnitude().finalize_shift(FillMode::Edge),
        &selected.magnitude().finalize_shift(FillMode::Edge),
    ];

    let kernel = result.compile().unwrap();
    let output = kernel.compute(&inputs, None).unwrap();

    // 3 + 2 = 5
    assert_eq!(output.shape(), &[20, 5, 1]);

    // Features 3,4 should match features 0,2 (after t=0 boundary)
    for t in 1..20 {
        let full_0 = output[[t, 0, 0]];
        let sel_0 = output[[t, 3, 0]];
        assert!(
            (full_0 - sel_0).abs() < EPSILON,
            "t={t}: full[0] {full_0} vs sel[0] {sel_0}"
        );

        let full_2 = output[[t, 2, 0]];
        let sel_1 = output[[t, 4, 0]];
        assert!(
            (full_2 - sel_1).abs() < EPSILON,
            "t={t}: full[2] {full_2} vs sel[1] {sel_1}"
        );
    }
}

#[test]
fn test_select_scalar_after_magnitude() {
    let data = make_test_data(20, 6);
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    let coords = ExprBuilder::<Point>::new("pose", 6);
    let target = coords.select(&[5]).unwrap();
    let distances = coords
        .select(&[0, 1, 2, 3, 4])
        .unwrap()
        .to(&target, true)
        .unwrap()
        .magnitude(); // 5 scalars

    // Select 3 of 5
    let selected = distances.select(&[0, 2, 4]).unwrap();
    assert_eq!(selected.cardinality(), 3);

    let result = concatenate![&distances, &selected,];

    let kernel = result.compile().unwrap();
    let output = kernel.compute(&inputs, None).unwrap();

    // 5 + 3 = 8
    assert_eq!(output.shape(), &[20, 8, 1]);

    // Verify selected features match
    for t in 0..20 {
        for (sel_k, &orig_k) in [0usize, 2, 4].iter().enumerate() {
            let orig = output[[t, orig_k, 0]];
            let sel = output[[t, sel_k + 5, 0]];
            assert!(
                (orig - sel).abs() < EPSILON,
                "t={t}: orig[{orig_k}] {orig} vs sel[{sel_k}] {sel}"
            );
        }
    }
}

/// Two reads of the same points share a load. Here they differ for one of 100 features.
#[test]
fn reads_that_differ_for_one_feature_keep_their_values() {
    const MOVED: usize = 100;
    let values = Array2::from_shape_fn((1, MOVED + 1), |(_, n)| n as f64);
    let inputs = InputData::new().add_scalar("x", values.view()).unwrap();
    let x = ExprBuilder::<Scalar>::new("x", MOVED + 1);
    for feature in [1, 50, 99] {
        let first: Vec<usize> = (0..MOVED).collect();
        let mut second = first.clone();
        second[feature] = MOVED;
        let read = |points: &[usize]| x.select(points).unwrap();
        let kernel = read(&first).subtract(&read(&second)).unwrap().compile();

        let mut expected = vec![0.0; MOVED];
        expected[feature] = feature as f64 - MOVED as f64;
        let result = kernel.unwrap().compute(&inputs, None).unwrap();
        assert_eq!(result.as_slice().unwrap(), expected, "feature {feature}");
    }
}
