//! Additional integration tests for the caching feature.
//!
//! Complements cache_integration.rs with error handling, arithmetic,
//! chained caches, and cached_point tests.

mod common;

use common::{EPSILON, make_static_test_data, make_test_data};
use ndarray::{Array2, Axis};
use postural_features::builder::{
    ExprBuilder, StaticPoint, cached_point, cached_scalar, cached_static_point,
    cached_static_scalar, cached_static_vector, cached_vector,
};
use postural_features::concatenate;
use postural_features::prelude::*;

#[test]
fn test_cache_arithmetic() {
    let data = make_test_data(50, 10);
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    let coords = ExprBuilder::<Point>::new("pose", 10);
    let p1 = coords.select(&[0, 1, 2]).unwrap();
    let p2 = coords.select(&[3, 4, 5]).unwrap();
    let distances = p1.to(&p2, false).unwrap().magnitude();

    // cached_scalar + cached_scalar = doubled
    let result = concatenate![
        &distances.cache("d"),
        &cached_scalar("d", 3).add(&cached_scalar("d", 3)).unwrap(),
    ];
    let kernel = result.compile().unwrap();
    let output = kernel.compute(&inputs, None).unwrap();

    assert_eq!(output.shape(), &[50, 6, 1]);

    // Features 3-5 should be double features 0-2
    for t in 0..50 {
        for k in 0..3 {
            let single = output[[t, k, 0]];
            let doubled = output[[t, k + 3, 0]];
            assert!(
                (doubled - 2.0 * single).abs() < EPSILON,
                "t={t}, k={k}: doubled {doubled} vs 2*single {}",
                2.0 * single
            );
        }
    }
}

#[test]
fn test_cache_point() {
    let data = make_test_data(50, 10);
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    let coords = ExprBuilder::<Point>::new("pose", 10);
    let p = coords.select(&[0, 1, 2]).unwrap();
    let target = coords.select(&[3, 4, 5]).unwrap();

    let result = concatenate![
        &p.cache("pts").to(&target, false).unwrap().magnitude(),
        &cached_point("pts", 3)
            .to(&target, false)
            .unwrap()
            .magnitude(),
    ];
    let kernel = result.compile().unwrap();
    let output = kernel.compute(&inputs, None).unwrap();

    assert_eq!(output.shape(), &[50, 6, 1]);

    // Both halves should produce identical results
    for t in 0..50 {
        for k in 0..3 {
            let first = output[[t, k, 0]];
            let second = output[[t, k + 3, 0]];
            assert!(
                (first - second).abs() < EPSILON,
                "t={t}, k={k}: first {first} vs second {second}"
            );
        }
    }
}

#[test]
fn test_cache_chained() {
    // Cache A, then cache B (which depends on cached_scalar("a", N)), use B
    let data = make_test_data(50, 10);
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    let coords = ExprBuilder::<Point>::new("pose", 10);
    let p1 = coords.select(&[0, 1, 2]).unwrap();
    let p2 = coords.select(&[3, 4, 5]).unwrap();
    let distances = p1.to(&p2, false).unwrap().magnitude(); // cardinality 3

    // Cache A: raw distances
    let cache_a = distances.cache("a");

    // Cache B: doubled distances (depends on cache A)
    let cache_b = cached_scalar("a", 3).multiply(2.0).unwrap().cache("b");

    // Use both caches
    let result = concatenate![&cache_a, &cache_b, &cached_scalar("b", 3).reduce_min(true),];
    let kernel = result.compile().unwrap();
    let output = kernel.compute(&inputs, None).unwrap();

    assert_eq!(output.shape(), &[50, 7, 1]); // 3 + 3 + 1

    // Features 3-5 should be 2x features 0-2
    for t in 0..50 {
        for k in 0..3 {
            let a_val = output[[t, k, 0]];
            let b_val = output[[t, k + 3, 0]];
            assert!(
                (b_val - 2.0 * a_val).abs() < EPSILON,
                "t={t}, k={k}: b {b_val} vs 2*a {}",
                2.0 * a_val
            );
        }
    }
}

#[test]
fn test_cache_with_reductions_extended() {
    let data = make_test_data(50, 10);
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    let coords = ExprBuilder::<Point>::new("pose", 10);
    let p1 = coords.select(&[0, 1, 2, 3, 4]).unwrap();
    let p2 = coords.select(&[5, 6, 7, 8, 9]).unwrap();
    let distances = p1.to(&p2, false).unwrap().magnitude(); // cardinality 5

    let result = concatenate![
        &distances.cache("d"),
        &cached_scalar("d", 5).reduce_min(true),
        &cached_scalar("d", 5).reduce_mean(),
        &cached_scalar("d", 5).reduce_max(true),
        &cached_scalar("d", 5).reduce_sum(),
    ];
    let kernel = result.compile().unwrap();
    let output = kernel.compute(&inputs, None).unwrap();

    // 5 features + 4 reductions = 9
    assert_eq!(output.shape(), &[50, 9, 1]);
}

#[test]
fn test_cache_static() {
    let static_data = make_static_test_data(10);
    let inputs = InputData::new()
        .add_static("ref", static_data.view())
        .unwrap();

    let sp = StaticPoint::new("ref", 10);
    let p1 = sp.select(&[0, 1, 2]).unwrap();
    let origin = sp.select(&[0]).unwrap();
    let distances = p1.to(&origin, true).unwrap().magnitude(); // cardinality 3

    let result = concatenate_static([
        &distances.cache("d"),
        &cached_static_scalar("d", 3).reduce_min(true),
        &cached_static_scalar("d", 3).reduce_max(true),
    ]);
    let kernel = result.compile().unwrap();
    let output = kernel.compute(&inputs).unwrap();

    assert_eq!(output.shape(), &[5, 1]); // 3 + 1 + 1
}

/// A cache computes the entries that are read, also at other rows and by another cache.
/// Each reader gets the entry that it names.
#[test]
fn a_cache_read_in_part_gives_each_reader_its_entry() {
    // The value of the feature k at the row t is 10 * t + k.
    let data = Array2::from_shape_fn((8, 9), |(t, k)| (10 * t + k) as f64);
    let inputs = InputData::new().add_scalar("s", data.view()).unwrap();

    let cached = ExprBuilder::<Scalar>::new("s", 9).cache("cached");
    let doubled = cached.multiply(2.0).unwrap().cache("doubled");
    let moved = cached
        .shift(&[-1, 0, 2], BroadcastMode::Cross)
        .unwrap()
        .finalize_shift(FillMode::Constant(0.0));
    let kernel = concatenate([
        &cached.select(&[7, 2]).unwrap(),
        &doubled.select(&[3, 8]).unwrap(),
        // The feature 0 one row before, and the feature 1 two rows later.
        &moved.select(&[0, 5]).unwrap(),
    ])
    .compile()
    .unwrap();

    let output = kernel.compute(&inputs, None).unwrap();
    let row: Vec<f64> = output.index_axis(Axis(0), 4).iter().copied().collect();
    assert_eq!(row, [47.0, 42.0, 86.0, 96.0, 30.0, 61.0]);
}

#[test]
fn test_cache_error_missing() {
    // CacheLoad without matching Cache should fail at compile time
    let result = cached_scalar("nonexistent", 3);
    let err = result.compile().unwrap_err();
    let msg = format!("{err:?}");
    assert!(
        msg.contains("nonexistent"),
        "Error should mention the missing cache name: {msg}"
    );
}

#[test]
fn test_cache_error_duplicate() {
    let coords = ExprBuilder::<Point>::new("pose", 10);
    let p1 = coords.select(&[0, 1, 2]).unwrap();
    let p2 = coords.select(&[3, 4, 5]).unwrap();

    let d1 = p1.to(&p2, false).unwrap().magnitude().cache("dup");
    let d2 = p1
        .to(&coords.select(&[6, 7, 8]).unwrap(), false)
        .unwrap()
        .magnitude()
        .cache("dup");

    let result = concatenate![&d1, &d2];
    let err = result.compile().unwrap_err();
    let msg = format!("{err:?}");
    assert!(
        msg.contains("dup"),
        "Error should mention the duplicate cache name: {msg}"
    );
}

#[test]
fn test_cache_error_cardinality_mismatch() {
    let coords = ExprBuilder::<Point>::new("pose", 10);
    let distances = coords
        .select(&[0, 1, 2])
        .unwrap()
        .to(&coords.select(&[3, 4, 5]).unwrap(), false)
        .unwrap()
        .magnitude(); // cardinality 3

    let result = concatenate![
        &distances.cache("d"),
        &cached_scalar("d", 5).reduce_min(true), // wrong cardinality: 5 vs 3
    ];
    let err = result.compile().unwrap_err();
    let msg = format!("{err:?}");
    assert!(
        msg.contains("d"),
        "Error should mention the cache name: {msg}"
    );
}

#[test]
fn test_cache_error_dimensionality_mismatch() {
    let coords = ExprBuilder::<Point>::new("pose", 10);
    let vec = coords
        .select(&[0, 1, 2])
        .unwrap()
        .to(&coords.select(&[3, 4, 5]).unwrap(), false)
        .unwrap(); // Vector (dim=2), cardinality 3

    let result = concatenate![
        &vec.cache("v").magnitude(),
        &cached_scalar("v", 3).reduce_min(true), // wrong: scalar expects dim=1, but "v" is dim=2
    ];
    let err = result.compile().unwrap_err();
    let msg = format!("{err:?}");
    assert!(
        msg.contains("v"),
        "Error should mention the cache name: {msg}"
    );
}

#[test]
fn test_cache_error_circular() {
    // A depends on B, B depends on A — should fail at compile time
    let result = concatenate![
        &cached_scalar("a", 3).cache("b"),
        &cached_scalar("b", 3).cache("a"),
    ];
    // The cycle is detected either as a circular dependency or as a missing/mismatched cache.
    // Either way, compile() must fail.
    assert!(result.compile().is_err());
}

#[test]
fn a_fill_above_a_cache_reaches_the_program_of_the_cache() {
    let data = make_test_data(8, 4);
    let inputs = InputData::new().add("pose", data.view()).expect("add");

    let pose = ExprBuilder::<Point>::new("pose", 4);
    let anchor = ExprBuilder::<Point>::new("pose", 4)
        .select(&[0])
        .expect("select");
    let base = pose.to(&anchor, true).expect("to").magnitude();

    let uncached = base
        .shift(&[-1], BroadcastMode::ElementWise)
        .expect("shift")
        .finalize_shift(FillMode::Edge)
        .compile()
        .expect("compile uncached")
        .compute(&inputs, None)
        .expect("compute");

    let cached = base
        .cache("c")
        .shift(&[-1], BroadcastMode::ElementWise)
        .expect("shift")
        .finalize_shift(FillMode::Edge)
        .compile()
        .expect("compile cached")
        .compute(&inputs, None)
        .expect("compute");

    // t = 0 is exactly where a dropped fill leaks NaN.
    for k in 0..uncached.shape()[1] {
        assert!(
            (uncached[[0, k, 0]] - cached[[0, k, 0]]).abs() < EPSILON,
            "boundary row differs at k={k}: {} vs {}",
            uncached[[0, k, 0]],
            cached[[0, k, 0]],
        );
    }
}

/// One offset, two fills, one definition: a run each, and no conflict.
///
/// Both legs read the same cache at the same accumulated offset and want
/// different boundary values out of it. The fill is part of the materialization
/// key, so the buffer holds a run per fill and each leg draws from its own —
/// down to the boundary row, where the two fills are the only thing that
/// distinguishes them.
#[test]
fn one_cache_read_at_one_offset_under_two_fills_gives_each_its_own_values() {
    let data = make_test_data(8, 4);
    let inputs = InputData::new().add("pose", data.view()).expect("add");

    let pose = ExprBuilder::<Point>::new("pose", 4);
    let anchor = ExprBuilder::<Point>::new("pose", 4)
        .select(&[0])
        .expect("select");

    let build = |cache: bool| {
        let base = pose.to(&anchor, true).expect("to").magnitude();
        let base = if cache { base.cache("c") } else { base };
        let shifted = base
            .shift(&[-1], BroadcastMode::ElementWise)
            .expect("shift");
        concatenate([
            &shifted.finalize_shift(FillMode::Edge),
            &shifted.finalize_shift(FillMode::Constant(0.0)),
        ])
        .compile()
        .expect("one cache serves both fills")
    };

    let cached = build(true);
    let uncached = build(false);
    assert_eq!(cached.num_features(), uncached.num_features());

    let expected = uncached.compute(&inputs, None).expect("compute");
    let actual = cached.compute(&inputs, None).expect("compute");
    for ((t, k, d), value) in expected.indexed_iter() {
        assert!(
            (value - actual[[t, k, d]]).abs() < EPSILON,
            "cached and uncached differ at ({t}, {k}, {d}): {value} vs {}",
            actual[[t, k, d]],
        );
    }

    // t = 0 is the only row where the two fills differ, so a buffer that
    // silently gave both legs one run would still match the comparison above.
    let width = cached.num_features() / 2;
    for k in 0..width {
        assert!(
            actual[[0, width + k, 0]].abs() < EPSILON,
            "the constant leg must read 0.0 at t = 0, got {}",
            actual[[0, width + k, 0]],
        );
    }
    assert!(
        (1..width).any(|k| (actual[[0, k, 0]] - actual[[0, width + k, 0]]).abs() > EPSILON),
        "the edge leg must clamp rather than take the other leg's constant",
    );
}

#[test]
fn shifting_a_cached_expression_does_not_collide_on_the_name() {
    let pose = ExprBuilder::<Point>::new("pose", 4);
    let anchor = ExprBuilder::<Point>::new("pose", 4)
        .select(&[0])
        .expect("select");
    let cached = pose.to(&anchor, true).expect("to").magnitude().cache("c");

    let shifted = cached
        .shift(&[-1], BroadcastMode::ElementWise)
        .expect("shift")
        .finalize_shift(FillMode::Edge);
    // Several offsets too, so the buffer holds the union of what the three
    // readers ask for rather than one reader's share.
    let shifted_many = cached
        .shift(&[-3, -1, 2], BroadcastMode::Cross)
        .expect("shift")
        .finalize_shift(FillMode::Edge);

    let kernel = concatenate([&cached, &shifted, &shifted_many])
        .compile()
        .expect("shifting a cached expression must not report a duplicate name");

    // One definition serving three readers must not change what is computed:
    // the same expression built without the cache must produce identical
    // values.
    let data = make_test_data(8, 4);
    let inputs = InputData::new().add("pose", data.view()).expect("add");
    let base = pose.to(&anchor, true).expect("to").magnitude();
    let bare_shifted = base
        .shift(&[-1], BroadcastMode::ElementWise)
        .expect("shift")
        .finalize_shift(FillMode::Edge);
    let bare_shifted_many = base
        .shift(&[-3, -1, 2], BroadcastMode::Cross)
        .expect("shift")
        .finalize_shift(FillMode::Edge);
    let expected = concatenate([&base, &bare_shifted, &bare_shifted_many])
        .compile()
        .expect("compile uncached")
        .compute(&inputs, None)
        .expect("compute");
    let actual = kernel.compute(&inputs, None).expect("compute");
    for ((t, k, d), value) in expected.indexed_iter() {
        assert!(
            (value - actual[[t, k, d]]).abs() < EPSILON,
            "cached and uncached differ at ({t}, {k}, {d})",
        );
    }
}

/// The broadcast mode belongs to the reader, not to the buffer.
///
/// The same four offsets under `ElementWise` and under `Cross` are two readings
/// of one cache with two cardinalities, 4 against 16. Both draw on the same
/// four materialized offsets, so the buffer is the same either way and the
/// widths differ only in what the offset axis above each read does with them.
#[test]
fn one_cache_shifted_two_ways_gives_each_mode_its_own_width() {
    // Two full-width sources, paired element-wise, so the cached body is four
    // features wide and four element-wise offsets pair with it one for one.
    let pose = ExprBuilder::<Point>::new("pose", 4);
    let other = ExprBuilder::<Point>::new("other", 4);
    let cached = pose.to(&other, false).expect("to").magnitude().cache("c");

    // ElementWise takes one offset per feature and stays at 4; Cross takes the
    // same four offsets and produces 4 x 4.
    let offsets = [-4, -3, -2, -1];
    let element_wise = cached
        .shift(&offsets, BroadcastMode::ElementWise)
        .expect("shift element-wise")
        .finalize_shift(FillMode::Edge);
    let cross = cached
        .shift(&offsets, BroadcastMode::Cross)
        .expect("shift cross")
        .finalize_shift(FillMode::Edge);

    let kernel = concatenate([&element_wise, &cross])
        .compile()
        .expect("one cache serves both modes");

    assert_eq!(
        kernel.num_features(),
        4 + 16,
        "element-wise contributes 4 features and cross 4 x 4",
    );
}

#[test]
fn an_offset_reaching_a_cache_reaches_the_cache_it_reads() {
    let data = make_test_data(8, 4);
    let inputs = InputData::new().add("pose", data.view()).expect("add");
    let pose = ExprBuilder::<Point>::new("pose", 4);
    let anchor = ExprBuilder::<Point>::new("pose", 4)
        .select(&[0])
        .expect("select");
    let inner = pose
        .to(&anchor, true)
        .expect("to")
        .magnitude()
        .cache("inner");
    let outer = cached_scalar("inner", 4).reduce_min(true).cache("outer");

    let shifted = outer
        .shift(&[-1], BroadcastMode::ElementWise)
        .expect("shift");

    // The shifted subtree reaches a `CacheLoad`, so the offset has to reach the
    // definition that `CacheLoad` names. Against the same expression written
    // without caches: anything the propagation misses shows up as values, not
    // as an error.
    let kernel = concatenate([&inner, &shifted.finalize_shift(FillMode::Edge)])
        .compile()
        .expect("a shifted cache over a cache compiles");

    let bare_outer = pose
        .to(&anchor, true)
        .expect("to")
        .magnitude()
        .reduce_min(true);
    let bare_shifted = bare_outer
        .shift(&[-1], BroadcastMode::ElementWise)
        .expect("shift")
        .finalize_shift(FillMode::Edge);
    let expected = concatenate([
        &pose.to(&anchor, true).expect("to").magnitude(),
        &bare_shifted,
    ])
    .compile()
    .expect("compile uncached")
    .compute(&inputs, None)
    .expect("compute");
    let actual = kernel.compute(&inputs, None).expect("compute");
    for ((t, k, d), value) in expected.indexed_iter() {
        assert!(
            (value - actual[[t, k, d]]).abs() < EPSILON,
            "cache over cache differs from uncached at ({t}, {k}, {d}): {value} vs {}",
            actual[[t, k, d]],
        );
    }
}

/// A cache of three features, referred to as five through each of the six
/// doors.
///
/// The door name is the only part of the sentence that varies across the six,
/// so a report that names one fixed door fails five of them.
#[test]
fn a_cardinality_mismatch_names_the_door_the_reference_came_through() {
    let point = ExprBuilder::<Point>::new("keypoints", 3).cache("c");
    let vector = ExprBuilder::<Vector>::new("edges", 3).cache("c");
    let scalar = ExprBuilder::<Scalar>::new("values", 3).cache("c");
    let static_point = StaticPoint::new("reference", 3).cache("c");
    let static_vector = StaticVector::new("axes", 3).cache("c");
    let static_scalar = StaticScalar::new("sizes", 3).cache("c");

    let cases = [
        (
            "cached_scalar",
            concatenate([&scalar, &cached_scalar("c", 5)])
                .compile()
                .unwrap_err(),
        ),
        (
            "cached_vector",
            concatenate([&vector.magnitude(), &cached_vector("c", 5).magnitude()])
                .compile()
                .unwrap_err(),
        ),
        (
            "cached_point",
            concatenate([&point.flatten(), &cached_point("c", 5).flatten()])
                .compile()
                .unwrap_err(),
        ),
        (
            "cached_static_scalar",
            concatenate_static([&static_scalar, &cached_static_scalar("c", 5)])
                .compile()
                .unwrap_err(),
        ),
        (
            "cached_static_vector",
            concatenate_static([
                &static_vector.magnitude(),
                &cached_static_vector("c", 5).magnitude(),
            ])
            .compile()
            .unwrap_err(),
        ),
        (
            "cached_static_point",
            concatenate_static([
                &static_point.flatten(),
                &cached_static_point("c", 5).flatten(),
            ])
            .compile()
            .unwrap_err(),
        ),
    ];

    for (door, error) in cases {
        assert_eq!(
            error.to_string(),
            format!(
                "Cache 'c' has cardinality 3 (from .cache()), \
                 but {door}(\"c\", 5) specifies cardinality 5."
            )
        );
    }
}

/// A cache read at the width the other half of the grid stores, once through
/// each of the six doors.
///
/// Each scalar door meets a cache of vectors and each point or vector door a
/// cache of scalars, so the reported door is the one the reference was written
/// through.
#[test]
fn a_dimensionality_mismatch_names_the_door_the_reference_came_through() {
    let vector = ExprBuilder::<Vector>::new("edges", 3).cache("c");
    let scalar = ExprBuilder::<Scalar>::new("values", 3).cache("c");
    let static_vector = StaticVector::new("axes", 3).cache("c");
    let static_scalar = StaticScalar::new("sizes", 3).cache("c");

    let cases = [
        (
            "cached_scalar",
            2,
            1,
            concatenate([&vector.magnitude(), &cached_scalar("c", 3)])
                .compile()
                .unwrap_err(),
        ),
        (
            "cached_vector",
            1,
            2,
            concatenate([&scalar, &cached_vector("c", 3).magnitude()])
                .compile()
                .unwrap_err(),
        ),
        (
            "cached_point",
            1,
            2,
            concatenate([&scalar, &cached_point("c", 3).flatten()])
                .compile()
                .unwrap_err(),
        ),
        (
            "cached_static_scalar",
            2,
            1,
            concatenate_static([&static_vector.magnitude(), &cached_static_scalar("c", 3)])
                .compile()
                .unwrap_err(),
        ),
        (
            "cached_static_vector",
            1,
            2,
            concatenate_static([&static_scalar, &cached_static_vector("c", 3).magnitude()])
                .compile()
                .unwrap_err(),
        ),
        (
            "cached_static_point",
            1,
            2,
            concatenate_static([&static_scalar, &cached_static_point("c", 3).flatten()])
                .compile()
                .unwrap_err(),
        ),
    ];

    for (door, stored, read_at, error) in cases {
        assert_eq!(
            error.to_string(),
            format!(
                "Cache 'c' has dimensionality {stored} \
                 but {door} expects dimensionality {read_at}."
            )
        );
    }
}
