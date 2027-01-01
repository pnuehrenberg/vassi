//! Integration tests for the explicit caching mechanism.
//!
//! These tests exercise the full pipeline: builder API -> compile -> compute -> verify output.

mod common;

use approx::assert_relative_eq;
use ndarray::{Array2, Array3, ArrayView2, Axis, array};
use postural_features::builder::{
    ExprBuilder, StaticPoint, cached_scalar, cached_static_scalar, cached_vector,
};
use postural_features::concatenate;
use postural_features::prelude::*;

fn make_cache_test_data() -> Array3<f64> {
    // 5 timesteps, 4 points, 2 coordinates
    array![
        [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [3.0, 4.0]],
        [[1.0, 1.0], [2.0, 1.0], [1.0, 2.0], [4.0, 5.0]],
        [[2.0, 2.0], [3.0, 2.0], [2.0, 3.0], [5.0, 6.0]],
        [[3.0, 3.0], [4.0, 3.0], [3.0, 4.0], [6.0, 7.0]],
        [[4.0, 4.0], [5.0, 4.0], [4.0, 5.0], [7.0, 8.0]],
    ]
}

/// Test: basic scalar cache matches non-cached computation.
///
/// Cache magnitude, then load from cache. Both should produce identical results.
#[test]
fn test_cache_basic_scalar() {
    let data = make_cache_test_data();
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    // Non-cached: distance from each point to point 0
    let pts = ExprBuilder::<Point>::new("pose", 4);
    let target = ExprBuilder::<Point>::new("pose", 4).select(&[0]).unwrap();
    let mag_no_cache = pts.to(&target, true).unwrap().magnitude();
    let kernel_no_cache = mag_no_cache.compile().unwrap();
    let result_no_cache = kernel_no_cache.compute(&inputs, None).unwrap();

    // Cached: same computation with .cache() + cached_scalar()
    let pts2 = ExprBuilder::<Point>::new("pose", 4);
    let target2 = ExprBuilder::<Point>::new("pose", 4).select(&[0]).unwrap();
    let mag_cached = pts2.to(&target2, true).unwrap().magnitude().cache("m");

    // Use the cached value: just load from cache
    let from_cache = cached_scalar("m", 4);

    // Concatenate cache def + cache load so both are in the AST
    let result_expr = concatenate!(&mag_cached, &from_cache);
    let kernel_cached = result_expr.compile().unwrap();
    let result_cached = kernel_cached.compute(&inputs, None).unwrap();

    // Output shape: (5, 8, 1) — 4 from cache def + 4 from cache load
    assert_eq!(result_cached.shape(), &[5, 8, 1]);

    // First 4 features (cache def) should match non-cached
    for t in 0..5 {
        for k in 0..4 {
            assert_relative_eq!(
                result_cached[[t, k, 0]],
                result_no_cache[[t, k, 0]],
                epsilon = 1e-10,
            );
        }
    }

    // Last 4 features (cache load) should also match non-cached
    for t in 0..5 {
        for k in 0..4 {
            assert_relative_eq!(
                result_cached[[t, 4 + k, 0]],
                result_no_cache[[t, k, 0]],
                epsilon = 1e-10,
            );
        }
    }
}

/// Test: cache a vector expression, reference via cached_vector().
///
/// This tests that vector cache load correctly returns (x, y) pairs.
/// We cache displacement vectors and verify their magnitude matches
/// a non-cached computation of the same displacement's magnitude.
#[test]
fn test_cache_basic_vector() {
    let data = make_cache_test_data();
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    // Non-cached: magnitude of displacement from each point to point 0
    let pts = ExprBuilder::<Point>::new("pose", 4);
    let target = ExprBuilder::<Point>::new("pose", 4).select(&[0]).unwrap();
    let mag_no_cache = pts.to(&target, true).unwrap().magnitude();
    let kernel_no_cache = mag_no_cache.compile().unwrap();
    let result_no_cache = kernel_no_cache.compute(&inputs, None).unwrap();

    // Cached: cache the displacement vector, then take magnitude of cached vector
    let pts2 = ExprBuilder::<Point>::new("pose", 4);
    let target2 = ExprBuilder::<Point>::new("pose", 4).select(&[0]).unwrap();
    let disp_cached = pts2.to(&target2, true).unwrap().cache("disp");
    let from_cache_mag = cached_vector("disp", 4).magnitude();

    // Concatenate cache def magnitude + cache load magnitude (both scalar)
    let cache_def_mag = disp_cached.magnitude();
    let result_expr = concatenate![&cache_def_mag, &from_cache_mag];
    let kernel_cached = result_expr.compile().unwrap();
    let result_cached = kernel_cached.compute(&inputs, None).unwrap();

    // Output shape: (5, 8, 1) — 4 from cache def mag + 4 from cache load mag
    assert_eq!(result_cached.shape(), &[5, 8, 1]);

    // First 4 features (cache def magnitude) should match non-cached
    for t in 0..5 {
        for k in 0..4 {
            assert_relative_eq!(
                result_cached[[t, k, 0]],
                result_no_cache[[t, k, 0]],
                epsilon = 1e-10,
            );
        }
    }

    // Last 4 features (cache load magnitude) should also match
    for t in 0..5 {
        for k in 0..4 {
            assert_relative_eq!(
                result_cached[[t, 4 + k, 0]],
                result_no_cache[[t, k, 0]],
                epsilon = 1e-10,
            );
        }
    }
}

/// Test: cache with reductions (the primary use case).
///
/// Cache speed, then compute min/max reductions on the cached value.
#[test]
fn test_cache_with_reductions() {
    let data = make_cache_test_data();
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    let pts = ExprBuilder::<Point>::new("pose", 4)
        .select(&[1, 2, 3])
        .unwrap();
    let pts_prev = pts.shift(&[-1], BroadcastMode::ElementWise).unwrap();
    let speed = pts_prev
        .to(&pts, false)
        .unwrap()
        .magnitude()
        .finalize_shift(FillMode::Edge)
        .cache("s");

    let result_expr = concatenate![
        &speed,
        &cached_scalar("s", 3).reduce_min(true),
        &cached_scalar("s", 3).reduce_max(true)
    ];

    let kernel = result_expr.compile().unwrap();
    let result = kernel.compute(&inputs, None).unwrap();

    // Output shape: (5 timesteps, 3 + 1 + 1 = 5 features, 1 dim)
    assert_eq!(result.shape(), &[5, 5, 1]);

    // Verify that min <= all speeds and max >= all speeds for each timestep
    for t in 0..5 {
        let speed_0 = result[[t, 0, 0]];
        let speed_1 = result[[t, 1, 0]];
        let speed_2 = result[[t, 2, 0]];
        let min_val = result[[t, 3, 0]];
        let max_val = result[[t, 4, 0]];

        if !speed_0.is_nan() && !speed_1.is_nan() && !speed_2.is_nan() {
            assert!(
                min_val <= speed_0 + 1e-10,
                "t={t}: min {min_val} > speed_0 {speed_0}"
            );
            assert!(
                min_val <= speed_1 + 1e-10,
                "t={t}: min {min_val} > speed_1 {speed_1}"
            );
            assert!(
                min_val <= speed_2 + 1e-10,
                "t={t}: min {min_val} > speed_2 {speed_2}"
            );

            assert!(
                max_val >= speed_0 - 1e-10,
                "t={t}: max {max_val} < speed_0 {speed_0}"
            );
            assert!(
                max_val >= speed_1 - 1e-10,
                "t={t}: max {max_val} < speed_1 {speed_1}"
            );
            assert!(
                max_val >= speed_2 - 1e-10,
                "t={t}: max {max_val} < speed_2 {speed_2}"
            );
        }
    }
}

/// Test: forward reference — cached_scalar() appears before .cache() in concatenation.
///
/// The topological sort in compile_with_caches handles this correctly.
#[test]
fn test_cache_forward_reference() {
    let data = make_cache_test_data();
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    // Forward reference: use cached_scalar before defining the cache
    let from_cache = cached_scalar("m", 4).reduce_min(true);

    let pts = ExprBuilder::<Point>::new("pose", 4);
    let target = ExprBuilder::<Point>::new("pose", 4).select(&[0]).unwrap();
    let cache_def = pts.to(&target, true).unwrap().magnitude().cache("m");

    // Concatenate: forward ref first, cache def second
    let result_expr = concatenate![&from_cache, &cache_def];

    let kernel = result_expr.compile().unwrap();
    let result = kernel.compute(&inputs, None).unwrap();

    // Should produce (1 + 4 = 5) features: min + 4 magnitudes
    assert_eq!(result.shape(), &[5, 5, 1]);
}

/// Test: an expression without a cache compiles and gives the known values.
#[test]
fn test_expression_without_cache() {
    let data = make_cache_test_data();
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    let pts = ExprBuilder::<Point>::new("pose", 4);
    let target = ExprBuilder::<Point>::new("pose", 4).select(&[0]).unwrap();
    let mag = pts.to(&target, true).unwrap().magnitude();

    let kernel = mag.compile().unwrap();
    let result = kernel.compute(&inputs, None).unwrap();

    assert_eq!(result.shape(), &[5, 4, 1]);

    // Verify known value: t=0, k=3: distance from (3,4) to (0,0) = 5.0
    assert_relative_eq!(result[[0, 3, 0]], 5.0, epsilon = 1e-10);
}

/// Test: cache in static kernel context.
///
/// Static caches use StaticKernel::with_caches() and the same
/// execute_all mechanism, but without the temporal dimension.
#[test]
fn test_cache_static_kernel() {
    let ref_data = ndarray::array![[1.0, 0.0], [0.0, 1.0], [3.0, 4.0]];
    let origin_data = ndarray::array![[0.0, 0.0]];

    let inputs = InputData::new()
        .add_static("ref", ref_data.view())
        .unwrap()
        .add_static("origin", origin_data.view())
        .unwrap();

    // Non-cached
    let sp = StaticPoint::new("ref", 3);
    let origin = StaticPoint::new("origin", 1);
    let dist_no_cache = sp.to(&origin, true).unwrap().magnitude();
    let kernel_no_cache = dist_no_cache.compile().unwrap();
    let result_no_cache = kernel_no_cache.compute(&inputs).unwrap();

    // Cached
    let sp2 = StaticPoint::new("ref", 3);
    let origin2 = StaticPoint::new("origin", 1);
    let dist_cached = sp2.to(&origin2, true).unwrap().magnitude().cache("d");
    let from_cache = cached_static_scalar("d", 3);

    let result_expr = concatenate_static([&dist_cached, &from_cache]);
    let kernel_cached = result_expr.compile().unwrap();
    let result_cached = kernel_cached.compute(&inputs).unwrap();

    // Cached output should be (3 + 3 = 6) features
    assert_eq!(result_cached.shape(), &[6, 1]);

    // First 3 features (from cache def) should match non-cached
    for k in 0..3 {
        assert_relative_eq!(
            result_cached[[k, 0]],
            result_no_cache[[k, 0]],
            epsilon = 1e-10,
        );
    }

    // Last 3 features (from cache load) should also match
    for k in 0..3 {
        assert_relative_eq!(
            result_cached[[3 + k, 0]],
            result_no_cache[[k, 0]],
            epsilon = 1e-10,
        );
    }
}

/// The displacements of this many points to each other have more values than the 2 MiB
/// stack of a thread has room for.
const WIDE: usize = 363;

/// Points on a line through the origin. Their distance to each other grows with `scale`.
fn points_on_a_line(scale: f64) -> Array2<f64> {
    Array2::from_shape_fn((WIDE, 2), |(point, axis)| {
        scale * point as f64 * [3.0, 4.0][axis]
    })
}

fn assert_distances_on_a_line(distances: ArrayView2<'_, f64>, scale: f64) {
    for (k, distance) in distances.iter().enumerate() {
        let points = (k / WIDE).abs_diff(k % WIDE);
        assert_eq!(*distance, 5.0 * scale * points as f64, "feature {k}");
    }
}

/// Every timestamp has other values. Threads that share a buffer would mix them.
#[test]
fn a_cache_can_be_larger_than_the_stack_of_a_thread() {
    let scales = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let rows = scales.map(points_on_a_line);
    let data = ndarray::stack(Axis(0), &rows.each_ref().map(|row| row.view())).unwrap();
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    let pose = ExprBuilder::<Point>::new("pose", WIDE);
    let displacements = pose.to(&pose, true).unwrap().cache("displacements");
    let kernel = displacements.magnitude().compile().unwrap();

    let result = kernel.compute(&inputs, None).unwrap();
    for (distances, scale) in result.outer_iter().zip(scales) {
        assert_distances_on_a_line(distances, scale);
    }
}

#[test]
fn a_cache_of_a_static_kernel_can_be_larger_than_the_stack_of_a_thread() {
    let data = points_on_a_line(1.0);
    let inputs = InputData::new().add_static("pose", data.view()).unwrap();

    let pose = StaticPoint::new("pose", WIDE);
    let displacements = pose.to(&pose, true).unwrap().cache("displacements");
    let kernel = displacements.magnitude().compile().unwrap();

    assert_distances_on_a_line(kernel.compute(&inputs).unwrap().view(), 1.0);
}
