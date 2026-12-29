mod common;

use std::collections::BTreeMap;
use std::sync::Arc;

use ::trajectory::*;
use columnar_store::*;
use containers::{
    Annotated, ComputeKernel, Dataset, Dyad, ElementIterable, Error, Extractor, Group, Id,
    Individual, KernelExtractor, ScopedSources, ScopedStaticSources, SourceScope,
};
use ndarray::{Array2, Array3, ArrayD, ShapeBuilder};
use postural_features::concatenate;
use postural_features::prelude::*;

// Explicit imports to resolve ambiguities between the glob-imported preludes:
// columnar_store::Schema versus trajectory::Schema, and columnar_store::Scalar
// (a column shape) versus the geometric type of the same name.
use ::trajectory::Schema;
use postural_features::prelude::Scalar;

// ---------------------------------------------------------------------------
// Test helper
// ---------------------------------------------------------------------------

/// Create a trajectory with timestamps `start..=stop` carrying one column of
/// each temporal source shape.
///
/// `"keypoints"` is `(T, N, 2)`, where keypoint k at time t holds
/// `x = k as f64, y = t as f64`. `"speeds"` is `(T, N)`, holding
/// `k as f64 * 100.0 + t as f64`. `"padded"` is `(T, N, 1)`, the shape no
/// source position accepts, holding `t as f64`.
fn make_keypoint_trajectory(
    start: i64,
    stop: i64,
    n_keypoints: usize,
) -> TrajectoryView<Quantized> {
    let timestamps: Vec<f64> = (start..=stop).map(|t| t as f64).collect();
    let n = timestamps.len();
    let mut kp_data = Vec::with_capacity(n * n_keypoints * 2);
    let mut speed_data = Vec::with_capacity(n * n_keypoints);
    let mut padded_data = Vec::with_capacity(n * n_keypoints);
    for t in start..=stop {
        for k in 0..n_keypoints {
            kp_data.push(k as f64); // x
            kp_data.push(t as f64); // y
            speed_data.push(k as f64 * 100.0 + t as f64);
            padded_data.push(t as f64);
        }
    }

    let schema = Arc::new(
        Schema::new()
            .column("timestamp", DType::F64, ColumnShape::Scalar)
            .expect("schema")
            .column("x", DType::F64, ColumnShape::Scalar)
            .expect("schema")
            .column(
                "keypoints",
                DType::F64,
                ColumnShape::Fixed(vec![n_keypoints, 2]),
            )
            .expect("schema")
            .column("speeds", DType::F64, ColumnShape::Fixed(vec![n_keypoints]))
            .expect("schema")
            .column(
                "padded",
                DType::F64,
                ColumnShape::Fixed(vec![n_keypoints, 1]),
            )
            .expect("schema")
            .timestamp_key("timestamp")
            .expect("schema")
            .timestep(Timestep::Integer(1))
            .expect("schema"),
    );
    let xs: Vec<f64> = timestamps.iter().map(|t| t * 10.0).collect();
    let ts_col = ColumnBuffer::from_vec(timestamps)
        .into_column(ndarray::IxDyn(&[n]))
        .expect("ts column");
    let x_col = ColumnBuffer::from_vec(xs)
        .into_column(ndarray::IxDyn(&[n]))
        .expect("x column");
    let kp_col = ColumnBuffer::from_vec(kp_data)
        .into_column(ndarray::IxDyn(&[n, n_keypoints, 2]))
        .expect("kp column");
    let speed_col = ColumnBuffer::from_vec(speed_data)
        .into_column(ndarray::IxDyn(&[n, n_keypoints]))
        .expect("speeds column");
    let padded_col = ColumnBuffer::from_vec(padded_data)
        .into_column(ndarray::IxDyn(&[n, n_keypoints, 1]))
        .expect("padded column");
    let store = Arc::new(
        DataStore::new(schema.store_schema().clone())
            .with_column("timestamp", ts_col)
            .expect("add timestamp column")
            .with_column("x", x_col)
            .expect("add x column")
            .with_column("keypoints", kp_col)
            .expect("add keypoints column")
            .with_column("speeds", speed_col)
            .expect("add speeds column")
            .with_column("padded", padded_col)
            .expect("add padded column"),
    );
    let view = CollectionView::new(store);
    let tv = TimestampedView::new(view, schema).expect("timestamped view");
    TrajectoryView::new(tv.sort().expect("sort"))
        .quantize()
        .expect("quantize")
}

#[test]
fn individual_flatten_kernel() {
    let n_kp: usize = 3;
    let pose = ExprBuilder::<Point>::new("pose", n_kp);
    let kernel = pose.flatten().compile().unwrap();

    // flatten() on Point(N) produces N*2 scalar features with dimensionality 1.
    assert_eq!(kernel.num_features(), n_kp * 2);
    assert_eq!(kernel.dimensionality(), 1);

    let mut actor_sources = BTreeMap::new();
    actor_sources.insert("keypoints".to_string(), "pose".to_string());

    let extractor = KernelExtractor::new(
        ComputeKernel::Raw(Arc::new(kernel)),
        actor_sources,
        None,
        None,
        None,
    )
    .unwrap();

    let nf = Extractor::<Individual>::num_features(&extractor);
    assert_eq!(nf, n_kp * 2); // K * D

    let start = 0_i64;
    let stop = 9_i64;
    let traj = make_keypoint_trajectory(start, stop, n_kp);
    let ind = Individual::new(traj);

    let indices = vec![0, 2, 4];
    let mut out = Array2::zeros((indices.len(), nf));
    extractor.extract(&ind, &indices, &mut out.view_mut());

    // At index i, time = start + i.
    // For keypoint k: x = k, y = start + index.
    // Flattened order: [kp0_x, kp0_y, kp1_x, kp1_y, kp2_x, kp2_y]
    for (row, &idx) in indices.iter().enumerate() {
        let t = start + idx as i64;
        for k in 0..n_kp {
            let x_col = k * 2;
            let y_col = k * 2 + 1;
            assert!(
                (out[[row, x_col]] - k as f64).abs() < 1e-10,
                "row={row}, k={k}, x: expected {}, got {}",
                k as f64,
                out[[row, x_col]]
            );
            assert!(
                (out[[row, y_col]] - t as f64).abs() < 1e-10,
                "row={row}, k={k}, y: expected {}, got {}",
                t as f64,
                out[[row, y_col]]
            );
        }
    }
}

#[test]
fn dyad_concatenate_kernel() {
    let n_kp: usize = 2;
    let actor = ExprBuilder::<Point>::new("actor_pose", n_kp);
    let recipient = ExprBuilder::<Point>::new("recipient_pose", n_kp);
    let kernel = concatenate!(&actor.flatten(), &recipient.flatten())
        .compile()
        .unwrap();

    // Two flatten(Point(N)) concatenated: (N*2 + N*2) scalar features, dimensionality 1.
    assert_eq!(kernel.num_features(), n_kp * 2 * 2);
    assert_eq!(kernel.dimensionality(), 1);

    let mut actor_sources = BTreeMap::new();
    actor_sources.insert("keypoints".to_string(), "actor_pose".to_string());
    let mut recipient_sources = BTreeMap::new();
    recipient_sources.insert("keypoints".to_string(), "recipient_pose".to_string());

    let extractor = KernelExtractor::for_dyad(
        ComputeKernel::Raw(Arc::new(kernel)),
        actor_sources,
        recipient_sources,
        None,
        None,
        None,
    )
    .unwrap();

    let nf = Extractor::<Dyad>::num_features(&extractor);
    // K * D = (N*2 + N*2) * 1 = N*4
    assert_eq!(nf, n_kp * 4);

    let traj_a = make_keypoint_trajectory(0, 9, n_kp);
    let traj_b = make_keypoint_trajectory(0, 9, n_kp);
    let dyad = Dyad::new(traj_a, traj_b);

    let indices = vec![0, 3, 7];
    let mut out = Array2::zeros((indices.len(), nf));
    extractor.extract(&dyad, &indices, &mut out.view_mut());

    // Both trajectories have the same data (same make_keypoint_trajectory args).
    // Output: [actor_kp0_x, actor_kp0_y, actor_kp1_x, actor_kp1_y,
    //          recip_kp0_x, recip_kp0_y, recip_kp1_x, recip_kp1_y]
    let half = n_kp * 2;
    for (row, &idx) in indices.iter().enumerate() {
        let t = idx as f64;
        for k in 0..n_kp {
            // Actor half
            assert!((out[[row, k * 2]] - k as f64).abs() < 1e-10);
            assert!((out[[row, k * 2 + 1]] - t).abs() < 1e-10);
            // Recipient half
            assert!((out[[row, half + k * 2]] - k as f64).abs() < 1e-10);
            assert!((out[[row, half + k * 2 + 1]] - t).abs() < 1e-10);
        }
    }
}

#[test]
fn missing_source() {
    let pose = ExprBuilder::<Point>::new("pose", 3);
    let kernel = pose.flatten().compile().unwrap();

    let result = KernelExtractor::new(
        ComputeKernel::Raw(Arc::new(kernel)),
        BTreeMap::new(), // empty source map
        None,
        None,
        None,
    );

    let err = result.err().expect("expected error");
    assert!(
        matches!(err, Error::UnresolvedSource { .. }),
        "expected UnresolvedSource, got {err}"
    );
}

#[test]
fn duplicate_source() {
    let a = ExprBuilder::<Point>::new("a", 2);
    let b = ExprBuilder::<Point>::new("b", 2);
    let kernel = concatenate!(&a.flatten(), &b.flatten()).compile().unwrap();

    let mut actor_sources = BTreeMap::new();
    actor_sources.insert("kp_actor".to_string(), "a".to_string());
    let mut recipient_sources = BTreeMap::new();
    recipient_sources.insert("kp_recip".to_string(), "a".to_string()); // duplicate value "a"

    let result = KernelExtractor::for_dyad(
        ComputeKernel::Raw(Arc::new(kernel)),
        actor_sources,
        recipient_sources,
        None,
        None,
        None,
    );

    let err = result.err().expect("expected error");
    assert!(
        matches!(err, Error::DuplicateSource { .. }),
        "expected DuplicateSource, got {err}"
    );
}

#[test]
fn within_map_duplicate_value() {
    let a = ExprBuilder::<Point>::new("pose", 2);
    let kernel = a.flatten().compile().unwrap();

    // Two trajectory columns mapping to the same kernel source "pose".
    let mut actor_sources = BTreeMap::new();
    actor_sources.insert("col_x".to_string(), "pose".to_string());
    actor_sources.insert("col_y".to_string(), "pose".to_string());

    let result = KernelExtractor::new(
        ComputeKernel::Raw(Arc::new(kernel)),
        actor_sources,
        None,
        None,
        None,
    );

    let err = result.err().expect("expected error");
    assert!(
        matches!(err, Error::DuplicateSource { .. }),
        "expected DuplicateSource, got {err}"
    );
}

#[test]
fn cross_map_duplicate_value() {
    let a = ExprBuilder::<Point>::new("pose", 2);
    let b = ExprBuilder::<Point>::new("other", 2);
    let kernel = concatenate!(&a.flatten(), &b.flatten()).compile().unwrap();

    // Different trajectory column keys, same kernel source value "pose" in both maps.
    let mut actor_sources = BTreeMap::new();
    actor_sources.insert("kp".to_string(), "pose".to_string());
    let mut recipient_sources = BTreeMap::new();
    recipient_sources.insert("kp_other".to_string(), "pose".to_string());

    let result = KernelExtractor::for_dyad(
        ComputeKernel::Raw(Arc::new(kernel)),
        actor_sources,
        recipient_sources,
        None,
        None,
        None,
    );

    let err = result.err().expect("expected error");
    assert!(
        matches!(err, Error::DuplicateSource { .. }),
        "expected DuplicateSource, got {err}"
    );
}

#[test]
fn duplicate_value_against_additional() {
    let n_kp: usize = 2;
    let a = ExprBuilder::<Point>::new("pose", n_kp);
    let b = ExprBuilder::<Point>::new("extra", n_kp);
    let kernel = concatenate!(&a.flatten(), &b.flatten()).compile().unwrap();

    // actor_sources value "pose" collides with additional_sources key "pose".
    let mut actor_sources = BTreeMap::new();
    actor_sources.insert("kp".to_string(), "pose".to_string());
    let mut additional = BTreeMap::new();
    additional.insert("pose".to_string(), make_known_array3(10, n_kp, 0.0));

    let result = KernelExtractor::new(
        ComputeKernel::Raw(Arc::new(kernel)),
        actor_sources,
        Some(additional),
        None,
        None,
    );

    let err = result.err().expect("expected error");
    assert!(
        matches!(err, Error::DuplicateSource { .. }),
        "expected DuplicateSource, got {err}"
    );
}

#[test]
fn duplicate_value_against_static() {
    let n_kp: usize = 2;
    let pose = ExprBuilder::<Point>::new("pose", n_kp);
    let reference = ExprBuilder::<Point, Unshifted, Static>::new("ref", n_kp);
    let kernel = concatenate!(&pose.flatten(), &reference.flatten())
        .compile()
        .unwrap();

    // actor_sources value "pose" collides with static_sources key "pose".
    let mut actor_sources = BTreeMap::new();
    actor_sources.insert("kp".to_string(), "pose".to_string());
    let mut static_srcs = BTreeMap::new();
    static_srcs.insert(
        "pose".to_string(),
        Arc::new(Array2::zeros((n_kp, 2)).into_dyn()),
    );

    let result = KernelExtractor::new(
        ComputeKernel::Raw(Arc::new(kernel)),
        actor_sources,
        None,
        Some(static_srcs),
        None,
    );

    let err = result.err().expect("expected error");
    assert!(
        matches!(err, Error::DuplicateSource { .. }),
        "expected DuplicateSource, got {err}"
    );
}

#[test]
fn additional_vs_static_collision() {
    let n_kp: usize = 2;
    let pose = ExprBuilder::<Point>::new("pose", n_kp);
    let extra = ExprBuilder::<Point>::new("extra", n_kp);
    let reference = ExprBuilder::<Point, Unshifted, Static>::new("extra_static", n_kp);
    let kernel = concatenate!(&pose.flatten(), &extra.flatten(), &reference.flatten())
        .compile()
        .unwrap();

    let mut actor_sources = BTreeMap::new();
    actor_sources.insert("kp".to_string(), "pose".to_string());
    let mut additional = BTreeMap::new();
    additional.insert("extra".to_string(), make_known_array3(10, n_kp, 0.0));
    let mut static_srcs = BTreeMap::new();
    static_srcs.insert(
        "extra".to_string(), // collision with additional key
        Arc::new(Array2::zeros((n_kp, 2)).into_dyn()),
    );

    let result = KernelExtractor::new(
        ComputeKernel::Raw(Arc::new(kernel)),
        actor_sources,
        Some(additional),
        Some(static_srcs),
        None,
    );

    let err = result.err().expect("expected error");
    assert!(
        matches!(err, Error::DuplicateSource { .. }),
        "expected DuplicateSource, got {err}"
    );
}

#[test]
fn same_trajectory_column_different_source_ok() {
    let n_kp: usize = 2;
    let a = ExprBuilder::<Point>::new("actor_pose", n_kp);
    let b = ExprBuilder::<Point>::new("recipient_pose", n_kp);
    let kernel = concatenate!(&a.flatten(), &b.flatten()).compile().unwrap();

    // Same trajectory column "keypoints" as key in both maps is fine --
    // they map to different kernel sources and read from different trajectories.
    let mut actor_sources = BTreeMap::new();
    actor_sources.insert("keypoints".to_string(), "actor_pose".to_string());
    let mut recipient_sources = BTreeMap::new();
    recipient_sources.insert("keypoints".to_string(), "recipient_pose".to_string());

    let result = KernelExtractor::for_dyad(
        ComputeKernel::Raw(Arc::new(kernel)),
        actor_sources,
        recipient_sources,
        None,
        None,
        None,
    );

    assert!(
        result.is_ok(),
        "same trajectory column in both maps should be fine"
    );
}

#[test]
fn incompatible_layout() {
    let pose = ExprBuilder::<Point>::new("pose", 3);
    let kernel = pose.flatten().compile().unwrap();

    let mut actor_sources = BTreeMap::new();
    actor_sources.insert("keypoints".to_string(), "pose".to_string());

    let result = KernelExtractor::new(
        ComputeKernel::Raw(Arc::new(kernel)),
        actor_sources,
        None,
        None,
        Some(MemoryLayout::Fortran), // incompatible with Raw
    );

    let err = result.err().expect("expected error");
    assert!(
        matches!(err, Error::IncompatibleLayout),
        "expected IncompatibleLayout, got {err}"
    );
}

#[test]
fn missing_static_source() {
    let n_kp: usize = 2;
    let temporal = ExprBuilder::<Point>::new("pose", n_kp);
    let static_expr = ExprBuilder::<Point, Unshifted, Static>::new("ref", n_kp);
    let kernel = concatenate!(&temporal.flatten(), &static_expr.flatten())
        .compile()
        .unwrap();

    // Verify the kernel actually requires a static source.
    assert!(
        kernel
            .required_static_sources()
            .contains(&"ref".to_string()),
        "kernel should require static source 'ref'"
    );

    let mut actor_sources = BTreeMap::new();
    actor_sources.insert("keypoints".to_string(), "pose".to_string());

    // Omit static_sources entirely.
    let result = KernelExtractor::new(
        ComputeKernel::Raw(Arc::new(kernel)),
        actor_sources,
        None,
        None, // no static sources
        None,
    );

    let err = result.err().expect("expected error");
    assert!(
        matches!(err, Error::UnresolvedSource { .. }),
        "expected UnresolvedSource for missing static source, got {err}"
    );
}

#[test]
fn empty_indices() {
    let n_kp: usize = 3;
    let pose = ExprBuilder::<Point>::new("pose", n_kp);
    let kernel = pose.flatten().compile().unwrap();

    let mut actor_sources = BTreeMap::new();
    actor_sources.insert("keypoints".to_string(), "pose".to_string());

    let extractor = KernelExtractor::new(
        ComputeKernel::Raw(Arc::new(kernel)),
        actor_sources,
        None,
        None,
        None,
    )
    .unwrap();

    let nf = Extractor::<Individual>::num_features(&extractor);
    let traj = make_keypoint_trajectory(0, 9, n_kp);
    let ind = Individual::new(traj);

    let mut out = Array2::zeros((0, nf));
    extractor.extract(&ind, &[], &mut out.view_mut());
    assert_eq!(out.shape(), &[0, n_kp * 2]);
}

#[test]
fn windowed_kernel_extractor() {
    let n_kp: usize = 2;
    let pose = ExprBuilder::<Point>::new("pose", n_kp);
    let kernel = pose.flatten().compile().unwrap();

    let raw_k = kernel.num_features(); // N*2 scalar features
    let _d = kernel.dimensionality(); // 1 (scalar)

    let aggregator = Arc::new(
        WindowAggregator::new(3, vec![Aggregation::Mean], Some(vec![(0.0, 1.0)])).unwrap(),
    );
    let wk = Arc::new(WindowedKernel::new(Arc::new(kernel), aggregator));

    // K * A * S where A=1 (Mean), S=1 (one slice), so windowed_k == raw_k.
    let windowed_k = wk.num_features();
    assert_eq!(windowed_k, raw_k);

    let mut actor_sources = BTreeMap::new();
    actor_sources.insert("keypoints".to_string(), "pose".to_string());

    let extractor = KernelExtractor::new(
        ComputeKernel::Windowed(wk),
        actor_sources,
        None,
        None,
        None, // default layout for windowed = Fortran
    )
    .unwrap();

    assert!(Extractor::<Individual>::fortran_output(&extractor));
    let nf = Extractor::<Individual>::num_features(&extractor);
    assert_eq!(nf, windowed_k); // K*A*S * D where D=1 for scalar

    let traj = make_keypoint_trajectory(0, 9, n_kp);
    let ind = Individual::new(traj);

    let indices = vec![1, 4, 7];
    let n = indices.len();
    let mut out = Array2::zeros((n, nf).f()); // Fortran order
    extractor.extract(&ind, &indices, &mut out.view_mut());

    assert_eq!(out.shape(), &[n, nf]);

    // With window_size=3 and Mean aggregation over the full window,
    // each output value is the mean of [t-1, t, t+1] for each feature.
    // For keypoint k: x = k (constant), y = t. So mean(y) = (t-1 + t + t+1)/3 = t.
    // mean(x) for keypoint k = k.
    for (row, &idx) in indices.iter().enumerate() {
        let t = idx as f64;
        for k in 0..n_kp {
            let x_col = k * 2;
            let y_col = k * 2 + 1;
            assert!(
                (out[[row, x_col]] - k as f64).abs() < 1e-10,
                "windowed row={row}, k={k}, x: expected {k}, got {}",
                out[[row, x_col]]
            );
            assert!(
                (out[[row, y_col]] - t).abs() < 1e-10,
                "windowed row={row}, k={k}, y: expected {t}, got {}",
                out[[row, y_col]]
            );
        }
    }
}

#[test]
fn windowed_kernel_c_layout() {
    let n_kp: usize = 2;
    let pose = ExprBuilder::<Point>::new("pose", n_kp);
    let kernel = pose.flatten().compile().unwrap();

    let aggregator = Arc::new(
        WindowAggregator::new(3, vec![Aggregation::Mean], Some(vec![(0.0, 1.0)])).unwrap(),
    );
    let wk = Arc::new(WindowedKernel::new(Arc::new(kernel), aggregator));

    let mut actor_sources = BTreeMap::new();
    actor_sources.insert("keypoints".to_string(), "pose".to_string());

    let extractor = KernelExtractor::new(
        ComputeKernel::Windowed(wk),
        actor_sources,
        None,
        None,
        Some(MemoryLayout::C),
    )
    .unwrap();

    assert!(!Extractor::<Individual>::fortran_output(&extractor));
    let nf = Extractor::<Individual>::num_features(&extractor);

    let traj = make_keypoint_trajectory(0, 9, n_kp);
    let ind = Individual::new(traj);

    let indices = vec![1, 4, 7];
    let n = indices.len();
    let mut out = Array2::zeros((n, nf)); // C order
    extractor.extract(&ind, &indices, &mut out.view_mut());

    // Values should match the Fortran-layout test.
    for (row, &idx) in indices.iter().enumerate() {
        let t = idx as f64;
        for k in 0..n_kp {
            let x_col = k * 2;
            let y_col = k * 2 + 1;
            assert!(
                (out[[row, x_col]] - k as f64).abs() < 1e-10,
                "C-layout row={row}, k={k}, x: expected {k}, got {}",
                out[[row, x_col]]
            );
            assert!(
                (out[[row, y_col]] - t).abs() < 1e-10,
                "C-layout row={row}, k={k}, y: expected {t}, got {}",
                out[[row, y_col]]
            );
        }
    }
}

#[test]
fn kernel_extractors_write_into_any_view() {
    let individual = Individual::new(common::make_trajectory(0, 9));
    for (name, extractor) in common::point_extractors(10) {
        common::assert_writes_into_any_view(name, &extractor, &individual, &[0, 3, 4, 9]);
    }
}

/// Component `d` of vector `k` is in column `2 * k + d` in C order, and in column
/// `k + d * n` in Fortran order, for `n` vectors.
#[test]
fn the_order_gives_the_columns_of_vectors() {
    let individual = Individual::new(make_keypoint_trajectory(0, 9, 1));
    let rows: Vec<usize> = (0..10).collect();
    let [fortran, c] = ["windowed vectors", "windowed vectors C"].map(|name| {
        let mut extractors = common::point_extractors(10).into_iter();
        let extractor = extractors.find(|(other, _)| *other == name);
        common::features(&extractor.expect("name").1, &individual, &rows)
    });
    let n = c.ncols() / 2;
    for k in 0..n {
        for d in 0..2 {
            assert_eq!(fortran.column(k + d * n), c.column(2 * k + d));
        }
    }
}

// ---------------------------------------------------------------------------
// SourceScope resolution
// ---------------------------------------------------------------------------

#[test]
fn scope_global() {
    let scope = SourceScope::Global(42);
    let actor = Id::I64(1);
    assert_eq!(scope.resolve(None, &actor, None).unwrap(), &42);
    assert_eq!(
        scope
            .resolve(Some(&Id::I64(999)), &actor, Some(&Id::I64(5)))
            .unwrap(),
        &42
    );
}

#[test]
fn scope_per_actor() {
    let mut map = BTreeMap::new();
    map.insert(Id::I64(1), 10);
    map.insert(Id::I64(2), 20);
    let scope = SourceScope::PerActor(map);

    assert_eq!(scope.resolve(None, &Id::I64(1), None).unwrap(), &10);
    assert_eq!(scope.resolve(None, &Id::I64(2), None).unwrap(), &20);
}

#[test]
fn scope_per_group_global() {
    let mut map = BTreeMap::new();
    map.insert(Id::I64(100), SourceScope::Global(42));
    let scope = SourceScope::PerGroup(map);

    assert_eq!(
        scope
            .resolve(Some(&Id::I64(100)), &Id::I64(1), None)
            .unwrap(),
        &42
    );
    assert_eq!(
        scope
            .resolve(Some(&Id::I64(100)), &Id::I64(99), None)
            .unwrap(),
        &42
    );
}

#[test]
fn scope_per_group_per_actor() {
    let mut inner = BTreeMap::new();
    inner.insert(Id::I64(1), 10);
    let mut map = BTreeMap::new();
    map.insert(Id::I64(100), SourceScope::PerActor(inner));
    let scope = SourceScope::PerGroup(map);

    assert_eq!(
        scope
            .resolve(Some(&Id::I64(100)), &Id::I64(1), None)
            .unwrap(),
        &10
    );
}

#[test]
fn scope_per_dyad() {
    let mut map = BTreeMap::new();
    map.insert((Id::I64(1), Id::I64(2)), 99);
    let scope = SourceScope::PerDyad(map);

    assert_eq!(
        scope.resolve(None, &Id::I64(1), Some(&Id::I64(2))).unwrap(),
        &99
    );
}

#[test]
fn scope_per_recipient() {
    let mut map = BTreeMap::new();
    map.insert(Id::I64(2), 77);
    let scope = SourceScope::PerRecipient(map);

    assert_eq!(
        scope
            .resolve(None, &Id::I64(999), Some(&Id::I64(2)))
            .unwrap(),
        &77
    );
}

#[test]
fn scope_per_group_per_dyad() {
    let mut dyad_map = BTreeMap::new();
    dyad_map.insert((Id::I64(1), Id::I64(2)), 55);
    let mut group_map = BTreeMap::new();
    group_map.insert(Id::I64(100), SourceScope::PerDyad(dyad_map));
    let scope = SourceScope::PerGroup(group_map);

    assert_eq!(
        scope
            .resolve(Some(&Id::I64(100)), &Id::I64(1), Some(&Id::I64(2)))
            .unwrap(),
        &55
    );
}

#[test]
fn scope_nested_per_group_rejects_nesting() {
    let mut inner_group = BTreeMap::new();
    inner_group.insert(Id::I64(200), SourceScope::Global(1));
    let mut outer_group = BTreeMap::new();
    outer_group.insert(Id::I64(100), SourceScope::PerGroup(inner_group));
    let scope: SourceScope<i32> = SourceScope::PerGroup(outer_group);

    let result = scope.resolve(Some(&Id::I64(100)), &Id::I64(1), None);
    assert!(result.is_err());
    assert!(
        matches!(result.unwrap_err(), Error::NestedPerGroup),
        "expected NestedPerGroup"
    );
}

#[test]
fn scope_resolve_missing_actor() {
    let mut map = BTreeMap::new();
    map.insert(Id::I64(1), 10);
    let scope = SourceScope::PerActor(map);

    let result = scope.resolve(None, &Id::I64(99), None);
    assert!(result.is_err());
    assert!(matches!(
        result.unwrap_err(),
        Error::MissingSourceArray { .. }
    ));
}

#[test]
fn scope_resolve_missing_group() {
    let mut map = BTreeMap::new();
    map.insert(Id::I64(100), SourceScope::Global(10));
    let scope = SourceScope::PerGroup(map);

    let result = scope.resolve(Some(&Id::I64(999)), &Id::I64(1), None);
    assert!(result.is_err());
    assert!(matches!(
        result.unwrap_err(),
        Error::MissingSourceArray { .. }
    ));
}

#[test]
fn scope_per_recipient_without_recipient_id() {
    let mut map = BTreeMap::new();
    map.insert(Id::I64(1), 10);
    let scope = SourceScope::PerRecipient(map);

    let result = scope.resolve(None, &Id::I64(1), None); // no recipient_id
    assert!(result.is_err());
    assert!(matches!(
        result.unwrap_err(),
        Error::MissingSourceArray { .. }
    ));
}

// ---------------------------------------------------------------------------
// Annotated elements
// ---------------------------------------------------------------------------

#[test]
fn annotated_individual_extract() {
    let n_kp: usize = 3;
    let pose = ExprBuilder::<Point>::new("pose", n_kp);
    let kernel = pose.flatten().compile().unwrap();

    let mut actor_sources = BTreeMap::new();
    actor_sources.insert("keypoints".to_string(), "pose".to_string());

    let extractor = KernelExtractor::new(
        ComputeKernel::Raw(Arc::new(kernel)),
        actor_sources,
        None,
        None,
        None,
    )
    .unwrap();

    let nf = Extractor::<Individual<Annotated>>::num_features(&extractor);

    let traj = make_keypoint_trajectory(0, 9, n_kp);
    let ind = Individual::new(traj);
    let cat_config = common::sample_category_config();
    let obs = {
        use tabular_intervals::{Integer, IntervalTable};
        IntervalTable::<Integer>::new(vec![], vec![])
            .unwrap()
            .with_column("category", {
                let codes: Vec<u8> = vec![];
                ColumnBuffer::from_vec(codes)
                    .into_categorical_column(ndarray::IxDyn(&[0]), Arc::clone(cat_config.dtype()))
                    .expect("empty categorical")
            })
            .unwrap()
    };
    let annotated = ind.with_annotations(&obs, cat_config).unwrap();

    let indices = vec![0, 2, 4];
    let mut out = Array2::zeros((indices.len(), nf));
    extractor.extract(&annotated, &indices, &mut out.view_mut());

    // Same assertions as individual_flatten_kernel.
    for (row, &idx) in indices.iter().enumerate() {
        let t = idx as f64;
        for k in 0..n_kp {
            assert!(
                (out[[row, k * 2]] - k as f64).abs() < 1e-10,
                "annotated ind: row={row}, k={k}, x mismatch"
            );
            assert!(
                (out[[row, k * 2 + 1]] - t).abs() < 1e-10,
                "annotated ind: row={row}, k={k}, y mismatch"
            );
        }
    }
}

#[test]
fn annotated_dyad_extract() {
    let n_kp: usize = 2;
    let actor = ExprBuilder::<Point>::new("actor_pose", n_kp);
    let recipient = ExprBuilder::<Point>::new("recipient_pose", n_kp);
    let kernel = concatenate!(&actor.flatten(), &recipient.flatten())
        .compile()
        .unwrap();

    let mut actor_sources = BTreeMap::new();
    actor_sources.insert("keypoints".to_string(), "actor_pose".to_string());
    let mut recipient_sources = BTreeMap::new();
    recipient_sources.insert("keypoints".to_string(), "recipient_pose".to_string());

    let extractor = KernelExtractor::for_dyad(
        ComputeKernel::Raw(Arc::new(kernel)),
        actor_sources,
        recipient_sources,
        None,
        None,
        None,
    )
    .unwrap();

    let nf = Extractor::<Dyad<Annotated>>::num_features(&extractor);

    let traj_a = make_keypoint_trajectory(0, 9, n_kp);
    let traj_b = make_keypoint_trajectory(0, 9, n_kp);
    let dyad = Dyad::new(traj_a, traj_b);
    let cat_config = common::sample_category_config();

    let obs = {
        use tabular_intervals::{Integer, IntervalTable};
        IntervalTable::<Integer>::new(vec![], vec![])
            .unwrap()
            .with_column("category", {
                let codes: Vec<u8> = vec![];
                ColumnBuffer::from_vec(codes)
                    .into_categorical_column(ndarray::IxDyn(&[0]), Arc::clone(cat_config.dtype()))
                    .expect("empty categorical")
            })
            .unwrap()
    };
    let annotated = dyad.with_annotations(&obs, cat_config).unwrap();

    let indices = vec![0, 3, 7];
    let mut out = Array2::zeros((indices.len(), nf));
    extractor.extract(&annotated, &indices, &mut out.view_mut());

    let half = n_kp * 2;
    for (row, &idx) in indices.iter().enumerate() {
        let t = idx as f64;
        for k in 0..n_kp {
            assert!((out[[row, k * 2]] - k as f64).abs() < 1e-10);
            assert!((out[[row, k * 2 + 1]] - t).abs() < 1e-10);
            assert!((out[[row, half + k * 2]] - k as f64).abs() < 1e-10);
            assert!((out[[row, half + k * 2 + 1]] - t).abs() < 1e-10);
        }
    }
}

// ---------------------------------------------------------------------------
// Test helper for additional/static source tests
// ---------------------------------------------------------------------------

/// Create a (T, N, 2) array with known values: arr[t, k, 0] = k, arr[t, k, 1] = (base + t).
fn make_known_array3(t_len: usize, n_keypoints: usize, base: f64) -> Arc<ArrayD<f64>> {
    let mut arr = Array3::<f64>::zeros((t_len, n_keypoints, 2));
    for t in 0..t_len {
        for k in 0..n_keypoints {
            arr[[t, k, 0]] = k as f64;
            arr[[t, k, 1]] = base + t as f64;
        }
    }
    Arc::new(arr.into_dyn())
}

#[test]
fn additional_source_extraction() {
    let n_kp: usize = 3;
    let pose = ExprBuilder::<Point>::new("pose", n_kp);
    let extra = ExprBuilder::<Point>::new("extra", n_kp);
    let kernel = concatenate!(&pose.flatten(), &extra.flatten())
        .compile()
        .unwrap();

    let traj = make_keypoint_trajectory(0, 9, n_kp);
    let arc_arr = make_known_array3(10, n_kp, 100.0);

    let mut actor_sources = BTreeMap::new();
    actor_sources.insert("keypoints".to_string(), "pose".to_string());
    let mut additional = BTreeMap::new();
    additional.insert("extra".to_string(), arc_arr);

    let extractor = KernelExtractor::new(
        ComputeKernel::Raw(Arc::new(kernel)),
        actor_sources,
        Some(additional),
        None,
        None,
    )
    .unwrap();

    let nf = Extractor::<Individual>::num_features(&extractor);
    assert_eq!(nf, 4 * n_kp);

    let ind = Individual::new(traj);
    let indices = vec![0usize, 5];
    let mut out = Array2::zeros((indices.len(), nf));
    extractor.extract(&ind, &indices, &mut out.view_mut());

    let half = 2 * n_kp;
    for (row, &idx) in indices.iter().enumerate() {
        let t = idx as f64;
        for k in 0..n_kp {
            // Pose half: x=k, y=t
            assert!(
                (out[[row, k * 2]] - k as f64).abs() < 1e-10,
                "A pose x: row={row}, k={k}"
            );
            assert!(
                (out[[row, k * 2 + 1]] - t).abs() < 1e-10,
                "A pose y: row={row}, k={k}"
            );
            // Extra half: x=k, y=100+t
            assert!(
                (out[[row, half + k * 2]] - k as f64).abs() < 1e-10,
                "A extra x: row={row}, k={k}"
            );
            assert!(
                (out[[row, half + k * 2 + 1]] - (100.0 + t)).abs() < 1e-10,
                "A extra y: row={row}, k={k}"
            );
        }
    }
}

#[test]
fn static_source_extraction() {
    let n_kp: usize = 3;
    let pose = ExprBuilder::<Point>::new("pose", n_kp);
    let reference = ExprBuilder::<Point, Unshifted, Static>::new("ref", n_kp);
    let kernel = concatenate!(&pose.flatten(), &reference.flatten())
        .compile()
        .unwrap();

    let traj = make_keypoint_trajectory(0, 9, n_kp);
    let arc_arr2d = Arc::new(
        Array2::from_shape_fn((n_kp, 2), |(k, d)| if d == 0 { k as f64 } else { 99.0 }).into_dyn(),
    );

    let mut actor_sources = BTreeMap::new();
    actor_sources.insert("keypoints".to_string(), "pose".to_string());
    let mut static_srcs = BTreeMap::new();
    static_srcs.insert("ref".to_string(), arc_arr2d);

    let extractor = KernelExtractor::new(
        ComputeKernel::Raw(Arc::new(kernel)),
        actor_sources,
        None,
        Some(static_srcs),
        None,
    )
    .unwrap();

    let nf = Extractor::<Individual>::num_features(&extractor);
    assert_eq!(nf, 4 * n_kp);

    let ind = Individual::new(traj);
    let indices = vec![0usize, 5];
    let mut out = Array2::zeros((indices.len(), nf));
    extractor.extract(&ind, &indices, &mut out.view_mut());

    let half = 2 * n_kp;
    for (row, &idx) in indices.iter().enumerate() {
        let t = idx as f64;
        for k in 0..n_kp {
            // Pose half: x=k, y=t
            assert!(
                (out[[row, k * 2]] - k as f64).abs() < 1e-10,
                "B pose x: row={row}, k={k}"
            );
            assert!(
                (out[[row, k * 2 + 1]] - t).abs() < 1e-10,
                "B pose y: row={row}, k={k}"
            );
            // Static half: x=k, y=99.0 (same at every time step)
            assert!(
                (out[[row, half + k * 2]] - k as f64).abs() < 1e-10,
                "B static x: row={row}, k={k}"
            );
            assert!(
                (out[[row, half + k * 2 + 1]] - 99.0).abs() < 1e-10,
                "B static y: row={row}, k={k}"
            );
        }
    }
}

#[test]
fn scoped_source_construction_and_resolve_extract() {
    let n_kp: usize = 3;
    let pose = ExprBuilder::<Point>::new("pose", n_kp);
    let extra = ExprBuilder::<Point>::new("extra", n_kp);
    let kernel = Arc::new(
        concatenate!(&pose.flatten(), &extra.flatten())
            .compile()
            .unwrap(),
    );

    let mut per_actor = BTreeMap::new();
    per_actor.insert(Id::I64(1), make_known_array3(10, n_kp, 100.0));
    per_actor.insert(Id::I64(2), make_known_array3(10, n_kp, 200.0));
    let mut scoped: ScopedSources = BTreeMap::new();
    scoped.insert("extra".to_string(), SourceScope::PerActor(per_actor));

    let mut actor_sources = BTreeMap::new();
    actor_sources.insert("keypoints".to_string(), "pose".to_string());

    let extractor = KernelExtractor::with_scoped_sources(
        ComputeKernel::Raw(Arc::clone(&kernel)),
        actor_sources,
        BTreeMap::new(),
        Some(scoped),
        None,
        None,
    )
    .unwrap();

    // Verify the constructor succeeded and feature count is correct.
    let nf = Extractor::<Individual>::num_features(&extractor);
    assert_eq!(nf, 4 * n_kp); // pose + extra, each Point has N*2 features
}

#[test]
fn scoped_source_rejects_nested_per_group_at_construction() {
    let n_kp: usize = 3;
    let pose = ExprBuilder::<Point>::new("pose", n_kp);
    let extra = ExprBuilder::<Point>::new("extra", n_kp);
    let kernel = Arc::new(
        concatenate!(&pose.flatten(), &extra.flatten())
            .compile()
            .unwrap(),
    );

    let mut inner_group = BTreeMap::new();
    inner_group.insert(
        Id::I64(200),
        SourceScope::Global(make_known_array3(10, n_kp, 100.0)),
    );
    let mut outer_group = BTreeMap::new();
    outer_group.insert(Id::I64(100), SourceScope::PerGroup(inner_group));
    let mut scoped: ScopedSources = BTreeMap::new();
    scoped.insert("extra".to_string(), SourceScope::PerGroup(outer_group));

    let mut actor_sources = BTreeMap::new();
    actor_sources.insert("keypoints".to_string(), "pose".to_string());

    let result = KernelExtractor::with_scoped_sources(
        ComputeKernel::Raw(Arc::clone(&kernel)),
        actor_sources,
        BTreeMap::new(),
        Some(scoped),
        None,
        None,
    );

    let err = result.err().expect("expected error");
    assert!(
        matches!(err, Error::NestedPerGroup),
        "expected NestedPerGroup, got {err}"
    );
}

#[test]
fn scoped_per_group_per_actor_via_constructor() {
    let n_kp: usize = 3;
    let pose = ExprBuilder::<Point>::new("pose", n_kp);
    let extra = ExprBuilder::<Point>::new("extra", n_kp);
    let kernel = Arc::new(
        concatenate!(&pose.flatten(), &extra.flatten())
            .compile()
            .unwrap(),
    );

    let mut inner_g100 = BTreeMap::new();
    inner_g100.insert(Id::I64(1), make_known_array3(10, n_kp, 100.0));
    let mut inner_g200 = BTreeMap::new();
    inner_g200.insert(Id::I64(1), make_known_array3(10, n_kp, 200.0));
    let mut groups = BTreeMap::new();
    groups.insert(Id::I64(100), SourceScope::PerActor(inner_g100));
    groups.insert(Id::I64(200), SourceScope::PerActor(inner_g200));
    let mut scoped: ScopedSources = BTreeMap::new();
    scoped.insert("extra".to_string(), SourceScope::PerGroup(groups));

    let mut actor_sources = BTreeMap::new();
    actor_sources.insert("keypoints".to_string(), "pose".to_string());

    let extractor = KernelExtractor::with_scoped_sources(
        ComputeKernel::Raw(Arc::clone(&kernel)),
        actor_sources,
        BTreeMap::new(),
        Some(scoped),
        None,
        None,
    )
    .unwrap();

    // Verify the extractor was constructed successfully with scoped sources.
    let nf = Extractor::<Individual>::num_features(&extractor);
    assert_eq!(nf, 4 * n_kp); // pose + extra
}

#[test]
fn scoped_static_source_construction() {
    let n_kp: usize = 3;
    let pose = ExprBuilder::<Point>::new("pose", n_kp);
    let reference = ExprBuilder::<Point, Unshifted, Static>::new("ref", n_kp);
    let kernel = Arc::new(
        concatenate!(&pose.flatten(), &reference.flatten())
            .compile()
            .unwrap(),
    );

    let ref_a = Arc::new(
        Array2::from_shape_fn((n_kp, 2), |(k, d)| if d == 0 { k as f64 } else { 99.0 }).into_dyn(),
    );
    let ref_b = Arc::new(
        Array2::from_shape_fn((n_kp, 2), |(k, d)| if d == 0 { k as f64 } else { 77.0 }).into_dyn(),
    );
    let mut per_actor = BTreeMap::new();
    per_actor.insert(Id::I64(1), ref_a);
    per_actor.insert(Id::I64(2), ref_b);
    let mut scoped_static: ScopedStaticSources = BTreeMap::new();
    scoped_static.insert("ref".to_string(), SourceScope::PerActor(per_actor));

    let mut actor_sources = BTreeMap::new();
    actor_sources.insert("keypoints".to_string(), "pose".to_string());

    let extractor = KernelExtractor::with_scoped_sources(
        ComputeKernel::Raw(Arc::clone(&kernel)),
        actor_sources,
        BTreeMap::new(),
        None,
        Some(scoped_static),
        None,
    )
    .unwrap();

    let nf = Extractor::<Individual>::num_features(&extractor);
    assert_eq!(nf, 4 * n_kp);
}

#[test]
fn extract_keyed_scoped_additional_group_individual() {
    let n_kp: usize = 2;
    let pose = ExprBuilder::<Point>::new("pose", n_kp);
    let extra = ExprBuilder::<Point>::new("extra", n_kp);
    let kernel = Arc::new(
        concatenate!(&pose.flatten(), &extra.flatten())
            .compile()
            .unwrap(),
    );

    // Build a Group with 2 actors, each having a "keypoints" trajectory column.
    let mut trajs = BTreeMap::new();
    trajs.insert(Id::I64(1), make_keypoint_trajectory(0, 9, n_kp));
    trajs.insert(Id::I64(2), make_keypoint_trajectory(0, 9, n_kp));
    let group = Group::<Individual>::from_trajectories(trajs, DiscreteDType::I64).unwrap();

    // Scoped additional: actor 1 gets base=100, actor 2 gets base=200.
    let mut per_actor = BTreeMap::new();
    per_actor.insert(Id::I64(1), make_known_array3(10, n_kp, 100.0));
    per_actor.insert(Id::I64(2), make_known_array3(10, n_kp, 200.0));
    let mut scoped: ScopedSources = BTreeMap::new();
    scoped.insert("extra".to_string(), SourceScope::PerActor(per_actor));

    let mut actor_sources = BTreeMap::new();
    actor_sources.insert("keypoints".to_string(), "pose".to_string());

    let extractor = KernelExtractor::with_scoped_sources(
        ComputeKernel::Raw(Arc::clone(&kernel)),
        actor_sources,
        BTreeMap::new(),
        Some(scoped),
        None,
        None,
    )
    .unwrap();

    let nf = Extractor::<Individual>::num_features(&extractor);
    let half = 2 * n_kp; // pose features
    let indices = vec![0usize, 5];

    // Extract via the trait's extract_keyed for each element.
    for (group_id, key, elem) in group.keyed_elements() {
        let mut out = Array2::<f64>::zeros((indices.len(), nf));
        extractor.extract_keyed(elem, key, group_id, &indices, &mut out.view_mut());

        let base = match key {
            Id::I64(1) => 100.0,
            Id::I64(2) => 200.0,
            _ => panic!("unexpected key"),
        };

        // Verify the "extra" half uses the per-actor scoped source.
        for (row, &idx) in indices.iter().enumerate() {
            let t = idx as f64;
            for k in 0..n_kp {
                let y_val = out[[row, half + k * 2 + 1]];
                assert!(
                    (y_val - (base + t)).abs() < 1e-10,
                    "actor {key:?} extra y: row={row}, k={k}, expected {}, got {y_val}",
                    base + t,
                );
            }
        }
    }
}

#[test]
fn extract_keyed_scoped_static_group_individual() {
    let n_kp: usize = 2;
    let pose = ExprBuilder::<Point>::new("pose", n_kp);
    let reference = ExprBuilder::<Point, Unshifted, Static>::new("ref", n_kp);
    let kernel = Arc::new(
        concatenate!(&pose.flatten(), &reference.flatten())
            .compile()
            .unwrap(),
    );

    let mut trajs = BTreeMap::new();
    trajs.insert(Id::I64(1), make_keypoint_trajectory(0, 9, n_kp));
    trajs.insert(Id::I64(2), make_keypoint_trajectory(0, 9, n_kp));
    let group = Group::<Individual>::from_trajectories(trajs, DiscreteDType::I64).unwrap();

    // Scoped static: actor 1 y=99.0, actor 2 y=77.0.
    let ref_a = Arc::new(
        Array2::from_shape_fn((n_kp, 2), |(k, d)| if d == 0 { k as f64 } else { 99.0 }).into_dyn(),
    );
    let ref_b = Arc::new(
        Array2::from_shape_fn((n_kp, 2), |(k, d)| if d == 0 { k as f64 } else { 77.0 }).into_dyn(),
    );
    let mut per_actor = BTreeMap::new();
    per_actor.insert(Id::I64(1), ref_a);
    per_actor.insert(Id::I64(2), ref_b);
    let mut scoped_static: ScopedStaticSources = BTreeMap::new();
    scoped_static.insert("ref".to_string(), SourceScope::PerActor(per_actor));

    let mut actor_sources = BTreeMap::new();
    actor_sources.insert("keypoints".to_string(), "pose".to_string());

    let extractor = KernelExtractor::with_scoped_sources(
        ComputeKernel::Raw(Arc::clone(&kernel)),
        actor_sources,
        BTreeMap::new(),
        None,
        Some(scoped_static),
        None,
    )
    .unwrap();

    let nf = Extractor::<Individual>::num_features(&extractor);
    let half = 2 * n_kp;
    let indices = vec![0usize, 5];

    for (group_id, key, elem) in group.keyed_elements() {
        let mut out = Array2::<f64>::zeros((indices.len(), nf));
        extractor.extract_keyed(elem, key, group_id, &indices, &mut out.view_mut());

        let expected_y = match key {
            Id::I64(1) => 99.0,
            Id::I64(2) => 77.0,
            _ => panic!("unexpected key"),
        };

        // Static source is time-independent: same y value for every row.
        for row in 0..indices.len() {
            for k in 0..n_kp {
                let y_val = out[[row, half + k * 2 + 1]];
                assert!(
                    (y_val - expected_y).abs() < 1e-10,
                    "actor {key:?} ref y: row={row}, k={k}, expected {expected_y}, got {y_val}",
                );
            }
        }
    }
}

#[test]
fn extract_keyed_scoped_additional_dataset_individual() {
    let n_kp: usize = 2;
    let pose = ExprBuilder::<Point>::new("pose", n_kp);
    let extra = ExprBuilder::<Point>::new("extra", n_kp);
    let kernel = Arc::new(
        concatenate!(&pose.flatten(), &extra.flatten())
            .compile()
            .unwrap(),
    );

    // Build a Dataset with 2 groups, 2 actors each.
    let mut all_trajs = BTreeMap::new();
    let mut g1 = BTreeMap::new();
    g1.insert(Id::I64(1), make_keypoint_trajectory(0, 9, n_kp));
    g1.insert(Id::I64(2), make_keypoint_trajectory(0, 9, n_kp));
    all_trajs.insert(Id::I64(100), g1);
    let mut g2 = BTreeMap::new();
    g2.insert(Id::I64(3), make_keypoint_trajectory(0, 9, n_kp));
    all_trajs.insert(Id::I64(200), g2);
    let dataset =
        Dataset::<Individual>::from_trajectories(all_trajs, DiscreteDType::I64, DiscreteDType::I64)
            .unwrap();

    // PerGroup(PerActor): group 100 actors get base=100, group 200 actors get base=300.
    let mut g100_actors = BTreeMap::new();
    g100_actors.insert(Id::I64(1), make_known_array3(10, n_kp, 100.0));
    g100_actors.insert(Id::I64(2), make_known_array3(10, n_kp, 200.0));
    let mut g200_actors = BTreeMap::new();
    g200_actors.insert(Id::I64(3), make_known_array3(10, n_kp, 300.0));
    let mut groups = BTreeMap::new();
    groups.insert(Id::I64(100), SourceScope::PerActor(g100_actors));
    groups.insert(Id::I64(200), SourceScope::PerActor(g200_actors));
    let mut scoped: ScopedSources = BTreeMap::new();
    scoped.insert("extra".to_string(), SourceScope::PerGroup(groups));

    let mut actor_sources = BTreeMap::new();
    actor_sources.insert("keypoints".to_string(), "pose".to_string());

    let extractor = KernelExtractor::with_scoped_sources(
        ComputeKernel::Raw(Arc::clone(&kernel)),
        actor_sources,
        BTreeMap::new(),
        Some(scoped),
        None,
        None,
    )
    .unwrap();

    let nf = Extractor::<Individual>::num_features(&extractor);
    let half = 2 * n_kp;
    let indices = vec![0usize, 5];

    for (group_id, key, elem) in dataset.keyed_elements() {
        let mut out = Array2::<f64>::zeros((indices.len(), nf));
        extractor.extract_keyed(elem, key, group_id, &indices, &mut out.view_mut());

        let base = match (group_id.unwrap(), key) {
            (Id::I64(100), Id::I64(1)) => 100.0,
            (Id::I64(100), Id::I64(2)) => 200.0,
            (Id::I64(200), Id::I64(3)) => 300.0,
            _ => panic!("unexpected group_id/key: {group_id:?}/{key:?}"),
        };

        for (row, &idx) in indices.iter().enumerate() {
            let t = idx as f64;
            for k in 0..n_kp {
                let y_val = out[[row, half + k * 2 + 1]];
                assert!(
                    (y_val - (base + t)).abs() < 1e-10,
                    "({group_id:?}, {key:?}) extra y: row={row}, k={k}, expected {}, got {y_val}",
                    base + t,
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Tests: validate_source_coverage_scoped checks (mirrors flat validator tests)
// ---------------------------------------------------------------------------

#[test]
fn scoped_within_map_duplicate_value() {
    let n_kp: usize = 2;
    let a = ExprBuilder::<Point>::new("pose", n_kp);
    let kernel = a.flatten().compile().unwrap();

    // Two trajectory columns mapping to the same kernel source "pose".
    let mut actor_sources = BTreeMap::new();
    actor_sources.insert("col_x".to_string(), "pose".to_string());
    actor_sources.insert("col_y".to_string(), "pose".to_string());

    let result = KernelExtractor::with_scoped_sources(
        ComputeKernel::Raw(Arc::new(kernel)),
        actor_sources,
        BTreeMap::new(),
        None,
        None,
        None,
    );

    let err = result.err().expect("expected error");
    assert!(
        matches!(err, Error::DuplicateSource { .. }),
        "expected DuplicateSource, got {err}"
    );
}

#[test]
fn scoped_actor_value_vs_static_key_collision() {
    let n_kp: usize = 2;
    let pose = ExprBuilder::<Point>::new("pose", n_kp);
    let reference = ExprBuilder::<Point, Unshifted, Static>::new("ref", n_kp);
    let kernel = Arc::new(
        concatenate!(&pose.flatten(), &reference.flatten())
            .compile()
            .unwrap(),
    );

    // actor_sources value "pose" collides with scoped_static key "pose".
    let mut actor_sources = BTreeMap::new();
    actor_sources.insert("keypoints".to_string(), "pose".to_string());
    let mut per_actor = BTreeMap::new();
    per_actor.insert(Id::I64(1), Arc::new(Array2::zeros((n_kp, 2)).into_dyn()));
    let mut scoped_static: ScopedStaticSources = BTreeMap::new();
    scoped_static.insert("pose".to_string(), SourceScope::PerActor(per_actor));

    let result = KernelExtractor::with_scoped_sources(
        ComputeKernel::Raw(kernel),
        actor_sources,
        BTreeMap::new(),
        None,
        Some(scoped_static),
        None,
    );

    let err = result.err().expect("expected error");
    assert!(
        matches!(err, Error::DuplicateSource { .. }),
        "expected DuplicateSource, got {err}"
    );
}

#[test]
fn scoped_additional_vs_static_key_collision() {
    let n_kp: usize = 2;
    let pose = ExprBuilder::<Point>::new("pose", n_kp);
    let extra = ExprBuilder::<Point>::new("extra", n_kp);
    let reference = ExprBuilder::<Point, Unshifted, Static>::new("ref", n_kp);
    let kernel = Arc::new(
        concatenate!(&pose.flatten(), &extra.flatten(), &reference.flatten())
            .compile()
            .unwrap(),
    );

    let mut actor_sources = BTreeMap::new();
    actor_sources.insert("keypoints".to_string(), "pose".to_string());

    let mut add_per_actor = BTreeMap::new();
    add_per_actor.insert(Id::I64(1), make_known_array3(10, n_kp, 0.0));
    let mut scoped_add: ScopedSources = BTreeMap::new();
    scoped_add.insert("extra".to_string(), SourceScope::PerActor(add_per_actor));

    let mut stat_per_actor = BTreeMap::new();
    stat_per_actor.insert(Id::I64(1), Arc::new(Array2::zeros((n_kp, 2)).into_dyn()));
    let mut scoped_static: ScopedStaticSources = BTreeMap::new();
    scoped_static.insert("extra".to_string(), SourceScope::PerActor(stat_per_actor)); // collision

    let result = KernelExtractor::with_scoped_sources(
        ComputeKernel::Raw(kernel),
        actor_sources,
        BTreeMap::new(),
        Some(scoped_add),
        Some(scoped_static),
        None,
    );

    let err = result.err().expect("expected error");
    assert!(
        matches!(err, Error::DuplicateSource { .. }),
        "expected DuplicateSource, got {err}"
    );
}

// ---------------------------------------------------------------------------
// extract_keyed with scoped additional sources on Group<Dyad>
// ---------------------------------------------------------------------------

#[test]
fn extract_keyed_scoped_additional_group_dyad() {
    let n_kp: usize = 2;
    let actor_pose = ExprBuilder::<Point>::new("actor_pose", n_kp);
    let recip_pose = ExprBuilder::<Point>::new("recip_pose", n_kp);
    let extra = ExprBuilder::<Point>::new("extra", n_kp);
    let kernel = Arc::new(
        concatenate!(
            &actor_pose.flatten(),
            &recip_pose.flatten(),
            &extra.flatten()
        )
        .compile()
        .unwrap(),
    );

    // Build a Group<Dyad> with 2 actors → 2 dyads: (1,2) and (2,1).
    let mut trajs = BTreeMap::new();
    trajs.insert(Id::I64(1), make_keypoint_trajectory(0, 9, n_kp));
    trajs.insert(Id::I64(2), make_keypoint_trajectory(0, 9, n_kp));
    let group = Group::<Dyad>::from_trajectories(trajs, DiscreteDType::I64).unwrap();

    // Scoped additional: PerDyad with different base values per dyad pair.
    let mut per_dyad = BTreeMap::new();
    per_dyad.insert((Id::I64(1), Id::I64(2)), make_known_array3(10, n_kp, 100.0));
    per_dyad.insert((Id::I64(2), Id::I64(1)), make_known_array3(10, n_kp, 200.0));
    let mut scoped: ScopedSources = BTreeMap::new();
    scoped.insert("extra".to_string(), SourceScope::PerDyad(per_dyad));

    let mut actor_sources = BTreeMap::new();
    actor_sources.insert("keypoints".to_string(), "actor_pose".to_string());
    let mut recipient_sources = BTreeMap::new();
    recipient_sources.insert("keypoints".to_string(), "recip_pose".to_string());

    let extractor = KernelExtractor::with_scoped_sources(
        ComputeKernel::Raw(Arc::clone(&kernel)),
        actor_sources,
        recipient_sources,
        Some(scoped),
        None,
        None,
    )
    .unwrap();

    let nf = Extractor::<Dyad>::num_features(&extractor);
    let extra_offset = 2 * n_kp * 2; // actor_pose + recip_pose features
    let indices = vec![0usize, 5];

    for (group_id, key, elem) in group.keyed_elements() {
        let mut out = Array2::<f64>::zeros((indices.len(), nf));
        extractor.extract_keyed(elem, key, group_id, &indices, &mut out.view_mut());

        let base = match key {
            (Id::I64(1), Id::I64(2)) => 100.0,
            (Id::I64(2), Id::I64(1)) => 200.0,
            _ => panic!("unexpected dyad key: {key:?}"),
        };

        for (row, &idx) in indices.iter().enumerate() {
            let t = idx as f64;
            for k in 0..n_kp {
                let y_val = out[[row, extra_offset + k * 2 + 1]];
                assert!(
                    (y_val - (base + t)).abs() < 1e-10,
                    "dyad {key:?} extra y: row={row}, k={k}, expected {}, got {y_val}",
                    base + t,
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Shared helpers for the validation test suite.
// ---------------------------------------------------------------------------

/// Build a minimal Group<Individual> keyed on id=1 with a "keypoints" column.
fn make_individual_group_with_kp() -> containers::Group<containers::Individual> {
    let mut trajectories = std::collections::BTreeMap::new();
    trajectories.insert(DiscreteScalar::I64(1), make_keypoint_trajectory(0, 4, 2));
    containers::Group::<containers::Individual>::from_trajectories(trajectories, DiscreteDType::I64)
        .expect("group")
}

/// Build a minimal Group<Dyad> with ids {1, 2} each carrying a "keypoints" column.
fn make_dyad_group_with_kp() -> containers::Group<containers::Dyad> {
    let mut trajectories = std::collections::BTreeMap::new();
    trajectories.insert(DiscreteScalar::I64(1), make_keypoint_trajectory(0, 4, 2));
    trajectories.insert(DiscreteScalar::I64(2), make_keypoint_trajectory(0, 4, 2));
    containers::Group::<containers::Dyad>::from_trajectories(trajectories, DiscreteDType::I64)
        .expect("group")
}

/// Assert that `err` flags the column named `expected` as the cause.
///
/// Accepts:
/// - `Error::Trajectory(trajectory::Error::Store(columnar_store::Error::MissingKey(k)))` — `k == expected`
/// - `Error::Trajectory(trajectory::Error::Store(columnar_store::Error::TypeMismatch { .. }))` — no column
///   key payload; the `msg.contains(expected)` guard above is the only check.
/// - `Error::InvalidColumnShape { column, .. }` — `column == expected`
/// - `Error::MissingColumn(k)` — `k == expected`
fn assert_missing_column_err(err: &Error, expected: &str) {
    let msg = err.to_string();
    assert!(
        msg.contains(expected),
        "expected error mentioning '{expected}', got: {err:?}"
    );
    match err {
        Error::Trajectory(::trajectory::Error::Store(columnar_store::Error::MissingKey(k)))
            if k.as_str() == expected => {}
        Error::Trajectory(::trajectory::Error::Store(columnar_store::Error::TypeMismatch {
            ..
        })) => {
            // TypeMismatch has no ColumnKey payload — rely on the msg.contains guard above.
        }
        Error::InvalidColumnShape { column, .. } if column.as_str() == expected => {}
        Error::MissingColumn(k) if k.as_str() == expected => {}
        other => panic!(
            "expected MissingKey/TypeMismatch/InvalidColumnShape/MissingColumn naming '{expected}', got {other:?}"
        ),
    }
}

// ---------------------------------------------------------------------------
// Column-validation tests
// ---------------------------------------------------------------------------

#[test]
fn validate_keyed_individual_missing_actor_column() {
    let pose = ExprBuilder::<Point>::new("pose", 2);
    let kernel = pose.flatten().compile().unwrap();

    let mut actor_sources = BTreeMap::new();
    actor_sources.insert("missing_col".to_string(), "pose".to_string());

    let extractor = KernelExtractor::new(
        ComputeKernel::Raw(Arc::new(kernel)),
        actor_sources,
        None,
        None,
        None,
    )
    .unwrap();

    let group = make_individual_group_with_kp();
    let keyed: Vec<_> = group.keyed_elements().into_iter().collect();

    let err = Extractor::<Individual>::validate_keyed(&extractor, &keyed)
        .expect_err("expected column-validation error");
    assert_missing_column_err(&err, "missing_col");
}

#[test]
fn validate_keyed_individual_wrong_shape() {
    // "x" is a 1-D scalar column present in every make_keypoint_trajectory output.
    let pose = ExprBuilder::<Point>::new("pose", 2);
    let kernel = pose.flatten().compile().unwrap();

    let mut actor_sources = BTreeMap::new();
    // Re-uses the existing 1-D "x" scalar column from make_keypoint_trajectory —
    // avoids adding a dedicated helper for this single test.
    actor_sources.insert("x".to_string(), "pose".to_string());

    let extractor = KernelExtractor::new(
        ComputeKernel::Raw(Arc::new(kernel)),
        actor_sources,
        None,
        None,
        None,
    )
    .unwrap();

    let group = make_individual_group_with_kp();
    let keyed: Vec<_> = group.keyed_elements().into_iter().collect();

    let err = Extractor::<Individual>::validate_keyed(&extractor, &keyed)
        .expect_err("expected wrong-shape error");
    match err {
        Error::InvalidColumnShape {
            ref column,
            ref expected,
            ..
        } => {
            assert_eq!(column.as_str(), "x");
            assert!(expected.starts_with("(T, 2, 2): "), "{expected}");
        }
        other => panic!("expected InvalidColumnShape, got {other:?}"),
    }
}

#[test]
fn validate_keyed_dyad_missing_actor_column() {
    let actor = ExprBuilder::<Point>::new("actor_pose", 2);
    let recipient = ExprBuilder::<Point>::new("recipient_pose", 2);
    let kernel = concatenate!(&actor.flatten(), &recipient.flatten())
        .compile()
        .unwrap();

    let mut actor_sources = BTreeMap::new();
    actor_sources.insert("does_not_exist".to_string(), "actor_pose".to_string());
    let mut recipient_sources = BTreeMap::new();
    recipient_sources.insert("keypoints".to_string(), "recipient_pose".to_string());

    let extractor = KernelExtractor::for_dyad(
        ComputeKernel::Raw(Arc::new(kernel)),
        actor_sources,
        recipient_sources,
        None,
        None,
        None,
    )
    .unwrap();

    let group = make_dyad_group_with_kp();
    let keyed: Vec<_> = group.keyed_elements().into_iter().collect();

    let err = Extractor::<Dyad>::validate_keyed(&extractor, &keyed)
        .expect_err("expected column-validation error");
    assert_missing_column_err(&err, "does_not_exist");
}

#[test]
fn validate_keyed_dyad_missing_recipient_column() {
    let actor = ExprBuilder::<Point>::new("actor_pose", 2);
    let recipient = ExprBuilder::<Point>::new("recipient_pose", 2);
    let kernel = concatenate!(&actor.flatten(), &recipient.flatten())
        .compile()
        .unwrap();

    let mut actor_sources = BTreeMap::new();
    actor_sources.insert("keypoints".to_string(), "actor_pose".to_string());
    let mut recipient_sources = BTreeMap::new();
    recipient_sources.insert(
        "recipient_missing".to_string(),
        "recipient_pose".to_string(),
    );

    let extractor = KernelExtractor::for_dyad(
        ComputeKernel::Raw(Arc::new(kernel)),
        actor_sources,
        recipient_sources,
        None,
        None,
        None,
    )
    .unwrap();

    let group = make_dyad_group_with_kp();
    let keyed: Vec<_> = group.keyed_elements().into_iter().collect();

    let err = Extractor::<Dyad>::validate_keyed(&extractor, &keyed)
        .expect_err("expected column-validation error");
    assert_missing_column_err(&err, "recipient_missing");
}

#[test]
fn validate_keyed_happy_path_individual() {
    let pose = ExprBuilder::<Point>::new("pose", 2);
    let kernel = pose.flatten().compile().unwrap();

    let mut actor_sources = BTreeMap::new();
    actor_sources.insert("keypoints".to_string(), "pose".to_string());

    let extractor = KernelExtractor::new(
        ComputeKernel::Raw(Arc::new(kernel)),
        actor_sources,
        None,
        None,
        None,
    )
    .unwrap();

    let group = make_individual_group_with_kp();
    let keyed: Vec<_> = group.keyed_elements().into_iter().collect();

    Extractor::<Individual>::validate_keyed(&extractor, &keyed)
        .expect("validate_keyed must succeed when all columns exist");
}

#[test]
fn validate_keyed_happy_path_dyad() {
    let actor = ExprBuilder::<Point>::new("actor_pose", 2);
    let recipient = ExprBuilder::<Point>::new("recipient_pose", 2);
    let kernel = concatenate!(&actor.flatten(), &recipient.flatten())
        .compile()
        .unwrap();

    let mut actor_sources = BTreeMap::new();
    actor_sources.insert("keypoints".to_string(), "actor_pose".to_string());
    let mut recipient_sources = BTreeMap::new();
    recipient_sources.insert("keypoints".to_string(), "recipient_pose".to_string());

    let extractor = KernelExtractor::for_dyad(
        ComputeKernel::Raw(Arc::new(kernel)),
        actor_sources,
        recipient_sources,
        None,
        None,
        None,
    )
    .unwrap();

    let group = make_dyad_group_with_kp();
    let keyed: Vec<_> = group.keyed_elements().into_iter().collect();

    Extractor::<Dyad>::validate_keyed(&extractor, &keyed)
        .expect("validate_keyed must succeed when all columns exist");
}

#[test]
fn validate_keyed_individual_wrong_dtype() {
    // Build a trajectory with an I64 scalar column named "identity".
    // The extractor maps "identity" → "pose" (expects F64 3-D), so
    // column::<F64>() returns TypeMismatch.
    let n = 5_usize;
    let timestamps: Vec<f64> = (0..n).map(|t| t as f64).collect();
    let n_kp = 2_usize;
    let mut kp_data = Vec::with_capacity(n * n_kp * 2);
    for t in 0..n {
        for k in 0..n_kp {
            kp_data.push(k as f64);
            kp_data.push(t as f64);
        }
    }
    let identity: Vec<i64> = (0..n).map(|i| i as i64).collect();

    let schema = Arc::new(
        Schema::new()
            .column("timestamp", DType::F64, ColumnShape::Scalar)
            .expect("schema")
            .column("keypoints", DType::F64, ColumnShape::Fixed(vec![n_kp, 2]))
            .expect("schema")
            .column("identity", DType::I64, ColumnShape::Scalar)
            .expect("schema")
            .timestamp_key("timestamp")
            .expect("schema")
            .timestep(Timestep::Integer(1))
            .expect("schema"),
    );
    let ts_col = ColumnBuffer::from_vec(timestamps.clone())
        .into_column(ndarray::IxDyn(&[n]))
        .expect("ts col");
    let kp_col = ColumnBuffer::from_vec(kp_data)
        .into_column(ndarray::IxDyn(&[n, n_kp, 2]))
        .expect("kp col");
    let id_col = ColumnBuffer::from_vec(identity)
        .into_column(ndarray::IxDyn(&[n]))
        .expect("id col");
    let store = Arc::new(
        DataStore::new(schema.store_schema().clone())
            .with_column("timestamp", ts_col)
            .expect("add timestamp")
            .with_column("keypoints", kp_col)
            .expect("add keypoints")
            .with_column("identity", id_col)
            .expect("add identity"),
    );
    let view = CollectionView::new(store);
    let tv = TimestampedView::new(view, schema).expect("timestamped view");
    let traj = TrajectoryView::new(tv.sort().expect("sort"))
        .quantize()
        .expect("quantize");

    let pose = ExprBuilder::<Point>::new("pose", n_kp);
    let kernel = pose.flatten().compile().unwrap();

    let mut actor_sources = BTreeMap::new();
    // Map the I64 "identity" column to the "pose" slot — this triggers TypeMismatch
    // because column::<F64>("identity") finds I64 where F64 is expected.
    actor_sources.insert("identity".to_string(), "pose".to_string());

    let extractor = KernelExtractor::new(
        ComputeKernel::Raw(Arc::new(kernel)),
        actor_sources,
        None,
        None,
        None,
    )
    .unwrap();

    let mut trajectories = std::collections::BTreeMap::new();
    trajectories.insert(DiscreteScalar::I64(1), traj);
    let group = containers::Group::<containers::Individual>::from_trajectories(
        trajectories,
        DiscreteDType::I64,
    )
    .expect("group");
    let keyed: Vec<_> = group.keyed_elements().into_iter().collect();

    let err = Extractor::<Individual>::validate_keyed(&extractor, &keyed)
        .expect_err("expected TypeMismatch error");

    match &err {
        Error::Trajectory(::trajectory::Error::Store(columnar_store::Error::TypeMismatch {
            ..
        })) => {
            assert_eq!(
                err.to_string(),
                "column 'identity' has dtype int64, expected float64"
            );
        }
        other => panic!("expected TypeMismatch, got {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// Scalar sources
// ---------------------------------------------------------------------------
// A source of scalars carries one value per point, on `(T, N)` when temporal
// and `(N,)` when static. `(T, N, 1)` and `(N, 1)` name no source and are
// rejected on both the trajectory-column and the supplied-array paths.

#[test]
fn temporal_scalar_trajectory_column_feeds_scalar_source() {
    let n_kp: usize = 3;
    let kernel = ExprBuilder::<Scalar>::new("speed", n_kp).compile().unwrap();
    assert_eq!(kernel.num_features(), n_kp);
    assert_eq!(kernel.dimensionality(), 1);

    let mut actor_sources = BTreeMap::new();
    actor_sources.insert("speeds".to_string(), "speed".to_string());

    let extractor = KernelExtractor::new(
        ComputeKernel::Raw(Arc::new(kernel)),
        actor_sources,
        None,
        None,
        None,
    )
    .unwrap();

    let nf = Extractor::<Individual>::num_features(&extractor);
    let ind = Individual::new(make_keypoint_trajectory(0, 9, n_kp));
    let indices = vec![0usize, 5];
    let mut out = Array2::zeros((indices.len(), nf));
    extractor.extract(&ind, &indices, &mut out.view_mut());

    for (row, &idx) in indices.iter().enumerate() {
        for k in 0..n_kp {
            let expected = k as f64 * 100.0 + idx as f64;
            assert!(
                (out[[row, k]] - expected).abs() < 1e-10,
                "scalar column: row={row}, k={k}, expected {expected}, got {}",
                out[[row, k]]
            );
        }
    }
}

#[test]
fn temporal_scalar_additional_source_feeds_scalar_source() {
    let n_kp: usize = 2;
    let pose = ExprBuilder::<Point>::new("pose", n_kp);
    let speed = ExprBuilder::<Scalar>::new("speed", n_kp);
    let kernel = concatenate!(&pose.flatten(), &speed).compile().unwrap();

    let mut actor_sources = BTreeMap::new();
    actor_sources.insert("keypoints".to_string(), "pose".to_string());
    let mut additional = BTreeMap::new();
    additional.insert(
        "speed".to_string(),
        Arc::new(
            ndarray::Array2::from_shape_fn((10, n_kp), |(t, k)| 200.0 + t as f64 + k as f64)
                .into_dyn(),
        ),
    );

    let extractor = KernelExtractor::new(
        ComputeKernel::Raw(Arc::new(kernel)),
        actor_sources,
        Some(additional),
        None,
        None,
    )
    .unwrap();

    let nf = Extractor::<Individual>::num_features(&extractor);
    let ind = Individual::new(make_keypoint_trajectory(0, 9, n_kp));
    let indices = vec![0usize, 5];
    let mut out = Array2::zeros((indices.len(), nf));
    extractor.extract(&ind, &indices, &mut out.view_mut());

    let scalar_offset = n_kp * 2;
    for (row, &idx) in indices.iter().enumerate() {
        for k in 0..n_kp {
            let expected = 200.0 + idx as f64 + k as f64;
            assert!(
                (out[[row, scalar_offset + k]] - expected).abs() < 1e-10,
                "scalar additional: row={row}, k={k}, expected {expected}, got {}",
                out[[row, scalar_offset + k]]
            );
        }
    }
}

#[test]
fn static_scalar_source_feeds_static_scalar_source() {
    let n_kp: usize = 2;
    let pose = ExprBuilder::<Point>::new("pose", n_kp);
    let prior = StaticScalar::new("prior", n_kp);
    let kernel = concatenate!(&pose.flatten(), &prior).compile().unwrap();

    let mut actor_sources = BTreeMap::new();
    actor_sources.insert("keypoints".to_string(), "pose".to_string());
    let mut statics = BTreeMap::new();
    statics.insert(
        "prior".to_string(),
        Arc::new(ndarray::Array1::from_shape_fn(n_kp, |k| 7.0 + k as f64).into_dyn()),
    );

    let extractor = KernelExtractor::new(
        ComputeKernel::Raw(Arc::new(kernel)),
        actor_sources,
        None,
        Some(statics),
        None,
    )
    .unwrap();

    let nf = Extractor::<Individual>::num_features(&extractor);
    let ind = Individual::new(make_keypoint_trajectory(0, 9, n_kp));
    let indices = vec![0usize, 5];
    let mut out = Array2::zeros((indices.len(), nf));
    extractor.extract(&ind, &indices, &mut out.view_mut());

    let scalar_offset = n_kp * 2;
    for row in 0..indices.len() {
        for k in 0..n_kp {
            let expected = 7.0 + k as f64;
            assert!(
                (out[[row, scalar_offset + k]] - expected).abs() < 1e-10,
                "static scalar: row={row}, k={k}, expected {expected}, got {}",
                out[[row, scalar_offset + k]]
            );
        }
    }
}

#[test]
fn trajectory_column_with_trailing_axis_one_is_rejected() {
    let n_kp: usize = 2;
    let kernel = ExprBuilder::<Scalar>::new("speed", n_kp).compile().unwrap();

    let mut actor_sources = BTreeMap::new();
    actor_sources.insert("padded".to_string(), "speed".to_string());

    let extractor = KernelExtractor::new(
        ComputeKernel::Raw(Arc::new(kernel)),
        actor_sources,
        None,
        None,
        None,
    )
    .unwrap();

    let ind = Individual::new(make_keypoint_trajectory(0, 9, n_kp));
    let key = Id::I64(1);
    let keyed = vec![(None, &key, &ind)];
    let err = Extractor::<Individual>::validate_keyed(&extractor, &keyed)
        .expect_err("(T, N, 1) column is rejected");

    assert!(
        matches!(
            &err,
            Error::InvalidColumnShape { column, expected, .. }
                if column.as_str() == "padded" && expected.starts_with("(T, 2): ")
        ),
        "expected InvalidColumnShape naming the shape the kernel reads, got {err:?}"
    );
}

#[test]
fn additional_source_with_trailing_axis_one_is_rejected() {
    let n_kp: usize = 2;
    let pose = ExprBuilder::<Point>::new("pose", n_kp);
    let speed = ExprBuilder::<Scalar>::new("speed", n_kp);
    let kernel = concatenate!(&pose.flatten(), &speed).compile().unwrap();

    let mut actor_sources = BTreeMap::new();
    actor_sources.insert("keypoints".to_string(), "pose".to_string());
    let mut additional = BTreeMap::new();
    additional.insert(
        "speed".to_string(),
        Arc::new(Array3::<f64>::zeros((10, n_kp, 1)).into_dyn()),
    );

    let err = KernelExtractor::new(
        ComputeKernel::Raw(Arc::new(kernel)),
        actor_sources,
        Some(additional),
        None,
        None,
    )
    .err()
    .expect("(T, N, 1) additional source is rejected");

    assert_eq!(
        err.to_string(),
        "source 'speed' has shape (10, 2, 1), \
             expected (T, 2): 2 values at each of T timestamps"
    );
}

#[test]
fn static_source_with_trailing_axis_one_is_rejected() {
    let n_kp: usize = 2;
    let pose = ExprBuilder::<Point>::new("pose", n_kp);
    let prior = StaticScalar::new("prior", n_kp);
    let kernel = concatenate!(&pose.flatten(), &prior).compile().unwrap();

    let mut actor_sources = BTreeMap::new();
    actor_sources.insert("keypoints".to_string(), "pose".to_string());
    let mut statics = BTreeMap::new();
    statics.insert(
        "prior".to_string(),
        Arc::new(Array2::<f64>::zeros((n_kp, 1)).into_dyn()),
    );

    let err = KernelExtractor::new(
        ComputeKernel::Raw(Arc::new(kernel)),
        actor_sources,
        None,
        Some(statics),
        None,
    )
    .err()
    .expect("(N, 1) static source is rejected");

    assert_eq!(
        err.to_string(),
        "source 'prior' has shape (2, 1), expected (2,): 2 values"
    );
}

#[test]
fn scoped_source_with_trailing_axis_one_is_rejected() {
    let n_kp: usize = 2;
    let pose = ExprBuilder::<Point>::new("pose", n_kp);
    let speed = ExprBuilder::<Scalar>::new("speed", n_kp);
    let kernel = concatenate!(&pose.flatten(), &speed).compile().unwrap();

    let mut actor_sources = BTreeMap::new();
    actor_sources.insert("keypoints".to_string(), "pose".to_string());
    let mut per_actor = BTreeMap::new();
    per_actor.insert(
        Id::I64(1),
        Arc::new(Array3::<f64>::zeros((10, n_kp, 1)).into_dyn()),
    );
    let mut scoped: ScopedSources = BTreeMap::new();
    scoped.insert("speed".to_string(), SourceScope::PerActor(per_actor));

    let err = KernelExtractor::with_scoped_sources(
        ComputeKernel::Raw(Arc::new(kernel)),
        actor_sources,
        BTreeMap::new(),
        Some(scoped),
        None,
        None,
    )
    .err()
    .expect("(T, N, 1) scoped source is rejected");

    assert_eq!(
        err.to_string(),
        "source 'speed' has shape (10, 2, 1), \
             expected (T, 2): 2 values at each of T timestamps"
    );
}

// ---------------------------------------------------------------------------
// Source shapes against what the kernel reads
// ---------------------------------------------------------------------------
// A position accepts two shapes, but a compiled kernel's loads of a source read
// one width, which leaves exactly one of them. An array carrying the other
// width is reported here rather than inside the kernel.

#[test]
fn temporal_scalar_column_aimed_at_a_point_source_is_rejected() {
    let n_kp: usize = 2;
    let kernel = ExprBuilder::<Point>::new("pose", n_kp)
        .flatten()
        .compile()
        .unwrap();

    // "speeds" is (T, N), a shape a temporal source may have, but "pose" is
    // read two values per point.
    let mut actor_sources = BTreeMap::new();
    actor_sources.insert("speeds".to_string(), "pose".to_string());

    let extractor = KernelExtractor::new(
        ComputeKernel::Raw(Arc::new(kernel)),
        actor_sources,
        None,
        None,
        None,
    )
    .unwrap();

    let ind = Individual::new(make_keypoint_trajectory(0, 9, n_kp));
    let key = Id::I64(1);
    let keyed = vec![(None, &key, &ind)];
    let err = Extractor::<Individual>::validate_keyed(&extractor, &keyed)
        .expect_err("(T, N) column aimed at a point source is rejected");

    assert_eq!(
        err.to_string(),
        "column 'speeds' has shape (10, 2), \
             expected (T, 2, 2): x and y of 2 points at each of T timestamps"
    );
}

#[test]
fn point_shaped_column_aimed_at_a_scalar_source_is_rejected() {
    let n_kp: usize = 2;
    let kernel = ExprBuilder::<Scalar>::new("speed", n_kp).compile().unwrap();

    let mut actor_sources = BTreeMap::new();
    actor_sources.insert("keypoints".to_string(), "speed".to_string());

    let extractor = KernelExtractor::new(
        ComputeKernel::Raw(Arc::new(kernel)),
        actor_sources,
        None,
        None,
        None,
    )
    .unwrap();

    let ind = Individual::new(make_keypoint_trajectory(0, 9, n_kp));
    let key = Id::I64(1);
    let keyed = vec![(None, &key, &ind)];
    let err = Extractor::<Individual>::validate_keyed(&extractor, &keyed)
        .expect_err("(T, N, 2) column aimed at a scalar source is rejected");

    assert_eq!(
        err.to_string(),
        "column 'keypoints' has shape (10, 2, 2), \
             expected (T, 2): 2 values at each of T timestamps"
    );
}

#[test]
fn temporal_scalar_additional_source_aimed_at_a_point_source_is_rejected() {
    let n_kp: usize = 2;
    let pose = ExprBuilder::<Point>::new("pose", n_kp);
    let extra = ExprBuilder::<Point>::new("extra", n_kp);
    let kernel = concatenate!(&pose.flatten(), &extra.flatten())
        .compile()
        .unwrap();

    let mut actor_sources = BTreeMap::new();
    actor_sources.insert("keypoints".to_string(), "pose".to_string());
    let mut additional = BTreeMap::new();
    additional.insert(
        "extra".to_string(),
        Arc::new(Array2::<f64>::zeros((10, n_kp)).into_dyn()),
    );

    let err = KernelExtractor::new(
        ComputeKernel::Raw(Arc::new(kernel)),
        actor_sources,
        Some(additional),
        None,
        None,
    )
    .err()
    .expect("(T, N) source aimed at a point source is rejected");

    assert_eq!(
        err.to_string(),
        "source 'extra' has shape (10, 2), \
             expected (T, 2, 2): x and y of 2 points at each of T timestamps"
    );
}

#[test]
fn static_scalar_source_aimed_at_a_static_point_source_is_rejected() {
    let n_kp: usize = 2;
    let pose = ExprBuilder::<Point>::new("pose", n_kp);
    let reference = ExprBuilder::<Point, Unshifted, Static>::new("ref", n_kp);
    let kernel = concatenate!(&pose.flatten(), &reference.flatten())
        .compile()
        .unwrap();

    let mut actor_sources = BTreeMap::new();
    actor_sources.insert("keypoints".to_string(), "pose".to_string());
    let mut statics = BTreeMap::new();
    statics.insert(
        "ref".to_string(),
        Arc::new(ndarray::Array1::<f64>::zeros(n_kp).into_dyn()),
    );

    let err = KernelExtractor::new(
        ComputeKernel::Raw(Arc::new(kernel)),
        actor_sources,
        None,
        Some(statics),
        None,
    )
    .err()
    .expect("(N,) source aimed at a static point source is rejected");

    assert_eq!(
        err.to_string(),
        "source 'ref' has shape (2,), expected (2, 2): x and y of 2 points"
    );
}

#[test]
fn source_carrying_too_few_points_is_rejected() {
    let n_kp: usize = 2;
    let pose = ExprBuilder::<Point>::new("pose", n_kp);
    // Declares "speed" three points wide; a two-point array carries another
    // count.
    let speed = ExprBuilder::<Scalar>::new("speed", 3);
    let kernel = concatenate!(&pose.flatten(), &speed).compile().unwrap();

    let mut actor_sources = BTreeMap::new();
    actor_sources.insert("keypoints".to_string(), "pose".to_string());
    let mut additional = BTreeMap::new();
    additional.insert(
        "speed".to_string(),
        Arc::new(Array2::<f64>::zeros((10, 2)).into_dyn()),
    );

    let err = KernelExtractor::new(
        ComputeKernel::Raw(Arc::new(kernel)),
        actor_sources,
        Some(additional),
        None,
        None,
    )
    .err()
    .expect("a source carrying fewer points than declared is rejected");

    assert_eq!(
        err.to_string(),
        "source 'speed' has shape (10, 2), \
             expected (T, 3): 3 values at each of T timestamps"
    );
}

#[test]
fn a_source_no_load_reads_keeps_both_shapes() {
    // The kernel never reads "unused", so it imposes no width on it and either
    // temporal shape is accepted.
    let n_kp: usize = 2;
    let kernel = ExprBuilder::<Point>::new("pose", n_kp)
        .flatten()
        .compile()
        .unwrap();

    let mut actor_sources = BTreeMap::new();
    actor_sources.insert("keypoints".to_string(), "pose".to_string());
    let mut additional = BTreeMap::new();
    additional.insert(
        "unused".to_string(),
        Arc::new(Array2::<f64>::zeros((10, n_kp)).into_dyn()),
    );

    assert!(
        KernelExtractor::new(
            ComputeKernel::Raw(Arc::new(kernel)),
            actor_sources,
            Some(additional),
            None,
            None,
        )
        .is_ok()
    );
}

#[test]
fn additional_source_spanning_other_timestamps_is_rejected() {
    let n_kp: usize = 2;
    let pose = ExprBuilder::<Point>::new("pose", n_kp);
    let extra = ExprBuilder::<Point>::new("extra", n_kp);
    let kernel = concatenate!(&pose.flatten(), &extra.flatten())
        .compile()
        .unwrap();

    let mut actor_sources = BTreeMap::new();
    actor_sources.insert("keypoints".to_string(), "pose".to_string());
    let mut additional = BTreeMap::new();
    // The trajectory below spans 10 timestamps.
    additional.insert("extra".to_string(), make_known_array3(7, n_kp, 0.0));

    let extractor = KernelExtractor::new(
        ComputeKernel::Raw(Arc::new(kernel)),
        actor_sources,
        Some(additional),
        None,
        None,
    )
    .unwrap();

    let ind = Individual::new(make_keypoint_trajectory(0, 9, n_kp));
    let key = Id::I64(1);
    let keyed = vec![(None, &key, &ind)];
    let err = Extractor::<Individual>::validate_keyed(&extractor, &keyed)
        .expect_err("a source spanning other timestamps is rejected");

    assert_eq!(
        err.to_string(),
        "source 'extra' spans 7 timestamp(s), but the element spans 10"
    );
}

#[test]
fn scoped_source_maps_passed_the_wrong_way_round_are_rejected() {
    // The two scoped maps hold the same Rust type, so swapping them compiles.
    // Each map is validated against its own position, so the swap is caught.
    let n_kp: usize = 2;
    let pose = ExprBuilder::<Point>::new("pose", n_kp);
    let reference = ExprBuilder::<Point, Unshifted, Static>::new("ref", n_kp);
    let kernel = concatenate!(&pose.flatten(), &reference.flatten())
        .compile()
        .unwrap();

    let mut actor_sources = BTreeMap::new();
    actor_sources.insert("keypoints".to_string(), "pose".to_string());

    let mut temporal: ScopedSources = BTreeMap::new();
    temporal.insert(
        "extra".to_string(),
        SourceScope::Global(make_known_array3(10, n_kp, 0.0)),
    );
    let mut statics: ScopedStaticSources = BTreeMap::new();
    statics.insert(
        "ref".to_string(),
        SourceScope::Global(Arc::new(Array2::<f64>::zeros((n_kp, 2)).into_dyn())),
    );

    // Arguments 4 and 5 the wrong way round.
    let err = KernelExtractor::with_scoped_sources(
        ComputeKernel::Raw(Arc::clone(&Arc::new(kernel))),
        actor_sources,
        BTreeMap::new(),
        Some(statics),
        Some(temporal),
        None,
    )
    .err()
    .expect("swapped scoped source maps are rejected");

    assert_eq!(
        err.to_string(),
        "source 'extra' has shape (10, 2, 2), \
             expected (N, 2): x and y of N points, or (N,): N values"
    );
}
