mod common;

use columnar_store::{
    CategoricalDtype, CollectionView, ColumnKey, ColumnShape, DType, DataStore, F64, MmapPolicy,
    TypedKey,
};
use std::sync::Arc;
use trajectory::{
    Error, MaybeUnsorted, Schema, TimestampTransform, TimestampedView, Timestep, TrajectoryView,
};

fn sorted_view(
    store: Arc<DataStore>,
    schema: Arc<Schema>,
) -> trajectory::TimestampedView<trajectory::Sorted> {
    let view = CollectionView::new(store);
    TimestampedView::<MaybeUnsorted>::new(view, schema)
        .expect("new")
        .sort()
        .expect("sort")
}

/// Trajectory over `timestamps` with a column `x`, whose schema declares `timestep`.
fn trajectory_with_x(timestamps: &[f64], x: &[f64], timestep: Option<Timestep>) -> TrajectoryView {
    let schema = match timestep {
        Some(ts) => Arc::new(common::simple_schema().timestep(ts).expect("schema")),
        None => common::simple_schema(),
    };
    let store = Arc::new(
        DataStore::new(schema.store_schema().clone())
            .with_column("timestamp", common::col_f64(timestamps))
            .expect("col")
            .with_column("x", common::col_f64(x))
            .expect("col"),
    );
    TrajectoryView::new(sorted_view(store, schema))
}

/// Trajectory whose `x` equals its `timestamps`.
fn trajectory_with_schema_timestep(
    timestamps: &[f64],
    timestep: Option<Timestep>,
) -> TrajectoryView {
    trajectory_with_x(timestamps, timestamps, timestep)
}

fn x_values<State>(trajectory: &TrajectoryView<State>) -> Vec<f64> {
    trajectory
        .column(&TypedKey::<F64>::new("x"))
        .expect("x")
        .to_vec()
        .expect("scalar column")
}

// --- N-D column trajectory tests ---

#[test]
fn sample_nd_column() {
    let schema = Arc::new(
        Schema::new()
            .column("timestamp", DType::F64, ColumnShape::Scalar)
            .expect("schema")
            .column("kp", DType::F64, ColumnShape::Fixed(vec![2]))
            .expect("schema")
            .column("identity", DType::I64, ColumnShape::Scalar)
            .expect("schema")
            .timestamp_key("timestamp")
            .expect("schema")
            .identity_key("identity")
            .expect("schema"),
    );
    let store = Arc::new(
        DataStore::new(schema.store_schema().clone())
            .with_column("timestamp", common::col_f64(&[0.0, 1.0, 2.0]))
            .expect("col")
            .with_column(
                "kp",
                common::col_f64_shaped(
                    &[3, 2],
                    &[
                        0.0, 10.0, // t=0
                        2.0, 20.0, // t=1
                        4.0, 30.0, // t=2
                    ],
                ),
            )
            .expect("col")
            .with_column("identity", common::col_i64(&[1, 1, 1]))
            .expect("col"),
    );

    let s = sorted_view(store, schema);
    let traj = TrajectoryView::new(s);

    let sampled = traj.sample(&[0.5, 1.5]).expect("sample");
    assert_eq!(sampled.len(), 2);

    let kp_col = sampled
        .as_collection()
        .store()
        .column(&ColumnKey::new("kp"))
        .expect("col");
    assert_eq!(kp_col.shape(), &[2, 2]);
    let arr = kp_col.as_f64_view().expect("f64");
    // At t=0.5: [1.0, 15.0]
    assert!((arr[[0, 0]] - 1.0).abs() < 1e-10);
    assert!((arr[[0, 1]] - 15.0).abs() < 1e-10);
    // At t=1.5: [3.0, 25.0]
    assert!((arr[[1, 0]] - 3.0).abs() < 1e-10);
    assert!((arr[[1, 1]] - 25.0).abs() < 1e-10);
}

#[test]
fn sample_nd_3d_column() {
    let schema = Arc::new(
        Schema::new()
            .column("timestamp", DType::F64, ColumnShape::Scalar)
            .expect("schema")
            .column("kp", DType::F64, ColumnShape::Fixed(vec![2, 2]))
            .expect("schema")
            .timestamp_key("timestamp")
            .expect("schema"),
    );
    let store = Arc::new(
        DataStore::new(schema.store_schema().clone())
            .with_column("timestamp", common::col_f64(&[0.0, 1.0]))
            .expect("col")
            .with_column(
                "kp",
                common::col_f64_shaped(
                    &[2, 2, 2],
                    &[
                        0.0, 1.0, 2.0, 3.0, // t=0: 2x2
                        10.0, 11.0, 12.0, 13.0, // t=1: 2x2
                    ],
                ),
            )
            .expect("col"),
    );

    let s = sorted_view(store, schema);
    let traj = TrajectoryView::new(s);

    let sampled = traj.sample(&[0.5]).expect("sample");
    let kp_col = sampled
        .as_collection()
        .store()
        .column(&ColumnKey::new("kp"))
        .expect("col");
    assert_eq!(kp_col.shape(), &[1, 2, 2]);
    let arr = kp_col.as_f64_view().expect("f64");
    // At t=0.5: midpoint
    assert!((arr[[0, 0, 0]] - 5.0).abs() < 1e-10);
    assert!((arr[[0, 0, 1]] - 6.0).abs() < 1e-10);
    assert!((arr[[0, 1, 0]] - 7.0).abs() < 1e-10);
    assert!((arr[[0, 1, 1]] - 8.0).abs() < 1e-10);
}

// --- sample range-check tests ---

#[test]
fn sample_below_min_errors() {
    let traj = trajectory_with_x(&[0.0, 1.0, 2.0], &[0.0, 10.0, 20.0], None);
    let err = traj
        .sample(&[-0.5, 1.0])
        .expect_err("sampling below the first timestamp must error");
    assert_eq!(
        err,
        Error::OutOfInterval {
            argument: "timestamps",
            value: -0.5,
            min: 0.0,
            max: 2.0,
        }
    );
}

#[test]
fn sample_above_max_errors() {
    let traj = trajectory_with_x(&[0.0, 1.0, 2.0], &[0.0, 10.0, 20.0], None);
    let err = traj
        .sample(&[1.0, 2.5])
        .expect_err("sampling above the last timestamp must error");
    assert_eq!(
        err,
        Error::OutOfInterval {
            argument: "timestamps",
            value: 2.5,
            min: 0.0,
            max: 2.0,
        }
    );
}

#[test]
fn sample_inclusive_boundaries_succeed() {
    let traj = trajectory_with_x(&[0.0, 1.0, 2.0], &[0.0, 10.0, 20.0], None);
    let sampled = traj
        .sample(&[0.0, 1.0, 2.0])
        .expect("inclusive boundary timestamps must succeed");
    assert_eq!(sampled.len(), 3);
}

#[test]
fn sample_on_complete_propagates_range_check() {
    // Complete::sample delegates to MaybeIncomplete::sample; verify the
    // range check still fires through the delegating impl.
    let traj = trajectory_with_x(&[0.0, 1.0, 2.0], &[0.0, 10.0, 20.0], None);
    let complete = traj.interpolate(None).expect("interp");
    let err = complete
        .sample(&[3.0])
        .expect_err("Complete::sample must enforce the same bounds");
    assert!(
        matches!(err, Error::OutOfInterval { .. }),
        "expected OutOfInterval, got {err:?}"
    );
}

#[test]
fn sample_accepts_timestamps_in_any_order() {
    let peak = trajectory_with_x(&[0.0, 1.0, 2.0], &[0.0, 10.0, 0.0], None);
    let sampled = peak.sample(&[1.75, 0.5]).expect("sample");
    assert_eq!(sampled.timestamps().to_vec(), vec![0.5, 1.75]);
    assert_eq!(x_values(&sampled), vec![5.0, 2.5]);
}

#[test]
fn sample_reads_timestamps_on_the_effective_axis() {
    let peak = trajectory_with_x(&[10.0, 10.5, 11.0], &[0.0, 10.0, 0.0], None)
        .map_timestamps(TimestampTransform::grid(10.0, 0.5))
        .expect("map");
    let sampled = peak.sample(&[0.5, 1.75]).expect("sample");
    assert_eq!(sampled.timestamps().to_vec(), vec![0.5, 1.75]);
    assert_eq!(x_values(&sampled), vec![5.0, 2.5]);

    let row = peak.slice(1..2).expect("slice");
    let sampled = row.sample(&[1.0]).expect("sample");
    assert_eq!(sampled.timestamps().to_vec(), vec![1.0]);
    assert_eq!(x_values(&sampled), vec![10.0]);

    // Raw timestamps lie outside the effective interval.
    assert_eq!(
        peak.sample(&[10.5]).map(|sampled| sampled.len()),
        Err(Error::OutOfInterval {
            argument: "timestamps",
            value: 10.5,
            min: 0.0,
            max: 2.0,
        })
    );
}

#[test]
fn sample_accepts_both_ends_of_a_quantized_view() {
    for start in [0.0, 1e6, 1.7e9] {
        let timestep = 1.0 / 30.0;
        let quantized = trajectory_with_schema_timestep(
            &spaced_timestamps(start, timestep, 1000),
            Some(Timestep::Float(timestep)),
        )
        .interpolate(None)
        .expect("interpolate")
        .map_timestamps(None)
        .expect("map")
        .try_quantize()
        .expect("quantize");
        let (first, last) = (quantized.start_timestamp(), quantized.end_timestamp());
        assert_eq!((first, last), (0, 999));

        let sampled = quantized
            .sample(&[first as f64, last as f64])
            .expect("sample");
        let raw = quantized.raw_timestamps();
        let ends = [raw.get(0), raw.get(999)].map(|t| *t.expect("row"));
        assert_eq!(sampled.raw_timestamps().to_vec().expect("scalar"), ends);
        assert_eq!(x_values(&sampled), ends);
    }
}

#[test]
fn sample_clamps_requests_within_the_grid_tolerance() {
    for declared in [None, Some(Timestep::Float(0.5))] {
        let trajectory = trajectory_with_schema_timestep(&[1.0, 1.5, 2.0], declared);
        let sampled = trajectory
            .sample(&[1.0 - 4e-5, 2.0 + 4e-5])
            .expect("sample");
        assert_eq!(sampled.timestamps().to_vec(), vec![1.0, 2.0]);
        for outside in [1.0 - 6e-5, 2.0 + 6e-5] {
            assert_eq!(
                trajectory.sample(&[outside]).map(|sampled| sampled.len()),
                Err(Error::OutOfInterval {
                    argument: "timestamps",
                    value: outside,
                    min: 1.0,
                    max: 2.0,
                })
            );
        }
    }
}

// --- unsorted data requires sorting ---

#[test]
fn unsorted_data_requires_sorting() {
    let schema = Arc::new(
        Schema::new()
            .column("timestamp", DType::F64, ColumnShape::Scalar)
            .expect("schema")
            .column("x", DType::F64, ColumnShape::Scalar)
            .expect("schema")
            .column("identity", DType::I64, ColumnShape::Scalar)
            .expect("schema")
            .timestamp_key("timestamp")
            .expect("schema")
            .identity_key("identity")
            .expect("schema"),
    );
    let store = Arc::new(
        DataStore::new(schema.store_schema().clone())
            .with_column("timestamp", common::col_f64(&[3.0, 1.0, 2.0, 0.0, 4.0]))
            .expect("col")
            .with_column("x", common::col_f64(&[30.0, 10.0, 20.0, 0.0, 40.0]))
            .expect("col")
            .with_column("identity", common::col_i64(&[1, 1, 1, 1, 1]))
            .expect("col"),
    );

    let view = CollectionView::new(store);
    let tv = TimestampedView::<MaybeUnsorted>::new(view, schema).expect("new");
    assert!(!tv.is_sorted());

    let sorted = tv.sort().expect("sort");
    assert!(sorted.is_sorted());

    let traj = TrajectoryView::new(sorted);
    assert!(traj.is_sorted());
    assert!(traj.is_complete());
}

// --- timestep_insufficient_data_error ---

#[test]
fn timestep_insufficient_data_error() {
    let traj = trajectory_with_x(&[0.0], &[10.0], None);

    let result = traj.timestep();
    assert_eq!(result, Err(Error::InsufficientDataForTimestep));
}

// --- is_quantized tests ---

#[test]
fn is_quantized_false_for_non_integer_timestamps() {
    let traj = trajectory_with_x(
        &[0.0, 0.5, 1.0, 1.5, 2.0],
        &[0.0, 5.0, 10.0, 15.0, 20.0],
        None,
    );
    assert!(!traj.is_quantized());
}

#[test]
fn is_quantized_false_for_timestep_2() {
    let traj = trajectory_with_x(
        &[0.0, 2.0, 4.0, 6.0, 8.0],
        &[0.0, 20.0, 40.0, 60.0, 80.0],
        None,
    );
    assert!(!traj.is_quantized());
}

// --- quantize tests ---

#[test]
fn quantize_non_integer_timestamps() {
    let traj = trajectory_with_x(
        &[0.0, 0.5, 1.0, 1.5, 2.0],
        &[0.0, 5.0, 10.0, 15.0, 20.0],
        None,
    );

    let quantized = traj.quantize().expect("quantize");
    assert!(quantized.is_quantized());
    let ts_vals: Vec<f64> = quantized.timestamps().to_vec();
    assert_eq!(ts_vals, vec![0.0, 1.0, 2.0]);
}

// --- try_quantize tests ---

#[test]
fn try_quantize_fails_for_non_integer_timestep() {
    let traj = trajectory_with_x(
        &[0.0, 0.5, 1.0, 1.5, 2.0],
        &[0.0, 5.0, 10.0, 15.0, 20.0],
        None,
    );
    let complete = traj
        .interpolate(Some(Timestep::Float(0.5)))
        .expect("interp");

    let error = complete.try_quantize().expect_err("a timestep of 0.5");
    assert_eq!(error, Error::TimestepNotOne { timestep: 0.5 });
}

#[test]
fn try_quantize_fails_for_timestep_2() {
    let traj = trajectory_with_x(
        &[0.0, 2.0, 4.0, 6.0, 8.0],
        &[0.0, 20.0, 40.0, 60.0, 80.0],
        None,
    );
    let complete = traj
        .interpolate(Some(Timestep::Integer(2)))
        .expect("interp");

    assert_eq!(complete.timestep().expect("ts"), Timestep::Integer(2));

    let error = complete.try_quantize().expect_err("a timestep of 2");
    assert_eq!(error, Error::TimestepNotOne { timestep: 2.0 });
}

// --- grid_transform tests ---

#[test]
fn grid_transform_non_zero_start() {
    let schema = Arc::new(
        Schema::new()
            .column("timestamp", DType::F64, ColumnShape::Scalar)
            .expect("schema")
            .column("x", DType::F64, ColumnShape::Scalar)
            .expect("schema")
            .column("identity", DType::I64, ColumnShape::Scalar)
            .expect("schema")
            .timestamp_key("timestamp")
            .expect("schema")
            .identity_key("identity")
            .expect("schema"),
    );
    let store = Arc::new(
        DataStore::new(schema.store_schema().clone())
            .with_column("timestamp", common::col_f64(&[0.1, 0.3, 0.5, 0.7, 0.9]))
            .expect("col")
            .with_column("x", common::col_f64(&[10.0, 30.0, 50.0, 70.0, 90.0]))
            .expect("col")
            .with_column("identity", common::col_i64(&[1, 1, 1, 1, 1]))
            .expect("col"),
    );

    let s = sorted_view(store, schema);
    let traj = TrajectoryView::new(s);
    let complete = traj.interpolate(None).expect("interp");

    let transform = complete.grid_transform().expect("grid");
    assert!((transform.offset - 0.1).abs() < 1e-9);
    assert!((transform.scale - 5.0).abs() < 1e-9); // 1/0.2 = 5
}

#[test]
fn grid_transform_on_pre_transformed_view_collapses_to_identity() {
    use trajectory::TimestampTransform;
    // Raw step-0.2 data + existing grid(10, 0.2) transform → effective [0,1,2,3,4].
    // grid_transform() must describe the mapping from the *current* (already-
    // normalised) view to the integer grid — i.e. the identity, grid(0.0, 1.0).
    let schema = Arc::new(
        Schema::new()
            .column("timestamp", DType::F64, ColumnShape::Scalar)
            .expect("schema")
            .column("x", DType::F64, ColumnShape::Scalar)
            .expect("schema")
            .column("identity", DType::I64, ColumnShape::Scalar)
            .expect("schema")
            .timestamp_key("timestamp")
            .expect("schema")
            .identity_key("identity")
            .expect("schema"),
    );
    let store = Arc::new(
        DataStore::new(schema.store_schema().clone())
            .with_column(
                "timestamp",
                common::col_f64(&[10.0, 10.2, 10.4, 10.6, 10.8]),
            )
            .expect("col")
            .with_column("x", common::col_f64(&[1.0, 2.0, 3.0, 4.0, 5.0]))
            .expect("col")
            .with_column("identity", common::col_i64(&[1, 1, 1, 1, 1]))
            .expect("col"),
    );
    let s = sorted_view(store, schema);
    let traj = TrajectoryView::new(s);
    let complete = traj.interpolate(None).expect("interp");
    // Pre-apply grid(10, 0.2) so effective timestamps are [0, 1, 2, 3, 4].
    let shifted = complete
        .map_timestamps(Some(TimestampTransform::grid(10.0, 0.2)))
        .expect("map");

    let gt = shifted.grid_transform().expect("grid");
    let offset = gt.offset;
    let scale = gt.scale;
    assert!(
        (offset - 0.0).abs() < 1e-9,
        "offset should be transformed_first=0.0, got {offset}"
    );
    assert!(
        (scale - 1.0).abs() < 1e-9,
        "scale should be 1.0 (already-normalised data), got {scale}"
    );

    // Composing the returned transform on top of the existing one and applying
    // to raw should produce [0, 1, 2, 3, 4] — the returned transform is the
    // identity, so composition leaves the existing grid(10, 0.2) alone.
    let composed = shifted.map_timestamps(Some(gt)).expect("compose");
    let ts: Vec<f64> = composed.timestamps().to_vec();
    for (i, &t) in ts.iter().enumerate() {
        assert!((t - i as f64).abs() < 1e-9, "ts[{i}] = {t}, expected {i}");
    }
}

#[test]
fn quantize_non_integer_offset_errors() {
    // Step-1 data with non-integer offset `[0.3, 1.3, 2.3, 3.3, 4.3]`. A shift to
    // `[0, 1, 2, 3, 4]` would lose the time between trajectories that start at
    // different offsets, so the caller has to choose it, as in
    // `quantize_after_shared_grid_map_timestamps`.
    let schema = Arc::new(
        Schema::new()
            .column("timestamp", DType::F64, ColumnShape::Scalar)
            .expect("schema")
            .column("x", DType::F64, ColumnShape::Scalar)
            .expect("schema")
            .column("identity", DType::I64, ColumnShape::Scalar)
            .expect("schema")
            .timestamp_key("timestamp")
            .expect("schema")
            .identity_key("identity")
            .expect("schema"),
    );
    let store = Arc::new(
        DataStore::new(schema.store_schema().clone())
            .with_column("timestamp", common::col_f64(&[0.3, 1.3, 2.3, 3.3, 4.3]))
            .expect("col")
            .with_column("x", common::col_f64(&[1.0, 2.0, 3.0, 4.0, 5.0]))
            .expect("col")
            .with_column("identity", common::col_i64(&[1, 1, 1, 1, 1]))
            .expect("col"),
    );

    let s = sorted_view(store, schema);
    let traj = TrajectoryView::new(s);
    let err = traj
        .quantize()
        .expect_err("quantize must error for non-integer offset");
    assert_eq!(err, Error::TimestampNotWhole { timestamp: 0.3 });
}

#[test]
fn quantize_after_shared_grid_map_timestamps() {
    // The supported pattern for non-integer-offset step-1 data: the caller
    // applies an explicit `map_timestamps(Some(grid(chosen_offset, 1.0)))`
    // transform to place the data on an integer grid, then calls
    // `try_quantize` on the resulting Complete view. `chosen_offset` comes
    // from a group-wide consensus (e.g. `min_offset` across all actors in
    // the same group) so that multiple trajectories with compatible raw
    // offsets end up on a shared integer grid.
    //
    // Here `chosen_offset` is the raw first timestamp of the only trajectory. The
    // declared timestep of 1 lets `interpolate(Some(Integer(1)))` share the store.
    let schema = Arc::new(
        Schema::new()
            .column("timestamp", DType::F64, ColumnShape::Scalar)
            .expect("schema")
            .column("x", DType::F64, ColumnShape::Scalar)
            .expect("schema")
            .column("identity", DType::I64, ColumnShape::Scalar)
            .expect("schema")
            .timestamp_key("timestamp")
            .expect("schema")
            .identity_key("identity")
            .expect("schema")
            .timestep(Timestep::Integer(1))
            .expect("schema"),
    );
    let store = Arc::new(
        DataStore::new(schema.store_schema().clone())
            .with_column("timestamp", common::col_f64(&[0.3, 1.3, 2.3, 3.3, 4.3]))
            .expect("col")
            .with_column("x", common::col_f64(&[1.0, 2.0, 3.0, 4.0, 5.0]))
            .expect("col")
            .with_column("identity", common::col_i64(&[1, 1, 1, 1, 1]))
            .expect("col"),
    );
    let store_kept = Arc::clone(&store);

    let s = sorted_view(store, schema);
    let traj = TrajectoryView::new(s);
    // Interpolate to Integer(1) — the data is already step-1 complete at
    // its inferred timestep, so this short-circuits to a cloned Complete
    // view without rebuilding the store (zero-copy fast path).
    let complete = traj
        .interpolate(Some(Timestep::Integer(1)))
        .expect("interpolate");
    let shifted = complete
        .map_timestamps(Some(TimestampTransform::grid(0.3, 1.0)))
        .expect("map_timestamps");
    let q = shifted.try_quantize().expect("try_quantize");

    // Effective timestamps are now [0, 1, 2, 3, 4].
    let ts: Vec<f64> = q.timestamps().to_vec();
    for (i, &t) in ts.iter().enumerate() {
        assert!(
            (t - i as f64).abs() < 1e-9,
            "transformed ts[{i}] = {t}, expected {i}"
        );
    }

    // The view has the shared-grid transform attached.
    let tt = q
        .timestamp_transform()
        .expect("caller-supplied transform must be attached");
    assert!((tt.offset - 0.3).abs() < 1e-9);
    assert!((tt.scale - 1.0).abs() < 1e-9);

    // No data copy: the underlying store Arc is the same one we passed in.
    assert!(
        Arc::ptr_eq(q.as_collection().store(), &store_kept),
        "map_timestamps + try_quantize must not reallocate the store"
    );
    assert_eq!(q.len(), 5);
}

#[test]
fn map_timestamps_default_uses_grid_transform() {
    let schema = Arc::new(
        Schema::new()
            .column("timestamp", DType::F64, ColumnShape::Scalar)
            .expect("schema")
            .column("x", DType::F64, ColumnShape::Scalar)
            .expect("schema")
            .column("identity", DType::I64, ColumnShape::Scalar)
            .expect("schema")
            .timestamp_key("timestamp")
            .expect("schema")
            .identity_key("identity")
            .expect("schema"),
    );
    let store = Arc::new(
        DataStore::new(schema.store_schema().clone())
            .with_column("timestamp", common::col_f64(&[0.1, 0.3, 0.5, 0.7, 0.9]))
            .expect("col")
            .with_column("x", common::col_f64(&[10.0, 30.0, 50.0, 70.0, 90.0]))
            .expect("col")
            .with_column("identity", common::col_i64(&[1, 1, 1, 1, 1]))
            .expect("col"),
    );

    let s = sorted_view(store, schema);
    let traj = TrajectoryView::new(s);
    let complete = traj.interpolate(None).expect("interp");

    let transformed = complete.map_timestamps(None).expect("map");

    // Original [0.1, 0.3, 0.5, 0.7, 0.9] -> grid [0, 1, 2, 3, 4]
    let ts: Vec<f64> = transformed.timestamps().to_vec();
    for (i, &t) in ts.iter().enumerate() {
        assert!((t - i as f64).abs() < 1e-9);
    }
}

#[test]
fn map_timestamps_then_quantize_succeeds() {
    let schema = Arc::new(
        Schema::new()
            .column("timestamp", DType::F64, ColumnShape::Scalar)
            .expect("schema")
            .column("x", DType::F64, ColumnShape::Scalar)
            .expect("schema")
            .column("identity", DType::I64, ColumnShape::Scalar)
            .expect("schema")
            .timestamp_key("timestamp")
            .expect("schema")
            .identity_key("identity")
            .expect("schema"),
    );
    let store = Arc::new(
        DataStore::new(schema.store_schema().clone())
            .with_column("timestamp", common::col_f64(&[0.1, 0.3, 0.5, 0.7, 0.9]))
            .expect("col")
            .with_column("x", common::col_f64(&[10.0, 30.0, 50.0, 70.0, 90.0]))
            .expect("col")
            .with_column("identity", common::col_i64(&[1, 1, 1, 1, 1]))
            .expect("col"),
    );

    let s = sorted_view(store, schema);
    let traj = TrajectoryView::new(s);
    let complete = traj.interpolate(None).expect("interp");

    assert!(!complete.is_quantized());
    assert!(complete.try_quantize().is_err());

    let transformed = complete.map_timestamps(None).expect("map");
    assert!(transformed.is_quantized());
    let quantized = transformed.try_quantize().expect("quantize");
    assert!(quantized.is_quantized());

    assert_eq!(quantized.start_timestamp(), 0);
    assert_eq!(quantized.end_timestamp(), 4);
}

// --- interpolate_respects_mmap_policy ---

#[test]
fn interpolate_respects_mmap_policy() {
    let policy = MmapPolicy {
        threshold_bytes: 10,
        scratch_dir: None,
    };
    let schema = Arc::new(
        Schema::new()
            .column("ts", DType::F64, ColumnShape::Scalar)
            .expect("schema")
            .column("x", DType::F64, ColumnShape::Scalar)
            .expect("schema")
            .column("id", DType::I64, ColumnShape::Scalar)
            .expect("schema")
            .timestamp_key("ts")
            .expect("schema")
            .identity_key("id")
            .expect("schema"),
    );
    let store = Arc::new(
        DataStore::new(schema.store_schema().clone())
            .with_mmap_policy(Some(policy))
            .with_column("ts", common::col_f64(&[0.0, 1.0, 2.0, 3.0, 4.0]))
            .expect("col")
            .with_column("x", common::col_f64(&[0.0, 10.0, 20.0, 30.0, 40.0]))
            .expect("col")
            .with_column("id", common::col_i64(&[1, 1, 1, 1, 1]))
            .expect("col"),
    );
    let view = CollectionView::new(store);
    let ts_view = TimestampedView::<MaybeUnsorted>::new(view, schema).expect("new");
    let sorted = ts_view.sort().expect("sort");
    let traj = TrajectoryView::new(sorted);
    let interpolated = traj
        .interpolate(Some(Timestep::Float(0.5)))
        .expect("interp");
    let x_key = ColumnKey::new("x");
    assert!(
        interpolated
            .as_collection()
            .store()
            .column(&x_key)
            .expect("col")
            .is_mmap()
    );
}

// --- effective timestep under a timestamp transform ---

#[test]
fn declared_timestep_quantizes_on_its_grid() {
    for timestep in [
        Timestep::Float(0.5),
        Timestep::Float(0.2),
        Timestep::Float(1.0),
        Timestep::Integer(2),
    ] {
        let timestamps: Vec<f64> = (0..4).map(|i| 3.0 + i as f64 * timestep.as_f64()).collect();
        // Declared by the schema, then by the override that `interpolate` leaves behind.
        for schema_timestep in [Some(timestep), None] {
            let complete = trajectory_with_schema_timestep(&timestamps, schema_timestep)
                .interpolate(Some(timestep))
                .expect("interpolate");
            let spacing = complete.timestep().expect("timestep").as_f64();
            assert_eq!(spacing, timestep.as_f64());

            let gridded = complete.map_timestamps(None).expect("map");
            assert_eq!(gridded.timestep(), Ok(Timestep::Integer(1)));

            let quantized = gridded.try_quantize().expect("quantize");
            assert_eq!(quantized.timestep(), Ok(Timestep::Integer(1)));
            assert_eq!(
                (quantized.start_timestamp(), quantized.end_timestamp()),
                (0, 3)
            );
        }
    }
}

#[test]
fn a_whole_float_timestep_counts_as_its_integer() {
    let one = Timestep::Float(1.0);
    for timestamps in [&[][..], &[3.0], &[3.0, 4.0, 5.0]] {
        let declared = trajectory_with_schema_timestep(timestamps, Some(one));
        assert!(declared.is_quantized(), "{timestamps:?}");
        assert!(shares_store(
            &declared,
            &declared.quantize().expect("quantize")
        ));
        let complete = declared.interpolate(None).expect("interpolate");
        assert_eq!(complete.timestep(), Ok(Timestep::Integer(1)));
        complete.try_quantize().expect("try_quantize");

        // The passed timestep is the declared one.
        for passed in [
            declared.interpolate(Some(one)),
            complete.interpolate(Some(one)),
        ] {
            assert!(shares_store(&declared, &passed.expect("interpolate")));
        }
    }
}

#[test]
fn timestep_follows_the_transform_scale() {
    let trajectory = trajectory_with_schema_timestep(&[0.0, 0.5, 1.0], Some(Timestep::Float(0.5)));
    let finer = trajectory
        .map_timestamps(TimestampTransform::new(0.0, 0.5))
        .expect("map");
    assert_eq!(finer.timestep(), Ok(Timestep::Float(0.25)));
    let coarser = finer
        .map_timestamps(TimestampTransform::new(0.0, 8.0))
        .expect("map");
    assert_eq!(coarser.timestep(), Ok(Timestep::Integer(2)));
}

#[test]
fn interpolation_reads_the_raw_timestep_of_a_transformed_view() {
    for declared in [Some(Timestep::Float(0.5)), None] {
        let mapped = trajectory_with_schema_timestep(&[0.0, 0.5, 1.5], declared)
            .map_timestamps(TimestampTransform::grid(0.0, 0.5))
            .expect("map");
        assert_eq!(mapped.interpolated_length(None), Ok(4));
        let complete = mapped.interpolate(None).expect("interpolate");
        let raw = complete.raw_timestamps().to_vec().expect("scalar column");
        assert_eq!(raw, vec![0.0, 0.5, 1.0, 1.5]);
    }
}

#[test]
fn filling_a_gap_keeps_the_transform() {
    let half = Timestep::Float(0.5);
    let to_grid = TimestampTransform::grid(0.0, 0.5);
    for declared in [Some(half), None] {
        let mapped = trajectory_with_schema_timestep(&[0.0, 0.5, 1.5], declared)
            .map_timestamps(to_grid)
            .expect("map");
        let quantized = mapped.quantize().expect("quantize");
        assert_eq!(quantized.timestamps().to_vec(), vec![0.0, 1.0, 2.0, 3.0]);
        assert_eq!(x_values(&quantized), vec![0.0, 0.5, 1.0, 1.5]);
        assert_eq!(quantized.timestep(), Ok(Timestep::Integer(1)));

        for complete in [
            mapped.interpolate(None),
            mapped.interpolate(Some(half)),
            mapped.interpolate_inferred(half),
        ] {
            let complete = complete.expect("interpolate");
            assert_eq!(complete.timestamp_transform(), Some(to_grid));
            assert_eq!(complete.timestamps().to_vec(), vec![0.0, 1.0, 2.0, 3.0]);
            assert_eq!(complete.timestep(), Ok(Timestep::Integer(1)));
        }
    }
}

#[test]
fn a_complete_view_keeps_its_transform_at_another_timestep() {
    let to_grid = TimestampTransform::grid(1.0, 0.5);
    let complete = trajectory_with_schema_timestep(&[1.0, 1.5, 2.0], None)
        .interpolate(None)
        .and_then(|complete| complete.map_timestamps(Some(to_grid)))
        .and_then(|complete| complete.interpolate(Some(Timestep::Float(0.25))))
        .expect("interpolate");
    assert_eq!(complete.timestamp_transform(), Some(to_grid));
    assert_eq!(
        complete.timestamps().to_vec(),
        vec![0.0, 0.5, 1.0, 1.5, 2.0]
    );
    assert_eq!(complete.timestep(), Ok(Timestep::Float(0.5)));
}

#[test]
fn an_undeclared_view_infers_the_timestep_of_the_timestamps_it_shows() {
    let half = TimestampTransform::grid(0.0, 0.5);
    let forty = TimestampTransform::grid(0.0, 40.0);
    let one = Timestep::Integer(1);
    for (timestamps, transform, timestep, is_quantized, interpolated, quantized) in [
        (vec![0.0, 40.0, 80.0], forty, one, true, 3, Some(3)),
        (vec![0.0, 40.0, 120.0], forty, one, false, 4, Some(4)),
        (vec![0.0, 0.5, 1.5], half, one, false, 4, Some(4)),
        (
            vec![0.0, 0.08, 0.16],
            TimestampTransform::new(0.0, 25.0),
            one,
            false,
            5,
            Some(5),
        ),
        (
            vec![0.0, 2.0, 4.0],
            TimestampTransform::new(0.0, 0.04),
            Timestep::Float(0.08),
            false,
            3,
            None,
        ),
        (
            vec![0.0, 2.0, 4.0],
            TimestampTransform::identity(),
            one,
            false,
            5,
            Some(5),
        ),
    ] {
        let view = trajectory_with_schema_timestep(&timestamps, None)
            .map_timestamps(transform)
            .expect("map");
        assert_eq!(view.timestep(), Ok(timestep), "{timestamps:?}");
        assert_eq!(view.is_quantized(), is_quantized, "{timestamps:?}");
        assert_eq!(view.is_complete(), view.len() == interpolated);
        assert_eq!(view.interpolated_length(None), Ok(interpolated));
        let complete = view.interpolate(None).expect("interpolate");
        assert_eq!(complete.len(), interpolated);
        assert_eq!(complete.timestep(), Ok(timestep));
        assert_eq!(complete.try_quantize().is_ok(), quantized.is_some());
        assert_eq!(view.quantize().map(|view| view.len()).ok(), quantized);
    }
}

#[test]
fn a_complete_view_keeps_the_timestep_it_was_completed_at() {
    let doubled = TimestampTransform::new(0.0, 25.0);
    let complete = trajectory_with_schema_timestep(&[0.0, 0.08, 0.16], None)
        .interpolate(None)
        .expect("interpolate");
    // The timestamps are 0, 2, 4.
    let mapped = complete.map_timestamps(Some(doubled)).expect("map");
    assert_eq!(mapped.timestep(), Ok(Timestep::Integer(2)));
    assert_eq!(mapped.interpolated_length(None), Ok(3));
    let row = mapped.slice(1..2).expect("slice");
    assert_eq!(row.timestep(), Ok(Timestep::Integer(2)));
    let gridded = mapped.map_timestamps(None).expect("map");
    assert_eq!(gridded.timestamps().to_vec(), vec![0.0, 1.0, 2.0]);
}

#[test]
fn sampling_a_complete_view_infers_the_timestep_of_the_samples() {
    let trajectory = trajectory_with_schema_timestep(&[0.0, 1.0, 2.0], None);
    let samples = [0.0, 0.5, 1.0];
    let complete = trajectory.interpolate(None).expect("interpolate");
    let sampled = complete.sample(&samples).expect("sample");
    assert_eq!(sampled.timestep(), Ok(Timestep::Float(0.5)));

    let passed = trajectory.interpolate(Some(Timestep::Integer(1)));
    let sampled = passed.and_then(|view| view.sample(&samples));
    let sampled = sampled.expect("sample");
    assert_eq!(sampled.timestep(), Ok(Timestep::Integer(1)));
}

#[test]
fn quantize_reports_a_timestamp_as_the_view_shows_it() {
    let mapped = trajectory_with_schema_timestep(&[0.0, 0.25, 0.8125], Some(Timestep::Float(0.25)))
        .map_timestamps(TimestampTransform::new(0.0, 4.0))
        .expect("map");
    assert_eq!(
        mapped.quantize().map(|view| view.len()),
        Err(Error::TimestampNotWhole { timestamp: 3.25 })
    );
}

#[test]
fn different_timestamps_do_not_fit_on_one_row() {
    let trajectory = trajectory_with_schema_timestep(&[0.0, 1.0, 3.0], None);
    let refused = |timestep, duration| {
        Err(Error::InvalidTimestep {
            timestep,
            duration,
            inferred: false,
        })
    };
    let coarse = Some(Timestep::Float(1e9));
    assert_eq!(trajectory.interpolated_length(coarse), refused(1e9, 3.0));
    let mapped = trajectory
        .map_timestamps(TimestampTransform::new(0.0, 2f64.powi(-30)))
        .expect("map");
    assert_eq!(
        mapped.quantize().map(|view| view.len()),
        refused(1.0, 3.0 * 2f64.powi(-30))
    );
    let repeated = trajectory_with_schema_timestep(&[3.0, 3.0], Some(Timestep::Integer(1)));
    assert_eq!(repeated.interpolated_length(None), Ok(1));
}

#[test]
fn quantize_keeps_a_raw_timestep_close_to_a_whole_number() {
    let timestep = 1.0 + 5e-10;
    let mut timestamps = spaced_timestamps(0.0, timestep, 300_000);
    timestamps.remove(7);
    let quantized = trajectory_with_schema_timestep(&timestamps, None)
        .map_timestamps(TimestampTransform::grid(0.0, timestep))
        .and_then(|view| view.quantize())
        .expect("quantize");
    assert_eq!(
        (quantized.len(), quantized.end_timestamp()),
        (300_000, 299_999)
    );
}

#[test]
fn rows_at_consecutive_integers_quantize_without_resampling() {
    let timestamps = [0.0, 40.0, 80.0];
    let mapped = trajectory_with_x(&timestamps, &[1.0, f64::NAN, 3.0], None)
        .map_timestamps(TimestampTransform::grid(0.0, 40.0))
        .expect("map");
    assert!(mapped.is_quantized());
    let quantized = mapped.quantize().expect("quantize");
    assert!(shares_store(&mapped, &quantized));
    assert_eq!(quantized.timestep(), Ok(Timestep::Integer(1)));
}

#[test]
fn quantize_needs_a_finite_raw_timestep() {
    let mapped = trajectory_with_schema_timestep(&[1.0, 2.0, 4.0], None)
        .map_timestamps(TimestampTransform::new(0.0, 1e-310))
        .expect("map");
    assert!(matches!(
        mapped.quantize(),
        Err(Error::TimestepNotPositive { .. })
    ));
}

#[test]
fn timestep_override_describes_the_effective_timestamps_it_is_given_for() {
    let mapped = trajectory_with_schema_timestep(&[0.0, 0.5, 1.5], None)
        .as_timestamped()
        .map_timestamps(TimestampTransform::grid(0.0, 0.5))
        .expect("map");
    let trajectory = TrajectoryView::with_timestep(mapped, Timestep::Integer(1)).expect("timestep");
    assert_eq!(trajectory.timestep(), Ok(Timestep::Integer(1)));
    assert_eq!(trajectory.interpolated_length(None), Ok(4));
}

#[test]
fn is_quantized_false_for_effective_step_2() {
    let mapped = trajectory_with_schema_timestep(&[0.0, 0.2, 0.4], None)
        .map_timestamps(TimestampTransform::new(0.0, 10.0))
        .expect("map");
    assert!(!mapped.is_quantized());
}

#[test]
fn quantized_row_keeps_its_timestep() {
    let quantized = trajectory_with_schema_timestep(&[0.0, 0.5, 1.0], None)
        .interpolate(None)
        .expect("interpolate")
        .map_timestamps(None)
        .expect("map")
        .try_quantize()
        .expect("quantize");
    let row = quantized.slice(1..2).expect("slice");
    assert_eq!(row.timestep(), Ok(Timestep::Integer(1)));
}

// --- single-row trajectories ---

#[test]
fn single_row_quantizes_with_declared_timestep() {
    for schema_timestep in [Timestep::Float(0.5), Timestep::Integer(2)] {
        let trajectory = trajectory_with_schema_timestep(&[3.0], Some(schema_timestep));
        // The second target differs from the declared timestep and becomes the override.
        for target in [schema_timestep, Timestep::Float(0.25)] {
            let complete = trajectory.interpolate(Some(target)).expect("interpolate");
            assert_eq!(complete.timestep(), Ok(target));

            let transform = complete.grid_transform().expect("grid");
            assert_eq!(transform, TimestampTransform::grid(3.0, target.as_f64()));

            let gridded = complete.map_timestamps(Some(transform)).expect("map");
            let quantized = gridded.try_quantize().expect("quantize");
            assert_eq!(
                (quantized.start_timestamp(), quantized.end_timestamp()),
                (0, 0)
            );
        }
    }
}

#[test]
fn single_row_reinterpolates_from_a_complete_view() {
    let complete = trajectory_with_schema_timestep(&[3.0], Some(Timestep::Float(0.5)))
        .interpolate(None)
        .expect("interpolate")
        .interpolate(Some(Timestep::Integer(1)))
        .expect("reinterpolate");
    assert_eq!(complete.timestep(), Ok(Timestep::Integer(1)));
    assert_eq!(complete.timestamps().to_vec(), vec![3.0]);
}

#[test]
fn undeclared_single_row_interpolates_to_an_explicit_timestep() {
    let row = trajectory_with_schema_timestep(&[3.0], None);
    let complete = row
        .interpolate(Some(Timestep::Float(0.5)))
        .expect("interpolate");
    assert_eq!(complete.timestamps().to_vec(), vec![3.0]);
    assert_eq!(x_values(&complete), vec![3.0]);
    assert_eq!(complete.timestep(), Ok(Timestep::Float(0.5)));
}

#[test]
fn sampling_a_single_row_repeats_it() {
    let labels = Arc::new(CategoricalDtype::new(vec!["a".into(), "b".into()]).expect("dtype"));
    let columns = [
        ("timestamp", common::col_f64(&[1.0, 3.0])),
        ("float", common::col_f64(&[10.0, 30.0])),
        (
            "float_nd",
            common::col_f64_shaped(&[2, 2], &[1.0, 2.0, 3.0, 4.0]),
        ),
        ("integer", common::col_i64(&[1, 3])),
        ("integer_nd", common::col_i64_shaped(&[2, 2], &[1, 2, 3, 4])),
        ("label", common::col_codes(&[0, 1], labels)),
    ];
    let mut schema = Schema::new();
    for (name, column) in &columns {
        let shape = match &column.shape()[1..] {
            [] => ColumnShape::Scalar,
            trailing => ColumnShape::Fixed(trailing.to_vec()),
        };
        schema = schema.column(*name, column.dtype(), shape).expect("schema");
    }
    let schema = Arc::new(schema.timestamp_key("timestamp").expect("schema"));
    let mut store = DataStore::new(schema.store_schema().clone());
    for (name, column) in columns {
        store = store.with_column(name, column).expect("col");
    }

    let row = TrajectoryView::new(sorted_view(Arc::new(store), schema))
        .slice(1..2)
        .expect("slice");
    let sampled = row.sample(&[3.0, 3.0]).expect("sample");
    assert_eq!(sampled.timestamps().to_vec(), vec![3.0, 3.0]);
    let sampled = sampled.as_collection().store();
    let column = |name: &str| sampled.column(&ColumnKey::new(name)).expect("column");
    let floats = |name| -> Vec<f64> {
        column(name)
            .as_f64_view()
            .expect("f64")
            .iter()
            .copied()
            .collect()
    };
    let integers = |name| -> Vec<i64> {
        column(name)
            .as_i64_view()
            .expect("i64")
            .iter()
            .copied()
            .collect()
    };
    assert_eq!(floats("float"), vec![30.0, 30.0]);
    assert_eq!(floats("float_nd"), vec![3.0, 4.0, 3.0, 4.0]);
    assert_eq!(integers("integer"), vec![3, 3]);
    assert_eq!(integers("integer_nd"), vec![3, 4, 3, 4]);
    let codes = column("label").as_u8_view().expect("u8");
    assert_eq!(codes.iter().copied().collect::<Vec<u8>>(), vec![1, 1]);

    assert!(matches!(
        row.sample(&[3.5]),
        Err(Error::OutOfInterval { .. })
    ));
}

#[test]
fn sampling_no_timestamps_returns_an_empty_view() {
    for timestamps in [vec![3.0], vec![3.0, 4.0]] {
        let sampled = trajectory_with_schema_timestep(&timestamps, None)
            .sample(&[])
            .expect("sample");
        assert!(sampled.is_empty());
        assert_eq!(sampled.as_collection().keys().len(), 2);
    }
}

#[test]
fn grid_transform_errors_without_a_timestep_or_rows() {
    let undeclared = trajectory_with_schema_timestep(&[3.0], None)
        .interpolate(None)
        .expect("interpolate");
    assert_eq!(
        undeclared.grid_transform(),
        Err(Error::InsufficientDataForTimestep)
    );

    let empty = trajectory_with_schema_timestep(&[], Some(Timestep::Float(0.5)))
        .interpolate(None)
        .expect("interpolate");
    assert_eq!(empty.grid_transform(), Err(Error::Empty));
}

// --- completeness at the declared timestep ---

/// Whether both trajectories read the same store.
fn shares_store<A, B>(a: &TrajectoryView<A>, b: &TrajectoryView<B>) -> bool {
    Arc::ptr_eq(a.as_collection().store(), b.as_collection().store())
}

#[test]
fn interpolate_resamples_to_the_declared_timestep() {
    for (timestamps, declared, len) in [
        ([0.0, 1.0, 2.0, 3.0, 4.0], Timestep::Float(0.5), 9),
        ([0.0, 2.0, 4.0, 8.0, 10.0], Timestep::Integer(2), 6),
    ] {
        let undeclared = trajectory_with_schema_timestep(&timestamps, None);
        for trajectory in [
            trajectory_with_schema_timestep(&timestamps, Some(declared)),
            TrajectoryView::with_timestep(undeclared.as_timestamped().clone(), declared)
                .expect("timestep"),
        ] {
            assert!(!trajectory.is_complete());
            assert_eq!(trajectory.interpolated_length(None), Ok(len));

            let complete = trajectory.interpolate(None).expect("interpolate");
            let grid: Vec<f64> = (0..len).map(|i| i as f64 * declared.as_f64()).collect();
            assert_eq!(complete.timestamps().to_vec(), grid);
            assert_eq!(x_values(&complete), grid);

            let quantized = complete
                .map_timestamps(None)
                .expect("map")
                .try_quantize()
                .expect("quantize");
            assert_eq!(
                (quantized.start_timestamp(), quantized.end_timestamp()),
                (0, len as i64 - 1)
            );
        }
    }
}

/// The error for a declared `timestep` that leaves out `row`.
fn left_out(timestep: f64, row: usize, timestamp: f64) -> String {
    format!(
        "the declared timestep {timestep} leaves out row {row} with the stored timestamp \
         {timestamp}; declare the spacing of the rows, or call interpolate({timestep}) on the \
         trajectory to keep fewer rows"
    )
}

/// The errors of the methods that read the declared timestep where none is passed.
fn declared_timestep_errors(trajectory: &TrajectoryView) -> [Option<String>; 2] {
    [
        trajectory.interpolated_length(None).err(),
        trajectory.interpolate(None).err(),
    ]
    .map(|error| error.map(|error| error.to_string()))
}

#[test]
fn a_declared_timestep_has_to_use_every_row() {
    let far = |i: usize| 1.7e9 + i as f64 * 0.04;
    for (timestamps, declared, row) in [
        ((0..9).map(f64::from).collect(), 2.0, 1),
        ((0..9).map(|i| f64::from(i) * 0.04).collect(), 0.08, 1),
        ((0..9).map(far).collect::<Vec<_>>(), 0.08, 1),
        (vec![0.3, 1.3, 2.3, 3.3, 4.3], 2.0, 1),
        (vec![0.0, 1.0, 1.5, 2.0, 3.0, 4.0], 1.0, 2),
        // Neighbors within the grid tolerance of a timestamp of the grid.
        (vec![0.0, 0.99995, 1.5, 2.0, 3.0], 1.0, 2),
        (vec![0.0, 1.0, 1.5, 2.00005, 3.0], 1.0, 2),
        (vec![0.0, 1.0, 1.2, 1.4, 4.0], 1.0, 2),
        (vec![0.0, 1.2, 1.5, 1.8, 3.0], 1.0, 2),
        // The later of two rows with one timestamp stands for both.
        (vec![0.0, 1.0, 1.5, 1.5, 2.0], 1.0, 3),
    ] {
        let timestep = Timestep::Float(declared);
        let trajectory = trajectory_with_schema_timestep(&timestamps, Some(timestep));
        let error = Some(left_out(declared, row, timestamps[row]));
        assert_eq!(
            declared_timestep_errors(&trajectory),
            [error.clone(), error]
        );

        let passed = trajectory.interpolate(Some(timestep)).expect("interpolate");
        assert_eq!(
            trajectory.interpolated_length(Some(timestep)),
            Ok(passed.len())
        );
        assert!(passed.interpolate(None).is_ok());
    }
}

#[test]
fn a_declared_timestep_interpolates_between_rows_off_its_grid() {
    let one = Some(Timestep::Integer(1));
    for (timestamps, expected) in [
        (vec![0.0, 1.0, 3.0, 4.0], vec![0.0, 1.0, 2.0, 3.0, 4.0]),
        (
            vec![0.0, 1.02, 1.97, 3.01, 4.0],
            vec![0.0, 1.0, 2.0, 3.0, 4.0],
        ),
        (vec![0.0, 0.5, 2.0], vec![0.0, 1.0, 2.0]),
        (vec![0.0, 0.8, 1.3, 2.0], vec![0.0, 1.0, 2.0]),
        // Within the grid tolerance of a timestamp of the grid.
        (vec![0.0, 1.0, 1.00005, 2.0], vec![0.0, 1.0, 2.0]),
        (vec![0.0, 0.99995, 1.0, 2.0], vec![0.0, 1.0, 2.0]),
        // Rows that share a timestamp.
        (vec![0.0, 1.4, 1.4, 2.0], vec![0.0, 1.0, 2.0]),
        (vec![0.0, 0.0, 2.0, 2.0], vec![0.0, 1.0, 2.0]),
        (vec![3.0], vec![3.0]),
    ] {
        let trajectory = trajectory_with_schema_timestep(&timestamps, one);
        assert_eq!(declared_timestep_errors(&trajectory), [None, None]);
        let complete = trajectory.interpolate(None).expect("interpolate");
        assert_eq!(complete.timestamps().to_vec(), expected);
    }
}

#[test]
fn a_declared_timestep_is_checked_on_the_stored_timestamps() {
    let declared = Timestep::Float(0.5);
    let mapped = trajectory_with_schema_timestep(&[1.0, 1.25, 1.5], Some(declared))
        .map_timestamps(TimestampTransform::grid(1.0, 0.5))
        .expect("map");
    let error = left_out(0.5, 1, 1.25);
    assert_eq!(
        declared_timestep_errors(&mapped),
        [Some(error.clone()), Some(error.clone())]
    );
    // The declared timestep is an effective timestep of 1.
    let quantized = mapped.quantize().map(|_| ()).map_err(|e| e.to_string());
    assert_eq!(quantized, Err(error));
    let passed = mapped.interpolate(Some(declared)).expect("interpolate");
    assert_eq!(passed.timestamps().to_vec(), vec![0.0, 1.0]);
}

#[test]
fn quantize_uses_the_rows_that_another_declared_timestep_leaves_out() {
    let timestamps = [0.0, 1.0, 2.0, 3.0, 4.0];
    let trajectory = trajectory_with_schema_timestep(&timestamps, Some(Timestep::Integer(2)));
    assert!(trajectory.interpolate(None).is_err());
    let quantized = trajectory.quantize().expect("quantize");
    assert_eq!(quantized.timestamps().to_vec(), timestamps);
}

#[test]
fn a_declared_timestep_refuses_the_rows_that_an_interpolation_does_not_use() {
    let one = Timestep::Integer(1);
    // Every choice of rows between 0 and 2 at multiples of 0.25.
    for chosen in 0u32..1 << 7 {
        let between = (0..7).filter(|bit| chosen >> bit & 1 == 1);
        let timestamps: Vec<f64> = [0.0]
            .into_iter()
            .chain(between.map(|bit| f64::from(bit + 1) * 0.25))
            .chain([2.0])
            .collect();
        let is_used = |row: usize| {
            let mut x = vec![0.0; timestamps.len()];
            x[row] = 1.0;
            let filled = trajectory_with_x(&timestamps, &x, None).interpolate(Some(one));
            x_values(&filled.expect("interpolate"))
                .iter()
                .any(|&x| x > 0.0)
        };
        let error = (0..timestamps.len())
            .find(|&row| !is_used(row))
            .map(|row| left_out(1.0, row, timestamps[row]));
        let trajectory = trajectory_with_schema_timestep(&timestamps, Some(one));
        assert_eq!(
            declared_timestep_errors(&trajectory),
            [error.clone(), error],
            "{timestamps:?}"
        );
    }
}

#[test]
fn a_declared_timestep_cannot_leave_out_samples() {
    let sampled = trajectory_with_schema_timestep(&[0.0, 1.0, 2.0], Some(Timestep::Integer(1)))
        .interpolate(None)
        .and_then(|complete| complete.sample(&[0.0, 0.5, 1.0, 2.0]))
        .expect("sample");
    let error = Some(left_out(1.0, 1, 0.5));
    assert_eq!(declared_timestep_errors(&sampled), [error.clone(), error]);
}

#[test]
fn interpolate_shares_rows_already_at_the_timestep() {
    for (timestamps, declared) in [
        ([0.0, 2.0, 4.0], Some(Timestep::Integer(2))),
        ([0.0, 1.0, 2.0], Some(Timestep::Integer(1))),
        ([0.0, 0.5, 1.0], None),
    ] {
        let trajectory = trajectory_with_schema_timestep(&timestamps, declared);
        assert!(trajectory.is_complete());
        let complete = trajectory.interpolate(None).expect("interpolate");
        assert!(shares_store(&trajectory, &complete));
    }
}

#[test]
fn interpolate_resamples_to_an_explicit_timestep() {
    let trajectory = trajectory_with_schema_timestep(&[0.0, 2.0, 4.0], Some(Timestep::Integer(2)));
    let complete = trajectory.interpolate(None).expect("interpolate");
    for (timestep, len) in [
        (Timestep::Integer(1), 5),
        (Timestep::Float(0.5), 9),
        (Timestep::Integer(4), 2),
    ] {
        let from_incomplete = trajectory.interpolate(Some(timestep)).expect("interpolate");
        let from_complete = complete.interpolate(Some(timestep)).expect("interpolate");
        assert_eq!((from_incomplete.len(), from_complete.len()), (len, len));
    }
}

#[test]
fn interpolate_to_an_explicit_timestep_does_not_depend_on_an_inferred_one() {
    let complete = trajectory_with_schema_timestep(&irregular_timestamps(), None)
        .interpolate(Some(Timestep::Float(1.0 / 30.0)))
        .expect("interpolate");
    assert_eq!(complete.len(), 901);
}

#[test]
fn interpolate_fills_gaps_at_declared_and_inferred_timesteps() {
    for (timestamps, declared) in [
        (vec![0.0, 1.0, 3.0, 4.0], Some(Timestep::Integer(1))),
        (vec![0.0, 1.0, 3.0, 4.0], None),
        // Whole-number timestamps infer a spacing of 1.
        (vec![0.0, 2.0, 4.0], None),
    ] {
        let trajectory = trajectory_with_schema_timestep(&timestamps, declared);
        assert!(!trajectory.is_complete());
        let complete = trajectory.interpolate(None).expect("interpolate");
        assert_eq!(
            complete.timestamps().to_vec(),
            vec![0.0, 1.0, 2.0, 3.0, 4.0]
        );
    }
}

#[test]
fn is_complete_checks_every_row_against_the_grid() {
    // First row, last row, and row count fit a timestep of 1.
    let trajectory = trajectory_with_schema_timestep(&[0.0, 0.5, 2.0], Some(Timestep::Integer(1)));
    assert!(!trajectory.is_complete());
    let complete = trajectory.interpolate(None).expect("interpolate");
    assert_eq!(complete.timestamps().to_vec(), vec![0.0, 1.0, 2.0]);
}

#[test]
fn is_complete_absorbs_float_rounding() {
    for (start, timestep, len) in [
        (0.0, 1.0 / 30.0, 1_000_000),
        // Neighboring floats near 1e9 lie about 1e-7 apart.
        (1e9, 1000.0 / 30.0, 1_000),
    ] {
        let mut timestamps: Vec<f64> = (0..len).map(|i| start + i as f64 * timestep).collect();
        let declared = Some(Timestep::Float(timestep));
        assert!(trajectory_with_schema_timestep(&timestamps, declared).is_complete());

        timestamps.remove(len / 2);
        assert!(!trajectory_with_schema_timestep(&timestamps, declared).is_complete());
    }
}

// --- one tolerance for every grid check ---

/// `len` timestamps spaced `timestep` apart from `start`.
fn spaced_timestamps(start: f64, timestep: f64, len: usize) -> Vec<f64> {
    (0..len).map(|i| start + i as f64 * timestep).collect()
}

/// `timestamps` rounded to `decimals` places.
fn round_to(decimals: i32, timestamps: Vec<f64>) -> Vec<f64> {
    let factor = 10f64.powi(decimals);
    timestamps
        .into_iter()
        .map(|t| (t * factor).round() / factor)
        .collect()
}

/// `len` timestamps spaced 1/30 apart from zero, rounded to `decimals` places.
fn rounded_timestamps(decimals: i32, len: usize) -> Vec<f64> {
    round_to(decimals, spaced_timestamps(0.0, 1.0 / 30.0, len))
}

/// Timestamps from 0 to 30 with one row off the grid of the others, and no common
/// timestep.
fn irregular_timestamps() -> Vec<f64> {
    let mut timestamps = rounded_timestamps(8, 901);
    timestamps[450] += 0.01;
    timestamps
}

#[test]
fn float_rounding_does_not_prevent_quantization() {
    let accumulated = |timestep: f64| -> Vec<f64> {
        std::iter::repeat_n(timestep, 10_000)
            .scan(0.0, |sum, step| {
                *sum += step;
                Some(*sum)
            })
            .collect()
    };
    let unix_epoch_seconds = 1.7e9;
    let mut cases = vec![];
    for timestep in [0.04, 1.0 / 30.0] {
        cases.push((timestep, spaced_timestamps(1e6, timestep, 1000)));
        cases.push((timestep, accumulated(timestep)));
        cases.push((
            timestep,
            spaced_timestamps(unix_epoch_seconds, timestep, 1000),
        ));
    }
    for decimals in [7, 8] {
        for len in [900, 902] {
            cases.push((1.0 / 30.0, rounded_timestamps(decimals, len)));
        }
    }

    for (case, (timestep, timestamps)) in cases.into_iter().enumerate() {
        let mut gappy = timestamps.clone();
        gappy.remove(timestamps.len() / 2);
        for rows in [&timestamps, &gappy] {
            let quantized = trajectory_with_schema_timestep(rows, Some(Timestep::Float(timestep)))
                .interpolate(None)
                .and_then(|complete| complete.map_timestamps(None))
                .and_then(|gridded| gridded.try_quantize())
                .unwrap_or_else(|error| panic!("case {case}, {} rows: {error}", rows.len()));
            assert_eq!(
                (quantized.start_timestamp(), quantized.end_timestamp()),
                (0, timestamps.len() as i64 - 1)
            );
        }
    }
}

#[test]
fn a_start_between_grid_positions_is_not_quantizable() {
    let shared_grid = TimestampTransform::grid(0.0, 0.5);
    let quantize_from = |start: f64| {
        trajectory_with_schema_timestep(
            &spaced_timestamps(start, 0.5, 4),
            Some(Timestep::Float(0.5)),
        )
        .interpolate(None)
        .expect("interpolate")
        .map_timestamps(Some(shared_grid))
        .expect("map")
        .try_quantize()
        .map(|quantized| quantized.start_timestamp())
    };
    assert_eq!(quantize_from(1.0), Ok(2));
    assert_eq!(
        quantize_from(0.3),
        Err(Error::TimestampNotWhole { timestamp: 0.6 })
    );
}

#[test]
fn a_gap_is_found_where_floats_are_a_quarter_step_apart() {
    let start = 2e15;
    let gappy = [start, start + 1.0, start + 3.0];
    assert!(!trajectory_with_schema_timestep(&gappy, None).is_quantized());
    assert!(!trajectory_with_schema_timestep(&gappy, Some(Timestep::Integer(1))).is_complete());
}

#[test]
fn inferred_timestep_is_an_integer_on_whole_timestamps_only() {
    for (timestamps, timestep) in [
        (vec![0.0, 1.0, 3.0], Timestep::Integer(1)),
        (vec![0.0, 2.0, 4.0], Timestep::Integer(1)),
        (vec![0.0, 0.0, 2.0], Timestep::Integer(1)),
        (vec![0.0, 1.0 + 1e-8, 2.0], Timestep::Integer(1)),
        (vec![0.3, 1.3, 2.3], Timestep::Float(1.0)),
        (vec![0.0, 0.5, 1.0], Timestep::Float(0.5)),
        (vec![0.0, 1e-7, 2e-7], Timestep::Float(1e-7)),
        (vec![-4.0, -2.0, 2.0], Timestep::Integer(1)),
    ] {
        let trajectory = trajectory_with_schema_timestep(&timestamps, None);
        assert_eq!(trajectory.timestep(), Ok(timestep), "{timestamps:?}");
    }
}

#[test]
fn inferred_timestep_is_the_smallest_spacing_of_a_grid() {
    for (timestamps, timestep) in [
        (vec![0.0, 0.5, 1.5], 0.5),
        (vec![0.0, 1.5, 4.5], 1.5),
        (vec![0.5, 2.5, 6.5], 2.0),
        (vec![0.0, 0.0, 0.4, 0.8], 0.4),
        // Float rounding shortens some of these spacings.
        ((0..3000).map(|k| 100.0 + k as f64 * 1e-7).collect(), 1e-7),
        (vec![-0.8, -0.4, 0.4], 0.4),
        (spaced_timestamps(1e5, 0.04, 3000), 0.04),
        (spaced_timestamps(1e5, 1.0 / 30.0, 3000), 1.0 / 30.0),
    ] {
        let trajectory = trajectory_with_schema_timestep(&timestamps, None);
        assert_eq!(trajectory.timestep(), Ok(Timestep::Float(timestep)));
    }
}

#[test]
fn inferred_timestep_off_the_grid_is_the_greatest_common_divisor() {
    for (timestamps, timestep) in [
        (vec![0.0, 1.0, 2.5], 0.5),
        (vec![0.0, 0.8, 2.0], 0.4),
        // The last row is a quarter step off a grid with a spacing of 1.
        (vec![0.0, 1.0, 1e6 + 0.25], 0.25),
        (rounded_timestamps(3, 900), 0.001),
    ] {
        let trajectory = trajectory_with_schema_timestep(&timestamps, None);
        assert_eq!(trajectory.timestep(), Ok(Timestep::Float(timestep)));
    }
}

#[test]
fn undeclared_timestamps_at_an_uneven_rate_quantize() {
    for first in [0, 8_991_000] {
        let len = 3000;
        let timestamps: Vec<f64> = (first..first + len).map(|k| k as f64 / 29.97).collect();
        let mut gappy = timestamps.clone();
        gappy.drain(1000..1500);
        for (rows, is_complete) in [(&timestamps, true), (&gappy, false)] {
            let trajectory = trajectory_with_schema_timestep(rows, None);
            let timestep = trajectory.timestep().expect("timestep").as_f64();
            assert!((timestep - 1.0 / 29.97).abs() < 1e-15, "{timestep}");
            assert_eq!(trajectory.is_complete(), is_complete);
            let quantized = trajectory
                .interpolate(None)
                .and_then(|complete| complete.map_timestamps(None))
                .and_then(|gridded| gridded.try_quantize())
                .expect("quantize");
            assert_eq!(
                (quantized.start_timestamp(), quantized.end_timestamp()),
                (0, i64::from(len) - 1)
            );
        }
    }
}

#[test]
fn timestamps_without_a_common_timestep_are_an_error() {
    let trajectory = trajectory_with_schema_timestep(&irregular_timestamps(), None);
    assert!(!trajectory.is_complete());
    assert!(!trajectory.is_quantized());
    for result in [
        trajectory.timestep().map(|_| ()),
        trajectory.interpolated_length(None).map(|_| ()),
        trajectory.interpolate(None).map(|_| ()),
    ] {
        assert_eq!(result, Err(Error::NoCommonTimestep));
    }
}

#[test]
fn a_spacing_below_the_smallest_one_is_not_ignored() {
    let next_float = 1.7e9_f64.next_up();
    for timestamps in [
        spaced_timestamps(0.0, 5e-8, 5),
        vec![0.0, 5e-8, 1e-7, 1.5e-7, 0.5],
        vec![0.0, 1e-9, 1.0, 2.0],
        // Neighboring floats near 1.7e9 lie 2.4e-7 apart.
        vec![1.7e9, next_float, 1.7e9 + 1.0, 1.7e9 + 2.0],
        vec![1.7e9 - 0.5, 1.7e9, next_float, 1.7e9 + 0.5],
    ] {
        let trajectory = trajectory_with_schema_timestep(&timestamps, None);
        assert_eq!(
            trajectory.timestep(),
            Err(Error::NoCommonTimestep),
            "{timestamps:?}"
        );
    }
}

/// Rows at the positions `steps` of a grid at `rate`, whose position 0 is `first`.
fn rows_at(rate: f64, first: u64, steps: &[u64]) -> Vec<f64> {
    steps.iter().map(|k| (first + k) as f64 / rate).collect()
}

#[test]
fn a_divisor_near_the_float_resolution_is_not_a_timestep() {
    // No two rows are one step apart. Floats near 1.7e9 lie 2.4e-7 apart.
    let steps = [1, 4, 6, 8, 11, 13, 16, 18, 21, 24];
    let late = trajectory_with_schema_timestep(&rows_at(25.0, 42_500_000_000, &steps), None);
    assert_eq!(late.timestep(), Err(Error::NoCommonTimestep));
    assert_eq!(late.interpolated_length(None), Err(Error::NoCommonTimestep));

    let mut off_grid = rows_at(29.97, 8_991_000, &[0, 1, 2, 3, 4]);
    off_grid[2] += 0.001;
    let off_grid = trajectory_with_schema_timestep(&off_grid, None);
    assert_eq!(off_grid.timestep(), Err(Error::NoCommonTimestep));

    let early = trajectory_with_schema_timestep(&rows_at(25.0, 0, &steps), None);
    assert_eq!(early.timestep(), Ok(Timestep::Float(0.04)));
    // Floats represent these rows exactly.
    let exact = [1.7e9, 1.7e9 + 1.0, 1.7e9 + 2.5];
    let exact = trajectory_with_schema_timestep(&exact, None);
    assert_eq!(exact.timestep(), Ok(Timestep::Float(0.5)));
}

#[test]
fn a_long_gap_after_few_rows_does_not_shift_the_step_count() {
    for (rate, first, gap) in [
        (25.0, 42_500_000_028, 180_089),
        (100.0, 170_000_000_412, 42_606),
        (30.0, 51_000_000_888, 146_007),
    ] {
        let rows = rows_at(rate, first, &[0, 1, gap, gap + 1, gap + 2]);
        let trajectory = trajectory_with_schema_timestep(&rows, None);
        assert_eq!(
            trajectory.interpolated_length(None),
            Err(Error::NoCommonTimestep)
        );
    }
    // Early timestamps leave the step count certain.
    let early = rows_at(29.97, 0, &[0, 1, 1_000_000]);
    let early = trajectory_with_schema_timestep(&early, None);
    assert_eq!(early.interpolated_length(None), Ok(1_000_001));
}

#[test]
fn an_inferred_length_is_right_or_an_error() {
    let mut state = 7u64;
    // A linear congruential generator; its high bits are the random ones.
    let mut random_below = |limit: u64| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) % limit
    };
    for case in 0..20_000 {
        let rate = [25.0, 30.0, 29.97, 100.0][case % 4];
        let start = [0.0, 3e5, 1.7e9][case % 3];
        let first = (start * rate) as u64 + random_below(1000);
        let mut steps = vec![0];
        let mut append = |gap: u64| steps.push(steps[steps.len() - 1] + gap);
        // The greatest common divisor of the gaps is 1.
        if random_below(2) == 0 {
            append(1);
            let magnitude = random_below(20);
            append(1 + random_below(2 << magnitude));
            (0..random_below(5)).for_each(|_| append(1));
        } else {
            append(2);
            append(3);
            (0..random_below(20)).for_each(|_| append(2 + random_below(4)));
        }
        let rows = rows_at(rate, first, &steps);
        if rows.iter().all(|t| t.fract() == 0.0) {
            continue;
        }
        let length = trajectory_with_schema_timestep(&rows, None).interpolated_length(None);
        let last = steps[steps.len() - 1] as usize;
        let may_be_refused = start > 0.0;
        assert!(
            length == Ok(last + 1) || may_be_refused && length == Err(Error::NoCommonTimestep),
            "rate {rate} from {first}, {steps:?}: {length:?}"
        );
    }
}

#[test]
fn an_uneven_timestep_is_reported_as_inferred_or_requested() {
    // The common timestep is about 2e-5, and 8 decimals round the first gap of 33317
    // steps.
    let timestamps = [0.0, 0.66666667, 1.3022381];
    let duration = timestamps[2];
    let undeclared = trajectory_with_schema_timestep(&timestamps, None);
    let timestep = undeclared.timestep().expect("timestep").as_f64();
    let inferred = Err(Error::InvalidTimestep {
        timestep,
        duration,
        inferred: true,
    });
    assert_eq!(undeclared.interpolated_length(None), inferred);
    assert_eq!(
        undeclared.interpolate(None).map(|view| view.len()),
        inferred
    );

    let uneven = Some(Timestep::Float(0.05));
    let declared = trajectory_with_schema_timestep(&timestamps, uneven);
    let requested = Err(Error::InvalidTimestep {
        timestep: 0.05,
        duration,
        inferred: false,
    });
    assert_eq!(undeclared.interpolated_length(uneven), requested);
    assert_eq!(declared.interpolated_length(None), requested);
    assert_eq!(declared.interpolate(None).map(|view| view.len()), requested);
}

#[test]
fn interpolate_refuses_a_fill_beyond_one_gibibyte_at_an_inferred_timestep() {
    // One row lies between the positions of the others. All are whole microseconds.
    let mut timestamps = rounded_timestamps(6, 3001);
    timestamps[450] += 0.01;
    let undeclared = trajectory_with_schema_timestep(&timestamps, None);
    let target_rows = undeclared.interpolated_length(None).expect("length");
    assert_eq!(target_rows, 100_000_001);
    match undeclared.interpolate(None).map(|complete| complete.len()) {
        Err(Error::InferredTimestepTooSmall {
            timestep,
            rows,
            target_rows: refused_rows,
        }) => {
            assert_eq!(undeclared.timestep(), Ok(Timestep::Float(timestep)));
            assert_eq!((rows, refused_rows), (3001, target_rows));
        }
        other => panic!("{other:?}"),
    }

    let timestep = Some(Timestep::Float(1.0 / 30.0));
    let passed = undeclared.interpolate(timestep).expect("interpolate");
    let declared = trajectory_with_schema_timestep(&timestamps, timestep)
        .interpolate(None)
        .expect("interpolate");
    assert_eq!((passed.len(), declared.len()), (3001, 3001));
}

#[test]
fn timestamps_rounded_to_microseconds_have_the_timestep_of_their_rate() {
    for (rate, timestep, starts) in [
        (30.0, 1.0 / 30.0, &[0, 10, 300_000][..]),
        (29.97, 100.0 / 2997.0, &[0, 10, 300_000]),
        (120.0, 1.0 / 120.0, &[0, 10, 300_000]),
        // A rounded start uses up the tolerance at this rate.
        (240.0, 1.0 / 240.0, &[0]),
    ] {
        for &first in starts {
            let len = 3001;
            let exact = (first..first + len).map(|k| k as f64 / rate).collect();
            let timestamps = round_to(6, exact);
            let mut gappy = timestamps.clone();
            gappy.drain(5..2000);
            for (rows, is_complete) in [(&timestamps, true), (&gappy, false)] {
                let trajectory = trajectory_with_schema_timestep(rows, None);
                assert_eq!(trajectory.timestep(), Ok(Timestep::Float(timestep)));
                assert_eq!(trajectory.is_complete(), is_complete);
                let declared = Some(Timestep::Float(timestep));
                for filled in [
                    trajectory.interpolate(None),
                    trajectory.interpolate(declared),
                ] {
                    assert_eq!(filled.map(|filled| filled.len()), Ok(len));
                }
            }
        }
    }
    let short = trajectory_with_schema_timestep(&rounded_timestamps(6, 5), None);
    assert_eq!(short.timestep(), Ok(Timestep::Float(1.0 / 30.0)));
    assert!(short.is_complete());
}

#[test]
fn a_row_off_by_less_than_the_tolerance_counts_as_regular() {
    for (timestamps, timestep) in [
        (vec![0.0, 1.0, 2.00005], Timestep::Integer(1)),
        (vec![0.0, 1.0, 2.001], Timestep::Float(0.001)),
        // Every row lies on this grid without a tolerance.
        (
            spaced_timestamps(0.0, 1.00001, 10),
            Timestep::Float(1.00001),
        ),
    ] {
        let trajectory = trajectory_with_schema_timestep(&timestamps, None);
        assert_eq!(trajectory.timestep(), Ok(timestep));
    }
}

#[test]
fn an_imprecise_timestep_is_refused_where_it_miscounts_the_steps() {
    let digits = 0.033333;
    let thirtieth = 1.0 / 30.0;
    let filled = |timestamps: &[f64], timestep: f64| {
        let trajectory = trajectory_with_schema_timestep(timestamps, None);
        let timestep = Some(Timestep::Float(timestep));
        let filled = trajectory.interpolate(timestep).map(|view| view.len());
        assert_eq!(trajectory.interpolated_length(timestep), filled);
        filled
    };
    let mut gappy = spaced_timestamps(0.0, thirtieth, 100_000);
    gappy.drain(5000..9000);
    // The grid of the imprecise timestep holds every row, one position too late at the end.
    let long_gap = |rate: f64, rows: f64| [0.0, 1.0, 2.0, rows].map(|row| row / rate).to_vec();
    for (timestamps, timestep, spacing) in [
        (long_gap(30.0, 1e5), digits, thirtieth),
        (long_gap(0.03, 1e6), 33.3333, 1.0 / 0.03),
        (
            spaced_timestamps(0.0, thirtieth, 100_000),
            digits,
            thirtieth,
        ),
        (gappy, digits, thirtieth),
        (rounded_timestamps(6, 100_000), digits, thirtieth),
        (spaced_timestamps(0.0, digits, 100_001), thirtieth, digits),
        (
            spaced_timestamps(0.0, thirtieth, 10_000),
            0.03333,
            thirtieth,
        ),
    ] {
        match filled(&timestamps, timestep) {
            Err(Error::ImpreciseTimestep {
                timestep: refused,
                spacing: found,
            }) => {
                assert_eq!(refused, timestep);
                assert!((found - spacing).abs() < 1e-10, "{found}");
            }
            other => panic!("{timestep} on {spacing}: {other:?}"),
        }
    }
    assert_eq!(filled(&rounded_timestamps(6, 11), digits), Ok(11));
    let uneven = filled(&spaced_timestamps(0.0, thirtieth, 3001), digits);
    assert!(matches!(uneven, Err(Error::InvalidTimestep { .. })));
    // Another rate resamples.
    let rows = spaced_timestamps(0.0, 1.0 / 29.97, 1000);
    assert_eq!(filled(&rows, thirtieth), Ok(1001));
    assert_eq!(filled(&spaced_timestamps(0.0, 0.04, 26), thirtieth), Ok(31));
}

#[test]
fn a_precise_timestep_is_accepted_after_a_long_gap() {
    // Rows 2, 3, 4 and 45504 at 60 per second. The rounding of the first three rows adds
    // up to one step over the gap.
    let timestamps = [0.033333, 0.05, 0.066667, 758.4];
    let trajectory = trajectory_with_schema_timestep(&timestamps, None);
    let timestep = Some(Timestep::Float(1.0 / 60.0));
    assert_eq!(trajectory.interpolated_length(timestep), Ok(45503));
    let filled = trajectory.interpolate(timestep).expect("interpolate");
    assert_eq!(filled.len(), 45503);
}

#[test]
fn whole_timestamps_shifted_near_zero_infer_an_integer_timestep() {
    let shifted = trajectory_with_schema_timestep(&spaced_timestamps(1.7e9, 1.0, 3), None)
        .map_timestamps(TimestampTransform::new(1.7e9, 1.0))
        .expect("map");
    assert_eq!(shifted.timestep(), Ok(Timestep::Integer(1)));
}

/// NaN values do not equal themselves.
fn bits(values: &[f64]) -> Vec<Option<u64>> {
    let bits = |value: &f64| (!value.is_nan()).then_some(value.to_bits());
    values.iter().map(bits).collect()
}

#[test]
fn filling_a_gap_keeps_recorded_values_beside_nan() {
    const NAN: f64 = f64::NAN;
    // Row 5 is missing.
    let steps = [0, 1, 2, 3, 4, 6, 7, 8];
    let x = [1.0, NAN, 3.0, 4.0, NAN, 7.0, 8.0, NAN];
    let filled = [1.0, NAN, 3.0, 4.0, NAN, NAN, 7.0, 8.0, NAN];
    let exact = rows_at(30.0, 1, &steps);
    for timestamps in [round_to(6, exact.clone()), exact] {
        for declared in [None, Some(Timestep::Float(1.0 / 30.0))] {
            let trajectory = trajectory_with_x(&timestamps, &x, declared);
            let complete = trajectory.interpolate(None).expect("interpolate");
            let values = x_values(&complete);
            assert_eq!(values.len(), filled.len());
            for (value, expected) in values.iter().zip(filled) {
                let is_kept = (value - expected).abs() < 1e-4;
                assert!(is_kept || value.is_nan() && expected.is_nan(), "{values:?}");
            }
        }
    }
}

#[test]
fn filling_a_gap_keeps_the_last_row_after_nan() {
    let x = [f64::INFINITY, 1.0, f64::NAN, 4.0];
    let trajectory = trajectory_with_x(&[0.0, 1.0, 3.0, 4.0], &x, None);
    let complete = trajectory.interpolate(None).expect("interpolate");
    let filled = [f64::INFINITY, 1.0, f64::NAN, f64::NAN, 4.0];
    assert_eq!(bits(&x_values(&complete)), bits(&filled));
}

#[test]
fn a_filled_row_far_from_a_recorded_one_does_not_repeat_it() {
    // The first filled row lies within 1e-4 of the gap, and a whole step after row 0.
    let trajectory = trajectory_with_x(&[0.0, 20_000.0], &[1.0, f64::NAN], None);
    let complete = trajectory.interpolate(None).expect("interpolate");
    let values = x_values(&complete);
    assert_eq!(values[0], 1.0);
    assert!(values[1..].iter().all(|value| value.is_nan()));
}

#[test]
fn sampling_a_recorded_timestamp_returns_its_values() {
    let x = [1.0, f64::NAN, 3.0];
    let trajectory = trajectory_with_x(&[0.0, 1.0, 2.0], &x, None);
    let sampled = trajectory
        .sample(&[0.0, 1e-5, 1.0, 1.5, 2.0])
        .expect("sample");
    let expected = [1.0, f64::NAN, f64::NAN, f64::NAN, 3.0];
    assert_eq!(bits(&x_values(&sampled)), bits(&expected));
}

#[test]
fn interpolate_fills_the_gap_after_repeated_timestamps() {
    for declared in [None, Some(Timestep::Integer(1))] {
        let complete = trajectory_with_schema_timestep(&[0.0, 0.0, 2.0], declared)
            .interpolate(None)
            .expect("interpolate");
        assert_eq!(complete.timestamps().to_vec(), vec![0.0, 1.0, 2.0]);
    }
}

// --- resampling a partition ---

#[test]
fn resampling_a_partition_keeps_its_identity_and_group() {
    let labels = Arc::new(
        CategoricalDtype::new(vec!["none".into(), "first".into(), "second".into()]).expect("dtype"),
    );
    for (codes, timestamps) in [
        ([1, 1, 1, 2, 2, 2], [0.0, 1.0, 2.0, 0.0, 1.0, 2.0]),
        ([1, 2, 1, 2, 1, 2], [0.0, 0.0, 1.0, 1.0, 2.0, 2.0]),
    ] {
        let integers = common::col_i64(&codes.map(i64::from));
        let categorical = common::col_codes(&codes, Arc::clone(&labels));
        for identity in [integers, categorical] {
            let schema = Arc::new(
                Schema::new()
                    .column("timestamp", DType::F64, ColumnShape::Scalar)
                    .expect("schema")
                    .column("identity", identity.dtype(), ColumnShape::Scalar)
                    .expect("schema")
                    .column("group", DType::I64, ColumnShape::Scalar)
                    .expect("schema")
                    .timestamp_key("timestamp")
                    .expect("schema")
                    .identity_key("identity")
                    .expect("schema")
                    .group_key("group")
                    .expect("schema"),
            );
            let store = Arc::new(
                DataStore::new(schema.store_schema().clone())
                    .with_column("timestamp", common::col_f64(&timestamps))
                    .expect("col")
                    .with_column("identity", identity)
                    .expect("col")
                    .with_column("group", common::col_i64(&codes.map(|c| 10 * i64::from(c))))
                    .expect("col"),
            );
            let keys = [ColumnKey::new("identity"), ColumnKey::new("group")];
            let partitions = CollectionView::new(store)
                .partition_by(&keys)
                .expect("partition");
            for (key, partition) in partitions {
                let view = TimestampedView::<MaybeUnsorted>::new(partition, Arc::clone(&schema))
                    .expect("new")
                    .sort()
                    .expect("sort");
                let trajectory = TrajectoryView::new(view);
                let interpolated = trajectory
                    .interpolate(Some(Timestep::Float(0.5)))
                    .expect("interpolate");
                let sampled = trajectory.sample(&[0.5, 1.5]).expect("sample");
                for resampled in [interpolated.as_collection(), sampled.as_collection()] {
                    let groups = resampled.partition_by(&keys).expect("partition");
                    let group_keys: Vec<_> = groups.into_iter().map(|(key, _)| key).collect();
                    assert_eq!(group_keys, vec![key.clone()]);
                }
            }
        }
    }
}

// --- the scale of a sorted view ---

/// Whether `result` is refused for `scale`. NaN does not equal itself.
fn refuses_scale<T>(result: Result<T, Error>, scale: f64) -> bool {
    matches!(result, Err(Error::InvalidScale { scale: refused }) if refused.to_bits() == scale.to_bits())
}

#[test]
fn trajectories_refuse_a_scale_that_is_not_positive_and_finite() {
    let trajectory = trajectory_with_schema_timestep(&[1.0, 2.0, 3.0], None);
    let complete = trajectory.interpolate(None).expect("interpolate");
    let quantized = trajectory.quantize().expect("quantize");
    for scale in common::INVALID_SCALES {
        let transform = TimestampTransform::new(0.0, scale);
        assert!(refuses_scale(trajectory.map_timestamps(transform), scale));
        assert!(refuses_scale(
            complete.map_timestamps(Some(transform)),
            scale
        ));
        assert!(refuses_scale(quantized.map_timestamps(transform), scale));
    }
}

#[test]
fn trajectories_accept_a_scale_below_one() {
    let trajectory = trajectory_with_schema_timestep(&[1.0, 2.0, 3.0], None);
    let complete = trajectory.interpolate(None).expect("interpolate");
    let quantized = trajectory.quantize().expect("quantize");
    let halve = TimestampTransform::new(0.0, 0.5);
    let halved = [0.5, 1.0, 1.5];
    let mapped = trajectory.map_timestamps(halve).expect("map");
    assert_eq!(mapped.timestamps().to_vec(), halved);
    let mapped = complete.map_timestamps(Some(halve)).expect("map");
    assert_eq!(mapped.timestamps().to_vec(), halved);
    let sampled = mapped.sample(&[0.75]).expect("sample");
    assert_eq!(x_values(&sampled), vec![1.5]);
    assert!(matches!(
        quantized.map_timestamps(halve),
        Err(Error::NotWholeShift { .. })
    ));
}

#[test]
fn a_quantized_view_accepts_only_a_shift_by_whole_timestamps() {
    let quantized = trajectory_with_schema_timestep(&[3.0, 4.0, 5.0], None)
        .quantize()
        .expect("quantize");
    for (offset, scale) in [(0.5, 1.0), (0.0, 2.0), (0.0, 1.0 + 1e-4)] {
        let transform = TimestampTransform::new(offset, scale);
        assert!(matches!(
            quantized.map_timestamps(transform),
            Err(Error::NotWholeShift { offset: o, scale: s }) if (o, s) == (offset, scale)
        ));
    }
    let shifted = quantized
        .map_timestamps(TimestampTransform::new(3.0, 1.0))
        .expect("map");
    assert_eq!((shifted.start_timestamp(), shifted.end_timestamp()), (0, 2));
    let row = shifted.slice_at(1, 1).expect("row");
    assert_eq!(row.timestamps().to_vec(), vec![1.0]);
    assert_eq!(x_values(&row), vec![4.0]);
}

// --- time windows ---

#[test]
fn a_window_needs_ascending_bounds_within_the_timestamps() {
    let trajectory = trajectory_with_schema_timestep(&[1.0, 2.0, 3.0], None);
    let complete = trajectory.interpolate(None).expect("interpolate");
    let quantized = trajectory.quantize().expect("quantize");
    for (start, stop, outside) in [
        (3.0, 1.0, None),
        (4.0, 0.0, None),
        (0.5, 2.0, Some("start")),
        (f64::NAN, 2.0, Some("start")),
        (1.0, 3.5, Some("stop")),
        (2.0, f64::NAN, Some("stop")),
    ] {
        for error in [
            trajectory.as_timestamped().time_range(start, stop).err(),
            trajectory.slice_at(start, stop).err(),
            complete.slice_at(start, stop).err(),
        ] {
            match error {
                Some(Error::ReversedInterval { .. }) => assert_eq!(outside, None),
                Some(Error::OutOfInterval { argument, .. }) => assert_eq!(outside, Some(argument)),
                other => panic!("{start} to {stop}: {other:?}"),
            }
        }
    }
    for (start, stop) in [(3, 1), (2, i64::MIN)] {
        assert!(matches!(
            quantized.slice_at(start, stop),
            Err(Error::ReversedInterval { .. })
        ));
    }
    assert_eq!(trajectory.slice_at(1.2, 1.4).expect("window").len(), 0);
    assert_eq!(quantized.slice_at(2, 2).expect("window").len(), 1);
    assert!(matches!(
        quantized.slice_at(1, i64::MAX),
        Err(Error::OutOfInterval { .. })
    ));
}

// --- a declared or passed timestep ---

#[test]
fn a_declared_or_passed_timestep_must_be_positive_and_finite() {
    for timestep in common::INVALID_TIMESTEPS {
        for timestamps in [&[1.0][..], &[1.0, 2.0, 4.0]] {
            let trajectory = trajectory_with_schema_timestep(timestamps, None);
            let complete = trajectory.interpolate(None).expect("interpolate");
            let sorted = trajectory.as_timestamped().clone();
            for result in [
                common::simple_schema().timestep(timestep).map(|_| ()),
                TrajectoryView::with_timestep(sorted, timestep).map(|_| ()),
                trajectory.interpolated_length(Some(timestep)).map(|_| ()),
                trajectory.interpolate(Some(timestep)).map(|_| ()),
                trajectory.interpolate_inferred(timestep).map(|_| ()),
                complete.interpolated_length(Some(timestep)).map(|_| ()),
                complete.interpolate(Some(timestep)).map(|_| ()),
            ] {
                assert!(
                    matches!(result, Err(Error::TimestepNotPositive { .. })),
                    "{timestep:?} on {timestamps:?}: {result:?}"
                );
            }
        }
    }
}

#[test]
fn a_passed_timestep_must_be_positive_and_finite_on_the_raw_timestamps() {
    let trajectory = trajectory_with_schema_timestep(&[1.0, 2.0, 3.0], None);
    let with_scale = |scale: f64, timestep: f64| {
        let mapped = trajectory
            .map_timestamps(TimestampTransform::new(0.0, scale))
            .expect("map");
        TrajectoryView::with_timestep(mapped.as_timestamped().clone(), Timestep::Float(timestep))
    };
    for (scale, timestep) in [(1e-310, 1.0), (1e200, 1e-200)] {
        let result = with_scale(scale, timestep).map(|_| ());
        assert!(
            matches!(result, Err(Error::TimestepNotPositive { .. })),
            "{timestep} at {scale}: {result:?}"
        );
    }
    // The raw timestep is 1e20, a whole number beyond the range of an integer.
    let large = with_scale(1e-20, 1.0).expect("a finite raw timestep");
    assert_eq!(large.timestep(), Ok(Timestep::Integer(1)));
}

// --- a timestep that the caller infers ---

#[test]
fn interpolate_inferred_matches_interpolate_on_ordinary_data() {
    let timestep = Timestep::Float(0.5);
    for (timestamps, declared, is_complete) in [
        (&[0.0, 0.5, 2.0][..], None, false),
        (&[0.0, 0.5, 1.0], Some(timestep), true),
        (&[0.0, 0.5, 1.0], None, true),
        // Complete at a declared timestep of 1 only.
        (&[0.0, 1.0, 2.0], Some(Timestep::Integer(1)), false),
        (&[3.0], None, true),
    ] {
        let trajectory = trajectory_with_schema_timestep(timestamps, declared);
        let inferred = trajectory
            .interpolate_inferred(timestep)
            .expect("interpolate");
        let passed = trajectory.interpolate(Some(timestep)).expect("interpolate");
        assert_eq!(inferred.timestamps().to_vec(), passed.timestamps().to_vec());
        assert_eq!(x_values(&inferred), x_values(&passed));
        assert_eq!(inferred.timestep(), passed.timestep());
        assert_eq!(shares_store(&trajectory, &inferred), is_complete);
    }
}

#[test]
fn interpolate_inferred_reports_an_inferred_timestep() {
    let message = |timestamps: &[f64], timestep: f64| {
        trajectory_with_schema_timestep(timestamps, None)
            .interpolate_inferred(Timestep::Float(timestep))
            .map(|complete| complete.len())
            .expect_err("a refused timestep")
            .to_string()
    };
    assert_eq!(
        message(&[0.5, 100.5, 200.5], 1e-6),
        "filling 3 rows at the inferred timestep 1e-6 gives 200000000 rows and adds more than \
         1 GiB; declare the timestep in the schema or pass one"
    );
    assert_eq!(
        message(&[0.0, 0.5, 2.0], 0.3),
        "the rows span 2, which is not a whole number of inferred timesteps of 0.3; declare the \
         timestep in the schema or pass one"
    );
}

#[test]
fn timestamps_on_a_spaced_grid_may_leave_gaps_and_share_a_position() {
    let on_grid = |timestamps: &[f64], origin, timestep| {
        trajectory_with_x(timestamps, timestamps, None)
            .timestamps()
            .is_on_spaced_grid(origin, timestep)
    };
    assert!(on_grid(&[0.5, 1.0, 2.5], 0.5, 0.5));
    assert!(!on_grid(&[0.5, 1.0, 2.75], 0.5, 0.5));
    assert!(!on_grid(&[0.5, 1.5], 0.0, 1.0));
    assert!(on_grid(&[0.5], 0.5, 1.0));
    assert!(on_grid(&[0.0, 1e-7], 0.0, 1.0));
}
