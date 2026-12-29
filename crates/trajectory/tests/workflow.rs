//! Full workflow integration tests.
//!
//! These tests verify end-to-end workflows using the public API.

use columnar_store::{CollectionView, DataStore, F64, TypedKey};
use std::sync::Arc;
use trajectory::{TimestampedView, Timestep, TrajectoryView};

mod common;

/// Integration test: full workflow from schema through interpolation.
#[test]
fn integration_workflow() {
    let x = TypedKey::<F64>::new("x");

    // Build schema
    let schema = common::trajectory_schema();

    // Build store
    let store = Arc::new(
        DataStore::new(schema.store_schema().clone())
            .with_column("timestamp", common::col_f64(&[0.0, 1.0, 3.0, 4.0])) // missing 2.0
            .expect("col")
            .with_column("x", common::col_f64(&[0.0, 10.0, 30.0, 40.0]))
            .expect("col")
            .with_column("y", common::col_f64(&[0.0, 100.0, 300.0, 400.0]))
            .expect("col")
            .with_column("identity", common::col_i64(&[1, 1, 1, 1]))
            .expect("col"),
    );

    // Create views
    let view = CollectionView::new(Arc::clone(&store));
    let tv = TimestampedView::new(view, schema).expect("new");
    let sorted = tv.sort().expect("sort"); // Must sort before creating TrajectoryView
    let traj = TrajectoryView::new(sorted);

    // Verify incomplete
    assert!(!traj.is_complete());

    // Interpolate to fill gaps
    let interpolated = traj
        .interpolate(Some(Timestep::Integer(1)))
        .expect("interp");
    assert!(interpolated.is_complete());
    assert_eq!(interpolated.len(), 5);

    // Verify interpolated values
    let x_vals: Vec<f64> = interpolated.as_collection().column_values(&x).expect("col");
    // At t=2: linear interp from (1,10) to (3,30) = 20
    assert!((x_vals[2] - 20.0).abs() < 1e-9);
}

/// `interpolate` counts the identity values of the visible rows only. The views of
/// `partition_by_sorted` share the store of their parent, which holds other identities.
#[test]
fn interpolate_on_partition_subview_respects_selector() {
    use columnar_store::ColumnKey;

    // Two actors at fractional step 0.5: actor=1 has [0.0, 0.5, 1.0],
    // actor=2 has [0.0, 0.5, 1.0]. Fractional values force interpolate
    // through interpolate_impl rather than the compute_is_complete fast
    // path, so the identity check inside build_resampled_store actually
    // runs.
    let schema = common::trajectory_schema();
    let store = Arc::new(
        DataStore::new(schema.store_schema().clone())
            .with_column(
                "timestamp",
                common::col_f64(&[0.0, 0.5, 1.0, 0.0, 0.5, 1.0]),
            )
            .expect("col")
            .with_column("x", common::col_f64(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))
            .expect("col")
            .with_column("y", common::col_f64(&[10.0, 20.0, 30.0, 40.0, 50.0, 60.0]))
            .expect("col")
            .with_column("identity", common::col_i64(&[1, 1, 1, 2, 2, 2]))
            .expect("col"),
    );

    let view = CollectionView::new(Arc::clone(&store));
    // Partition by identity — sub-views share the parent store, only the
    // selector differs.
    let identity_key = ColumnKey::new("identity");
    let partitions = view
        .partition_by_sorted(&[identity_key])
        .expect("partition");
    assert_eq!(partitions.len(), 2);

    for (_keys, partition) in partitions {
        // Verify the partition view itself only sees one actor's rows.
        assert_eq!(partition.len(), 3);

        let pview = TimestampedView::new(partition, Arc::clone(&schema)).expect("partition pview");
        let sorted = pview.sort().expect("sort");
        let traj = TrajectoryView::new(sorted);

        // Force interpolation to step 1 — exercises interpolate_impl ->
        // build_resampled_store. Must NOT fail with MultipleIdentities.
        let interpolated = traj
            .interpolate(Some(Timestep::Integer(1)))
            .expect("interpolate must succeed for single-actor partition view");
        assert_eq!(interpolated.len(), 2);
    }
}
