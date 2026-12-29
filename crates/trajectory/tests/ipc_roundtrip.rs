//! IPC roundtrip: trajectory Schema metadata must survive DataStore → Arrow IPC → DataStore.

use std::sync::Arc;

use columnar_store::{CollectionView, ColumnKey, DataStore, ReadOptions};
use tempfile::tempdir;
use trajectory::{Schema, TimestampedView, Timestep};

mod common;

/// Write a store built with a trajectory Schema to disk, read it back
/// via `DataStore::from_file`, and reconstruct a trajectory Schema
/// from the loaded store's schema + extra_metadata. This exercises the
/// `DataStore::from_file` → `Schema::from_store_metadata` code path.
#[test]
fn trajectory_schema_survives_ipc_roundtrip() {
    let (schema, store) = common::full_trajectory_store(Timestep::Integer(1));

    let dir = tempdir().expect("tempdir");
    let path = dir.path().join("roundtrip.arrow");
    store.to_file(&path).expect("to_file");
    let loaded = DataStore::from_file(&path, ReadOptions::default()).expect("from_file");

    let reconstructed = Arc::new(
        Schema::from_store_metadata(Arc::clone(loaded.schema_arc()), loaded.extra_metadata())
            .expect("from_store_metadata"),
    );

    assert_eq!(
        reconstructed.timestamp_key,
        Some(ColumnKey::from("timestamp"))
    );
    assert_eq!(
        reconstructed.identity_key,
        Some(ColumnKey::from("identity"))
    );
    assert_eq!(reconstructed.group_key, Some(ColumnKey::from("group")));
    assert_eq!(reconstructed.timestep, schema.timestep);

    // And the reconstructed Schema must be usable to wrap a view.
    let view = CollectionView::new(Arc::clone(&loaded));
    let tv = TimestampedView::new(view, reconstructed).expect("TimestampedView::new");
    assert_eq!(tv.len(), 3);
}

/// `trajectory::Schema::from_file` must recover the full trajectory
/// Schema (columns + timestamp/identity/group/timestep) directly,
/// without callers having to go through `DataStore::from_file` and
/// `from_store_metadata` manually. This exercises the schema-only
/// reader path.
#[test]
fn trajectory_schema_from_file_recovers_full_metadata() {
    let (schema, store) = common::full_trajectory_store(Timestep::Float(0.5));

    let dir = tempdir().expect("tempdir");
    let path = dir.path().join("schema_from_file.arrow");
    store.to_file(&path).expect("to_file");

    let loaded = Schema::from_file(&path).expect("Schema::from_file");

    assert_eq!(loaded.keys, schema.keys);
    assert_eq!(loaded.timestamp_key, schema.timestamp_key);
    assert_eq!(loaded.identity_key, schema.identity_key);
    assert_eq!(loaded.group_key, schema.group_key);
    assert_eq!(loaded.timestep, schema.timestep);
}

/// `trajectory::Schema::from_file_with_metadata` must return the raw
/// schema-level metadata map, not just the trajectory keys, so arbitrary
/// user-supplied keys in `extra_metadata` survive a write -> load cycle.
#[test]
fn trajectory_schema_from_file_preserves_user_metadata() {
    let (schema, store) = common::full_trajectory_store(Timestep::Integer(1));

    // Augment the store's extra_metadata with a non-trajectory user key.
    let mut meta = schema.to_store_metadata();
    meta.insert("dataset_id".to_string(), "dataset_1".to_string());
    let store = Arc::new(store.with_extra_metadata(meta));

    let dir = tempdir().expect("tempdir");
    let path = dir.path().join("with_user_meta.arrow");
    store.to_file(&path).expect("to_file");

    let (_loaded_schema, raw_meta) =
        Schema::from_file_with_metadata(&path).expect("from_file_with_metadata");
    assert_eq!(
        raw_meta.get("dataset_id").map(String::as_str),
        Some("dataset_1"),
    );
    // Trajectory keys are also present in the raw map.
    assert_eq!(
        raw_meta.get("timestamp_key").map(String::as_str),
        Some("timestamp")
    );
}
