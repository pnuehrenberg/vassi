mod common;

use std::collections::HashMap;
use std::sync::Arc;

use columnar_store::storage::MmapPolicy;
use columnar_store::*;

#[test]
fn write_file_creates_valid_arrow_ipc() {
    let store = common::mixed_store();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("test.arrow");
    store.to_file(&path).unwrap();

    // Verify the file exists and can be read by Arrow
    let file = std::fs::File::open(&path).unwrap();
    let reader = arrow::ipc::reader::FileReader::try_new(file, None).unwrap();
    let schema = reader.schema();

    // Should have 5 fields
    assert_eq!(schema.fields().len(), 5);
}

#[test]
fn write_file_preserves_field_metadata() {
    let store = common::mixed_store();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("test_meta.arrow");
    store.to_file(&path).unwrap();

    let file = std::fs::File::open(&path).unwrap();
    let reader = arrow::ipc::reader::FileReader::try_new(file, None).unwrap();
    let schema = reader.schema();

    // Check per-field metadata for "x" (scalar F64)
    let x_field = schema.field_with_name("x").unwrap();
    let x_meta = x_field.metadata();
    assert_eq!(x_meta["posture_dtype"], "F64");
    assert_eq!(x_meta["column_shape"], "[]");

    // Check per-field metadata for "keypoints" (N-D F64)
    let kp_field = schema.field_with_name("keypoints").unwrap();
    let kp_meta = kp_field.metadata();
    assert_eq!(kp_meta["posture_dtype"], "F64");
    assert_eq!(kp_meta["column_shape"], "[3,2]");

    // Check per-field metadata for "side" (categorical)
    let side_field = schema.field_with_name("side").unwrap();
    let side_meta = side_field.metadata();
    assert_eq!(side_meta["posture_dtype"], "Categorical");
    assert_eq!(side_meta["column_shape"], "[]");
    assert!(side_meta.contains_key("categories"));
    assert_eq!(side_meta["categories"], "[\"left\",\"right\"]");
}

#[test]
fn write_file_preserves_data_values() {
    use arrow::array::Float64Array;

    let store = common::mixed_store();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("test_data.arrow");
    store.to_file(&path).unwrap();

    let file = std::fs::File::open(&path).unwrap();
    let mut reader = arrow::ipc::reader::FileReader::try_new(file, None).unwrap();
    let batch = reader.next().unwrap().unwrap();

    // Find the "x" column index
    let schema = batch.schema();
    let x_idx = schema.index_of("x").unwrap();
    let x_array = batch
        .column(x_idx)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();

    assert_eq!(x_array.len(), 5);
    assert_eq!(x_array.value(0), 10.0);
    assert_eq!(x_array.value(4), 50.0);
}

// ---------------------------------------------------------------------------
// Round-trip tests (from_file)
// ---------------------------------------------------------------------------

#[test]
fn schema_from_file_roundtrip() {
    let store = common::mixed_store();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("schema_only.arrow");
    store.to_file(&path).unwrap();

    let loaded_schema = Schema::from_file(&path).unwrap();
    assert_eq!(loaded_schema, *store.schema());
}

#[test]
fn schema_from_file_preserves_extra_metadata_via_store() {
    // Writing schema-level extra_metadata through DataStore must be
    // recoverable alongside the Schema. `trajectory` stores its metadata there.
    let store = common::mixed_store();
    let meta: HashMap<String, String> = [
        ("custom_key".to_string(), "custom_value".to_string()),
        ("another".to_string(), "42".to_string()),
    ]
    .into_iter()
    .collect();
    let store_with_meta = Arc::new(store.with_extra_metadata(meta.clone()));

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("schema_with_meta.arrow");
    store_with_meta.to_file(&path).unwrap();

    // Schema::from_file_with_metadata returns both the schema and the
    // schema-level extra_metadata. A crate that keeps a typed schema in the
    // metadata restores it from a single read.
    let (loaded_schema, loaded_meta) = Schema::from_file_with_metadata(&path).unwrap();
    assert_eq!(loaded_schema, *store_with_meta.schema());
    assert_eq!(
        loaded_meta.get("custom_key").map(String::as_str),
        Some("custom_value")
    );
    assert_eq!(loaded_meta.get("another").map(String::as_str), Some("42"));

    // Schema::from_file discards the metadata but still reconstructs the
    // schema correctly.
    let loaded_bare = Schema::from_file(&path).unwrap();
    assert_eq!(loaded_bare, *store_with_meta.schema());
}

#[test]
fn round_trip_basic() {
    let store = common::mixed_store();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("test.arrow");

    store.to_file(&path).unwrap();
    let loaded = DataStore::from_file(&path, Default::default()).unwrap();

    assert_eq!(loaded.len(), store.len());

    // Check scalar f64
    let ts_key = ColumnKey::new("timestamp");
    let ts_orig = store.column(&ts_key).unwrap().as_f64_view().unwrap();
    let ts_loaded = loaded.column(&ts_key).unwrap().as_f64_view().unwrap();
    assert_eq!(ts_orig.as_slice().unwrap(), ts_loaded.as_slice().unwrap());

    // Check N-D f64 (keypoints 5x3x2)
    let kp_key = ColumnKey::new("keypoints");
    let kp_orig = store.column(&kp_key).unwrap().as_f64_view().unwrap();
    let kp_loaded = loaded.column(&kp_key).unwrap().as_f64_view().unwrap();
    assert_eq!(kp_orig.shape(), kp_loaded.shape());
    assert_eq!(kp_orig.as_slice().unwrap(), kp_loaded.as_slice().unwrap());

    // Check i64
    let id_key = ColumnKey::new("identity");
    let id_orig = store.column(&id_key).unwrap().as_i64_view().unwrap();
    let id_loaded = loaded.column(&id_key).unwrap().as_i64_view().unwrap();
    assert_eq!(id_orig.as_slice().unwrap(), id_loaded.as_slice().unwrap());

    // Check categorical
    let side_key = ColumnKey::new("side");
    let (codes_orig, dtype_orig) = store.column(&side_key).unwrap().as_categorical().unwrap();
    let (codes_loaded, dtype_loaded) = loaded.column(&side_key).unwrap().as_categorical().unwrap();
    assert_eq!(
        codes_orig.as_slice().unwrap(),
        codes_loaded.as_slice().unwrap()
    );
    assert_eq!(dtype_orig.categories(), dtype_loaded.categories());
}

#[test]
fn round_trip_empty_store() {
    let schema = Arc::new(
        Schema::new()
            .column("x", DType::F64, ColumnShape::Scalar)
            .unwrap(),
    );
    let store = Arc::new(
        DataStore::new(schema)
            .with_column("x", common::col_f64(&[]))
            .unwrap(),
    );
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("empty.arrow");
    store.to_file(&path).unwrap();
    let loaded = DataStore::from_file(&path, Default::default()).unwrap();
    assert_eq!(loaded.len(), 0);
}

// ---------------------------------------------------------------------------
// Mmap policy integration tests
// ---------------------------------------------------------------------------

#[test]
fn round_trip_with_mmap_policy() {
    let store = common::mixed_store();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("mmap.arrow");
    store.to_file(&path).unwrap();

    let options = ReadOptions {
        mmap_policy: Some(MmapPolicy {
            threshold_bytes: 10,
            scratch_dir: None,
        }),
    };
    let loaded = DataStore::from_file(&path, options).unwrap();
    // Data should match
    let x_key = ColumnKey::new("x");
    let x_view = loaded.column(&x_key).unwrap().as_f64_view().unwrap();
    assert_eq!(x_view.as_slice().unwrap(), &[10.0, 20.0, 30.0, 40.0, 50.0]);
}

#[test]
fn pin_to_memory_releases_mmap() {
    let store = common::mixed_store();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("pin.arrow");
    store.to_file(&path).unwrap();

    let loaded = DataStore::from_file(&path, Default::default()).unwrap();
    let pinned = loaded.pin_to_memory().unwrap();

    // All numeric columns should be heap-backed
    assert!(!pinned.column(&ColumnKey::new("x")).unwrap().is_mmap());

    // Data preserved
    let x_view = pinned
        .column(&ColumnKey::new("x"))
        .unwrap()
        .as_f64_view()
        .unwrap();
    assert_eq!(x_view.as_slice().unwrap(), &[10.0, 20.0, 30.0, 40.0, 50.0]);
}

#[test]
fn pin_to_memory_resets_mmap_policy() {
    let store = common::mixed_store();
    let policy = MmapPolicy {
        threshold_bytes: 10,
        scratch_dir: None,
    };
    let with_policy = Arc::new(store.with_mmap_policy(Some(policy)));
    assert!(with_policy.mmap_policy().is_some());

    let pinned = with_policy.pin_to_memory().unwrap();
    assert!(
        pinned.mmap_policy().is_none(),
        "pin_to_memory should reset mmap_policy to None"
    );
}

#[test]
fn from_file_with_mmap_produces_mmap_columns() {
    let store = common::mixed_store();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("mmap_read.arrow");
    store.to_file(&path).unwrap();

    let options = ReadOptions {
        mmap_policy: Some(MmapPolicy {
            threshold_bytes: 10,
            scratch_dir: None,
        }),
    };
    let loaded = DataStore::from_file(&path, options).unwrap();

    // Numeric columns above threshold should be mmap-backed
    assert!(loaded.column(&ColumnKey::new("x")).unwrap().is_mmap());
    assert!(
        loaded
            .column(&ColumnKey::new("keypoints"))
            .unwrap()
            .is_mmap()
    );
    assert!(
        loaded
            .column(&ColumnKey::new("identity"))
            .unwrap()
            .is_mmap()
    );

    // Data still correct
    let kp_orig = store
        .column(&ColumnKey::new("keypoints"))
        .unwrap()
        .as_f64_view()
        .unwrap();
    let kp_loaded = loaded
        .column(&ColumnKey::new("keypoints"))
        .unwrap()
        .as_f64_view()
        .unwrap();
    assert_eq!(kp_orig.as_slice().unwrap(), kp_loaded.as_slice().unwrap());
}

#[test]
fn from_file_below_threshold_stays_heap() {
    let store = common::mixed_store();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("heap_read.arrow");
    store.to_file(&path).unwrap();

    let options = ReadOptions {
        mmap_policy: Some(MmapPolicy {
            threshold_bytes: 1_000_000,
            scratch_dir: None,
        }),
    };
    let loaded = DataStore::from_file(&path, options).unwrap();
    assert!(!loaded.column(&ColumnKey::new("x")).unwrap().is_mmap());
}

#[test]
fn mmap_policy_inheritance_on_gather() {
    let policy = MmapPolicy {
        threshold_bytes: 100_000_000,
        scratch_dir: None,
    };
    let schema = Arc::new(
        Schema::new()
            .column("x", DType::F64, ColumnShape::Scalar)
            .unwrap(),
    );
    let store = Arc::new(
        DataStore::new(schema)
            .with_mmap_policy(Some(policy))
            .with_column("x", common::col_f64(&[1.0, 2.0, 3.0, 4.0, 5.0]))
            .unwrap(),
    );
    let subset = store.gather(&[0, 2, 4]).unwrap();
    assert!(subset.mmap_policy().is_some());
    assert_eq!(subset.mmap_policy().unwrap().threshold_bytes, 100_000_000);
}

#[test]
fn a_truncated_file_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("truncated.arrow");
    common::mixed_store().to_file(&path).unwrap();
    let complete = std::fs::read(&path).unwrap();
    for len in 0..complete.len() {
        std::fs::write(&path, &complete[..len]).unwrap();
        let result = DataStore::from_file(&path, Default::default());
        assert!(matches!(result, Err(Error::ArrowError(_))));
    }
}

fn map_every_column() -> ReadOptions {
    ReadOptions {
        mmap_policy: Some(MmapPolicy {
            threshold_bytes: 0,
            scratch_dir: None,
        }),
    }
}

#[test]
fn a_store_can_replace_the_file_it_is_mapped_from() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("store.arrow");
    common::mixed_store().to_file(&path).unwrap();
    let before = std::fs::read(&path).unwrap();
    let store = DataStore::from_file(&path, map_every_column()).unwrap();
    store.to_file(&path).unwrap();
    // The metadata of the file is written in no fixed order.
    assert_eq!(std::fs::read(&path).unwrap().len(), before.len());
    let x = ColumnKey::new("x");
    let reread = DataStore::from_file(&path, Default::default()).unwrap();
    let expected = common::mixed_store();
    for actual in [&store, &reread] {
        assert_eq!(
            actual.column(&x).unwrap().as_f64_view().unwrap(),
            expected.column(&x).unwrap().as_f64_view().unwrap()
        );
    }
}

/// A file with any one byte changed opens or gives an error.
#[test]
fn a_damaged_file_never_panics() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("damaged.arrow");
    common::mixed_store().to_file(&path).unwrap();
    let complete = std::fs::read(&path).unwrap();
    for position in 0..complete.len() {
        for flipped in [0x01, 0x80, 0xff] {
            let mut damaged = complete.clone();
            damaged[position] ^= flipped;
            std::fs::write(&path, damaged).unwrap();
            let opened = std::panic::catch_unwind(|| {
                let _ = DataStore::from_file(&path, Default::default());
                let _ = DataStore::from_file(&path, map_every_column());
            });
            assert!(opened.is_ok(), "byte {position} xor {flipped:#x}");
        }
    }
}
