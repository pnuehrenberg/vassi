//! Integration tests for DataStore public API.

mod common;

use columnar_store::{
    ColumnKey, ColumnShape, DType, DataStore, Error, MmapPolicy, Schema, SchemaDifference,
};
use std::sync::Arc;

// --- Construction validation ---

// --- Send + Sync ---

#[test]
fn store_is_send_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<DataStore>();
    assert_send_sync::<Arc<DataStore>>();
}

// --- Empty store ---

#[test]
fn empty_store() {
    let schema = Arc::new(Schema::new());
    let store = DataStore::new(schema);
    assert!(store.is_empty());
    assert_eq!(store.len(), 0);
}

// --- N-D Column tests ---

#[test]
fn store_with_nd_column() {
    let schema = Arc::new(
        Schema::new()
            .column("timestamp", DType::F64, ColumnShape::Scalar)
            .unwrap()
            .column("keypoints", DType::F64, ColumnShape::Fixed(vec![2, 3]))
            .unwrap(),
    );

    // 2 timestamps, keypoints shape is (2, 3) per timestamp → total shape [2, 2, 3]
    let kp_data: Vec<f64> = (0..12).map(|i| i as f64).collect();
    let kp_col = common::col_f64_shaped(&[2, 2, 3], &kp_data);

    let store = DataStore::new(schema)
        .with_column("timestamp", common::col_f64(&[1.0, 2.0]))
        .unwrap()
        .with_column("keypoints", kp_col)
        .unwrap();

    assert_eq!(store.len(), 2);
    let kp = store.column(&ColumnKey::new("keypoints")).unwrap();
    assert_eq!(kp.shape(), &[2, 2, 3]);
}

#[test]
fn store_gather_nd_column() {
    let schema = Arc::new(
        Schema::new()
            .column("timestamp", DType::F64, ColumnShape::Scalar)
            .unwrap()
            .column("kp", DType::F64, ColumnShape::Fixed(vec![2]))
            .unwrap(),
    );

    // 4 timestamps, 2 values each
    let kp_data: Vec<f64> = (0..8).map(|i| i as f64).collect();
    let kp_col = common::col_f64_shaped(&[4, 2], &kp_data);

    let store = DataStore::new(schema)
        .with_column("timestamp", common::col_f64(&[1.0, 2.0, 3.0, 4.0]))
        .unwrap()
        .with_column("kp", kp_col)
        .unwrap();

    let gathered = store.gather(&[3, 1]).unwrap();
    assert_eq!(gathered.len(), 2);
    let kp_col = gathered.column(&ColumnKey::new("kp")).unwrap();
    assert_eq!(kp_col.shape(), &[2, 2]);
    let arr = kp_col.as_f64_view().unwrap();
    // Row 3 (indices 6,7) then row 1 (indices 2,3)
    assert_eq!(arr[[0, 0]], 6.0);
    assert_eq!(arr[[0, 1]], 7.0);
    assert_eq!(arr[[1, 0]], 2.0);
    assert_eq!(arr[[1, 1]], 3.0);
}

#[test]
fn store_concatenate_nd_column() {
    let schema = Arc::new(
        Schema::new()
            .column("ts", DType::F64, ColumnShape::Scalar)
            .unwrap()
            .column("data", DType::F64, ColumnShape::Fixed(vec![2]))
            .unwrap(),
    );

    let store1 = DataStore::new(Arc::clone(&schema))
        .with_column("ts", common::col_f64(&[1.0, 2.0]))
        .unwrap()
        .with_column(
            "data",
            common::col_f64_shaped(&[2, 2], &[1.0, 2.0, 3.0, 4.0]),
        )
        .unwrap();

    let store2 = DataStore::new(schema)
        .with_column("ts", common::col_f64(&[3.0, 4.0]))
        .unwrap()
        .with_column(
            "data",
            common::col_f64_shaped(&[2, 2], &[5.0, 6.0, 7.0, 8.0]),
        )
        .unwrap();

    let combined = DataStore::concatenate(&[&store1, &store2]).unwrap();
    assert_eq!(combined.len(), 4);
    let data_col = combined.column(&ColumnKey::new("data")).unwrap();
    assert_eq!(data_col.shape(), &[4, 2]);
    let arr = data_col.as_f64_view().unwrap();
    assert_eq!(arr[[0, 0]], 1.0);
    assert_eq!(arr[[2, 0]], 5.0);
    assert_eq!(arr[[3, 1]], 8.0);
}

// --- Concatenation ---

#[test]
fn store_concatenate_empty_error() {
    let result = DataStore::concatenate(&[]);
    assert!(result.is_err());
    assert_eq!(result.unwrap_err(), Error::Empty);
}

#[test]
fn store_concatenate_schema_mismatch() {
    let schema1 = Arc::new(
        Schema::new()
            .column("a", DType::F64, ColumnShape::Scalar)
            .unwrap(),
    );
    let schema2 = Arc::new(
        Schema::new()
            .column("b", DType::F64, ColumnShape::Scalar)
            .unwrap(),
    );
    let store1 = DataStore::new(schema1)
        .with_column("a", common::col_f64(&[1.0]))
        .unwrap();
    let store2 = DataStore::new(schema2)
        .with_column("b", common::col_f64(&[2.0]))
        .unwrap();
    let result = DataStore::concatenate(&[&store1, &store2]);
    assert!(result.is_err());
    assert_eq!(
        result.unwrap_err(),
        Error::SchemaMismatch {
            difference: SchemaDifference::OnlyInFirst(ColumnKey::new("a")),
            item: 1,
        }
    );
}

// --- slice_range ---

#[test]
fn slice_range_nd_column() {
    let schema = Arc::new(
        Schema::new()
            .column("ts", DType::F64, ColumnShape::Scalar)
            .unwrap()
            .column("kp", DType::F64, ColumnShape::Fixed(vec![2]))
            .unwrap(),
    );
    let store = DataStore::new(schema)
        .with_column("ts", common::col_f64(&[1.0, 2.0, 3.0, 4.0]))
        .unwrap()
        .with_column(
            "kp",
            common::col_f64_shaped(&[4, 2], &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]),
        )
        .unwrap();

    let sliced = store.slice_range(1..3).unwrap();
    assert_eq!(sliced.len(), 2);
    let kp = sliced.column(&ColumnKey::new("kp")).unwrap();
    assert_eq!(kp.shape(), &[2, 2]);
    let arr = kp.as_f64_view().unwrap();
    assert_eq!(arr[[0, 0]], 2.0);
    assert_eq!(arr[[1, 1]], 5.0);
}

// --- with_schema ---

#[test]
fn with_schema_rejects_non_superset() {
    let schema = Arc::new(
        Schema::new()
            .column("timestamp", DType::F64, ColumnShape::Scalar)
            .unwrap()
            .column("x", DType::F64, ColumnShape::Scalar)
            .unwrap()
            .column("y", DType::F64, ColumnShape::Scalar)
            .unwrap()
            .column("identity", DType::I64, ColumnShape::Scalar)
            .unwrap(),
    );
    let store = Arc::new(
        DataStore::new(Arc::clone(&schema))
            .with_column("timestamp", common::col_f64(&[1.0, 2.0, 3.0]))
            .unwrap()
            .with_column("x", common::col_f64(&[10.0, 20.0, 30.0]))
            .unwrap()
            .with_column("y", common::col_f64(&[100.0, 200.0, 300.0]))
            .unwrap()
            .with_column("identity", common::col_i64(&[1, 1, 1]))
            .unwrap(),
    );
    // Schema that is missing "x" from the original
    let bad_schema = Arc::new(
        Schema::new()
            .column("timestamp", DType::F64, ColumnShape::Scalar)
            .unwrap()
            .column("y", DType::F64, ColumnShape::Scalar)
            .unwrap()
            .column("identity", DType::I64, ColumnShape::Scalar)
            .unwrap(),
    );
    let result = store.with_schema(bad_schema);
    assert!(result.is_err());
    assert_eq!(
        result.unwrap_err(),
        Error::SchemaNotSuperset {
            difference: SchemaDifference::OnlyInFirst(ColumnKey::new("x")),
        }
    );
}

#[test]
fn with_schema_same_schema_is_ok() {
    let schema = Arc::new(
        Schema::new()
            .column("timestamp", DType::F64, ColumnShape::Scalar)
            .unwrap()
            .column("x", DType::F64, ColumnShape::Scalar)
            .unwrap()
            .column("y", DType::F64, ColumnShape::Scalar)
            .unwrap()
            .column("identity", DType::I64, ColumnShape::Scalar)
            .unwrap(),
    );
    let store = Arc::new(
        DataStore::new(Arc::clone(&schema))
            .with_column("timestamp", common::col_f64(&[1.0, 2.0, 3.0]))
            .unwrap()
            .with_column("x", common::col_f64(&[10.0, 20.0, 30.0]))
            .unwrap()
            .with_column("y", common::col_f64(&[100.0, 200.0, 300.0]))
            .unwrap()
            .with_column("identity", common::col_i64(&[1, 1, 1]))
            .unwrap(),
    );
    let same_schema = Arc::clone(store.schema_arc());
    let result = store.with_schema(same_schema);
    assert!(result.is_ok());
}

// --- MmapPolicy propagation ---

#[test]
fn gather_respects_mmap_policy() {
    let policy = MmapPolicy {
        threshold_bytes: 10,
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
    let gathered = store.gather(&[0, 1, 2, 3, 4]).unwrap();
    assert!(gathered.column(&ColumnKey::new("x")).unwrap().is_mmap());
}

#[test]
fn gather_below_threshold_stays_heap() {
    let policy = MmapPolicy {
        threshold_bytes: 1_000_000,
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
            .with_column("x", common::col_f64(&[1.0, 2.0, 3.0]))
            .unwrap(),
    );
    let gathered = store.gather(&[0, 1, 2]).unwrap();
    assert!(!gathered.column(&ColumnKey::new("x")).unwrap().is_mmap());
}

#[test]
fn concatenate_respects_mmap_policy() {
    let policy = MmapPolicy {
        threshold_bytes: 10,
        scratch_dir: None,
    };
    let schema = Arc::new(
        Schema::new()
            .column("x", DType::F64, ColumnShape::Scalar)
            .unwrap(),
    );
    let s1 = DataStore::new(Arc::clone(&schema))
        .with_mmap_policy(Some(policy.clone()))
        .with_column("x", common::col_f64(&[1.0, 2.0, 3.0]))
        .unwrap();
    let s2 = DataStore::new(schema)
        .with_column("x", common::col_f64(&[4.0, 5.0, 6.0]))
        .unwrap();
    let combined = DataStore::concatenate(&[&s1, &s2]).unwrap();
    // 6 * 8 = 48 > 10 -> mmap
    assert!(combined.column(&ColumnKey::new("x")).unwrap().is_mmap());
    // Policy should be the most conservative
    assert!(combined.mmap_policy().is_some());
}

#[test]
fn concatenate_below_threshold_stays_heap() {
    let policy = MmapPolicy {
        threshold_bytes: 1_000_000,
        scratch_dir: None,
    };
    let schema = Arc::new(
        Schema::new()
            .column("x", DType::F64, ColumnShape::Scalar)
            .unwrap(),
    );
    let s1 = DataStore::new(Arc::clone(&schema))
        .with_mmap_policy(Some(policy))
        .with_column("x", common::col_f64(&[1.0, 2.0]))
        .unwrap();
    let s2 = DataStore::new(schema)
        .with_column("x", common::col_f64(&[3.0]))
        .unwrap();
    let combined = DataStore::concatenate(&[&s1, &s2]).unwrap();
    assert!(!combined.column(&ColumnKey::new("x")).unwrap().is_mmap());
}

#[test]
fn with_mmap_policy_on_existing_store_applies_to_derivations() {
    let schema = Arc::new(
        Schema::new()
            .column("x", DType::F64, ColumnShape::Scalar)
            .unwrap(),
    );
    // Build without policy
    let store = Arc::new(
        DataStore::new(schema)
            .with_column("x", common::col_f64(&[1.0, 2.0, 3.0, 4.0, 5.0]))
            .unwrap(),
    );
    assert!(!store.column(&ColumnKey::new("x")).unwrap().is_mmap());

    // Apply policy after construction — derive via gather
    let policy = MmapPolicy {
        threshold_bytes: 10,
        scratch_dir: None,
    };
    let with_policy = Arc::new(store.with_mmap_policy(Some(policy)));
    let gathered = with_policy.gather(&[0, 1, 2, 3, 4]).unwrap();
    assert!(
        gathered.column(&ColumnKey::new("x")).unwrap().is_mmap(),
        "derived column should be mmap-backed after applying policy"
    );
}

#[test]
fn with_mmap_policy_none_clears_policy() {
    let policy = MmapPolicy {
        threshold_bytes: 10,
        scratch_dir: None,
    };
    let schema = Arc::new(
        Schema::new()
            .column("x", DType::F64, ColumnShape::Scalar)
            .unwrap(),
    );

    // Start with mmap policy — gather produces mmap-backed columns
    let store = Arc::new(
        DataStore::new(schema)
            .with_mmap_policy(Some(policy))
            .with_column("x", common::col_f64(&[1.0, 2.0, 3.0, 4.0, 5.0]))
            .unwrap(),
    );
    let gathered = store.gather(&[0, 1, 2, 3, 4]).unwrap();
    assert!(
        gathered.column(&ColumnKey::new("x")).unwrap().is_mmap(),
        "should be mmap-backed with policy set"
    );

    // Without a policy, gather produces heap-backed columns
    let cleared = Arc::new(store.with_mmap_policy(None));
    let gathered_after = cleared.gather(&[0, 1, 2, 3, 4]).unwrap();
    assert!(
        !gathered_after
            .column(&ColumnKey::new("x"))
            .unwrap()
            .is_mmap(),
        "should be heap-backed after clearing policy with None"
    );
}

#[test]
fn rows_outside_of_the_store_are_refused() {
    let store = common::simple_store();
    assert_eq!(
        store.slice_range(0..4).unwrap_err(),
        Error::StopOutOfBounds { stop: 4, len: 3 }
    );
    #[allow(clippy::reversed_empty_ranges)]
    let reversed = store.slice_range(2..1);
    assert_eq!(
        reversed.unwrap_err(),
        Error::ReversedRange { start: 2, stop: 1 }
    );
    assert_eq!(
        store.gather(&[0, 3]).unwrap_err(),
        Error::IndexOutOfBounds { index: 3, len: 3 }
    );
}
