mod common;

use columnar_store::{ColumnKey, DType};
use tabular_intervals::{Float, Integer, IntervalTable};

use common::{column_from_strings, make_integer_table};

// --- Schema delegations ---

#[test]
fn columns_includes_all_keys() {
    let table = make_integer_table(
        vec![0, 10],
        vec![5, 15],
        vec![("cat", column_from_strings(&["A", "B"]))],
    );
    let cols: Vec<&str> = table.columns().iter().map(|k| k.as_str()).collect();
    assert_eq!(cols, vec!["start", "stop", "cat"]);
}

#[test]
fn dtype_for_known_and_unknown() {
    let table = IntervalTable::<Integer>::new(vec![0], vec![5]).unwrap();
    assert_eq!(
        table.dtype_for(&ColumnKey::new("start")).unwrap(),
        &DType::I64
    );
    assert!(table.dtype_for(&ColumnKey::new("nope")).is_err());
}

// --- View delegations ---

#[test]
fn slice_and_select_ranges() {
    let table = IntervalTable::<Integer>::new(vec![0, 5, 10, 15], vec![4, 9, 14, 19]).unwrap();

    let sliced = table.slice(1..3).unwrap();
    assert_eq!(sliced.start(), vec![5, 10]);

    let selected = table.select_ranges(&[0..1, 3..4]).unwrap();
    assert_eq!(selected.start(), vec![0, 15]);
}

// --- partition + concatenate round-trip ---

#[test]
fn partition_by_concatenate_round_trip() {
    let table = make_integer_table(
        vec![0, 5, 10],
        vec![4, 9, 14],
        vec![("cat", column_from_strings(&["A", "B", "A"]))],
    );
    let partitions = table.partition_by(&[ColumnKey::new("cat")]).unwrap();
    assert_eq!(partitions.len(), 2);

    let sub_refs: Vec<&IntervalTable<Integer>> = partitions.iter().map(|(_, t)| t).collect();
    let recombined = IntervalTable::concatenate(&sub_refs).unwrap();
    assert_eq!(recombined.len(), 3);
}

#[test]
fn partition_by_sorted_concatenate_round_trip() {
    let table = make_integer_table(
        vec![0, 5, 10],
        vec![4, 9, 14],
        vec![("cat", column_from_strings(&["A", "A", "B"]))],
    );
    let partitions = table.partition_by_sorted(&[ColumnKey::new("cat")]).unwrap();
    assert_eq!(partitions.len(), 2);

    let sub_refs: Vec<&IntervalTable<Integer>> = partitions.iter().map(|(_, t)| t).collect();
    let recombined = IntervalTable::concatenate(&sub_refs).unwrap();
    assert_eq!(recombined.len(), 3);
}

// --- Float table ---

#[test]
fn float_table_delegations() {
    let table = IntervalTable::<Float>::new(vec![0.0, 1.0, 2.0], vec![0.5, 1.5, 2.5]).unwrap();
    assert_eq!(
        table.dtype_for(&ColumnKey::new("start")).unwrap(),
        &DType::F64
    );
    let sliced = table.slice(1..3).unwrap();
    assert_eq!(sliced.start(), vec![1.0, 2.0]);
}
