mod common;

use columnar_store::{ColumnBuffer, ColumnKey, ColumnWriter, I64, TypedKey};
use ndarray::IxDyn;
use tabular_intervals::{Integer, IntervalTable};

#[test]
fn sort_intervals() {
    let table = common::make_integer_table(
        vec![20, 10, 0],
        vec![25, 15, 5],
        vec![("other", common::column_from_strings(&["c", "b", "a"]))],
    );

    let sorted = table.sort(&[]).unwrap();

    assert_eq!(sorted.start(), vec![0, 10, 20]);
    assert_eq!(sorted.stop(), vec![5, 15, 25]);
    assert_eq!(
        common::read_cat_column(&sorted, "other"),
        vec!["a", "b", "c"]
    );
}

#[test]
fn sort_intervals_grouped() {
    let table = common::make_integer_table(
        vec![20, 10, 0, 30],
        vec![25, 15, 5, 35],
        vec![
            ("group", common::column_from_strings(&["a", "b", "a", "b"])),
            ("other", common::column_from_strings(&["d", "c", "b", "a"])),
        ],
    );

    let sorted = table.sort(&[ColumnKey::new("group")]).unwrap();

    assert_eq!(sorted.start(), vec![0, 20, 10, 30]);
    assert_eq!(sorted.stop(), vec![5, 25, 15, 35]);
    assert_eq!(
        common::read_cat_column(&sorted, "group"),
        vec!["a", "a", "b", "b"]
    );
    assert_eq!(
        common::read_cat_column(&sorted, "other"),
        vec!["b", "d", "c", "a"]
    );
}

#[test]
fn sort_intervals_idempotent() {
    let table = common::make_integer_table(
        vec![20, 10, 0],
        vec![25, 15, 5],
        vec![("other", common::column_from_strings(&["c", "b", "a"]))],
    );

    let sorted_once = table.sort(&[]).unwrap();
    let sorted_twice = sorted_once.sort(&[]).unwrap();

    assert_eq!(sorted_once.start(), sorted_twice.start());
    assert_eq!(sorted_once.stop(), sorted_twice.stop());
}

#[test]
fn sort_intervals_empty() {
    let table = IntervalTable::<Integer>::new(vec![], vec![]).unwrap();
    let sorted = table.sort(&[]).unwrap();
    assert!(sorted.is_empty());
}

#[test]
fn sort_with_i64_group() {
    let table = common::make_integer_table(
        vec![20, 10, 0, 30],
        vec![25, 15, 5, 35],
        vec![("group", {
            let v = vec![2i64, 1, 2, 1];
            let n = v.len();
            ColumnBuffer::from_vec(v).into_column(IxDyn(&[n])).unwrap()
        })],
    );

    let sorted = table.sort(&[ColumnKey::new("group")]).unwrap();

    assert_eq!(sorted.start(), vec![10, 30, 0, 20]);
    let groups: Vec<i64> = sorted
        .column_values(&TypedKey::<I64>::new("group"))
        .unwrap();
    assert_eq!(groups, vec![1, 1, 2, 2]);
}

#[test]
fn sort_rejects_absent_group_column() {
    let table = common::make_integer_table(vec![0, 10], vec![5, 15], vec![]);
    let err = table.sort(&[ColumnKey::new("nonexistent")]).unwrap_err();
    common::assert_missing(err, "nonexistent");
}
