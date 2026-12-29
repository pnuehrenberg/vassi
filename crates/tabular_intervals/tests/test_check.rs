mod common;

use columnar_store::{ColumnBuffer, ColumnKey, ColumnWriter};
use ndarray::IxDyn;
use tabular_intervals::{Error, Integer, IntervalTable};

// --- Valid cases ---

#[test]
fn check_valid() {
    let table = common::make_integer_table(vec![0, 10, 20], vec![5, 15, 25], vec![]);
    table.check(&[]).unwrap();
}

#[test]
fn check_sorted_valid() {
    let table = common::make_integer_table(vec![0, 10, 20], vec![5, 15, 25], vec![]);
    table.check_sorted(&[]).unwrap();
}

// --- Invalid duration ---
// Note: IntervalTable::new() validates start <= stop at construction,
// so invalid durations can't be created via the public API.
// check() serves as defense-in-depth for tables from from_view_unchecked.
// We test construction rejection instead.

#[test]
fn new_rejects_invalid_duration() {
    let result = IntervalTable::<Integer>::new(vec![0, 15, 20], vec![5, 10, 25]);
    assert!(matches!(
        result.unwrap_err(),
        Error::InvalidDuration { row: 1, .. }
    ));
}

// --- Overlapping intervals ---

#[test]
fn check_overlapping() {
    // [0,10] and [5,15] overlap (start[1]=5 <= stop[0]=10)
    let table = common::make_integer_table(vec![0, 5, 20], vec![10, 15, 25], vec![]);
    let err = table.check(&[]).unwrap_err();
    assert!(err.to_string().contains("overlapping"));
}

#[test]
fn check_sorted_overlapping() {
    let table = common::make_integer_table(vec![0, 5, 20], vec![10, 15, 25], vec![]);
    let err = table.check_sorted(&[]).unwrap_err();
    assert!(err.to_string().contains("overlapping"));
}

// --- Unsorted intervals ---

#[test]
fn check_sorted_reports_unsorted_rows_before_an_overlap() {
    let table = common::make_integer_table(vec![0, 5, 2], vec![10, 15, 3], vec![]);
    assert!(matches!(
        table.check_sorted(&[]),
        Err(Error::UnsortedIntervals { row: 1, start, next_start, label: None, .. })
            if [&start, &next_start] == ["5", "2"]
    ));
    let err = table.check(&[]).unwrap_err();
    assert!(err.to_string().contains("overlapping"));
}

#[test]
fn check_sorted_names_the_group_of_unsorted_rows() {
    let group = ColumnBuffer::from_vec(vec![3_i64, 3, 4, 4])
        .into_column(IxDyn(&[4]))
        .unwrap();
    let table = common::make_integer_table(
        vec![0, 10, 20, 0],
        vec![5, 15, 25, 5],
        vec![("group", group)],
    );
    let group_by = [ColumnKey::new("group")];
    assert!(matches!(
        table.check_sorted(&group_by),
        Err(Error::UnsortedIntervals { row: 0, label: Some(label), .. }) if label == "group 4"
    ));
    table.check(&group_by).unwrap();
}

#[test]
fn check_sorted_reports_equal_starts_as_an_overlap() {
    let table = common::make_integer_table(vec![0, 0], vec![5, 5], vec![]);
    let err = table.check_sorted(&[]).unwrap_err();
    assert!(err.to_string().contains("overlapping"));
}

// --- Grouped valid ---

#[test]
fn check_grouped_valid() {
    // Two groups "a" and "b", each with non-overlapping intervals
    let table = common::make_integer_table(
        vec![0, 0, 10, 10],
        vec![5, 5, 15, 15],
        vec![("group", common::column_from_strings(&["a", "b", "a", "b"]))],
    );
    table.check(&[ColumnKey::new("group")]).unwrap();
}

#[test]
fn check_sorted_grouped_valid() {
    // Already sorted by [group, start]
    let table = common::make_integer_table(
        vec![0, 10, 0, 10],
        vec![5, 15, 5, 15],
        vec![("group", common::column_from_strings(&["a", "a", "b", "b"]))],
    );
    table.check_sorted(&[ColumnKey::new("group")]).unwrap();
}

// --- Grouped overlapping ---

#[test]
fn check_grouped_overlapping() {
    // Group "a" has overlapping intervals: [0,10] and [5,15]
    let table = common::make_integer_table(
        vec![0, 0, 5, 10],
        vec![10, 5, 15, 15],
        vec![("group", common::column_from_strings(&["a", "b", "a", "b"]))],
    );
    let err = table.check(&[ColumnKey::new("group")]).unwrap_err();
    assert!(err.to_string().contains("overlapping"));
}

#[test]
fn check_sorted_grouped_overlapping() {
    // Already sorted, group "a" overlaps
    let table = common::make_integer_table(
        vec![0, 5, 0, 10],
        vec![10, 15, 5, 15],
        vec![("group", common::column_from_strings(&["a", "a", "b", "b"]))],
    );
    let err = table.check_sorted(&[ColumnKey::new("group")]).unwrap_err();
    assert!(err.to_string().contains("overlapping"));
}

#[test]
fn an_overlap_has_the_intervals_and_the_name_of_their_group() {
    let table = common::make_integer_table(
        vec![0, 0, 12, 14],
        vec![5, 5, 15, 18],
        vec![("group", common::column_from_strings(&["a", "b", "b", "b"]))],
    );
    let Err(Error::OverlappingIntervals { bounds, label, .. }) =
        table.check(&[ColumnKey::new("group")])
    else {
        panic!("the last two intervals overlap");
    };
    let expected = [("12", "15"), ("14", "18")];
    assert_eq!(*bounds, expected.map(|(a, b)| (a.into(), b.into())));
    assert_eq!(label.as_deref(), Some("group 'b'"));
}

// --- Empty ---

#[test]
fn check_empty() {
    let table = IntervalTable::<Integer>::new(vec![], vec![]).unwrap();
    table.check(&[]).unwrap();
}

#[test]
fn check_sorted_empty() {
    let table = IntervalTable::<Integer>::new(vec![], vec![]).unwrap();
    table.check_sorted(&[]).unwrap();
}

// --- Edge cases ---

#[test]
fn check_single_row() {
    let table = common::make_integer_table(vec![0], vec![5], vec![]);
    table.check(&[]).unwrap();
}

#[test]
fn check_adjacent_intervals_ok() {
    // [0,5] then [6,10] — adjacent but not overlapping (stop+1 == start)
    let table = common::make_integer_table(vec![0, 6], vec![5, 10], vec![]);
    table.check(&[]).unwrap();
}

#[test]
fn check_touching_intervals_overlap() {
    // [0,5] then [5,10] — touching (start[1]==stop[0]), which is overlapping for inclusive intervals
    let table = common::make_integer_table(vec![0, 5], vec![5, 10], vec![]);
    let err = table.check(&[]).unwrap_err();
    assert!(err.to_string().contains("overlapping"));
}

#[test]
fn check_zero_width_ok() {
    // [5,5] is valid (zero-width interval)
    let table = common::make_integer_table(vec![5], vec![5], vec![]);
    table.check(&[]).unwrap();
}
