mod common;

use std::sync::Arc;

use columnar_store::{CategoricalColumnBuffer, CategoricalDtype, ColumnKey, ColumnWriter};
use ndarray::IxDyn;
use tabular_intervals::{Bounds, Error, Float, Integer, IntervalTable};

// ===================================================================
// Uniform bounds
// ===================================================================

#[test]
fn clip_uniform_basic() {
    // [0,10],[5,20],[15,30] clipped to (5,25) -> [5,10],[5,20],[15,25]
    let table = IntervalTable::<Integer>::new(vec![0, 5, 15], vec![10, 20, 30]).unwrap();
    let clipped = table.clip(Bounds::Uniform(5, 25), &[]).unwrap();

    assert_eq!(clipped.len(), 3);
    assert_eq!(clipped.start(), vec![5, 5, 15]);
    assert_eq!(clipped.stop(), vec![10, 20, 25]);
}

#[test]
fn clip_uniform_removes_outside() {
    // [0,3],[5,15],[20,30] clipped to (5,15) -> [5,15]
    let table = IntervalTable::<Integer>::new(vec![0, 5, 20], vec![3, 15, 30]).unwrap();
    let clipped = table.clip(Bounds::Uniform(5, 15), &[]).unwrap();

    assert_eq!(clipped.len(), 1);
    assert_eq!(clipped.start(), vec![5]);
    assert_eq!(clipped.stop(), vec![15]);
}

#[test]
fn clip_uniform_all_within() {
    // [5,10],[12,15] clipped to (0,20) -> unchanged
    let table = IntervalTable::<Integer>::new(vec![5, 12], vec![10, 15]).unwrap();
    let clipped = table.clip(Bounds::Uniform(0, 20), &[]).unwrap();

    assert_eq!(clipped.len(), 2);
    assert_eq!(clipped.start(), vec![5, 12]);
    assert_eq!(clipped.stop(), vec![10, 15]);
}

#[test]
fn clip_uniform_all_outside() {
    // [0,3],[20,30] clipped to (5,15) -> empty
    let table = IntervalTable::<Integer>::new(vec![0, 20], vec![3, 30]).unwrap();
    let clipped = table.clip(Bounds::Uniform(5, 15), &[]).unwrap();

    assert!(clipped.is_empty());
}

#[test]
fn clip_uniform_point_bounds() {
    // [0,10],[5,15] clipped to (7,7) -> [7,7],[7,7]
    let table = IntervalTable::<Integer>::new(vec![0, 5], vec![10, 15]).unwrap();
    let clipped = table.clip(Bounds::Uniform(7, 7), &[]).unwrap();

    assert_eq!(clipped.len(), 2);
    assert_eq!(clipped.start(), vec![7, 7]);
    assert_eq!(clipped.stop(), vec![7, 7]);
}

#[test]
fn clip_uniform_empty_table() {
    let table = IntervalTable::<Integer>::new(vec![], vec![]).unwrap();
    let clipped = table.clip(Bounds::Uniform(0, 10), &[]).unwrap();

    assert!(clipped.is_empty());
}

#[test]
fn clip_uniform_preserves_metadata() {
    // Metadata columns should be preserved for kept rows
    let table = common::make_integer_table(
        vec![0, 5, 20],
        vec![3, 15, 30],
        vec![("label", common::column_from_strings(&["a", "b", "c"]))],
    );
    let clipped = table.clip(Bounds::Uniform(5, 15), &[]).unwrap();

    assert_eq!(clipped.len(), 1);
    assert_eq!(common::read_cat_column(&clipped, "label"), vec!["b"]);
}

#[test]
fn clip_uniform_float() {
    // Float clip: [0.0,10.0],[5.0,20.0] clipped to (3.5, 12.5) -> [3.5,10.0],[5.0,12.5]
    let table = IntervalTable::<Float>::new(vec![0.0, 5.0], vec![10.0, 20.0]).unwrap();
    let clipped = table.clip(Bounds::Uniform(3.5, 12.5), &[]).unwrap();

    assert_eq!(clipped.len(), 2);
    assert_eq!(clipped.start(), vec![3.5, 5.0]);
    assert_eq!(clipped.stop(), vec![10.0, 12.5]);
}

// ===================================================================
// PerGroup bounds
// ===================================================================

#[test]
fn clip_per_group_basic() {
    // [0,10]g=a, [0,10]g=b clipped per-group: g=a->(5,8), g=b->(3,12)
    // -> [5,8]g=a, [3,10]g=b
    let table = common::make_integer_table(
        vec![0, 0],
        vec![10, 10],
        vec![("g", common::column_from_strings(&["a", "b"]))],
    );
    let bounds_table = common::make_integer_table(
        vec![5, 3],
        vec![8, 12],
        vec![("g", common::column_from_strings(&["a", "b"]))],
    );
    let clipped = table
        .clip(Bounds::PerGroup(bounds_table), &[ColumnKey::new("g")])
        .unwrap();

    assert_eq!(clipped.len(), 2);
    // Output sorted by [g, start] -> a first, b second
    assert_eq!(clipped.start(), vec![5, 3]);
    assert_eq!(clipped.stop(), vec![8, 10]);
    assert_eq!(common::read_cat_column(&clipped, "g"), vec!["a", "b"]);
}

#[test]
fn clip_per_group_missing_group_in_bounds() {
    // [0,10]g=a, [0,10]g=b, bounds only has g=a -> group b dropped (inner join)
    // Shared dtype so categorical codes are compatible.
    let g_dtype = Arc::new(CategoricalDtype::new(vec!["a".into(), "b".into()]).unwrap());
    let mut buf1 = CategoricalColumnBuffer::new(&[2], Arc::clone(&g_dtype), None).unwrap();
    buf1.push_value("a").unwrap();
    buf1.push_value("b").unwrap();
    let col1 = buf1.into_column(IxDyn(&[2])).unwrap();
    let table = common::make_integer_table(vec![0, 0], vec![10, 10], vec![("g", col1)]);

    let mut buf2 = CategoricalColumnBuffer::new(&[1], Arc::clone(&g_dtype), None).unwrap();
    buf2.push_value("a").unwrap();
    let col2 = buf2.into_column(IxDyn(&[1])).unwrap();
    let bounds_table = common::make_integer_table(vec![5], vec![8], vec![("g", col2)]);
    let clipped = table
        .clip(Bounds::PerGroup(bounds_table), &[ColumnKey::new("g")])
        .unwrap();

    assert_eq!(clipped.len(), 1);
    assert_eq!(clipped.start(), vec![5]);
    assert_eq!(clipped.stop(), vec![8]);
    assert_eq!(common::read_cat_column(&clipped, "g"), vec!["a"]);
}

#[test]
fn clip_per_group_missing_group_in_table() {
    // [0,10]g=a, bounds has g=a and g=b -> bounds for b ignored
    // Shared dtype so categorical codes are compatible.
    let g_dtype = Arc::new(CategoricalDtype::new(vec!["a".into(), "b".into()]).unwrap());
    let mut buf1 = CategoricalColumnBuffer::new(&[1], Arc::clone(&g_dtype), None).unwrap();
    buf1.push_value("a").unwrap();
    let col1 = buf1.into_column(IxDyn(&[1])).unwrap();
    let table = common::make_integer_table(vec![0], vec![10], vec![("g", col1)]);

    let mut buf2 = CategoricalColumnBuffer::new(&[2], Arc::clone(&g_dtype), None).unwrap();
    buf2.push_value("a").unwrap();
    buf2.push_value("b").unwrap();
    let col2 = buf2.into_column(IxDyn(&[2])).unwrap();
    let bounds_table = common::make_integer_table(vec![5, 3], vec![8, 12], vec![("g", col2)]);
    let clipped = table
        .clip(Bounds::PerGroup(bounds_table), &[ColumnKey::new("g")])
        .unwrap();

    assert_eq!(clipped.len(), 1);
    assert_eq!(clipped.start(), vec![5]);
    assert_eq!(clipped.stop(), vec![8]);
}

// ===================================================================
// Error cases
// ===================================================================

#[test]
fn clip_per_group_without_group_by() {
    let table = IntervalTable::<Integer>::new(vec![0, 5], vec![10, 15]).unwrap();
    let bounds_table = IntervalTable::<Integer>::new(vec![0], vec![10]).unwrap();
    let result = table.clip(Bounds::PerGroup(bounds_table), &[]);
    assert!(result.is_err());
    assert!(matches!(
        result.unwrap_err(),
        Error::PerGroupRequiresGroupBy
    ));
}

#[test]
fn clip_per_group_duplicate_group_keys() {
    // bounds_table has duplicate group key
    let bounds_table = common::make_integer_table(
        vec![5, 3],
        vec![8, 12],
        vec![("g", common::column_from_strings(&["a", "a"]))],
    );
    let table = common::make_integer_table(
        vec![0],
        vec![10],
        vec![("g", common::column_from_strings(&["a"]))],
    );
    let result = table.clip(Bounds::PerGroup(bounds_table), &[ColumnKey::new("g")]);
    assert!(result.is_err());
    assert!(matches!(result.unwrap_err(), Error::DuplicateGroupKey(_)));
}

#[test]
fn clip_nonexistent_group_column() {
    let table = IntervalTable::<Integer>::new(vec![0, 5], vec![10, 15]).unwrap();
    let result = table.clip(Bounds::Uniform(0, 10), &[ColumnKey::new("nope")]);
    assert!(result.is_err());
    common::assert_missing(result.unwrap_err(), "nope");
}

#[test]
fn clip_uniform_inverted_bounds() {
    let table = IntervalTable::<Integer>::new(vec![0, 5], vec![10, 15]).unwrap();
    let result = table.clip(Bounds::Uniform(10, 5), &[]);
    assert!(matches!(result.unwrap_err(), Error::InvalidBounds { .. }));
}

#[test]
fn clip_uniform_inverted_bounds_float() {
    let table = IntervalTable::<Float>::new(vec![0.0, 5.0], vec![10.0, 15.0]).unwrap();
    let result = table.clip(Bounds::Uniform(10.0, 5.0), &[]);
    assert!(matches!(result.unwrap_err(), Error::InvalidBounds { .. }));
}
