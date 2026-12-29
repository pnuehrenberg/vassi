mod common;

use columnar_store::{ColumnBuffer, ColumnKey, ColumnWriter, I64, TypedKey};
use ndarray::IxDyn;
use tabular_intervals::{Error, Float, Integer, IntervalTable, MergeCondition};

// ===================================================================
// Basic merge (no condition)
// ===================================================================

#[test]
fn merge_no_overlap_consecutive() {
    // [0,4],[5,9],[10,15],[20,25] -> [0,15],[20,25]
    // Adjacent (stop+1==start) merges for Integer
    let table = IntervalTable::<Integer>::new(vec![0, 5, 10, 20], vec![4, 9, 15, 25]).unwrap();
    let merged = table.merge(&[], None).unwrap();
    assert_eq!(merged.start(), vec![0, 20]);
    assert_eq!(merged.stop(), vec![15, 25]);
}

#[test]
fn merge_overlapping() {
    // [0,5],[2,6],[10,15] -> [0,6],[10,15]
    let table = IntervalTable::<Integer>::new(vec![0, 2, 10], vec![5, 6, 15]).unwrap();
    let merged = table.merge(&[], None).unwrap();
    assert_eq!(merged.start(), vec![0, 10]);
    assert_eq!(merged.stop(), vec![6, 15]);
}

#[test]
fn merge_fully_consecutive() {
    // [0,5],[6,11],[12,15] -> [0,15]
    let table = IntervalTable::<Integer>::new(vec![0, 6, 12], vec![5, 11, 15]).unwrap();
    let merged = table.merge(&[], None).unwrap();
    assert_eq!(merged.start(), vec![0]);
    assert_eq!(merged.stop(), vec![15]);
}

#[test]
fn merge_contained() {
    // [0,10],[2,5] -> [0,10]
    let table = IntervalTable::<Integer>::new(vec![0, 2], vec![10, 5]).unwrap();
    let merged = table.merge(&[], None).unwrap();
    assert_eq!(merged.start(), vec![0]);
    assert_eq!(merged.stop(), vec![10]);
}

#[test]
fn merge_grouped() {
    // [0,5]g=a, [2,6]g=a, [0,5]g=b, [10,15]g=b
    // -> [0,6]g=a, [0,5]g=b, [10,15]g=b
    let table = common::make_integer_table(
        vec![0, 2, 0, 10],
        vec![5, 6, 5, 15],
        vec![("g", common::column_from_strings(&["a", "a", "b", "b"]))],
    );
    let merged = table.merge(&[ColumnKey::new("g")], None).unwrap();

    assert_eq!(merged.len(), 3);
    assert_eq!(merged.start(), vec![0, 0, 10]);
    assert_eq!(merged.stop(), vec![6, 5, 15]);
    assert_eq!(common::read_cat_column(&merged, "g"), vec!["a", "b", "b"]);
}

#[test]
fn merge_empty() {
    let table = IntervalTable::<Integer>::new(vec![], vec![]).unwrap();
    let merged = table.merge(&[], None).unwrap();
    assert!(merged.is_empty());
}

// ===================================================================
// Equal condition
// ===================================================================

#[test]
fn merge_equal_basic() {
    // [0,4]id=1, [5,9]id=1, [10,15]id=2
    // Equal(["id"]) -> [0,9]id=1, [10,15]id=2
    let table = common::make_integer_table(
        vec![0, 5, 10],
        vec![4, 9, 15],
        vec![("id", {
            let v = vec![1i64, 1, 2];
            let n = v.len();
            ColumnBuffer::from_vec(v).into_column(IxDyn(&[n])).unwrap()
        })],
    );
    let merged = table
        .merge(&[], Some(MergeCondition::Equal(vec![ColumnKey::new("id")])))
        .unwrap();

    assert_eq!(merged.start(), vec![0, 10]);
    assert_eq!(merged.stop(), vec![9, 15]);

    let key = TypedKey::<I64>::new("id");
    let id_vals = merged.column_values(&key).unwrap();
    assert_eq!(id_vals, vec![1, 2]);
}

#[test]
fn merge_equal_interleaved() {
    // [0,10]id=1, [2,5]id=2, [5,15]id=1
    // Equal(["id"]) -> [0,15]id=1, [2,5]id=2
    // After sorting by [id, start]: id=1: [0,10],[5,15] -> merge to [0,15]; id=2: [2,5] stays
    let table = common::make_integer_table(
        vec![0, 2, 5],
        vec![10, 5, 15],
        vec![("id", {
            let v = vec![1i64, 2, 1];
            let n = v.len();
            ColumnBuffer::from_vec(v).into_column(IxDyn(&[n])).unwrap()
        })],
    );
    let merged = table
        .merge(&[], Some(MergeCondition::Equal(vec![ColumnKey::new("id")])))
        .unwrap();

    assert_eq!(merged.len(), 2);
    assert_eq!(merged.start(), vec![0, 2]);
    assert_eq!(merged.stop(), vec![15, 5]);

    let key = TypedKey::<I64>::new("id");
    let id_vals = merged.column_values(&key).unwrap();
    assert_eq!(id_vals, vec![1, 2]);
}

#[test]
fn merge_equal_non_adjacent_same_value() {
    // [0,4]id=1, [5,9]id=2, [10,14]id=1
    // Equal(["id"]) -> [0,4]id=1, [10,14]id=1, [5,9]id=2
    // id=1 rows sorted together: [0,4],[10,14] - gap (4+1=5 < 10), no merge
    let table = common::make_integer_table(
        vec![0, 5, 10],
        vec![4, 9, 14],
        vec![("id", {
            let v = vec![1i64, 2, 1];
            let n = v.len();
            ColumnBuffer::from_vec(v).into_column(IxDyn(&[n])).unwrap()
        })],
    );
    let merged = table
        .merge(&[], Some(MergeCondition::Equal(vec![ColumnKey::new("id")])))
        .unwrap();

    assert_eq!(merged.len(), 3);
    assert_eq!(merged.start(), vec![0, 10, 5]);
    assert_eq!(merged.stop(), vec![4, 14, 9]);

    let key = TypedKey::<I64>::new("id");
    let id_vals = merged.column_values(&key).unwrap();
    assert_eq!(id_vals, vec![1, 1, 2]);
}

#[test]
fn merge_equal_value_change_then_return() {
    // [0,4]id=1, [5,9]id=1, [10,14]id=2, [15,19]id=1
    // Equal(["id"]) -> sorted by id,start: id=1: [0,4],[5,9],[15,19]; id=2: [10,14]
    //   id=1: [0,4]+[5,9] merge to [0,9], then [15,19] gap -> separate
    //   id=2: [10,14] alone
    // Result: [0,9]id=1, [15,19]id=1, [10,14]id=2
    let table = common::make_integer_table(
        vec![0, 5, 10, 15],
        vec![4, 9, 14, 19],
        vec![("id", {
            let v = vec![1i64, 1, 2, 1];
            let n = v.len();
            ColumnBuffer::from_vec(v).into_column(IxDyn(&[n])).unwrap()
        })],
    );
    let merged = table
        .merge(&[], Some(MergeCondition::Equal(vec![ColumnKey::new("id")])))
        .unwrap();

    assert_eq!(merged.len(), 3);
    assert_eq!(merged.start(), vec![0, 15, 10]);
    assert_eq!(merged.stop(), vec![9, 19, 14]);

    let key = TypedKey::<I64>::new("id");
    let id_vals = merged.column_values(&key).unwrap();
    assert_eq!(id_vals, vec![1, 1, 2]);
}

#[test]
fn merge_equal_with_group_by() {
    // [0,4]g=a,id=1, [5,9]g=a,id=2, [0,4]g=b,id=1, [5,9]g=b,id=1
    // group_by=["g"], Equal(["id"])
    // effective group = ["g","id"]
    // After sort by [g,id,start]:
    //   g=a,id=1: [0,4] -> [0,4]
    //   g=a,id=2: [5,9] -> [5,9]
    //   g=b,id=1: [0,4],[5,9] -> [0,9]
    // Result: [0,4]g=a,id=1, [5,9]g=a,id=2, [0,9]g=b,id=1
    let table = common::make_integer_table(
        vec![0, 5, 0, 5],
        vec![4, 9, 4, 9],
        vec![
            ("g", common::column_from_strings(&["a", "a", "b", "b"])),
            ("id", {
                let v = vec![1i64, 2, 1, 1];
                let n = v.len();
                ColumnBuffer::from_vec(v).into_column(IxDyn(&[n])).unwrap()
            }),
        ],
    );
    let merged = table
        .merge(
            &[ColumnKey::new("g")],
            Some(MergeCondition::Equal(vec![ColumnKey::new("id")])),
        )
        .unwrap();

    assert_eq!(merged.len(), 3);
    assert_eq!(merged.start(), vec![0, 5, 0]);
    assert_eq!(merged.stop(), vec![4, 9, 9]);
    assert_eq!(common::read_cat_column(&merged, "g"), vec!["a", "a", "b"]);

    let id_key = TypedKey::<I64>::new("id");
    let id_vals = merged.column_values(&id_key).unwrap();
    assert_eq!(id_vals, vec![1, 2, 1]);
}

#[test]
fn merge_equal_multi_column() {
    // [0,4]x=1,y=a, [5,9]x=1,y=b, [10,14]x=1,y=a
    // Equal(["x","y"]) -> each (x,y) combination is a separate group
    //   (1,"a"): [0,4],[10,14] - gap (4+1=5 < 10), no merge
    //   (1,"b"): [5,9] alone
    // Result: [0,4]x=1,y=a, [10,14]x=1,y=a, [5,9]x=1,y=b
    let table = common::make_integer_table(
        vec![0, 5, 10],
        vec![4, 9, 14],
        vec![
            ("x", {
                let v = vec![1i64, 1, 1];
                let n = v.len();
                ColumnBuffer::from_vec(v).into_column(IxDyn(&[n])).unwrap()
            }),
            ("y", common::column_from_strings(&["a", "b", "a"])),
        ],
    );
    let merged = table
        .merge(
            &[],
            Some(MergeCondition::Equal(vec![
                ColumnKey::new("x"),
                ColumnKey::new("y"),
            ])),
        )
        .unwrap();

    assert_eq!(merged.len(), 3);
    assert_eq!(merged.start(), vec![0, 10, 5]);
    assert_eq!(merged.stop(), vec![4, 14, 9]);
}

#[test]
fn merge_equal_empty() {
    // Empty table without "id" column -> error (column doesn't exist)
    let table = IntervalTable::<Integer>::new(vec![], vec![]).unwrap();
    let result = table.merge(&[], Some(MergeCondition::Equal(vec![ColumnKey::new("id")])));
    common::assert_missing(result.unwrap_err(), "id");
}

#[test]
fn merge_empty_no_condition() {
    // Empty table with no condition -> success
    let table = IntervalTable::<Integer>::new(vec![], vec![]).unwrap();
    let merged = table.merge(&[], None).unwrap();
    assert!(merged.is_empty());
}

#[test]
fn merge_equal_single_row() {
    let table = common::make_integer_table(
        vec![0],
        vec![4],
        vec![("id", {
            let v = vec![1i64];
            let n = v.len();
            ColumnBuffer::from_vec(v).into_column(IxDyn(&[n])).unwrap()
        })],
    );
    let merged = table
        .merge(&[], Some(MergeCondition::Equal(vec![ColumnKey::new("id")])))
        .unwrap();

    assert_eq!(merged.len(), 1);
    assert_eq!(merged.start(), vec![0]);
    assert_eq!(merged.stop(), vec![4]);
}

// ===================================================================
// Error cases
// ===================================================================

#[test]
fn merge_nonexistent_group_column() {
    let table = IntervalTable::<Integer>::new(vec![0, 5], vec![4, 9]).unwrap();
    let result = table.merge(&[ColumnKey::new("nope")], None);
    common::assert_missing(result.unwrap_err(), "nope");
}

#[test]
fn merge_nonexistent_condition_column() {
    let table = IntervalTable::<Integer>::new(vec![0, 5], vec![4, 9]).unwrap();
    let result = table.merge(
        &[],
        Some(MergeCondition::Equal(vec![ColumnKey::new("nope")])),
    );
    common::assert_missing(result.unwrap_err(), "nope");
}

#[test]
fn merge_f64_condition_column() {
    let table = common::make_integer_table(
        vec![0, 5],
        vec![4, 9],
        vec![("float_col", {
            let v = vec![1.0, 2.0];
            let n = v.len();
            ColumnBuffer::from_vec(v).into_column(IxDyn(&[n])).unwrap()
        })],
    );
    let result = table.merge(
        &[],
        Some(MergeCondition::Equal(vec![ColumnKey::new("float_col")])),
    );
    assert!(result.is_err());
    match result.unwrap_err() {
        Error::Data(columnar_store::Error::NotDiscrete { key, .. }) => {
            assert_eq!(key, Some(ColumnKey::new("float_col")));
        }
        other => panic!("expected NotDiscrete, got {other}"),
    }
}

// ===================================================================
// Metadata preservation
// ===================================================================

#[test]
fn merge_preserves_metadata_first_row() {
    // When intervals merge, metadata should come from the first row of the segment
    let table = common::make_integer_table(
        vec![0, 2, 10],
        vec![5, 6, 15],
        vec![(
            "label",
            common::column_from_strings(&["first", "second", "third"]),
        )],
    );
    let merged = table.merge(&[], None).unwrap();

    assert_eq!(merged.len(), 2);
    // [0,5] and [2,6] merge -> label from first row "first"
    // [10,15] stays -> "third"
    assert_eq!(
        common::read_cat_column(&merged, "label"),
        vec!["first", "third"]
    );
}

// ===================================================================
// Float merge (no +1 adjacency)
// ===================================================================

#[test]
fn merge_float_overlapping() {
    // Float: [0.0, 5.0], [3.0, 8.0], [10.0, 15.0] -> [0.0, 8.0], [10.0, 15.0]
    let table = IntervalTable::<Float>::new(vec![0.0, 3.0, 10.0], vec![5.0, 8.0, 15.0]).unwrap();
    let merged = table.merge(&[], None).unwrap();
    assert_eq!(merged.start(), vec![0.0, 10.0]);
    assert_eq!(merged.stop(), vec![8.0, 15.0]);
}

#[test]
fn merge_float_no_adjacency() {
    // Float: [0.0, 5.0], [5.0, 10.0] -> [0.0, 10.0] (touching, not gap)
    // But [0.0, 5.0], [5.1, 10.0] -> two separate (gap)
    let table = IntervalTable::<Float>::new(vec![0.0, 5.0], vec![5.0, 10.0]).unwrap();
    let merged = table.merge(&[], None).unwrap();
    // start_i (5.0) <= cum_max_stop (5.0), so NOT a gap -> merge
    assert_eq!(merged.start(), vec![0.0]);
    assert_eq!(merged.stop(), vec![10.0]);
}

#[test]
fn merge_float_gap() {
    // Float: [0.0, 5.0], [5.1, 10.0] -> two separate segments
    let table = IntervalTable::<Float>::new(vec![0.0, 5.1], vec![5.0, 10.0]).unwrap();
    let merged = table.merge(&[], None).unwrap();
    assert_eq!(merged.start(), vec![0.0, 5.1]);
    assert_eq!(merged.stop(), vec![5.0, 10.0]);
}

#[test]
fn merge_integer_adjacency_vs_gap() {
    // Integer: [0,5],[6,10] -> adjacent (5+1==6), merge to [0,10]
    // Integer: [0,5],[7,10] -> gap (5+1=6 < 7), no merge
    let table1 = IntervalTable::<Integer>::new(vec![0, 6], vec![5, 10]).unwrap();
    let merged1 = table1.merge(&[], None).unwrap();
    assert_eq!(merged1.start(), vec![0]);
    assert_eq!(merged1.stop(), vec![10]);

    let table2 = IntervalTable::<Integer>::new(vec![0, 7], vec![5, 10]).unwrap();
    let merged2 = table2.merge(&[], None).unwrap();
    assert_eq!(merged2.start(), vec![0, 7]);
    assert_eq!(merged2.stop(), vec![5, 10]);
}

// ===================================================================
// Unsorted input
// ===================================================================

#[test]
fn merge_unsorted_input() {
    // Input not sorted by start; merge should sort first
    let table = IntervalTable::<Integer>::new(vec![10, 0, 2], vec![15, 5, 6]).unwrap();
    let merged = table.merge(&[], None).unwrap();
    assert_eq!(merged.start(), vec![0, 10]);
    assert_eq!(merged.stop(), vec![6, 15]);
}
