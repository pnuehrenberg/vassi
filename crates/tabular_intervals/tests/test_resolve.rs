mod common;

use columnar_store::{ColumnBuffer, ColumnKey, ColumnWriter, I64, TypedKey};
use ndarray::IxDyn;
use tabular_intervals::{Integer, IntervalTable, PriorityOrder};

use common::make_integer_table;

/// Collect (start, stop) pairs sorted by start for comparison.
fn sorted_intervals(table: &IntervalTable<Integer>) -> Vec<(i64, i64)> {
    let mut pairs: Vec<(i64, i64)> = table.start().into_iter().zip(table.stop()).collect();
    pairs.sort();
    pairs
}

/// [1,5] p=1, [3,4] p=2 -> [1,2] p=1, [3,4] p=2, [5,5] p=1
#[test]
fn resolve_simple_priority() {
    let table = make_integer_table(
        vec![1, 3],
        vec![5, 4],
        vec![("probability", {
            let v = vec![1i64, 2];
            let n = v.len();
            ColumnBuffer::from_vec(v).into_column(IxDyn(&[n])).unwrap()
        })],
    );

    let result = table
        .resolve(
            &ColumnKey::new("probability"),
            PriorityOrder::Higher,
            &[],
            false,
        )
        .unwrap();

    assert_eq!(sorted_intervals(&result), vec![(1, 2), (3, 4), (5, 5)]);

    // Check priority values
    let p: Vec<i64> = result
        .column_values(&TypedKey::<I64>::new("probability"))
        .unwrap();
    let mut rows: Vec<(i64, i64)> = result.start().into_iter().zip(p).collect();
    rows.sort();
    assert_eq!(rows, vec![(1, 1), (3, 2), (5, 1)]);
}

/// [0,10] p=1, [5,8] p=2, [10,15] p=1 -> [0,4] p=1, [5,8] p=2, [9,15] p=1
#[test]
fn resolve_complex() {
    let table = make_integer_table(
        vec![0, 5, 10],
        vec![10, 8, 15],
        vec![("priority", {
            let v = vec![1i64, 2, 1];
            let n = v.len();
            ColumnBuffer::from_vec(v).into_column(IxDyn(&[n])).unwrap()
        })],
    );

    let result = table
        .resolve(
            &ColumnKey::new("priority"),
            PriorityOrder::Higher,
            &[],
            false,
        )
        .unwrap();

    let intervals = sorted_intervals(&result);
    assert_eq!(intervals, vec![(0, 4), (5, 8), (9, 15)]);

    let p: Vec<i64> = result
        .column_values(&TypedKey::<I64>::new("priority"))
        .unwrap();
    let mut rows: Vec<(i64, i64)> = result.start().into_iter().zip(p).collect();
    rows.sort();
    assert_eq!(rows, vec![(0, 1), (5, 2), (9, 1)]);
}

/// [0,10] p=1, [1,9] p=0 -> [0,10] p=1
#[test]
fn resolve_masked() {
    let table = make_integer_table(
        vec![0, 1],
        vec![10, 9],
        vec![("probability", {
            let v = vec![1i64, 0];
            let n = v.len();
            ColumnBuffer::from_vec(v).into_column(IxDyn(&[n])).unwrap()
        })],
    );

    let result = table
        .resolve(
            &ColumnKey::new("probability"),
            PriorityOrder::Higher,
            &[],
            false,
        )
        .unwrap();

    assert_eq!(result.start(), vec![0]);
    assert_eq!(result.stop(), vec![10]);
}

/// Group "a": [0,5] p=1, [2,4] p=2 -> [0,1] p=1, [2,4] p=2, [5,5] p=1
/// Group "b": [0,5] p=1, [2,4] p=0 -> [0,5] p=1
#[test]
fn resolve_grouped() {
    let table = make_integer_table(
        vec![0, 2, 0, 2],
        vec![5, 4, 5, 4],
        vec![
            ("group", common::column_from_strings(&["a", "a", "b", "b"])),
            ("p", {
                let v = vec![1i64, 2, 1, 0];
                let n = v.len();
                ColumnBuffer::from_vec(v).into_column(IxDyn(&[n])).unwrap()
            }),
        ],
    );

    let result = table
        .resolve(
            &ColumnKey::new("p"),
            PriorityOrder::Higher,
            &[ColumnKey::new("group")],
            false,
        )
        .unwrap();

    // Collect (group, start, stop, p) tuples sorted for comparison
    let starts = result.start();
    let stops = result.stop();
    let groups = common::read_cat_column(&result, "group");
    let priorities: Vec<i64> = result.column_values(&TypedKey::<I64>::new("p")).unwrap();

    let mut rows: Vec<(String, i64, i64, i64)> = groups
        .into_iter()
        .zip(starts)
        .zip(stops)
        .zip(priorities)
        .map(|(((g, s), e), p)| (g, s, e, p))
        .collect();
    rows.sort();

    assert_eq!(
        rows,
        vec![
            ("a".into(), 0, 1, 1),
            ("a".into(), 2, 4, 2),
            ("a".into(), 5, 5, 1),
            ("b".into(), 0, 5, 1),
        ]
    );
}

/// [0,20] p=1 "A", [5,15] p=2 "B", [8,12] p=3 "C"
/// -> [0,4] A, [5,7] B, [8,12] C, [13,15] B, [16,20] A
#[test]
fn resolve_complex_scenario() {
    let table = make_integer_table(
        vec![0, 5, 8],
        vec![20, 15, 12],
        vec![
            ("priority", {
                let v = vec![1i64, 2, 3];
                let n = v.len();
                ColumnBuffer::from_vec(v).into_column(IxDyn(&[n])).unwrap()
            }),
            ("id", common::column_from_strings(&["A", "B", "C"])),
        ],
    );

    let result = table
        .resolve(
            &ColumnKey::new("priority"),
            PriorityOrder::Higher,
            &[],
            false,
        )
        .unwrap();

    let intervals = sorted_intervals(&result);
    assert_eq!(intervals, vec![(0, 4), (5, 7), (8, 12), (13, 15), (16, 20)]);

    let ids = common::read_cat_column(&result, "id");
    let mut rows: Vec<(i64, String)> = result.start().into_iter().zip(ids).collect();
    rows.sort();
    assert_eq!(
        rows,
        vec![
            (0, "A".into()),
            (5, "B".into()),
            (8, "C".into()),
            (13, "B".into()),
            (16, "A".into()),
        ]
    );
}

/// [0,20] p=1, [5,15] p=2, [8,12] p=3
/// drop_partial=true -> only [8,12] p=3 "C" survives
#[test]
fn resolve_drop_partial() {
    let table = make_integer_table(
        vec![0, 5, 8],
        vec![20, 15, 12],
        vec![
            ("priority", {
                let v = vec![1i64, 2, 3];
                let n = v.len();
                ColumnBuffer::from_vec(v).into_column(IxDyn(&[n])).unwrap()
            }),
            ("id", common::column_from_strings(&["A", "B", "C"])),
        ],
    );

    let result = table
        .resolve(
            &ColumnKey::new("priority"),
            PriorityOrder::Higher,
            &[],
            true,
        )
        .unwrap();

    assert_eq!(result.len(), 1);
    assert_eq!(result.start(), vec![8]);
    assert_eq!(result.stop(), vec![12]);
    assert_eq!(common::read_cat_column(&result, "id"), vec!["C"]);
}

/// Disjoint: [0,5] p=1, [10,15] p=1 -> both survive
#[test]
fn resolve_drop_partial_no_clips() {
    let table = make_integer_table(
        vec![0, 10],
        vec![5, 15],
        vec![("p", {
            let v = vec![1i64, 1];
            let n = v.len();
            ColumnBuffer::from_vec(v).into_column(IxDyn(&[n])).unwrap()
        })],
    );

    let result = table
        .resolve(&ColumnKey::new("p"), PriorityOrder::Higher, &[], true)
        .unwrap();

    assert_eq!(sorted_intervals(&result), vec![(0, 5), (10, 15)]);
}

/// [0,10] p=1 "A", [2,8] p=2 "B"
/// drop_partial=true -> only [2,8] "B" survives (A gets split)
#[test]
fn resolve_drop_partial_contained() {
    let table = make_integer_table(
        vec![0, 2],
        vec![10, 8],
        vec![
            ("p", {
                let v = vec![1i64, 2];
                let n = v.len();
                ColumnBuffer::from_vec(v).into_column(IxDyn(&[n])).unwrap()
            }),
            ("id", common::column_from_strings(&["A", "B"])),
        ],
    );

    let result = table
        .resolve(&ColumnKey::new("p"), PriorityOrder::Higher, &[], true)
        .unwrap();

    assert_eq!(result.len(), 1);
    assert_eq!(result.start(), vec![2]);
    assert_eq!(result.stop(), vec![8]);
}

/// Group 1: [0,20] p=1 "A", [5,15] p=2 "B", [8,12] p=3 "C" -> only C survives
/// Group 2: [100,105] p=1 "D", [110,115] p=1 "E" -> both survive (disjoint)
#[test]
fn resolve_drop_partial_grouped() {
    let table = make_integer_table(
        vec![0, 5, 8, 100, 110],
        vec![20, 15, 12, 105, 115],
        vec![
            ("group", {
                let v = vec![1i64, 1, 1, 2, 2];
                let n = v.len();
                ColumnBuffer::from_vec(v).into_column(IxDyn(&[n])).unwrap()
            }),
            ("p", {
                let v = vec![1i64, 2, 3, 1, 1];
                let n = v.len();
                ColumnBuffer::from_vec(v).into_column(IxDyn(&[n])).unwrap()
            }),
            (
                "id",
                common::column_from_strings(&["A", "B", "C", "D", "E"]),
            ),
        ],
    );

    let result = table
        .resolve(
            &ColumnKey::new("p"),
            PriorityOrder::Higher,
            &[ColumnKey::new("group")],
            true,
        )
        .unwrap();

    let intervals = sorted_intervals(&result);
    assert_eq!(intervals, vec![(8, 12), (100, 105), (110, 115)]);

    let ids = common::read_cat_column(&result, "id");
    let mut rows: Vec<(i64, String)> = result.start().into_iter().zip(ids).collect();
    rows.sort();
    assert_eq!(
        rows,
        vec![(8, "C".into()), (100, "D".into()), (110, "E".into())]
    );
}

/// Empty table returns empty.
#[test]
fn resolve_empty_table() {
    let table = IntervalTable::<Integer>::new(vec![], vec![])
        .unwrap()
        .with_column("p", {
            let v = Vec::<i64>::new();
            let n = v.len();
            ColumnBuffer::from_vec(v).into_column(IxDyn(&[n])).unwrap()
        })
        .unwrap();

    let result = table
        .resolve(&ColumnKey::new("p"), PriorityOrder::Higher, &[], false)
        .unwrap();

    assert!(result.is_empty());
}

/// Non-numeric (Categorical) priority column returns InvalidPriorityColumn.
#[test]
fn resolve_invalid_priority_column() {
    let table = make_integer_table(
        vec![0],
        vec![5],
        vec![("label", common::column_from_strings(&["A"]))],
    );

    let err = table
        .resolve(&ColumnKey::new("label"), PriorityOrder::Higher, &[], false)
        .unwrap_err();

    assert!(
        err.to_string().contains("priority column"),
        "expected InvalidPriorityColumn, got: {err}"
    );
}

/// F64 group column returns NotDiscrete.
#[test]
fn resolve_invalid_group_column() {
    let table = make_integer_table(
        vec![0],
        vec![5],
        vec![
            ("p", {
                let v = vec![1i64];
                let n = v.len();
                ColumnBuffer::from_vec(v).into_column(IxDyn(&[n])).unwrap()
            }),
            ("weight", {
                let v = vec![1.5f64];
                let n = v.len();
                ColumnBuffer::from_vec(v).into_column(IxDyn(&[n])).unwrap()
            }),
        ],
    );

    let err = table
        .resolve(
            &ColumnKey::new("p"),
            PriorityOrder::Higher,
            &[ColumnKey::new("weight")],
            false,
        )
        .unwrap_err();

    assert!(matches!(
        err,
        tabular_intervals::Error::Data(columnar_store::Error::NotDiscrete { .. })
    ));
}

/// F64 metadata (non-priority) column is preserved through resolve.
#[test]
fn resolve_f64_metadata_column() {
    let table = IntervalTable::<Integer>::new(vec![0, 2], vec![5, 4])
        .unwrap()
        .with_column("p", {
            let v = vec![1i64, 2];
            let n = v.len();
            ColumnBuffer::from_vec(v).into_column(IxDyn(&[n])).unwrap()
        })
        .unwrap()
        .with_column("weight", {
            let v = vec![1.5f64, 2.5];
            let n = v.len();
            ColumnBuffer::from_vec(v).into_column(IxDyn(&[n])).unwrap()
        })
        .unwrap();

    let result = table
        .resolve(&ColumnKey::new("p"), PriorityOrder::Higher, &[], false)
        .unwrap();

    // [0,1] p=1 w=1.5, [2,4] p=2 w=2.5, [5,5] p=1 w=1.5
    let intervals = sorted_intervals(&result);
    assert_eq!(intervals, vec![(0, 1), (2, 4), (5, 5)]);

    let weights: Vec<f64> = result
        .column_values(&columnar_store::TypedKey::<columnar_store::F64>::new(
            "weight",
        ))
        .unwrap();
    let mut rows: Vec<(i64, f64)> = result.start().into_iter().zip(weights).collect();
    rows.sort_by_key(|r| r.0);
    assert_eq!(rows, vec![(0, 1.5), (2, 2.5), (5, 1.5)]);
}

/// F64 priority column works correctly.
#[test]
fn resolve_f64_priority() {
    let table = IntervalTable::<Integer>::new(vec![0, 2], vec![5, 4])
        .unwrap()
        .with_column("score", {
            let v = vec![1.5f64, 2.5];
            let n = v.len();
            ColumnBuffer::from_vec(v).into_column(IxDyn(&[n])).unwrap()
        })
        .unwrap();

    let result = table
        .resolve(&ColumnKey::new("score"), PriorityOrder::Higher, &[], false)
        .unwrap();

    // [0,1] score=1.5, [2,4] score=2.5, [5,5] score=1.5
    let intervals = sorted_intervals(&result);
    assert_eq!(intervals, vec![(0, 1), (2, 4), (5, 5)]);
}

/// 0.0 and -0.0 are equal, and the later row wins a tie.
#[test]
fn resolve_zero_priorities_of_either_sign_tie() {
    for order in [PriorityOrder::Higher, PriorityOrder::Lower] {
        for priorities in [[0.0f64, -0.0], [-0.0, 0.0]] {
            let column = ColumnBuffer::from_vec(priorities.to_vec())
                .into_column(IxDyn(&[2]))
                .unwrap();
            let table = make_integer_table(vec![0, 3], vec![5, 8], vec![("p", column)]);
            let result = table
                .resolve(&ColumnKey::new("p"), order, &[], false)
                .unwrap();
            assert_eq!(
                sorted_intervals(&result),
                vec![(0, 2), (3, 8)],
                "{order:?} {priorities:?}"
            );
        }
    }
}

/// PriorityOrder::Lower makes lowest value win.
/// [1,5] p=1, [3,4] p=2
/// With Lower: p=1 wins in overlap region [3,4]
/// -> single interval [1,5] p=1
#[test]
fn resolve_lower_priority_wins() {
    let table = make_integer_table(
        vec![1, 3],
        vec![5, 4],
        vec![("p", {
            let v = vec![1i64, 2];
            let n = v.len();
            ColumnBuffer::from_vec(v).into_column(IxDyn(&[n])).unwrap()
        })],
    );

    let result = table
        .resolve(&ColumnKey::new("p"), PriorityOrder::Lower, &[], false)
        .unwrap();

    // With Lower order, p=1 beats p=2. Since row 0 ([1,5]) wins everywhere,
    // the merge produces a single [1,5] p=1.
    assert_eq!(result.start(), vec![1]);
    assert_eq!(result.stop(), vec![5]);
    let p: Vec<i64> = result.column_values(&TypedKey::<I64>::new("p")).unwrap();
    assert_eq!(p, vec![1]);
}

/// Nonexistent priority column returns error.
#[test]
fn resolve_nonexistent_priority_column() {
    let table = make_integer_table(vec![0], vec![5], vec![]);

    let err = table
        .resolve(
            &ColumnKey::new("nonexistent"),
            PriorityOrder::Higher,
            &[],
            false,
        )
        .unwrap_err();

    common::assert_missing(err, "nonexistent");
}
