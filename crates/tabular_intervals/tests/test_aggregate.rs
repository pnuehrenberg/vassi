mod common;

use std::sync::Arc;

use columnar_store::{
    CategoricalColumnBuffer, CategoricalDtype, ColumnBuffer, ColumnKey, ColumnWriter, DType, I64,
    Scalar, TypedKey,
};
use ndarray::IxDyn;
use tabular_intervals::{BackgroundFilter, Error, Integer, IntervalTable, PriorityOrder};

#[test]
fn aggregate_simple_gap_with_background() {
    // Rows: [0,5]A, [10,15]A, [20,25]B, [50,55]A, [60,65]A
    // Background: category=="B", max_gap=10
    // Foreground A's: [0,5],[10,15] gap=4 -> bout 0; [50,55],[60,65] gap=4 -> bout 1
    let table = common::make_integer_table(
        vec![0, 10, 20, 50, 60],
        vec![5, 15, 25, 55, 65],
        vec![
            (
                "category",
                common::column_from_strings(&["A", "A", "B", "A", "A"]),
            ),
            ("value", {
                let v = vec![10.0, 20.0, 30.0, 40.0, 50.0];
                let n = v.len();
                ColumnBuffer::from_vec(v).into_column(IxDyn(&[n])).unwrap()
            }),
        ],
    );

    // Get the categorical dtype to build the filter
    let raw = table
        .view()
        .store()
        .column(&ColumnKey::new("category"))
        .unwrap();
    let (_, cat_dtype) = raw.as_categorical().unwrap();
    let filter = BackgroundFilter::ColumnEquals(
        ColumnKey::new("category"),
        Scalar::Categorical {
            code: cat_dtype.encode("B").unwrap(),
            dtype: Arc::clone(cat_dtype),
        },
    );
    let (bouts, intervals_with_id) = table.aggregate(10, &[], Some(&filter)).unwrap();

    // Bouts: [0,15] bout_id=0, [50,65] bout_id=1
    assert_eq!(bouts.len(), 2);
    let mut bout_rows: Vec<(i64, i64, i64)> = bouts
        .start()
        .into_iter()
        .zip(bouts.stop())
        .zip(
            bouts
                .column_values(&TypedKey::<I64>::new("bout_id"))
                .unwrap(),
        )
        .map(|((s, e), id)| (s, e, id))
        .collect();
    bout_rows.sort();
    assert_eq!(bout_rows, vec![(0, 15, 0), (50, 65, 1)]);

    // Original with bout_id: A=0,A=0,B=-1,A=1,A=1
    assert_eq!(intervals_with_id.len(), 5);
    let ids = intervals_with_id
        .column_values(&TypedKey::<I64>::new("bout_id"))
        .unwrap();
    assert_eq!(ids, vec![0, 0, -1, 1, 1]);
}

#[test]
fn aggregate_all_foreground() {
    // No background filter -- all rows are foreground
    let table = common::make_integer_table(
        vec![0, 10],
        vec![4, 19],
        vec![("label", common::column_from_strings(&["X", "Y"]))],
    );

    let (bouts, intervals_with_id) = table.aggregate(10, &[], None).unwrap();
    assert_eq!(bouts.len(), 1);
    assert_eq!(bouts.start(), vec![0]);
    assert_eq!(bouts.stop(), vec![19]);

    let ids = intervals_with_id
        .column_values(&TypedKey::<I64>::new("bout_id"))
        .unwrap();
    assert_eq!(ids, vec![0, 0]);
}

#[test]
fn aggregate_grouped() {
    // User 1: [0,5],[10,15] gap=4 -> bout 0; User 2: [0,5],[100,105] gap=94 -> bout 0, bout 1
    let table = common::make_integer_table(
        vec![0, 10, 0, 100],
        vec![5, 15, 5, 105],
        vec![("user", {
            let v = vec![1i64, 1, 2, 2];
            let n = v.len();
            ColumnBuffer::from_vec(v).into_column(IxDyn(&[n])).unwrap()
        })],
    );

    let (bouts, _) = table
        .aggregate(10, &[ColumnKey::new("user")], None)
        .unwrap();
    assert_eq!(bouts.len(), 3);

    let user_vals = bouts.column_values(&TypedKey::<I64>::new("user")).unwrap();
    let bout_ids = bouts
        .column_values(&TypedKey::<I64>::new("bout_id"))
        .unwrap();
    let starts = bouts.start();
    let stops = bouts.stop();

    let mut rows: Vec<(i64, i64, i64, i64)> = user_vals
        .into_iter()
        .zip(starts)
        .zip(stops)
        .zip(bout_ids)
        .map(|(((u, s), e), b)| (u, s, e, b))
        .collect();
    rows.sort();
    assert_eq!(rows, vec![(1, 0, 15, 0), (2, 0, 5, 0), (2, 100, 105, 1)]);
}

#[test]
fn aggregate_empty() {
    let table = IntervalTable::<Integer>::new(vec![], vec![]).unwrap();
    let (bouts, intervals_with_id) = table.aggregate(10, &[], None).unwrap();
    assert!(bouts.is_empty());
    assert!(intervals_with_id.is_empty());
}

#[test]
fn aggregate_all_background() {
    let table = common::make_integer_table(
        vec![0, 10],
        vec![5, 15],
        vec![("cat", common::column_from_strings(&["B", "B"]))],
    );
    let raw = table.view().store().column(&ColumnKey::new("cat")).unwrap();
    let (_, cat_dtype) = raw.as_categorical().unwrap();
    let filter = BackgroundFilter::ColumnEquals(
        ColumnKey::new("cat"),
        Scalar::Categorical {
            code: cat_dtype.encode("B").unwrap(),
            dtype: Arc::clone(cat_dtype),
        },
    );
    let (bouts, intervals_with_id) = table.aggregate(10, &[], Some(&filter)).unwrap();

    assert!(bouts.is_empty());
    let ids = intervals_with_id
        .column_values(&TypedKey::<I64>::new("bout_id"))
        .unwrap();
    assert_eq!(ids, vec![-1, -1]);
}

#[test]
fn aggregate_single_row() {
    let table = common::make_integer_table(vec![0], vec![5], vec![]);
    let (bouts, intervals_with_id) = table.aggregate(10, &[], None).unwrap();

    assert_eq!(bouts.len(), 1);
    assert_eq!(bouts.start(), vec![0]);
    assert_eq!(bouts.stop(), vec![5]);

    let ids = intervals_with_id
        .column_values(&TypedKey::<I64>::new("bout_id"))
        .unwrap();
    assert_eq!(ids, vec![0]);
}

#[test]
fn aggregate_max_gap_zero() {
    // [0,5], [7,10], [11,15] -- gaps: 1, 0
    // max_gap=0: gap=1 > 0 -> new bout; gap=0 not > 0 -> same bout
    let table = common::make_integer_table(vec![0, 7, 11], vec![5, 10, 15], vec![]);
    let (bouts, intervals_with_id) = table.aggregate(0, &[], None).unwrap();

    assert_eq!(bouts.len(), 2);
    let ids = intervals_with_id
        .column_values(&TypedKey::<I64>::new("bout_id"))
        .unwrap();
    assert_eq!(ids, vec![0, 1, 1]);
}

#[test]
fn aggregate_unsorted_input() {
    // Same data as simple_gap but unsorted -- should sort internally
    let table = common::make_integer_table(vec![60, 0, 50, 10], vec![65, 5, 55, 15], vec![]);
    let (bouts, _) = table.aggregate(10, &[], None).unwrap();
    // After sort: [0,5],[10,15],[50,55],[60,65]
    // Gaps: 4, 34, 4. max_gap=10 -> bout 0 ([0,15]), bout 1 ([50,65])
    assert_eq!(bouts.len(), 2);
    let mut starts = bouts.start();
    starts.sort();
    assert_eq!(starts, vec![0, 50]);
}

#[test]
fn aggregate_categorical_background_filter() {
    // Build a table with a categorical "activity" column using CategoricalColumnBuffer
    let cat = Arc::new(CategoricalDtype::new(vec!["walk".into(), "rest".into()]).unwrap());
    let mut buf = CategoricalColumnBuffer::new(&[5], Arc::clone(&cat), None).unwrap();
    buf.push_value("walk").unwrap();
    buf.push_value("walk").unwrap();
    buf.push_value("rest").unwrap();
    buf.push_value("walk").unwrap();
    buf.push_value("walk").unwrap();
    let col = buf.into_column(IxDyn(&[5])).unwrap();

    let table = IntervalTable::<Integer>::new(vec![0, 10, 20, 50, 60], vec![5, 15, 25, 55, 65])
        .unwrap()
        .with_column("activity", col)
        .unwrap();

    // Background = "rest", max_gap = 10
    let filter = BackgroundFilter::ColumnEquals(
        ColumnKey::new("activity"),
        Scalar::Categorical {
            code: cat.encode("rest").unwrap(),
            dtype: Arc::clone(&cat),
        },
    );
    let (bouts, intervals_with_id) = table.aggregate(10, &[], Some(&filter)).unwrap();

    // Foreground "walk": [0,5],[10,15] gap=4 -> bout 0; [50,55],[60,65] gap=4 -> bout 1
    assert_eq!(bouts.len(), 2);
    let mut bout_rows: Vec<(i64, i64, i64)> = bouts
        .start()
        .into_iter()
        .zip(bouts.stop())
        .zip(
            bouts
                .column_values(&TypedKey::<I64>::new("bout_id"))
                .unwrap(),
        )
        .map(|((s, e), id)| (s, e, id))
        .collect();
    bout_rows.sort();
    assert_eq!(bout_rows, vec![(0, 15, 0), (50, 65, 1)]);

    // Original: walk=0, walk=0, rest=-1, walk=1, walk=1
    let ids = intervals_with_id
        .column_values(&TypedKey::<I64>::new("bout_id"))
        .unwrap();
    assert_eq!(ids, vec![0, 0, -1, 1, 1]);
}

#[test]
fn aggregate_does_not_emit_a_bout_inside_an_earlier_one() {
    // (5, 10) sits inside (0, 100), so the bout still reaches stop 100 and
    // (50, 60) adds nothing to it.
    let table = common::make_integer_table(vec![0, 5, 50], vec![100, 10, 60], vec![]);
    let (bouts, _) = table.aggregate(0, &[], None).unwrap();

    assert_eq!(bouts.start(), vec![0]);
    assert_eq!(bouts.stop(), vec![100]);
}

#[test]
fn aggregate_measures_the_gap_from_the_furthest_stop_so_far() {
    // (102, 110) is one uncovered timestamp past (0, 100), which max_gap=1
    // tolerates. The contained (5, 10) in between leaves that distance
    // unchanged.
    let table = common::make_integer_table(vec![0, 5, 102], vec![100, 10, 110], vec![]);
    let (bouts, _) = table.aggregate(1, &[], None).unwrap();

    assert_eq!(bouts.start(), vec![0]);
    assert_eq!(bouts.stop(), vec![110]);
}

#[test]
fn aggregate_keeps_the_furthest_stop_within_its_own_group() {
    // Category "A" reaches stop 100 through a containment; category "B" splits
    // at its own 39-timestamp gap.
    let table = common::make_integer_table(
        vec![0, 5, 0, 50],
        vec![100, 10, 10, 60],
        vec![(
            "category",
            common::column_from_strings(&["A", "A", "B", "B"]),
        )],
    );
    let (bouts, _) = table
        .aggregate(0, &[ColumnKey::new("category")], None)
        .unwrap();

    let mut spans: Vec<(i64, i64)> = bouts.start().into_iter().zip(bouts.stop()).collect();
    spans.sort();
    assert_eq!(spans, vec![(0, 10), (0, 100), (50, 60)]);
}

#[test]
fn aggregate_all_background_keeps_the_group_columns() {
    let table = common::make_integer_table(
        vec![0, 10],
        vec![5, 15],
        vec![("category", common::column_from_strings(&["B", "B"]))],
    );
    let raw = table
        .view()
        .store()
        .column(&ColumnKey::new("category"))
        .unwrap();
    let (_, cat_dtype) = raw.as_categorical().unwrap();
    let filter = BackgroundFilter::ColumnEquals(
        ColumnKey::new("category"),
        Scalar::Categorical {
            code: cat_dtype.encode("B").unwrap(),
            dtype: Arc::clone(cat_dtype),
        },
    );
    let group_by = [ColumnKey::new("category")];
    let (bouts, _) = table.aggregate(10, &group_by, Some(&filter)).unwrap();

    assert!(bouts.is_empty());
    assert_eq!(
        bouts.view().schema().dtype_for(&group_by[0]).unwrap(),
        table.view().schema().dtype_for(&group_by[0]).unwrap()
    );
    bouts.check(&group_by).unwrap();
    bouts
        .resolve(
            &ColumnKey::new("bout_id"),
            PriorityOrder::Higher,
            &group_by,
            false,
        )
        .unwrap();
}

#[test]
fn aggregate_empty_keeps_the_group_columns() {
    let table = common::make_integer_table(
        vec![],
        vec![],
        vec![("group", {
            ColumnBuffer::from_vec(Vec::<i64>::new())
                .into_column(IxDyn(&[0]))
                .unwrap()
        })],
    );
    let group_by = [ColumnKey::new("group")];
    let (bouts, _) = table.aggregate(10, &group_by, None).unwrap();

    assert!(bouts.is_empty());
    assert_eq!(
        bouts.view().schema().dtype_for(&group_by[0]).unwrap(),
        table.view().schema().dtype_for(&group_by[0]).unwrap()
    );
    bouts.check(&group_by).unwrap();
    bouts.sort(&group_by).unwrap();
}

#[test]
fn aggregate_reports_an_absent_group_column_as_absent() {
    let table = common::make_integer_table(vec![0, 10], vec![5, 15], vec![]);
    let err = table
        .aggregate(0, &[ColumnKey::new("actor")], None)
        .unwrap_err();
    common::assert_missing(err, "actor");
}

#[test]
fn aggregate_reports_an_f64_group_column_as_unsuitable() {
    let table = common::make_integer_table(
        vec![0, 10],
        vec![5, 15],
        vec![("actor", {
            let v = vec![1.0f64, 2.0];
            let n = v.len();
            ColumnBuffer::from_vec(v).into_column(IxDyn(&[n])).unwrap()
        })],
    );
    let err = table
        .aggregate(0, &[ColumnKey::new("actor")], None)
        .unwrap_err();

    assert!(matches!(
        err,
        Error::Data(columnar_store::Error::NotDiscrete { key: Some(key), .. })
            if key.as_str() == "actor"
    ));
}

/// Column keys paired with their element types, in schema key order.
fn column_types(table: &IntervalTable<Integer>) -> Vec<(ColumnKey, DType)> {
    let schema = table.view().schema();
    schema
        .keys
        .iter()
        .map(|key| {
            (
                key.clone(),
                schema
                    .dtype_for(key)
                    .expect("the key comes from the schema")
                    .clone(),
            )
        })
        .collect()
}

#[test]
fn aggregate_tags_an_empty_table_like_an_all_background_one() {
    let empty = common::make_integer_table(
        vec![],
        vec![],
        vec![("actor", {
            ColumnBuffer::from_vec(Vec::<i64>::new())
                .into_column(IxDyn(&[0]))
                .unwrap()
        })],
    );
    let all_background = common::make_integer_table(
        vec![0, 10],
        vec![5, 15],
        vec![("actor", {
            let v = vec![0i64, 0];
            let n = v.len();
            ColumnBuffer::from_vec(v).into_column(IxDyn(&[n])).unwrap()
        })],
    );
    let group_by = [ColumnKey::new("actor")];
    let filter = BackgroundFilter::ColumnEquals(ColumnKey::new("actor"), Scalar::I64(0));

    let (_, empty_tagged) = empty.aggregate(0, &group_by, None).unwrap();
    let (_, background_tagged) = all_background
        .aggregate(0, &group_by, Some(&filter))
        .unwrap();

    assert_eq!(
        column_types(&empty_tagged),
        column_types(&background_tagged)
    );
    assert!(
        empty_tagged
            .column_values(&TypedKey::<I64>::new("bout_id"))
            .unwrap()
            .is_empty()
    );
}

#[test]
fn aggregate_negative_max_gap_admits_only_deep_enough_overlap() {
    // The second interval runs past the first, so the count the rule measures
    // is the overlap between them. `max_gap = -k` admits an overlap of k.
    for k in 1..=3i64 {
        for (overlap, expected_bouts) in [(k - 1, 2), (k, 1)] {
            let table = common::make_integer_table(vec![0, 11 - overlap], vec![10, 20], vec![]);
            let (bouts, _) = table.aggregate(-k, &[], None).unwrap();
            assert_eq!(
                bouts.len(),
                expected_bouts,
                "max_gap={} with an overlap of {overlap}",
                -k
            );
        }
    }
}

#[test]
fn aggregate_negative_max_gap_parts_a_contained_interval_from_its_bout() {
    // (5, 6) sits inside (0, 10), its start six timestamps inside the bout's
    // reach, so it joins down to -6 and opens its own bout at -7.
    let table = common::make_integer_table(vec![0, 5], vec![10, 6], vec![]);

    let (joined, _) = table.aggregate(-6, &[], None).unwrap();
    assert_eq!(joined.start(), vec![0]);
    assert_eq!(joined.stop(), vec![10]);

    let (parted, _) = table.aggregate(-7, &[], None).unwrap();
    let mut spans: Vec<(i64, i64)> = parted.start().into_iter().zip(parted.stop()).collect();
    spans.sort();
    assert_eq!(spans, vec![(0, 10), (5, 6)]);
}
