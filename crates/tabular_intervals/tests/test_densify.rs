mod common;

use std::sync::Arc;

use columnar_store::{
    CategoricalColumnBuffer, CategoricalDtype, ColumnBuffer, ColumnKey, ColumnWriter, Scalar,
};
use common::make_integer_table;
use ndarray::IxDyn;
use tabular_intervals::{Bounds, ColumnDefaults, Integer, IntervalTable};

// === Basic densify (no groups, no within) ===

#[test]
fn densify_basic_gap_fill() {
    // [0,5], [10,15] -> gap [6,9] filled
    let table = IntervalTable::<Integer>::new(vec![0, 10], vec![5, 15]).unwrap();
    let result = table.densify(&[], None, &ColumnDefaults::new()).unwrap();
    assert_eq!(result.len(), 3);
    assert_eq!(result.start(), vec![0, 6, 10]);
    assert_eq!(result.stop(), vec![5, 9, 15]);
}

#[test]
fn densify_no_gaps() {
    // [0,5], [6,10] -> adjacent, no gaps
    let table = IntervalTable::<Integer>::new(vec![0, 6], vec![5, 10]).unwrap();
    let result = table.densify(&[], None, &ColumnDefaults::new()).unwrap();
    assert_eq!(result.len(), 2);
    assert_eq!(result.start(), vec![0, 6]);
    assert_eq!(result.stop(), vec![5, 10]);
}

#[test]
fn densify_empty_no_within() {
    let table = IntervalTable::<Integer>::new(vec![], vec![]).unwrap();
    let result = table.densify(&[], None, &ColumnDefaults::new()).unwrap();
    assert!(result.is_empty());
}

#[test]
fn densify_single_interval() {
    let table = IntervalTable::<Integer>::new(vec![5], vec![10]).unwrap();
    let result = table.densify(&[], None, &ColumnDefaults::new()).unwrap();
    assert_eq!(result.len(), 1);
    assert_eq!(result.start(), vec![5]);
    assert_eq!(result.stop(), vec![10]);
}

#[test]
fn densify_unsorted_input() {
    // [10,15], [0,5] -> sorts first, then fills gap [6,9]
    let table = IntervalTable::<Integer>::new(vec![10, 0], vec![15, 5]).unwrap();
    let result = table.densify(&[], None, &ColumnDefaults::new()).unwrap();
    assert_eq!(result.start(), vec![0, 6, 10]);
    assert_eq!(result.stop(), vec![5, 9, 15]);
}

// === Grouped densify ===

#[test]
fn densify_grouped() {
    // Group a: [0,5], [10,15] -> gap [6,9]
    // Group b: [100,105] -> no gap
    let table = make_integer_table(
        vec![0, 100, 10],
        vec![5, 105, 15],
        vec![("group", common::column_from_strings(&["a", "b", "a"]))],
    );
    let result = table
        .densify(&[ColumnKey::new("group")], None, &ColumnDefaults::new())
        .unwrap();

    assert_eq!(result.len(), 4);
    let starts = result.start();
    let stops = result.stop();
    let groups = common::read_cat_column(&result, "group");

    // Sorted by [group, start]: a(0,5), a(6,9), a(10,15), b(100,105)
    assert_eq!(starts, vec![0, 6, 10, 100]);
    assert_eq!(stops, vec![5, 9, 15, 105]);
    assert_eq!(groups, vec!["a", "a", "a", "b"]);
}

#[test]
fn densify_overlapping_input() {
    let table = IntervalTable::<Integer>::new(vec![0, 5], vec![10, 15]).unwrap();
    let result = table.densify(&[], None, &ColumnDefaults::new());
    assert!(result.is_err());
}

// === Defaults ===

#[test]
fn densify_defaults_scalar() {
    // [0,5], [10,15] with cat="A" -> gap [6,9] with cat="gap"
    // Build dtype with both data labels AND the default label
    let cat_dtype = Arc::new(CategoricalDtype::new(vec!["A".into(), "gap".into()]).unwrap());
    let mut buf = CategoricalColumnBuffer::new(&[2], Arc::clone(&cat_dtype), None).unwrap();
    buf.push_value("A").unwrap();
    buf.push_value("A").unwrap();
    let col = buf.into_column(IxDyn(&[2])).unwrap();

    let table = make_integer_table(vec![0, 10], vec![5, 15], vec![("cat", col)]);
    let defaults = ColumnDefaults::new().with_default(
        "cat",
        Scalar::Categorical {
            code: cat_dtype.encode("gap").unwrap(),
            dtype: Arc::clone(&cat_dtype),
        },
    );
    let result = table.densify(&[], None, &defaults).unwrap();

    assert_eq!(result.len(), 3);
    assert_eq!(
        common::read_cat_column(&result, "cat"),
        vec!["A", "gap", "A"]
    );
}

#[test]
fn densify_defaults_multiple_columns() {
    let cat_dtype = Arc::new(CategoricalDtype::new(vec!["A".into(), "gap".into()]).unwrap());
    let mut buf = CategoricalColumnBuffer::new(&[2], Arc::clone(&cat_dtype), None).unwrap();
    buf.push_value("A").unwrap();
    buf.push_value("A").unwrap();
    let col = buf.into_column(IxDyn(&[2])).unwrap();

    let table = make_integer_table(
        vec![0, 10],
        vec![5, 15],
        vec![
            ("cat", col),
            ("val", {
                let v = vec![1i64, 2];
                let n = v.len();
                ColumnBuffer::from_vec(v).into_column(IxDyn(&[n])).unwrap()
            }),
        ],
    );
    let defaults = ColumnDefaults::new()
        .with_default(
            "cat",
            Scalar::Categorical {
                code: cat_dtype.encode("gap").unwrap(),
                dtype: Arc::clone(&cat_dtype),
            },
        )
        .with_default("val", Scalar::I64(0));
    let result = table.densify(&[], None, &defaults).unwrap();

    assert_eq!(result.len(), 3);
    let vals: Vec<i64> = result
        .column_values(&columnar_store::TypedKey::<columnar_store::I64>::new("val"))
        .unwrap();
    // Sorted by start: [0,5] val=1, [6,9] val=0, [10,15] val=2
    assert_eq!(vals, vec![1, 0, 2]);
}

#[test]
fn densify_defaults_missing_error() {
    let table = make_integer_table(
        vec![0, 10],
        vec![5, 15],
        vec![("cat", common::column_from_strings(&["A", "A"]))],
    );
    // No default for "cat"
    let result = table.densify(&[], None, &ColumnDefaults::new());
    assert!(result.is_err());
}

#[test]
fn densify_defaults_type_mismatch_error() {
    let table = make_integer_table(
        vec![0, 10],
        vec![5, 15],
        vec![("cat", common::column_from_strings(&["A", "A"]))],
    );
    // Wrong type: I64 instead of Categorical
    let defaults = ColumnDefaults::new().with_default("cat", Scalar::I64(42));
    let result = table.densify(&[], None, &defaults);
    assert!(result.is_err());
}

#[test]
fn densify_defaults_grouped() {
    let cat_dtype = Arc::new(CategoricalDtype::new(vec!["A".into(), "BG".into()]).unwrap());
    let mut buf = CategoricalColumnBuffer::new(&[2], Arc::clone(&cat_dtype), None).unwrap();
    buf.push_value("A").unwrap();
    buf.push_value("A").unwrap();
    let col = buf.into_column(IxDyn(&[2])).unwrap();

    let table = make_integer_table(
        vec![0, 10],
        vec![5, 15],
        vec![
            ("user", {
                let v = vec![1i64, 1];
                let n = v.len();
                ColumnBuffer::from_vec(v).into_column(IxDyn(&[n])).unwrap()
            }),
            ("cat", col),
        ],
    );
    let defaults = ColumnDefaults::new().with_default(
        "cat",
        Scalar::Categorical {
            code: cat_dtype.encode("BG").unwrap(),
            dtype: Arc::clone(&cat_dtype),
        },
    );
    let result = table
        .densify(&[ColumnKey::new("user")], None, &defaults)
        .unwrap();

    assert_eq!(result.len(), 3);
    assert_eq!(
        common::read_cat_column(&result, "cat"),
        vec!["A", "BG", "A"]
    );
}

// === Uniform within bounds ===

#[test]
fn densify_uniform_clip_and_pad() {
    // [0,5], [10,15], [100,105]. within=(-5, 20).
    // After clip: [0,5], [10,15]. Gaps: [6,9]. Padding: [-5,-1], [16,20].
    let table = IntervalTable::<Integer>::new(vec![0, 10, 100], vec![5, 15, 105]).unwrap();
    let result = table
        .densify(&[], Some(Bounds::Uniform(-5, 20)), &ColumnDefaults::new())
        .unwrap();

    assert_eq!(result.start(), vec![-5, 0, 6, 10, 16]);
    assert_eq!(result.stop(), vec![-1, 5, 9, 15, 20]);
}

#[test]
fn densify_uniform_no_padding_needed() {
    // [0,10], within=(0,10) -> no padding
    let table = IntervalTable::<Integer>::new(vec![0], vec![10]).unwrap();
    let result = table
        .densify(&[], Some(Bounds::Uniform(0, 10)), &ColumnDefaults::new())
        .unwrap();
    assert_eq!(result.len(), 1);
    assert_eq!(result.start(), vec![0]);
    assert_eq!(result.stop(), vec![10]);
}

#[test]
fn densify_uniform_boundary_padding() {
    // [5,10], within=(0, 15) -> pad [0,4] and [11,15]
    let table = IntervalTable::<Integer>::new(vec![5], vec![10]).unwrap();
    let result = table
        .densify(&[], Some(Bounds::Uniform(0, 15)), &ColumnDefaults::new())
        .unwrap();
    assert_eq!(result.start(), vec![0, 5, 11]);
    assert_eq!(result.stop(), vec![4, 10, 15]);
}

#[test]
fn densify_uniform_grouped() {
    // a: [0,5],[10,15]; b: [100,105]. within=(-5, 200).
    let table = make_integer_table(
        vec![0, 100, 10],
        vec![5, 105, 15],
        vec![("group", common::column_from_strings(&["a", "b", "a"]))],
    );
    let defaults = ColumnDefaults::new();
    let result = table
        .densify(
            &[ColumnKey::new("group")],
            Some(Bounds::Uniform(-5, 200)),
            &defaults,
        )
        .unwrap();

    let starts = result.start();
    let stops = result.stop();
    let groups = common::read_cat_column(&result, "group");

    // a: [-5,-1],[0,5],[6,9],[10,15],[16,200] = 5 rows
    // b: [-5,99],[100,105],[106,200] = 3 rows
    assert_eq!(result.len(), 8);
    // Verify a's intervals
    let a_starts: Vec<i64> = starts
        .iter()
        .zip(&groups)
        .filter(|(_, g)| *g == "a")
        .map(|(s, _)| *s)
        .collect();
    let a_stops: Vec<i64> = stops
        .iter()
        .zip(&groups)
        .filter(|(_, g)| *g == "a")
        .map(|(s, _)| *s)
        .collect();
    assert_eq!(a_starts, vec![-5, 0, 6, 10, 16]);
    assert_eq!(a_stops, vec![-1, 5, 9, 15, 200]);
    // Verify b's intervals
    let b_starts: Vec<i64> = starts
        .iter()
        .zip(&groups)
        .filter(|(_, g)| *g == "b")
        .map(|(s, _)| *s)
        .collect();
    assert_eq!(b_starts, vec![-5, 100, 106]);
}

#[test]
fn densify_empty_uniform_no_group() {
    // Empty + Uniform(0, 10) + no group -> single full-bounds interval
    let table = IntervalTable::<Integer>::new(vec![], vec![]).unwrap();
    let result = table
        .densify(&[], Some(Bounds::Uniform(0, 10)), &ColumnDefaults::new())
        .unwrap();
    assert_eq!(result.len(), 1);
    assert_eq!(result.start(), vec![0]);
    assert_eq!(result.stop(), vec![10]);
}

#[test]
fn densify_empty_uniform_with_group() {
    // Empty + Uniform + group_by -> can't infer groups -> empty
    // Build an empty categorical column
    let cat_dtype = Arc::new(CategoricalDtype::new(vec!["dummy".into()]).unwrap());
    let buf = CategoricalColumnBuffer::new(&[0], Arc::clone(&cat_dtype), None).unwrap();
    let col = buf.into_column(IxDyn(&[0])).unwrap();

    let table = IntervalTable::<Integer>::new(vec![], vec![])
        .unwrap()
        .with_column("g", col)
        .unwrap();
    let result = table
        .densify(
            &[ColumnKey::new("g")],
            Some(Bounds::Uniform(0, 10)),
            &ColumnDefaults::new(),
        )
        .unwrap();
    assert!(result.is_empty());
}

#[test]
fn densify_uniform_no_gaps_with_padding() {
    // [0,5],[6,10], within=(-2, 12) -> no gaps, padding [-2,-1] and [11,12]
    let table = IntervalTable::<Integer>::new(vec![0, 6], vec![5, 10]).unwrap();
    let result = table
        .densify(&[], Some(Bounds::Uniform(-2, 12)), &ColumnDefaults::new())
        .unwrap();
    assert_eq!(result.start(), vec![-2, 0, 6, 11]);
    assert_eq!(result.stop(), vec![-1, 5, 10, 12]);
}

#[test]
fn densify_defaults_within() {
    // [0,5],[10,15] cat="A", within=(-5,20), default cat="E"
    let cat_dtype = Arc::new(CategoricalDtype::new(vec!["A".into(), "E".into()]).unwrap());
    let mut buf = CategoricalColumnBuffer::new(&[2], Arc::clone(&cat_dtype), None).unwrap();
    buf.push_value("A").unwrap();
    buf.push_value("A").unwrap();
    let col = buf.into_column(IxDyn(&[2])).unwrap();

    let table = make_integer_table(vec![0, 10], vec![5, 15], vec![("cat", col)]);
    let defaults = ColumnDefaults::new().with_default(
        "cat",
        Scalar::Categorical {
            code: cat_dtype.encode("E").unwrap(),
            dtype: Arc::clone(&cat_dtype),
        },
    );
    let result = table
        .densify(&[], Some(Bounds::Uniform(-5, 20)), &defaults)
        .unwrap();

    let cats = common::read_cat_column(&result, "cat");
    // [-5,-1]E, [0,5]A, [6,9]E, [10,15]A, [16,20]E
    assert_eq!(cats, vec!["E", "A", "E", "A", "E"]);
}

// === PerGroup within bounds ===

#[test]
fn densify_per_group_basic() {
    // a: [5,10], within a=[0,15], within b=[0,20]
    // a: pad [0,4] and [11,15]. b: full pad [0,20].
    // Both tables share a dtype with ["a","b"] so codes are compatible after concatenation.
    let g_dtype = Arc::new(CategoricalDtype::new(vec!["a".into(), "b".into()]).unwrap());
    let mut buf1 = CategoricalColumnBuffer::new(&[1], Arc::clone(&g_dtype), None).unwrap();
    buf1.push_value("a").unwrap();
    let col1 = buf1.into_column(IxDyn(&[1])).unwrap();
    let table = make_integer_table(vec![5], vec![10], vec![("g", col1)]);

    let mut buf2 = CategoricalColumnBuffer::new(&[2], Arc::clone(&g_dtype), None).unwrap();
    buf2.push_value("a").unwrap();
    buf2.push_value("b").unwrap();
    let col2 = buf2.into_column(IxDyn(&[2])).unwrap();
    let bounds = make_integer_table(vec![0, 0], vec![15, 20], vec![("g", col2)]);
    let result = table
        .densify(
            &[ColumnKey::new("g")],
            Some(Bounds::PerGroup(bounds)),
            &ColumnDefaults::new(),
        )
        .unwrap();

    let starts = result.start();
    let stops = result.stop();
    let groups = common::read_cat_column(&result, "g");

    // a: [0,4],[5,10],[11,15] = 3 rows. b: [0,20] = 1 row.
    assert_eq!(result.len(), 4);
    let a_starts: Vec<i64> = starts
        .iter()
        .zip(&groups)
        .filter(|(_, g)| *g == "a")
        .map(|(s, _)| *s)
        .collect();
    let a_stops: Vec<i64> = stops
        .iter()
        .zip(&groups)
        .filter(|(_, g)| *g == "a")
        .map(|(s, _)| *s)
        .collect();
    assert_eq!(a_starts, vec![0, 5, 11]);
    assert_eq!(a_stops, vec![4, 10, 15]);

    let b_starts: Vec<i64> = starts
        .iter()
        .zip(&groups)
        .filter(|(_, g)| *g == "b")
        .map(|(s, _)| *s)
        .collect();
    assert_eq!(b_starts, vec![0]);
    assert_eq!(
        stops
            .iter()
            .zip(&groups)
            .filter(|(_, g)| *g == "b")
            .map(|(s, _)| *s)
            .collect::<Vec<_>>(),
        vec![20]
    );
}

#[test]
fn densify_per_group_missing_group_in_bounds() {
    // Input has groups a, b. Bounds only for a. Group b dropped by clip (inner join).
    // Shared dtype so categorical codes are compatible.
    let g_dtype = Arc::new(CategoricalDtype::new(vec!["a".into(), "b".into()]).unwrap());
    let mut buf1 = CategoricalColumnBuffer::new(&[2], Arc::clone(&g_dtype), None).unwrap();
    buf1.push_value("a").unwrap();
    buf1.push_value("b").unwrap();
    let col1 = buf1.into_column(IxDyn(&[2])).unwrap();
    let table = make_integer_table(vec![0, 0], vec![10, 10], vec![("g", col1)]);

    let mut buf2 = CategoricalColumnBuffer::new(&[1], Arc::clone(&g_dtype), None).unwrap();
    buf2.push_value("a").unwrap();
    let col2 = buf2.into_column(IxDyn(&[1])).unwrap();
    let bounds = make_integer_table(vec![0], vec![15], vec![("g", col2)]);
    let result = table
        .densify(
            &[ColumnKey::new("g")],
            Some(Bounds::PerGroup(bounds)),
            &ColumnDefaults::new(),
        )
        .unwrap();

    // Only group a: [0,10],[11,15]
    let groups = common::read_cat_column(&result, "g");
    assert!(groups.iter().all(|g| g == "a"));
    assert_eq!(result.start(), vec![0, 11]);
    assert_eq!(result.stop(), vec![10, 15]);
}

#[test]
fn densify_per_group_extra_group_in_bounds() {
    // Input has group a. Bounds have a and b. Group b gets full padding.
    // Shared dtype so codes are compatible after concatenation.
    let g_dtype = Arc::new(CategoricalDtype::new(vec!["a".into(), "b".into()]).unwrap());
    let mut buf1 = CategoricalColumnBuffer::new(&[1], Arc::clone(&g_dtype), None).unwrap();
    buf1.push_value("a").unwrap();
    let col1 = buf1.into_column(IxDyn(&[1])).unwrap();
    let table = make_integer_table(vec![2], vec![3], vec![("g", col1)]);

    let mut buf2 = CategoricalColumnBuffer::new(&[2], Arc::clone(&g_dtype), None).unwrap();
    buf2.push_value("a").unwrap();
    buf2.push_value("b").unwrap();
    let col2 = buf2.into_column(IxDyn(&[2])).unwrap();
    let bounds = make_integer_table(vec![0, 10], vec![5, 15], vec![("g", col2)]);
    let result = table
        .densify(
            &[ColumnKey::new("g")],
            Some(Bounds::PerGroup(bounds)),
            &ColumnDefaults::new(),
        )
        .unwrap();

    let starts = result.start();
    let stops = result.stop();
    let groups = common::read_cat_column(&result, "g");

    // a: [0,1],[2,3],[4,5]. b: [10,15].
    assert_eq!(result.len(), 4);
    let a_starts: Vec<i64> = starts
        .iter()
        .zip(&groups)
        .filter(|(_, g)| *g == "a")
        .map(|(s, _)| *s)
        .collect();
    assert_eq!(a_starts, vec![0, 2, 4]);
    let a_stops: Vec<i64> = stops
        .iter()
        .zip(&groups)
        .filter(|(_, g)| *g == "a")
        .map(|(s, _)| *s)
        .collect();
    assert_eq!(a_stops, vec![1, 3, 5]);
    let b_starts: Vec<i64> = starts
        .iter()
        .zip(&groups)
        .filter(|(_, g)| *g == "b")
        .map(|(s, _)| *s)
        .collect();
    assert_eq!(b_starts, vec![10]);
    let b_stops: Vec<i64> = stops
        .iter()
        .zip(&groups)
        .filter(|(_, g)| *g == "b")
        .map(|(s, _)| *s)
        .collect();
    assert_eq!(b_stops, vec![15]);
}

#[test]
fn densify_empty_per_group_within() {
    // Empty input + PerGroup bounds -> full padding per group
    // Shared dtype so codes are compatible after concatenation.
    let g_dtype = Arc::new(CategoricalDtype::new(vec!["a".into(), "b".into()]).unwrap());
    let buf = CategoricalColumnBuffer::new(&[0], Arc::clone(&g_dtype), None).unwrap();
    let col = buf.into_column(IxDyn(&[0])).unwrap();

    let table = IntervalTable::<Integer>::new(vec![], vec![])
        .unwrap()
        .with_column("g", col)
        .unwrap();

    let mut buf2 = CategoricalColumnBuffer::new(&[2], Arc::clone(&g_dtype), None).unwrap();
    buf2.push_value("a").unwrap();
    buf2.push_value("b").unwrap();
    let col2 = buf2.into_column(IxDyn(&[2])).unwrap();
    let bounds = make_integer_table(vec![0, 10], vec![5, 15], vec![("g", col2)]);
    let result = table
        .densify(
            &[ColumnKey::new("g")],
            Some(Bounds::PerGroup(bounds)),
            &ColumnDefaults::new(),
        )
        .unwrap();

    assert_eq!(result.len(), 2);
    let starts = result.start();
    let stops = result.stop();
    let groups = common::read_cat_column(&result, "g");
    assert_eq!(starts, vec![0, 10]);
    assert_eq!(stops, vec![5, 15]);
    assert_eq!(groups, vec!["a", "b"]);
}

#[test]
fn densify_per_group_duplicate_keys() {
    let table = make_integer_table(
        vec![0],
        vec![1],
        vec![("g", common::column_from_strings(&["a"]))],
    );
    let bounds = make_integer_table(
        vec![0, 0],
        vec![10, 20],
        vec![("g", common::column_from_strings(&["a", "a"]))],
    );
    // Duplicate keys in bounds -> error (from clip)
    let result = table.densify(
        &[ColumnKey::new("g")],
        Some(Bounds::PerGroup(bounds)),
        &ColumnDefaults::new(),
    );
    assert!(result.is_err());
}

// === Multi-group keys ===

#[test]
fn densify_multi_group_key() {
    let table = make_integer_table(
        vec![10, 10],
        vec![20, 20],
        vec![
            ("g1", common::column_from_strings(&["x", "y"])),
            ("g2", {
                let v = vec![1i64, 1];
                let n = v.len();
                ColumnBuffer::from_vec(v).into_column(IxDyn(&[n])).unwrap()
            }),
        ],
    );
    let bounds = make_integer_table(
        vec![0, 5],
        vec![30, 25],
        vec![
            ("g1", common::column_from_strings(&["x", "y"])),
            ("g2", {
                let v = vec![1i64, 1];
                let n = v.len();
                ColumnBuffer::from_vec(v).into_column(IxDyn(&[n])).unwrap()
            }),
        ],
    );
    let result = table
        .densify(
            &[ColumnKey::new("g1"), ColumnKey::new("g2")],
            Some(Bounds::PerGroup(bounds)),
            &ColumnDefaults::new(),
        )
        .unwrap();

    let starts = result.start();
    let stops = result.stop();
    let g1 = common::read_cat_column(&result, "g1");

    // x,1: [0,9],[10,20],[21,30] = 3 rows
    // y,1: [5,9],[10,20],[21,25] = 3 rows
    assert_eq!(result.len(), 6);
    let x_starts: Vec<i64> = starts
        .iter()
        .zip(&g1)
        .filter(|(_, g)| *g == "x")
        .map(|(s, _)| *s)
        .collect();
    let x_stops: Vec<i64> = stops
        .iter()
        .zip(&g1)
        .filter(|(_, g)| *g == "x")
        .map(|(s, _)| *s)
        .collect();
    assert_eq!(x_starts, vec![0, 10, 21]);
    assert_eq!(x_stops, vec![9, 20, 30]);
    let y_starts: Vec<i64> = starts
        .iter()
        .zip(&g1)
        .filter(|(_, g)| *g == "y")
        .map(|(s, _)| *s)
        .collect();
    let y_stops: Vec<i64> = stops
        .iter()
        .zip(&g1)
        .filter(|(_, g)| *g == "y")
        .map(|(s, _)| *s)
        .collect();
    assert_eq!(y_starts, vec![5, 10, 21]);
    assert_eq!(y_stops, vec![9, 20, 25]);
}

// === Edge cases ===

#[test]
fn densify_within_clips_to_narrower() {
    // [0,20], within=(5, 15) -> clipped to [5,15], no gaps, no padding
    let table = IntervalTable::<Integer>::new(vec![0], vec![20]).unwrap();
    let result = table
        .densify(&[], Some(Bounds::Uniform(5, 15)), &ColumnDefaults::new())
        .unwrap();
    assert_eq!(result.len(), 1);
    assert_eq!(result.start(), vec![5]);
    assert_eq!(result.stop(), vec![15]);
}

#[test]
fn densify_per_group_within_grouped_df() {
    // a: [0,5],[10,15], within a=[0,15]; b: [100,105], within b=[90,110]
    let table = make_integer_table(
        vec![0, 100, 10],
        vec![5, 105, 15],
        vec![("group", common::column_from_strings(&["a", "b", "a"]))],
    );
    let bounds = make_integer_table(
        vec![0, 90],
        vec![15, 110],
        vec![("group", common::column_from_strings(&["a", "b"]))],
    );
    let result = table
        .densify(
            &[ColumnKey::new("group")],
            Some(Bounds::PerGroup(bounds)),
            &ColumnDefaults::new(),
        )
        .unwrap();

    let starts = result.start();
    let stops = result.stop();
    let groups = common::read_cat_column(&result, "group");

    // a: [0,5],[6,9],[10,15] = 3 rows
    let a_starts: Vec<i64> = starts
        .iter()
        .zip(&groups)
        .filter(|(_, g)| *g == "a")
        .map(|(s, _)| *s)
        .collect();
    let a_stops: Vec<i64> = stops
        .iter()
        .zip(&groups)
        .filter(|(_, g)| *g == "a")
        .map(|(s, _)| *s)
        .collect();
    assert_eq!(a_starts, vec![0, 6, 10]);
    assert_eq!(a_stops, vec![5, 9, 15]);

    // b: [90,99],[100,105],[106,110] = 3 rows
    let b_starts: Vec<i64> = starts
        .iter()
        .zip(&groups)
        .filter(|(_, g)| *g == "b")
        .map(|(s, _)| *s)
        .collect();
    let b_stops: Vec<i64> = stops
        .iter()
        .zip(&groups)
        .filter(|(_, g)| *g == "b")
        .map(|(s, _)| *s)
        .collect();
    assert_eq!(b_starts, vec![90, 100, 106]);
    assert_eq!(b_stops, vec![99, 105, 110]);
}
