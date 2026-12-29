//! Column-shape validation shared by the operations that read a column per row.

use std::sync::Arc;

use columnar_store::{
    CategoricalColumnBuffer, CategoricalDtype, CollectionView, Column, ColumnBuffer, ColumnKey,
    ColumnShape, ColumnWriter, DType, DataStore, Scalar, Schema,
};
use ndarray::IxDyn;
use tabular_intervals::{
    BackgroundFilter, Bounds, ColumnDefaults, Error, Integer, IntervalTable, PriorityOrder,
};

/// Two intervals in a store whose column `name` has shape (2, 2).
///
/// Name a bound column ("start" or "stop") to give that bound trailing
/// dimensions. Any other name adds a metadata column beside scalar bounds.
///
/// `IntervalTable::with_column` rejects a non-scalar column, so the data is
/// assembled through a store and a view, the route a caller takes when it comes
/// from a file or from another view.
fn store_with_non_scalar_column(name: &str, column: Column) -> DataStore {
    let bounds = [("start", vec![0i64, 10]), ("stop", vec![5i64, 15])];
    let names_a_bound = bounds.iter().any(|(key, _)| *key == name);

    let mut schema = Schema::new();
    for (key, _) in &bounds {
        let shape = if *key == name {
            ColumnShape::Fixed(vec![2])
        } else {
            ColumnShape::Scalar
        };
        schema = schema.column(*key, DType::I64, shape).unwrap();
    }
    if !names_a_bound {
        schema = schema
            .column(name, column.dtype(), ColumnShape::Fixed(vec![2]))
            .unwrap();
    }

    let mut store = DataStore::new(Arc::new(schema));
    for (key, values) in bounds {
        let bound_column = if key == name {
            column.clone()
        } else {
            ColumnBuffer::from_vec(values)
                .into_column(IxDyn(&[2]))
                .unwrap()
        };
        store = store.with_column(key, bound_column).unwrap();
    }
    if !names_a_bound {
        store = store.with_column(name, column).unwrap();
    }
    store
}

fn table_with_non_scalar_column(name: &str, column: Column) -> IntervalTable<Integer> {
    let store = store_with_non_scalar_column(name, column);
    IntervalTable::from_view(CollectionView::new(Arc::new(store))).unwrap()
}

/// A bound column read one value per row reports its shape, in place of
/// indexing past the end of an empty vector.
#[test]
fn from_view_rejects_a_non_scalar_bound_column() {
    for bound in ["start", "stop"] {
        let store = store_with_non_scalar_column(bound, non_scalar_i64_column());
        let err =
            IntervalTable::<Integer>::from_view(CollectionView::new(Arc::new(store))).unwrap_err();
        assert!(
            matches!(
                err,
                Error::ColumnNotScalar { ref column, ref shape }
                    if column == &ColumnKey::new(bound) && shape == &vec![2, 2]
            ),
            "{bound} reported {err}"
        );
    }
}

/// An I64 column of shape (2, 2).
fn non_scalar_i64_column() -> Column {
    ColumnBuffer::from_vec(vec![0i64, 1, 2, 3])
        .into_column(IxDyn(&[2, 2]))
        .unwrap()
}

fn table_with_non_scalar_group() -> IntervalTable<Integer> {
    table_with_non_scalar_column("g", non_scalar_i64_column())
}

/// Every operation validated by this crate reports a non-scalar group column,
/// in place of indexing a value the column cannot supply.
#[test]
fn grouping_operations_reject_a_non_scalar_group_column() {
    let table = table_with_non_scalar_group();
    let group_by = [ColumnKey::new("g")];

    let outcomes: Vec<(&str, Error)> = vec![
        (
            "aggregate",
            table.aggregate(0, &group_by, None).unwrap_err(),
        ),
        ("sort", table.sort(&group_by).unwrap_err()),
        ("merge", table.merge(&group_by, None).unwrap_err()),
        ("check", table.check(&group_by).unwrap_err()),
        ("check_sorted", table.check_sorted(&group_by).unwrap_err()),
        (
            "clip",
            table.clip(Bounds::Uniform(0, 12), &group_by).unwrap_err(),
        ),
        (
            "densify",
            table
                .densify(&group_by, None, &ColumnDefaults::new())
                .unwrap_err(),
        ),
        (
            "resolve",
            table
                .resolve(
                    &ColumnKey::new("start"),
                    PriorityOrder::Higher,
                    &group_by,
                    false,
                )
                .unwrap_err(),
        ),
    ];

    for (op, err) in outcomes {
        assert!(
            matches!(err, Error::ColumnNotScalar { ref column, .. } if column == &group_by[0]),
            "{op} reported {err}"
        );
    }
}

/// A table with too few rows to compare still validates its group columns, as the
/// other grouping operations do, so a call fails the same way whatever the row count.
#[test]
fn a_short_table_still_rejects_a_non_scalar_group_column() {
    let table = table_with_non_scalar_group();
    let group_by = [ColumnKey::new("g")];
    let one_row = table.slice(0..1).expect("a one-row slice");
    let no_rows = table.slice(0..0).expect("an empty slice");

    for (op, err) in [
        ("sort", one_row.sort(&group_by).unwrap_err()),
        ("check_sorted", no_rows.check_sorted(&group_by).unwrap_err()),
    ] {
        assert!(
            matches!(err, Error::ColumnNotScalar { ref column, .. } if column == &group_by[0]),
            "{op} reported {err}"
        );
    }
}

/// CSV has one cell per row and column, so `to_csv` names a column that needs
/// more and writes nothing.
#[test]
fn to_csv_rejects_a_non_scalar_column_before_writing() {
    let table = table_with_non_scalar_group();
    let mut out = Vec::new();
    let err = table.to_csv(&mut out).unwrap_err();
    assert!(
        matches!(err, Error::ColumnNotScalar { ref column, .. } if column == &ColumnKey::new("g")),
        "to_csv reported {err}"
    );
    assert!(out.is_empty());
}

/// The background filter reads its column one value per row, so it reports a
/// column that cannot supply one. Each element type reaches the row through a
/// different branch.
#[test]
fn the_background_filter_rejects_a_non_scalar_column() {
    let categorical_dtype = Arc::new(CategoricalDtype::new(vec!["a".into(), "b".into()]).unwrap());
    let categorical_column = {
        let mut buffer =
            CategoricalColumnBuffer::new(&[2, 2], Arc::clone(&categorical_dtype), None).unwrap();
        for _ in 0..4 {
            buffer.push_value("a").unwrap();
        }
        buffer.into_column(IxDyn(&[2, 2])).unwrap()
    };

    let cases: Vec<(&str, Column, Scalar)> = vec![
        ("i64", non_scalar_i64_column(), Scalar::I64(0)),
        (
            "f64",
            ColumnBuffer::from_vec(vec![0.0f64, 1.0, 2.0, 3.0])
                .into_column(IxDyn(&[2, 2]))
                .unwrap(),
            Scalar::F64(0.0),
        ),
        (
            "categorical",
            categorical_column,
            Scalar::Categorical {
                code: categorical_dtype.encode("a").unwrap(),
                dtype: Arc::clone(&categorical_dtype),
            },
        ),
    ];

    for (element_type, column, background_value) in cases {
        let table = table_with_non_scalar_column("bg", column);
        let filter = BackgroundFilter::ColumnEquals(ColumnKey::new("bg"), background_value);
        let err = table.aggregate(0, &[], Some(&filter)).unwrap_err();

        assert!(
            matches!(err, Error::ColumnNotScalar { ref column, .. } if column == &ColumnKey::new("bg")),
            "{element_type} reported {err}"
        );
    }
}

/// A background column that is absent keeps the error it already had, which
/// names the key rather than its shape.
#[test]
fn the_background_filter_reports_an_absent_column_as_absent() {
    let table = table_with_non_scalar_group();
    let filter = BackgroundFilter::ColumnEquals(ColumnKey::new("nope"), Scalar::I64(0));
    let err = table.aggregate(0, &[], Some(&filter)).unwrap_err();

    let message = err.to_string();
    assert!(message.contains("nope"), "{message}");
    assert!(!matches!(err, Error::ColumnNotScalar { .. }), "{message}");
}
