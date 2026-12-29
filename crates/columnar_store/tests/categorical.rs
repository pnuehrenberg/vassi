use columnar_store::*;
use ndarray::IxDyn;
use std::sync::Arc;

/// Helper: build a 1D f64 Column from a slice.
fn col_f64(data: &[f64]) -> Column {
    let mut buf = ColumnBuffer::<f64>::new(&[data.len()], None).unwrap();
    buf.extend_from_slice(data).unwrap();
    buf.into_column(IxDyn(&[data.len()])).unwrap()
}

/// Helper: build a 1D categorical Column from dtype and string labels.
fn col_cat(dtype: &Arc<CategoricalDtype>, labels: &[&str]) -> Column {
    let mut buf = CategoricalColumnBuffer::new(&[labels.len()], Arc::clone(dtype), None).unwrap();
    for &label in labels {
        buf.push_value(label).unwrap();
    }
    buf.into_column(IxDyn(&[labels.len()])).unwrap()
}

#[test]
fn categorical_column_roundtrip() {
    let cat_dtype = Arc::new(
        CategoricalDtype::new(vec!["left".into(), "right".into(), "center".into()]).unwrap(),
    );

    let schema = Schema::new()
        .column("timestamp", DType::F64, ColumnShape::Scalar)
        .unwrap()
        .column("x", DType::F64, ColumnShape::Scalar)
        .unwrap()
        .column(
            "side",
            DType::Categorical(Arc::clone(&cat_dtype)),
            ColumnShape::Scalar,
        )
        .unwrap();

    let store = Arc::new(
        DataStore::new(Arc::new(schema))
            .with_column("timestamp", col_f64(&[0.0, 1.0, 2.0, 3.0]))
            .unwrap()
            .with_column("x", col_f64(&[10.0, 20.0, 30.0, 40.0]))
            .unwrap()
            .with_column(
                "side",
                col_cat(&cat_dtype, &["left", "right", "left", "center"]),
            )
            .unwrap(),
    );

    let view = CollectionView::new(store);

    // Access f64 column
    let x: ColumnSlice<'_, F64> = view.column(&TypedKey::<F64>::new("x")).unwrap();
    assert_eq!(x.get(0), Some(&10.0));

    // Access categorical column
    let side: ColumnSlice<'_, CategoricalDtype> = view
        .column(&TypedKey::<CategoricalDtype>::new("side"))
        .unwrap();
    assert_eq!(side.get(0), Some("left"));
    assert_eq!(side.get(1), Some("right"));
    assert_eq!(side.code(0), Some(0));
    assert_eq!(side.code(1), Some(1));
    assert_eq!(side.dtype().categories(), &["left", "right", "center"]);
}

#[test]
fn categorical_column_slicing() {
    let cat_dtype = Arc::new(CategoricalDtype::new(vec!["a".into(), "b".into()]).unwrap());

    let schema = Schema::new()
        .column("ts", DType::F64, ColumnShape::Scalar)
        .unwrap()
        .column(
            "cat",
            DType::Categorical(Arc::clone(&cat_dtype)),
            ColumnShape::Scalar,
        )
        .unwrap();

    let store = Arc::new(
        DataStore::new(Arc::new(schema))
            .with_column("ts", col_f64(&[0.0, 1.0, 2.0, 3.0]))
            .unwrap()
            .with_column("cat", col_cat(&cat_dtype, &["a", "b", "a", "b"]))
            .unwrap(),
    );

    let view = CollectionView::new(store);
    let sliced = view.slice(1..3).unwrap();

    let cat: ColumnSlice<'_, CategoricalDtype> = sliced
        .column(&TypedKey::<CategoricalDtype>::new("cat"))
        .unwrap();
    assert_eq!(cat.len(), 2);
    assert_eq!(cat.get(0), Some("b"));
    assert_eq!(cat.get(1), Some("a"));
}

#[test]
fn new_creates_mapping() {
    let cat = CategoricalDtype::new(vec!["a".into(), "b".into(), "c".into()]).unwrap();
    assert_eq!(cat.len(), 3);
    assert_eq!(cat.categories(), &["a", "b", "c"]);
    assert_eq!(cat.encode("a").unwrap(), 0);
    assert_eq!(cat.encode("b").unwrap(), 1);
    assert_eq!(cat.encode("c").unwrap(), 2);
    assert_eq!(cat.decode(0).unwrap(), "a");
    assert_eq!(cat.decode(1).unwrap(), "b");
    assert_eq!(cat.decode(2).unwrap(), "c");
    assert!(matches!(
        cat.decode(3).unwrap_err(),
        Error::InvalidCategoricalCode {
            key: None,
            code: 3,
            categories: 3
        }
    ));
    assert!(matches!(
        cat.encode("z").unwrap_err(),
        Error::UnknownCategory(s) if s == "z"
    ));
}

#[test]
fn new_rejects_duplicates() {
    let result = CategoricalDtype::new(vec!["a".into(), "b".into(), "a".into()]);
    assert!(result.is_err());
}

#[test]
fn new_rejects_too_many() {
    let cats: Vec<String> = (0..257).map(|i| format!("cat_{i}")).collect();
    let result = CategoricalDtype::new(cats);
    assert!(result.is_err());
}

#[test]
fn new_empty_is_ok() {
    let cat = CategoricalDtype::new(vec![]).unwrap();
    assert_eq!(cat.len(), 0);
}

#[test]
fn discover_extracts_sorted_unique() {
    let cat =
        CategoricalDtype::discover(&["banana", "apple", "banana", "cherry", "apple"]).unwrap();
    assert_eq!(cat.categories(), &["apple", "banana", "cherry"]);
    assert_eq!(cat.encode("apple").unwrap(), 0);
    assert_eq!(cat.encode("banana").unwrap(), 1);
    assert_eq!(cat.encode("cherry").unwrap(), 2);
}

#[test]
fn equality_same_categories() {
    let a = CategoricalDtype::new(vec!["x".into(), "y".into()]).unwrap();
    let b = CategoricalDtype::new(vec!["x".into(), "y".into()]).unwrap();
    assert_eq!(a, b);
}

#[test]
fn inequality_different_categories() {
    let a = CategoricalDtype::new(vec!["x".into(), "y".into()]).unwrap();
    let b = CategoricalDtype::new(vec!["x".into(), "z".into()]).unwrap();
    assert_ne!(a, b);
}

#[test]
fn inequality_different_order() {
    let a = CategoricalDtype::new(vec!["x".into(), "y".into()]).unwrap();
    let b = CategoricalDtype::new(vec!["y".into(), "x".into()]).unwrap();
    assert_ne!(a, b);
}

#[test]
fn clone_and_debug() {
    let cat = CategoricalDtype::new(vec!["a".into()]).unwrap();
    let cat2 = cat.clone();
    assert_eq!(cat, cat2);
    let _ = format!("{cat:?}");
}

#[test]
fn max_256_categories_ok() {
    let cats: Vec<String> = (0..256).map(|i| format!("cat_{i}")).collect();
    let cat = CategoricalDtype::new(cats).unwrap();
    assert_eq!(cat.len(), 256);
}
