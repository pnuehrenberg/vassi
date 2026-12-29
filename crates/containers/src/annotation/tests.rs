use std::sync::Arc;

use columnar_store::{
    CategoricalDtype, CollectionView, ColumnBuffer, ColumnShape, DType, DataStore, DiscreteDType,
};
use ndarray::IxDyn;
use tabular_intervals::{Integer, IntervalTable};

use crate::annotation::{Labels, categorical_column_from_labels, dense_codes_into};
use crate::element::{HasMetadata, HasMetadataExt};
use crate::prediction::postprocessing::upsert_column;

#[test]
fn upsert_column_y_replaces_existing() {
    let config = Arc::new(
        crate::category_config::CategoryConfig::new(vec!["a".into(), "b".into()], "b").unwrap(),
    );
    let store = DataStore::new(Arc::new(columnar_store::Schema::new()));
    let cat_dtype = Arc::clone(config.dtype());
    let mut buf1 = ColumnBuffer::<u8>::new(&[3], None).unwrap();
    buf1.extend_from_slice(&[0, 1, 0]).unwrap();
    let col = buf1
        .into_categorical_column(IxDyn(&[3]), cat_dtype.clone())
        .expect("valid codes");
    let store = Arc::new(
        upsert_column(
            &store,
            "y",
            col,
            DType::Categorical(cat_dtype.clone()),
            ColumnShape::Scalar,
        )
        .expect("valid y column"),
    );

    let mut buf2 = ColumnBuffer::<u8>::new(&[3], None).unwrap();
    buf2.extend_from_slice(&[1, 0, 1]).unwrap();
    let col = buf2
        .into_categorical_column(IxDyn(&[3]), cat_dtype.clone())
        .expect("valid codes");
    let store = Arc::new(
        upsert_column(
            &store,
            "y",
            col,
            DType::Categorical(cat_dtype),
            ColumnShape::Scalar,
        )
        .expect("valid y column"),
    );

    let view = CollectionView::new(store);
    let y = Labels::from_metadata(&view, &config);
    assert_eq!(y.code(0).unwrap(), 1);
    assert_eq!(y.code(1).unwrap(), 0);
    assert_eq!(y.code(2).unwrap(), 1);
}

#[test]
fn dense_codes_into_writes_directly() {
    let dtype = Arc::new(CategoricalDtype::new(vec!["a".into(), "b".into(), "c".into()]).unwrap());
    let cat_col = categorical_column_from_labels(&dtype, &["a", "b", "c"]);
    let table = IntervalTable::<Integer>::new(vec![0, 2, 5], vec![1, 4, 5])
        .unwrap()
        .with_column("category", cat_col)
        .unwrap();

    let mut buf = ColumnBuffer::<u8>::new(&[6], None).unwrap();
    dense_codes_into(&table, &mut buf).unwrap();
    assert_eq!(buf.remaining(), 0);

    let col = buf
        .into_categorical_column(IxDyn(&[6]), Arc::clone(&dtype))
        .unwrap();
    let view = col.as_u8_view().unwrap();
    assert_eq!(view.as_slice().unwrap(), &[0u8, 0, 1, 1, 1, 2]);
}

#[test]
fn sliced_element_has_range_selector_and_owned_store_matches() {
    use crate::element::make_trajectory;
    use crate::group::Group;

    use std::collections::BTreeMap;

    let config = Arc::new(
        crate::category_config::CategoryConfig::new(vec!["a".into(), "b".into()], "b").unwrap(),
    );
    let mut trajs = BTreeMap::new();
    trajs.insert(crate::Id::I64(1), make_trajectory(0, 9));
    trajs.insert(crate::Id::I64(2), make_trajectory(0, 4));
    let group =
        Group::<crate::element::Individual>::from_trajectories(trajs, DiscreteDType::I64).unwrap();

    let obs = IntervalTable::<Integer>::new(vec![], vec![])
        .unwrap()
        .with_column(
            "category",
            categorical_column_from_labels(config.dtype(), &[]),
        )
        .unwrap()
        .with_column("actor", crate::annotation::i64_column(vec![]))
        .unwrap();
    let ag = group.with_annotations(&obs, config).unwrap();

    let elem = ag.get(&crate::Id::I64(1)).unwrap();
    assert!(
        elem.metadata().selector().as_range().is_some(),
        "element sliced from group should have Range selector"
    );

    let owned = elem.owned_store().unwrap();
    assert_eq!(owned.len(), elem.num_samples());
    assert!(!Arc::ptr_eq(elem.metadata().store(), &owned));
}
