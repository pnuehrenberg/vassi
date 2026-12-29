mod common;

use columnar_store::{
    CategoricalDtype, Column, ColumnElement, ColumnKey, ColumnShape, DType, DiscreteDType,
    DiscreteScalar, Error, F64, I64, Scalar, Selector, TypedKey,
};
use std::sync::Arc;

// --- ColumnKey tests ---

#[test]
fn column_key_from_str() {
    let key = ColumnKey::new("timestamp");
    assert_eq!(key.as_str(), "timestamp");
}

#[test]
fn column_key_from_string() {
    let key: ColumnKey = String::from("x").into();
    assert_eq!(key.as_str(), "x");
}

#[test]
fn column_key_from_str_ref() {
    let key: ColumnKey = "y".into();
    assert_eq!(key.as_str(), "y");
}

#[test]
fn column_key_equality_and_hash() {
    use std::collections::HashSet;
    let a = ColumnKey::new("a");
    let b = ColumnKey::new("a");
    let c = ColumnKey::new("b");
    assert_eq!(a, b);
    assert_ne!(a, c);
    let mut set = HashSet::new();
    set.insert(a.clone());
    assert!(set.contains(&b));
    assert!(!set.contains(&c));
}

#[test]
fn column_key_display() {
    let key = ColumnKey::new("foo");
    assert_eq!(format!("{key}"), "foo");
}

#[test]
fn column_key_ordering() {
    let a = ColumnKey::new("a");
    let b = ColumnKey::new("b");
    assert!(a < b);
}

// --- ColumnShape tests ---

#[test]
fn column_shape_scalar() {
    let shape = ColumnShape::Scalar;
    assert!(shape.is_scalar());
    assert!(shape.trailing_dims().is_empty());
    assert_eq!(shape.full_shape(5), vec![5]);
}

#[test]
fn column_shape_fixed() {
    let shape = ColumnShape::Fixed(vec![17, 2]);
    assert!(!shape.is_scalar());
    assert_eq!(shape.trailing_dims(), &[17, 2]);
    assert_eq!(shape.full_shape(100), vec![100, 17, 2]);
}

// --- DiscreteDType tests ---

#[test]
fn discrete_dtype_from_dtype_i64() {
    let ddt = DiscreteDType::try_from(&DType::I64).unwrap();
    assert!(matches!(ddt, DiscreteDType::I64));
}

#[test]
fn discrete_dtype_from_dtype_categorical() {
    let cat = Arc::new(CategoricalDtype::new(vec!["a".into()]).unwrap());
    let ddt = DiscreteDType::try_from(&DType::Categorical(cat.clone())).unwrap();
    match ddt {
        DiscreteDType::Categorical(d) => assert!(Arc::ptr_eq(&d, &cat)),
        _ => panic!("expected Categorical"),
    }
}

#[test]
fn discrete_dtype_from_dtype_f64_errors() {
    let err = DiscreteDType::try_from(&DType::F64).unwrap_err();
    assert!(matches!(err, Error::NotDiscrete { .. }));
}

// --- Scalar tests ---

#[test]
fn scalar_dtype() {
    assert_eq!(Scalar::F64(1.0).dtype(), DType::F64);
    assert_eq!(Scalar::I64(1).dtype(), DType::I64);
}

#[test]
fn scalar_equality() {
    assert_eq!(Scalar::I64(42), Scalar::I64(42));
    assert_ne!(Scalar::I64(1), Scalar::I64(2));
    assert_ne!(Scalar::I64(1), Scalar::F64(1.0));
}

// --- Column tests ---

#[test]
fn column_from_vec_f64() {
    let col = common::col_f64(&[1.0, 2.0, 3.0]);
    assert_eq!(col.len(), 3);
    assert!(!col.is_empty());
    assert_eq!(col.dtype(), DType::F64);
    assert_eq!(col.ndim(), 1);
    assert_eq!(col.shape(), &[3]);
    assert!(col.trailing_shape().is_empty());
}

#[test]
fn column_from_vec_i64() {
    let col = common::col_i64(&[1i64, 2, 3]);
    assert_eq!(col.len(), 3);
    assert_eq!(col.dtype(), DType::I64);
}

#[test]
fn column_empty() {
    let col = common::col_f64(&[]);
    assert!(col.is_empty());
    assert_eq!(col.len(), 0);
}

#[test]
fn column_as_f64_view_type_mismatch() {
    let col = common::col_i64(&[1i64, 2]);
    let err = col.as_f64_view().unwrap_err();
    assert_eq!(
        err,
        Error::TypeMismatch {
            key: None,
            expected: DType::F64,
            got: DType::I64
        }
    );
}

#[test]
fn column_get_valid_index() {
    let col = common::col_f64(&[10.0, 20.0, 30.0]);
    assert_eq!(col.get(0), Some(Scalar::F64(10.0)));
    assert_eq!(col.get(2), Some(Scalar::F64(30.0)));
}

#[test]
fn column_get_out_of_bounds() {
    let col = common::col_f64(&[1.0]);
    assert_eq!(col.get(5), None);
}

#[test]
fn column_get_i64() {
    let col = common::col_i64(&[42i64]);
    assert_eq!(col.get(0), Some(Scalar::I64(42)));
}

// --- N-D Column tests ---

#[test]
fn column_from_shape_vec_f64() {
    let data: Vec<f64> = (0..136).map(|i| i as f64).collect();
    let col = common::col_f64_shaped(&[4, 17, 2], &data);
    assert_eq!(col.len(), 4);
    assert_eq!(col.shape(), &[4, 17, 2]);
    assert_eq!(col.trailing_shape(), &[17, 2]);
    assert_eq!(col.ndim(), 3);
    assert_eq!(col.column_shape(), ColumnShape::Fixed(vec![17, 2]));
}

#[test]
fn column_from_shape_vec_i64() {
    let data: Vec<i64> = vec![1, 2, 3, 4, 5, 6];
    let col = common::col_i64_shaped(&[2, 3], &data);
    assert_eq!(col.len(), 2);
    assert_eq!(col.shape(), &[2, 3]);
}

#[test]
fn column_nd_get_returns_none() {
    let data: Vec<f64> = (0..12).map(|i| i as f64).collect();
    let col = common::col_f64_shaped(&[3, 4], &data);
    assert_eq!(col.get(0), None);
}

#[test]
fn column_as_f64_view_succeeds() {
    let data: Vec<f64> = (0..12).map(|i| i as f64).collect();
    let col = common::col_f64_shaped(&[3, 4], &data);
    let arr = col.as_f64_view().unwrap();
    assert_eq!(arr.shape(), &[3, 4]);
    assert_eq!(arr[[0, 0]], 0.0);
    assert_eq!(arr[[2, 3]], 11.0);
}

#[test]
fn column_slice_axis0() {
    let data: Vec<f64> = (0..12).map(|i| i as f64).collect();
    let col = common::col_f64_shaped(&[4, 3], &data);
    let sliced = col.slice_axis0(1, 3);
    assert_eq!(sliced.len(), 2);
    assert_eq!(sliced.shape(), &[2, 3]);
    let arr = sliced.as_f64_view().unwrap();
    assert_eq!(arr[[0, 0]], 3.0);
    assert_eq!(arr[[1, 2]], 8.0);
}

// --- TypedKey tests ---

#[test]
fn typed_key_creation() {
    let key = TypedKey::<F64>::new("test");
    assert_eq!(key.key().as_str(), "test");
}

#[test]
fn typed_key_from_string() {
    let key = TypedKey::<I64>::new(String::from("identity"));
    assert_eq!(key.key().as_str(), "identity");
}

// --- ColumnElement tests ---

#[test]
fn column_element_matches_dtype_f64() {
    assert!(F64::matches_dtype(&DType::F64));
    assert!(!F64::matches_dtype(&DType::I64));
}

#[test]
fn column_element_matches_dtype_i64() {
    assert!(I64::matches_dtype(&DType::I64));
    assert!(!I64::matches_dtype(&DType::F64));
}

#[test]
fn column_element_extract_f64() {
    let col = common::col_f64(&[1.0, 2.0, 3.0]);
    let sel = Selector::all();
    let slice = F64::extract_slice(&col, &sel).unwrap();
    assert_eq!(slice.len(), 3);
    assert_eq!(slice.get(0), Some(&1.0));
}

#[test]
fn column_element_extract_i64() {
    let col = common::col_i64(&[1i64, 2, 3]);
    let sel = Selector::all();
    let slice = I64::extract_slice(&col, &sel).unwrap();
    assert_eq!(slice.len(), 3);
    assert_eq!(slice.get(0), Some(&1));
}

#[test]
fn to_vec_on_non_scalar_column_errors() {
    let col = common::col_f64_shaped(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let sel = Selector::all();
    let slice = F64::extract_slice(&col, &sel).unwrap();
    assert_eq!(slice.len(), 2);
    let err = slice
        .to_vec()
        .expect_err("a column with trailing dimensions is not scalar");
    assert!(matches!(err, Error::NonScalarSlice { key: None, shape } if shape == vec![2, 3]));
}

#[test]
fn column_element_extract_type_mismatch() {
    let col = common::col_f64(&[1.0, 2.0]);
    let sel = Selector::all();
    let result = I64::extract_slice(&col, &sel);
    assert!(result.is_err());
}

#[test]
fn dtype_categorical_variant() {
    let cat = Arc::new(CategoricalDtype::new(vec!["a".into(), "b".into()]).unwrap());
    let dt = DType::Categorical(cat);
    assert_eq!(dt.clone(), dt);
    let _ = format!("{dt:?}");
}

#[test]
fn column_get_categorical() {
    let cat_dtype = Arc::new(CategoricalDtype::new(vec!["a".into(), "b".into()]).unwrap());
    let codes: Vec<u8> = ["b", "a", "b"]
        .iter()
        .map(|&s| cat_dtype.encode(s).expect("known category"))
        .collect();
    let col = common::col_codes(&codes, Arc::clone(&cat_dtype));
    assert_eq!(
        col.get(0),
        Some(Scalar::Categorical {
            code: 1,
            dtype: Arc::clone(&cat_dtype)
        })
    );
    assert_eq!(
        col.get(1),
        Some(Scalar::Categorical {
            code: 0,
            dtype: Arc::clone(&cat_dtype)
        })
    );
    assert_eq!(col.get(3), None);
    assert_eq!(format!("{}", col.get(0).unwrap()), "b");
    assert_eq!(format!("{}", col.get(1).unwrap()), "a");
}

// --- DiscreteScalar tests ---

#[test]
fn discrete_scalar_into_scalar_i64() {
    let ds = DiscreteScalar::I64(42);
    let scalar: Scalar = ds.into();
    assert_eq!(scalar, Scalar::I64(42));
}

#[test]
fn discrete_scalar_is_hashable() {
    use std::collections::HashSet;
    let mut set = HashSet::new();
    set.insert(DiscreteScalar::I64(1));
    set.insert(DiscreteScalar::I64(2));
    set.insert(DiscreteScalar::I64(1)); // duplicate
    assert_eq!(set.len(), 2);
}

#[test]
fn discrete_scalar_is_orderable() {
    let mut vals = vec![
        DiscreteScalar::I64(3),
        DiscreteScalar::I64(1),
        DiscreteScalar::I64(2),
    ];
    vals.sort();
    assert_eq!(
        vals,
        vec![
            DiscreteScalar::I64(1),
            DiscreteScalar::I64(2),
            DiscreteScalar::I64(3),
        ]
    );
}

#[test]
fn discrete_scalar_display() {
    assert_eq!(format!("{}", DiscreteScalar::I64(42)), "42");
    assert_eq!(format!("{}", DiscreteScalar::Categorical(3)), "cat(3)");
}

// --- Column::from_codes validation tests (valid inputs only) ---

#[test]
fn from_codes_valid() {
    let dtype = Arc::new(CategoricalDtype::new(vec!["a".into(), "b".into(), "c".into()]).unwrap());
    let col = common::col_codes(&[0, 1, 2, 0], dtype);
    assert_eq!(col.len(), 4);
}

#[test]
fn from_codes_empty_is_valid() {
    let dtype = Arc::new(CategoricalDtype::new(vec!["a".into()]).unwrap());
    let col = common::col_codes(&[], dtype);
    assert_eq!(col.len(), 0);
}

// --- Column::from_discrete_scalars tests ---

#[test]
fn from_discrete_scalars_i64() {
    let values = vec![
        DiscreteScalar::I64(1),
        DiscreteScalar::I64(2),
        DiscreteScalar::I64(3),
    ];
    let col = Column::from_discrete_scalars(values, &DiscreteDType::I64).unwrap();
    assert_eq!(col.as_i64_view().unwrap().as_slice().unwrap(), &[1, 2, 3]);
}

#[test]
fn from_discrete_scalars_categorical() {
    let dtype = Arc::new(CategoricalDtype::new(vec!["a".into(), "b".into()]).unwrap());
    let values = vec![
        DiscreteScalar::Categorical(0),
        DiscreteScalar::Categorical(1),
        DiscreteScalar::Categorical(0),
    ];
    let col = Column::from_discrete_scalars(values, &DiscreteDType::Categorical(dtype)).unwrap();
    let (codes, _) = col.as_categorical().unwrap();
    assert_eq!(codes.as_slice().unwrap(), &[0, 1, 0]);
}

#[test]
fn from_discrete_scalars_empty() {
    let col = Column::from_discrete_scalars(vec![], &DiscreteDType::I64).unwrap();
    assert_eq!(col.len(), 0);
}

#[test]
fn from_discrete_scalars_mismatch_categorical_in_i64() {
    let values = vec![DiscreteScalar::Categorical(0)];
    let err = Column::from_discrete_scalars(values, &DiscreteDType::I64).unwrap_err();
    assert!(matches!(err, Error::DiscreteScalarMismatch { .. }));
}

#[test]
fn from_discrete_scalars_mismatch_i64_in_categorical() {
    let dtype = Arc::new(CategoricalDtype::new(vec!["a".into()]).unwrap());
    let values = vec![DiscreteScalar::I64(0)];
    let err =
        Column::from_discrete_scalars(values, &DiscreteDType::Categorical(dtype)).unwrap_err();
    assert!(matches!(err, Error::DiscreteScalarMismatch { .. }));
}

#[test]
fn from_discrete_scalars_invalid_code() {
    let dtype = Arc::new(CategoricalDtype::new(vec!["a".into(), "b".into()]).unwrap());
    let values = vec![DiscreteScalar::Categorical(5)]; // only 0,1 valid
    let err =
        Column::from_discrete_scalars(values, &DiscreteDType::Categorical(dtype)).unwrap_err();
    assert!(matches!(err, Error::InvalidCategoricalCode { code: 5, .. }));
}

#[test]
fn from_discrete_scalars_mismatch_mid_stream() {
    let values = vec![
        DiscreteScalar::I64(1),
        DiscreteScalar::I64(2),
        DiscreteScalar::Categorical(0), // mismatch at index 2
    ];
    let err = Column::from_discrete_scalars(values, &DiscreteDType::I64).unwrap_err();
    assert!(matches!(err, Error::DiscreteScalarMismatch { .. }));
}
