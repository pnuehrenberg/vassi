mod common;

use columnar_store::{CategoricalDtype, ColumnBuffer, ColumnWriter, DType, Error, MmapPolicy};
use ndarray::IxDyn;
use std::sync::Arc;

// ---------------------------------------------------------------------------
// ColumnBuffer tests
// ---------------------------------------------------------------------------

#[test]
fn push_errors_when_full() {
    let mut buf = ColumnBuffer::<f64>::new(&[2], None).unwrap();
    buf.push(1.0).unwrap();
    buf.push(2.0).unwrap();
    let err = buf.push(3.0).unwrap_err();
    assert!(matches!(err, Error::BufferFull { .. }));
}

#[test]
fn remaining_tracks_push() {
    let mut buf = ColumnBuffer::<f64>::new(&[5], None).unwrap();
    assert_eq!(buf.remaining(), 5);
    buf.push(1.0).unwrap();
    assert_eq!(buf.remaining(), 4);
    buf.extend_from_slice(&[2.0, 3.0]).unwrap();
    assert_eq!(buf.remaining(), 2);
}

#[test]
fn mmap_backed_buffer_rejects_invalid_scratch_dir() {
    let policy = MmapPolicy {
        threshold_bytes: 10,
        scratch_dir: Some(std::path::PathBuf::from(
            "/nonexistent/dir/that/does/not/exist",
        )),
    };
    // 3 * 8 = 24 bytes > threshold of 10 → mmap path → should try scratch_dir
    let result = ColumnBuffer::<f64>::new(&[3], Some(&policy));
    assert!(result.is_err(), "expected Io error for invalid scratch_dir");
    let err = result.err().expect("result was Ok");
    assert!(matches!(err, Error::Io(_)));
}

#[test]
fn from_vec_into_column() {
    let buf = ColumnBuffer::from_vec(vec![10i64, 20, 30]);
    let col = buf.into_column(IxDyn(&[3])).unwrap();
    assert_eq!(col.dtype(), DType::I64);
    let view = col.as_i64_view().unwrap();
    assert_eq!(view.as_slice().unwrap(), &[10, 20, 30]);
}

#[test]
fn from_vec_push_rejected() {
    let mut buf = ColumnBuffer::from_vec(vec![1.0_f64]);
    let err = buf.push(2.0).unwrap_err();
    assert!(matches!(err, Error::BufferFull { .. }));
}

#[test]
fn into_categorical_column_from_vec() {
    let dtype = Arc::new(CategoricalDtype::new(vec!["a".into(), "b".into(), "c".into()]).unwrap());
    let buf = ColumnBuffer::from_vec(vec![0u8, 1, 2, 1]);
    let col = buf
        .into_categorical_column(IxDyn(&[4]), dtype.clone())
        .unwrap();
    let (codes_view, col_dtype) = col.as_categorical().unwrap();
    assert_eq!(codes_view.as_slice().unwrap(), &[0, 1, 2, 1]);
    assert!(Arc::ptr_eq(col_dtype, &dtype));
}

#[test]
fn from_arc_array_into_column() {
    use ndarray::Array;
    let arc = Array::from_vec(vec![10i64, 20, 30])
        .into_dyn()
        .into_shared();
    let buf = ColumnBuffer::from_arc_array(arc).unwrap();
    let col = buf.into_column(IxDyn(&[3])).unwrap();
    assert_eq!(col.dtype(), DType::I64);
    let view = col.as_i64_view().unwrap();
    assert_eq!(view.as_slice().unwrap(), &[10, 20, 30]);
}

// ---------------------------------------------------------------------------
// ColumnWriter tests
// ---------------------------------------------------------------------------

#[test]
fn f64_into_column() {
    let mut buf = ColumnBuffer::<f64>::new(&[3], None).unwrap();
    buf.push(1.0).unwrap();
    buf.push(2.0).unwrap();
    buf.push(3.0).unwrap();
    let col = buf.into_column(IxDyn(&[3])).unwrap();
    assert_eq!(col.dtype(), DType::F64);
    assert_eq!(col.len(), 3);
    let view = col.as_f64_view().unwrap();
    assert_eq!(view.as_slice().unwrap(), &[1.0, 2.0, 3.0]);
}

#[test]
fn i64_into_column() {
    let mut buf = ColumnBuffer::<i64>::new(&[2], None).unwrap();
    buf.extend_from_slice(&[10, 20]).unwrap();
    let col = buf.into_column(IxDyn(&[2])).unwrap();
    assert_eq!(col.dtype(), DType::I64);
    let view = col.as_i64_view().unwrap();
    assert_eq!(view.as_slice().unwrap(), &[10, 20]);
}

#[test]
fn f64_2d_into_column() {
    let mut buf = ColumnBuffer::<f64>::new(&[2, 3], None).unwrap();
    buf.extend_from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        .unwrap();
    let col = buf.into_column(IxDyn(&[2, 3])).unwrap();
    assert_eq!(col.shape(), &[2, 3]);
}
