mod common;

use columnar_store::{
    CategoricalDtype, ColumnBuffer, ColumnKey, ColumnShape, ColumnWriter, DType, ReadOptions,
    Schema,
};
use ndarray::IxDyn;
use std::sync::Arc;
use tabular_intervals::{Error, Float, Integer, IntervalTable};
use tempfile::NamedTempFile;

#[test]
fn file_round_trip_integer() {
    let table = IntervalTable::<Integer>::new(vec![0, 10, 20], vec![5, 15, 25]).unwrap();
    let tmp = NamedTempFile::new().unwrap();
    table.to_file(tmp.path()).unwrap();

    let loaded = IntervalTable::<Integer>::from_file(tmp.path(), ReadOptions::default()).unwrap();
    assert_eq!(loaded.start(), vec![0, 10, 20]);
    assert_eq!(loaded.stop(), vec![5, 15, 25]);
    assert_eq!(loaded.len(), 3);
}

#[test]
fn file_round_trip_float() {
    let table = IntervalTable::<Float>::new(vec![0.0, 1.5, 3.0], vec![1.0, 2.5, 4.0]).unwrap();
    let tmp = NamedTempFile::new().unwrap();
    table.to_file(tmp.path()).unwrap();

    let loaded = IntervalTable::<Float>::from_file(tmp.path(), ReadOptions::default()).unwrap();
    assert_eq!(loaded.start(), vec![0.0, 1.5, 3.0]);
    assert_eq!(loaded.stop(), vec![1.0, 2.5, 4.0]);
}

#[test]
fn file_round_trip_with_metadata() {
    let table = common::make_integer_table(
        vec![0, 10, 20],
        vec![5, 15, 25],
        vec![
            ("cat", common::column_from_strings(&["A", "B", "A"])),
            ("score", {
                let v = vec![1i64, 2, 3];
                let n = v.len();
                ColumnBuffer::from_vec(v).into_column(IxDyn(&[n])).unwrap()
            }),
        ],
    );
    let tmp = NamedTempFile::new().unwrap();
    table.to_file(tmp.path()).unwrap();

    let loaded = IntervalTable::<Integer>::from_file(tmp.path(), ReadOptions::default()).unwrap();
    assert_eq!(loaded.start(), vec![0, 10, 20]);
    assert_eq!(loaded.stop(), vec![5, 15, 25]);
    assert_eq!(loaded.len(), 3);

    // Verify categorical column round-tripped with dtype intact
    let store = loaded.view().to_store().unwrap();
    let col = store.column(&ColumnKey::new("cat")).unwrap();
    let (codes, dtype) = col.as_categorical().unwrap();
    let labels: Vec<&str> = codes.iter().map(|&c| dtype.decode(c).unwrap()).collect();
    assert_eq!(labels, vec!["A", "B", "A"]);
}

#[test]
fn to_csv_integer_basic() {
    let table = IntervalTable::<Integer>::new(vec![0, 10], vec![5, 15]).unwrap();
    let mut buf = Vec::new();
    table.to_csv(&mut buf).unwrap();
    let csv = String::from_utf8(buf).unwrap();
    let lines: Vec<&str> = csv.lines().collect();
    assert_eq!(lines[0], "start,stop");
    assert_eq!(lines[1], "0,5");
    assert_eq!(lines[2], "10,15");
    assert_eq!(lines.len(), 3);
}

#[test]
fn to_csv_float() {
    let table = IntervalTable::<Float>::new(vec![0.5, 1.5], vec![1.0, 2.0]).unwrap();
    let mut buf = Vec::new();
    table.to_csv(&mut buf).unwrap();
    let csv = String::from_utf8(buf).unwrap();
    let lines: Vec<&str> = csv.lines().collect();
    assert_eq!(lines[0], "start,stop");
    assert_eq!(lines[1], "0.5,1");
    assert_eq!(lines[2], "1.5,2");
}

#[test]
fn to_csv_with_metadata() {
    let table = common::make_integer_table(
        vec![0, 10],
        vec![5, 15],
        vec![("cat", common::column_from_strings(&["A", "B"]))],
    );
    let mut buf = Vec::new();
    table.to_csv(&mut buf).unwrap();
    let csv = String::from_utf8(buf).unwrap();
    let lines: Vec<&str> = csv.lines().collect();
    // BTreeSet order: cat, start, stop
    assert_eq!(lines[0], "cat,start,stop");
    assert_eq!(lines[1], "A,0,5");
    assert_eq!(lines[2], "B,10,15");
}

#[test]
fn to_csv_empty() {
    let table = IntervalTable::<Integer>::new(vec![], vec![]).unwrap();
    let mut buf = Vec::new();
    table.to_csv(&mut buf).unwrap();
    let csv = String::from_utf8(buf).unwrap();
    let lines: Vec<&str> = csv.lines().collect();
    assert_eq!(lines[0], "start,stop");
    assert_eq!(lines.len(), 1);
}

#[test]
fn file_from_file_wrong_phantom_type_errors() {
    // Write as Integer, try to load as Float
    let table = IntervalTable::<Integer>::new(vec![0, 10], vec![5, 15]).unwrap();
    let tmp = NamedTempFile::new().unwrap();
    table.to_file(tmp.path()).unwrap();

    let result = IntervalTable::<Float>::from_file(tmp.path(), ReadOptions::default());
    assert!(result.is_err());
}

#[test]
fn from_csv_integer_basic() {
    let csv_data = "start,stop\n0,5\n10,15\n";
    let schema = Schema::new()
        .column("start", DType::I64, ColumnShape::Scalar)
        .unwrap()
        .column("stop", DType::I64, ColumnShape::Scalar)
        .unwrap();
    let table = IntervalTable::<Integer>::from_csv(csv_data.as_bytes(), &schema).unwrap();
    assert_eq!(table.start(), vec![0, 10]);
    assert_eq!(table.stop(), vec![5, 15]);
}

#[test]
fn from_csv_float() {
    let csv_data = "start,stop\n0.5,1.0\n1.5,2.0\n";
    let schema = Schema::new()
        .column("start", DType::F64, ColumnShape::Scalar)
        .unwrap()
        .column("stop", DType::F64, ColumnShape::Scalar)
        .unwrap();
    let table = IntervalTable::<Float>::from_csv(csv_data.as_bytes(), &schema).unwrap();
    assert_eq!(table.start(), vec![0.5, 1.5]);
    assert_eq!(table.stop(), vec![1.0, 2.0]);
}

#[test]
fn from_csv_with_categorical() {
    let cat_dtype = Arc::new(CategoricalDtype::new(vec!["A".into(), "B".into()]).unwrap());
    let csv_data = "cat,start,stop\nA,0,5\nB,10,15\nA,20,25\n";
    let schema = Schema::new()
        .column("start", DType::I64, ColumnShape::Scalar)
        .unwrap()
        .column("stop", DType::I64, ColumnShape::Scalar)
        .unwrap()
        .column("cat", DType::Categorical(cat_dtype), ColumnShape::Scalar)
        .unwrap();
    let table = IntervalTable::<Integer>::from_csv(csv_data.as_bytes(), &schema).unwrap();
    assert_eq!(table.start(), vec![0, 10, 20]);
    assert_eq!(table.stop(), vec![5, 15, 25]);

    let store = table.view().to_store().unwrap();
    let col = store
        .column(&columnar_store::ColumnKey::new("cat"))
        .unwrap();
    let (codes, dtype) = col.as_categorical().unwrap();
    let labels: Vec<&str> = codes.iter().map(|&c| dtype.decode(c).unwrap()).collect();
    assert_eq!(labels, vec!["A", "B", "A"]);
}

#[test]
fn csv_round_trip() {
    let cat_dtype = Arc::new(CategoricalDtype::new(vec!["A".into(), "B".into()]).unwrap());
    let original = common::make_integer_table(
        vec![0, 10, 20],
        vec![5, 15, 25],
        vec![("cat", common::column_from_strings(&["A", "B", "A"]))],
    );

    let mut buf = Vec::new();
    original.to_csv(&mut buf).unwrap();

    let schema = Schema::new()
        .column("start", DType::I64, ColumnShape::Scalar)
        .unwrap()
        .column("stop", DType::I64, ColumnShape::Scalar)
        .unwrap()
        .column("cat", DType::Categorical(cat_dtype), ColumnShape::Scalar)
        .unwrap();
    let loaded = IntervalTable::<Integer>::from_csv(buf.as_slice(), &schema).unwrap();

    assert_eq!(loaded.start(), original.start());
    assert_eq!(loaded.stop(), original.stop());
    assert_eq!(loaded.len(), original.len());
}

#[test]
fn from_csv_header_missing_column() {
    let csv_data = "start,stop\n0,5\n";
    let schema = Schema::new()
        .column("start", DType::I64, ColumnShape::Scalar)
        .unwrap()
        .column("stop", DType::I64, ColumnShape::Scalar)
        .unwrap()
        .column("extra", DType::I64, ColumnShape::Scalar)
        .unwrap();
    let result = IntervalTable::<Integer>::from_csv(csv_data.as_bytes(), &schema);
    assert!(result.is_err());
    let err = result.unwrap_err();
    assert!(err.to_string().contains("missing"));
    assert!(err.to_string().contains("extra"));
}

#[test]
fn from_csv_header_extra_column() {
    let csv_data = "start,stop,bonus\n0,5,99\n";
    let schema = Schema::new()
        .column("start", DType::I64, ColumnShape::Scalar)
        .unwrap()
        .column("stop", DType::I64, ColumnShape::Scalar)
        .unwrap();
    let result = IntervalTable::<Integer>::from_csv(csv_data.as_bytes(), &schema);
    assert!(result.is_err());
    let err = result.unwrap_err();
    assert!(err.to_string().contains("extra"));
    assert!(err.to_string().contains("bonus"));
}

#[test]
fn from_csv_parse_error() {
    let csv_data = "start,stop\n0,5\nabc,15\n";
    let schema = Schema::new()
        .column("start", DType::I64, ColumnShape::Scalar)
        .unwrap()
        .column("stop", DType::I64, ColumnShape::Scalar)
        .unwrap();
    let result = IntervalTable::<Integer>::from_csv(csv_data.as_bytes(), &schema);
    assert!(result.is_err());
    let err = result.unwrap_err();
    let msg = err.to_string();
    assert!(msg.contains("start"));
    assert!(msg.contains("\"abc\""));
}

#[test]
fn from_csv_unknown_categorical() {
    let cat_dtype = Arc::new(CategoricalDtype::new(vec!["A".into(), "B".into()]).unwrap());
    let csv_data = "cat,start,stop\nA,0,5\nC,10,15\n";
    let schema = Schema::new()
        .column("start", DType::I64, ColumnShape::Scalar)
        .unwrap()
        .column("stop", DType::I64, ColumnShape::Scalar)
        .unwrap()
        .column("cat", DType::Categorical(cat_dtype), ColumnShape::Scalar)
        .unwrap();
    let result = IntervalTable::<Integer>::from_csv(csv_data.as_bytes(), &schema);
    assert!(result.is_err());
    let err = result.unwrap_err();
    let msg = err.to_string();
    assert!(msg.contains("cat"));
    assert!(msg.contains("\"C\""));
}

#[test]
fn from_csv_empty() {
    let csv_data = "start,stop\n";
    let schema = Schema::new()
        .column("start", DType::I64, ColumnShape::Scalar)
        .unwrap()
        .column("stop", DType::I64, ColumnShape::Scalar)
        .unwrap();
    let table = IntervalTable::<Integer>::from_csv(csv_data.as_bytes(), &schema).unwrap();
    assert!(table.is_empty());
}

#[test]
fn from_csv_invalid_duration() {
    let csv_data = "start,stop\n10,5\n";
    let schema = Schema::new()
        .column("start", DType::I64, ColumnShape::Scalar)
        .unwrap()
        .column("stop", DType::I64, ColumnShape::Scalar)
        .unwrap();
    let result = IntervalTable::<Integer>::from_csv(csv_data.as_bytes(), &schema);
    assert!(result.is_err());
    assert!(result.unwrap_err().to_string().contains("start"));
}

fn bounds_schema() -> Schema {
    Schema::new()
        .column("start", DType::I64, ColumnShape::Scalar)
        .unwrap()
        .column("stop", DType::I64, ColumnShape::Scalar)
        .unwrap()
}

#[test]
fn from_csv_reports_malformed_content_as_such() {
    let malformed: [&[u8]; 3] = [
        b"start,stop\n0\n",
        b"start,stop\n\xff,1\n",
        b"start,stop,start\n0,1,2\n",
    ];
    for csv_data in malformed {
        let err = IntervalTable::<Integer>::from_csv(csv_data, &bounds_schema()).unwrap_err();
        assert!(matches!(err, Error::CsvMalformed(_)), "{err}");
    }
}

#[test]
fn from_csv_names_a_repeated_header_column() {
    let csv_data = "start,stop,start\n0,1,2\n";
    let err =
        IntervalTable::<Integer>::from_csv(csv_data.as_bytes(), &bounds_schema()).unwrap_err();
    assert!(err.to_string().contains("'start'"), "{err}");
}

#[test]
fn from_csv_compares_a_header_with_repeated_names_to_the_schema() {
    let csv_data = "start,end,,\n0,1,,\n";
    let err =
        IntervalTable::<Integer>::from_csv(csv_data.as_bytes(), &bounds_schema()).unwrap_err();
    assert_eq!(
        err.to_string(),
        "CSV header mismatch: missing columns [\"stop\"], extra columns [\"\", \"end\"]"
    );
}

#[test]
fn from_csv_reports_a_failed_read_as_io() {
    struct FailingReader;
    impl std::io::Read for FailingReader {
        fn read(&mut self, _buf: &mut [u8]) -> std::io::Result<usize> {
            Err(std::io::Error::other("disk gone"))
        }
    }
    let err = IntervalTable::<Integer>::from_csv(FailingReader, &bounds_schema()).unwrap_err();
    assert!(matches!(err, Error::Io(_)), "{err}");
}
