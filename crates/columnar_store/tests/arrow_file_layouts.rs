//! Store files rewritten by another Arrow writer that kept the schema metadata.

mod common;

use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow::array::{
    Array, ArrayRef, DictionaryArray, FixedSizeListArray, Float64Array, Int64Array, RecordBatch,
    StringArray, UInt8Array,
};
use arrow::buffer::NullBuffer;
use arrow::datatypes::{Field, Schema as ArrowSchema, SchemaRef, UInt8Type};
use arrow::ipc::reader::{FileReader, read_footer_length};
use arrow::ipc::writer::FileWriter;
use columnar_store::storage::MmapPolicy;
use columnar_store::*;
use tempfile::TempDir;

const N_ROWS: usize = 5;

/// Write the mixed store and read it back as the Arrow batch that the tests
/// rewrite.
fn stored_batch(dir: &TempDir) -> RecordBatch {
    let path = dir.path().join("original.arrow");
    common::mixed_store().to_file(&path).unwrap();
    let mut reader = FileReader::try_new(std::fs::File::open(path).unwrap(), None).unwrap();
    reader.next().unwrap().unwrap()
}

fn write_batches(dir: &TempDir, schema: &SchemaRef, batches: &[RecordBatch]) -> PathBuf {
    let path = dir.path().join("rewritten.arrow");
    let mut writer = FileWriter::try_new(std::fs::File::create(&path).unwrap(), schema).unwrap();
    for batch in batches {
        writer.write(batch).unwrap();
    }
    writer.finish().unwrap();
    path
}

/// `batch` with the array of one column replaced and its field metadata kept.
fn with_array(batch: &RecordBatch, name: &str, array: ArrayRef) -> RecordBatch {
    let index = batch.schema().index_of(name).unwrap();
    let mut fields: Vec<Field> = batch
        .schema()
        .fields()
        .iter()
        .map(|field| field.as_ref().clone())
        .collect();
    fields[index] = Field::new(name, array.data_type().clone(), true)
        .with_metadata(fields[index].metadata().clone());
    let mut arrays = batch.columns().to_vec();
    arrays[index] = array;
    let schema = ArrowSchema::new_with_metadata(fields, batch.schema().metadata().clone());
    RecordBatch::try_new(Arc::new(schema), arrays).unwrap()
}

fn list_of(values: ArrayRef, size: i32, nulls: Option<NullBuffer>) -> ArrayRef {
    let item = Arc::new(Field::new("item", values.data_type().clone(), true));
    Arc::new(FixedSizeListArray::new(item, size, values, nulls))
}

fn read_options() -> [ReadOptions; 2] {
    let mapped = ReadOptions {
        mmap_policy: Some(MmapPolicy {
            threshold_bytes: 0,
            scratch_dir: None,
        }),
    };
    [ReadOptions::default(), mapped]
}

/// The error of every way to open `path`: copied, memory-mapped, schema only.
fn open_errors(path: &Path) -> Vec<Error> {
    let mut errors: Vec<Error> = read_options()
        .into_iter()
        .map(|options| DataStore::from_file(path, options).unwrap_err())
        .collect();
    errors.push(Schema::from_file(path).unwrap_err());
    errors.push(Schema::from_file_with_metadata(path).unwrap_err());
    errors
}

fn assert_null_refused(path: &Path, column: &str) {
    for error in open_errors(path) {
        assert_eq!(
            error,
            Error::NullValues {
                column: ColumnKey::new(column)
            }
        );
    }
}

fn assert_invalid_metadata(path: &Path, text: &str) {
    for error in open_errors(path) {
        assert!(
            matches!(&error, Error::InvalidMetadata(message) if message.contains(text)),
            "{error:?}"
        );
    }
}

/// Write `batch` with the array of one column replaced.
fn write_with_array(dir: &TempDir, batch: &RecordBatch, name: &str, array: ArrayRef) -> PathBuf {
    let batch = with_array(batch, name, array);
    write_batches(dir, &batch.schema(), std::slice::from_ref(&batch))
}

#[test]
fn several_record_batches_are_refused() {
    let dir = tempfile::tempdir().unwrap();
    let batch = stored_batch(&dir);
    let parts = [batch.slice(0, 2), batch.slice(2, 1), batch.slice(3, 2)];
    let path = write_batches(&dir, &batch.schema(), &parts);
    for error in open_errors(&path) {
        assert_eq!(error, Error::RecordBatchCount { count: 3 });
    }
}

#[test]
fn a_file_without_record_batches_has_a_schema_and_no_store() {
    let dir = tempfile::tempdir().unwrap();
    let batch = stored_batch(&dir);
    let path = write_batches(&dir, &batch.schema(), &[]);
    let original = Schema::from_file(dir.path().join("original.arrow")).unwrap();
    assert_eq!(Schema::from_file(&path).unwrap(), original);
    for options in read_options() {
        assert_eq!(
            DataStore::from_file(&path, options).unwrap_err(),
            Error::RecordBatchCount { count: 0 }
        );
    }
}

#[test]
fn a_null_in_a_scalar_column_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let batch = stored_batch(&dir);
    let arrays: [(&str, ArrayRef); 3] = [
        (
            "x",
            Arc::new(Float64Array::from(vec![
                Some(1.0),
                None,
                None,
                Some(4.0),
                Some(5.0),
            ])),
        ),
        (
            "identity",
            Arc::new(Int64Array::from(vec![
                Some(1),
                Some(2),
                Some(3),
                None,
                Some(5),
            ])),
        ),
        (
            "side",
            Arc::new(UInt8Array::from(vec![
                None,
                Some(1),
                Some(0),
                Some(1),
                Some(0),
            ])),
        ),
    ];
    for (name, array) in arrays {
        assert_null_refused(&write_with_array(&dir, &batch, name, array), name);
    }
}

#[test]
fn a_null_at_any_level_of_a_shaped_column_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let batch = stored_batch(&dir);
    let leaf = || -> ArrayRef { Arc::new(Float64Array::from(vec![0.0; N_ROWS * 6])) };
    let one_null = |len: usize| Some(NullBuffer::from_iter((0..len).map(|i| i != 1)));
    let null_item: ArrayRef = Arc::new(Float64Array::from_iter(
        (0..N_ROWS * 6).map(|i| (i != 7).then_some(i as f64)),
    ));

    let columns = [
        list_of(list_of(null_item, 2, None), 3, None),
        list_of(list_of(leaf(), 2, one_null(N_ROWS * 3)), 3, None),
        list_of(list_of(leaf(), 2, None), 3, one_null(N_ROWS)),
    ];
    for column in columns {
        let path = write_with_array(&dir, &batch, "keypoints", column);
        assert_null_refused(&path, "keypoints");
    }
}

#[test]
fn a_null_under_a_field_declared_non_nullable_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let batch = stored_batch(&dir);
    let values = Float64Array::from(vec![Some(1.0), None, Some(3.0), Some(4.0), Some(5.0)]);
    let with_null = with_array(&batch, "x", Arc::new(values));
    let path = write_batches(&dir, &batch.schema(), &[with_null]);
    assert_null_refused(&path, "x");
}

#[test]
fn nullable_fields_without_nulls_load() {
    let dir = tempfile::tempdir().unwrap();
    let mut batch = stored_batch(&dir);
    let keypoints: ArrayRef = Arc::new(Float64Array::from_iter_values(
        (0..N_ROWS * 6).map(|i| i as f64),
    ));
    let x = batch.column_by_name("x").unwrap().clone();
    batch = with_array(&batch, "x", x);
    batch = with_array(
        &batch,
        "keypoints",
        list_of(list_of(keypoints, 2, None), 3, None),
    );
    let path = write_batches(&dir, &batch.schema(), &[batch]);

    let original = DataStore::from_file(dir.path().join("original.arrow"), ReadOptions::default());
    let original = original.unwrap();
    for options in read_options() {
        let mapped = options.mmap_policy.is_some();
        let loaded = DataStore::from_file(&path, options).unwrap();
        for name in ["x", "keypoints"] {
            let column = loaded.column(&ColumnKey::new(name)).unwrap();
            assert_eq!(column.is_mmap(), mapped);
            assert_eq!(
                column.as_f64_view().unwrap(),
                original
                    .column(&ColumnKey::new(name))
                    .unwrap()
                    .as_f64_view()
                    .unwrap()
            );
        }
    }
}

#[test]
fn a_slice_written_as_one_batch_loads_its_own_rows() {
    let dir = tempfile::tempdir().unwrap();
    let batch = stored_batch(&dir);
    let path = write_batches(&dir, &batch.schema(), &[batch.slice(1, 2)]);
    for options in read_options() {
        let loaded = DataStore::from_file(&path, options).unwrap();
        let x = loaded.column(&ColumnKey::new("x")).unwrap();
        assert_eq!(x.as_f64_view().unwrap().as_slice().unwrap(), &[20.0, 30.0]);
        let keypoints = loaded.column(&ColumnKey::new("keypoints")).unwrap();
        let expected: Vec<f64> = (6..18).map(f64::from).collect();
        assert_eq!(keypoints.shape(), &[2, 3, 2]);
        assert_eq!(
            keypoints.as_f64_view().unwrap().as_slice().unwrap(),
            expected.as_slice()
        );
    }
}

#[test]
fn a_list_shape_other_than_the_declared_one_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let batch = stored_batch(&dir);
    let values = |len: usize| -> ArrayRef { Arc::new(Float64Array::from(vec![0.0; len])) };
    let columns = [
        list_of(list_of(values(N_ROWS * 6), 3, None), 2, None),
        list_of(values(N_ROWS * 6), 6, None),
        list_of(list_of(values(N_ROWS * 2), 1, None), 2, None),
        values(N_ROWS),
    ];
    for column in columns {
        let path = write_with_array(&dir, &batch, "keypoints", column);
        assert_invalid_metadata(&path, "keypoints");
    }
}

#[test]
fn an_element_type_other_than_the_declared_one_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let batch = stored_batch(&dir);
    let labels: DictionaryArray<UInt8Type> = ["left", "right", "left", "right", "left"]
        .into_iter()
        .collect();
    let strings = StringArray::from(vec!["left"; 5]);
    let columns: [(&str, ArrayRef); 3] = [
        ("side", Arc::new(labels)),
        ("side", Arc::new(strings)),
        ("x", Arc::new(Int64Array::from(vec![1, 2, 3, 4, 5]))),
    ];
    for (name, column) in columns {
        assert_invalid_metadata(&write_with_array(&dir, &batch, name, column), name);
    }
}

fn footer_range(bytes: &[u8]) -> Range<usize> {
    let trailer = bytes.len() - 10;
    let footer_len = read_footer_length(bytes[trailer..].try_into().unwrap()).unwrap();
    trailer - footer_len..trailer
}

/// Declare the schema in the footer of `bytes` big-endian.
///
/// The writer leaves the field at its default, which the table's layout record
/// marks with a zero offset. The offset is pointed at the length prefix of the
/// one-character column name, whose first two bytes read as the big-endian tag.
fn declare_big_endian(bytes: &mut [u8]) {
    let range = footer_range(bytes);
    let footer = &mut bytes[range];
    let table = {
        let footer = arrow::ipc::root_as_footer(footer).unwrap();
        footer.schema().unwrap()._tab.loc()
    };
    let to_layout = i32::from_le_bytes(footer[table..table + 4].try_into().unwrap());
    let slot = (table as i64 - i64::from(to_layout)) as usize + 4;
    assert_eq!(footer[slot..slot + 2], [0, 0]);
    let name = footer[table..]
        .windows(6)
        .position(|window| window == [1, 0, 0, 0, b'x', 0])
        .unwrap();
    footer[slot..slot + 2].copy_from_slice(&(name as u16).to_le_bytes());
    let footer = arrow::ipc::root_as_footer(footer).unwrap();
    assert_eq!(
        footer.schema().unwrap().endianness(),
        arrow::ipc::Endianness::Big
    );
}

#[test]
fn a_file_of_another_program_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let numbers: ArrayRef = Arc::new(Float64Array::from(vec![1.0]));
    let words: ArrayRef = Arc::new(StringArray::from(vec!["a"]));
    for (values, message) in [
        (
            numbers,
            "the metadata of column 'value' does not contain 'posture_dtype'; \
             only files that to_file has written can be read",
        ),
        (
            words,
            "column 'value' has the Arrow type Utf8; a store can contain float64, int64 and \
             uint8 values, and fixed-size lists of them",
        ),
    ] {
        let batch = RecordBatch::try_from_iter([("value", values)]).unwrap();
        let path = write_batches(&dir, &batch.schema(), &[batch]);
        for error in open_errors(&path) {
            assert_eq!(
                error,
                Error::InvalidMetadata(format!("cannot read '{}': {message}", path.display()))
            );
        }
    }
}

#[test]
fn a_byte_order_other_than_the_native_one_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let batch = stored_batch(&dir);
    let path = write_batches(&dir, &batch.schema(), &[batch]);
    let mut bytes = std::fs::read(&path).unwrap();
    declare_big_endian(&mut bytes);
    std::fs::write(&path, bytes).unwrap();
    assert_invalid_metadata(&path, "byte order");
}

/// The position in `bytes` of the 64-bit offset of the first record batch.
fn block_offset_position(bytes: &[u8]) -> usize {
    let footer = &bytes[footer_range(bytes)];
    let footer = arrow::ipc::root_as_footer(footer).unwrap();
    let blocks = footer.recordBatches().unwrap();
    blocks.bytes().as_ptr() as usize - bytes.as_ptr() as usize
}

#[test]
fn a_record_batch_outside_of_the_file_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let batch = stored_batch(&dir);
    let path = write_batches(&dir, &batch.schema(), &[batch]);
    let bytes = std::fs::read(&path).unwrap();
    let position = block_offset_position(&bytes);
    for offset in [bytes.len() as i64, i64::MAX, -1] {
        let mut corrupted = bytes.clone();
        corrupted[position..position + 8].copy_from_slice(&offset.to_le_bytes());
        std::fs::write(&path, corrupted).unwrap();
        for error in open_errors(&path) {
            assert!(
                matches!(&error, Error::ArrowError(text) if text.contains("outside of the file")),
                "{error:?}"
            );
        }
    }
}
