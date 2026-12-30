use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use arrow::array::{ArrayRef, FixedSizeListArray, Float64Array, Int64Array, UInt8Array};
use arrow::buffer::ScalarBuffer;
use arrow::datatypes::{DataType, Field, Schema as ArrowSchema};
use arrow::ipc::writer::FileWriter;
use arrow::record_batch::RecordBatch;

use crate::error::{Error, Result};
use crate::storage::replace_file::replace_file;
use crate::store::DataStore;
use crate::types::{Column, ColumnKey, ColumnShape, DType};

/// Solution for a file that this process has mapped.
const MAPPED_HINT: &str = "If the data come from this file, read it with mmap_threshold=None, \
                           which loads it completely into memory.";

/// Write a `DataStore` to an Arrow IPC file at `path`.
///
/// The columns may be mapped from the file that is replaced.
pub(crate) fn write_datastore(store: &DataStore, path: impl AsRef<Path>) -> Result<()> {
    let path = path.as_ref();
    write_columns(store, path).map_err(|err| err.of_writing(path))
}

fn write_columns(store: &DataStore, path: &Path) -> Result<()> {
    let keys = store.keys(); // sorted for deterministic order
    if keys.is_empty() {
        return Err(Error::Io(
            "the store does not contain data, add a column first".into(),
        ));
    }

    let mut fields = Vec::with_capacity(keys.len());
    let mut arrays: Vec<ArrayRef> = Vec::with_capacity(keys.len());

    for key in &keys {
        let col = store.column(key)?;
        let shape = store.schema().shape_for(key)?.clone();
        let field = build_field(key, col, &shape);
        let array = build_array(col, &shape);
        fields.push(field);
        arrays.push(array);
    }

    let schema_metadata = store.extra_metadata().clone();
    let schema = ArrowSchema::new_with_metadata(fields, schema_metadata);
    let batch = RecordBatch::try_new(Arc::new(schema), arrays)?;

    replace_file(path, Some(MAPPED_HINT), |file| {
        let mut writer = FileWriter::try_new(file, batch.schema_ref())?;
        writer.write(&batch)?;
        Ok(writer.finish()?)
    })
}

// ---------------------------------------------------------------------------
// Field construction
// ---------------------------------------------------------------------------

/// Build an Arrow `Field` for a column, including per-column metadata.
fn build_field(key: &ColumnKey, col: &Column, shape: &ColumnShape) -> Field {
    let mut metadata = HashMap::new();

    // posture_dtype
    let dtype_str = match col {
        Column::F64(_) => "F64",
        Column::I64(_) => "I64",
        Column::Categorical { .. } => "Categorical",
    };
    metadata.insert("posture_dtype".to_string(), dtype_str.to_string());

    // column_shape — trailing dims as JSON array
    let trailing = shape.trailing_dims();
    let shape_json = format!(
        "[{}]",
        trailing
            .iter()
            .map(|d| d.to_string())
            .collect::<Vec<_>>()
            .join(",")
    );
    metadata.insert("column_shape".to_string(), shape_json);

    // categories for categorical columns
    if let Column::Categorical { dtype, .. } = col {
        let cats: Vec<String> = dtype
            .categories()
            .iter()
            .map(|c| format!("\"{}\"", c.replace('\\', "\\\\").replace('"', "\\\"")))
            .collect();
        metadata.insert("categories".to_string(), format!("[{}]", cats.join(",")));
    }

    let arrow_dtype = build_arrow_dtype(col, trailing);
    Field::new(key.as_str(), arrow_dtype, false).with_metadata(metadata)
}

/// Determine the Arrow DataType for a column, nesting FixedSizeList for N-D shapes.
fn build_arrow_dtype(col: &Column, trailing_dims: &[usize]) -> DataType {
    wrap_in_fixed_size_lists(leaf_arrow_dtype(&col.dtype()), trailing_dims)
}

/// The Arrow DataType that stores the values of a column.
pub(super) fn leaf_arrow_dtype(dtype: &DType) -> DataType {
    match dtype {
        DType::F64 => DataType::Float64,
        DType::I64 => DataType::Int64,
        DType::Categorical(_) => DataType::UInt8,
    }
}

/// Wrap a leaf DataType in nested FixedSizeList from innermost dimension outward.
fn wrap_in_fixed_size_lists(leaf: DataType, trailing_dims: &[usize]) -> DataType {
    let mut current = leaf;
    for &dim_size in trailing_dims.iter().rev() {
        let inner_field = Arc::new(Field::new("item", current, false));
        current = DataType::FixedSizeList(inner_field, dim_size as i32);
    }
    current
}

// ---------------------------------------------------------------------------
// Array construction
// ---------------------------------------------------------------------------

/// Convert a `Column` to an Arrow `ArrayRef`, wrapping in FixedSizeList for N-D shapes.
fn build_array(col: &Column, shape: &ColumnShape) -> ArrayRef {
    let trailing = shape.trailing_dims();

    match col {
        Column::F64(data) => {
            let leaf: ArrayRef = match data.try_arrow_buffer() {
                Some(buf) => {
                    let n = data.view().len();
                    Arc::new(Float64Array::new(ScalarBuffer::new(buf, 0, n), None))
                }
                None => {
                    let flat: Vec<f64> = data.view().iter().copied().collect();
                    Arc::new(Float64Array::from(flat))
                }
            };
            wrap_array_in_fixed_size_lists(leaf, trailing)
        }
        Column::I64(data) => {
            let leaf: ArrayRef = match data.try_arrow_buffer() {
                Some(buf) => {
                    let n = data.view().len();
                    Arc::new(Int64Array::new(ScalarBuffer::new(buf, 0, n), None))
                }
                None => {
                    let flat: Vec<i64> = data.view().iter().copied().collect();
                    Arc::new(Int64Array::from(flat))
                }
            };
            wrap_array_in_fixed_size_lists(leaf, trailing)
        }
        Column::Categorical { codes, .. } => {
            let leaf: ArrayRef = match codes.try_arrow_buffer() {
                Some(buf) => {
                    let n = codes.view().len();
                    Arc::new(UInt8Array::new(ScalarBuffer::new(buf, 0, n), None))
                }
                None => {
                    let flat: Vec<u8> = codes.view().iter().copied().collect();
                    Arc::new(UInt8Array::from(flat))
                }
            };
            wrap_array_in_fixed_size_lists(leaf, trailing)
        }
    }
}

/// Wrap a flat Arrow array in nested FixedSizeList from innermost dimension outward.
fn wrap_array_in_fixed_size_lists(flat_values: ArrayRef, trailing_dims: &[usize]) -> ArrayRef {
    if trailing_dims.is_empty() {
        return flat_values;
    }

    let mut current = flat_values;
    for &dim_size in trailing_dims.iter().rev() {
        let inner_field = Arc::new(Field::new("item", current.data_type().clone(), false));
        current = Arc::new(FixedSizeListArray::new(
            inner_field,
            dim_size as i32,
            current,
            None,
        ));
    }
    current
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::Schema;
    use crate::storage::arrow_backed_array::ArrowBackedArray;
    use arrow::buffer::Buffer;
    use ndarray::IxDyn;

    /// A column-major numpy view arrives as non-row-major strides over a buffer
    /// that holds every element.
    #[test]
    fn column_major_column_persists_its_own_values() {
        let values: Vec<f64> = (0..12).map(|i| i as f64).collect();
        let buffer = Buffer::from_vec(values);
        let ptr = buffer.as_ptr() as *const f64;
        let column = Column::F64(ArrowBackedArray::from_parts(
            Arc::new(buffer),
            ptr,
            IxDyn(&[6, 2]),
            IxDyn(&[1, 6]),
            false,
        ));
        let schema = Arc::new(
            Schema::new()
                .column("kp", DType::F64, ColumnShape::Fixed(vec![2]))
                .unwrap(),
        );
        let store = DataStore::new(schema).with_column("kp", column).unwrap();

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("column_major.arrow");
        store.to_file(&path).unwrap();
        let loaded = DataStore::from_file(&path, Default::default()).unwrap();

        let view = loaded
            .column(&ColumnKey::new("kp"))
            .unwrap()
            .as_f64_view()
            .unwrap();
        assert_eq!(
            view.as_slice().unwrap(),
            &[0.0, 6.0, 1.0, 7.0, 2.0, 8.0, 3.0, 9.0, 4.0, 10.0, 5.0, 11.0]
        );
    }

    #[test]
    fn wrap_in_fixed_size_lists_scalar_returns_leaf() {
        let dt = wrap_in_fixed_size_lists(DataType::Float64, &[]);
        assert_eq!(dt, DataType::Float64);
    }

    #[test]
    fn wrap_in_fixed_size_lists_1d() {
        let dt = wrap_in_fixed_size_lists(DataType::Float64, &[3]);
        match dt {
            DataType::FixedSizeList(field, size) => {
                assert_eq!(size, 3);
                assert_eq!(*field.data_type(), DataType::Float64);
            }
            other => panic!("expected FixedSizeList, got {other:?}"),
        }
    }

    #[test]
    fn wrap_in_fixed_size_lists_2d() {
        let dt = wrap_in_fixed_size_lists(DataType::Float64, &[3, 2]);
        match &dt {
            DataType::FixedSizeList(outer_field, outer_size) => {
                assert_eq!(*outer_size, 3);
                match outer_field.data_type() {
                    DataType::FixedSizeList(inner_field, inner_size) => {
                        assert_eq!(*inner_size, 2);
                        assert_eq!(*inner_field.data_type(), DataType::Float64);
                    }
                    other => panic!("expected inner FixedSizeList, got {other:?}"),
                }
            }
            other => panic!("expected outer FixedSizeList, got {other:?}"),
        }
    }
}
