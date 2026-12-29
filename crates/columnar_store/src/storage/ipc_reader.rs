use std::collections::HashMap;
use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use arrow::array::{Array as ArrowArray, ArrayRef, FixedSizeListArray, PrimitiveArray};
use arrow::buffer::Buffer;
use arrow::datatypes::{DataType, Float64Type, Int64Type, Schema as ArrowSchema, UInt8Type};
use arrow::ipc::convert::fb_to_schema;
use arrow::ipc::reader::{FileDecoder, read_footer_length};
use arrow::ipc::{Block, FieldNode, Footer, Precision, root_as_footer, root_as_message};
use ndarray::IxDyn;

use crate::categorical::CategoricalDtype;
use crate::error::{Error, Result, fmt_shape};
use crate::schema::Schema;
use crate::storage::arrow_backed_array::{ArrowBackedArray, ArrowElement};
use crate::storage::ipc_writer::leaf_arrow_dtype;
use crate::storage::mmap_policy::MmapPolicy;
use crate::store::DataStore;
use crate::types::{Column, ColumnKey, ColumnShape, DType};

/// Options for reading an Arrow IPC file into a `DataStore`.
#[derive(Clone, Debug, Default)]
pub struct ReadOptions {
    /// Memory-mapping policy for numeric columns.
    pub mmap_policy: Option<MmapPolicy>,
}

/// Mmap the file at `path`.
///
/// The returned `Mmap` is the owner; callers parse the footer from it via
/// [`parse_store_file`].
fn mmap_file(path: &Path) -> Result<memmap2::Mmap> {
    let file = File::open(path)?;
    Ok(unsafe { memmap2::Mmap::map(&file)? })
}

/// The parsed footer of an Arrow IPC file that a store can represent.
struct StoreFile<'a> {
    footer: Footer<'a>,
    arrow_schema: ArrowSchema,
    schema: Schema,
}

/// Parse the footer of an IPC file and check that a store can represent it.
///
/// Every reader goes through this function. It refuses a file in a foreign byte
/// order, with more than one record batch, with columns stored in another
/// layout than their metadata declares, or with null values. A file that is not
/// a valid Arrow IPC file gives [`Error::ArrowError`]. Only the footer and the
/// header of the record batch are read.
fn parse_store_file(buf: &[u8]) -> Result<StoreFile<'_>> {
    let (body, trailer) = buf
        .split_last_chunk::<10>()
        .ok_or_else(|| Error::ArrowError("file too small for Arrow IPC".into()))?;
    let footer_len = read_footer_length(*trailer)?;
    let footer_start = body
        .len()
        .checked_sub(footer_len)
        .ok_or_else(|| Error::ArrowError("footer longer than the file".into()))?;
    let footer =
        root_as_footer(&body[footer_start..]).map_err(|e| Error::ArrowError(e.to_string()))?;
    let schema_fb = footer
        .schema()
        .ok_or_else(|| Error::ArrowError("no schema in footer".into()))?;
    if !schema_fb.endianness().equals_to_target_endianness() {
        return Err(Error::InvalidMetadata(
            "the byte order of the file is not the byte order of this machine".into(),
        ));
    }
    let count = footer.recordBatches().map_or(0, |blocks| blocks.len());
    if count > 1 {
        return Err(Error::RecordBatchCount { count });
    }

    check_stored_types(schema_fb)?;
    let arrow_schema = fb_to_schema(schema_fb);
    let schema = parse_schema_from_arrow(&arrow_schema)?;
    for block in footer.recordBatches().iter().flatten() {
        check_record_batch(buf, block, &arrow_schema, &schema)?;
    }
    Ok(StoreFile {
        footer,
        arrow_schema,
        schema,
    })
}

/// Refuse a column of a type that no store writes. `fb_to_schema` panics on the
/// types that it does not know.
fn check_stored_types(schema: arrow::ipc::Schema<'_>) -> Result<()> {
    let fields = schema
        .fields()
        .ok_or_else(|| Error::ArrowError("schema without fields".into()))?;
    match fields.iter().find(|field| !has_stored_type(*field)) {
        None => Ok(()),
        Some(field) => Err(Error::InvalidMetadata(format!(
            "column '{}' has the Arrow type {:?}; a store can contain float64, int64 and \
             uint8 values, and fixed-size lists of them",
            field.name().unwrap_or_default(),
            field.type_type(),
        ))),
    }
}

/// Whether `field` holds float64, int64 or uint8 values, or fixed-size lists of them.
fn has_stored_type(field: arrow::ipc::Field<'_>) -> bool {
    if field.name().is_none() || field.dictionary().is_some() {
        return false;
    }
    if let Some(float) = field.type_as_floating_point() {
        return float.precision() == Precision::DOUBLE;
    }
    if let Some(int) = field.type_as_int() {
        return matches!((int.bitWidth(), int.is_signed()), (64, true) | (8, false));
    }
    field.type_as_fixed_size_list().is_some()
        && field
            .children()
            .is_some_and(|items| items.len() == 1 && has_stored_type(items.get(0)))
}

/// The bytes `[offset, offset + len)` of `buf`.
fn section(buf: &[u8], offset: i64, len: i64) -> Result<&[u8]> {
    usize::try_from(offset)
        .ok()
        .zip(usize::try_from(len).ok())
        .and_then(|(offset, len)| buf.get(offset..offset.checked_add(len)?))
        .ok_or_else(|| Error::ArrowError("record batch outside of the file".into()))
}

/// Refuse a record batch that reaches outside of the file, or whose header
/// counts a null in any column.
///
/// The header lists one node per array, depth first: a column has one node for
/// each trailing dimension and one for its values.
fn check_record_batch(
    buf: &[u8],
    block: &Block,
    arrow_schema: &ArrowSchema,
    schema: &Schema,
) -> Result<()> {
    const CONTINUATION_MARKER: [u8; 4] = [0xff; 4];

    let header_len = i64::from(block.metaDataLength());
    let header = section(buf, block.offset(), header_len)?;
    let body = section(
        buf,
        block.offset().saturating_add(header_len),
        block.bodyLength(),
    )?;
    let prefix_len = if header.starts_with(&CONTINUATION_MARKER) {
        8
    } else {
        4
    };
    let message = root_as_message(header.get(prefix_len..).unwrap_or_default())
        .map_err(|e| Error::ArrowError(e.to_string()))?;
    let batch = message
        .header_as_record_batch()
        .ok_or_else(|| Error::ArrowError("record batch without a header".into()))?;
    for buffer in batch.buffers().iter().flatten() {
        section(body, buffer.offset(), buffer.length())?;
    }

    let nodes = batch
        .nodes()
        .ok_or_else(|| Error::ArrowError("record batch without arrays".into()))?;
    let mut nodes = nodes.iter();
    let mut n_buffers = 0;
    for field in arrow_schema.fields() {
        let column = ColumnKey::new(field.name().as_str());
        let dims = schema.shape_for(&column)?.trailing_dims();
        // A list multiplies the length by its size, a value takes up to 8 bytes.
        for factor in dims.iter().copied().chain([size_of::<f64>()]) {
            let is_valid = |node: &&FieldNode| {
                usize::try_from(node.length()).is_ok_and(|len| len.checked_mul(factor).is_some())
            };
            let node = nodes.next().filter(is_valid).ok_or_else(|| {
                Error::ArrowError(format!(
                    "no valid length for the arrays of column '{column}'"
                ))
            })?;
            if node.null_count() > 0 {
                return Err(Error::NullValues { column });
            }
        }
        // Every array has a validity buffer, and the innermost one has values.
        n_buffers += dims.len() + 2;
    }
    let is_complete = batch.buffers().is_some_and(|b| b.len() >= n_buffers);
    let has_views = batch.variadicBufferCounts().is_some_and(|c| !c.is_empty());
    if !is_complete || has_views {
        return Err(Error::ArrowError(
            "record batch with other buffers than its columns need".into(),
        ));
    }
    Ok(())
}

/// Read only the `Schema` and schema-level extra metadata from an Arrow IPC
/// file at `path`, without decoding the record batch.
///
/// Used to implement lightweight `Schema::from_file` constructors: callers
/// that need the schema but not the data can avoid paying for record-batch
/// decoding and mmap setup for column buffers.
pub(crate) fn read_schema_from_file(
    path: impl AsRef<Path>,
) -> Result<(Schema, HashMap<String, String>)> {
    let path = path.as_ref();
    let read = || {
        let mmap = mmap_file(path)?;
        let file = parse_store_file(&mmap)?;
        Ok((file.schema, file.arrow_schema.metadata))
    };
    read().map_err(|err: Error| err.of_reading(path))
}

/// Reconstruct a `Schema` from the per-field metadata of an Arrow schema.
///
/// A field has to store its values in the layout that its metadata declares.
fn parse_schema_from_arrow(arrow_schema: &ArrowSchema) -> Result<Schema> {
    let mut schema = Schema::new();
    for field in arrow_schema.fields() {
        let name = field.name();
        let meta = field.metadata();

        let entry = |entry: &str| {
            meta.get(entry).map(String::as_str).ok_or_else(|| {
                Error::InvalidMetadata(format!(
                    "the metadata of column '{name}' does not contain '{entry}'; \
                     only files that to_file has written can be read"
                ))
            })
        };

        let posture_dtype = entry("posture_dtype")?;
        let column_shape = parse_column_shape(entry("column_shape")?)?;

        let dtype = match posture_dtype {
            "F64" => DType::F64,
            "I64" => DType::I64,
            "Categorical" => {
                let cat_dtype = parse_categorical_dtype(entry("categories")?)?;
                DType::Categorical(Arc::new(cat_dtype))
            }
            other => {
                return Err(Error::InvalidMetadata(format!(
                    "column '{name}' has the unknown posture_dtype '{other}' in its metadata; \
                     allowed are 'F64', 'I64' and 'Categorical'"
                )));
            }
        };

        let declared = leaf_arrow_dtype(&dtype);
        let (stored_dims, stored) = split_fixed_size_lists(field.data_type());
        if *stored != declared || stored_dims != column_shape.trailing_dims() {
            return Err(Error::InvalidMetadata(format!(
                "column '{name}' is declared as {declared} values of shape {} per row, stored as {stored} values of shape {}",
                fmt_shape(column_shape.trailing_dims()),
                fmt_shape(&stored_dims),
            )));
        }

        schema = schema.column(name.as_str(), dtype, column_shape)?;
    }
    Ok(schema)
}

/// Split nested fixed-size lists into their sizes, outermost first, and the
/// type of their values.
fn split_fixed_size_lists(data_type: &DataType) -> (Vec<usize>, &DataType) {
    let mut dims = Vec::new();
    let mut current = data_type;
    while let DataType::FixedSizeList(item, size) = current {
        dims.push(*size as usize);
        current = item.data_type();
    }
    (dims, current)
}

/// Read a `DataStore` from an Arrow IPC file at `path`.
///
/// When `options.mmap_policy` is set and a numeric column's byte size exceeds
/// the policy threshold, the column's buffer references the mmap'd file
/// directly (zero-copy).  Otherwise data is copied to the heap.
pub(crate) fn read_datastore(
    path: impl AsRef<Path>,
    options: ReadOptions,
) -> Result<Arc<DataStore>> {
    let path = path.as_ref();
    read_columns(path, options).map_err(|err| err.of_reading(path))
}

fn read_columns(path: &Path, options: ReadOptions) -> Result<Arc<DataStore>> {
    // Mmap the file and wrap it in an Arrow Buffer so numeric columns can
    // reference the mmap'd bytes directly (zero-copy).
    let mmap = Arc::new(mmap_file(path)?);
    let buffer = unsafe {
        Buffer::from_custom_allocation(
            std::ptr::NonNull::new(mmap.as_ptr() as *mut u8).expect("mmap pointer is non-null"),
            mmap.len(),
            Arc::clone(&mmap) as Arc<dyn arrow::alloc::Allocation>,
        )
    };

    // The footer borrows from `buffer`, which lives until the end of this
    // function.
    let StoreFile {
        footer,
        arrow_schema,
        schema,
    } = parse_store_file(&buffer)?;
    let block = footer
        .recordBatches()
        .iter()
        .flatten()
        .next()
        .ok_or(Error::RecordBatchCount { count: 0 })?;

    let arrow_schema = Arc::new(arrow_schema);
    let decoder = FileDecoder::new(Arc::clone(&arrow_schema), footer.version());
    let block_len = block.bodyLength() as usize + block.metaDataLength() as usize;
    let data = buffer.slice_with_length(block.offset() as usize, block_len);
    let batch = decoder
        .read_record_batch(block, &data)?
        .ok_or_else(|| Error::ArrowError("failed to decode record batch".into()))?;

    // Collect any schema-level metadata into extra_metadata.
    let extra_metadata: HashMap<String, String> = arrow_schema.metadata().clone();

    // --- Reconstruct columns from the batch ---
    let n_rows = batch.num_rows();
    let mut all_columns: Vec<(ColumnKey, Column)> = Vec::with_capacity(arrow_schema.fields().len());

    for (field, array) in arrow_schema.fields().iter().zip(batch.columns()) {
        let key = ColumnKey::new(field.name().as_str());
        let trailing_dims = schema.shape_for(&key)?.trailing_dims();
        let policy = &options.mmap_policy;
        let column = match schema.dtype_for(&key)? {
            DType::F64 => reconstruct_f64(array, n_rows, trailing_dims, policy),
            DType::I64 => reconstruct_i64(array, n_rows, trailing_dims, policy),
            DType::Categorical(dtype) => {
                reconstruct_categorical(array, n_rows, trailing_dims, Arc::clone(dtype), policy)
            }
        }?;
        all_columns.push((key, column));
    }

    // Build the DataStore.
    let mut store = DataStore::new(Arc::new(schema));
    store = store.with_mmap_policy(options.mmap_policy.clone());
    store = store.with_extra_metadata(extra_metadata);
    for (key, column) in all_columns {
        store = store.with_column(key, column)?;
    }

    Ok(Arc::new(store))
}

// ---------------------------------------------------------------------------
// Column reconstruction
// ---------------------------------------------------------------------------

/// Unwrap nested FixedSizeList layers to reach the leaf array.
fn flatten_to_leaf(array: &ArrayRef) -> &ArrayRef {
    let mut current = array;
    while let Some(fsl) = current.as_any().downcast_ref::<FixedSizeListArray>() {
        current = fsl.values();
    }
    current
}

/// Reconstruct an ArrowBackedArray from an Arrow array column.
/// Generic over the Arrow primitive type — works for f64, i64, and u8.
fn reconstruct_numeric_inner<T>(
    array: &ArrayRef,
    n_rows: usize,
    trailing_dims: &[usize],
    mmap_policy: &Option<MmapPolicy>,
) -> Result<ArrowBackedArray<T::Native, IxDyn>>
where
    T: arrow::datatypes::ArrowPrimitiveType,
    T::Native: ArrowElement,
{
    let leaf = flatten_to_leaf(array);
    let typed_array = leaf
        .as_any()
        .downcast_ref::<PrimitiveArray<T>>()
        .expect("parse_store_file checks the element type of every column");

    let mut full_shape = vec![n_rows];
    full_shape.extend_from_slice(trailing_dims);

    let byte_size = full_shape.iter().product::<usize>() * std::mem::size_of::<T::Native>();
    let should_mmap = mmap_policy
        .as_ref()
        .map(|p| p.should_mmap(byte_size))
        .unwrap_or(false);

    if should_mmap {
        let data = typed_array.to_data();
        let arrow_buffer = data.buffers()[0].clone();
        Ok(ArrowBackedArray::from_arrow_buffer(
            arrow_buffer,
            IxDyn(&full_shape),
            true,
        ))
    } else {
        let mut buf = crate::storage::column_buffer::ColumnBuffer::new(&full_shape, None)?;
        // Arrow lets the values of a list column be longer than its rows need.
        buf.extend_from_slice(&typed_array.values()[..buf.remaining()])?;
        buf.finish(IxDyn(&full_shape))
    }
}

fn reconstruct_f64(
    array: &ArrayRef,
    n_rows: usize,
    trailing_dims: &[usize],
    mmap_policy: &Option<MmapPolicy>,
) -> Result<Column> {
    reconstruct_numeric_inner::<Float64Type>(array, n_rows, trailing_dims, mmap_policy)
        .map(Column::F64)
}

fn reconstruct_i64(
    array: &ArrayRef,
    n_rows: usize,
    trailing_dims: &[usize],
    mmap_policy: &Option<MmapPolicy>,
) -> Result<Column> {
    reconstruct_numeric_inner::<Int64Type>(array, n_rows, trailing_dims, mmap_policy)
        .map(Column::I64)
}

fn reconstruct_categorical(
    array: &ArrayRef,
    n_rows: usize,
    trailing_dims: &[usize],
    cat_dtype: Arc<CategoricalDtype>,
    mmap_policy: &Option<MmapPolicy>,
) -> Result<Column> {
    Ok(Column::Categorical {
        codes: reconstruct_numeric_inner::<UInt8Type>(array, n_rows, trailing_dims, mmap_policy)?,
        dtype: cat_dtype,
    })
}

// ---------------------------------------------------------------------------
// Metadata parsing
// ---------------------------------------------------------------------------

/// Parse `column_shape` JSON (e.g. `"[]"` or `"[3,2]"`) into a `ColumnShape`.
fn parse_column_shape(json: &str) -> Result<ColumnShape> {
    let trimmed = json.trim();
    let inner = trimmed
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .ok_or_else(|| Error::InvalidMetadata(format!("invalid column_shape JSON: '{json}'")))?;

    if inner.trim().is_empty() {
        return Ok(ColumnShape::Scalar);
    }

    inner
        .split(',')
        .map(|s| {
            s.trim().parse::<usize>().map_err(|_| {
                Error::InvalidMetadata(format!("invalid dimension in column_shape: '{s}'"))
            })
        })
        .collect::<Result<Vec<usize>>>()
        .map(ColumnShape::Fixed)
}

/// Parse `categories` JSON (e.g. `["left","right"]`) into a `CategoricalDtype`.
fn parse_categorical_dtype(json: &str) -> Result<CategoricalDtype> {
    let trimmed = json.trim();
    let inner = trimmed
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .ok_or_else(|| Error::InvalidMetadata(format!("invalid categories JSON: '{json}'")))?;

    if inner.trim().is_empty() {
        return CategoricalDtype::new(vec![]);
    }

    let mut categories = Vec::new();
    let mut chars = inner.chars().peekable();

    loop {
        // Skip whitespace
        while chars.peek() == Some(&' ') || chars.peek() == Some(&',') {
            chars.next();
        }
        if chars.peek().is_none() {
            break;
        }
        // Expect opening quote
        if chars.next() != Some('"') {
            return Err(Error::InvalidMetadata(format!(
                "expected '\"' in categories JSON: '{json}'"
            )));
        }
        let mut cat = String::new();
        loop {
            match chars.next() {
                Some('\\') => {
                    // Escaped character
                    match chars.next() {
                        Some('"') => cat.push('"'),
                        Some('\\') => cat.push('\\'),
                        Some(c) => {
                            cat.push('\\');
                            cat.push(c);
                        }
                        None => {
                            return Err(Error::InvalidMetadata(
                                "unterminated escape in categories".to_string(),
                            ));
                        }
                    }
                }
                Some('"') => break,
                Some(c) => cat.push(c),
                None => {
                    return Err(Error::InvalidMetadata(
                        "unterminated string in categories".to_string(),
                    ));
                }
            }
        }
        categories.push(cat);
    }

    CategoricalDtype::new(categories)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_column_shape_scalar() {
        assert_eq!(parse_column_shape("[]").unwrap(), ColumnShape::Scalar);
    }

    #[test]
    fn parse_column_shape_1d() {
        assert_eq!(
            parse_column_shape("[3]").unwrap(),
            ColumnShape::Fixed(vec![3])
        );
    }

    #[test]
    fn parse_column_shape_2d() {
        assert_eq!(
            parse_column_shape("[3,2]").unwrap(),
            ColumnShape::Fixed(vec![3, 2])
        );
    }

    #[test]
    fn parse_categorical_basic() {
        let dt = parse_categorical_dtype("[\"left\",\"right\"]").unwrap();
        assert_eq!(dt.categories(), &["left".to_string(), "right".to_string()]);
    }

    #[test]
    fn parse_categorical_with_escape() {
        let dt = parse_categorical_dtype("[\"a\\\"b\",\"c\\\\d\"]").unwrap();
        assert_eq!(dt.categories(), &["a\"b".to_string(), "c\\d".to_string()]);
    }

    #[test]
    fn flatten_to_leaf_returns_flat_array() {
        use arrow::array::Float64Array;
        use arrow::datatypes::{DataType, Field};

        let flat: ArrayRef = Arc::new(Float64Array::from(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]));
        let inner_field = Arc::new(Field::new("item", DataType::Float64, false));
        let fsl = Arc::new(FixedSizeListArray::new(inner_field, 3, flat, None)) as ArrayRef;

        let leaf = flatten_to_leaf(&fsl);
        let result = leaf
            .as_any()
            .downcast_ref::<Float64Array>()
            .expect("should be Float64Array");
        assert_eq!(result.len(), 6);
    }
}
