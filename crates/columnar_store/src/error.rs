use std::fmt;
use std::path::Path;

use crate::types::{ColumnKey, DType, DiscreteDType};

/// Render a shape the way numpy writes it: `()`, `(2,)`, `(2, 3)`.
pub fn fmt_shape(dims: &[usize]) -> String {
    match dims {
        [] => "()".to_string(),
        [only] => format!("({only},)"),
        _ => {
            let joined: Vec<String> = dims.iter().map(usize::to_string).collect();
            format!("({})", joined.join(", "))
        }
    }
}

/// Names as a message lists them, `'a', 'b'`, with the number of the others after ten.
pub fn fmt_names(names: &[impl fmt::Display]) -> String {
    const LISTED: usize = 10;
    let quoted: Vec<String> = names
        .iter()
        .take(LISTED)
        .map(|name| format!("'{name}'"))
        .collect();
    let listed = quoted.join(", ");
    match names.len().saturating_sub(LISTED) {
        0 => listed,
        1 => format!("{listed} and 1 other"),
        others => format!("{listed} and {others} others"),
    }
}

/// The message for a label that is not one of `categories`.
pub fn fmt_unknown_category(label: &str, categories: &[String]) -> String {
    let allowed = match categories {
        [] => "the list of categories is empty".to_string(),
        _ => format!("the categories are {}", fmt_names(categories)),
    };
    format!("'{label}' is no category; {allowed}")
}

/// The result of looking up a column by a name that is not there.
#[derive(Clone, Debug, PartialEq)]
pub struct MissingColumn {
    pub key: ColumnKey,
    /// What was searched, as the message calls it, for example `store`.
    pub owner: &'static str,
    /// Whether the schema declares the column. Then only its data is missing.
    pub declared: bool,
    /// The columns that `owner` has.
    pub columns: Vec<ColumnKey>,
}

impl MissingColumn {
    /// The name of the column.
    pub fn as_str(&self) -> &str {
        self.key.as_str()
    }
}

impl fmt::Display for MissingColumn {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self {
            key,
            owner,
            declared,
            columns,
        } = self;
        if *declared {
            write!(f, "no data for column '{key}', which the schema declares")?;
        } else {
            write!(f, "no column '{key}'")?;
        }
        match columns.len() {
            0 => write!(f, "; the {owner} is empty"),
            1 => write!(f, "; the {owner} has the column {}", fmt_names(columns)),
            _ => write!(f, "; the {owner} has the columns {}", fmt_names(columns)),
        }
    }
}

/// A column that two schemas do not both declare in the same way. The pairs belong
/// to the first and the second schema.
#[derive(Clone, Debug, PartialEq)]
pub enum SchemaDifference {
    OnlyInFirst(ColumnKey),
    OnlyInSecond(ColumnKey),
    DType {
        key: ColumnKey,
        dtypes: [DType; 2],
    },
    Shape {
        key: ColumnKey,
        shapes: [Vec<usize>; 2],
    },
}

impl SchemaDifference {
    /// The difference as a message says it, for example `column 'x' has dtype int64 in
    /// the schema and float64 in the view`. `places` are the names of the two schemas.
    pub fn describe(&self, places: [&str; 2]) -> String {
        let [first, second] = places;
        match self {
            SchemaDifference::OnlyInFirst(key) => {
                format!("column '{key}' is in {first} and not in {second}")
            }
            SchemaDifference::OnlyInSecond(key) => {
                format!("column '{key}' is in {second} and not in {first}")
            }
            SchemaDifference::DType { key, dtypes } => {
                let [dtype, other] = dtypes;
                describe_dtypes(key, [(first, dtype), (second, other)])
            }
            SchemaDifference::Shape { key, shapes } => {
                let [shape, other] = shapes.each_ref().map(|shape| fmt_shape(shape));
                format!(
                    "column '{key}' has the trailing shape {shape} in {first} and {other} in {second}"
                )
            }
        }
    }
}

/// How the dtypes of a column differ in two places.
fn describe_dtypes(
    key: &ColumnKey,
    [(place, dtype), (other_place, other)]: [(&str, &DType); 2],
) -> String {
    if let (DType::Categorical(dtype), DType::Categorical(other)) = (dtype, other)
        && let Some((code, categories)) = dtype.first_difference(other)
    {
        let [category, other] = categories.map(|category| match category {
            Some(label) => format!("'{label}'"),
            None => "no category".to_string(),
        });
        return format!(
            "column '{key}' has other categories: code {code} stands for {category} in {place} \
             and for {other} in {other_place}"
        );
    }
    format!(
        "column '{key}' has dtype {} in {place} and {} in {other_place}",
        dtype.name(),
        other.name()
    )
}

/// All errors produced by this crate.
#[derive(Clone, Debug, PartialEq)]
pub enum Error {
    /// A column that is not in a schema, or a column without data.
    MissingKey(MissingColumn),
    /// Data without one value for each row. `data` names it for the message.
    LengthMismatch {
        data: String,
        expected: usize,
        got: usize,
    },
    /// No item to concatenate.
    Empty,
    /// Type mismatch when accessing a column. `key` is `None` for a column that
    /// is not part of a store.
    TypeMismatch {
        key: Option<ColumnKey>,
        expected: DType,
        got: DType,
    },
    /// The index of a row that is not there.
    IndexOutOfBounds { index: usize, len: usize },
    /// The stop of a row range lies after the last row.
    StopOutOfBounds { stop: usize, len: usize },
    /// A row of an inner view that is not in the outer one. `row` counts the rows
    /// of the store.
    RowNotInView { row: usize },
    /// The start of a row range lies after its stop.
    ReversedRange { start: usize, stop: usize },
    /// Shape mismatch between expected and actual column shape.
    ShapeMismatch {
        key: ColumnKey,
        expected: Vec<usize>,
        actual: Vec<usize>,
    },
    /// DType mismatch between schema expectation and actual column.
    DTypeMismatch {
        key: ColumnKey,
        expected: DType,
        actual: DType,
    },
    /// Duplicate column key in schema.
    DuplicateColumn(ColumnKey),
    /// Stores with different schemas to concatenate. `item` is the position of the
    /// store that differs from the first one.
    SchemaMismatch {
        difference: SchemaDifference,
        item: usize,
    },
    /// Too many categories for a categorical column (max 256).
    TooManyCategories { count: usize, max: usize },
    /// Duplicate category in categorical definition.
    DuplicateCategory(String),
    /// Unknown category string when encoding.
    UnknownCategory(String),
    /// CategoricalDtype mismatch during concatenation.
    CategoricalDtypeMismatch { column: ColumnKey },
    /// Expected a Categorical column but got a different type. `key` is as in
    /// [`Error::TypeMismatch`].
    ExpectedCategorical { key: Option<ColumnKey>, got: DType },
    /// ArrayView parameter is not contiguous in memory.
    NonContiguousArray,
    /// A dtype is not discrete where a discrete key is required.
    /// `key` is `None` for low-level conversions with no column context.
    NotDiscrete { key: Option<ColumnKey>, got: DType },
    /// A column is not scalar where a scalar discrete key is required.
    NonScalarKeyColumn { key: ColumnKey },
    /// A column slice with trailing dimensions where one value per row is required.
    /// `key` is `None` for slice-level reads with no column context.
    NonScalarSlice {
        key: Option<ColumnKey>,
        shape: Vec<usize>,
    },
    /// New schema is not a superset of the existing schema. The existing schema is
    /// the first one of `difference`.
    SchemaNotSuperset { difference: SchemaDifference },
    /// Groups are not contiguous (data not sorted by group keys). `group` is the
    /// first one with rows in two places, as [`Schema::describe_group`] names it.
    ///
    /// [`Schema::describe_group`]: crate::Schema::describe_group
    NotSortedByGroup { group: String },
    /// A categorical code exceeds the valid range for its dtype.
    InvalidCategoricalCode {
        key: Option<ColumnKey>,
        code: u8,
        /// The number of categories.
        categories: usize,
    },
    /// I/O error, as the text of the message to preserve Clone + PartialEq.
    Io(String),
    /// Arrow serialization/deserialization error.
    ArrowError(String),
    /// Invalid or missing metadata in Arrow IPC file.
    InvalidMetadata(String),
    /// An Arrow IPC file does not hold its rows in exactly one record batch.
    RecordBatchCount { count: usize },
    /// A column of an Arrow IPC file holds null values.
    NullValues { column: ColumnKey },
    /// ColumnBuffer push would exceed capacity.
    BufferFull {
        /// The unit of the numbers, `rows` or `values`.
        unit: &'static str,
        written: usize,
        capacity: usize,
        requested: usize,
    },
    /// ColumnBuffer::finish called before fully written.
    BufferIncomplete {
        /// As in [`Error::BufferFull`].
        unit: &'static str,
        written: usize,
        capacity: usize,
    },
    /// A DiscreteScalar variant did not match the target DiscreteDType.
    DiscreteScalarMismatch { expected: DiscreteDType },
    /// Shape product does not match buffer capacity in finish().
    ShapeProductMismatch {
        shape_product: usize,
        capacity: usize,
    },
    /// A buffer of this shape needs more memory than the machine can provide.
    ShapeTooLarge { shape: Vec<usize> },
    /// Attempted mutable access to a shared-backed ColumnBuffer.
    SharedBufferMutation,
    /// Outer and inner view belong to different stores.
    StoreMismatch,
}

/// The message of a file that cannot be read.
pub fn cannot_read(path: &Path, cause: impl fmt::Display) -> String {
    format!("cannot read '{}': {cause}", path.display())
}

/// The message of a file that cannot be written.
pub fn cannot_write(path: &Path, cause: impl fmt::Display) -> String {
    format!("cannot write '{}': {cause}", path.display())
}

impl Error {
    /// Name the file in an error of reading it.
    pub(crate) fn of_reading(self, path: &Path) -> Self {
        match self {
            Error::Io(cause) => Error::Io(cannot_read(path, cause)),
            Error::ArrowError(cause) => Error::ArrowError(cannot_read(
                path,
                format!("the file is not a valid Arrow IPC file ({cause})"),
            )),
            Error::InvalidMetadata(cause) => Error::InvalidMetadata(cannot_read(path, cause)),
            other => other,
        }
    }

    /// Name the file in an error of writing it.
    pub(crate) fn of_writing(self, path: &Path) -> Self {
        match self {
            Error::Io(cause) => Error::Io(cannot_write(path, cause)),
            Error::ArrowError(cause) => Error::ArrowError(cannot_write(path, cause)),
            other => other,
        }
    }

    /// Name the column in an error of its data.
    pub(crate) fn of_column(self, column: &ColumnKey) -> Self {
        let key = Some(column.clone());
        match self {
            Error::TypeMismatch { expected, got, .. } => Error::TypeMismatch { key, expected, got },
            Error::ExpectedCategorical { got, .. } => Error::ExpectedCategorical { key, got },
            Error::NonScalarSlice { shape, .. } => Error::NonScalarSlice { key, shape },
            Error::InvalidCategoricalCode {
                code, categories, ..
            } => Error::InvalidCategoricalCode {
                key,
                code,
                categories,
            },
            other => other,
        }
    }
}

fn fmt_rows(count: usize) -> String {
    match count {
        1 => "1 row".to_string(),
        _ => format!("{count} rows"),
    }
}

/// The class of a dtype in the Python package.
fn dtype_class(dtype: &DType) -> &'static str {
    match dtype {
        DType::F64 => "FloatDType",
        DType::I64 => "IntDType",
        DType::Categorical(_) => "CategoricalDType",
    }
}

fn write_unexpected_dtype(
    f: &mut fmt::Formatter<'_>,
    key: Option<&ColumnKey>,
    expected: &str,
    got: &DType,
) -> fmt::Result {
    match key {
        Some(key) => write!(f, "column '{key}'")?,
        None => write!(f, "the column")?,
    }
    write!(f, " has dtype {}, expected {expected}", got.name())
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::MissingKey(missing) => write!(f, "{missing}"),
            Error::LengthMismatch {
                data,
                expected,
                got,
            } => write!(
                f,
                "{data} has length {got}, expected {expected}, one value for each row"
            ),
            Error::Empty => write!(
                f,
                "cannot concatenate an empty list, pass at least one item"
            ),
            Error::TypeMismatch { key, expected, got } => {
                write_unexpected_dtype(f, key.as_ref(), expected.name(), got)
            }
            Error::IndexOutOfBounds { index, len } => {
                write!(f, "index {index} is out of range for {}", fmt_rows(*len))?;
                match len.checked_sub(1) {
                    Some(last) => write!(f, "; the last row has the index {last}"),
                    None => Ok(()),
                }
            }
            Error::StopOutOfBounds { stop, len } => write!(
                f,
                "stop {stop} is out of range for {}; it can be at most {len}",
                fmt_rows(*len)
            ),
            Error::RowNotInView { row } => write!(
                f,
                "inner contains row {row} of the store, which is not in this view"
            ),
            Error::ReversedRange { start, stop } => {
                write!(f, "range start {start} is greater than its stop {stop}")
            }
            Error::ShapeMismatch {
                key,
                expected,
                actual,
            } => {
                write!(
                    f,
                    "shape mismatch for column {key}: expected {}, got {}",
                    fmt_shape(expected),
                    fmt_shape(actual)
                )
            }
            Error::DTypeMismatch {
                key,
                expected,
                actual,
            } => {
                let places = [("the schema", expected), ("the data", actual)];
                write!(f, "{}", describe_dtypes(key, places))
            }
            Error::DuplicateColumn(key) => write!(f, "duplicate column: {key}"),
            Error::SchemaMismatch { difference, item } => write!(
                f,
                "cannot concatenate items with different columns: {}",
                difference.describe(["item 0", &format!("item {item}")])
            ),
            Error::TooManyCategories { count, max } => {
                write!(f, "too many categories: {count} exceeds maximum {max}")
            }
            Error::DuplicateCategory(cat) => write!(f, "duplicate category: {cat}"),
            Error::UnknownCategory(value) => write!(f, "unknown category: '{value}'"),
            Error::CategoricalDtypeMismatch { column } => {
                write!(f, "categorical dtype mismatch for column {column}")
            }
            Error::ExpectedCategorical { key, got } => {
                write_unexpected_dtype(f, key.as_ref(), "categorical", got)
            }
            Error::NonContiguousArray => {
                write!(f, "array view is not contiguous in memory")
            }
            Error::NotDiscrete { key, got } => match key {
                Some(key) => write!(
                    f,
                    "column '{key}' has dtype {}; a discrete dtype (IntDType or CategoricalDType) is required",
                    dtype_class(got)
                ),
                None => write!(
                    f,
                    "{} is not a discrete dtype; a discrete dtype (IntDType or CategoricalDType) is required",
                    dtype_class(got)
                ),
            },
            Error::NonScalarKeyColumn { key } => write!(
                f,
                "column '{key}' is not a scalar column; a discrete scalar column is required as a partition key"
            ),
            Error::NonScalarSlice { key, shape } => match key {
                Some(key) => write!(
                    f,
                    "column {key} has shape {}; reading one value per row requires a scalar (1D) column",
                    fmt_shape(shape)
                ),
                None => write!(
                    f,
                    "column slice has shape {}; reading one value per row requires a scalar (1D) column",
                    fmt_shape(shape)
                ),
            },
            Error::SchemaNotSuperset { difference } => write!(
                f,
                "the new schema must declare every column of the present one: {}",
                difference.describe(["the present schema", "the new one"])
            ),
            Error::NotSortedByGroup { group } => {
                write!(
                    f,
                    "the rows of {group} are not next to each other; sort the rows by these \
                     columns first, or call partition_by, which accepts rows in any order"
                )
            }
            Error::InvalidCategoricalCode {
                key,
                code,
                categories,
            } => {
                if let Some(key) = key {
                    write!(f, "column '{key}': ")?;
                }
                write!(f, "categorical code {code} is not valid; ")?;
                match categories {
                    0 => write!(f, "the list of categories is empty"),
                    1 => write!(f, "the only valid code is 0"),
                    _ => write!(f, "valid codes are 0 to {}", categories - 1),
                }
            }
            Error::Io(msg) | Error::ArrowError(msg) | Error::InvalidMetadata(msg) => {
                write!(f, "{msg}")
            }
            Error::RecordBatchCount { count } => write!(
                f,
                "the file holds {count} record batches; a store is read from exactly one, write all rows as one batch"
            ),
            Error::NullValues { column } => write!(
                f,
                "column {column} holds null values, which a store cannot represent; fill or drop them before writing the file"
            ),
            Error::BufferFull {
                unit,
                written,
                capacity,
                requested,
            } => write!(
                f,
                "buffer full: {written} of {capacity} {unit} written, cannot add {requested} more"
            ),
            Error::BufferIncomplete {
                unit,
                written,
                capacity,
            } => write!(
                f,
                "buffer incomplete: {written} of {capacity} {unit} written"
            ),
            Error::ShapeProductMismatch {
                shape_product,
                capacity,
            } => {
                write!(
                    f,
                    "shape product {shape_product} does not match buffer capacity {capacity}"
                )
            }
            Error::DiscreteScalarMismatch { expected } => {
                write!(
                    f,
                    "discrete scalar variant does not match expected {expected:?}"
                )
            }
            Error::ShapeTooLarge { shape } => {
                write!(f, "a buffer of shape {} is too large", fmt_shape(shape))
            }
            Error::SharedBufferMutation => {
                write!(f, "cannot mutate a shared-backed buffer (from_arc_array)")
            }
            Error::StoreMismatch => {
                write!(
                    f,
                    "inner is a view of another store; both views must belong to one store"
                )
            }
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(err: std::io::Error) -> Self {
        Error::Io(err.to_string())
    }
}

impl From<arrow::error::ArrowError> for Error {
    fn from(err: arrow::error::ArrowError) -> Self {
        Error::ArrowError(err.to_string())
    }
}

/// Crate-level result alias.
pub type Result<T> = std::result::Result<T, Error>;

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::categorical::CategoricalDtype;

    #[test]
    fn error_display_type_mismatch() {
        let of_key = |key| Error::TypeMismatch {
            key,
            expected: DType::F64,
            got: DType::I64,
        };
        assert_eq!(
            of_key(Some(ColumnKey::new("speed"))).to_string(),
            "column 'speed' has dtype int64, expected float64"
        );
        assert_eq!(
            of_key(None).to_string(),
            "the column has dtype int64, expected float64"
        );
    }

    #[test]
    fn error_display_dtype_mismatch() {
        let categorical = |labels: &[&str]| {
            let labels = labels.iter().map(ToString::to_string).collect();
            DType::Categorical(Arc::new(CategoricalDtype::new(labels).unwrap()))
        };
        for (expected, actual, message) in [
            (
                DType::I64,
                DType::F64,
                "column 'side' has dtype int64 in the schema and float64 in the data",
            ),
            (
                DType::I64,
                categorical(&["a"]),
                "column 'side' has dtype int64 in the schema and categorical in the data",
            ),
            (
                categorical(&["a", "b"]),
                categorical(&["a", "z"]),
                "column 'side' has other categories: code 1 stands for 'b' in the schema \
                 and for 'z' in the data",
            ),
            (
                categorical(&["a", "b", "c"]),
                categorical(&["a", "b"]),
                "column 'side' has other categories: code 2 stands for 'c' in the schema \
                 and for no category in the data",
            ),
        ] {
            let err = Error::DTypeMismatch {
                key: ColumnKey::new("side"),
                expected,
                actual,
            };
            assert_eq!(err.to_string(), message);
        }
    }

    #[test]
    fn error_implements_std_error() {
        let err = Error::Empty;
        let _: &dyn std::error::Error = &err;
    }

    #[test]
    fn error_is_clone_and_debug() {
        let err = Error::Empty;
        let err2 = err.clone();
        assert_eq!(err, err2);
        let _ = format!("{err:?}");
    }

    #[test]
    fn error_display_too_many_categories() {
        let err = Error::TooManyCategories {
            count: 300,
            max: 256,
        };
        assert!(err.to_string().contains("300"));
        assert!(err.to_string().contains("256"));
    }

    #[test]
    fn error_display_duplicate_category() {
        let err = Error::DuplicateCategory("foo".into());
        assert!(err.to_string().contains("foo"));
    }

    #[test]
    fn error_display_unknown_category() {
        let err = Error::UnknownCategory("bar".into());
        assert!(err.to_string().contains("bar"));
    }

    #[test]
    fn error_display_expected_categorical() {
        let err = Error::ExpectedCategorical {
            key: Some(ColumnKey::new("side")),
            got: DType::F64,
        };
        assert_eq!(
            err.to_string(),
            "column 'side' has dtype float64, expected categorical"
        );
    }

    #[test]
    fn error_display_not_discrete_with_key() {
        let err = Error::NotDiscrete {
            key: Some(ColumnKey::new("phase")),
            got: DType::F64,
        };
        assert_eq!(
            err.to_string(),
            "column 'phase' has dtype FloatDType; a discrete dtype (IntDType or \
             CategoricalDType) is required"
        );
    }

    #[test]
    fn error_display_not_discrete_without_key() {
        let err = Error::NotDiscrete {
            key: None,
            got: DType::F64,
        };
        assert_eq!(
            err.to_string(),
            "FloatDType is not a discrete dtype; a discrete dtype (IntDType or \
             CategoricalDType) is required"
        );
    }

    #[test]
    fn error_display_non_scalar_key_column() {
        let err = Error::NonScalarKeyColumn {
            key: ColumnKey::new("keypoints"),
        };
        assert_eq!(
            err.to_string(),
            "column 'keypoints' is not a scalar column; a discrete scalar column is \
             required as a partition key"
        );
    }

    #[test]
    fn error_display_non_scalar_slice_without_key() {
        let err = Error::NonScalarSlice {
            key: None,
            shape: vec![4, 3],
        };
        let msg = err.to_string();
        assert!(msg.contains("(4, 3)"));
        assert!(msg.contains("scalar"));
    }

    #[test]
    fn error_display_non_scalar_slice_with_key() {
        let err = Error::NonScalarSlice {
            key: Some(ColumnKey::new("keypoints")),
            shape: vec![4, 3],
        };
        let msg = err.to_string();
        assert!(msg.contains("keypoints"));
        assert!(msg.contains("(4, 3)"));
    }

    #[test]
    fn fmt_shape_writes_numpy_tuples() {
        assert_eq!(fmt_shape(&[]), "()");
        assert_eq!(fmt_shape(&[2]), "(2,)");
        assert_eq!(fmt_shape(&[2, 3]), "(2, 3)");
    }

    #[test]
    fn error_display_categorical_dtype_mismatch() {
        let err = Error::CategoricalDtypeMismatch {
            column: ColumnKey::new("side"),
        };
        assert!(err.to_string().contains("side"));
    }

    #[test]
    fn error_display_invalid_categorical_code() {
        let err = Error::InvalidCategoricalCode {
            key: None,
            code: 5,
            categories: 3,
        };
        assert_eq!(
            err.to_string(),
            "categorical code 5 is not valid; valid codes are 0 to 2"
        );
    }

    #[test]
    fn error_display_record_batch_count() {
        let msg = Error::RecordBatchCount { count: 3 }.to_string();
        assert!(msg.contains("3 record batches"));
        assert!(msg.contains("one batch"));
    }

    #[test]
    fn error_display_null_values() {
        let err = Error::NullValues {
            column: ColumnKey::new("x"),
        };
        assert!(err.to_string().starts_with("column x holds null values"));
    }

    #[test]
    fn error_display_shape_product_mismatch() {
        let err = Error::ShapeProductMismatch {
            shape_product: 30,
            capacity: 20,
        };
        let msg = err.to_string();
        assert!(msg.contains("30"));
        assert!(msg.contains("20"));
    }
}
