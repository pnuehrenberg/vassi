use std::fmt;

use columnar_store::{ColumnKey, DType, DiscreteScalar, MissingColumn, Schema, fmt_shape};

/// ` of actor 'mouse'` for the intervals of a group, and an empty string without one.
fn of_group(label: &Option<String>) -> String {
    label
        .as_ref()
        .map_or_else(String::new, |label| format!(" of {label}"))
}

/// A single CSV parse error occurrence, deduplicated by (column, detail).
#[derive(Clone, Debug)]
pub struct CsvParseDetail {
    /// First row (1-indexed) where this error occurred.
    pub row: usize,
    /// Column name.
    pub column: String,
    /// What went wrong.
    pub detail: String,
    /// Total number of rows with this same (column, detail) error.
    pub count: usize,
}

/// All errors produced by this crate.
#[derive(Clone, Debug)]
pub enum Error {
    /// Error of `columnar_store`.
    Data(columnar_store::Error),
    /// Interval has start > stop.
    InvalidDuration {
        row: usize,
        start: String,
        stop: String,
    },
    /// The intervals of a group are not sorted by start. `next_start`, in row
    /// `row + 1` of the group, is below `start`, in row `row`.
    UnsortedIntervals {
        row: usize,
        start: String,
        next_start: String,
        /// The group of the rows, as [`columnar_store::Schema::describe_group`] names it.
        label: Option<String>,
    },
    /// Two intervals overlap within a group. `row_a` and `row_b` count the rows of the
    /// sorted group.
    OverlappingIntervals {
        row_a: usize,
        row_b: usize,
        /// Start and stop of the two rows.
        bounds: Box<[(String, String); 2]>,
        /// The group of the rows, as [`columnar_store::Schema::describe_group`] names it.
        label: Option<String>,
    },
    /// Start and stop arrays have different lengths.
    LengthMismatch { start_len: usize, stop_len: usize },
    /// Column must be 1D Scalar shape.
    ColumnNotScalar {
        column: ColumnKey,
        shape: Vec<usize>,
    },
    /// Bounds given as a table need group_by columns to join on.
    PerGroupRequiresGroupBy,
    /// Two rows of a bounds table belong to the group of this name.
    DuplicateGroupKey(String),
    /// Uniform bounds have start > stop, or NaN in one of them.
    InvalidBounds { start: String, stop: String },
    /// A metadata column has no entry in ColumnDefaults.
    MissingDefault(ColumnKey),
    /// Priority column must be numeric (I64 or F64).
    InvalidPriorityColumn(ColumnKey),
    /// Priority column contains NaN. `row` is the first such row.
    NaNPriority { column: ColumnKey, row: usize },
    /// The value of an argument that belongs to a column of another DType. `argument`
    /// names the value for the message, for example `default`.
    ValueTypeMismatch {
        argument: &'static str,
        column: ColumnKey,
        expected: DType,
        got: DType,
    },
    /// A boundary that is not a multiple of the conversion factor given to quantize.
    PrecisionLoss { value: f64, factor: f64 },
    /// No conversion factor given to quantize, and none fits all boundaries.
    NoCommonStep,
    /// Conversion factor given to quantize or dequantize is not positive and
    /// finite.
    InvalidFactor(f64),
    /// A boundary divided by the conversion factor is outside the i64 range.
    QuantizedOutOfRange { value: f64, factor: f64 },
    /// Float bounds are not all integer-valued; cannot reinterpret on the
    /// integer timestamp grid without an explicit quantize factor.
    /// `value` is the first such bound.
    NonIntegerBounds { value: f64 },
    /// Float value contains infinity; use clip() to bound before quantize().
    NonFiniteValue,
    /// Start or stop contains NaN.
    NaNValue { row: usize },
    /// Categorical columns have incompatible dtypes across tables.
    IncompatibleCategoricalDtype { column: ColumnKey },
    /// A group-by column has another kind of values in the bounds table.
    GroupTypeMismatch {
        column: ColumnKey,
        table: DType,
        bounds: DType,
    },
    /// start/stop column has the wrong dtype for the table type.
    BoundColumnTypeMismatch {
        column: ColumnKey,
        expected: DType,
        got: DType,
    },
    /// I/O error (stringified because std::io::Error is not Clone).
    Io(String),
    /// The schema for a CSV file declares a column with several values per row.
    CsvTrailingShape {
        column: ColumnKey,
        shape: Vec<usize>,
    },
    /// CSV header does not match the expected schema.
    CsvHeader {
        missing: Vec<String>,
        extra: Vec<String>,
    },
    /// CSV content that cannot be split into one named field per column and row.
    CsvMalformed(String),
    /// Multiple CSV parse errors collected across all rows and columns.
    CsvParseErrors(Vec<CsvParseDetail>),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Data(e) => write!(f, "{e}"),
            Error::InvalidDuration { row, start, stop } => {
                write!(
                    f,
                    "the interval in row {row} starts at {start} and stops at {stop}; \
                     the start must not be after the stop"
                )
            }
            Error::OverlappingIntervals {
                row_a,
                row_b,
                bounds,
                label,
                ..
            } => {
                let [(start, stop), (other_start, other_stop)] = bounds.as_ref();
                let (rows, groups) = match label {
                    Some(_) => (
                        "group",
                        "add a column to group_by if they belong to different groups. \
                         If not, use the same group_by and call",
                    ),
                    None => (
                        "table",
                        "pass group_by if they belong to different groups. If not, call",
                    ),
                };
                write!(
                    f,
                    "overlapping intervals{} at rows {row_a},{row_b} of the sorted {rows}: \
                     {start} to {stop} and {other_start} to {other_stop}; {groups} \
                     QuantizedIntervalTable.resolve(priority_col) for different categories, or \
                     merge() for the same one, with the category column (if any) in condition",
                    of_group(label)
                )
            }
            Error::UnsortedIntervals {
                row,
                start,
                next_start,
                label,
                ..
            } => {
                let (rows, with_groups) = match label {
                    Some(_) => ("group", " with the same group_by"),
                    None => ("table", ""),
                };
                write!(
                    f,
                    "intervals{} are not sorted by start: row {row} of the {rows} starts at \
                     {start} and row {} at {next_start}; call sort(){with_groups} first, or call \
                     check() instead",
                    of_group(label),
                    row + 1
                )
            }
            Error::LengthMismatch {
                start_len,
                stop_len,
            } => {
                write!(
                    f,
                    "start and stop arrays have different lengths: {start_len} vs {stop_len}"
                )
            }
            Error::ColumnNotScalar { column, shape } => {
                write!(
                    f,
                    "column '{column}' has shape {}; an interval table needs one value per row",
                    fmt_shape(shape)
                )
            }
            Error::PerGroupRequiresGroupBy => {
                write!(f, "bounds given as a table require group_by")
            }
            Error::DuplicateGroupKey(key) => {
                write!(
                    f,
                    "the table of bounds has several rows for {key}; \
                     it must have one row for each group"
                )
            }
            Error::InvalidBounds { start, stop } => {
                write!(
                    f,
                    "invalid bounds: start={start} must be at most stop={stop}"
                )
            }
            Error::MissingDefault(key) => {
                write!(f, "missing default value for column '{key}'")
            }
            Error::InvalidPriorityColumn(key) => {
                write!(
                    f,
                    "priority column '{key}' must be {} or {}",
                    DType::I64.name(),
                    DType::F64.name()
                )
            }
            Error::NaNPriority { column, row } => {
                write!(f, "priority column '{column}' has NaN, first in row {row}")
            }
            Error::ValueTypeMismatch {
                argument,
                column,
                expected,
                got,
            } => {
                let expected = match expected {
                    DType::Categorical(_) => "a category label (str)",
                    number => number.name(),
                };
                write!(
                    f,
                    "{argument} for column '{column}' has wrong type: expected {expected}, got {}",
                    got.name()
                )
            }
            Error::PrecisionLoss { value, factor } => {
                write!(
                    f,
                    "boundary {value:?} is not a multiple of the conversion factor {factor:?}; \
                     round the boundaries to multiples of it first, or pass another factor"
                )
            }
            Error::NoCommonStep => {
                write!(
                    f,
                    "no common step found for the boundaries; pass a factor, or round them to a grid"
                )
            }
            Error::InvalidFactor(factor) => {
                write!(
                    f,
                    "conversion factor must be positive and finite, got {factor:?}"
                )
            }
            Error::QuantizedOutOfRange { value, factor } => {
                write!(
                    f,
                    "boundary {value:?} divided by the conversion factor {factor:?} does not fit in {}",
                    DType::I64.name()
                )
            }
            Error::NonIntegerBounds { value } => write!(
                f,
                "interval bounds are not all integer-valued, for example {value:?}; they must be \
                 integer timestamps. For bounds in seconds, round them to multiples of the \
                 timestep, as in np.round(start / timestep) * timestep, and then call \
                 quantize(timestep)"
            ),
            Error::NonFiniteValue => {
                write!(
                    f,
                    "start/stop values contain infinity; use clip() to bound infinite intervals before quantize()"
                )
            }
            Error::NaNValue { row } => {
                write!(f, "NaN value at row {row}: start and stop must not be NaN")
            }
            Error::IncompatibleCategoricalDtype { column } => {
                write!(
                    f,
                    "categorical column '{column}' has incompatible dtypes across tables \
                     (labels must be identical in the same order)"
                )
            }
            Error::GroupTypeMismatch {
                column,
                table,
                bounds,
            } => {
                write!(
                    f,
                    "group column '{column}' is {} in the table and {} in the bounds",
                    table.name(),
                    bounds.name()
                )
            }
            Error::BoundColumnTypeMismatch {
                column,
                expected,
                got,
            } => {
                let table_type = match expected {
                    DType::F64 => "IntervalTable",
                    DType::I64 => "QuantizedIntervalTable",
                    _ => "table",
                };
                write!(
                    f,
                    "column '{column}' has dtype {}, but {table_type} requires {} \
                     for start/stop columns",
                    got.name(),
                    expected.name()
                )
            }
            Error::Io(msg) => write!(f, "{msg}"),
            Error::CsvTrailingShape { column, shape } => write!(
                f,
                "column '{column}' has the trailing shape {} in the schema, but a CSV file has \
                 one value per row and column",
                fmt_shape(shape)
            ),
            Error::CsvHeader { missing, extra } => {
                fn fmt_list(items: &[String]) -> String {
                    let inner: Vec<String> = items.iter().map(|s| format!("\"{s}\"")).collect();
                    format!("[{}]", inner.join(", "))
                }
                if !missing.is_empty() && !extra.is_empty() {
                    write!(
                        f,
                        "CSV header mismatch: missing columns {}, extra columns {}",
                        fmt_list(missing),
                        fmt_list(extra)
                    )
                } else if !missing.is_empty() {
                    write!(
                        f,
                        "CSV header mismatch: missing columns {}",
                        fmt_list(missing)
                    )
                } else {
                    write!(f, "CSV header mismatch: extra columns {}", fmt_list(extra))
                }
            }
            Error::CsvMalformed(detail) => write!(f, "malformed CSV: {detail}"),
            Error::CsvParseErrors(details) => {
                // Group per-value errors (unknown category, not an integer, not a float)
                // into a single line per column with a pasteable Python list.
                const PREFIXES: &[(&str, &str)] = &[
                    ("unknown category: '", "unknown categories"),
                    ("not an integer: '", "non-integer values"),
                    ("not a float: '", "non-float values"),
                ];

                /// Try to extract a quoted value from a detail string.
                fn extract_value(detail: &str) -> Option<(&str, &'static str)> {
                    for &(prefix, label) in PREFIXES {
                        if let Some(rest) = detail.strip_prefix(prefix)
                            && let Some(value) = rest.strip_suffix('\'')
                        {
                            return Some((value, label));
                        }
                    }
                    None
                }

                // Group: column → (label, sorted values)
                let mut grouped: std::collections::BTreeMap<&str, (&str, Vec<&str>)> =
                    std::collections::BTreeMap::new();
                let mut other: Vec<&CsvParseDetail> = Vec::new();

                for d in details {
                    if let Some((value, label)) = extract_value(&d.detail) {
                        grouped
                            .entry(&d.column)
                            .or_insert((label, Vec::new()))
                            .1
                            .push(value);
                    } else {
                        other.push(d);
                    }
                }

                let issue_count = grouped.len() + other.len();
                let noun = if issue_count == 1 { "issue" } else { "issues" };
                write!(f, "CSV parse errors ({issue_count} {noun}):")?;

                for (col, (label, values)) in &mut grouped {
                    values.sort();
                    let all_int = values.iter().all(|v| v.parse::<i64>().is_ok());
                    let formatted: Vec<String> =
                        values.iter().map(|v| format!("\"{v}\"")).collect();
                    write!(f, "\n  column '{col}': {label} [{}]", formatted.join(", "))?;
                    if all_int {
                        write!(f, " (hint: use int for integer columns)")?;
                    }
                }

                for d in &other {
                    if d.count > 1 {
                        write!(
                            f,
                            "\n  column '{}', row {}: {} ({} occurrences)",
                            d.column, d.row, d.detail, d.count
                        )?;
                    } else {
                        write!(f, "\n  column '{}', row {}: {}", d.column, d.row, d.detail)?;
                    }
                }
                Ok(())
            }
        }
    }
}

impl std::error::Error for Error {}

impl From<columnar_store::Error> for Error {
    fn from(e: columnar_store::Error) -> Self {
        // A column read one value per row is this crate's ColumnNotScalar,
        // whichever layer detects it, as long as the column is named.
        match e {
            columnar_store::Error::NonScalarSlice {
                key: Some(column),
                shape,
            } => Error::ColumnNotScalar { column, shape },
            columnar_store::Error::MissingKey(_) => Error::Data(e).missing_in("table"),
            other => Error::Data(other),
        }
    }
}

impl Error {
    /// Say that a missing column was searched in `owner`, for example `table`.
    pub(crate) fn missing_in(self, owner: &'static str) -> Self {
        match self {
            Error::Data(columnar_store::Error::MissingKey(missing)) => {
                Error::Data(columnar_store::Error::MissingKey(MissingColumn {
                    owner,
                    ..missing
                }))
            }
            other => other,
        }
    }

    /// Name the group in an error of its intervals. `values` has one value for each
    /// of the columns `group_by` of `schema`. With an empty `group_by`, the error stays
    /// as it is.
    pub(crate) fn in_group(
        mut self,
        schema: &Schema,
        group_by: &[ColumnKey],
        values: &[DiscreteScalar],
    ) -> Self {
        if let Error::UnsortedIntervals { label, .. } | Error::OverlappingIntervals { label, .. } =
            &mut self
            && !group_by.is_empty()
        {
            *label = Some(schema.describe_group(group_by, values));
        }
        self
    }
}

/// Crate-level result alias.
pub type Result<T> = std::result::Result<T, Error>;

/// Reject a row whose interval runs backwards.
///
/// Called by `validate_bounds` and by `check_sorted_slices`. `InvalidDuration`
/// is constructed in one place.
pub(crate) fn check_duration<V: PartialOrd + fmt::Display>(
    row: usize,
    start: &V,
    stop: &V,
) -> Result<()> {
    if start > stop {
        return Err(Error::InvalidDuration {
            row,
            start: start.to_string(),
            stop: stop.to_string(),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn error_from_posture_data() {
        let data_err = columnar_store::Error::Empty;
        let err: Error = data_err.into();
        assert!(err.to_string().contains("empty"));
    }

    #[test]
    fn error_display_length_mismatch() {
        let err = Error::LengthMismatch {
            start_len: 3,
            stop_len: 5,
        };
        assert!(err.to_string().contains("3"));
        assert!(err.to_string().contains("5"));
    }

    #[test]
    fn error_display_invalid_bounds() {
        let err = Error::InvalidBounds {
            start: "10".into(),
            stop: "5".into(),
        };
        assert!(err.to_string().contains("start=10"));
        assert!(err.to_string().contains("stop=5"));
    }

    #[test]
    fn error_implements_std_error() {
        let err = Error::LengthMismatch {
            start_len: 1,
            stop_len: 2,
        };
        let _: &dyn std::error::Error = &err;
    }

    #[test]
    fn error_display_io() {
        let err = Error::Io("file not found".into());
        assert!(err.to_string().contains("file not found"));
    }

    #[test]
    fn error_display_csv_header() {
        let err = Error::CsvHeader {
            missing: vec!["start".into()],
            extra: vec!["foo".into()],
        };
        let msg = err.to_string();
        assert!(msg.contains("start"));
        assert!(msg.contains("foo"));
    }

    #[test]
    fn error_display_csv_malformed() {
        let err = Error::CsvMalformed("line 3 has 1 field".into());
        assert_eq!(err.to_string(), "malformed CSV: line 3 has 1 field");
    }

    #[test]
    fn error_display_conversion_factor() {
        assert_eq!(
            Error::InvalidFactor(-0.5).to_string(),
            "conversion factor must be positive and finite, got -0.5"
        );
        assert_eq!(
            Error::QuantizedOutOfRange {
                value: 1.0,
                factor: 1e-30
            }
            .to_string(),
            "boundary 1.0 divided by the conversion factor 1e-30 does not fit in int64"
        );
    }

    #[test]
    fn error_display_csv_parse_errors_multiple() {
        let err = Error::CsvParseErrors(vec![
            CsvParseDetail {
                row: 2,
                column: "cat".into(),
                detail: "unknown category: 'C'".into(),
                count: 5,
            },
            CsvParseDetail {
                row: 14,
                column: "cat".into(),
                detail: "unknown category: 'D'".into(),
                count: 2,
            },
            CsvParseDetail {
                row: 7,
                column: "start".into(),
                detail: "invalid digit found in string".into(),
                count: 1,
            },
        ]);
        let msg = err.to_string();
        // cat categories grouped into one line
        assert!(msg.contains("2 issues"));
        assert!(msg.contains("column 'cat': unknown categories [\"C\", \"D\"]"));
        // non-category error kept as-is
        assert!(msg.contains("column 'start', row 7: invalid digit found in string"));
        assert!(!msg.contains("(1 occurrences)"));
    }

    #[test]
    fn error_display_csv_parse_errors_single() {
        let err = Error::CsvParseErrors(vec![CsvParseDetail {
            row: 3,
            column: "stop".into(),
            detail: "invalid digit found in string".into(),
            count: 1,
        }]);
        let msg = err.to_string();
        assert!(msg.contains("1 issue"));
        assert!(msg.contains("column 'stop', row 3"));
    }

    #[test]
    fn error_display_csv_parse_errors_int_hint() {
        let err = Error::CsvParseErrors(vec![
            CsvParseDetail {
                row: 1,
                column: "actor".into(),
                detail: "unknown category: '0'".into(),
                count: 10,
            },
            CsvParseDetail {
                row: 5,
                column: "actor".into(),
                detail: "unknown category: '1'".into(),
                count: 8,
            },
            CsvParseDetail {
                row: 2,
                column: "label".into(),
                detail: "unknown category: 'foo'".into(),
                count: 3,
            },
        ]);
        let msg = err.to_string();
        // actor has all-int categories → hint
        assert!(msg.contains("column 'actor': unknown categories [\"0\", \"1\"]"));
        assert!(msg.contains("hint: use int for integer columns"));
        // label has non-int categories → no hint
        assert!(msg.contains("column 'label': unknown categories [\"foo\"]"));
        // "hint: use int for integer columns" should NOT appear for label
        // (it only appears once, on the actor line)
        let actor_line = msg.lines().find(|l| l.contains("actor")).unwrap();
        let label_line = msg.lines().find(|l| l.contains("label")).unwrap();
        assert!(actor_line.contains("hint: use int for integer columns"));
        assert!(!label_line.contains("hint: use int for integer columns"));
    }

    #[test]
    fn error_display_csv_header_python_format() {
        let err = Error::CsvHeader {
            missing: vec!["start".into(), "stop".into()],
            extra: vec![],
        };
        let msg = err.to_string();
        assert!(msg.contains("[\"start\", \"stop\"]"));
        assert!(msg.contains("missing columns"));
        assert!(!msg.contains("extra"));
    }
}
