use std::fmt;

use columnar_store::{ColumnKey, SchemaDifference};

/// What to do where the inferred timestep is unusable.
const DECLARE_OR_PASS: &str = "declare the timestep in the schema or pass one";

/// `value` with four significant digits, and an exponent only for a very small or large one.
fn readable(value: f64) -> String {
    let rounded = format!("{value:.3e}").parse().unwrap_or(value);
    let text = format!("{rounded:?}");
    text.strip_suffix(".0").unwrap_or(&text).to_string()
}

/// All errors produced by this crate.
#[derive(Clone, Debug, PartialEq)]
pub enum Error {
    /// Error of `columnar_store`.
    Store(columnar_store::Error),
    /// Two rows with the same timestamp.
    DuplicateTimestamps { timestamp: f64, rows: [usize; 2] },
    /// Data not sorted (required for time windowing).
    NotSorted,
    /// A passed timestamp that is NaN or lies outside of the timestamps of the view.
    OutOfInterval {
        argument: &'static str,
        value: f64,
        min: f64,
        max: f64,
    },
    /// The start of a time window lies after its stop.
    ReversedInterval { start: f64, stop: f64 },
    /// The timestamp transform of a sorted view must have a positive, finite scale.
    InvalidScale { scale: f64 },
    /// A declared or passed timestep must be positive and finite.
    TimestepNotPositive { timestep: f64 },
    /// Timestep does not divide duration evenly.
    InvalidTimestep {
        timestep: f64,
        duration: f64,
        /// Whether the timestep comes from the data.
        inferred: bool,
    },
    /// A timestamp that is NaN or infinite has no place on a grid.
    TimestampNotFinite { timestamp: f64 },
    /// The timestep is so close to the spacing of the timestamps that it stands for
    /// it, and gives another number of steps.
    ImpreciseTimestep { timestep: f64, spacing: f64 },
    /// An interpolation to the declared timestep does not use this row.
    DeclaredTimestepLeavesOutRow {
        timestep: f64,
        row: usize,
        /// The raw timestamp of the row.
        timestamp: f64,
    },
    /// A method for rows at consecutive whole-number timestamps, on a view that does not
    /// guarantee them.
    NotQuantizable,
    /// The timestep of a view to quantize is not 1.
    TimestepNotOne { timestep: f64 },
    /// A timestamp of a view to quantize is not a whole number.
    TimestampNotWhole { timestamp: f64 },
    /// A transform of a quantized view that is not a shift by a whole number.
    NotWholeShift { offset: f64, scale: f64 },
    /// A timestep cannot be inferred from fewer than two rows.
    InsufficientDataForTimestep,
    /// No timestep divides every timestamp difference, or float rounding hides it.
    NoCommonTimestep,
    /// Filling the gaps at the inferred timestep adds more than 1 GiB.
    InferredTimestepTooSmall {
        timestep: f64,
        rows: usize,
        target_rows: usize,
    },
    /// Timestamp key must be 1D scalar F64 column.
    TimestampMustBeScalar(ColumnKey),
    /// Schema has no timestamp key when one is required.
    NoTimestampKey,
    /// The rows of a trajectory belong to more than one individual. `identities` are two
    /// of them, as the message names them.
    MultipleIdentities {
        key: ColumnKey,
        identities: [String; 2],
    },
    /// A column that differs between a schema and the view it is for, in this order.
    SchemaMismatch { difference: SchemaDifference },
    /// A view without rows.
    Empty,
    /// Stored metadata is malformed or contains conflicting values.
    InvalidStoredMetadata { key: String, reason: String },
}

impl From<columnar_store::Error> for Error {
    fn from(e: columnar_store::Error) -> Self {
        Error::Store(e)
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Store(e) => write!(f, "{e}"),
            Error::DuplicateTimestamps {
                timestamp,
                rows: [first, second],
            } => {
                write!(
                    f,
                    "rows {first} and {second} have the same timestamp {timestamp}; if the store \
                     has several individuals, check the rows of each one separately"
                )
            }
            Error::NotSorted => write!(f, "data is not sorted by timestamp"),
            Error::OutOfInterval {
                argument,
                value,
                min,
                max,
            } => {
                write!(
                    f,
                    "{argument} must lie between the first timestamp {min} and the last timestamp \
                     {max} of the view, got {value}"
                )
            }
            Error::SchemaMismatch { difference } => {
                write!(
                    f,
                    "the schema and the view must have the same columns: {}",
                    difference.describe(["the schema", "the view"])
                )
            }
            Error::ReversedInterval { start, stop } => {
                write!(f, "start must not lie after stop, got {start} and {stop}")
            }
            Error::InvalidScale { scale } => {
                write!(
                    f,
                    "a sorted view requires a timestamp transform with a positive, finite scale, \
                     got {scale}"
                )
            }
            Error::TimestepNotPositive { timestep } => {
                write!(f, "timestep must be positive and finite, got {timestep}")
            }
            Error::InvalidTimestep {
                timestep,
                duration,
                inferred: false,
            } => {
                write!(
                    f,
                    "the rows span {duration}, which is not a whole number of timesteps of \
                     {timestep}; use unrounded times and the unrounded spacing of the rows as \
                     timestep, or whole-number timestamps with a timestep of 1"
                )
            }
            Error::InvalidTimestep {
                timestep,
                duration,
                inferred: true,
            } => {
                write!(
                    f,
                    "the rows span {}, which is not a whole number of inferred timesteps of {}; \
                     {DECLARE_OR_PASS}",
                    readable(*duration),
                    readable(*timestep)
                )
            }
            Error::TimestampNotFinite { timestamp } => {
                write!(f, "timestamps must be finite, got {timestamp}")
            }
            Error::ImpreciseTimestep { timestep, spacing } => {
                write!(
                    f,
                    "timestep {timestep} is not precise enough for timestamps spaced by \
                     {spacing}: the number of steps differs"
                )
            }
            Error::DeclaredTimestepLeavesOutRow {
                timestep,
                row,
                timestamp,
            } => {
                write!(
                    f,
                    "the declared timestep {timestep} leaves out row {row} with the stored \
                     timestamp {timestamp}; declare the spacing of the rows, or call \
                     interpolate({timestep}) on the trajectory to keep fewer rows"
                )
            }
            Error::NotQuantizable => {
                write!(f, "the view is not a quantized one; call quantize() first")
            }
            Error::TimestepNotOne { timestep } => {
                write!(
                    f,
                    "a quantized view needs a timestep of 1, got {timestep}; call \
                     map_timestamps_to_grid() first"
                )
            }
            Error::TimestampNotWhole { timestamp } => {
                write!(
                    f,
                    "a quantized view needs whole-number timestamps, got {timestamp}; map them \
                     first, for example with map_timestamps(TimestampTransform.grid(start, \
                     timestep))"
                )
            }
            Error::NotWholeShift { offset, scale } => {
                write!(
                    f,
                    "a quantized view can only be shifted by a whole number, got offset {offset} \
                     and scale {scale}; call interpolate() first to apply any other transform"
                )
            }
            Error::InsufficientDataForTimestep => {
                write!(
                    f,
                    "a timestep cannot be inferred from fewer than two rows; {DECLARE_OR_PASS}"
                )
            }
            Error::NoCommonTimestep => {
                write!(
                    f,
                    "timestamps have no common timestep; declare one in the schema or pass one"
                )
            }
            Error::InferredTimestepTooSmall {
                timestep,
                rows,
                target_rows,
            } => {
                write!(
                    f,
                    "filling {rows} rows at the inferred timestep {} gives {} rows and adds more \
                     than 1 GiB; {DECLARE_OR_PASS}",
                    readable(*timestep),
                    readable(*target_rows as f64)
                )
            }
            Error::TimestampMustBeScalar(key) => {
                write!(f, "timestamp column '{key}' must be a scalar float column")
            }
            Error::NoTimestampKey => {
                write!(
                    f,
                    "the schema has no timestamp key; call with_timestamp_key(...) on it first"
                )
            }
            Error::MultipleIdentities {
                key,
                identities: [first, second],
            } => {
                write!(
                    f,
                    "the identity column '{key}' has several individuals, such as {first} and \
                     {second}; call partition_by(['{key}']) first, then sort().as_trajectory() \
                     on the view of each one"
                )
            }
            Error::Empty => write!(f, "the view has no rows; at least one is needed"),
            Error::InvalidStoredMetadata { key, reason } => {
                write!(f, "invalid stored metadata for key '{key}': {reason}")
            }
        }
    }
}

impl std::error::Error for Error {}

/// Crate-level result alias.
pub type Result<T> = std::result::Result<T, Error>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn readable_numbers_have_four_digits() {
        for (value, text) in [
            (2.0, "2"),
            (0.3, "0.3"),
            (1.0 / 30.0, "0.03333"),
            (1.302_238_1, "1.302"),
            (59.999_96, "60"),
            (1234.6, "1235"),
            (1_700_000_123.0, "1700000000"),
            (0.000_123_456, "0.0001235"),
            (2.000_9e-5, "2.001e-5"),
            (1e-7, "1e-7"),
            (3e20, "3e20"),
        ] {
            assert_eq!(readable(value), text);
        }
    }
}
