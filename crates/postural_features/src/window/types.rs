//! Types and errors for sliding window feature aggregation.

use std::fmt;

use crate::kernel::ComputeError;

// ============================================================================
// MemoryLayout
// ============================================================================

/// The order of the output in memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MemoryLayout {
    /// The features of a timestamp are next to each other.
    C,
    /// The timestamps of a feature are next to each other.
    #[default]
    Fortran,
}

// ============================================================================
// Aggregation
// ============================================================================

/// What a window is reduced to. NaN is skipped, and NaN alone gives NaN.
#[derive(Debug, Clone, PartialEq)]
pub enum Aggregation {
    Min,
    Max,
    Mean,
    /// Quantile value with `q` in `[0.0, 1.0]`.
    /// `Quantile(0.5)` is the median.
    Quantile(f64),
}

impl Aggregation {
    /// The name in a feature name: `"min"`, `"max"`, `"mean"`, `"median"` for
    /// `Quantile(0.5)`, and for other quantiles the number with `decimals`, as in
    /// `"q0.25"`.
    pub fn display_name(&self, decimals: usize) -> String {
        match self {
            Aggregation::Min => "min".into(),
            Aggregation::Max => "max".into(),
            Aggregation::Mean => "mean".into(),
            Aggregation::Quantile(q) if (*q - 0.5).abs() < f64::EPSILON => "median".into(),
            Aggregation::Quantile(q) => format!("q{q:.decimals$}"),
        }
    }
}

// ============================================================================
// WindowError
// ============================================================================

/// Error that can occur during window aggregation.
#[derive(Debug, Clone)]
pub enum WindowError {
    /// window_size must be odd.
    EvenWindowSize { size: usize },
    /// Slice bounds invalid: requires 0.0 <= start < end <= 1.0.
    InvalidSliceBounds { start: f64, end: f64 },
    /// Quantile value must be in [0.0, 1.0].
    InvalidQuantile { q: f64 },
    /// Aggregation list must not be empty.
    EmptyAggregations,
    /// A given slice list must not be empty.
    EmptySlices,
    /// The kernel of a `WindowedKernel` failed to compute.
    ComputeError(ComputeError),
    /// Index in `at` is out of bounds for the time dimension.
    IndexOutOfBounds { index: usize, t_len: usize },
    /// The pre-allocated output array has the wrong shape.
    ShapeMismatch {
        expected: Vec<usize>,
        actual: Vec<usize>,
    },
}

impl From<ComputeError> for WindowError {
    fn from(e: ComputeError) -> Self {
        WindowError::ComputeError(e)
    }
}

impl fmt::Display for WindowError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            WindowError::EvenWindowSize { size } => {
                write!(f, "window_size must be odd, got {size}")
            }
            WindowError::InvalidSliceBounds { start, end } => {
                write!(
                    f,
                    "invalid slice bounds ({start}, {end}): requires 0.0 <= start < end <= 1.0"
                )
            }
            WindowError::InvalidQuantile { q } => {
                write!(f, "quantile value {q} is not in [0.0, 1.0]")
            }
            WindowError::EmptyAggregations => {
                write!(f, "aggregation list must not be empty")
            }
            WindowError::EmptySlices => write!(f, "slice list must not be empty"),
            WindowError::ComputeError(e) => {
                write!(f, "{e}")
            }
            WindowError::IndexOutOfBounds { index, t_len } => {
                let (index, t_len) = (*index, *t_len);
                write!(f, "{}", ComputeError::InvalidIndex { index, t_len })
            }
            WindowError::ShapeMismatch { expected, actual } => {
                write!(
                    f,
                    "Output shape mismatch: expected {expected:?}, got {actual:?}"
                )
            }
        }
    }
}

impl std::error::Error for WindowError {}
