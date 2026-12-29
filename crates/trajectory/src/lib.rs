pub mod error;
mod inference;
pub mod interpolation;
pub mod schema;
pub mod timestamp_slice;
pub mod timestamped;
pub mod trajectory;
pub mod types;
pub mod utils;

// --- Marker types for compile-time state tracking ---

/// Marker: sorted state is unknown, must call sort() to guarantee ordering.
#[derive(Clone, Copy, Debug, Default)]
pub struct MaybeUnsorted;

/// Marker: data is guaranteed sorted by timestamp.
#[derive(Clone, Copy, Debug, Default)]
pub struct Sorted;

/// Marker: completeness is unknown (data may have gaps).
#[derive(Clone, Copy, Debug, Default)]
pub struct MaybeIncomplete;

/// Marker: data is guaranteed uniformly sampled (complete grid).
#[derive(Clone, Copy, Debug, Default)]
pub struct Complete;

/// Marker: data is uniformly sampled at integer timestamps with timestep=1.
/// Implies Complete. Enables lookup of a row by its timestamp.
#[derive(Clone, Copy, Debug, Default)]
pub struct Quantized;

// --- Re-exports ---

pub use error::{Error, Result};
pub use schema::Schema;
pub use timestamp_slice::TimestampSlice;
pub use timestamped::TimestampedView;
pub use trajectory::TrajectoryView;
pub use types::{TimestampTransform, Timestep};

#[cfg(feature = "python")]
pub mod python;
