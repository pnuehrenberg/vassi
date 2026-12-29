pub mod error;
pub(crate) mod io;
pub(crate) mod ops;
pub mod table;
#[cfg(test)]
pub(crate) mod testing;
pub mod types;

pub use error::{Error, Result};
pub use table::IntervalTable;
pub use types::{
    BackgroundFilter, Bounds, ColumnDefaults, Float, Integer, IntervalBound, MergeCondition,
    PriorityOrder,
};

#[cfg(feature = "python")]
pub mod python;
