//! # columnar_store
//!
//! A Rust library for columnar data storage with zero-copy views
//! and absolute immutability.
//!
//! ## Design Principles
//!
//! 1. **Absolute immutability.** Data in a `DataStore` is never modified after creation.
//! 2. **Single ownership of raw data.** Column arrays are stored in `ArrowBackedArray` and exist once.
//! 3. **Views are metadata.** `CollectionView` describes which rows to observe.
//! 4. **Thread-safe by construction.** `Arc<DataStore>` is `Send + Sync`.
//! 5. **Sorting = new DataStore.** Derivation methods produce new stores, never modify existing.
//!
//! ## Multi-Dimensional Array Support
//!
//! Columns can be N-dimensional. The first axis (axis 0) is always the row dimension.
//! For example, a column with shape `(100, 17, 2)` has 100 rows, each containing a
//! 17x2 array (e.g., 17 keypoints x 2 coordinates).
//!
//! Use `ColumnShape::Scalar` for 1D columns and `ColumnShape::Fixed(vec![...])` for N-D.

pub mod categorical;
pub mod column_slice;
pub mod error;
pub mod row;
pub mod schema;
pub mod selector;
pub mod storage;
pub mod store;
pub mod types;
pub mod utils;
pub mod view;

pub use categorical::CategoricalDtype;
pub use column_slice::{ColumnSlice, ColumnSliceIter};
pub use error::{
    Error, MissingColumn, Result, SchemaDifference, cannot_read, cannot_write, fmt_names,
    fmt_shape, fmt_unknown_category,
};
pub use row::{OwnedCellValue, Row, RowRef};
pub use schema::Schema;
pub use selector::Selector;
pub use storage::{CategoricalColumnBuffer, ColumnBuffer, ColumnWriter, MmapPolicy, ReadOptions};
pub use store::DataStore;
pub use types::{
    CellValue, Column, ColumnElement, ColumnKey, ColumnShape, DType, DiscreteDType, DiscreteScalar,
    F64, I64, Scalar, TypedKey,
};
pub use view::CollectionView;

#[cfg(feature = "python")]
pub mod python;
