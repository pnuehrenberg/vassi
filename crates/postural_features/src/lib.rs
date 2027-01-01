//! # postural_features
//!
//! A Rust library for feature engineering on coordinate time series data
//! (e.g., pose estimation coordinates).
//!
//! ## Core Principles
//!
//! 1. **Lazy evaluation**: Operations build a graph. `compute()` computes it.
//! 2. **One kernel**: A graph is compiled to native code that computes one timestamp.
//!    Features with the same instructions share small functions, which compute
//!    several of them at once. Only caches store intermediate results in arrays.
//! 3. **One feature axis**: The pairs of a cross product are features one after
//!    the other.
//! 4. **Checked types**: Points, vectors and scalars are different types, and so are
//!    shifted and static expressions.
//!
//! ## Quick Start
//!
//! ```rust
//! use postural_features::prelude::*;
//! use ndarray::array;
//!
//! // 3 timestamps, 4 points, 2 coordinates (x, y)
//! let data = array![
//!     [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [3.0, 4.0]],
//!     [[1.0, 1.0], [2.0, 1.0], [1.0, 2.0], [4.0, 5.0]],
//!     [[2.0, 2.0], [3.0, 2.0], [2.0, 3.0], [5.0, 6.0]],
//! ];
//! let inputs = InputData::new().add("pose", data.view()).unwrap();
//!
//! let coords = ExprBuilder::<Point>::new("pose", 4);
//! let p1 = coords.select(&[0, 1, 2]).unwrap();
//! let p2 = coords.select(&[1, 2, 3]).unwrap();
//! let displacement = p1.to(&p2, false).unwrap();
//! let distance = displacement.magnitude();
//!
//! let kernel = distance.compile().unwrap();
//! let result = kernel.compute(&inputs, None).unwrap();
//!
//! assert_eq!(result.shape(), &[3, 3, 1]);  // 3 timestamps, 3 features, scalar
//! ```
//!
//! ## Examples
//!
//! ### Speed
//!
//! ```rust
//! use postural_features::prelude::*;
//!
//! let coords = ExprBuilder::<Point>::new("pose", 10);
//! let current = coords.select(&[0, 1, 2]).unwrap();
//! let previous = current.shift(&[-1], BroadcastMode::ElementWise).unwrap();
//!
//! let speed = current
//!     .to(&previous, false).unwrap()   // from now to one timestamp before
//!     .magnitude()
//!     .divide_dt()                     // divided by a time span of 1
//!     .finalize_shift(FillMode::Edge); // the first timestamp copies the second
//!
//! let kernel = speed.compile().unwrap();
//! ```
//!
//! ### Joint Angles
//!
//! ```rust
//! use postural_features::prelude::*;
//!
//! let coords = ExprBuilder::<Point>::new("pose", 10);
//! let upper_arm = coords.select(&[0]).unwrap().to(&coords.select(&[1]).unwrap(), false).unwrap();
//! let forearm = coords.select(&[1]).unwrap().to(&coords.select(&[2]).unwrap(), false).unwrap();
//!
//! let elbow_angle = upper_arm.angle(&forearm, false).unwrap();  // Signed angle in radians
//!
//! let kernel = elbow_angle.compile().unwrap();
//! ```
//!
//! ### Cross-Product Features
//!
//! ```rust
//! use postural_features::prelude::*;
//!
//! let coords = ExprBuilder::<Point>::new("pose", 10);
//! let points = coords.select(&[0, 1, 2]).unwrap();
//!
//! // All pairwise distances (3x3 = 9 features)
//! let all_distances = points.to(&points, true).unwrap().magnitude();
//!
//! let kernel = all_distances.compile().unwrap();
//! assert_eq!(kernel.num_features(), 9);
//! ```

pub mod builder;
pub mod common;
pub mod config;
pub mod input;
pub mod kernel;
pub mod layout;
pub mod logical;
pub mod physical;
pub mod primitives;
pub mod types;
pub mod window;

#[cfg(feature = "python")]
pub mod python;

/// The names most programs need.
pub mod prelude {
    pub use crate::builder::{
        ExprBuilder, StaticPoint, StaticScalar, StaticVector, concatenate, concatenate_shifted,
        concatenate_static,
    };
    pub use crate::common::{distance, speed, velocity};
    pub use crate::input::InputData;
    pub use crate::kernel::{CompileError, ComputeError, Kernel, StaticKernel};
    pub use crate::layout::Layout;
    pub use crate::primitives::{BroadcastMode, FillMode, OpType};
    pub use crate::types::{
        Dimensionality, GeometricType, HasShift, Point, Scalar, ShiftState, Static, Temporal,
        Unshifted, Vector,
    };
    pub use crate::window::{
        Aggregation, MemoryLayout, WindowAggregator, WindowError, WindowedKernel,
    };
}
