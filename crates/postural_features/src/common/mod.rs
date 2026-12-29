//! Features made of several operations, with a name.

pub use self::alignment::alignment;
pub use self::angle::angle;
pub use self::angular::{angular_change, angular_speed, angular_velocity};
pub use self::clamped_projection::clamped_projection;
pub use self::gradient::{
    gradient_angle, gradient_diff, gradient_displacement, gradient_vector_diff, gradient_wrapped,
};
pub use self::projected_velocity::projected_velocity;
pub(crate) use self::segment::unit_direction;
pub use self::segment::{SegmentExpr, segment};
pub use self::segment_distance::segment_distance;
pub use self::spatial::{distance, speed, velocity};
pub use self::target_angles::target_angles;
pub use self::validate::{validate_windows, window_to_shifts};

mod alignment;
mod angle;
mod angular;
mod clamped_projection;
mod gradient;
mod projected_velocity;
mod segment;
mod segment_distance;
mod spatial;
mod target_angles;
mod validate;
