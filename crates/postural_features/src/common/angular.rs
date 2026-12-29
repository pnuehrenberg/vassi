use super::gradient::open_angle;
use crate::builder::ExprBuilder;
use crate::primitives::{BroadcastMode, FillMode, GradientMode};
use crate::types::{HasShift, Scalar, Temporal, Unshifted, Vector};

/// Signed angle between a direction at the two ends of a centered window, in
/// radians.
pub fn angular_change(
    direction: &ExprBuilder<Vector, Unshifted, Temporal>,
    windows: &[i32],
    fill: FillMode,
    mode: BroadcastMode,
) -> Result<ExprBuilder<Scalar, Unshifted, Temporal>, String> {
    let result = super::gradient_angle(direction, windows, fill, mode, GradientMode::Change, 1)?;
    Ok(result.define("angular_change"))
}

/// [`angular_velocity`] before its boundary rows are filled.
fn open_angular_velocity(
    direction: &ExprBuilder<Vector, Unshifted, Temporal>,
    windows: &[i32],
    mode: BroadcastMode,
) -> Result<ExprBuilder<Scalar, HasShift, Temporal>, String> {
    let rate = open_angle(direction, windows, mode, GradientMode::Derivative)?;
    Ok(rate.define("angular_velocity"))
}

/// angular_change divided by the time span of the window, in radians per timestamp.
pub fn angular_velocity(
    direction: &ExprBuilder<Vector, Unshifted, Temporal>,
    windows: &[i32],
    fill: FillMode,
    mode: BroadcastMode,
) -> Result<ExprBuilder<Scalar, Unshifted, Temporal>, String> {
    Ok(open_angular_velocity(direction, windows, mode)?.finalize_shift(fill))
}

/// Absolute value of angular_velocity, filled after it is taken.
pub fn angular_speed(
    direction: &ExprBuilder<Vector, Unshifted, Temporal>,
    windows: &[i32],
    fill: FillMode,
    mode: BroadcastMode,
) -> Result<ExprBuilder<Scalar, Unshifted, Temporal>, String> {
    let speed = open_angular_velocity(direction, windows, mode)?.absolute(None, None)?;
    Ok(speed.finalize_shift(fill).define("angular_speed"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builder::ExprBuilder;
    use crate::types::Point;

    #[test]
    fn test_angular_change_single_shift() {
        let p = ExprBuilder::<Point>::new("pose", 2);
        let from = p.select(&[0]).unwrap();
        let to = p.select(&[1]).unwrap();
        let direction = from.to(&to, false).unwrap();
        let ac = angular_change(
            &direction,
            &[-3],
            FillMode::Edge,
            BroadcastMode::ElementWise,
        )
        .unwrap();
        assert_eq!(ac.cardinality(), 1);
        let names = ac.names(Some(0), 4, 4).unwrap();
        assert!(names[0].starts_with("angular_change("), "got: {}", names[0]);
    }

    #[test]
    fn test_angular_velocity_single_shift() {
        let p = ExprBuilder::<Point>::new("pose", 2);
        let from = p.select(&[0]).unwrap();
        let to = p.select(&[1]).unwrap();
        let direction = from.to(&to, false).unwrap();
        let av = angular_velocity(
            &direction,
            &[-3],
            FillMode::Edge,
            BroadcastMode::ElementWise,
        )
        .unwrap();
        assert_eq!(av.cardinality(), 1);
        let names = av.names(Some(0), 4, 4).unwrap();
        assert!(
            names[0].starts_with("angular_velocity("),
            "got: {}",
            names[0]
        );
    }

    #[test]
    fn test_angular_speed_single_shift() {
        let p = ExprBuilder::<Point>::new("pose", 2);
        let from = p.select(&[0]).unwrap();
        let to = p.select(&[1]).unwrap();
        let direction = from.to(&to, false).unwrap();
        let a_speed = angular_speed(
            &direction,
            &[-3],
            FillMode::Edge,
            BroadcastMode::ElementWise,
        )
        .unwrap();
        assert_eq!(a_speed.cardinality(), 1);
        let names = a_speed.names(Some(0), 4, 4).unwrap();
        assert!(names[0].starts_with("angular_speed("), "got: {}", names[0]);
    }

    #[test]
    fn test_angular_speed_wraps_angular_velocity() {
        let p = ExprBuilder::<Point>::new("pose", 2);
        let from = p.select(&[0]).unwrap();
        let to = p.select(&[1]).unwrap();
        let direction = from.to(&to, false).unwrap();

        let av = angular_velocity(
            &direction,
            &[-3],
            FillMode::Edge,
            BroadcastMode::ElementWise,
        )
        .unwrap();
        let a_speed = angular_speed(
            &direction,
            &[-3],
            FillMode::Edge,
            BroadcastMode::ElementWise,
        )
        .unwrap();

        let av_names = av.names(Some(0), 4, 4).unwrap();
        let speed_names = a_speed.names(Some(0), 4, 4).unwrap();
        assert!(
            av_names[0].starts_with("angular_velocity("),
            "got: {}",
            av_names[0]
        );
        assert!(
            speed_names[0].starts_with("angular_speed("),
            "got: {}",
            speed_names[0]
        );

        // An absolute value leaves no trace in a name. The defined names differ.
        assert_ne!(
            av_names[0], speed_names[0],
            "angular_velocity and angular_speed should have different short names"
        );
    }
}
