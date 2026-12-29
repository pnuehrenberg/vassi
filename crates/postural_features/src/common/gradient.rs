//! The change of an expression between the two ends of a centered window, by
//! metric. `velocity`, `speed` and the angular functions use the first two.

use crate::builder::ExprBuilder;
use crate::common::{validate_windows, window_to_shifts};
use crate::primitives::{BroadcastMode, FillMode, GradientMode, below_minimum};
use crate::types::{HasShift, Point, Scalar, Temporal, Unshifted, Vector};

fn validate_order(order: u32) -> Result<(), String> {
    if order == 0 {
        return Err(below_minimum("order", 1, order));
    }
    Ok(())
}

/// [`gradient_displacement`] of order 1 before its boundary rows are filled.
pub(super) fn open_displacement(
    point: &ExprBuilder<Point, Unshifted, Temporal>,
    windows: &[i32],
    mode: BroadcastMode,
    gradient_mode: GradientMode,
) -> Result<ExprBuilder<Vector, HasShift, Temporal>, String> {
    validate_windows(windows)?;
    let (from_shifts, to_shifts) = window_to_shifts(windows);

    let from = point.shift(&from_shifts, mode)?;
    let to = point.shift(&to_shifts, mode)?;
    let diff = from.to(&to, false)?;

    let result = match gradient_mode {
        GradientMode::Derivative => diff.divide_dt(),
        GradientMode::Change => diff,
    };
    Ok(result.define("gradient"))
}

/// The displacement of a point: point -> vector.
///
/// An order above 1 applies [`gradient_vector_diff`] to the result.
pub fn gradient_displacement(
    point: &ExprBuilder<Point, Unshifted, Temporal>,
    windows: &[i32],
    fill: FillMode,
    mode: BroadcastMode,
    gradient_mode: GradientMode,
    order: u32,
) -> Result<ExprBuilder<Vector, Unshifted, Temporal>, String> {
    validate_order(order)?;
    let result = open_displacement(point, windows, mode, gradient_mode)?.finalize_shift(fill);

    if order > 1 {
        gradient_vector_diff(&result, windows, fill, mode, gradient_mode, order - 1)
    } else {
        Ok(result)
    }
}

/// [`gradient_angle`] of order 1 before its boundary rows are filled.
pub(super) fn open_angle(
    direction: &ExprBuilder<Vector, Unshifted, Temporal>,
    windows: &[i32],
    mode: BroadcastMode,
    gradient_mode: GradientMode,
) -> Result<ExprBuilder<Scalar, HasShift, Temporal>, String> {
    validate_windows(windows)?;
    let (from_shifts, to_shifts) = window_to_shifts(windows);

    let from = direction.shift(&from_shifts, mode)?;
    let to = direction.shift(&to_shifts, mode)?;
    let diff = from.angle(&to, false)?;

    let result = match gradient_mode {
        GradientMode::Derivative => diff.divide_dt(),
        GradientMode::Change => diff,
    };
    Ok(result.define("gradient"))
}

/// The signed angle between two directions: vector -> scalar.
///
/// An order above 1 applies [`gradient_diff`] to the result.
pub fn gradient_angle(
    direction: &ExprBuilder<Vector, Unshifted, Temporal>,
    windows: &[i32],
    fill: FillMode,
    mode: BroadcastMode,
    gradient_mode: GradientMode,
    order: u32,
) -> Result<ExprBuilder<Scalar, Unshifted, Temporal>, String> {
    validate_order(order)?;
    let result = open_angle(direction, windows, mode, gradient_mode)?.finalize_shift(fill);

    if order > 1 {
        gradient_diff(&result, windows, fill, mode, gradient_mode, order - 1)
    } else {
        Ok(result)
    }
}

/// The difference of a scalar: scalar -> scalar.
pub fn gradient_diff(
    scalar: &ExprBuilder<Scalar, Unshifted, Temporal>,
    windows: &[i32],
    fill: FillMode,
    mode: BroadcastMode,
    gradient_mode: GradientMode,
    order: u32,
) -> Result<ExprBuilder<Scalar, Unshifted, Temporal>, String> {
    validate_order(order)?;
    validate_windows(windows)?;
    let (from_shifts, to_shifts) = window_to_shifts(windows);

    let from = scalar.shift(&from_shifts, mode)?;
    let to = scalar.shift(&to_shifts, mode)?;
    let diff = to.subtract(&from)?;

    let result = match gradient_mode {
        GradientMode::Derivative => diff.divide_dt().finalize_shift(fill),
        GradientMode::Change => diff.finalize_shift(fill),
    };
    let result = result.define("gradient");

    if order > 1 {
        gradient_diff(&result, windows, fill, mode, gradient_mode, order - 1)
    } else {
        Ok(result)
    }
}

/// The difference of an angle, wrapped into [-pi, pi): scalar -> scalar.
///
/// An order above 1 applies [`gradient_diff`] to the result: a rate is not
/// wrapped.
pub fn gradient_wrapped(
    scalar: &ExprBuilder<Scalar, Unshifted, Temporal>,
    windows: &[i32],
    fill: FillMode,
    mode: BroadcastMode,
    gradient_mode: GradientMode,
    order: u32,
) -> Result<ExprBuilder<Scalar, Unshifted, Temporal>, String> {
    validate_order(order)?;
    validate_windows(windows)?;
    let (from_shifts, to_shifts) = window_to_shifts(windows);

    let from = scalar.shift(&from_shifts, mode)?;
    let to = scalar.shift(&to_shifts, mode)?;
    let diff = to.subtract(&from)?.wrap_angle();

    let result = match gradient_mode {
        GradientMode::Derivative => diff.divide_dt().finalize_shift(fill),
        GradientMode::Change => diff.finalize_shift(fill),
    };
    let result = result.define("gradient");

    if order > 1 {
        gradient_diff(&result, windows, fill, mode, gradient_mode, order - 1)
    } else {
        Ok(result)
    }
}

/// The difference of a vector: vector -> vector.
pub fn gradient_vector_diff(
    vector: &ExprBuilder<Vector, Unshifted, Temporal>,
    windows: &[i32],
    fill: FillMode,
    mode: BroadcastMode,
    gradient_mode: GradientMode,
    order: u32,
) -> Result<ExprBuilder<Vector, Unshifted, Temporal>, String> {
    validate_order(order)?;
    validate_windows(windows)?;
    let (from_shifts, to_shifts) = window_to_shifts(windows);

    let from = vector.shift(&from_shifts, mode)?;
    let to = vector.shift(&to_shifts, mode)?;
    let diff = to.subtract(&from)?;

    let result = match gradient_mode {
        GradientMode::Derivative => diff.divide_dt().finalize_shift(fill),
        GradientMode::Change => diff.finalize_shift(fill),
    };
    let result = result.define("gradient");

    if order > 1 {
        gradient_vector_diff(&result, windows, fill, mode, gradient_mode, order - 1)
    } else {
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // --- gradient_displacement ---

    #[test]
    fn test_gradient_displacement_single_window() {
        let p = ExprBuilder::<Point>::new("pose", 3);
        let result = gradient_displacement(
            &p,
            &[-3],
            FillMode::Edge,
            BroadcastMode::ElementWise,
            GradientMode::Derivative,
            1,
        )
        .unwrap();
        assert_eq!(result.cardinality(), 3);
        let names = result.names(Some(0), 4, 4).unwrap();
        assert!(names[0].starts_with("gradient("), "got: {}", names[0]);
    }

    #[test]
    fn test_gradient_displacement_change_mode() {
        let p = ExprBuilder::<Point>::new("pose", 2);
        let result = gradient_displacement(
            &p,
            &[-3],
            FillMode::Edge,
            BroadcastMode::ElementWise,
            GradientMode::Change,
            1,
        )
        .unwrap();
        assert_eq!(result.cardinality(), 2);
    }

    #[test]
    fn test_gradient_displacement_cross_multi_window() {
        let p = ExprBuilder::<Point>::new("pose", 2);
        let result = gradient_displacement(
            &p,
            &[-3, -5],
            FillMode::Edge,
            BroadcastMode::Cross,
            GradientMode::Derivative,
            1,
        )
        .unwrap();
        assert_eq!(result.cardinality(), 4);
    }

    // --- gradient_angle ---

    #[test]
    fn test_gradient_angle_single_window() {
        let p = ExprBuilder::<Point>::new("pose", 2);
        let dir = p
            .select(&[0])
            .unwrap()
            .to(&p.select(&[1]).unwrap(), false)
            .unwrap();
        let result = gradient_angle(
            &dir,
            &[-3],
            FillMode::Edge,
            BroadcastMode::ElementWise,
            GradientMode::Derivative,
            1,
        )
        .unwrap();
        assert_eq!(result.cardinality(), 1);
    }

    // --- gradient_diff ---

    #[test]
    fn test_gradient_diff_single_window() {
        let p = ExprBuilder::<Point>::new("pose", 2);
        let scalar = p
            .select(&[0])
            .unwrap()
            .to(&p.select(&[1]).unwrap(), false)
            .unwrap()
            .magnitude();
        let result = gradient_diff(
            &scalar,
            &[-3],
            FillMode::Edge,
            BroadcastMode::ElementWise,
            GradientMode::Derivative,
            1,
        )
        .unwrap();
        assert_eq!(result.cardinality(), 1);
    }

    // --- gradient_wrapped ---

    #[test]
    fn test_gradient_wrapped_single_window() {
        let p = ExprBuilder::<Point>::new("pose", 2);
        let scalar = p
            .select(&[0])
            .unwrap()
            .to(&p.select(&[1]).unwrap(), false)
            .unwrap()
            .magnitude();
        let result = gradient_wrapped(
            &scalar,
            &[-3],
            FillMode::Edge,
            BroadcastMode::ElementWise,
            GradientMode::Derivative,
            1,
        )
        .unwrap();
        assert_eq!(result.cardinality(), 1);
    }

    // --- gradient_vector_diff ---

    #[test]
    fn test_gradient_vector_diff_single_window() {
        let p = ExprBuilder::<Point>::new("pose", 2);
        let vec = p
            .select(&[0])
            .unwrap()
            .to(&p.select(&[1]).unwrap(), false)
            .unwrap();
        let result = gradient_vector_diff(
            &vec,
            &[-3],
            FillMode::Edge,
            BroadcastMode::ElementWise,
            GradientMode::Derivative,
            1,
        )
        .unwrap();
        assert_eq!(result.cardinality(), 1);
    }

    // --- order > 1 ---

    #[test]
    fn test_gradient_displacement_order_2() {
        let p = ExprBuilder::<Point>::new("pose", 3);
        let result = gradient_displacement(
            &p,
            &[-3],
            FillMode::Edge,
            BroadcastMode::ElementWise,
            GradientMode::Derivative,
            2,
        )
        .unwrap();
        assert_eq!(result.cardinality(), 3);
    }

    #[test]
    fn test_gradient_angle_order_2() {
        let p = ExprBuilder::<Point>::new("pose", 2);
        let dir = p
            .select(&[0])
            .unwrap()
            .to(&p.select(&[1]).unwrap(), false)
            .unwrap();
        let result = gradient_angle(
            &dir,
            &[-3],
            FillMode::Edge,
            BroadcastMode::ElementWise,
            GradientMode::Derivative,
            2,
        )
        .unwrap();
        assert_eq!(result.cardinality(), 1);
    }

    // --- GradientMode::Change for scalar functions ---

    #[test]
    fn test_gradient_diff_change_mode() {
        let p = ExprBuilder::<Point>::new("pose", 2);
        let scalar = p
            .select(&[0])
            .unwrap()
            .to(&p.select(&[1]).unwrap(), false)
            .unwrap()
            .magnitude();
        let result = gradient_diff(
            &scalar,
            &[-3],
            FillMode::Edge,
            BroadcastMode::ElementWise,
            GradientMode::Change,
            1,
        )
        .unwrap();
        assert_eq!(result.cardinality(), 1);
    }

    #[test]
    fn test_gradient_wrapped_change_mode() {
        let p = ExprBuilder::<Point>::new("pose", 2);
        let scalar = p
            .select(&[0])
            .unwrap()
            .to(&p.select(&[1]).unwrap(), false)
            .unwrap()
            .magnitude();
        let result = gradient_wrapped(
            &scalar,
            &[-3],
            FillMode::Edge,
            BroadcastMode::ElementWise,
            GradientMode::Change,
            1,
        )
        .unwrap();
        assert_eq!(result.cardinality(), 1);
    }

    #[test]
    fn test_gradient_vector_diff_change_mode() {
        let p = ExprBuilder::<Point>::new("pose", 2);
        let vec = p
            .select(&[0])
            .unwrap()
            .to(&p.select(&[1]).unwrap(), false)
            .unwrap();
        let result = gradient_vector_diff(
            &vec,
            &[-3],
            FillMode::Edge,
            BroadcastMode::ElementWise,
            GradientMode::Change,
            1,
        )
        .unwrap();
        assert_eq!(result.cardinality(), 1);
    }

    // --- order > 1 for remaining functions ---

    #[test]
    fn test_gradient_diff_order_2() {
        let p = ExprBuilder::<Point>::new("pose", 2);
        let scalar = p
            .select(&[0])
            .unwrap()
            .to(&p.select(&[1]).unwrap(), false)
            .unwrap()
            .magnitude();
        let result = gradient_diff(
            &scalar,
            &[-3],
            FillMode::Edge,
            BroadcastMode::ElementWise,
            GradientMode::Derivative,
            2,
        )
        .unwrap();
        assert_eq!(result.cardinality(), 1);
    }

    #[test]
    fn test_gradient_wrapped_order_2() {
        let p = ExprBuilder::<Point>::new("pose", 2);
        let scalar = p
            .select(&[0])
            .unwrap()
            .to(&p.select(&[1]).unwrap(), false)
            .unwrap()
            .magnitude();
        let result = gradient_wrapped(
            &scalar,
            &[-3],
            FillMode::Edge,
            BroadcastMode::ElementWise,
            GradientMode::Derivative,
            2,
        )
        .unwrap();
        assert_eq!(result.cardinality(), 1);
    }

    #[test]
    fn test_gradient_vector_diff_order_2() {
        let p = ExprBuilder::<Point>::new("pose", 2);
        let vec = p
            .select(&[0])
            .unwrap()
            .to(&p.select(&[1]).unwrap(), false)
            .unwrap();
        let result = gradient_vector_diff(
            &vec,
            &[-3],
            FillMode::Edge,
            BroadcastMode::ElementWise,
            GradientMode::Derivative,
            2,
        )
        .unwrap();
        assert_eq!(result.cardinality(), 1);
    }

    // --- order 0 is invalid ---

    #[test]
    fn test_gradient_order_zero_errors() {
        let p = ExprBuilder::<Point>::new("pose", 2);
        let result = gradient_displacement(
            &p,
            &[-3],
            FillMode::Edge,
            BroadcastMode::ElementWise,
            GradientMode::Derivative,
            0,
        );
        assert!(result.is_err());
    }
}
