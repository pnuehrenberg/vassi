use super::gradient::open_displacement;
use crate::builder::ExprBuilder;
use crate::primitives::{BroadcastMode, FillMode, GradientMode};
use crate::types::{
    CombineDim, CombineShift, Dimensionality, HasShift, Point, Scalar, ShiftState, Temporal,
    Unshifted, Vector,
};

/// Compute distances between two sets of points.
///
/// Composes: `from.to(to, cross)?.magnitude().define("distance")`.
/// The feature names read `"distance(<pose.0, pose.2>)"`.
///
/// # Arguments
/// * `from` - Source points
/// * `to` - Target points
/// * `cross` - If true, compute all pairwise distances (cross product).
///   If false, pair element-wise. An operand with one feature broadcasts.
///
/// # Returns
/// Named scalar expression with distance features.
///
/// # Errors
/// Returns an error if cardinality validation fails (element-wise mode
/// with mismatched cardinalities).
///
/// # Example
/// ```
/// use postural_features::prelude::*;
/// use postural_features::common::distance;
///
/// let coords = ExprBuilder::<Point>::new("pose", 4);
/// let from = coords.select(&[0, 1]).unwrap();
/// let to = coords.select(&[2, 3]).unwrap();
///
/// let dist = distance(&from, &to, false).unwrap();
/// assert_eq!(dist.cardinality(), 2);
/// assert_eq!(dist.names(Some(0), 4, 4).unwrap(), vec![
///     "distance(<pose.0, pose.2>)",
///     "distance(<pose.1, pose.3>)",
/// ]);
/// ```
#[allow(clippy::type_complexity)]
pub fn distance<S1, S2, D1, D2>(
    from: &ExprBuilder<Point, S1, D1>,
    to: &ExprBuilder<Point, S2, D2>,
    cross: bool,
) -> Result<
    ExprBuilder<Scalar, <S1 as CombineShift<S2>>::Output, <D1 as CombineDim<D2>>::Output>,
    String,
>
where
    S1: ShiftState + CombineShift<S2>,
    S2: ShiftState,
    D1: Dimensionality + CombineDim<D2>,
    D2: Dimensionality,
{
    let result = from.to(to, cross)?.magnitude();
    Ok(result.define("distance"))
}

/// [`velocity`] before its boundary rows are filled.
fn open_velocity(
    point: &ExprBuilder<Point, Unshifted, Temporal>,
    windows: &[i32],
    mode: BroadcastMode,
) -> Result<ExprBuilder<Vector, HasShift, Temporal>, String> {
    let rate = open_displacement(point, windows, mode, GradientMode::Derivative)?;
    Ok(rate.define("velocity"))
}

/// Compute velocity vectors from temporal point displacements.
///
/// The displacement between the two ends of a centered window, divided by its time
/// span. The feature names read `"velocity(pose.0.dt(2))"`.
///
/// # Arguments
/// * `point` - Temporal points
/// * `windows` - Centered window sizes (odd, |w| >= 3). The magnitude sets
///   the width and the sign sets the direction of the difference, so `&[-3]`
///   gives forward motion a positive result and `&[3]` reverses it
/// * `fill` - What a timestamp takes where the window leaves the time axis
/// * `mode` - Broadcast mode for windows:
///   - `ElementWise`: one window per point, or one for all
///   - `Cross`: every point with every window
///
/// # Returns
/// Named vector expression with velocity features.
///
/// # Errors
/// Returns an error if window validation or cardinality validation fails.
///
/// # Example
/// ```
/// use postural_features::prelude::*;
/// use postural_features::common::velocity;
///
/// let coords = ExprBuilder::<Point>::new("pose", 3);
/// let vel = velocity(&coords, &[-3], FillMode::Edge, BroadcastMode::ElementWise).unwrap();
/// assert_eq!(vel.cardinality(), 3);
/// assert_eq!(vel.names(Some(0), 4, 4).unwrap(), vec![
///     "velocity(pose.0.dt(2))",
///     "velocity(pose.1.dt(2))",
///     "velocity(pose.2.dt(2))",
/// ]);
/// ```
pub fn velocity(
    point: &ExprBuilder<Point, Unshifted, Temporal>,
    windows: &[i32],
    fill: FillMode,
    mode: BroadcastMode,
) -> Result<ExprBuilder<Vector, Unshifted, Temporal>, String> {
    Ok(open_velocity(point, windows, mode)?.finalize_shift(fill))
}

/// Compute speed scalars from temporal point displacements.
///
/// The length of the [`velocity`], filled after the length is taken. The feature
/// names read `"speed(pose.0.dt(2))"`.
///
/// # Arguments
/// * `point` - Temporal points
/// * `windows` - Centered window sizes (odd, |w| >= 3). The magnitude sets
///   the width and the sign sets the direction of the difference, so `&[-3]`
///   gives forward motion a positive result and `&[3]` reverses it
/// * `fill` - What a timestamp takes where the window leaves the time axis
/// * `mode` - Broadcast mode for windows (same semantics as `velocity`)
///
/// # Returns
/// Named scalar expression with speed features.
///
/// # Errors
/// Returns an error if window validation or cardinality validation fails.
///
/// # Example
/// ```
/// use postural_features::prelude::*;
/// use postural_features::common::speed;
///
/// let coords = ExprBuilder::<Point>::new("pose", 3);
/// let spd = speed(&coords, &[-3], FillMode::Edge, BroadcastMode::ElementWise).unwrap();
/// assert_eq!(spd.cardinality(), 3);
/// assert_eq!(spd.names(Some(0), 4, 4).unwrap(), vec![
///     "speed(pose.0.dt(2))",
///     "speed(pose.1.dt(2))",
///     "speed(pose.2.dt(2))",
/// ]);
/// ```
pub fn speed(
    point: &ExprBuilder<Point, Unshifted, Temporal>,
    windows: &[i32],
    fill: FillMode,
    mode: BroadcastMode,
) -> Result<ExprBuilder<Scalar, Unshifted, Temporal>, String> {
    let speed = open_velocity(point, windows, mode)?.magnitude();
    Ok(speed.finalize_shift(fill).define("speed"))
}

#[cfg(test)]
mod tests {
    use super::*;

    // =====================================================================
    // distance
    // =====================================================================

    #[test]
    fn test_distance_elementwise() {
        let p = ExprBuilder::<Point>::new("pose", 4);
        let from = p.select(&[0, 1]).unwrap();
        let to = p.select(&[2, 3]).unwrap();
        let dist = distance(&from, &to, false).unwrap();

        assert_eq!(dist.cardinality(), 2);
        assert_eq!(
            dist.names(Some(0), 4, 4).unwrap(),
            vec!["distance(<pose.0, pose.2>)", "distance(<pose.1, pose.3>)",]
        );
    }

    #[test]
    fn test_distance_cross() {
        let p = ExprBuilder::<Point>::new("pose", 4);
        let from = p.select(&[0, 1]).unwrap();
        let to = p.select(&[2, 3]).unwrap();
        let dist = distance(&from, &to, true).unwrap();

        assert_eq!(dist.cardinality(), 4);
        assert_eq!(
            dist.names(Some(0), 4, 4).unwrap(),
            vec![
                "distance(<pose.0, pose.2>)",
                "distance(<pose.0, pose.3>)",
                "distance(<pose.1, pose.2>)",
                "distance(<pose.1, pose.3>)",
            ]
        );
    }

    #[test]
    fn test_distance_expanded_names() {
        let p = ExprBuilder::<Point>::new("pose", 3);
        let from = p.select(&[0]).unwrap();
        let to = p.select(&[1]).unwrap();
        let dist = distance(&from, &to, false).unwrap();

        assert_eq!(
            dist.names(Some(0), 4, 4).unwrap(),
            vec!["distance(<pose.0, pose.1>)"]
        );
        assert_eq!(
            dist.names(None, 4, 4).unwrap(),
            vec!["magnitude(displacement(pose.0, pose.1))"]
        );
    }

    #[test]
    fn test_distance_cardinality_mismatch() {
        let p = ExprBuilder::<Point>::new("pose", 4);
        let from = p.select(&[0, 1]).unwrap();
        let to = p.select(&[2, 3, 0]).unwrap();
        let result = distance(&from, &to, false);
        assert!(result.is_err());
    }

    #[test]
    fn test_distance_with_layout() {
        use crate::layout::Layout;

        let layout = Layout::new()
            .entry("nose")
            .unwrap()
            .entry("left_eye")
            .unwrap()
            .entry("right_eye")
            .unwrap();
        let p = ExprBuilder::<Point>::new("pose", &layout);
        let from = p.select(&["nose"]).unwrap();
        let to = p.select(&["left_eye", "right_eye"]).unwrap();
        let dist = distance(&from, &to, true).unwrap();

        assert_eq!(dist.cardinality(), 2);
        assert_eq!(
            dist.names(Some(0), 4, 4).unwrap(),
            vec![
                "distance(<pose.nose, pose.left_eye>)",
                "distance(<pose.nose, pose.right_eye>)",
            ]
        );
    }

    #[test]
    fn test_distance_static_points() {
        use crate::builder::StaticPoint;
        use crate::types::Static;

        let sp = StaticPoint::new("ref", 3);
        let from = sp.select(&[0]).unwrap();
        let to = sp.select(&[1]).unwrap();
        let dist: ExprBuilder<Scalar, Unshifted, Static> = distance(&from, &to, false).unwrap();

        assert_eq!(dist.cardinality(), 1);
        assert_eq!(
            dist.names(Some(0), 4, 4).unwrap(),
            vec!["distance(<ref.0, ref.1>)"]
        );
    }

    #[test]
    fn test_distance_mixed_temporal_static() {
        use crate::builder::StaticPoint;

        let temporal = ExprBuilder::<Point>::new("pose", 2);
        let static_pt = StaticPoint::new("ref", 2);
        let dist: ExprBuilder<Scalar, Unshifted, Temporal> =
            distance(&temporal, &static_pt, false).unwrap();

        assert_eq!(dist.cardinality(), 2);
        assert_eq!(
            dist.names(Some(0), 4, 4).unwrap(),
            vec!["distance(<pose.0, ref.0>)", "distance(<pose.1, ref.1>)",]
        );
    }

    // =====================================================================
    // velocity
    // =====================================================================

    #[test]
    fn test_velocity_single_shift() {
        let p = ExprBuilder::<Point>::new("pose", 3);
        let vel = velocity(&p, &[-3], FillMode::Edge, BroadcastMode::ElementWise).unwrap();

        assert_eq!(vel.cardinality(), 3);
        assert_eq!(
            vel.names(Some(0), 4, 4).unwrap(),
            vec![
                "velocity(pose.0.dt(2))",
                "velocity(pose.1.dt(2))",
                "velocity(pose.2.dt(2))",
            ]
        );
    }

    #[test]
    fn test_velocity_expanded_names() {
        let p = ExprBuilder::<Point>::new("pose", 2);
        let vel = velocity(&p, &[-3], FillMode::Edge, BroadcastMode::ElementWise).unwrap();

        let expanded = vel.names(None, 4, 4).unwrap();
        assert_eq!(expanded.len(), 2);
        for name in &expanded {
            assert!(
                name.contains("displacement"),
                "expected displacement in {name}"
            );
        }
    }

    #[test]
    fn test_velocity_cross_multi_shift() {
        let p = ExprBuilder::<Point>::new("pose", 2);
        let vel = velocity(&p, &[-3, -5], FillMode::Edge, BroadcastMode::Cross).unwrap();

        assert_eq!(vel.cardinality(), 4);
        assert_eq!(
            vel.names(Some(0), 4, 4).unwrap(),
            vec![
                "velocity(pose.0.dt(2))",
                "velocity(pose.0.dt(4))",
                "velocity(pose.1.dt(2))",
                "velocity(pose.1.dt(4))",
            ]
        );
    }

    #[test]
    fn test_velocity_elementwise_multi_shift() {
        let p = ExprBuilder::<Point>::new("pose", 2);
        let vel = velocity(&p, &[-3, -7], FillMode::Edge, BroadcastMode::ElementWise).unwrap();

        assert_eq!(vel.cardinality(), 2);
        assert_eq!(
            vel.names(Some(0), 4, 4).unwrap(),
            vec!["velocity(pose.0.dt(2))", "velocity(pose.1.dt(6))",]
        );
    }

    #[test]
    fn test_velocity_with_layout() {
        use crate::layout::Layout;

        let layout = Layout::new()
            .entry("nose")
            .unwrap()
            .entry("left_eye")
            .unwrap();
        let p = ExprBuilder::<Point>::new("pose", &layout);
        let vel = velocity(&p, &[-3], FillMode::Edge, BroadcastMode::ElementWise).unwrap();

        assert_eq!(
            vel.names(Some(0), 4, 4).unwrap(),
            vec!["velocity(pose.nose.dt(2))", "velocity(pose.left_eye.dt(2))",]
        );
    }

    #[test]
    fn test_velocity_compiles() {
        let p = ExprBuilder::<Point>::new("pose", 3);
        let vel = velocity(&p, &[-3], FillMode::Edge, BroadcastMode::ElementWise).unwrap();
        let kernel = vel.compile().unwrap();

        assert_eq!(kernel.num_features(), 3);
        assert_eq!(kernel.dimensionality(), 2);
    }

    // =====================================================================
    // speed
    // =====================================================================

    #[test]
    fn test_speed_single_shift() {
        let p = ExprBuilder::<Point>::new("pose", 3);
        let spd = speed(&p, &[-3], FillMode::Edge, BroadcastMode::ElementWise).unwrap();

        assert_eq!(spd.cardinality(), 3);
        assert_eq!(
            spd.names(Some(0), 4, 4).unwrap(),
            vec![
                "speed(pose.0.dt(2))",
                "speed(pose.1.dt(2))",
                "speed(pose.2.dt(2))",
            ]
        );
    }

    #[test]
    fn test_speed_expanded_names() {
        let p = ExprBuilder::<Point>::new("pose", 2);
        let spd = speed(&p, &[-3], FillMode::Edge, BroadcastMode::ElementWise).unwrap();

        let expanded = spd.names(None, 4, 4).unwrap();
        assert_eq!(expanded.len(), 2);
        for name in &expanded {
            assert!(name.contains("magnitude"), "expected magnitude in {name}");
        }
    }

    #[test]
    fn test_speed_cross_multi_shift() {
        let p = ExprBuilder::<Point>::new("pose", 2);
        let spd = speed(&p, &[-3, -5], FillMode::Edge, BroadcastMode::Cross).unwrap();

        assert_eq!(spd.cardinality(), 4);
        assert_eq!(
            spd.names(Some(0), 4, 4).unwrap(),
            vec![
                "speed(pose.0.dt(2))",
                "speed(pose.0.dt(4))",
                "speed(pose.1.dt(2))",
                "speed(pose.1.dt(4))",
            ]
        );
    }

    #[test]
    fn test_speed_compiles() {
        let p = ExprBuilder::<Point>::new("pose", 3);
        let spd = speed(&p, &[-3], FillMode::Edge, BroadcastMode::ElementWise).unwrap();
        let kernel = spd.compile().unwrap();

        assert_eq!(kernel.num_features(), 3);
        assert_eq!(kernel.dimensionality(), 1);
    }

    #[test]
    fn test_speed_with_layout() {
        use crate::layout::Layout;

        let layout = Layout::new().entry("nose").unwrap().entry("hip").unwrap();
        let p = ExprBuilder::<Point>::new("pose", &layout);
        let spd = speed(&p, &[-3], FillMode::Edge, BroadcastMode::ElementWise).unwrap();

        assert_eq!(
            spd.names(Some(0), 4, 4).unwrap(),
            vec!["speed(pose.nose.dt(2))", "speed(pose.hip.dt(2))",]
        );
    }

    // =====================================================================
    // Composition: functions work together
    // =====================================================================

    #[test]
    fn test_distance_concatenate_with_speed() {
        let p = ExprBuilder::<Point>::new("pose", 3);
        let dist = distance(&p.select(&[0]).unwrap(), &p.select(&[1]).unwrap(), false).unwrap();
        let spd = speed(&p, &[-3], FillMode::Edge, BroadcastMode::ElementWise).unwrap();

        let combined = dist.concatenate(&spd);
        assert_eq!(combined.cardinality(), 4);

        let names = combined.names(Some(0), 4, 4).unwrap();
        assert_eq!(names[0], "distance(<pose.0, pose.1>)");
        assert_eq!(names[1], "speed(pose.0.dt(2))");
        assert_eq!(names[2], "speed(pose.1.dt(2))");
        assert_eq!(names[3], "speed(pose.2.dt(2))");
    }
}
