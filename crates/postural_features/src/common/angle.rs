use crate::builder::ExprBuilder;
use crate::types::{CombineDim, CombineShift, Dimensionality, Scalar, ShiftState, Vector};

/// Compute the directed angle between two vectors.
///
/// Composes: `left.angle(right, cross)?.define("angle")`.
///
/// # Arguments
/// * `left` - First direction vector
/// * `right` - Second direction vector
/// * `cross` - If true, compute all pairwise angles; if false, element-wise.
///
/// # Returns
/// Named scalar expression with angles in radians, positive counter-clockwise from
/// `left` to `right`, and 0.0 for a vector of zero length.
///
/// # Errors
/// Returns an error if cardinality validation fails.
///
/// # Example
/// ```
/// use postural_features::prelude::*;
/// use postural_features::common::angle;
///
/// let pose = ExprBuilder::<Point>::new("pose", 5);
/// let elbow = pose.select(&[1]).unwrap();
/// let shoulder = pose.select(&[0]).unwrap();
/// let wrist = pose.select(&[2]).unwrap();
///
/// let v1 = elbow.to(&shoulder, false).unwrap();
/// let v2 = elbow.to(&wrist, false).unwrap();
/// let elbow_angle = angle(&v1, &v2, false).unwrap();
/// assert_eq!(elbow_angle.cardinality(), 1);
/// assert_eq!(elbow_angle.names(Some(0), 4, 4).unwrap(), vec![
///     "angle(<pose.1, pose.0>, <pose.1, pose.2>)",
/// ]);
/// ```
#[allow(clippy::type_complexity)]
pub fn angle<S1, S2, D1, D2>(
    left: &ExprBuilder<Vector, S1, D1>,
    right: &ExprBuilder<Vector, S2, D2>,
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
    let result = left.angle(right, cross)?;
    Ok(result.define("angle"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{Point, Static, Temporal, Unshifted};

    #[test]
    fn test_angle_elementwise() {
        let p = ExprBuilder::<Point>::new("pose", 5);
        let shoulder = p.select(&[0]).unwrap();
        let elbow = p.select(&[1]).unwrap();
        let wrist = p.select(&[2]).unwrap();

        let v1 = elbow.to(&shoulder, false).unwrap();
        let v2 = elbow.to(&wrist, false).unwrap();
        let a = angle(&v1, &v2, false).unwrap();

        assert_eq!(a.cardinality(), 1);
        // elbow to shoulder, elbow to wrist
        assert_eq!(
            a.names(Some(0), 4, 4).unwrap(),
            vec!["angle(<pose.1, pose.0>, <pose.1, pose.2>)"]
        );
    }

    #[test]
    fn test_angle_cross() {
        let p = ExprBuilder::<Point>::new("pose", 5);
        let from_ = p.select(&[0, 2]).unwrap();
        let vertex = p.select(&[1]).unwrap();
        let to = p.select(&[3, 4]).unwrap();

        // Build vectors: vertex(1) × from_(2) = 2 vectors, vertex(1) × to(2) = 2 vectors
        let v1 = vertex.to(&from_, true).unwrap();
        let v2 = vertex.to(&to, true).unwrap();
        // angle(2 vectors, 2 vectors, false) = 2 angles element-wise
        let a = angle(&v1, &v2, false).unwrap();

        assert_eq!(a.cardinality(), 2);
    }

    #[test]
    fn test_angle_expanded_names() {
        let p = ExprBuilder::<Point>::new("pose", 5);
        let elbow = p.select(&[1]).unwrap();
        let shoulder = p.select(&[0]).unwrap();
        let wrist = p.select(&[2]).unwrap();

        let v1 = elbow.to(&shoulder, false).unwrap();
        let v2 = elbow.to(&wrist, false).unwrap();
        let a = angle(&v1, &v2, false).unwrap();

        assert_eq!(
            a.names(Some(0), 4, 4).unwrap(),
            vec!["angle(<pose.1, pose.0>, <pose.1, pose.2>)"]
        );
        let expanded = a.names(None, 4, 4).unwrap();
        assert_eq!(expanded.len(), 1);
        assert!(
            expanded[0].contains("angle("),
            "expected angle( in {}",
            expanded[0]
        );
    }

    #[test]
    fn test_angle_cardinality_mismatch() {
        let p = ExprBuilder::<Point>::new("pose", 5);
        let v1 = p
            .select(&[2])
            .unwrap()
            .to(&p.select(&[0, 1]).unwrap(), true)
            .unwrap(); // 2 vectors
        let v2 = p
            .select(&[2])
            .unwrap()
            .to(&p.select(&[3, 4, 0]).unwrap(), true)
            .unwrap(); // 3 vectors
        let result = angle(&v1, &v2, false);
        assert!(result.is_err());
    }

    #[test]
    fn test_angle_static_points() {
        use crate::builder::StaticPoint;

        let sp = StaticPoint::new("ref", 3);
        let v1 = sp
            .select(&[1])
            .unwrap()
            .to(&sp.select(&[0]).unwrap(), false)
            .unwrap();
        let v2 = sp
            .select(&[1])
            .unwrap()
            .to(&sp.select(&[2]).unwrap(), false)
            .unwrap();
        let a: ExprBuilder<Scalar, Unshifted, Static> = angle(&v1, &v2, false).unwrap();

        assert_eq!(a.cardinality(), 1);
    }

    #[test]
    fn test_angle_mixed_temporal_static() {
        use crate::builder::StaticPoint;

        let temporal = ExprBuilder::<Point>::new("pose", 3);
        let static_pt = StaticPoint::new("ref", 1);

        let v1 = static_pt
            .select(&[0])
            .unwrap()
            .to(&temporal.select(&[0]).unwrap(), false)
            .unwrap();
        let v2 = static_pt
            .select(&[0])
            .unwrap()
            .to(&temporal.select(&[1]).unwrap(), false)
            .unwrap();
        let a: ExprBuilder<Scalar, Unshifted, Temporal> = angle(&v1, &v2, false).unwrap();

        assert_eq!(a.cardinality(), 1);
    }

    #[test]
    fn test_angle_with_layout() {
        use crate::layout::Layout;

        let layout = Layout::new()
            .entry("shoulder")
            .unwrap()
            .entry("elbow")
            .unwrap()
            .entry("wrist")
            .unwrap();
        let p = ExprBuilder::<Point>::new("pose", &layout);

        let v1 = p
            .select(&["elbow"])
            .unwrap()
            .to(&p.select(&["shoulder"]).unwrap(), false)
            .unwrap();
        let v2 = p
            .select(&["elbow"])
            .unwrap()
            .to(&p.select(&["wrist"]).unwrap(), false)
            .unwrap();
        let a = angle(&v1, &v2, false).unwrap();

        assert_eq!(
            a.names(Some(0), 4, 4).unwrap(),
            vec!["angle(<pose.elbow, pose.shoulder>, <pose.elbow, pose.wrist>)"]
        );
    }
}
