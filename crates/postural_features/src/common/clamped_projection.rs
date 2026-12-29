use crate::builder::ExprBuilder;
use crate::primitives::BroadcastMode;
use crate::types::{CombineDim, CombineShift, Dimensionality, Scalar, ShiftState, Vector};

/// Compute a clamped scalar projection coefficient.
///
/// Composes: `target.project_scalar(onto, cross)?.max(0.0)?.min(1.0)?.define("clamped_projection")`.
/// The result says where the projection of `target` falls on `onto`: 0 at its start
/// and 1 at its end or beyond. An `onto` of zero length gives NaN.
///
/// # Arguments
/// * `target` - Vector to project
/// * `onto` - Vector to project onto
/// * `cross` - If true, compute all pairwise projections (cross product).
///   If false, pair element-wise. An operand with one feature broadcasts.
///
/// # Returns
/// Named scalar expression with projection coefficients clamped to [0, 1].
///
/// # Errors
/// Returns an error if cardinality validation fails (element-wise mode
/// with mismatched cardinalities).
///
/// # Example
/// ```
/// use postural_features::prelude::*;
/// use postural_features::common::clamped_projection;
///
/// let coords = ExprBuilder::<Point>::new("pose", 4);
/// let motion = coords.select(&[0]).unwrap().to(&coords.select(&[1]).unwrap(), false).unwrap();
/// let axis = coords.select(&[2]).unwrap().to(&coords.select(&[3]).unwrap(), false).unwrap();
///
/// let t = clamped_projection(&motion, &axis, false).unwrap();
/// assert_eq!(t.cardinality(), 1);
/// ```
#[allow(clippy::type_complexity)]
pub fn clamped_projection<S1, S2, D1, D2>(
    target: &ExprBuilder<Vector, S1, D1>,
    onto: &ExprBuilder<Vector, S2, D2>,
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
    // These bounds keep the NaN of an `onto` of zero length.
    let clamped = target
        .project_scalar(onto, cross)?
        .max(0.0, BroadcastMode::ElementWise, false)?
        .min(1.0, BroadcastMode::ElementWise, false)?;
    Ok(clamped.define("clamped_projection"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{Point, Static, Temporal, Unshifted};

    fn make_two_vectors() -> (
        ExprBuilder<Vector, Unshifted, Temporal>,
        ExprBuilder<Vector, Unshifted, Temporal>,
    ) {
        let p = ExprBuilder::<Point>::new("pose", 4);
        let v1 = p
            .select(&[0])
            .unwrap()
            .to(&p.select(&[1]).unwrap(), false)
            .unwrap();
        let v2 = p
            .select(&[2])
            .unwrap()
            .to(&p.select(&[3]).unwrap(), false)
            .unwrap();
        (v1, v2)
    }

    #[test]
    fn test_clamped_projection_elementwise() {
        let (v1, v2) = make_two_vectors();
        let t = clamped_projection(&v1, &v2, false).unwrap();

        assert_eq!(t.cardinality(), 1);
        let names = t.names(Some(0), 4, 4).unwrap();
        assert_eq!(names.len(), 1);
        assert!(names[0].starts_with("clamped_projection("));
    }

    #[test]
    fn test_clamped_projection_cross() {
        let p = ExprBuilder::<Point>::new("pose", 6);
        let v1 = p
            .select(&[0, 1])
            .unwrap()
            .to(&p.select(&[2, 3]).unwrap(), false)
            .unwrap();
        let v2 = p
            .select(&[4])
            .unwrap()
            .to(&p.select(&[5]).unwrap(), false)
            .unwrap();
        let t = clamped_projection(&v1, &v2, true).unwrap();

        assert_eq!(t.cardinality(), 2); // 2 x 1 cross
    }

    #[test]
    fn test_clamped_projection_expanded_names() {
        let (v1, v2) = make_two_vectors();
        let t = clamped_projection(&v1, &v2, false).unwrap();

        let expanded = t.names(None, 4, 4).unwrap();
        assert_eq!(expanded.len(), 1);
        // The name shows the bounds that keep NaN.
        assert!(
            expanded[0].contains("min_with_nan(max_with_nan("),
            "expected the NaN-keeping clamp in {}",
            expanded[0]
        );
    }

    #[test]
    fn test_clamped_projection_cardinality_mismatch() {
        let p = ExprBuilder::<Point>::new("pose", 6);
        let v1 = p
            .select(&[0, 1])
            .unwrap()
            .to(&p.select(&[2, 3]).unwrap(), false)
            .unwrap();
        let v2 = p
            .select(&[4, 0, 1])
            .unwrap()
            .to(&p.select(&[5, 2, 3]).unwrap(), false)
            .unwrap();
        assert!(clamped_projection(&v1, &v2, false).is_err());
    }

    #[test]
    fn test_clamped_projection_static_vectors() {
        use crate::builder::StaticPoint;

        let sp = StaticPoint::new("ref", 4);
        let v1 = sp
            .select(&[0])
            .unwrap()
            .to(&sp.select(&[1]).unwrap(), false)
            .unwrap();
        let v2 = sp
            .select(&[2])
            .unwrap()
            .to(&sp.select(&[3]).unwrap(), false)
            .unwrap();
        let t: ExprBuilder<Scalar, Unshifted, Static> =
            clamped_projection(&v1, &v2, false).unwrap();

        assert_eq!(t.cardinality(), 1);
    }
}
