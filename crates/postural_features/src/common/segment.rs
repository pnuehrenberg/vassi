use crate::builder::ExprBuilder;
use crate::types::{CombineDim, CombineShift, Dimensionality, Point, ShiftState, Vector};

/// A directed line segment from an origin to a target. Made by [`segment()`].
pub struct SegmentExpr<S1, S2, D1, D2>
where
    S1: ShiftState + CombineShift<S2>,
    S2: ShiftState,
    D1: Dimensionality + CombineDim<D2>,
    D2: Dimensionality,
{
    from: ExprBuilder<Point, S1, D1>,
    to: ExprBuilder<Point, S2, D2>,
    direction:
        ExprBuilder<Vector, <S1 as CombineShift<S2>>::Output, <D1 as CombineDim<D2>>::Output>,
}

impl<S1, S2, D1, D2> SegmentExpr<S1, S2, D1, D2>
where
    S1: ShiftState + CombineShift<S2>,
    S2: ShiftState,
    D1: Dimensionality + CombineDim<D2>,
    D2: Dimensionality,
{
    /// The vector from origin to target, named `"segment"`.
    pub fn direction(
        &self,
    ) -> &ExprBuilder<Vector, <S1 as CombineShift<S2>>::Output, <D1 as CombineDim<D2>>::Output>
    {
        &self.direction
    }

    /// Origin points, one for each segment.
    ///
    /// Repeats the origins where the segment pairs one of them with several
    /// targets: `[o0, o0, ..., o1, o1, ...]`.
    pub fn origin_expanded(&self) -> ExprBuilder<Point, S1, D1> {
        if self.from.cardinality() == self.cardinality() {
            return self.from.clone();
        }
        let m = self.to.cardinality();
        let indices: Vec<usize> = (0..self.from.cardinality())
            .flat_map(|i| std::iter::repeat_n(i, m))
            .collect();
        self.from
            .select(&indices)
            .expect("the indices come from the range of the origins")
    }

    /// Target points, one for each segment.
    ///
    /// Repeats the targets where the segment pairs one of them with several
    /// origins: `[t0, t1, ..., t0, t1, ...]`.
    pub fn target_expanded(&self) -> ExprBuilder<Point, S2, D2> {
        if self.to.cardinality() == self.cardinality() {
            return self.to.clone();
        }
        let m = self.to.cardinality();
        let indices: Vec<usize> = (0..self.from.cardinality()).flat_map(|_| 0..m).collect();
        self.to
            .select(&indices)
            .expect("the indices come from the range of the targets")
    }

    /// The number of segments.
    pub fn cardinality(&self) -> usize {
        self.direction.cardinality()
    }
}

/// The unit vector of a segment, named `"direction"`, which is `direction()` in
/// Python and in a config. A segment of zero length gives NaN.
pub(crate) fn unit_direction<S: ShiftState, D: Dimensionality>(
    direction: &ExprBuilder<Vector, S, D>,
) -> ExprBuilder<Vector, S, D> {
    let length = direction.magnitude();
    direction
        .divide(&length)
        .expect("a vector and its own magnitude have equal cardinality")
        .define("direction")
}

/// Compute directed segments between two sets of points.
///
/// Composes: `from.to(to, cross)?.define("segment")`.
/// The library auto-generates per-feature names like `"segment(<pose.0, pose.1>)"`.
///
/// # Arguments
/// * `from` - Source points
/// * `to` - Target points
/// * `cross` - If true, compute all pairwise segments (cross product).
///   If false, pair element-wise. An operand with one feature broadcasts.
///
/// # Returns
/// A [`SegmentExpr`] with the origins, the targets and the vectors between them.
///
/// # Errors
/// Returns an error if cardinality validation fails (element-wise mode
/// with mismatched cardinalities).
///
/// # Example
/// ```
/// use postural_features::prelude::*;
/// use postural_features::common::segment;
///
/// let field = ExprBuilder::<Point>::new("field", 4);
/// let starts = field.select(&[0, 1, 2, 3]).unwrap();
/// let ends = field.select(&[1, 2, 3, 0]).unwrap();
///
/// let seg = segment(&starts, &ends, false).unwrap();
/// assert_eq!(seg.cardinality(), 4);
/// assert_eq!(seg.direction().names(Some(0), 4, 4).unwrap(), vec![
///     "segment(<field.0, field.1>)",
///     "segment(<field.1, field.2>)",
///     "segment(<field.2, field.3>)",
///     "segment(<field.3, field.0>)",
/// ]);
/// ```
#[allow(clippy::type_complexity)]
pub fn segment<S1, S2, D1, D2>(
    from: &ExprBuilder<Point, S1, D1>,
    to: &ExprBuilder<Point, S2, D2>,
    cross: bool,
) -> Result<SegmentExpr<S1, S2, D1, D2>, String>
where
    S1: ShiftState + CombineShift<S2>,
    S2: ShiftState,
    D1: Dimensionality + CombineDim<D2>,
    D2: Dimensionality,
{
    let direction = from.to(to, cross)?.define("segment");
    Ok(SegmentExpr {
        from: from.clone(),
        to: to.clone(),
        direction,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{Static, Temporal, Unshifted};

    #[test]
    fn test_segment_elementwise() {
        let p = ExprBuilder::<Point>::new("field", 4);
        let from = p.select(&[0, 1]).unwrap();
        let to = p.select(&[2, 3]).unwrap();
        let seg = segment(&from, &to, false).unwrap();

        assert_eq!(seg.cardinality(), 2);
        assert_eq!(
            seg.direction().names(Some(0), 4, 4).unwrap(),
            vec!["segment(<field.0, field.2>)", "segment(<field.1, field.3>)"]
        );
    }

    #[test]
    fn test_segment_cross() {
        let p = ExprBuilder::<Point>::new("field", 4);
        let from = p.select(&[0, 1]).unwrap();
        let to = p.select(&[2, 3]).unwrap();
        let seg = segment(&from, &to, true).unwrap();

        assert_eq!(seg.cardinality(), 4);
        assert_eq!(
            seg.direction().names(Some(0), 4, 4).unwrap(),
            vec![
                "segment(<field.0, field.2>)",
                "segment(<field.0, field.3>)",
                "segment(<field.1, field.2>)",
                "segment(<field.1, field.3>)",
            ]
        );
    }

    #[test]
    fn test_segment_origin_expanded_cross() {
        let p = ExprBuilder::<Point>::new("pose", 4);
        let from = p.select(&[0, 1]).unwrap();
        let to = p.select(&[2, 3]).unwrap();
        let seg = segment(&from, &to, true).unwrap();

        // 2 origins x 2 targets = 4 expanded
        let expanded = seg.origin_expanded();
        assert_eq!(expanded.cardinality(), 4);

        let expanded_target = seg.target_expanded();
        assert_eq!(expanded_target.cardinality(), 4);
    }

    #[test]
    fn test_segment_origin_expanded_elementwise() {
        let p = ExprBuilder::<Point>::new("pose", 4);
        let from = p.select(&[0, 1]).unwrap();
        let to = p.select(&[2, 3]).unwrap();
        let seg = segment(&from, &to, false).unwrap();

        let expanded = seg.origin_expanded();
        assert_eq!(expanded.cardinality(), 2);

        let expanded_target = seg.target_expanded();
        assert_eq!(expanded_target.cardinality(), 2);
    }

    #[test]
    fn test_segment_static_points() {
        use crate::builder::StaticPoint;

        let sp = StaticPoint::new("ref", 3);
        let from = sp.select(&[0]).unwrap();
        let to = sp.select(&[1]).unwrap();
        let seg = segment(&from, &to, false).unwrap();

        let dir: &ExprBuilder<Vector, Unshifted, Static> = seg.direction();
        assert_eq!(dir.cardinality(), 1);
        assert_eq!(
            dir.names(Some(0), 4, 4).unwrap(),
            vec!["segment(<ref.0, ref.1>)"]
        );
    }

    #[test]
    fn test_segment_mixed_temporal_static() {
        use crate::builder::StaticPoint;

        let temporal = ExprBuilder::<Point>::new("pose", 2);
        let static_pt = StaticPoint::new("ref", 2);
        let seg = segment(&temporal, &static_pt, false).unwrap();

        let dir: &ExprBuilder<Vector, Unshifted, Temporal> = seg.direction();
        assert_eq!(dir.cardinality(), 2);
    }

    #[test]
    fn test_segment_cardinality_mismatch() {
        let p = ExprBuilder::<Point>::new("field", 4);
        let from = p.select(&[0, 1]).unwrap();
        let to = p.select(&[2, 3, 0]).unwrap();
        assert!(segment(&from, &to, false).is_err());
    }
}
