use crate::builder::ExprBuilder;
use crate::types::{CombineDim, CombineShift, Dimensionality, Point, Scalar, ShiftState};

use super::clamped_projection::clamped_projection;
use super::segment::SegmentExpr;

/// Compute the distance from points to the nearest position on line segments.
///
/// A segment of zero length is a point.
///
/// # Arguments
/// * `point` - Points to measure distance from
/// * `seg` - Directed line segments (built via [`super::segment()`])
/// * `cross` - If true, compute distance from every point to every segment.
///   If false, compute element-wise.
///
/// # Returns
/// Named scalar expression with point-to-segment distance features.
///
/// # Errors
/// Returns an error if cardinality validation fails.
///
/// # Example
/// ```
/// use postural_features::prelude::*;
/// use postural_features::common::{segment, segment_distance};
///
/// let field = ExprBuilder::<Point>::new("field", 4);
/// let player = ExprBuilder::<Point>::new("player", 1);
/// let starts = field.select(&[0, 1, 2, 3]).unwrap();
/// let ends = field.select(&[1, 2, 3, 0]).unwrap();
/// let seg = segment(&starts, &ends, false).unwrap();
///
/// let dist = segment_distance(&player, &seg, true).unwrap();
/// assert_eq!(dist.cardinality(), 4); // 1 player x 4 segments
/// ```
#[allow(clippy::type_complexity)]
pub fn segment_distance<S1, S2, S3, D1, D2, D3>(
    point: &ExprBuilder<Point, S3, D3>,
    seg: &SegmentExpr<S1, S2, D1, D2>,
    cross: bool,
) -> Result<
    ExprBuilder<
        Scalar,
        <<S1 as CombineShift<S3>>::Output as CombineShift<<S1 as CombineShift<S2>>::Output>>::Output,
        <<D1 as CombineDim<D3>>::Output as CombineDim<<D1 as CombineDim<D2>>::Output>>::Output,
    >,
    String,
>
where
    S1: ShiftState + CombineShift<S2> + CombineShift<S3>,
    S2: ShiftState,
    S3: ShiftState,
    D1: Dimensionality + CombineDim<D2> + CombineDim<D3>,
    D2: Dimensionality,
    D3: Dimensionality,
    <S1 as CombineShift<S3>>::Output: CombineShift<<S1 as CombineShift<S2>>::Output>,
    <D1 as CombineDim<D3>>::Output: CombineDim<<D1 as CombineDim<D2>>::Output>,
{
    // ab = origin to target of each segment
    let ab = seg.direction().clone();

    // ap = origin of each segment to the point
    let origin = seg.origin_expanded();
    let ap = origin.to(point, cross)?;

    // Every point is paired with every segment.
    let ab = if cross && point.cardinality() > 1 {
        let p = point.cardinality();
        let indices: Vec<usize> = (0..seg.cardinality())
            .flat_map(|i| std::iter::repeat_n(i, p))
            .collect();
        ab.select(&indices)?
    } else {
        ab
    };

    // The nearest position is origin + t * ab, with t in [0, 1]. A segment of
    // zero length gives NaN, and 0 takes its origin.
    let t = clamped_projection(&ap, &ab, false)?.fill_non_finite(0.0)?;

    let projected = ab.multiply(&t)?;

    let residual = ap.subtract(&projected)?;

    Ok(residual.magnitude().define("segment_distance"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::segment::segment;
    use crate::types::{Static, Temporal, Unshifted};

    #[test]
    fn test_segment_distance_cross() {
        let field = ExprBuilder::<Point>::new("field", 4);
        let player = ExprBuilder::<Point>::new("player", 1);
        let starts = field.select(&[0, 1, 2, 3]).unwrap();
        let ends = field.select(&[1, 2, 3, 0]).unwrap();
        let seg = segment(&starts, &ends, false).unwrap();

        let dist = segment_distance(&player, &seg, true).unwrap();
        assert_eq!(dist.cardinality(), 4); // 1 player x 4 segments
    }

    #[test]
    fn test_segment_distance_elementwise() {
        let p = ExprBuilder::<Point>::new("pose", 4);
        let points = p.select(&[0, 1]).unwrap();
        let starts = p.select(&[2, 3]).unwrap();
        let ends = p.select(&[0, 1]).unwrap();
        let seg = segment(&starts, &ends, false).unwrap();

        let dist = segment_distance(&points, &seg, false).unwrap();
        assert_eq!(dist.cardinality(), 2);
    }

    #[test]
    fn test_segment_distance_names() {
        let field = ExprBuilder::<Point>::new("field", 2);
        let player = ExprBuilder::<Point>::new("player", 1);
        let starts = field.select(&[0]).unwrap();
        let ends = field.select(&[1]).unwrap();
        let seg = segment(&starts, &ends, false).unwrap();

        let dist = segment_distance(&player, &seg, true).unwrap();
        let names = dist.names(Some(0), 4, 4).unwrap();
        assert_eq!(names.len(), 1);
        assert!(
            names[0].starts_with("segment_distance("),
            "expected segment_distance prefix in {}",
            names[0]
        );
    }

    #[test]
    fn test_segment_distance_expanded_names() {
        let field = ExprBuilder::<Point>::new("field", 2);
        let player = ExprBuilder::<Point>::new("player", 1);
        let starts = field.select(&[0]).unwrap();
        let ends = field.select(&[1]).unwrap();
        let seg = segment(&starts, &ends, false).unwrap();

        let dist = segment_distance(&player, &seg, true).unwrap();
        let expanded = dist.names(None, 4, 4).unwrap();
        assert_eq!(expanded.len(), 1);
        assert!(
            expanded[0].contains("magnitude("),
            "expected magnitude in {}",
            expanded[0]
        );
    }

    #[test]
    fn test_segment_distance_depth_1_shows_composition() {
        let field = ExprBuilder::<Point>::new("field", 2);
        let player = ExprBuilder::<Point>::new("player", 1);
        let starts = field.select(&[0]).unwrap();
        let ends = field.select(&[1]).unwrap();
        let seg = segment(&starts, &ends, false).unwrap();

        let dist = segment_distance(&player, &seg, true).unwrap();
        let depth_1 = dist.names(Some(1), 4, 4).unwrap();
        assert_eq!(depth_1.len(), 1);
        assert!(
            depth_1[0].contains("segment("),
            "depth=1 should show segment() composition in {}",
            depth_1[0]
        );
        assert!(
            depth_1[0].contains("clamped_projection("),
            "depth=1 should show clamped_projection() composition in {}",
            depth_1[0]
        );
    }

    #[test]
    fn test_segment_distance_multiple_segments_cross() {
        let field = ExprBuilder::<Point>::new("field", 4);
        let player = ExprBuilder::<Point>::new("player", 2);
        let starts = field.select(&[0, 1, 2]).unwrap();
        let ends = field.select(&[1, 2, 3]).unwrap();
        let seg = segment(&starts, &ends, false).unwrap();

        let dist = segment_distance(&player, &seg, true).unwrap();
        // 3 segments x 2 players = 6
        assert_eq!(dist.cardinality(), 6);
    }

    #[test]
    fn test_segment_distance_static_points() {
        use crate::builder::StaticPoint;

        let sp = StaticPoint::new("ref", 4);
        let player = StaticPoint::new("query", 1);
        let starts = sp.select(&[0, 1]).unwrap();
        let ends = sp.select(&[2, 3]).unwrap();
        let seg = segment(&starts, &ends, false).unwrap();

        let dist: ExprBuilder<Scalar, Unshifted, Static> =
            segment_distance(&player, &seg, true).unwrap();
        assert_eq!(dist.cardinality(), 2);
    }

    #[test]
    fn test_segment_distance_mixed_temporal_static() {
        use crate::builder::StaticPoint;

        let temporal = ExprBuilder::<Point>::new("player", 1);
        let static_starts = StaticPoint::new("field", 2);
        let static_ends = StaticPoint::new("field_end", 2);
        let seg = segment(&static_starts, &static_ends, false).unwrap();

        let dist: ExprBuilder<Scalar, Unshifted, Temporal> =
            segment_distance(&temporal, &seg, true).unwrap();
        assert_eq!(dist.cardinality(), 2);
    }

    #[test]
    fn test_segment_distance_compiles() {
        let field = ExprBuilder::<Point>::new("field", 4);
        let player = ExprBuilder::<Point>::new("player", 1);
        let starts = field.select(&[0, 1, 2, 3]).unwrap();
        let ends = field.select(&[1, 2, 3, 0]).unwrap();
        let seg = segment(&starts, &ends, false).unwrap();

        let dist = segment_distance(&player, &seg, true).unwrap();
        let kernel = dist.compile().unwrap();
        assert_eq!(kernel.num_features(), 4);
        assert_eq!(kernel.dimensionality(), 1);
    }
}
