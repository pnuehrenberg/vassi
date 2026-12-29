use crate::builder::ExprBuilder;
use crate::types::{CombineDim, CombineShift, Dimensionality, Point, Scalar, ShiftState};

use super::segment::SegmentExpr;

/// Signed angles from the direction of each segment to the vector from its target to
/// a point, in radians.
///
/// `cross` pairs every segment with every point. Without it one of each is paired.
#[allow(clippy::type_complexity)]
pub fn target_angles<S1, S2, S3, D1, D2, D3>(
    seg: &SegmentExpr<S1, S2, D1, D2>,
    target: &ExprBuilder<Point, S3, D3>,
    cross: bool,
) -> Result<
    ExprBuilder<
        Scalar,
        <<S1 as CombineShift<S2>>::Output as CombineShift<<S2 as CombineShift<S3>>::Output>>::Output,
        <<D1 as CombineDim<D2>>::Output as CombineDim<<D2 as CombineDim<D3>>::Output>>::Output,
    >,
    String,
>
where
    S1: ShiftState + CombineShift<S2>,
    S2: ShiftState + CombineShift<S3>,
    S3: ShiftState,
    D1: Dimensionality + CombineDim<D2>,
    D2: Dimensionality + CombineDim<D3>,
    D3: Dimensionality,
    <S1 as CombineShift<S2>>::Output: CombineShift<<S2 as CombineShift<S3>>::Output>,
    <D1 as CombineDim<D2>>::Output: CombineDim<<D2 as CombineDim<D3>>::Output>,
{
    let orientation = seg.direction().clone();
    let endpoint = seg.target_expanded();

    if !cross {
        let targets = endpoint.to(target, false)?;
        let result = orientation.angle(&targets, false)?;
        Ok(result.define("target_angle"))
    } else {
        let n = endpoint.cardinality();
        let m = target.cardinality();

        let replicated: Vec<usize> = (0..n).flat_map(|i| std::iter::repeat_n(i, m)).collect();
        let origins_expanded = endpoint.select(&replicated)?;

        let tiled: Vec<usize> = (0..n).flat_map(|_| 0..m).collect();
        let targets_expanded = target.select(&tiled)?;

        let target_vecs = origins_expanded.to(&targets_expanded, false)?;
        let orientation_expanded = orientation.select(&replicated)?;

        let result = orientation_expanded.angle(&target_vecs, false)?;
        Ok(result.define("target_angle"))
    }
}
