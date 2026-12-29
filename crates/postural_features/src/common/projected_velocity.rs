use crate::builder::ExprBuilder;
use crate::primitives::{BroadcastMode, FillMode};
use crate::types::{
    CombineDim, CombineShift, Dimensionality, Point, ShiftState, Temporal, Unshifted, Vector,
};

use super::velocity;

/// The velocity along a direction (x) and across it (y).
///
/// `cross` applies to the pairs of points and windows and to the pairs of
/// velocities and directions.
#[allow(clippy::type_complexity)]
pub fn projected_velocity<S, D>(
    point: &ExprBuilder<Point, Unshifted, Temporal>,
    direction: &ExprBuilder<Vector, S, D>,
    windows: &[i32],
    fill: FillMode,
    cross: bool,
) -> Result<
    ExprBuilder<
        Vector,
        <Unshifted as CombineShift<S>>::Output,
        <Temporal as CombineDim<D>>::Output,
    >,
    String,
>
where
    S: ShiftState,
    D: Dimensionality,
    Unshifted: CombineShift<S>,
    Temporal: CombineDim<D>,
{
    let mode = BroadcastMode::from(cross);
    let vel = velocity(point, windows, fill, mode)?;
    let decomposed = vel.project_components(direction, cross)?;
    Ok(decomposed.define("projected_velocity"))
}
