//! Operations on points.

use std::sync::Arc;

use crate::layout::{IntoLayout, SelectIndex, select_sub_layout};
use crate::logical::LogicalNode;
#[cfg(test)]
use crate::primitives::BroadcastMode;
use crate::primitives::FillMode;
use crate::types::{
    CombineDim, CombineShift, Dimensionality, HasShift, Point, Scalar, ShiftState, Static,
    Temporal, Unshifted, Vector,
};

use super::ExprBuilder;

impl ExprBuilder<Point, Unshifted, Temporal> {
    /// Read a temporal source of points, an array (T×N×2).
    ///
    /// # Arguments
    /// * `name` - Name identifier for the input source
    /// * `layout_or_card` - Either a `usize` cardinality or a `&Layout` with named entries.
    ///
    /// # Panics
    /// Panics if cardinality is 0.
    ///
    /// # Example
    /// ```
    /// use postural_features::builder::ExprBuilder;
    /// use postural_features::types::Point;
    ///
    /// let coords = ExprBuilder::<Point>::new("pose", 17);
    /// ```
    pub fn new(name: &str, layout_or_card: impl IntoLayout) -> Self {
        Self::source(name, layout_or_card, true, 2)
    }
}

impl ExprBuilder<Point, Unshifted, Static> {
    /// Read a static source of points, an array (N×2) that is the same at every
    /// timestamp.
    ///
    /// # Arguments
    /// * `name` - Name identifier for the input source
    /// * `layout_or_card` - Either a `usize` cardinality or a `&Layout` with named entries.
    ///
    /// # Panics
    /// Panics if cardinality is 0.
    ///
    /// # Example
    /// ```
    /// use postural_features::builder::StaticPoint;
    ///
    /// let reference = StaticPoint::new("reference", 3);
    /// ```
    pub fn new(name: &str, layout_or_card: impl IntoLayout) -> Self {
        Self::source(name, layout_or_card, false, 2)
    }
}

impl<S: ShiftState, D: Dimensionality> ExprBuilder<Point, S, D> {
    /// Select a subset of points by indices or names.
    ///
    /// Preserves the shift state and dimensionality of the parent expression.
    /// Accepts `&[usize]` for index-based selection or `&[&str]` for name-based
    /// selection (requires a layout).
    ///
    /// # Arguments
    /// * `indices` - Slice of point indices or names to select.
    ///
    /// # Errors
    /// Returns an error if any index is out of bounds or any name is not found
    /// in the layout.
    ///
    /// # Example
    /// ```
    /// use postural_features::builder::ExprBuilder;
    /// use postural_features::types::Point;
    ///
    /// let coords = ExprBuilder::<Point>::new("pose", 17);
    /// let subset = coords.select(&[0, 1, 2]).unwrap(); // Select first 3 points
    /// ```
    pub fn select<I: SelectIndex>(
        &self,
        indices: &[I],
    ) -> Result<ExprBuilder<Point, S, D>, String> {
        let resolved: Vec<usize> = indices
            .iter()
            .map(|idx| idx.resolve(self.layout.as_deref(), self.node.cardinality()))
            .collect::<Result<Vec<_>, _>>()?;

        let layout = select_sub_layout(self.layout.as_deref(), &resolved);
        let node = LogicalNode::select(self.n(), resolved)?;

        Ok(ExprBuilder {
            node: Arc::new(node),
            layout,
            _marker: std::marker::PhantomData,
        })
    }

    /// Absolute value of all components, or of those in `indices`.
    ///
    /// - `dim: None` or `Some(0)` - `indices` are features, for both x and y
    /// - `dim: Some(1)` - `indices` are components, 0 for x and 1 for y
    ///
    /// # Returns
    /// * `Ok(ExprBuilder)` - Point expression with absolute values applied
    /// * `Err(String)` - If any index is out of bounds
    pub fn absolute(
        &self,
        indices: Option<&[usize]>,
        dim: Option<usize>,
    ) -> Result<ExprBuilder<Point, S, D>, String> {
        let node = LogicalNode::absolute(self.n(), indices, dim.unwrap_or(0))?;
        Ok(ExprBuilder {
            node,
            layout: self.layout.clone(),
            _marker: std::marker::PhantomData,
        })
    }

    /// Flatten this point to a scalar by interleaving x and y components.
    ///
    /// Converts N×2 layout to 2N×1: `[x0, y0, x1, y1, ..., xN-1, yN-1]`
    ///
    /// Output cardinality = self.cardinality() × 2.
    ///
    /// # Example
    /// ```
    /// use postural_features::builder::ExprBuilder;
    /// use postural_features::types::Point;
    ///
    /// let coords = ExprBuilder::<Point>::new("pose", 3);
    /// let flat = coords.flatten(); // cardinality 6 (3 points × 2 components)
    /// assert_eq!(flat.cardinality(), 6);
    /// ```
    pub fn flatten(&self) -> ExprBuilder<Scalar, S, D> {
        self.wrap_same_shift(LogicalNode::flatten(self.n(), false))
    }

    /// Create displacement vectors from these points to target points.
    ///
    /// Returns `target - self` for each pair of points. The result is shifted if one
    /// of them is, and static if both are.
    ///
    /// # Arguments
    /// * `target` - Target points to compute displacement to
    /// * `cross` - If true, compute all pairwise displacements (cross product).
    ///   If false, pair element-wise. One point broadcasts to any number.
    ///
    /// # Returns
    /// * `Ok(ExprBuilder)` - Displacement vector expression
    /// * `Err(String)` - Cardinality mismatch error (only for element-wise mode)
    ///
    /// # Example
    /// ```
    /// use postural_features::builder::ExprBuilder;
    /// use postural_features::types::Point;
    ///
    /// let coords = ExprBuilder::<Point>::new("pose", 17);
    /// let shoulders = coords.select(&[0, 1])?;
    /// let elbows = coords.select(&[2, 3])?;
    ///
    /// // Element-wise: shoulder[0]->elbow[0], shoulder[1]->elbow[1]
    /// let upper_arms = shoulders.to(&elbows, false)?;
    ///
    /// // Cross product: all 4 combinations
    /// let all_pairs = shoulders.to(&elbows, true)?;
    /// # Ok::<(), String>(())
    /// ```
    #[allow(clippy::type_complexity)]
    pub fn to<S2: ShiftState, D2: Dimensionality>(
        &self,
        target: &ExprBuilder<Point, S2, D2>,
        cross: bool,
    ) -> Result<
        ExprBuilder<Vector, <S as CombineShift<S2>>::Output, <D as CombineDim<D2>>::Output>,
        String,
    >
    where
        S: CombineShift<S2>,
        D: CombineDim<D2>,
    {
        let node = LogicalNode::displacement(self.n(), target.n(), cross.into())?;
        Ok(ExprBuilder {
            node: Arc::new(node),
            layout: None,
            _marker: std::marker::PhantomData,
        })
    }
}

impl ExprBuilder<Point, HasShift, Temporal> {
    /// Resolve the boundary timestamps the shifts beneath this expression
    /// cannot compute, and transition from `HasShift` to `Unshifted`.
    ///
    /// A timestamp is a boundary one for a feature when an offset that feature
    /// reads falls outside the time axis there. Every other timestamp is
    /// computed from real samples. The fill never enters that computation.
    ///
    /// # Arguments
    /// * `fill` - What a boundary timestamp takes:
    ///   - `FillMode::Constant(v)` - `v` in every component
    ///   - `FillMode::Edge` - a copy of the nearest timestamp that is not a
    ///     boundary one, or NaN where the time axis contains none
    ///
    /// # Example
    /// ```
    /// use postural_features::builder::ExprBuilder;
    /// use postural_features::types::Point;
    /// use postural_features::primitives::{BroadcastMode, FillMode};
    ///
    /// let coords = ExprBuilder::<Point>::new("pose", 17);
    /// let current = coords.select(&[0, 1, 2]).unwrap();
    /// let previous = current.shift(&[-1], BroadcastMode::ElementWise).unwrap();
    /// let finalized = previous.finalize_shift(FillMode::Edge);
    /// ```
    pub fn finalize_shift(&self, fill: FillMode) -> ExprBuilder<Point, Unshifted, Temporal> {
        self.wrap(LogicalNode::finalize_shift(self.n(), fill))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_point_new() {
        let coords = ExprBuilder::<Point>::new("pose", 17);
        match coords.node() {
            LogicalNode::InputSource {
                name, cardinality, ..
            } => {
                assert_eq!(name, "pose");
                assert_eq!(*cardinality, 17);
            }
            _ => panic!("Expected InputSource"),
        }
    }

    #[test]
    fn test_point_select() {
        let coords = ExprBuilder::<Point>::new("pose", 10);
        let subset = coords.select(&[1, 3, 5]).unwrap();
        match subset.node() {
            LogicalNode::Select { indices, .. } => {
                assert_eq!(indices, &[1, 3, 5]);
            }
            _ => panic!("Expected Select"),
        }
    }

    #[test]
    fn test_point_shift() {
        let coords = ExprBuilder::<Point>::new("pose", 10);
        let shifted: ExprBuilder<Point, HasShift, Temporal> = coords
            .select(&[0])
            .unwrap()
            .shift(&[-5], BroadcastMode::ElementWise)
            .unwrap();
        match shifted.node() {
            LogicalNode::Shift { shifts, .. } => {
                assert_eq!(shifts, &[-5]);
            }
            _ => panic!("Expected Shift"),
        }
    }

    #[test]
    fn test_point_multi_shift() {
        let coords = ExprBuilder::<Point>::new("pose", 10);
        let shifted: ExprBuilder<Point, HasShift, Temporal> = coords
            .select(&[0, 1, 2])
            .unwrap()
            .shift(&[-1, -2, -3], BroadcastMode::Cross)
            .unwrap();
        match shifted.node() {
            LogicalNode::Shift { shifts, mode, .. } => {
                assert_eq!(shifts, &[-1, -2, -3]);
                assert_eq!(*mode, BroadcastMode::Cross);
            }
            _ => panic!("Expected Shift"),
        }
    }

    #[test]
    fn test_point_to_elementwise() {
        let coords = ExprBuilder::<Point>::new("pose", 10);
        let p1 = coords.select(&[0, 1]).unwrap();
        let p2 = coords.select(&[2, 3]).unwrap();
        let vec: ExprBuilder<Vector, Unshifted, Temporal> = p1.to(&p2, false).unwrap();
        match vec.node() {
            LogicalNode::Displacement { mode, .. } => {
                assert_eq!(*mode, BroadcastMode::ElementWise);
            }
            _ => panic!("Expected Displacement"),
        }
    }

    #[test]
    fn test_point_to_cross() {
        let coords = ExprBuilder::<Point>::new("pose", 10);
        let p1 = coords.select(&[0, 1]).unwrap();
        let p2 = coords.select(&[2, 3]).unwrap();
        let vec: ExprBuilder<Vector, Unshifted, Temporal> = p1.to(&p2, true).unwrap();
        match vec.node() {
            LogicalNode::Displacement { mode, .. } => {
                assert_eq!(*mode, BroadcastMode::Cross);
            }
            _ => panic!("Expected Displacement"),
        }
    }

    #[test]
    fn test_point_to_preserves_shift_state() {
        let coords = ExprBuilder::<Point>::new("pose", 10);
        let current = coords.select(&[0, 1, 2]).unwrap();
        let previous: ExprBuilder<Point, HasShift, Temporal> =
            current.shift(&[-1], BroadcastMode::ElementWise).unwrap();

        // Unshifted + HasShift = HasShift
        let velocity_vec: ExprBuilder<Vector, HasShift, Temporal> =
            current.to(&previous, false).unwrap();
        assert!(matches!(
            velocity_vec.node(),
            LogicalNode::Displacement { .. }
        ));
    }

    #[test]
    fn test_point_chain() {
        let coords = ExprBuilder::<Point>::new("pose", 10);
        let current = coords.select(&[0, 1, 2]).unwrap();
        let previous: ExprBuilder<Point, HasShift, Temporal> =
            current.shift(&[-1], BroadcastMode::ElementWise).unwrap();
        let _velocity_vec: ExprBuilder<Vector, HasShift, Temporal> =
            current.to(&previous, false).unwrap();
    }

    #[test]
    fn test_point_finalize_shift() {
        let coords = ExprBuilder::<Point>::new("pose", 10);
        let shifted: ExprBuilder<Point, HasShift, Temporal> = coords
            .select(&[0])
            .unwrap()
            .shift(&[-1], BroadcastMode::ElementWise)
            .unwrap();
        let finalized: ExprBuilder<Point, Unshifted, Temporal> =
            shifted.finalize_shift(FillMode::Edge);
        match finalized.node() {
            LogicalNode::FinalizeShift { fill, .. } => {
                assert_eq!(*fill, FillMode::Edge);
            }
            _ => panic!("Expected FinalizeShift"),
        }
    }

    #[test]
    fn test_static_point_new() {
        use super::super::StaticPoint;
        let reference = StaticPoint::new("ref", 3);
        match reference.node() {
            LogicalNode::StaticInputSource {
                name, cardinality, ..
            } => {
                assert_eq!(name, "ref");
                assert_eq!(*cardinality, 3);
            }
            _ => panic!("Expected StaticInputSource"),
        }
    }

    #[test]
    fn test_static_point_select() {
        use super::super::StaticPoint;
        let reference = StaticPoint::new("ref", 5);
        let subset = reference.select(&[0, 2, 4]).unwrap();
        match subset.node() {
            LogicalNode::Select { indices, .. } => {
                assert_eq!(indices, &[0, 2, 4]);
            }
            _ => panic!("Expected Select"),
        }
    }

    #[test]
    fn test_static_to_static() {
        use super::super::{StaticPoint, StaticVector};
        let ref1 = StaticPoint::new("ref", 3);
        let ref2 = StaticPoint::new("ref", 3);
        // Static + Static = Static
        let _vec: StaticVector = ref1.to(&ref2, false).unwrap();
    }

    #[test]
    fn test_temporal_to_static_is_temporal() {
        let temporal = ExprBuilder::<Point>::new("pose", 3);
        let static_ref = ExprBuilder::<Point, Unshifted, Static>::new("ref", 3);
        // Temporal + Static = Temporal
        let vec: ExprBuilder<Vector, Unshifted, Temporal> =
            temporal.to(&static_ref, false).unwrap();
        assert!(matches!(vec.node(), LogicalNode::Displacement { .. }));
    }

    #[test]
    fn test_static_to_temporal_is_temporal() {
        use super::super::StaticPoint;
        let static_ref = StaticPoint::new("ref", 3);
        let temporal = ExprBuilder::<Point>::new("pose", 3);
        // Static + Temporal = Temporal
        let vec: ExprBuilder<Vector, Unshifted, Temporal> =
            static_ref.to(&temporal, false).unwrap();
        assert!(matches!(vec.node(), LogicalNode::Displacement { .. }));
    }
}
