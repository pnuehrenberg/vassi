//! Operations on vectors.

use std::sync::Arc;

use crate::layout::IntoLayout;
use crate::logical::LogicalNode;
use crate::primitives::{BroadcastMode, FillMode, OpType};
use crate::types::{
    CombineDim, CombineShift, Dimensionality, HasShift, Scalar, ShiftState, Static, Temporal,
    Unshifted, Vector,
};

use super::{ExprBuilder, IntoScalarNode};

impl ExprBuilder<Vector, Unshifted, Temporal> {
    /// Read a temporal source of vectors, an array (T×N×2).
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
    /// use postural_features::types::Vector;
    ///
    /// let heading = ExprBuilder::<Vector>::new("heading", 4);
    /// ```
    pub fn new(name: &str, layout_or_card: impl IntoLayout) -> Self {
        Self::source(name, layout_or_card, true, 2)
    }
}

impl ExprBuilder<Vector, Unshifted, Static> {
    /// Read a static source of vectors, an array (N×2) that is the same at every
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
    /// use postural_features::builder::StaticVector;
    ///
    /// let arena_axis = StaticVector::new("arena_axis", 2);
    /// ```
    pub fn new(name: &str, layout_or_card: impl IntoLayout) -> Self {
        Self::source(name, layout_or_card, false, 2)
    }
}

impl<S: ShiftState, D: Dimensionality> ExprBuilder<Vector, S, D> {
    /// Select a subset of vectors by feature indices.
    ///
    /// Preserves the shift state and dimensionality of the parent expression.
    ///
    /// # Arguments
    /// * `indices` - Slice of feature indices to select.
    ///
    /// # Errors
    /// Returns an error if any index is out of bounds.
    ///
    /// # Example
    /// ```
    /// use postural_features::builder::ExprBuilder;
    /// use postural_features::types::Point;
    ///
    /// let coords = ExprBuilder::<Point>::new("pose", 10);
    /// let vecs = coords.select(&[0, 1, 2]).unwrap()
    ///     .to(&coords.select(&[3, 4, 5]).unwrap(), false).unwrap();
    /// let subset = vecs.select(&[0, 2]).unwrap(); // Select first and third vectors
    /// assert_eq!(subset.cardinality(), 2);
    /// ```
    pub fn select(&self, indices: &[usize]) -> Result<ExprBuilder<Vector, S, D>, String> {
        let node = LogicalNode::select(self.n(), indices.to_vec())?;
        Ok(ExprBuilder {
            node: Arc::new(node),
            layout: None,
            _marker: std::marker::PhantomData,
        })
    }

    /// Compute the Euclidean magnitude (length) of each vector.
    ///
    /// Preserves the shift state and dimensionality of the parent expression.
    ///
    /// # Example
    /// ```
    /// use postural_features::builder::ExprBuilder;
    /// use postural_features::types::Point;
    ///
    /// let coords = ExprBuilder::<Point>::new("pose", 10);
    /// let vec = coords.select(&[0]).unwrap().to(&coords.select(&[1]).unwrap(), false).unwrap();
    /// let distance = vec.magnitude(); // Euclidean distance between points
    /// ```
    pub fn magnitude(&self) -> ExprBuilder<Scalar, S, D> {
        self.wrap_same_shift(LogicalNode::magnitude(self.n()))
    }

    /// Flatten this vector to a scalar by interleaving x and y components.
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
    /// let vec = coords.select(&[0]).unwrap().to(&coords.select(&[1]).unwrap(), false).unwrap();
    /// let flat = vec.flatten(); // cardinality 2 (1 vector × 2 components)
    /// assert_eq!(flat.cardinality(), 2);
    /// ```
    pub fn flatten(&self) -> ExprBuilder<Scalar, S, D> {
        self.wrap_same_shift(LogicalNode::flatten(self.n(), true))
    }

    /// Compute the signed angle between this vector and another.
    ///
    /// Returns the angle in radians in [-pi, pi], positive for a counter-clockwise
    /// rotation from self to other, and 0.0 for a vector of zero length.
    /// The shift state and dimensionality are combined from both operands.
    ///
    /// # Arguments
    /// * `other` - The other vector to compute angle to
    /// * `cross` - If true, compute all pairwise angles (cross product).
    ///   If false, compute element-wise.
    ///
    /// # Returns
    /// * `Ok(ExprBuilder)` - Angle scalar expression
    /// * `Err(String)` - Cardinality mismatch error (only for element-wise mode)
    ///
    /// # Example
    /// ```
    /// use postural_features::builder::ExprBuilder;
    /// use postural_features::types::Point;
    ///
    /// let coords = ExprBuilder::<Point>::new("pose", 10);
    /// let upper_arm = coords.select(&[0])?.to(&coords.select(&[1])?, false)?;
    /// let forearm = coords.select(&[1])?.to(&coords.select(&[2])?, false)?;
    /// let elbow_angle = upper_arm.angle(&forearm, false)?;
    /// # Ok::<(), String>(())
    /// ```
    #[allow(clippy::type_complexity)]
    pub fn angle<S2: ShiftState, D2: Dimensionality>(
        &self,
        other: &ExprBuilder<Vector, S2, D2>,
        cross: bool,
    ) -> Result<
        ExprBuilder<Scalar, <S as CombineShift<S2>>::Output, <D as CombineDim<D2>>::Output>,
        String,
    >
    where
        S: CombineShift<S2>,
        D: CombineDim<D2>,
    {
        let node = LogicalNode::angle(self.n(), other.n(), cross.into())?;
        Ok(ExprBuilder {
            node: Arc::new(node),
            layout: self.layout.clone(),
            _marker: std::marker::PhantomData,
        })
    }

    /// Compute the cosine similarity (alignment) between this vector and another.
    ///
    /// Returns a value between -1.0 (opposite) and 1.0 (parallel), with 0.0 for
    /// perpendicular vectors. A vector of zero length gives NaN.
    /// The shift state and dimensionality are combined from both operands.
    ///
    /// # Arguments
    /// * `other` - The other vector to compute alignment with
    /// * `cross` - If true, compute all pairwise alignments (cross product).
    ///   If false, compute element-wise.
    ///
    /// # Returns
    /// * `Ok(ExprBuilder)` - Alignment scalar expression
    /// * `Err(String)` - Cardinality mismatch error (only for element-wise mode)
    ///
    /// # Example
    /// ```
    /// use postural_features::builder::ExprBuilder;
    /// use postural_features::types::Point;
    ///
    /// let coords = ExprBuilder::<Point>::new("pose", 10);
    /// let v1 = coords.select(&[0])?.to(&coords.select(&[1])?, false)?;
    /// let v2 = coords.select(&[1])?.to(&coords.select(&[2])?, false)?;
    /// let alignment = v1.alignment(&v2, false)?;
    /// # Ok::<(), String>(())
    /// ```
    #[allow(clippy::type_complexity)]
    pub fn alignment<S2: ShiftState, D2: Dimensionality>(
        &self,
        other: &ExprBuilder<Vector, S2, D2>,
        cross: bool,
    ) -> Result<
        ExprBuilder<Scalar, <S as CombineShift<S2>>::Output, <D as CombineDim<D2>>::Output>,
        String,
    >
    where
        S: CombineShift<S2>,
        D: CombineDim<D2>,
    {
        let node = LogicalNode::alignment(self.n(), other.n(), cross.into())?;
        Ok(ExprBuilder {
            node: Arc::new(node),
            layout: self.layout.clone(),
            _marker: std::marker::PhantomData,
        })
    }

    /// Project this vector onto another vector.
    ///
    /// Returns (self . onto / |onto|^2) * onto, which is NaN for an `onto` of zero
    /// length.
    /// The shift state and dimensionality are combined from both operands.
    ///
    /// # Arguments
    /// * `onto` - The vector to project onto
    /// * `cross` - If true, compute all pairwise projections (cross product).
    ///   If false, compute element-wise.
    ///
    /// # Returns
    /// * `Ok(ExprBuilder)` - Projected vector expression
    /// * `Err(String)` - Cardinality mismatch error (only for element-wise mode)
    ///
    /// # Example
    /// ```
    /// use postural_features::builder::ExprBuilder;
    /// use postural_features::types::Point;
    /// use postural_features::primitives::BroadcastMode;
    ///
    /// let coords = ExprBuilder::<Point>::new("pose", 10);
    /// let arm_motion = coords.select(&[3])?.to(
    ///     &coords.select(&[3])?.shift(&[-1], BroadcastMode::ElementWise)?,
    ///     false
    /// )?;
    /// let torso_axis = coords.select(&[0])?.to(&coords.select(&[1])?, false)?;
    /// let vertical_component = arm_motion.project(&torso_axis, false)?;
    /// # Ok::<(), String>(())
    /// ```
    #[allow(clippy::type_complexity)]
    pub fn project<S2: ShiftState, D2: Dimensionality>(
        &self,
        onto: &ExprBuilder<Vector, S2, D2>,
        cross: bool,
    ) -> Result<
        ExprBuilder<Vector, <S as CombineShift<S2>>::Output, <D as CombineDim<D2>>::Output>,
        String,
    >
    where
        S: CombineShift<S2>,
        D: CombineDim<D2>,
    {
        let node = LogicalNode::project(self.n(), onto.n(), cross.into())?;
        Ok(ExprBuilder {
            node: Arc::new(node),
            layout: self.layout.clone(),
            _marker: std::marker::PhantomData,
        })
    }

    /// Compute the scalar projection coefficient of this vector onto another.
    ///
    /// Returns t = dot(self, onto) / dot(onto, onto), the scalar factor such that
    /// the projection of `self` equals t * onto. An `onto` of zero length gives NaN.
    ///
    /// # Arguments
    /// * `onto` - The vector to project onto
    /// * `cross` - If true, compute all pairwise projections (cross product).
    ///   If false, compute element-wise.
    ///
    /// # Example
    /// ```
    /// use postural_features::builder::ExprBuilder;
    /// use postural_features::types::Point;
    ///
    /// let coords = ExprBuilder::<Point>::new("pose", 10);
    /// let motion = coords.select(&[0])?.to(&coords.select(&[1])?, false)?;
    /// let axis = coords.select(&[2])?.to(&coords.select(&[3])?, false)?;
    /// let coeff = motion.project_scalar(&axis, false)?;
    /// # Ok::<(), String>(())
    /// ```
    #[allow(clippy::type_complexity)]
    pub fn project_scalar<S2: ShiftState, D2: Dimensionality>(
        &self,
        onto: &ExprBuilder<Vector, S2, D2>,
        cross: bool,
    ) -> Result<
        ExprBuilder<Scalar, <S as CombineShift<S2>>::Output, <D as CombineDim<D2>>::Output>,
        String,
    >
    where
        S: CombineShift<S2>,
        D: CombineDim<D2>,
    {
        let node = LogicalNode::project_scalar(self.n(), onto.n(), cross.into())?;
        Ok(ExprBuilder {
            node: Arc::new(node),
            layout: self.layout.clone(),
            _marker: std::marker::PhantomData,
        })
    }

    /// Compute the rejection of this vector from another.
    ///
    /// The rejection is the component of `self` perpendicular to `onto`:
    /// `self - project(self, onto)`. An `onto` of zero length gives NaN.
    ///
    /// # Arguments
    /// * `onto` - The vector to reject from
    /// * `cross` - If true, compute all pairwise rejections (cross product).
    ///   If false, compute element-wise.
    ///
    /// # Returns
    /// * `Ok(ExprBuilder)` - Rejection vector expression
    /// * `Err(String)` - Cardinality mismatch error
    ///
    /// # Example
    /// ```
    /// use postural_features::builder::ExprBuilder;
    /// use postural_features::types::Point;
    ///
    /// let coords = ExprBuilder::<Point>::new("pose", 10);
    /// let motion = coords.select(&[0])?.to(&coords.select(&[1])?, false)?;
    /// let axis = coords.select(&[2])?.to(&coords.select(&[3])?, false)?;
    /// let perpendicular = motion.reject(&axis, false)?;
    /// # Ok::<(), String>(())
    /// ```
    #[allow(clippy::type_complexity)]
    pub fn reject<S2: ShiftState, D2: Dimensionality>(
        &self,
        onto: &ExprBuilder<Vector, S2, D2>,
        cross: bool,
    ) -> Result<
        ExprBuilder<Vector, <S as CombineShift<S2>>::Output, <D as CombineDim<D2>>::Output>,
        String,
    >
    where
        S: CombineShift<S2>,
        D: CombineDim<D2>,
    {
        let node = LogicalNode::reject(self.n(), onto.n(), cross.into())?;
        Ok(ExprBuilder {
            node: Arc::new(node),
            layout: self.layout.clone(),
            _marker: std::marker::PhantomData,
        })
    }

    /// Decompose this vector into parallel and perpendicular components
    /// relative to another vector.
    ///
    /// Returns a vector with the signed length along `onto` as x and the signed
    /// length across it as y, positive counter-clockwise from `onto`. An `onto` of
    /// zero length gives NaN.
    ///
    /// # Arguments
    /// * `onto` - The reference direction vector
    /// * `cross` - If true, compute all pairwise decompositions (cross product).
    ///   If false, compute element-wise.
    ///
    /// # Returns
    /// * `Ok(ExprBuilder)` - Vector where x=parallel, y=perpendicular
    /// * `Err(String)` - Cardinality mismatch error (only for element-wise mode)
    ///
    /// # Example
    /// ```
    /// use postural_features::builder::ExprBuilder;
    /// use postural_features::types::Point;
    ///
    /// let coords = ExprBuilder::<Point>::new("pose", 10);
    /// let motion = coords.select(&[0])?.to(&coords.select(&[1])?, false)?;
    /// let body_axis = coords.select(&[2])?.to(&coords.select(&[3])?, false)?;
    /// let components = motion.project_components(&body_axis, false)?;
    /// # Ok::<(), String>(())
    /// ```
    #[allow(clippy::type_complexity)]
    pub fn project_components<S2: ShiftState, D2: Dimensionality>(
        &self,
        onto: &ExprBuilder<Vector, S2, D2>,
        cross: bool,
    ) -> Result<
        ExprBuilder<Vector, <S as CombineShift<S2>>::Output, <D as CombineDim<D2>>::Output>,
        String,
    >
    where
        S: CombineShift<S2>,
        D: CombineDim<D2>,
    {
        let node = LogicalNode::project_components(self.n(), onto.n(), cross.into())?;
        Ok(ExprBuilder {
            node: Arc::new(node),
            layout: self.layout.clone(),
            _marker: std::marker::PhantomData,
        })
    }

    /// Subtract another vector from this one element-wise.
    ///
    /// The shift state and dimensionality are combined from both operands.
    ///
    /// # Returns
    /// * `Ok(ExprBuilder)` - Difference vector expression
    /// * `Err(String)` - Cardinality mismatch error
    #[allow(clippy::type_complexity)]
    pub fn subtract<S2: ShiftState, D2: Dimensionality>(
        &self,
        other: &ExprBuilder<Vector, S2, D2>,
    ) -> Result<
        ExprBuilder<Vector, <S as CombineShift<S2>>::Output, <D as CombineDim<D2>>::Output>,
        String,
    >
    where
        S: CombineShift<S2>,
        D: CombineDim<D2>,
    {
        let node =
            LogicalNode::binary_op(OpType::Sub, self.n(), other.n(), BroadcastMode::ElementWise)?;
        Ok(ExprBuilder {
            node: Arc::new(node),
            layout: self.layout.clone(),
            _marker: std::marker::PhantomData,
        })
    }

    /// Divide this vector by a scalar expression or constant.
    ///
    /// Preserves the shift state and dimensionality of the vector.
    ///
    /// # Returns
    /// * `Ok(ExprBuilder)` - Scaled vector expression
    /// * `Err(String)` - Cardinality mismatch error
    ///
    /// # Example
    /// ```
    /// use postural_features::builder::ExprBuilder;
    /// use postural_features::types::Point;
    ///
    /// let coords = ExprBuilder::<Point>::new("pose", 10);
    /// let v = coords.select(&[0])?.to(&coords.select(&[1])?, false)?;
    /// let half = v.divide(2.0)?;  // Divide by constant
    ///
    /// let mag = v.magnitude();
    /// let unit = v.divide(&mag)?;  // Divide by scalar expression
    /// # Ok::<(), String>(())
    /// ```
    pub fn divide(&self, scalar: impl IntoScalarNode) -> Result<ExprBuilder<Vector, S, D>, String> {
        let scalar_node = Arc::new(scalar.into_scalar_node());
        let node = LogicalNode::binary_op(
            OpType::Div,
            self.n(),
            scalar_node,
            BroadcastMode::ElementWise,
        )?;
        Ok(ExprBuilder {
            node: Arc::new(node),
            layout: self.layout.clone(),
            _marker: std::marker::PhantomData,
        })
    }

    /// Absolute value of all components, or of those in `indices`.
    ///
    /// - `dim: None` or `Some(0)` - `indices` are features, for both x and y
    /// - `dim: Some(1)` - `indices` are components, 0 for x and 1 for y
    ///
    /// # Returns
    /// * `Ok(ExprBuilder)` - Vector expression with absolute values applied
    /// * `Err(String)` - If any index is out of bounds
    ///
    /// # Example
    /// ```
    /// use postural_features::builder::ExprBuilder;
    /// use postural_features::types::Point;
    ///
    /// let coords = ExprBuilder::<Point>::new("pose", 3);
    /// let v = coords.select(&[0, 1, 2]).unwrap()
    ///     .to(&coords.select(&[1, 2, 0]).unwrap(), false).unwrap();
    ///
    /// // x and y of the features 0 and 2
    /// let abs_k = v.absolute(Some(&[0, 2]), None)?;
    ///
    /// // y of every feature
    /// let abs_y = v.absolute(Some(&[1]), Some(1))?;
    /// # Ok::<(), String>(())
    /// ```
    pub fn absolute(
        &self,
        indices: Option<&[usize]>,
        dim: Option<usize>,
    ) -> Result<ExprBuilder<Vector, S, D>, String> {
        let node = LogicalNode::absolute(self.n(), indices, dim.unwrap_or(0))?;
        Ok(ExprBuilder {
            node,
            layout: self.layout.clone(),
            _marker: std::marker::PhantomData,
        })
    }

    /// Multiply this vector by a scalar expression or constant.
    ///
    /// Preserves the shift state and dimensionality of the vector.
    ///
    /// # Returns
    /// * `Ok(ExprBuilder)` - Scaled vector expression
    /// * `Err(String)` - Cardinality mismatch error
    ///
    /// # Example
    /// ```
    /// use postural_features::builder::ExprBuilder;
    /// use postural_features::types::Point;
    ///
    /// let coords = ExprBuilder::<Point>::new("pose", 10);
    /// let v = coords.select(&[0])?.to(&coords.select(&[1])?, false)?;
    /// let doubled = v.multiply(2.0)?;  // Multiply by constant
    /// # Ok::<(), String>(())
    /// ```
    pub fn multiply(
        &self,
        scalar: impl IntoScalarNode,
    ) -> Result<ExprBuilder<Vector, S, D>, String> {
        let scalar_node = Arc::new(scalar.into_scalar_node());
        let node = LogicalNode::binary_op(
            OpType::Mul,
            self.n(),
            scalar_node,
            BroadcastMode::ElementWise,
        )?;
        Ok(ExprBuilder {
            node: Arc::new(node),
            layout: self.layout.clone(),
            _marker: std::marker::PhantomData,
        })
    }
}

impl ExprBuilder<Vector, HasShift, Temporal> {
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
    /// let coords = ExprBuilder::<Point>::new("pose", 10);
    /// let current = coords.select(&[0, 1, 2]).unwrap();
    /// let previous = current.shift(&[-1], BroadcastMode::ElementWise).unwrap();
    /// let velocity = current.to(&previous, false).unwrap()
    ///     .divide_dt()
    ///     .finalize_shift(FillMode::Edge);
    /// ```
    pub fn finalize_shift(&self, fill: FillMode) -> ExprBuilder<Vector, Unshifted, Temporal> {
        ExprBuilder {
            node: Arc::new(LogicalNode::finalize_shift(self.n(), fill)),
            layout: self.layout.clone(),
            _marker: std::marker::PhantomData,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builder::ExprBuilder;
    use crate::types::{Point, Unshifted};

    fn make_test_vec() -> ExprBuilder<Vector, Unshifted, Temporal> {
        let coords = ExprBuilder::<Point>::new("pose", 10);
        coords
            .select(&[0])
            .unwrap()
            .to(&coords.select(&[1]).unwrap(), false)
            .unwrap()
    }

    #[test]
    fn test_vector_select_basic() {
        let coords = ExprBuilder::<Point>::new("pose", 10);
        let vecs = coords
            .select(&[0, 1, 2])
            .unwrap()
            .to(&coords.select(&[3, 4, 5]).unwrap(), false)
            .unwrap();
        assert_eq!(vecs.cardinality(), 3);
        let subset = vecs.select(&[0, 2]).unwrap();
        assert_eq!(subset.cardinality(), 2);
    }

    #[test]
    fn test_vector_select_oob() {
        let coords = ExprBuilder::<Point>::new("pose", 10);
        let vecs = coords
            .select(&[0, 1])
            .unwrap()
            .to(&coords.select(&[2, 3]).unwrap(), false)
            .unwrap();
        assert!(vecs.select(&[5]).is_err());
    }

    #[test]
    fn test_vector_magnitude() {
        let vec = make_test_vec();
        let mag: ExprBuilder<Scalar, Unshifted, Temporal> = vec.magnitude();
        assert!(matches!(mag.node(), LogicalNode::Magnitude(_)));
    }

    #[test]
    fn test_vector_angle() {
        let coords = ExprBuilder::<Point>::new("pose", 10);
        let v1 = coords
            .select(&[0])
            .unwrap()
            .to(&coords.select(&[1]).unwrap(), false)
            .unwrap();
        let v2 = coords
            .select(&[1])
            .unwrap()
            .to(&coords.select(&[2]).unwrap(), false)
            .unwrap();
        let angle: ExprBuilder<Scalar, Unshifted, Temporal> = v1.angle(&v2, false).unwrap();
        match angle.node() {
            LogicalNode::Angle { mode, .. } => {
                assert_eq!(mode, &BroadcastMode::ElementWise);
            }
            _ => panic!("Expected Angle"),
        }
    }

    #[test]
    fn test_vector_angle_cross() {
        let coords = ExprBuilder::<Point>::new("pose", 10);
        let v1 = coords
            .select(&[0, 1])
            .unwrap()
            .to(&coords.select(&[1, 2]).unwrap(), false)
            .unwrap();
        let v2 = coords
            .select(&[2, 3])
            .unwrap()
            .to(&coords.select(&[3, 4]).unwrap(), false)
            .unwrap();
        let angle: ExprBuilder<Scalar, Unshifted, Temporal> = v1.angle(&v2, true).unwrap();
        match angle.node() {
            LogicalNode::Angle { mode, .. } => {
                assert_eq!(mode, &BroadcastMode::Cross);
            }
            _ => panic!("Expected Angle"),
        }
    }

    #[test]
    fn test_vector_project() {
        let coords = ExprBuilder::<Point>::new("pose", 10);
        let target = coords
            .select(&[0])
            .unwrap()
            .to(&coords.select(&[1]).unwrap(), false)
            .unwrap();
        let onto = coords
            .select(&[1])
            .unwrap()
            .to(&coords.select(&[2]).unwrap(), false)
            .unwrap();
        let proj: ExprBuilder<Vector, Unshifted, Temporal> = target.project(&onto, false).unwrap();
        match proj.node() {
            LogicalNode::Project { mode, .. } => {
                assert_eq!(mode, &BroadcastMode::ElementWise);
            }
            _ => panic!("Expected Project"),
        }
    }

    #[test]
    fn test_vector_subtract() {
        let coords = ExprBuilder::<Point>::new("pose", 10);
        let v1 = coords
            .select(&[0])
            .unwrap()
            .to(&coords.select(&[1]).unwrap(), false)
            .unwrap();
        let v2 = coords
            .select(&[1])
            .unwrap()
            .to(&coords.select(&[2]).unwrap(), false)
            .unwrap();
        let diff: ExprBuilder<Vector, Unshifted, Temporal> = v1.subtract(&v2).unwrap();
        match diff.node() {
            LogicalNode::BinaryOp { op, .. } => {
                assert_eq!(op, &OpType::Sub);
            }
            _ => panic!("Expected BinaryOp"),
        }
    }

    #[test]
    fn test_vector_divide_constant() {
        let vec = make_test_vec();
        let divided = vec.divide(2.0).unwrap();
        match divided.node() {
            LogicalNode::BinaryOp { op, right, .. } => {
                assert_eq!(op, &OpType::Div);
                assert!(matches!(right.as_ref(), LogicalNode::Constant(v) if *v == 2.0));
            }
            _ => panic!("Expected BinaryOp"),
        }
    }

    #[test]
    fn test_vector_multiply_constant() {
        let vec = make_test_vec();
        let scaled = vec.multiply(3.0).unwrap();
        match scaled.node() {
            LogicalNode::BinaryOp { op, right, .. } => {
                assert_eq!(op, &OpType::Mul);
                assert!(matches!(right.as_ref(), LogicalNode::Constant(v) if *v == 3.0));
            }
            _ => panic!("Expected BinaryOp"),
        }
    }

    #[test]
    fn test_vector_divide_dt() {
        let coords = ExprBuilder::<Point>::new("pose", 10);
        let current = coords.select(&[0, 1, 2]).unwrap();
        let previous: ExprBuilder<Point, HasShift, Temporal> =
            current.shift(&[-1], BroadcastMode::ElementWise).unwrap();
        let displacement: ExprBuilder<Vector, HasShift, Temporal> =
            current.to(&previous, false).unwrap();

        let velocity: ExprBuilder<Vector, HasShift, Temporal> = displacement.divide_dt();
        match velocity.node() {
            LogicalNode::BinaryOp { op, right, .. } => {
                assert_eq!(op, &OpType::Div);
                assert!(matches!(right.as_ref(), LogicalNode::TimeDelta { .. }));
            }
            _ => panic!("Expected BinaryOp with TimeDelta"),
        }
    }

    #[test]
    fn test_vector_complex_chain() {
        let coords = ExprBuilder::<Point>::new("pose", 10);
        let current = coords.select(&[0, 1, 2]).unwrap();
        let previous = current.shift(&[-1], BroadcastMode::ElementWise).unwrap();

        let displacement: ExprBuilder<Vector, HasShift, Temporal> =
            current.to(&previous, false).unwrap();
        let _velocity: ExprBuilder<Scalar, HasShift, Temporal> =
            displacement.magnitude().divide(1.0 / 30.0).unwrap();
    }

    #[test]
    fn test_vector_shift_state_propagation() {
        let coords = ExprBuilder::<Point>::new("pose", 10);
        let current = coords.select(&[0, 1, 2]).unwrap();
        let previous: ExprBuilder<Point, HasShift, Temporal> =
            current.shift(&[-1], BroadcastMode::ElementWise).unwrap();

        let vec: ExprBuilder<Vector, HasShift, Temporal> = current.to(&previous, false).unwrap();
        let mag: ExprBuilder<Scalar, HasShift, Temporal> = vec.magnitude();
        assert!(matches!(mag.node(), LogicalNode::Magnitude(_)));
    }

    #[test]
    fn test_vector_finalize_shift() {
        let coords = ExprBuilder::<Point>::new("pose", 10);
        let current = coords.select(&[0, 1, 2]).unwrap();
        let previous: ExprBuilder<Point, HasShift, Temporal> =
            current.shift(&[-1], BroadcastMode::ElementWise).unwrap();
        let displacement: ExprBuilder<Vector, HasShift, Temporal> =
            current.to(&previous, false).unwrap();

        let finalized: ExprBuilder<Vector, Unshifted, Temporal> =
            displacement.finalize_shift(FillMode::Edge);
        match finalized.node() {
            LogicalNode::FinalizeShift { fill, .. } => {
                assert_eq!(fill, &FillMode::Edge);
            }
            _ => panic!("Expected FinalizeShift"),
        }
    }

    #[test]
    fn test_vector_reject() {
        let coords = ExprBuilder::<Point>::new("pose", 10);
        let target = coords
            .select(&[0])
            .unwrap()
            .to(&coords.select(&[1]).unwrap(), false)
            .unwrap();
        let onto = coords
            .select(&[1])
            .unwrap()
            .to(&coords.select(&[2]).unwrap(), false)
            .unwrap();
        let rej: ExprBuilder<Vector, Unshifted, Temporal> = target.reject(&onto, false).unwrap();
        match rej.node() {
            LogicalNode::Reject { mode, .. } => {
                assert_eq!(mode, &BroadcastMode::ElementWise);
            }
            _ => panic!("Expected LogicalNode::Reject for reject"),
        }
    }

    #[test]
    fn test_vector_project_components() {
        let coords = ExprBuilder::<Point>::new("pose", 10);
        let target = coords
            .select(&[0])
            .unwrap()
            .to(&coords.select(&[1]).unwrap(), false)
            .unwrap();
        let onto = coords
            .select(&[1])
            .unwrap()
            .to(&coords.select(&[2]).unwrap(), false)
            .unwrap();
        let pc: ExprBuilder<Vector, Unshifted, Temporal> =
            target.project_components(&onto, false).unwrap();
        match pc.node() {
            LogicalNode::ProjectComponents { mode, .. } => {
                assert_eq!(mode, &BroadcastMode::ElementWise);
            }
            _ => panic!("Expected ProjectComponents"),
        }
    }

    #[test]
    fn test_vector_project_components_cross() {
        let coords = ExprBuilder::<Point>::new("pose", 10);
        let v1 = coords
            .select(&[0, 1])
            .unwrap()
            .to(&coords.select(&[1, 2]).unwrap(), false)
            .unwrap();
        let v2 = coords
            .select(&[2, 3])
            .unwrap()
            .to(&coords.select(&[3, 4]).unwrap(), false)
            .unwrap();
        let pc: ExprBuilder<Vector, Unshifted, Temporal> =
            v1.project_components(&v2, true).unwrap();
        match pc.node() {
            LogicalNode::ProjectComponents { mode, .. } => {
                assert_eq!(mode, &BroadcastMode::Cross);
            }
            _ => panic!("Expected ProjectComponents"),
        }
    }

    #[test]
    fn test_vector_shift_basic() {
        let coords = ExprBuilder::<Point>::new("pose", 10);
        let vec = coords
            .select(&[0, 1, 2])
            .unwrap()
            .to(&coords.select(&[3, 4, 5]).unwrap(), false)
            .unwrap();

        // The top-level node is the shift, over the displacement it applies to.
        let shifted: ExprBuilder<Vector, HasShift, Temporal> =
            vec.shift(&[-1], BroadcastMode::ElementWise).unwrap();
        match shifted.node() {
            LogicalNode::Shift { parent, shifts, .. } => {
                assert_eq!(shifts, &[-1]);
                match parent.as_ref() {
                    LogicalNode::Displacement { from, to, .. } => {
                        // The selections beneath it are untouched.
                        assert!(matches!(from.as_ref(), LogicalNode::Select { .. }));
                        assert!(matches!(to.as_ref(), LogicalNode::Select { .. }));
                    }
                    other => panic!("Expected Displacement under the shift, got {other:?}"),
                }
            }
            other => panic!("Expected Shift, got {other:?}"),
        }
        assert_eq!(shifted.cardinality(), 3);
    }
}
