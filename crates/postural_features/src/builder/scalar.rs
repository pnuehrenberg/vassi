//! Operations on scalars.

use std::sync::Arc;

use crate::layout::IntoLayout;
use crate::logical::{LogicalNode, ReduceOp};
use crate::primitives::{BroadcastMode, FillMode, OpType};
use crate::types::{
    CombineDim, Dimensionality, HasShift, Scalar, ShiftState, Static, Temporal, Unshifted,
};

use super::{ExprBuilder, IntoScalarNode};

/// An item to concatenate: an `f64` or a `&ExprBuilder<Scalar, Unshifted, D>`.
pub trait IntoUnshiftedScalarNode {
    type Dim: Dimensionality;
    fn into_unshifted_scalar_node(self) -> Arc<LogicalNode>;
}

impl IntoUnshiftedScalarNode for f64 {
    type Dim = Static;
    fn into_unshifted_scalar_node(self) -> Arc<LogicalNode> {
        Arc::new(LogicalNode::Constant(self))
    }
}

impl<D: Dimensionality> IntoUnshiftedScalarNode for &ExprBuilder<Scalar, Unshifted, D> {
    type Dim = D;
    fn into_unshifted_scalar_node(self) -> Arc<LogicalNode> {
        self.n()
    }
}

impl ExprBuilder<Scalar, Unshifted, Temporal> {
    /// Read a temporal source of scalars, an array (T×N).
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
    /// use postural_features::types::Scalar;
    ///
    /// let body_length = ExprBuilder::<Scalar>::new("body_length", 4);
    /// ```
    pub fn new(name: &str, layout_or_card: impl IntoLayout) -> Self {
        Self::source(name, layout_or_card, true, 1)
    }

    /// Create a constant scalar value.
    ///
    /// # Example
    /// ```
    /// use postural_features::builder::ExprBuilder;
    /// use postural_features::types::Scalar;
    ///
    /// let dt = ExprBuilder::<Scalar>::constant(1.0 / 30.0); // seconds per timestamp at 30 per second
    /// ```
    pub fn constant(val: f64) -> Self {
        ExprBuilder {
            node: Arc::new(LogicalNode::Constant(val)),
            layout: None,
            _marker: std::marker::PhantomData,
        }
    }
}

impl ExprBuilder<Scalar, Unshifted, Static> {
    /// Read a static source of scalars, an array (N) that is the same at every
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
    /// use postural_features::builder::StaticScalar;
    ///
    /// let size_prior = StaticScalar::new("size_prior", 4);
    /// ```
    pub fn new(name: &str, layout_or_card: impl IntoLayout) -> Self {
        Self::source(name, layout_or_card, false, 1)
    }
}

// ============================================================================
// Macros for scalar operations
// ============================================================================

macro_rules! impl_scalar_binary_op {
    ($method:ident, $op:expr, $doc:literal) => {
        #[doc = $doc]
        pub fn $method(
            &self,
            other: impl IntoScalarNode,
        ) -> Result<ExprBuilder<Scalar, S, D>, String> {
            let other_node = Arc::new(other.into_scalar_node());
            let node =
                LogicalNode::binary_op($op, self.n(), other_node, BroadcastMode::ElementWise)?;
            Ok(ExprBuilder {
                node: Arc::new(node),
                layout: self.layout.clone(),
                _marker: std::marker::PhantomData,
            })
        }
    };
}

/// `reduce_sum` and `reduce_mean`. The other two reductions take `exclude_nan`.
macro_rules! impl_unary_reduction {
    ($method:ident, $op:expr, $doc:literal) => {
        #[doc = $doc]
        pub fn $method(&self) -> ExprBuilder<Scalar, S, D> {
            self.unary_reduce($op)
        }
    };
}

// ============================================================================
// Scalar operations implementation
// ============================================================================

impl<S: ShiftState, D: Dimensionality> ExprBuilder<Scalar, S, D> {
    /// Select a subset of scalars by feature indices.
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
    /// let distances = coords.select(&[0, 1, 2]).unwrap()
    ///     .to(&coords.select(&[3, 4, 5]).unwrap(), false).unwrap()
    ///     .magnitude();
    /// let subset = distances.select(&[0, 2]).unwrap();
    /// assert_eq!(subset.cardinality(), 2);
    /// ```
    pub fn select(&self, indices: &[usize]) -> Result<ExprBuilder<Scalar, S, D>, String> {
        let node = LogicalNode::select(self.n(), indices.to_vec())?;
        Ok(ExprBuilder {
            node: Arc::new(node),
            layout: None,
            _marker: std::marker::PhantomData,
        })
    }

    // --- Binary Arithmetic Operations ---

    impl_scalar_binary_op!(
        add,
        OpType::Add,
        "Add a scalar or constant value.\n\n\
         Preserves the shift state and dimensionality of the parent expression.\n\n\
         # Returns\n\
         * `Ok(ExprBuilder)` - Sum scalar expression\n\
         * `Err(String)` - Cardinality mismatch error\n\n\
         # Example\n\
         ```\n\
         use postural_features::builder::ExprBuilder;\n\
         use postural_features::types::Scalar;\n\n\
         let a = ExprBuilder::<Scalar>::constant(2.0);\n\
         let b = ExprBuilder::<Scalar>::constant(3.0);\n\
         let sum1 = a.add(&b)?;      // Add another scalar expression\n\
         let sum2 = a.add(5.0)?;     // Add a constant value\n\
         # Ok::<(), String>(())\n\
         ```"
    );

    impl_scalar_binary_op!(
        subtract,
        OpType::Sub,
        "Subtract a scalar or constant value.\n\n\
         Preserves the shift state and dimensionality of the parent expression.\n\n\
         # Returns\n\
         * `Ok(ExprBuilder)` - Difference scalar expression\n\
         * `Err(String)` - Cardinality mismatch error"
    );

    impl_scalar_binary_op!(
        multiply,
        OpType::Mul,
        "Multiply by a scalar or constant value.\n\n\
         Preserves the shift state and dimensionality of the parent expression.\n\n\
         # Returns\n\
         * `Ok(ExprBuilder)` - Product scalar expression\n\
         * `Err(String)` - Cardinality mismatch error"
    );

    impl_scalar_binary_op!(
        divide,
        OpType::Div,
        "Divide by a scalar or constant value.\n\n\
         Preserves the shift state and dimensionality of the parent expression.\n\n\
         # Returns\n\
         * `Ok(ExprBuilder)` - Quotient scalar expression\n\
         * `Err(String)` - Cardinality mismatch error"
    );

    // --- Binary Reduction Methods ---

    fn binary_reduce(
        &self,
        other: impl IntoScalarNode,
        mode: BroadcastMode,
        op: ReduceOp,
    ) -> Result<ExprBuilder<Scalar, S, D>, String> {
        let other_node = Arc::new(other.into_scalar_node());
        let node = LogicalNode::binary_reduce(op, self.n(), other_node, mode)?;
        Ok(ExprBuilder {
            node: Arc::new(node),
            layout: self.layout.clone(),
            _marker: std::marker::PhantomData,
        })
    }

    fn unary_reduce(&self, op: ReduceOp) -> ExprBuilder<Scalar, S, D> {
        ExprBuilder {
            node: Arc::new(LogicalNode::reduce(self.n(), op)),
            layout: self.layout.clone(),
            _marker: std::marker::PhantomData,
        }
    }

    /// Binary min: element-wise or cross-product minimum with another scalar.
    ///
    /// # Arguments
    /// * `other` - Another scalar expression or constant
    /// * `mode` - BroadcastMode::ElementWise or BroadcastMode::Cross
    /// * `exclude_nan` - When true a NaN operand loses to the other one
    ///   (`np.fmin`); when false the result is NaN (`np.minimum`).
    ///
    /// # Returns
    /// * `Ok(ExprBuilder)` - Scalar with element-wise or cross-product min
    /// * `Err(String)` - Cardinality mismatch in ElementWise mode
    ///
    /// # Example
    /// ```
    /// use postural_features::builder::ExprBuilder;
    /// use postural_features::types::Scalar;
    /// use postural_features::primitives::BroadcastMode;
    ///
    /// let d1 = ExprBuilder::<Scalar>::constant(3.0);
    /// let d2 = ExprBuilder::<Scalar>::constant(5.0);
    /// let min_dist = d1.min(&d2, BroadcastMode::ElementWise, true)?;
    /// # Ok::<(), String>(())
    /// ```
    pub fn min(
        &self,
        other: impl IntoScalarNode,
        mode: BroadcastMode,
        exclude_nan: bool,
    ) -> Result<ExprBuilder<Scalar, S, D>, String> {
        self.binary_reduce(other, mode, ReduceOp::Min { exclude_nan })
    }

    /// Binary max: element-wise or cross-product maximum with another scalar.
    ///
    /// See `min()` for usage details, including `exclude_nan`.
    pub fn max(
        &self,
        other: impl IntoScalarNode,
        mode: BroadcastMode,
        exclude_nan: bool,
    ) -> Result<ExprBuilder<Scalar, S, D>, String> {
        self.binary_reduce(other, mode, ReduceOp::Max { exclude_nan })
    }

    /// Binary mean: element-wise or cross-product mean with another scalar.
    ///
    /// # Arguments
    /// * `other` - Another scalar expression or constant
    /// * `mode` - BroadcastMode::ElementWise or BroadcastMode::Cross
    ///
    /// # Returns
    /// * `Ok(ExprBuilder)` - Scalar with element-wise or cross-product mean
    /// * `Err(String)` - Cardinality mismatch in ElementWise mode
    pub fn mean(
        &self,
        other: impl IntoScalarNode,
        mode: BroadcastMode,
    ) -> Result<ExprBuilder<Scalar, S, D>, String> {
        self.binary_reduce(other, mode, ReduceOp::Mean)
    }

    // --- Unary Reduction Methods ---

    /// Reduce to minimum across all features (N -> 1).
    ///
    /// `exclude_nan` decides what a NaN feature does: when true it is skipped
    /// (`np.nanmin`), when false the reduction is NaN (`np.min`).
    ///
    /// # Example
    /// ```
    /// use postural_features::builder::ExprBuilder;
    /// use postural_features::types::Point;
    ///
    /// let players = ExprBuilder::<Point>::new("players", 3);
    /// let ball = ExprBuilder::<Point>::new("ball", 1);
    /// let distances = players.to(&ball, true).unwrap().magnitude();
    /// let closest = distances.reduce_min(true);
    /// assert_eq!(closest.cardinality(), 1);
    /// # Ok::<(), String>(())
    /// ```
    pub fn reduce_min(&self, exclude_nan: bool) -> ExprBuilder<Scalar, S, D> {
        self.unary_reduce(ReduceOp::Min { exclude_nan })
    }

    /// Reduce to maximum across all features (N -> 1).
    ///
    /// See `reduce_min()` for the `exclude_nan` rule.
    pub fn reduce_max(&self, exclude_nan: bool) -> ExprBuilder<Scalar, S, D> {
        self.unary_reduce(ReduceOp::Max { exclude_nan })
    }

    impl_unary_reduction!(
        reduce_sum,
        ReduceOp::Sum,
        "Reduce to sum across all features (N -> 1)."
    );

    impl_unary_reduction!(
        reduce_mean,
        ReduceOp::Mean,
        "Reduce to mean across all features (N -> 1)."
    );

    /// Absolute value of all features, or of those in `indices`.
    ///
    /// `dim` is `None` or `Some(0)`: scalars have no other axis.
    ///
    /// # Returns
    /// * `Ok(ExprBuilder)` - Scalar expression with absolute values applied
    /// * `Err(String)` - If any index is out of bounds or dim=1 (Scalars have no spatial axis)
    ///
    /// # Example
    /// ```
    /// use postural_features::builder::ExprBuilder;
    /// use postural_features::types::{Point, Scalar};
    ///
    /// let p1 = ExprBuilder::<Point>::new("p1", 3);
    /// let p2 = ExprBuilder::<Point>::new("p2", 3);
    /// // Displacement may be negative
    /// let displacement = p1.to(&p2, false).unwrap();
    /// let flattened = displacement.flatten(); // 6 scalar components
    ///
    /// // Apply abs to all components
    /// let all_abs = flattened.absolute(None, None)?;
    /// assert_eq!(all_abs.cardinality(), 6);
    ///
    /// // Apply abs only to indices 0, 2, 4 (x components)
    /// let x_abs = flattened.absolute(Some(&[0, 2, 4]), None)?;
    /// assert_eq!(x_abs.cardinality(), 6);
    ///
    /// // Empty indices = no-op
    /// let no_op = flattened.absolute(Some(&[]), None)?;
    /// # Ok::<(), String>(())
    /// ```
    pub fn absolute(
        &self,
        indices: Option<&[usize]>,
        dim: Option<usize>,
    ) -> Result<ExprBuilder<Scalar, S, D>, String> {
        let dim = dim.unwrap_or(0);
        if dim == 1 {
            return Err("dim=1 is not supported for Scalar (D=1 has no spatial axis)".to_string());
        }
        let node = LogicalNode::absolute(self.n(), indices, dim)?;
        Ok(ExprBuilder {
            node,
            layout: self.layout.clone(),
            _marker: std::marker::PhantomData,
        })
    }

    /// Wrap angles into [-π, π): x - 2π * floor((x + π) / (2π))
    ///
    /// The difference of two angles can leave that range.
    pub fn wrap_angle(&self) -> ExprBuilder<Scalar, S, D> {
        let node = LogicalNode::WrapAngle(self.n());
        ExprBuilder {
            node: Arc::new(node),
            layout: self.layout.clone(),
            _marker: std::marker::PhantomData,
        }
    }
}

// --- Concatenation for Unshifted Scalars ---

impl<D: Dimensionality> ExprBuilder<Scalar, Unshifted, D> {
    /// Concatenate this scalar expression with another Unshifted scalar or a constant.
    ///
    /// The result has the features of `self`, then those of `other`. It is static
    /// if both are static, and temporal otherwise.
    ///
    /// # Example
    /// ```
    /// use postural_features::builder::ExprBuilder;
    /// use postural_features::types::{Point, Scalar};
    ///
    /// let p1 = ExprBuilder::<Point>::new("p1", 3);
    /// let p2 = ExprBuilder::<Point>::new("p2", 2);
    /// let target = ExprBuilder::<Point>::new("target", 1);
    ///
    /// let d1 = p1.to(&target, true).unwrap().magnitude(); // cardinality 3
    /// let d2 = p2.to(&target, true).unwrap().magnitude(); // cardinality 2
    /// let combined = d1.concatenate(&d2); // cardinality 5
    ///
    /// // Can also concatenate with constants
    /// let with_const = d1.concatenate(1.5); // cardinality 4
    ///
    /// assert_eq!(combined.cardinality(), 5);
    /// assert_eq!(with_const.cardinality(), 4);
    /// ```
    #[allow(clippy::type_complexity)]
    pub fn concatenate<T: IntoUnshiftedScalarNode>(
        &self,
        other: T,
    ) -> ExprBuilder<Scalar, Unshifted, <D as CombineDim<T::Dim>>::Output>
    where
        D: CombineDim<T::Dim>,
    {
        let other_node = other.into_unshifted_scalar_node();
        let node = LogicalNode::concatenate(self.n(), other_node);
        ExprBuilder {
            node: Arc::new(node),
            layout: self.layout.clone(),
            _marker: std::marker::PhantomData,
        }
    }
}

// --- Concatenation for HasShift Scalars ---

impl<D: Dimensionality> ExprBuilder<Scalar, HasShift, D> {
    /// Concatenate this shifted scalar expression with another shifted scalar.
    ///
    /// The result has the features of `self`, then those of `other`. An unshifted
    /// scalar or a constant is no valid operand.
    ///
    /// # Example
    /// ```
    /// use postural_features::builder::ExprBuilder;
    /// use postural_features::types::Point;
    /// use postural_features::primitives::BroadcastMode;
    ///
    /// let pose = ExprBuilder::<Point>::new("pose", 3);
    /// let shifted = pose.shift(&[-1], BroadcastMode::ElementWise).unwrap();
    /// let speed1 = shifted.to(&pose, false).unwrap().magnitude();
    /// let speed2 = shifted.to(&pose, false).unwrap().magnitude();
    ///
    /// let combined = speed1.concatenate(&speed2);
    /// assert_eq!(combined.cardinality(), 6);
    /// ```
    pub fn concatenate(
        &self,
        other: &ExprBuilder<Scalar, HasShift, D>,
    ) -> ExprBuilder<Scalar, HasShift, D> {
        let node = LogicalNode::concatenate(self.n(), other.n());
        ExprBuilder {
            node: Arc::new(node),
            layout: self.layout.clone(),
            _marker: std::marker::PhantomData,
        }
    }
}

impl ExprBuilder<Scalar, HasShift, Temporal> {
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
    /// let speed = current
    ///     .to(&previous, false).unwrap()
    ///     .magnitude()
    ///     .divide_dt()
    ///     .finalize_shift(FillMode::Edge);
    /// ```
    pub fn finalize_shift(&self, fill: FillMode) -> ExprBuilder<Scalar, Unshifted, Temporal> {
        ExprBuilder {
            node: Arc::new(LogicalNode::finalize_shift(self.n(), fill)),
            layout: self.layout.clone(),
            _marker: std::marker::PhantomData,
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::builder::ExprBuilder;
    use crate::types::Point;

    #[test]
    fn test_scalar_select_basic() {
        let coords = ExprBuilder::<Point>::new("pose", 10);
        let distances = coords
            .select(&[0, 1, 2])
            .unwrap()
            .to(&coords.select(&[3, 4, 5]).unwrap(), false)
            .unwrap()
            .magnitude();
        assert_eq!(distances.cardinality(), 3);
        let subset = distances.select(&[0, 2]).unwrap();
        assert_eq!(subset.cardinality(), 2);
    }

    #[test]
    fn test_scalar_select_oob() {
        let coords = ExprBuilder::<Point>::new("pose", 10);
        let distances = coords
            .select(&[0, 1])
            .unwrap()
            .to(&coords.select(&[2, 3]).unwrap(), false)
            .unwrap()
            .magnitude();
        assert!(distances.select(&[5]).is_err());
    }

    #[test]
    fn test_scalar_shift_basic() {
        use crate::logical::LogicalNode;
        use crate::primitives::BroadcastMode;
        use crate::types::{HasShift, Scalar, Temporal};

        let coords = ExprBuilder::<Point>::new("pose", 10);
        let distances = coords
            .select(&[0, 1, 2])
            .unwrap()
            .to(&coords.select(&[3, 4, 5]).unwrap(), false)
            .unwrap()
            .magnitude();

        // The top-level node is the shift, over the expression it applies to.
        let shifted: ExprBuilder<Scalar, HasShift, Temporal> =
            distances.shift(&[-2], BroadcastMode::ElementWise).unwrap();
        match shifted.node() {
            LogicalNode::Shift { parent, shifts, .. } => {
                assert_eq!(shifts, &[-2]);
                assert!(matches!(parent.as_ref(), LogicalNode::Magnitude(_)));
            }
            other => panic!("Expected Shift, got {other:?}"),
        }
        assert_eq!(shifted.cardinality(), 3);
    }

    #[test]
    fn test_wrap_angle_creates_node() {
        use crate::logical::LogicalNode;

        let p = ExprBuilder::<Point>::new("pose", 2);
        let s = p
            .select(&[0])
            .unwrap()
            .to(&p.select(&[1]).unwrap(), false)
            .unwrap()
            .magnitude(); // a scalar

        let wrapped = s.wrap_angle();
        assert_eq!(wrapped.cardinality(), 1);
        assert!(matches!(wrapped.node(), LogicalNode::WrapAngle(_)));
    }
}
