//! Builds expressions from sources.
//!
//! The type of an expression contains its geometry, its shift state and whether it
//! is static. An operation that does not fit them does not compile.

mod point;
mod scalar;
mod vector;

pub use scalar::IntoUnshiftedScalarNode;

use std::marker::PhantomData;
use std::sync::Arc;

use crate::kernel::build::build_kernel;
use crate::kernel::{CompileError, Kernel, StaticKernel};
use crate::layout::{IntoLayout, Layout, layout_over};
use crate::logical::names;
use crate::logical::{CacheReferencer, LogicalNode};
use crate::primitives::{BroadcastMode, OpType};
use crate::types::{
    Dimensionality, GeometricType, HasShift, Point, Scalar, ShiftState, Static, Temporal,
    Unshifted, Vector,
};

/// A scalar operand: an `f64` or a `&ExprBuilder<Scalar>`.
pub trait IntoScalarNode {
    fn into_scalar_node(self) -> LogicalNode;
}

impl IntoScalarNode for f64 {
    fn into_scalar_node(self) -> LogicalNode {
        LogicalNode::Constant(self)
    }
}

impl<S: ShiftState, D: Dimensionality> IntoScalarNode for &ExprBuilder<Scalar, S, D> {
    fn into_scalar_node(self) -> LogicalNode {
        (*self.node).clone()
    }
}

/// An expression.
///
/// # Type Parameters
/// * `T` - Geometric type: `Point`, `Vector`, or `Scalar`
/// * `S` - Shift state: `Unshifted` (default) or `HasShift`
/// * `D` - `Temporal` (default) or `Static`
///
/// Every method takes `&self` and returns a new expression. A clone shares the
/// graph.
#[derive(Clone, Debug)]
pub struct ExprBuilder<T: GeometricType, S: ShiftState = Unshifted, D: Dimensionality = Temporal> {
    pub(crate) node: Arc<LogicalNode>,
    pub(crate) layout: Option<Arc<Layout>>,
    pub(crate) _marker: PhantomData<(T, S, D)>,
}

impl<G: GeometricType, D: Dimensionality> ExprBuilder<G, Unshifted, D> {
    /// Read a named source.
    ///
    /// `dimensionality` is 2 for a source of points or vectors and 1 for a source
    /// of scalars.
    ///
    /// # Panics
    /// Panics if cardinality is 0.
    pub(crate) fn source(
        name: &str,
        layout_or_card: impl IntoLayout,
        temporal: bool,
        dimensionality: usize,
    ) -> Self {
        let cardinality = layout_or_card.cardinality();
        let layout = layout_or_card.layout();
        let node = if temporal {
            LogicalNode::input(name, cardinality, dimensionality, layout.clone())
        } else {
            LogicalNode::static_input(name, cardinality, dimensionality, layout.clone())
        }
        .expect("cardinality must be >= 1");
        ExprBuilder {
            node: Arc::new(node),
            layout,
            _marker: PhantomData,
        }
    }
}

/// Static point expression (N×2 data, no temporal dimension).
pub type StaticPoint = ExprBuilder<Point, Unshifted, Static>;

/// Static vector expression (N×2 data, no temporal dimension).
pub type StaticVector = ExprBuilder<Vector, Unshifted, Static>;

/// Static scalar expression (N data, no temporal dimension).
pub type StaticScalar = ExprBuilder<Scalar, Unshifted, Static>;

// ============================================================================
// Concatenation API
// ============================================================================
//
// The method and the macro compute the type of the result: static items give a
// static scalar, one temporal item gives a temporal one, and shifted scalars
// combine with shifted scalars alone. The functions take an array of items of one
// type and return a fixed type.

/// An item of the functions below: an `f64` or a `&ExprBuilder<Scalar, _, _>`.
pub trait IntoConcatNode {
    fn into_concat_node(self) -> Arc<LogicalNode>;
}

impl IntoConcatNode for f64 {
    fn into_concat_node(self) -> Arc<LogicalNode> {
        Arc::new(LogicalNode::Constant(self))
    }
}

impl<S: ShiftState, D: Dimensionality> IntoConcatNode for &ExprBuilder<Scalar, S, D> {
    fn into_concat_node(self) -> Arc<LogicalNode> {
        self.n()
    }
}

impl<S: ShiftState, D: Dimensionality> IntoConcatNode for ExprBuilder<Scalar, S, D> {
    fn into_concat_node(self) -> Arc<LogicalNode> {
        self.n()
    }
}

/// The first item of `concatenate!`: an `f64` or a `&ExprBuilder<Scalar, _, _>`.
pub trait ConcatFirst {
    type Output;
    fn concat_first(self) -> Self::Output;
}

impl ConcatFirst for f64 {
    type Output = ExprBuilder<Scalar, Unshifted, Temporal>;
    fn concat_first(self) -> Self::Output {
        ExprBuilder {
            node: Arc::new(LogicalNode::Constant(self)),
            layout: None,
            _marker: PhantomData,
        }
    }
}

impl<D: Dimensionality> ConcatFirst for &ExprBuilder<Scalar, Unshifted, D> {
    type Output = ExprBuilder<Scalar, Unshifted, D>;
    fn concat_first(self) -> Self::Output {
        self.clone()
    }
}

impl<D: Dimensionality> ConcatFirst for &ExprBuilder<Scalar, HasShift, D> {
    type Output = ExprBuilder<Scalar, HasShift, D>;
    fn concat_first(self) -> Self::Output {
        self.clone()
    }
}

/// Concatenate scalar expressions and constants.
///
/// # Type Rules
///
/// - Unshifted scalars and constants combine with each other. The result is static
///   if all items are static, and temporal otherwise.
/// - Shifted scalars combine with shifted scalars alone.
///
/// # Examples
///
/// ```
/// use postural_features::prelude::*;
/// use postural_features::concatenate;
///
/// // Mix expressions with constants
/// let p = ExprBuilder::<Point>::new("pose", 3);
/// let target = ExprBuilder::<Point>::new("target", 1);
/// let distances = p.to(&target, true).unwrap().magnitude();
///
/// let features = concatenate!(&distances, 1.0, 2.0);
/// assert_eq!(features.cardinality(), 5);
///
/// // Pure constants
/// let constants = concatenate!(1.0, 2.0, 3.0);
/// assert_eq!(constants.cardinality(), 3);
///
/// // Mix temporal and static
/// let static_p = StaticPoint::new("ref", 2);
/// let static_d = static_p.to(&StaticPoint::new("origin", 1), true).unwrap().magnitude();
/// let mixed = concatenate!(&distances, &static_d, 0.5);
/// assert_eq!(mixed.cardinality(), 6);
/// ```
///
/// ```
/// use postural_features::prelude::*;
/// use postural_features::concatenate;
///
/// // Shifted scalars (only with other shifted scalars)
/// let pose = ExprBuilder::<Point>::new("pose", 3);
/// let shifted = pose.shift(&[-1], BroadcastMode::ElementWise).unwrap();
/// let speed1 = shifted.to(&pose, false).unwrap().magnitude();
/// let speed2 = shifted.to(&pose, false).unwrap().magnitude();
///
/// let combined = concatenate!(&speed1, &speed2);
/// assert_eq!(combined.cardinality(), 6);
/// ```
#[macro_export]
macro_rules! concatenate {
    ($single:expr $(,)?) => {
        $crate::builder::ConcatFirst::concat_first($single)
    };
    ($first:expr, $($rest:expr),+ $(,)?) => {
        $crate::builder::ConcatFirst::concat_first($first)$(.concatenate($rest))+
    };
}

/// Concatenate unshifted temporal scalars, or constants.
///
/// The items are not checked: use [`concatenate_shifted`] for shifted scalars and
/// [`concatenate_static`] for static ones. The macro `concatenate!` mixes
/// expressions and constants.
///
/// # Panics
/// Panics if the iterator yields no elements.
///
/// # Example
/// ```
/// use postural_features::builder::{concatenate, ExprBuilder};
/// use postural_features::types::{Point, Scalar};
///
/// let p = ExprBuilder::<Point>::new("pose", 3);
/// let target = ExprBuilder::<Point>::new("target", 1);
/// let d1 = p.to(&target, true).unwrap().magnitude();
/// let d2 = p.to(&target, true).unwrap().magnitude();
///
/// // Concatenate multiple expressions
/// let features = concatenate([&d1, &d2]);
/// assert_eq!(features.cardinality(), 6);
///
/// // Concatenate pure constants
/// let constants = concatenate([1.0, 2.0, 3.0]);
/// assert_eq!(constants.cardinality(), 3);
/// ```
pub fn concatenate<I, T>(items: I) -> ExprBuilder<Scalar, Unshifted, Temporal>
where
    I: IntoIterator<Item = T>,
    T: IntoConcatNode,
{
    let nodes: Vec<Arc<LogicalNode>> = items
        .into_iter()
        .map(|item| item.into_concat_node())
        .collect();
    assert!(!nodes.is_empty(), "concatenate requires at least one item");

    ExprBuilder {
        node: LogicalNode::concatenate_all(nodes).expect("nodes is not empty"),
        layout: None,
        _marker: PhantomData,
    }
}

/// Concatenate shifted scalar expressions.
///
/// The items are not checked: use [`concatenate()`] for unshifted scalars.
///
/// # Panics
/// Panics if the iterator yields no elements.
///
/// # Example
/// ```
/// use postural_features::builder::{concatenate_shifted, ExprBuilder};
/// use postural_features::types::Point;
/// use postural_features::primitives::BroadcastMode;
///
/// let pose = ExprBuilder::<Point>::new("pose", 3);
/// let shifted = pose.shift(&[-1], BroadcastMode::ElementWise).unwrap();
/// let speed1 = shifted.to(&pose, false).unwrap().magnitude();
/// let speed2 = shifted.to(&pose, false).unwrap().magnitude();
///
/// let combined = concatenate_shifted([&speed1, &speed2]);
/// assert_eq!(combined.cardinality(), 6);
/// ```
pub fn concatenate_shifted<I, T>(items: I) -> ExprBuilder<Scalar, HasShift, Temporal>
where
    I: IntoIterator<Item = T>,
    T: IntoConcatNode,
{
    let nodes: Vec<Arc<LogicalNode>> = items
        .into_iter()
        .map(|item| item.into_concat_node())
        .collect();
    assert!(
        !nodes.is_empty(),
        "concatenate_shifted requires at least one item"
    );

    ExprBuilder {
        node: LogicalNode::concatenate_all(nodes).expect("nodes is not empty"),
        layout: None,
        _marker: PhantomData,
    }
}

/// Concatenate static scalar expressions or constants.
///
/// The items are not checked: use [`concatenate()`] for temporal scalars.
///
/// # Panics
/// Panics if the iterator yields no elements.
///
/// # Example
/// ```
/// use postural_features::builder::{concatenate_static, StaticPoint};
///
/// let ref_pt = StaticPoint::new("ref", 2);
/// let origin = StaticPoint::new("origin", 1);
/// let d1 = ref_pt.to(&origin, true).unwrap().magnitude();
/// let d2 = ref_pt.to(&origin, true).unwrap().magnitude();
///
/// // Concatenate multiple static scalars
/// let features = concatenate_static([&d1, &d2]);
/// assert_eq!(features.cardinality(), 4);
///
/// // Concatenate pure constants
/// let constants = concatenate_static([1.0, 2.0, 3.0]);
/// assert_eq!(constants.cardinality(), 3);
/// ```
pub fn concatenate_static<I, T>(items: I) -> ExprBuilder<Scalar, Unshifted, Static>
where
    I: IntoIterator<Item = T>,
    T: IntoConcatNode,
{
    let nodes: Vec<Arc<LogicalNode>> = items
        .into_iter()
        .map(|item| item.into_concat_node())
        .collect();
    assert!(
        !nodes.is_empty(),
        "concatenate_static requires at least one item"
    );

    ExprBuilder {
        node: LogicalNode::concatenate_all(nodes).expect("nodes is not empty"),
        layout: None,
        _marker: PhantomData,
    }
}

impl<T: GeometricType, S: ShiftState, D: Dimensionality> ExprBuilder<T, S, D> {
    /// Make an expression of a node and its layout.
    ///
    /// The Python classes and the config interpreter checked the type of the node.
    pub(crate) fn from_parts(node: Arc<LogicalNode>, layout: Option<Arc<Layout>>) -> Self {
        ExprBuilder {
            node,
            layout,
            _marker: PhantomData,
        }
    }

    /// An expression of any type over `node`, without a layout.
    pub(crate) fn wrap<U: GeometricType, S2: ShiftState, D2: Dimensionality>(
        &self,
        node: LogicalNode,
    ) -> ExprBuilder<U, S2, D2> {
        ExprBuilder {
            node: Arc::new(node),
            layout: self.layout.clone(),
            _marker: PhantomData,
        }
    }

    /// An expression over `node` with this shift state and dimensionality, without a layout.
    pub(crate) fn wrap_same_shift<U: GeometricType>(
        &self,
        node: LogicalNode,
    ) -> ExprBuilder<U, S, D> {
        ExprBuilder {
            node: Arc::new(node),
            layout: self.layout.clone(),
            _marker: PhantomData,
        }
    }

    /// The names of the features, if the expression has any.
    pub fn get_layout(&self) -> Option<&Layout> {
        self.layout.as_deref()
    }

    /// The node, shared.
    pub(crate) fn n(&self) -> Arc<LogicalNode> {
        Arc::clone(&self.node)
    }

    pub fn node(&self) -> &LogicalNode {
        &self.node
    }

    /// The number of features.
    pub fn cardinality(&self) -> usize {
        self.node.cardinality()
    }

    /// Derive the names of the features.
    ///
    /// - `depth`: the number of defined names to look into. `Some(0)` gives the
    ///   defined names, and `None` spells out the whole expression
    /// - `max_args`: the number of inputs listed for a defined name (default 4)
    /// - `max_reduce_args`: the number of features listed for a reduction
    ///   (default 4)
    pub fn names(
        &self,
        depth: Option<usize>,
        max_args: usize,
        max_reduce_args: usize,
    ) -> Result<Vec<String>, String> {
        match depth {
            Some(0) => names::derive_names(&self.node, max_args, max_reduce_args),
            Some(n) => names::derive_names_at_depth(&self.node, n, max_args, max_reduce_args),
            None => names::derive_expanded_names(&self.node, max_args, max_reduce_args),
        }
    }

    /// Replace every non-finite value with a finite constant.
    ///
    /// NaN, +inf and -inf are all replaced. Each spatial component is tested
    /// on its own, so a point with one non-finite coordinate keeps the other.
    ///
    /// # Errors
    /// Returns an error if `value` is not finite.
    pub fn fill_non_finite(&self, value: f64) -> Result<ExprBuilder<T, S, D>, String> {
        Ok(ExprBuilder {
            node: LogicalNode::fill_non_finite(self.n(), value)?,
            layout: self.layout.clone(),
            _marker: PhantomData,
        })
    }

    /// Give the expression a name.
    ///
    /// The names of its features contain the name and the inputs they read, as in
    /// `"distance(<pose.0, pose.1>)"`.
    pub fn define(&self, name: &str) -> ExprBuilder<T, S, D> {
        ExprBuilder {
            node: Arc::new(LogicalNode::Named {
                parent: Arc::clone(&self.node),
                name: name.to_string(),
            }),
            layout: self.layout.clone(),
            _marker: PhantomData,
        }
    }
}

// ============================================================================
// Caching API
// ============================================================================

impl<G: GeometricType, D: Dimensionality> ExprBuilder<G, Unshifted, D> {
    /// Compute this expression once per timestamp and read it several times.
    ///
    /// The returned expression defines the cache and reads it. `cached_scalar()`,
    /// `cached_vector()` and `cached_point()` read it by name in the same kernel.
    /// A shifted expression needs `.finalize_shift()` first. Two caches of one name
    /// are an error of `.compile()`.
    ///
    /// # Panics
    ///
    /// Panics if `name` is empty.
    pub fn cache(&self, name: &str) -> ExprBuilder<G, Unshifted, D> {
        assert!(!name.is_empty(), "cache name must not be empty");
        self.wrap_same_shift(LogicalNode::Cache {
            parent: Arc::clone(&self.node),
            name: name.to_string(),
        })
    }
}

/// Read a cache of scalars by its name.
///
/// The expression that is compiled has to contain the `.cache(name)` it reads,
/// with the same number of features.
///
/// # Panics
///
/// Panics if the cardinality is 0.
pub fn cached_scalar(
    name: &str,
    layout_or_card: impl IntoLayout,
) -> ExprBuilder<Scalar, Unshifted, Temporal> {
    make_cache_load(name, layout_or_card, CacheReferencer::Scalar)
}

/// Read a cache of vectors by its name, as [`cached_scalar`] does.
///
/// # Panics
///
/// Panics if the cardinality is 0.
pub fn cached_vector(
    name: &str,
    layout_or_card: impl IntoLayout,
) -> ExprBuilder<Vector, Unshifted, Temporal> {
    make_cache_load(name, layout_or_card, CacheReferencer::Vector)
}

/// Read a cache of points by its name, as [`cached_scalar`] does.
///
/// # Panics
///
/// Panics if the cardinality is 0.
pub fn cached_point(
    name: &str,
    layout_or_card: impl IntoLayout,
) -> ExprBuilder<Point, Unshifted, Temporal> {
    make_cache_load(name, layout_or_card, CacheReferencer::Point)
}

/// Read a cache of static scalars by its name, as [`cached_scalar`] does.
///
/// # Panics
///
/// Panics if the cardinality is 0.
pub fn cached_static_scalar(
    name: &str,
    layout_or_card: impl IntoLayout,
) -> ExprBuilder<Scalar, Unshifted, Static> {
    make_cache_load(name, layout_or_card, CacheReferencer::StaticScalar)
}

/// Read a cache of static vectors by its name, as [`cached_scalar`] does.
///
/// # Panics
///
/// Panics if the cardinality is 0.
pub fn cached_static_vector(
    name: &str,
    layout_or_card: impl IntoLayout,
) -> ExprBuilder<Vector, Unshifted, Static> {
    make_cache_load(name, layout_or_card, CacheReferencer::StaticVector)
}

/// Read a cache of static points by its name, as [`cached_scalar`] does.
///
/// # Panics
///
/// Panics if the cardinality is 0.
pub fn cached_static_point(
    name: &str,
    layout_or_card: impl IntoLayout,
) -> ExprBuilder<Point, Unshifted, Static> {
    make_cache_load(name, layout_or_card, CacheReferencer::StaticPoint)
}

/// Make the reference of a `cached_*` function.
///
/// `select()` finds the names of a `Layout` on the expression. In Rust the points
/// alone can be selected by name.
fn make_cache_load<G: GeometricType, S: ShiftState, D: Dimensionality>(
    name: &str,
    layout_or_card: impl IntoLayout,
    referencer: CacheReferencer,
) -> ExprBuilder<G, S, D> {
    let cardinality = layout_or_card.cardinality();
    assert!(cardinality >= 1, "cardinality must be >= 1");
    ExprBuilder {
        node: Arc::new(LogicalNode::CacheLoad {
            name: name.to_string(),
            cardinality,
            referencer,
        }),
        layout: layout_or_card.layout(),
        _marker: PhantomData,
    }
}

/// Whether the graph has a `Cache` or a `CacheLoad`.
pub fn has_cache_nodes(node: &LogicalNode) -> bool {
    match node {
        LogicalNode::Cache { .. } | LogicalNode::CacheLoad { .. } => true,
        _ => node.children().iter().any(|c| has_cache_nodes(c)),
    }
}

impl<T: GeometricType, S: ShiftState> ExprBuilder<T, S, Temporal> {
    /// Compile the expression to native code.
    ///
    /// The kernel computes arrays of the shape
    /// `(time, num_features, dimensionality)`.
    pub fn compile(&self) -> Result<Kernel, CompileError> {
        build_kernel(Arc::clone(&self.node)).map_err(CompileError::from)
    }
}

impl<G: GeometricType, S: ShiftState> ExprBuilder<G, S, Temporal> {
    /// Read the expression at other timestamps.
    ///
    /// A timestamp where one of the offsets of a feature falls outside the time
    /// axis is NaN until `finalize_shift()` resolves it.
    ///
    /// # Arguments
    /// * `shifts` - Offsets in timestamps, negative for the past
    /// * `mode` - Broadcast mode:
    ///   - `ElementWise`: one offset per feature, or one for all
    ///   - `Cross`: every feature at every offset
    ///
    /// # Errors
    /// Returns an error if `shifts` is empty, or if its length does not fit the
    /// number of features in `ElementWise` mode.
    ///
    /// # Example
    /// ```
    /// use postural_features::builder::ExprBuilder;
    /// use postural_features::types::Point;
    /// use postural_features::primitives::BroadcastMode;
    ///
    /// let coords = ExprBuilder::<Point>::new("pose", 17);
    /// let current = coords.select(&[0, 1, 2]).unwrap();
    ///
    /// // One offset for all points
    /// let previous = current.shift(&[-1], BroadcastMode::ElementWise).unwrap();
    ///
    /// // Cross mode: 3 points x 3 shifts = 9 features
    /// let multi_shifted = current.shift(&[-1, -2, -3], BroadcastMode::Cross).unwrap();
    /// ```
    pub fn shift(
        &self,
        shifts: &[i32],
        mode: BroadcastMode,
    ) -> Result<ExprBuilder<G, HasShift, Temporal>, String> {
        let node = LogicalNode::shift(self.n(), shifts.to_vec(), mode)?;
        let layout = layout_over(self.layout.clone(), node.cardinality());
        Ok(ExprBuilder {
            node: Arc::new(node),
            layout,
            _marker: std::marker::PhantomData,
        })
    }
}

impl<G: GeometricType> ExprBuilder<G, HasShift, Temporal> {
    /// Divide each feature by the time span it covers, in timestamps.
    pub fn divide_dt(&self) -> ExprBuilder<G, HasShift, Temporal> {
        let time_delta = Arc::new(LogicalNode::time_delta(self.n()));
        let cardinality = self.node.cardinality();
        ExprBuilder {
            node: Arc::new(LogicalNode::BinaryOp {
                op: OpType::Div,
                left: self.n(),
                right: time_delta,
                mode: BroadcastMode::ElementWise,
                cardinality,
            }),
            layout: self.layout.clone(),
            _marker: PhantomData,
        }
    }
}

impl<T: GeometricType, S: ShiftState> ExprBuilder<T, S, Static> {
    /// Compile the expression to native code.
    ///
    /// The kernel computes arrays of the shape `(num_features, dimensionality)`.
    pub fn compile(&self) -> Result<StaticKernel, CompileError> {
        build_kernel(Arc::clone(&self.node)).map_err(CompileError::from)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{HasShift, Point, Scalar, Vector};

    #[test]
    fn test_builder_point_creation() {
        let coords = ExprBuilder::<Point>::new("pose", 10);
        assert!(matches!(coords.node(), LogicalNode::InputSource { .. }));
    }

    #[test]
    fn test_builder_chain_to_vector() {
        let coords = ExprBuilder::<Point>::new("pose", 10);
        let p1 = coords.select(&[0]).unwrap();
        let p2 = coords.select(&[1]).unwrap();
        let _vec: ExprBuilder<Vector, Unshifted, Temporal> = p1.to(&p2, false).unwrap();
    }

    #[test]
    fn test_builder_chain_to_scalar() {
        let coords = ExprBuilder::<Point>::new("pose", 10);
        let p1 = coords.select(&[0]).unwrap();
        let p2 = coords.select(&[1]).unwrap();
        let vec = p1.to(&p2, false).unwrap();
        let _mag: ExprBuilder<Scalar, Unshifted, Temporal> = vec.magnitude();
    }

    #[test]
    fn test_builder_compile_success() {
        let coords = ExprBuilder::<Point>::new("pose", 10);
        let p1 = coords.select(&[0, 1, 2]).unwrap();
        let p2 = coords.select(&[1, 2, 3]).unwrap();
        let vec = p1.to(&p2, false).unwrap();
        let mag = vec.magnitude();

        let kernel = mag.compile().unwrap();
        assert_eq!(kernel.num_features(), 3);
        assert_eq!(kernel.dimensionality(), 1);
    }

    #[test]
    fn test_builder_shift() {
        let coords = ExprBuilder::<Point>::new("pose", 10);
        let current = coords.select(&[0, 1, 2]).unwrap();
        let previous: ExprBuilder<Point, HasShift, Temporal> = current
            .shift(&[-1], crate::primitives::BroadcastMode::ElementWise)
            .unwrap();

        let vec: ExprBuilder<Vector, HasShift, Temporal> = current.to(&previous, false).unwrap();
        let kernel = vec.compile().unwrap();

        assert_eq!(kernel.num_features(), 3);
        assert_eq!(kernel.dimensionality(), 2);
    }

    // ========================================================================
    // Cache API tests
    // ========================================================================

    #[test]
    fn test_cache_method_preserves_type() {
        let p = ExprBuilder::<Point>::new("pose", 3);
        let target = ExprBuilder::<Point>::new("target", 1);
        let distances = p.to(&target, true).unwrap().magnitude();

        let cached: ExprBuilder<Scalar, Unshifted, Temporal> = distances.cache("speed");
        assert!(matches!(
            cached.node(),
            LogicalNode::Cache { name, .. } if name == "speed"
        ));
    }

    #[test]
    fn test_cache_method_preserves_cardinality() {
        let p = ExprBuilder::<Point>::new("pose", 4)
            .select(&[0, 1, 2])
            .unwrap();
        let target = ExprBuilder::<Point>::new("target", 1);
        let distances = p.to(&target, true).unwrap().magnitude();
        assert_eq!(distances.cardinality(), 3);

        let cached = distances.cache("speed");
        assert_eq!(cached.cardinality(), 3);
    }

    #[test]
    fn test_cached_scalar_cardinality() {
        let cs = cached_scalar("speed", 3);
        assert_eq!(cs.cardinality(), 3);
        assert!(matches!(
            cs.node(),
            LogicalNode::CacheLoad {
                name,
                cardinality: 3,
                referencer: CacheReferencer::Scalar,
                ..
            } if name == "speed"
        ));
    }

    #[test]
    fn test_cached_vector_cardinality() {
        let cv = cached_vector("velocity", 5);
        assert_eq!(cv.cardinality(), 5);
        assert!(matches!(
            cv.node(),
            LogicalNode::CacheLoad {
                name,
                cardinality: 5,
                referencer: CacheReferencer::Vector,
                ..
            } if name == "velocity"
        ));
    }

    #[test]
    fn test_cached_point_cardinality() {
        let cp = cached_point("smoothed", 4);
        assert_eq!(cp.cardinality(), 4);
        assert!(matches!(
            cp.node(),
            LogicalNode::CacheLoad {
                name,
                cardinality: 4,
                referencer: CacheReferencer::Point,
                ..
            } if name == "smoothed"
        ));
    }

    #[test]
    fn test_cache_on_static() {
        let sp = StaticPoint::new("ref", 3);
        let origin = StaticPoint::new("origin", 1);
        let distances = sp.to(&origin, true).unwrap().magnitude();

        let cached: ExprBuilder<Scalar, Unshifted, Static> = distances.cache("dist");
        assert_eq!(cached.cardinality(), 3);
        assert!(matches!(
            cached.node(),
            LogicalNode::Cache { name, .. } if name == "dist"
        ));
    }

    #[test]
    fn test_cached_static_scalar() {
        let cs: ExprBuilder<Scalar, Unshifted, Static> = cached_static_scalar("dist", 2);
        assert_eq!(cs.cardinality(), 2);
        assert!(matches!(
            cs.node(),
            LogicalNode::CacheLoad {
                referencer: CacheReferencer::StaticScalar,
                ..
            }
        ));
    }

    #[test]
    fn test_cached_static_vector() {
        let cv: ExprBuilder<Vector, Unshifted, Static> = cached_static_vector("v", 3);
        assert_eq!(cv.cardinality(), 3);
    }

    #[test]
    fn test_cached_static_point() {
        let cp: ExprBuilder<Point, Unshifted, Static> = cached_static_point("p", 4);
        assert_eq!(cp.cardinality(), 4);
    }

    #[test]
    fn test_cache_chainable() {
        let p = ExprBuilder::<Point>::new("pose", 3);
        let target = ExprBuilder::<Point>::new("target", 1);
        let speed = p.to(&target, true).unwrap().magnitude().cache("speed");

        let min_speed = speed.reduce_min(true);
        assert_eq!(min_speed.cardinality(), 1);
    }

    #[test]
    fn test_cached_scalar_supports_operations() {
        let cs = cached_scalar("speed", 3);
        let min = cs.reduce_min(true);
        assert_eq!(min.cardinality(), 1);

        let doubled = cached_scalar("speed", 3).multiply(2.0).unwrap();
        assert_eq!(doubled.cardinality(), 3);
    }

    #[test]
    fn test_cached_vector_supports_operations() {
        let cv = cached_vector("velocity", 3);
        let mag = cv.magnitude();
        assert_eq!(mag.cardinality(), 3);
    }

    #[test]
    #[should_panic(expected = "cache name must not be empty")]
    fn test_cache_empty_name_panics() {
        let p = ExprBuilder::<Point>::new("pose", 3);
        let target = ExprBuilder::<Point>::new("target", 1);
        let distances = p.to(&target, true).unwrap().magnitude();
        let _ = distances.cache("");
    }

    #[test]
    #[should_panic(expected = "cardinality must be >= 1")]
    fn test_cached_scalar_zero_cardinality_panics() {
        let _ = cached_scalar("speed", 0);
    }

    #[test]
    #[should_panic(expected = "cardinality must be >= 1")]
    fn test_cached_vector_zero_cardinality_panics() {
        let _ = cached_vector("v", 0);
    }

    #[test]
    #[should_panic(expected = "cardinality must be >= 1")]
    fn test_cached_point_zero_cardinality_panics() {
        let _ = cached_point("p", 0);
    }

    #[test]
    #[should_panic(expected = "cardinality must be >= 1")]
    fn test_cached_static_scalar_zero_cardinality_panics() {
        let _ = cached_static_scalar("x", 0);
    }

    #[test]
    fn test_has_cache_nodes_positive() {
        let p = ExprBuilder::<Point>::new("pose", 3);
        let target = ExprBuilder::<Point>::new("target", 1);
        let cached = p.to(&target, true).unwrap().magnitude().cache("d");
        assert!(has_cache_nodes(cached.node()));
    }

    #[test]
    fn test_has_cache_nodes_negative() {
        let p = ExprBuilder::<Point>::new("pose", 3);
        let target = ExprBuilder::<Point>::new("target", 1);
        let distances = p.to(&target, true).unwrap().magnitude();
        assert!(!has_cache_nodes(distances.node()));
    }

    #[test]
    fn test_has_cache_nodes_cache_load() {
        let cs = cached_scalar("speed", 3);
        assert!(has_cache_nodes(cs.node()));
    }

    #[test]
    fn test_has_cache_nodes_nested() {
        let p = ExprBuilder::<Point>::new("pose", 3);
        let target = ExprBuilder::<Point>::new("target", 1);
        let speed = p.to(&target, true).unwrap().magnitude().cache("speed");
        let result = concatenate![&speed, &cached_scalar("speed", 3).reduce_min(true)];
        assert!(has_cache_nodes(result.node()));
    }
}
