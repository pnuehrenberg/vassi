//! The nodes of an expression, as it was written.

use std::collections::HashSet;
use std::sync::Arc;

use crate::layout::{Layout, select_index_out_of_bounds};
use crate::primitives::{BroadcastMode, FillMode, OpType, below_minimum};

/// A reduction.
///
/// `exclude_nan` is part of the operation: two expressions that differ in it alone
/// stay different in every later step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReduceOp {
    /// Minimum. `exclude_nan` picks IEEE minNum, which returns the non-NaN
    /// operand; clearing it picks IEEE minimum, which returns NaN.
    Min {
        exclude_nan: bool,
    },
    /// Maximum, with the same `exclude_nan` rule as `Min`.
    Max {
        exclude_nan: bool,
    },
    Sum,
    /// Sum / N, without a bytecode instruction of its own.
    Mean,
}

/// The `cached_*` function that made a [`LogicalNode::CacheLoad`].
///
/// The six names are the same in Rust, in Python and in a config. An error about a
/// reference that does not match its definition shows the name that was called.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CacheReferencer {
    Point,
    Vector,
    Scalar,
    StaticPoint,
    StaticVector,
    StaticScalar,
}

impl CacheReferencer {
    /// Values per feature. The definition has to store the same number.
    pub fn dimensionality(self) -> usize {
        match self {
            Self::Scalar | Self::StaticScalar => 1,
            Self::Point | Self::Vector | Self::StaticPoint | Self::StaticVector => 2,
        }
    }

    /// The name of the function.
    pub fn name(self) -> &'static str {
        match self {
            Self::Point => "cached_point",
            Self::Vector => "cached_vector",
            Self::Scalar => "cached_scalar",
            Self::StaticPoint => "cached_static_point",
            Self::StaticVector => "cached_static_vector",
            Self::StaticScalar => "cached_static_scalar",
        }
    }
}

impl std::fmt::Display for CacheReferencer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// A node of the expression graph.
///
/// The builder, the Python classes and the config interpreter make this graph, and
/// `compile` lowers it to `OpNode`s. Each constructor checks its operands and
/// stores the number of output features.
#[derive(Clone, Debug)]
pub enum LogicalNode {
    // --- Sources ---
    /// Temporal source: an array T×N×2 for points and vectors, T×N for scalars
    InputSource {
        name: String,
        cardinality: usize,
        /// Values per point: 1 for a source of scalars, 2 for points and
        /// vectors. The array supplied to compute must match.
        dimensionality: usize,
        layout: Option<Arc<Layout>>,
    },

    /// Static source: an array N×2 for points and vectors, N for scalars. It
    /// has the same value at every timestamp and cannot be shifted.
    StaticInputSource {
        name: String,
        cardinality: usize,
        /// Values per point, as on [`LogicalNode::InputSource`].
        dimensionality: usize,
        layout: Option<Arc<Layout>>,
    },

    /// A number, one feature
    Constant(f64),

    // --- Transformations ---
    /// Select a subset of points by indices
    Select {
        parent: Arc<LogicalNode>,
        indices: Vec<usize>,
    },

    /// Read `parent` at other timestamps
    ///
    /// - ElementWise: one offset per feature, or one for all
    /// - Cross: every feature at every offset
    ///
    /// A timestamp where one of the offsets of a feature falls outside the time
    /// axis is NaN until a `FinalizeShift` resolves it.
    Shift {
        parent: Arc<LogicalNode>,
        shifts: Vec<i32>,
        mode: BroadcastMode,
        cardinality: usize,
    },

    /// The time span each feature of `parent` covers, as scalars for divide_dt
    ///
    /// Only valid where every feature of `parent` has an open shift.
    TimeDelta { parent: Arc<LogicalNode> },

    /// Fill the rows whose reads do not all fall inside the time axis.
    ///
    /// The result is unshifted. Every other row is computed from real samples.
    FinalizeShift {
        parent: Arc<LogicalNode>,
        fill: FillMode,
    },

    // --- Geometric Constructors ---
    /// Point -> Vector: Displacement between points
    Displacement {
        from: Arc<LogicalNode>,
        to: Arc<LogicalNode>,
        mode: BroadcastMode,
        cardinality: usize,
    },

    // --- Vector Operations ---
    /// Vector -> Scalar: Euclidean magnitude
    Magnitude(Arc<LogicalNode>),

    /// Vector x Vector -> Scalar: Signed angle from one vector to the other
    Angle {
        from: Arc<LogicalNode>,
        to: Arc<LogicalNode>,
        mode: BroadcastMode,
        cardinality: usize,
    },

    /// Vector x Vector -> Scalar: Cosine similarity (alignment)
    /// Computes dot(a, b) / (|a| * |b|)
    Alignment {
        left: Arc<LogicalNode>,
        right: Arc<LogicalNode>,
        mode: BroadcastMode,
        cardinality: usize,
    },

    /// Vector x Vector -> Vector: Project target onto direction
    Project {
        target: Arc<LogicalNode>,
        onto: Arc<LogicalNode>,
        mode: BroadcastMode,
        cardinality: usize,
    },

    /// Vector x Vector -> Scalar: Scalar projection coefficient
    /// Computes t = dot(target, onto) / dot(onto, onto)
    ProjectScalar {
        target: Arc<LogicalNode>,
        onto: Arc<LogicalNode>,
        mode: BroadcastMode,
        cardinality: usize,
    },

    /// Vector x Vector -> Vector: Components along and across a direction
    /// Output: x is the signed length along `onto`, y the signed length across it.
    ProjectComponents {
        target: Arc<LogicalNode>,
        onto: Arc<LogicalNode>,
        mode: BroadcastMode,
        cardinality: usize,
    },

    /// Vector x Vector -> Vector: Vector rejection
    /// Computes the component of target perpendicular to onto:
    /// reject(target, onto) = target - project(target, onto)
    Reject {
        target: Arc<LogicalNode>,
        onto: Arc<LogicalNode>,
        mode: BroadcastMode,
        cardinality: usize,
    },

    // --- Arithmetic ---
    /// Binary arithmetic operation
    BinaryOp {
        op: OpType,
        left: Arc<LogicalNode>,
        right: Arc<LogicalNode>,
        mode: BroadcastMode,
        cardinality: usize,
    },

    // --- Reductions ---
    /// Binary min/max reduction (Scalar x Scalar -> Scalar)
    BinaryReduce {
        op: ReduceOp,
        left: Arc<LogicalNode>,
        right: Arc<LogicalNode>,
        mode: BroadcastMode,
        cardinality: usize,
    },

    /// Reduction over the features (N features → 1 feature)
    ///
    /// It compiles to a balanced tree of N - 1 binary operations.
    Reduce {
        parent: Arc<LogicalNode>,
        op: ReduceOp,
    },

    /// The features of `left`, then those of `right`.
    ///
    /// The callers check that both are scalars.
    Concatenate {
        left: Arc<LogicalNode>,
        right: Arc<LogicalNode>,
        cardinality: usize,
    },

    /// The components of points or vectors as scalars:
    /// `[x0, y0, x1, y1, ..., xN-1, yN-1]`
    ///
    /// `is_vector` names them `.dx` and `.dy`, and `.x` and `.y` otherwise. The
    /// callers check that the parent is no scalar.
    Flatten {
        parent: Arc<LogicalNode>,
        cardinality: usize,
        is_vector: bool,
    },

    /// Absolute value of all components, or of those in `indices`.
    ///
    /// - `dim=0`: `indices` are features
    /// - `dim=1`: `indices` are components, 0 for x and 1 for y
    ///
    /// The callers check that `dim` fits the type of the parent.
    Absolute {
        parent: Arc<LogicalNode>,
        indices: Option<Vec<usize>>,
        dim: usize,
    },

    /// Wrap an angle into [-pi, pi): x - 2*pi * floor((x + pi) / (2*pi))
    WrapAngle(Arc<LogicalNode>),

    /// Replace NaN, +inf and -inf with a finite constant, in each component
    /// on its own.
    FillNonFinite {
        parent: Arc<LogicalNode>,
        value: f64,
    },

    // --- Caching ---
    /// Define a cache: computes parent, stores result, acts as load point.
    /// At compile time: parent compiled as cache sub-kernel,
    /// this node compiles to OpNode::CacheLoad in main kernel.
    Cache {
        parent: Arc<LogicalNode>,
        name: String,
    },

    /// Read a cache by its name.
    ///
    /// `compile` compares the cardinality and the values per feature with the
    /// `Cache` of that name. The node has no `Layout`: the names come from the
    /// definition.
    CacheLoad {
        name: String,
        cardinality: usize,
        referencer: CacheReferencer,
    },

    /// A name for the expression.
    ///
    /// `derive_names()` returns the name with its arguments, and
    /// `derive_expanded_names()` skips it.
    Named {
        parent: Arc<LogicalNode>,
        name: String,
    },
}

/// All points of a temporal source, or a selection of them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourcePoints {
    /// Name of the source.
    pub name: String,
    /// Number of points of the source.
    pub cardinality: usize,
    /// The selected points, each below `cardinality`. One can repeat. `None` for
    /// all points.
    pub indices: Option<Vec<usize>>,
}

/// The largest shift, in either direction. The offsets of stacked shifts add up as
/// 32-bit integers, and this limit leaves room for more than a hundred of them.
const MAX_SHIFT: u32 = 1 << 24;

/// The error for `dim=1` on a scalar.
pub(crate) const ABSOLUTE_DIM_OF_SCALAR: &str =
    "dim=1 selects x or y, which a scalar does not have. Use dim=0 to select features";

/// The rejection for an index of an absolute value, shown as the caller wrote it.
fn absolute_index_out_of_bounds(index: impl std::fmt::Display, axis: &str) -> String {
    format!("absolute index {index} is out of bounds for {axis}")
}

/// The number of output features of two operands, or of a parent and its shifts.
///
/// An operand with one feature broadcasts in ElementWise mode. `paired_with` names
/// what `right` counts, for the error.
pub fn compute_output_cardinality(
    left: usize,
    right: usize,
    mode: BroadcastMode,
    paired_with: &str,
) -> Result<usize, String> {
    match mode {
        BroadcastMode::Cross => Ok(left * right),
        BroadcastMode::ElementWise => {
            if left == right || right == 1 {
                Ok(left)
            } else if left == 1 {
                Ok(right)
            } else {
                Err(format!(
                    "{left} features and {right} {paired_with} cannot be paired one by one. \
                     With cross=False, both numbers must be the same, or one of them 1. \
                     Use cross=True to combine each with each"
                ))
            }
        }
    }
}

/// The child nodes of a `LogicalNode`. A walk over a graph uses
/// [`LogicalNode::children`] and does not match on the variants.
pub enum Children<'a> {
    Leaf,
    Unary(&'a Arc<LogicalNode>),
    Binary(&'a Arc<LogicalNode>, &'a Arc<LogicalNode>),
}

impl<'a> Children<'a> {
    /// Iterate over the 0, 1 or 2 children.
    pub fn iter(&self) -> ChildrenIter<'a> {
        match self {
            Children::Leaf => ChildrenIter {
                items: [None, None],
                idx: 0,
            },
            Children::Unary(child) => ChildrenIter {
                items: [Some(*child), None],
                idx: 0,
            },
            Children::Binary(left, right) => ChildrenIter {
                items: [Some(*left), Some(*right)],
                idx: 0,
            },
        }
    }
}

/// Iterator over `Children`, yielding 0–2 `&Arc<LogicalNode>` references.
pub struct ChildrenIter<'a> {
    items: [Option<&'a Arc<LogicalNode>>; 2],
    idx: usize,
}

impl<'a> Iterator for ChildrenIter<'a> {
    type Item = &'a Arc<LogicalNode>;

    fn next(&mut self) -> Option<Self::Item> {
        while self.idx < 2 {
            let i = self.idx;
            self.idx += 1;
            if let Some(item) = self.items[i] {
                return Some(item);
            }
        }
        None
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.items[self.idx..]
            .iter()
            .filter(|x| x.is_some())
            .count();
        (remaining, Some(remaining))
    }
}

impl ExactSizeIterator for ChildrenIter<'_> {}

impl LogicalNode {
    /// The children of this node.
    pub fn children(&self) -> Children<'_> {
        match self {
            Self::InputSource { .. }
            | Self::StaticInputSource { .. }
            | Self::Constant(_)
            | Self::CacheLoad { .. } => Children::Leaf,

            Self::Select { parent, .. }
            | Self::Shift { parent, .. }
            | Self::TimeDelta { parent }
            | Self::FinalizeShift { parent, .. }
            | Self::Magnitude(parent)
            | Self::WrapAngle(parent)
            | Self::Reduce { parent, .. }
            | Self::Flatten { parent, .. }
            | Self::Absolute { parent, .. }
            | Self::FillNonFinite { parent, .. }
            | Self::Cache { parent, .. }
            | Self::Named { parent, .. } => Children::Unary(parent),

            Self::Displacement { from, to, .. } | Self::Angle { from, to, .. } => {
                Children::Binary(from, to)
            }
            Self::Project { target, onto, .. }
            | Self::ProjectScalar { target, onto, .. }
            | Self::ProjectComponents { target, onto, .. }
            | Self::Reject { target, onto, .. } => Children::Binary(target, onto),
            Self::Alignment { left, right, .. }
            | Self::BinaryOp { left, right, .. }
            | Self::BinaryReduce { left, right, .. }
            | Self::Concatenate { left, right, .. } => Children::Binary(left, right),
        }
    }

    /// This node and the nodes below it. A node with several references is there once.
    pub(crate) fn distinct_nodes(&self) -> Vec<&LogicalNode> {
        let mut visited: HashSet<*const LogicalNode> = HashSet::new();
        let mut nodes = Vec::new();
        let mut worklist = vec![self];
        while let Some(node) = worklist.pop() {
            if visited.insert(node) {
                nodes.push(node);
                worklist.extend(node.children().iter().map(Arc::as_ref));
            }
        }
        nodes
    }

    /// Make a node with two operands and the cardinality of their broadcast.
    fn new_binary_node<F>(
        left: Arc<LogicalNode>,
        right: Arc<LogicalNode>,
        mode: BroadcastMode,
        build: F,
    ) -> Result<Self, String>
    where
        F: FnOnce(Arc<LogicalNode>, Arc<LogicalNode>, BroadcastMode, usize) -> LogicalNode,
    {
        let cardinality =
            compute_output_cardinality(left.cardinality(), right.cardinality(), mode, "features")?;
        Ok(build(left, right, mode, cardinality))
    }

    /// The number of output features.
    pub fn cardinality(&self) -> usize {
        match self {
            Self::InputSource { cardinality, .. } => *cardinality,
            Self::StaticInputSource { cardinality, .. } => *cardinality,
            Self::Constant(_) => 1,
            Self::Select { indices, .. } => indices.len(),
            Self::Shift { cardinality, .. } => *cardinality,
            Self::TimeDelta { parent } => parent.cardinality(),
            Self::FinalizeShift { parent, .. } => parent.cardinality(),
            Self::Displacement { cardinality, .. } => *cardinality,
            Self::Magnitude(parent) | Self::WrapAngle(parent) => parent.cardinality(),
            Self::Angle { cardinality, .. } => *cardinality,
            Self::Alignment { cardinality, .. } => *cardinality,
            Self::Project { cardinality, .. } => *cardinality,
            Self::ProjectScalar { cardinality, .. } => *cardinality,
            Self::ProjectComponents { cardinality, .. } => *cardinality,
            Self::Reject { cardinality, .. } => *cardinality,
            Self::BinaryOp { cardinality, .. } => *cardinality,
            Self::BinaryReduce { cardinality, .. } => *cardinality,
            Self::Reduce { .. } => 1, // Unary reduction always produces cardinality 1
            Self::Concatenate { cardinality, .. } => *cardinality,
            Self::Flatten { cardinality, .. } => *cardinality,
            Self::Absolute { parent, .. } => parent.cardinality(),
            Self::FillNonFinite { parent, .. } => parent.cardinality(),
            Self::Cache { parent, .. } => parent.cardinality(),
            Self::CacheLoad { cardinality, .. } => *cardinality,
            Self::Named { parent, .. } => parent.cardinality(),
        }
    }

    /// The points of a temporal source, or a selection of them. `None` for every
    /// other node.
    ///
    /// Vectors that are read from a source have the same node as points.
    pub fn source_points(&self) -> Option<SourcePoints> {
        match self {
            Self::InputSource {
                name,
                cardinality,
                dimensionality: 2,
                ..
            } => Some(SourcePoints {
                name: name.clone(),
                cardinality: *cardinality,
                indices: None,
            }),
            Self::Select { parent, indices } => {
                let points = parent.source_points()?;
                let indices = match &points.indices {
                    None => indices.clone(),
                    Some(selected) => indices.iter().map(|&i| selected[i]).collect(),
                };
                Some(SourcePoints {
                    indices: Some(indices),
                    ..points
                })
            }
            _ => None,
        }
    }

    // =========================================================================
    // Source constructors (create leaf nodes)
    // =========================================================================

    /// Refuse a source without points, or with other than 1 or 2 values per point.
    fn validate_source(cardinality: usize, dimensionality: usize) -> Result<(), String> {
        if cardinality == 0 {
            return Err(below_minimum("cardinality", 1, cardinality));
        }
        if !matches!(dimensionality, 1 | 2) {
            return Err(format!(
                "dimensionality must be 1 (scalar) or 2 (point or vector), got {dimensionality}"
            ));
        }
        Ok(())
    }

    /// A temporal source.
    ///
    /// `dimensionality` is 2 for points or vectors, read from a `(T, N, 2)` array,
    /// and 1 for scalars, read from a `(T, N)` array.
    ///
    /// # Errors
    /// Returns an error if cardinality is 0 or dimensionality is neither 1 nor 2.
    pub fn input(
        name: impl Into<String>,
        cardinality: usize,
        dimensionality: usize,
        layout: Option<Arc<Layout>>,
    ) -> Result<Self, String> {
        Self::validate_source(cardinality, dimensionality)?;
        Ok(LogicalNode::InputSource {
            name: name.into(),
            cardinality,
            dimensionality,
            layout,
        })
    }

    /// A static source.
    ///
    /// `dimensionality` is 2 for points or vectors, read from an `(N, 2)` array,
    /// and 1 for scalars, read from an `(N,)` array.
    ///
    /// # Errors
    /// Returns an error if cardinality is 0 or dimensionality is neither 1 nor 2.
    pub fn static_input(
        name: impl Into<String>,
        cardinality: usize,
        dimensionality: usize,
        layout: Option<Arc<Layout>>,
    ) -> Result<Self, String> {
        Self::validate_source(cardinality, dimensionality)?;
        Ok(LogicalNode::StaticInputSource {
            name: name.into(),
            cardinality,
            dimensionality,
            layout,
        })
    }

    pub fn constant(value: f64) -> Self {
        LogicalNode::Constant(value)
    }

    // =========================================================================
    // Node constructors (all take Arc<LogicalNode> inputs)
    // =========================================================================

    /// Create a Select node.
    ///
    /// # Errors
    /// Returns an error if any index is >= parent cardinality.
    pub fn select(parent: Arc<LogicalNode>, indices: Vec<usize>) -> Result<Self, String> {
        let parent_cardinality = parent.cardinality();
        for &index in &indices {
            if index >= parent_cardinality {
                return Err(select_index_out_of_bounds(index, parent_cardinality));
            }
        }
        Ok(LogicalNode::Select { parent, indices })
    }

    /// Create a Shift node.
    ///
    /// It wraps any parent. A cache below it has a buffer entry per offset it is
    /// read at.
    ///
    /// # Errors
    /// Returns an error if:
    /// - `shifts` is empty
    /// - cardinality validation fails for ElementWise mode
    pub fn shift(
        parent: Arc<LogicalNode>,
        shifts: Vec<i32>,
        mode: BroadcastMode,
    ) -> Result<Self, String> {
        if shifts.is_empty() {
            return Err("shifts must not be empty".to_string());
        }
        if let Some(shift) = shifts.iter().find(|shift| shift.unsigned_abs() > MAX_SHIFT) {
            return Err(format!(
                "a shift by {shift} timestamps is too large; it can be at most {MAX_SHIFT} \
                 in either direction"
            ));
        }

        let parent_card = parent.cardinality();
        let num_shifts = shifts.len();
        let cardinality = if num_shifts == 1 {
            parent_card
        } else {
            compute_output_cardinality(parent_card, num_shifts, mode, "shifts")?
        };

        Ok(LogicalNode::Shift {
            parent,
            shifts,
            mode,
            cardinality,
        })
    }

    pub fn time_delta(parent: Arc<LogicalNode>) -> Self {
        LogicalNode::TimeDelta { parent }
    }

    pub fn finalize_shift(parent: Arc<LogicalNode>, fill: FillMode) -> Self {
        LogicalNode::FinalizeShift { parent, fill }
    }

    pub fn magnitude(parent: Arc<LogicalNode>) -> Self {
        LogicalNode::Magnitude(parent)
    }

    /// Create a Displacement node (Point x Point -> Vector).
    ///
    /// Returns an error if cardinality validation fails for ElementWise mode.
    pub fn displacement(
        from: Arc<LogicalNode>,
        to: Arc<LogicalNode>,
        mode: BroadcastMode,
    ) -> Result<Self, String> {
        Self::new_binary_node(from, to, mode, |f, t, m, c| LogicalNode::Displacement {
            from: f,
            to: t,
            mode: m,
            cardinality: c,
        })
    }

    /// Create an Angle node (Vector x Vector -> Scalar).
    ///
    /// Returns an error if cardinality validation fails for ElementWise mode.
    pub fn angle(
        from: Arc<LogicalNode>,
        to: Arc<LogicalNode>,
        mode: BroadcastMode,
    ) -> Result<Self, String> {
        Self::new_binary_node(from, to, mode, |f, t, m, c| LogicalNode::Angle {
            from: f,
            to: t,
            mode: m,
            cardinality: c,
        })
    }

    /// Create an Alignment node (Vector x Vector -> Scalar).
    ///
    /// Computes cosine similarity: dot(a, b) / (|a| * |b|).
    pub fn alignment(
        left: Arc<LogicalNode>,
        right: Arc<LogicalNode>,
        mode: BroadcastMode,
    ) -> Result<Self, String> {
        Self::new_binary_node(left, right, mode, |l, r, m, c| LogicalNode::Alignment {
            left: l,
            right: r,
            mode: m,
            cardinality: c,
        })
    }

    /// Create a Project node (Vector x Vector -> Vector).
    ///
    /// Returns an error if cardinality validation fails for ElementWise mode.
    pub fn project(
        target: Arc<LogicalNode>,
        onto: Arc<LogicalNode>,
        mode: BroadcastMode,
    ) -> Result<Self, String> {
        Self::new_binary_node(target, onto, mode, |t, o, m, c| LogicalNode::Project {
            target: t,
            onto: o,
            mode: m,
            cardinality: c,
        })
    }

    /// Create a ProjectScalar node (Vector x Vector -> Scalar).
    ///
    /// Returns an error if cardinality validation fails for ElementWise mode.
    pub fn project_scalar(
        target: Arc<LogicalNode>,
        onto: Arc<LogicalNode>,
        mode: BroadcastMode,
    ) -> Result<Self, String> {
        Self::new_binary_node(target, onto, mode, |t, o, m, c| {
            LogicalNode::ProjectScalar {
                target: t,
                onto: o,
                mode: m,
                cardinality: c,
            }
        })
    }

    /// Create a ProjectComponents node (Vector x Vector -> Vector).
    ///
    /// Returns an error if cardinality validation fails for ElementWise mode.
    pub fn project_components(
        target: Arc<LogicalNode>,
        onto: Arc<LogicalNode>,
        mode: BroadcastMode,
    ) -> Result<Self, String> {
        Self::new_binary_node(target, onto, mode, |t, o, m, c| {
            LogicalNode::ProjectComponents {
                target: t,
                onto: o,
                mode: m,
                cardinality: c,
            }
        })
    }

    /// Create a Reject node (Vector x Vector -> Vector).
    ///
    /// Returns an error if cardinality validation fails for ElementWise mode.
    pub fn reject(
        target: Arc<LogicalNode>,
        onto: Arc<LogicalNode>,
        mode: BroadcastMode,
    ) -> Result<Self, String> {
        Self::new_binary_node(target, onto, mode, |t, o, m, c| LogicalNode::Reject {
            target: t,
            onto: o,
            mode: m,
            cardinality: c,
        })
    }

    /// Create a BinaryOp node.
    ///
    /// Returns an error if cardinality validation fails for ElementWise mode.
    /// Cardinality-1 operands broadcast to match the other operand.
    pub fn binary_op(
        op: OpType,
        left: Arc<LogicalNode>,
        right: Arc<LogicalNode>,
        mode: BroadcastMode,
    ) -> Result<Self, String> {
        let cardinality =
            compute_output_cardinality(left.cardinality(), right.cardinality(), mode, "features")?;

        Ok(LogicalNode::BinaryOp {
            op,
            left,
            right,
            mode,
            cardinality,
        })
    }

    /// Create a BinaryReduce node (binary min/max).
    ///
    /// Returns an error if cardinality validation fails for ElementWise mode.
    /// Cardinality-1 operands broadcast to match the other operand.
    pub fn binary_reduce(
        op: ReduceOp,
        left: Arc<LogicalNode>,
        right: Arc<LogicalNode>,
        mode: BroadcastMode,
    ) -> Result<Self, String> {
        let cardinality =
            compute_output_cardinality(left.cardinality(), right.cardinality(), mode, "features")?;

        Ok(LogicalNode::BinaryReduce {
            op,
            left,
            right,
            mode,
            cardinality,
        })
    }

    pub fn reduce(parent: Arc<LogicalNode>, op: ReduceOp) -> Self {
        LogicalNode::Reduce { parent, op }
    }

    pub fn concatenate(left: Arc<LogicalNode>, right: Arc<LogicalNode>) -> Self {
        let cardinality = left.cardinality() + right.cardinality();
        LogicalNode::Concatenate {
            left,
            right,
            cardinality,
        }
    }

    /// Concatenate several nodes, in their order, as a balanced tree.
    ///
    /// The walks over a graph recurse once per level, and a chain has one level
    /// per node.
    ///
    /// # Errors
    /// Returns an error if `nodes` is empty.
    pub fn concatenate_all(nodes: Vec<Arc<LogicalNode>>) -> Result<Arc<LogicalNode>, String> {
        fn balanced(nodes: &[Arc<LogicalNode>]) -> Option<Arc<LogicalNode>> {
            match nodes {
                [] => None,
                [node] => Some(Arc::clone(node)),
                _ => {
                    let (left, right) = nodes.split_at(nodes.len() / 2);
                    Some(Arc::new(LogicalNode::concatenate(
                        balanced(left)?,
                        balanced(right)?,
                    )))
                }
            }
        }
        balanced(&nodes).ok_or_else(|| "concatenate_all requires at least one node".to_string())
    }

    pub fn flatten(parent: Arc<LogicalNode>, is_vector: bool) -> Self {
        let cardinality = parent.cardinality() * 2;
        LogicalNode::Flatten {
            parent,
            cardinality,
            is_vector,
        }
    }

    /// Create an Absolute node, or return the parent for `indices: Some(&[])`.
    ///
    /// # Errors
    /// Returns an error if `dim >= 2` or any index is out of bounds.
    pub fn absolute(
        parent: Arc<LogicalNode>,
        indices: Option<&[usize]>,
        dim: usize,
    ) -> Result<Arc<LogicalNode>, String> {
        if dim >= 2 {
            return Err(format!("absolute dim must be 0 or 1, got {dim}"));
        }

        if let Some(idx) = indices {
            if idx.is_empty() {
                return Ok(parent);
            }
            let (axis, bound) = parent.absolute_axis(dim);
            if let Some(i) = idx.iter().find(|&&i| i >= bound) {
                return Err(absolute_index_out_of_bounds(i, &axis));
            }
        }

        Ok(Arc::new(LogicalNode::Absolute {
            parent,
            indices: indices.map(|s| s.to_vec()),
            dim,
        }))
    }

    /// Create an Absolute node from indices as the caller of a binding wrote
    /// them, which can be negative.
    ///
    /// # Errors
    /// Returns an error in the cases of [`absolute`](Self::absolute).
    pub(crate) fn absolute_from_written(
        parent: Arc<LogicalNode>,
        indices: Option<&[i128]>,
        dim: usize,
    ) -> Result<Arc<LogicalNode>, String> {
        let (axis, _) = parent.absolute_axis(dim);
        let positions = indices
            .map(|written| {
                written
                    .iter()
                    .map(|&i| {
                        usize::try_from(i).map_err(|_| absolute_index_out_of_bounds(i, &axis))
                    })
                    .collect::<Result<Vec<_>, _>>()
            })
            .transpose()?;
        Self::absolute(parent, positions.as_deref(), dim)
    }

    /// Description and length of the axis the indices of an absolute value count along.
    fn absolute_axis(&self, dim: usize) -> (String, usize) {
        if dim == 0 {
            let cardinality = self.cardinality();
            (format!("cardinality {cardinality}"), cardinality)
        } else {
            ("dim=1, where 0 is x and 1 is y".to_string(), 2)
        }
    }

    /// Create a FillNonFinite node.
    ///
    /// # Errors
    /// Returns an error if `value` is not finite.
    pub fn fill_non_finite(
        parent: Arc<LogicalNode>,
        value: f64,
    ) -> Result<Arc<LogicalNode>, String> {
        if !value.is_finite() {
            return Err(format!("fill_non_finite value must be finite, got {value}"));
        }
        Ok(Arc::new(LogicalNode::FillNonFinite { parent, value }))
    }
}

/// The constructors of [`LogicalNode`] as methods of `Arc<LogicalNode>`.
pub trait LogicalNodeExt {
    fn select(self, indices: Vec<usize>) -> Result<Arc<LogicalNode>, String>;

    fn shift(self, shifts: Vec<i32>, mode: BroadcastMode) -> Result<Arc<LogicalNode>, String>;

    fn time_delta(self) -> Arc<LogicalNode>;

    fn finalize_shift(self, fill: FillMode) -> Arc<LogicalNode>;

    fn magnitude(self) -> Arc<LogicalNode>;

    fn displacement(
        self,
        to: Arc<LogicalNode>,
        mode: BroadcastMode,
    ) -> Result<Arc<LogicalNode>, String>;

    fn angle(self, to: Arc<LogicalNode>, mode: BroadcastMode) -> Result<Arc<LogicalNode>, String>;

    fn alignment(
        self,
        other: Arc<LogicalNode>,
        mode: BroadcastMode,
    ) -> Result<Arc<LogicalNode>, String>;

    fn project(
        self,
        onto: Arc<LogicalNode>,
        mode: BroadcastMode,
    ) -> Result<Arc<LogicalNode>, String>;

    fn project_scalar(
        self,
        onto: Arc<LogicalNode>,
        mode: BroadcastMode,
    ) -> Result<Arc<LogicalNode>, String>;

    fn project_components(
        self,
        onto: Arc<LogicalNode>,
        mode: BroadcastMode,
    ) -> Result<Arc<LogicalNode>, String>;

    fn reject(
        self,
        onto: Arc<LogicalNode>,
        mode: BroadcastMode,
    ) -> Result<Arc<LogicalNode>, String>;

    fn binary_op(
        self,
        op: OpType,
        right: Arc<LogicalNode>,
        mode: BroadcastMode,
    ) -> Result<Arc<LogicalNode>, String>;

    fn reduce(self, op: ReduceOp) -> Arc<LogicalNode>;

    fn concatenate(self, right: Arc<LogicalNode>) -> Arc<LogicalNode>;

    fn flatten(self, is_vector: bool) -> Arc<LogicalNode>;

    fn absolute(self, indices: Option<&[usize]>, dim: usize) -> Result<Arc<LogicalNode>, String>;
}

impl LogicalNodeExt for Arc<LogicalNode> {
    fn select(self, indices: Vec<usize>) -> Result<Arc<LogicalNode>, String> {
        Ok(Arc::new(LogicalNode::select(self, indices)?))
    }

    fn shift(self, shifts: Vec<i32>, mode: BroadcastMode) -> Result<Arc<LogicalNode>, String> {
        Ok(Arc::new(LogicalNode::shift(self, shifts, mode)?))
    }

    fn time_delta(self) -> Arc<LogicalNode> {
        Arc::new(LogicalNode::time_delta(self))
    }

    fn finalize_shift(self, fill: FillMode) -> Arc<LogicalNode> {
        Arc::new(LogicalNode::finalize_shift(self, fill))
    }

    fn magnitude(self) -> Arc<LogicalNode> {
        Arc::new(LogicalNode::magnitude(self))
    }

    fn displacement(
        self,
        to: Arc<LogicalNode>,
        mode: BroadcastMode,
    ) -> Result<Arc<LogicalNode>, String> {
        Ok(Arc::new(LogicalNode::displacement(self, to, mode)?))
    }

    fn angle(self, to: Arc<LogicalNode>, mode: BroadcastMode) -> Result<Arc<LogicalNode>, String> {
        Ok(Arc::new(LogicalNode::angle(self, to, mode)?))
    }

    fn alignment(
        self,
        other: Arc<LogicalNode>,
        mode: BroadcastMode,
    ) -> Result<Arc<LogicalNode>, String> {
        Ok(Arc::new(LogicalNode::alignment(self, other, mode)?))
    }

    fn project(
        self,
        onto: Arc<LogicalNode>,
        mode: BroadcastMode,
    ) -> Result<Arc<LogicalNode>, String> {
        Ok(Arc::new(LogicalNode::project(self, onto, mode)?))
    }

    fn project_scalar(
        self,
        onto: Arc<LogicalNode>,
        mode: BroadcastMode,
    ) -> Result<Arc<LogicalNode>, String> {
        Ok(Arc::new(LogicalNode::project_scalar(self, onto, mode)?))
    }

    fn project_components(
        self,
        onto: Arc<LogicalNode>,
        mode: BroadcastMode,
    ) -> Result<Arc<LogicalNode>, String> {
        Ok(Arc::new(LogicalNode::project_components(self, onto, mode)?))
    }

    fn reject(
        self,
        onto: Arc<LogicalNode>,
        mode: BroadcastMode,
    ) -> Result<Arc<LogicalNode>, String> {
        Ok(Arc::new(LogicalNode::reject(self, onto, mode)?))
    }

    fn binary_op(
        self,
        op: OpType,
        right: Arc<LogicalNode>,
        mode: BroadcastMode,
    ) -> Result<Arc<LogicalNode>, String> {
        Ok(Arc::new(LogicalNode::binary_op(op, self, right, mode)?))
    }

    fn reduce(self, op: ReduceOp) -> Arc<LogicalNode> {
        Arc::new(LogicalNode::reduce(self, op))
    }

    fn concatenate(self, right: Arc<LogicalNode>) -> Arc<LogicalNode> {
        Arc::new(LogicalNode::concatenate(self, right))
    }

    fn flatten(self, is_vector: bool) -> Arc<LogicalNode> {
        Arc::new(LogicalNode::flatten(self, is_vector))
    }

    fn absolute(self, indices: Option<&[usize]>, dim: usize) -> Result<Arc<LogicalNode>, String> {
        LogicalNode::absolute(self, indices, dim)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_absolute_preserves_cardinality() {
        let input = Arc::new(LogicalNode::input("test", 5, 2, None).unwrap());
        let mag = input.magnitude();

        let abs_all = LogicalNode::absolute(mag.clone(), None, 0).unwrap();
        assert_eq!(abs_all.cardinality(), 5);

        let abs_selective = LogicalNode::absolute(mag.clone(), Some(&[1, 3]), 0).unwrap();
        assert_eq!(abs_selective.cardinality(), 5);

        let abs_single = LogicalNode::absolute(mag, Some(&[0]), 0).unwrap();
        assert_eq!(abs_single.cardinality(), 5);
    }

    /// The sums of offsets are 32-bit integers.
    #[test]
    fn a_shift_near_the_integer_limit_is_refused() {
        let scalar = Arc::new(LogicalNode::input("scalar", 1, 1, None).unwrap());
        for shift in [i32::MAX, i32::MIN, 1 + (1 << 24)] {
            let err = LogicalNode::shift(scalar.clone(), vec![0, shift], BroadcastMode::Cross)
                .expect_err("the shift is too large");
            assert!(
                err.contains(&format!("a shift by {shift} timestamps")),
                "{err}"
            );
        }
        for shift in [1 << 24, -(1 << 24)] {
            LogicalNode::shift(scalar.clone(), vec![shift], BroadcastMode::Cross)
                .expect("the largest shift");
        }
    }

    #[test]
    fn test_absolute_validates_indices() {
        let input = Arc::new(LogicalNode::input("test", 3, 2, None).unwrap());
        let mag = input.magnitude();

        let result = LogicalNode::absolute(mag.clone(), Some(&[3]), 0);
        assert!(result.is_err());
        assert!(
            result
                .unwrap_err()
                .contains("absolute index 3 is out of bounds for cardinality 3")
        );

        let result = LogicalNode::absolute(mag.clone(), Some(&[2]), 0);
        assert!(result.is_ok());

        let result = LogicalNode::absolute(mag, Some(&[0, 5, 2]), 0);
        assert!(result.is_err());
        assert!(
            result
                .unwrap_err()
                .contains("absolute index 5 is out of bounds")
        );
    }

    #[test]
    fn test_absolute_empty_indices_returns_parent() {
        let input = Arc::new(LogicalNode::input("test", 3, 2, None).unwrap());
        let mag = input.magnitude();

        let result = LogicalNode::absolute(mag.clone(), Some(&[]), 0).unwrap();
        assert!(Arc::ptr_eq(&result, &mag));
    }

    #[test]
    fn test_absolute_dim1_validates_against_d() {
        let input = Arc::new(LogicalNode::input("test", 5, 2, None).unwrap());

        let abs_y = LogicalNode::absolute(input.clone(), Some(&[1]), 1);
        assert!(abs_y.is_ok());

        let abs_both = LogicalNode::absolute(input.clone(), Some(&[0, 1]), 1);
        assert!(abs_both.is_ok());

        let abs_oob = LogicalNode::absolute(input.clone(), Some(&[2]), 1);
        assert!(abs_oob.is_err());
        assert!(
            abs_oob
                .unwrap_err()
                .contains("absolute index 2 is out of bounds for dim=1, where 0 is x and 1 is y")
        );
    }

    #[test]
    fn test_absolute_dim2_error() {
        let input = Arc::new(LogicalNode::input("test", 3, 2, None).unwrap());
        let result = LogicalNode::absolute(input, None, 2);
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("absolute dim must be 0 or 1"));
    }

    #[test]
    fn test_cache_cardinality() {
        let input = Arc::new(LogicalNode::input("test", 5, 2, None).unwrap());
        let mag = input.magnitude();
        let cache = LogicalNode::Cache {
            parent: mag.clone(),
            name: "speed".to_string(),
        };
        assert_eq!(cache.cardinality(), 5);
    }

    #[test]
    fn test_cache_load_cardinality() {
        let load = LogicalNode::CacheLoad {
            name: "speed".to_string(),
            cardinality: 3,
            referencer: CacheReferencer::Scalar,
        };
        assert_eq!(load.cardinality(), 3);
    }

    #[test]
    fn test_children_leaf_nodes() {
        let input = LogicalNode::input("test", 3, 2, None).unwrap();
        assert!(matches!(input.children(), Children::Leaf));

        let static_input = LogicalNode::static_input("ref", 2, 2, None).unwrap();
        assert!(matches!(static_input.children(), Children::Leaf));

        let constant = LogicalNode::constant(42.0);
        assert!(matches!(constant.children(), Children::Leaf));

        let cache_load = LogicalNode::CacheLoad {
            name: "x".to_string(),
            cardinality: 1,
            referencer: CacheReferencer::Scalar,
        };
        assert!(matches!(cache_load.children(), Children::Leaf));

        assert_eq!(constant.children().iter().count(), 0);
    }

    #[test]
    fn test_children_unary_nodes() {
        let input = Arc::new(LogicalNode::input("test", 5, 2, None).unwrap());
        let mag = LogicalNode::magnitude(Arc::clone(&input));
        match mag.children() {
            Children::Unary(child) => assert_eq!(child.cardinality(), 5),
            _ => panic!("Expected Unary"),
        }
        assert_eq!(mag.children().iter().count(), 1);

        let cache = LogicalNode::Cache {
            parent: Arc::clone(&input),
            name: "c".to_string(),
        };
        assert!(matches!(cache.children(), Children::Unary(_)));
    }

    #[test]
    fn test_children_binary_nodes() {
        let a = Arc::new(LogicalNode::input("a", 3, 2, None).unwrap());
        let b = Arc::new(LogicalNode::input("b", 3, 2, None).unwrap());
        let disp = LogicalNode::displacement(a, b, BroadcastMode::ElementWise).unwrap();
        match disp.children() {
            Children::Binary(left, right) => {
                assert_eq!(left.cardinality(), 3);
                assert_eq!(right.cardinality(), 3);
            }
            _ => panic!("Expected Binary"),
        }
        assert_eq!(disp.children().iter().count(), 2);
    }

    #[test]
    fn test_children_iterator_exact_size() {
        let input = Arc::new(LogicalNode::input("test", 3, 2, None).unwrap());
        let mag = LogicalNode::magnitude(input);
        let iter = mag.children().iter();
        assert_eq!(iter.len(), 1);
    }

    #[test]
    fn test_absolute_ext_trait() {
        let input = Arc::new(LogicalNode::input("test", 4, 2, None).unwrap());
        let mag = input.magnitude();

        let abs_all = mag.clone().absolute(None, 0).unwrap();
        assert_eq!(abs_all.cardinality(), 4);

        let abs_selective = mag.absolute(Some(&[0, 2]), 0).unwrap();
        assert_eq!(abs_selective.cardinality(), 4);
    }

    // ========================================================================
    // A shift over a derived expression: its cardinality and its shape
    // ========================================================================

    fn temporal_input(name: &str, card: usize) -> Arc<LogicalNode> {
        Arc::new(LogicalNode::input(name, card, 2, None).unwrap())
    }

    fn static_input(name: &str, card: usize) -> Arc<LogicalNode> {
        Arc::new(LogicalNode::static_input(name, card, 2, None).unwrap())
    }

    /// Assert that a node is a `Shift` over `parent_is` with `expected_shifts`.
    fn assert_wraps(
        node: &LogicalNode,
        expected_shifts: &[i32],
        parent_is: fn(&LogicalNode) -> bool,
    ) {
        match node {
            LogicalNode::Shift { parent, shifts, .. } => {
                assert!(
                    parent_is(parent.as_ref()),
                    "the shift wrapped the wrong parent: {parent:?}"
                );
                assert_eq!(shifts, expected_shifts);
            }
            other => panic!("Expected Shift node, got {other:?}"),
        }
    }

    #[test]
    fn a_shift_over_a_magnitude_wraps_the_magnitude() {
        let input = temporal_input("a", 3);
        let mag = input.magnitude();
        let shifted = LogicalNode::shift(mag, vec![-1], BroadcastMode::ElementWise).unwrap();

        assert_wraps(&shifted, &[-1], |p| matches!(p, LogicalNode::Magnitude(_)));
        assert_eq!(shifted.cardinality(), 3);
    }

    #[test]
    fn a_shift_over_a_mixed_static_and_temporal_binary_wraps_the_binary() {
        // The offsets multiply the whole expression, not the static operand.
        let temporal = temporal_input("t", 3);
        let stat = static_input("s", 3);
        let op = LogicalNode::binary_op(
            OpType::Add,
            temporal.magnitude(),
            stat.magnitude(),
            BroadcastMode::ElementWise,
        )
        .unwrap();

        let shifted =
            LogicalNode::shift(Arc::new(op), vec![-1], BroadcastMode::ElementWise).unwrap();

        match &shifted {
            LogicalNode::Shift { parent, shifts, .. } => {
                assert_eq!(shifts, &[-1]);
                match parent.as_ref() {
                    LogicalNode::BinaryOp { left, right, .. } => {
                        assert!(matches!(left.as_ref(), LogicalNode::Magnitude(_)));
                        match right.as_ref() {
                            LogicalNode::Magnitude(p) => assert!(
                                matches!(p.as_ref(), LogicalNode::StaticInputSource { .. }),
                                "the static leaf must be untouched"
                            ),
                            other => panic!("Expected Magnitude on right, got {other:?}"),
                        }
                    }
                    other => panic!("Expected BinaryOp under the shift, got {other:?}"),
                }
            }
            other => panic!("Expected Shift, got {other:?}"),
        }
        assert_eq!(shifted.cardinality(), 3);
    }

    #[test]
    fn a_shift_does_not_descend_into_a_displacement_below_a_magnitude() {
        let a = temporal_input("a", 3);
        let b = temporal_input("b", 3);
        let disp = a.displacement(b, BroadcastMode::ElementWise).unwrap();
        let mag = disp.magnitude();
        let shifted = LogicalNode::shift(mag, vec![-2], BroadcastMode::ElementWise).unwrap();

        match &shifted {
            LogicalNode::Shift { parent, .. } => match parent.as_ref() {
                LogicalNode::Magnitude(disp_node) => {
                    match disp_node.as_ref() {
                        LogicalNode::Displacement { from, to, .. } => {
                            assert!(matches!(from.as_ref(), LogicalNode::InputSource { .. }));
                            assert!(matches!(to.as_ref(), LogicalNode::InputSource { .. }));
                        }
                        other => panic!("Expected Displacement, got {other:?}"),
                    };
                }
                other => panic!("Expected Magnitude under the shift, got {other:?}"),
            },
            other => panic!("Expected Shift, got {other:?}"),
        }
        assert_eq!(shifted.cardinality(), 3);
    }

    #[test]
    fn a_shift_over_a_displacement_wraps_the_displacement() {
        let a = temporal_input("a", 2);
        let b = temporal_input("b", 2);
        let disp = a.displacement(b, BroadcastMode::ElementWise).unwrap();
        let shifted = LogicalNode::shift(disp, vec![-1], BroadcastMode::ElementWise).unwrap();

        assert_wraps(&shifted, &[-1], |p| {
            matches!(p, LogicalNode::Displacement { .. })
        });
        assert_eq!(shifted.cardinality(), 2);
    }

    #[test]
    fn a_cross_shift_over_a_binary_multiplies_the_binary_once() {
        // 3 features x 2 offsets = 6
        let a = temporal_input("a", 3);
        let b = temporal_input("b", 3);
        let disp = a.displacement(b, BroadcastMode::ElementWise).unwrap();
        let shifted = LogicalNode::shift(disp, vec![-1, 0], BroadcastMode::Cross).unwrap();

        match &shifted {
            LogicalNode::Shift {
                parent,
                shifts,
                cardinality,
                ..
            } => {
                assert!(matches!(parent.as_ref(), LogicalNode::Displacement { .. }));
                assert_eq!(shifts, &[-1, 0]);
                assert_eq!(*cardinality, 6);
                assert_eq!(parent.cardinality(), 3, "the parent is not widened");
            }
            other => panic!("Expected Shift, got {other:?}"),
        }
        assert_eq!(shifted.cardinality(), 6);
    }

    #[test]
    fn a_shift_over_a_magnitude_of_a_selection_leaves_the_selection_alone() {
        let input = temporal_input("a", 5);
        let selected = input.select(vec![0, 1]).unwrap();
        let mag = selected.magnitude();
        let shifted = LogicalNode::shift(mag, vec![-1], BroadcastMode::ElementWise).unwrap();

        match &shifted {
            LogicalNode::Shift { parent, .. } => match parent.as_ref() {
                LogicalNode::Magnitude(sel_node) => match sel_node.as_ref() {
                    LogicalNode::Select { parent, indices } => {
                        assert!(matches!(parent.as_ref(), LogicalNode::InputSource { .. }));
                        assert_eq!(indices, &[0, 1], "the selection is not reindexed");
                    }
                    other => panic!("Expected Select, got {other:?}"),
                },
                other => panic!("Expected Magnitude under the shift, got {other:?}"),
            },
            other => panic!("Expected Shift, got {other:?}"),
        }
        assert_eq!(shifted.cardinality(), 2);
    }

    #[test]
    fn a_multi_offset_shift_over_a_selected_load_wraps_rather_than_folding() {
        // The selection stays where it was written.
        let input = temporal_input("a", 5);
        let selected = input.select(vec![0, 1]).unwrap();
        let mag = selected.magnitude();
        let shifted = LogicalNode::shift(mag, vec![-1, 0], BroadcastMode::Cross).unwrap();

        match &shifted {
            LogicalNode::Shift {
                parent,
                shifts,
                cardinality,
                ..
            } => {
                assert!(matches!(parent.as_ref(), LogicalNode::Magnitude(_)));
                assert_eq!(shifts, &[-1, 0]);
                assert_eq!(*cardinality, 4); // 2 x 2
            }
            other => panic!("Expected Shift, got {other:?}"),
        }
        assert_eq!(shifted.cardinality(), 4);
    }

    #[test]
    fn a_named_node_below_a_shift_is_left_in_place() {
        let input = temporal_input("a", 5);
        let named_input = Arc::new(LogicalNode::Named {
            parent: input,
            name: "x".to_string(),
        });
        let selected = named_input.select(vec![0, 1]).unwrap();
        let mag = selected.magnitude();
        let shifted = LogicalNode::shift(mag, vec![-1, 0], BroadcastMode::Cross).unwrap();

        match &shifted {
            LogicalNode::Shift { parent, .. } => match parent.as_ref() {
                LogicalNode::Magnitude(sel) => match sel.as_ref() {
                    LogicalNode::Select { parent, .. } => assert!(
                        matches!(parent.as_ref(), LogicalNode::Named { .. }),
                        "the Named wrapper survives the shift"
                    ),
                    other => panic!("Expected Select, got {other:?}"),
                },
                other => panic!("Expected Magnitude, got {other:?}"),
            },
            other => panic!("Expected Shift, got {other:?}"),
        }
        assert_eq!(shifted.cardinality(), 4);
    }

    #[test]
    fn a_cross_shift_over_an_angle_of_two_selections_wraps_the_angle() {
        // The offsets multiply the angle alone, not the selections below it.
        let a = temporal_input("a", 3);
        let b = temporal_input("b", 3);
        let disp = a.displacement(b, BroadcastMode::ElementWise).unwrap();
        let sel0 = disp.clone().select(vec![0]).unwrap();
        let sel1 = disp.select(vec![1]).unwrap();
        let angle_node = sel0.angle(sel1, BroadcastMode::ElementWise).unwrap();

        let shifted = LogicalNode::shift(angle_node, vec![-1, -2], BroadcastMode::Cross).unwrap();

        match &shifted {
            LogicalNode::Shift {
                parent,
                cardinality,
                ..
            } => {
                assert_eq!(*cardinality, 2, "1 feature x 2 offsets");
                match parent.as_ref() {
                    LogicalNode::Angle { from, to, .. } => {
                        match from.as_ref() {
                            LogicalNode::Select { indices, parent } => {
                                assert_eq!(indices, &[0], "the selection is not reindexed");
                                assert_eq!(parent.cardinality(), 3, "nor is its parent widened");
                            }
                            other => panic!("Expected Select on from, got {other:?}"),
                        }
                        match to.as_ref() {
                            LogicalNode::Select { indices, .. } => assert_eq!(indices, &[1]),
                            other => panic!("Expected Select on to, got {other:?}"),
                        }
                    }
                    other => panic!("Expected Angle under the shift, got {other:?}"),
                }
            }
            other => panic!("Expected Shift, got {other:?}"),
        }
        assert_eq!(shifted.cardinality(), 2);
    }

    #[test]
    fn a_cross_shift_over_a_selection_of_a_cross_binary_is_an_ordinary_wrap() {
        // 2 angles x 2 offsets = 4
        let a = temporal_input("a", 2);
        let b = temporal_input("b", 3);
        let disp_cross = a.displacement(b, BroadcastMode::Cross).unwrap();
        let sel = disp_cross.select(vec![0, 1]).unwrap();
        let angle_node = sel.clone().angle(sel, BroadcastMode::ElementWise).unwrap();

        let shifted = LogicalNode::shift(angle_node, vec![-1, -2], BroadcastMode::Cross)
            .expect("a cross-mode parent accepts a shift");

        assert_wraps(&shifted, &[-1, -2], |p| {
            matches!(p, LogicalNode::Angle { .. })
        });
        assert_eq!(shifted.cardinality(), 4);
    }

    #[test]
    fn an_element_wise_shift_pairs_each_feature_with_one_offset() {
        let a = temporal_input("a", 2);
        let b = temporal_input("b", 2);
        let disp = a.displacement(b, BroadcastMode::ElementWise).unwrap();
        let sel_all = disp.select(vec![0, 1]).unwrap();
        let mag = sel_all.magnitude();

        let shifted = LogicalNode::shift(mag, vec![-1, -2], BroadcastMode::ElementWise).unwrap();

        assert_wraps(&shifted, &[-1, -2], |p| {
            matches!(p, LogicalNode::Magnitude(_))
        });
        assert_eq!(
            shifted.cardinality(),
            2,
            "two features paired with two offsets stay two features"
        );
    }

    #[test]
    fn an_element_wise_shift_broadcasts_a_one_wide_expression() {
        let a = temporal_input("a", 1);
        let b = temporal_input("b", 1);
        let disp = a.displacement(b, BroadcastMode::ElementWise).unwrap();
        let sel = disp.select(vec![0]).unwrap();
        let mag = sel.magnitude();

        let shifted =
            LogicalNode::shift(mag, vec![-1, -2, -3], BroadcastMode::ElementWise).unwrap();

        assert_wraps(&shifted, &[-1, -2, -3], |p| {
            matches!(p, LogicalNode::Magnitude(_))
        });
        assert_eq!(
            shifted.cardinality(),
            3,
            "one feature broadcasts across three offsets"
        );
    }

    #[test]
    fn a_shift_over_an_element_wise_shift_of_a_reduction_is_rejected_on_arity() {
        use crate::logical::ReduceOp;
        let a = temporal_input("a", 3);
        let b = temporal_input("b", 3);
        let disp = Arc::new(LogicalNode::displacement(a, b, BroadcastMode::ElementWise).unwrap());
        let reduce = Arc::new(LogicalNode::reduce(disp, ReduceOp::Sum));
        let sel = Arc::new(LogicalNode::select(reduce, vec![0]).unwrap());

        // A parent with one feature broadcasts to the three offsets.
        let shifted =
            LogicalNode::shift(sel, vec![-1, -2, -3], BroadcastMode::ElementWise).unwrap();
        assert_eq!(shifted.cardinality(), 3);

        // Two features do not match three offsets.
        let c = temporal_input("c", 2);
        let d = temporal_input("d", 2);
        let wide = Arc::new(LogicalNode::displacement(c, d, BroadcastMode::ElementWise).unwrap());
        let err = LogicalNode::shift(wide, vec![-1, -2, -3], BroadcastMode::ElementWise)
            .expect_err("2 features cannot pair with 3 offsets");
        assert!(
            err.contains("2 features and 3 shifts cannot be paired one by one"),
            "got: {err}"
        );
    }

    #[test]
    fn a_single_offset_shift_over_a_shifted_expression_nests_rather_than_merging() {
        // Both shifts stay, and the compiler adds their offsets.
        let input = temporal_input("a", 3);
        let shifted_input =
            LogicalNode::shift(input, vec![-1, -2, -3], BroadcastMode::ElementWise).unwrap();
        let mag = Arc::new(shifted_input).magnitude();
        let reshifted = LogicalNode::shift(mag, vec![1], BroadcastMode::ElementWise).unwrap();

        match &reshifted {
            LogicalNode::Shift { parent, shifts, .. } => {
                assert_eq!(shifts, &[1]);
                match parent.as_ref() {
                    LogicalNode::Magnitude(inner) => match inner.as_ref() {
                        LogicalNode::Shift { shifts, .. } => assert_eq!(shifts, &[-1, -2, -3]),
                        other => panic!("Expected the inner Shift, got {other:?}"),
                    },
                    other => panic!("Expected Magnitude, got {other:?}"),
                }
            }
            other => panic!("Expected Shift, got {other:?}"),
        }
        assert_eq!(reshifted.cardinality(), 3);
    }

    #[test]
    fn a_multi_offset_shift_over_a_shifted_expression_nests() {
        let input = temporal_input("a", 3);
        let shifted_input =
            LogicalNode::shift(input, vec![-1], BroadcastMode::ElementWise).unwrap();
        let mag = Arc::new(shifted_input).magnitude();
        let reshifted = LogicalNode::shift(mag, vec![-1, 0], BroadcastMode::Cross).unwrap();

        match &reshifted {
            LogicalNode::Shift {
                parent,
                shifts,
                cardinality,
                ..
            } => {
                assert_eq!(shifts, &[-1, 0]);
                assert_eq!(*cardinality, 6); // 3 x 2
                assert!(matches!(parent.as_ref(), LogicalNode::Magnitude(_)));
            }
            other => panic!("Expected Shift, got {other:?}"),
        }
        assert_eq!(reshifted.cardinality(), 6);
    }

    #[test]
    fn a_shift_over_a_displacement_against_a_static_source_wraps_the_whole() {
        let temporal = temporal_input("t", 3);
        let stat = static_input("s", 3);
        let disp = temporal
            .displacement(stat, BroadcastMode::ElementWise)
            .unwrap();
        let shifted = LogicalNode::shift(disp, vec![-1], BroadcastMode::ElementWise).unwrap();

        match &shifted {
            LogicalNode::Shift { parent, .. } => match parent.as_ref() {
                LogicalNode::Displacement { from, to, .. } => {
                    assert!(matches!(from.as_ref(), LogicalNode::InputSource { .. }));
                    assert!(
                        matches!(to.as_ref(), LogicalNode::StaticInputSource { .. }),
                        "the static leg is untouched, got {to:?}"
                    );
                }
                other => panic!("Expected Displacement, got {other:?}"),
            },
            other => panic!("Expected Shift, got {other:?}"),
        }
        assert_eq!(shifted.cardinality(), 3);
    }

    #[test]
    fn a_shift_over_a_concatenation_wraps_the_concatenation() {
        let a = temporal_input("a", 2);
        let b = temporal_input("b", 3);
        let concat = LogicalNode::Concatenate {
            left: a.magnitude(),
            right: b.magnitude(),
            cardinality: 5,
        };
        let shifted =
            LogicalNode::shift(Arc::new(concat), vec![-1], BroadcastMode::ElementWise).unwrap();

        match &shifted {
            LogicalNode::Shift { parent, .. } => match parent.as_ref() {
                LogicalNode::Concatenate { cardinality, .. } => assert_eq!(*cardinality, 5),
                other => panic!("Expected Concatenate under the shift, got {other:?}"),
            },
            other => panic!("Expected Shift, got {other:?}"),
        }
        assert_eq!(shifted.cardinality(), 5);
    }

    #[test]
    fn a_shift_over_a_finalized_shift_wraps_the_finalize() {
        // The outer shift reads the filled series.
        let input = temporal_input("a", 3);
        let shifted_input =
            LogicalNode::shift(input, vec![-1], BroadcastMode::ElementWise).unwrap();
        let finalized = Arc::new(shifted_input).finalize_shift(FillMode::Edge);
        let reshifted =
            LogicalNode::shift(finalized, vec![-2], BroadcastMode::ElementWise).unwrap();

        match &reshifted {
            LogicalNode::Shift { parent, shifts, .. } => {
                assert_eq!(shifts, &[-2]);
                match parent.as_ref() {
                    LogicalNode::FinalizeShift { parent, fill } => {
                        assert_eq!(*fill, FillMode::Edge);
                        match parent.as_ref() {
                            LogicalNode::Shift { shifts, .. } => assert_eq!(shifts, &[-1]),
                            other => panic!("Expected the inner Shift, got {other:?}"),
                        }
                    }
                    other => panic!("Expected FinalizeShift, got {other:?}"),
                }
            }
            other => panic!("Expected Shift, got {other:?}"),
        }
        assert_eq!(reshifted.cardinality(), 3);
    }
}
