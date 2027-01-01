//! The nodes a graph is lowered to, and the bytecode they emit.

use crate::logical::ReduceOp;
use crate::primitives::{FillMode, OpType, Reach};

use super::bytecode::{
    AbsSelectInfo, CacheLoadInfo, CompileCtx, ConcatSelectInfo, FlattenSelectInfo, Instruction,
    KTransform, LoadInfo, RowMaskInfo, ShiftInfo,
};
use super::index_mapper::IndexMapper;

/// Where the values of a cache at one time offset are in its buffer.
///
/// A buffer belongs to one timestamp and has an entry for each offset the cache is
/// read at: the feature `c` at [`CacheSlot::offset`] is the entry
/// `addend + c * stride`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CacheSlot {
    /// The sum of the shifts above the read.
    pub offset: i32,
    /// The entry of feature 0 at this offset.
    pub addend: usize,
    /// The number of offsets in the buffer.
    pub stride: usize,
}

/// A node of the lowered graph.
///
/// Each node emits its bytecode, which is then compiled to native code.
#[derive(Clone, Debug)]
pub enum OpNode {
    /// Load values of a temporal source.
    ///
    /// The mapper gives the entries of `source_indices` and of `shifts` for the
    /// output feature k.
    Load {
        source_name: String,
        /// Points of the source
        source_indices: Vec<usize>,
        /// Time offsets, one or more
        shifts: Vec<i32>,
        mapper: IndexMapper,
        /// Values per point: 1 for a source of scalars, 2 for points and vectors.
        /// A narrower array would be read past its end.
        dimensionality: usize,
        /// Points of the source, as the expression declares it. A selection
        /// folded into this load leaves the array and its size alone.
        declared_cardinality: usize,
    },

    /// Load values of a static source, the same at every timestamp.
    LoadStatic {
        source_name: String,
        /// Points of the source
        source_indices: Vec<usize>,
        mapper: IndexMapper,
        /// Values per point, as on [`OpNode::Load`].
        dimensionality: usize,
        /// Points of the source, as on [`OpNode::Load`].
        declared_cardinality: usize,
    },

    /// The absolute values of time offsets, the divisor of divide_dt
    ShiftValue {
        shifts: Vec<i32>,
        mapper: IndexMapper,
    },

    /// Constant value
    Val(f64),

    /// Binary operation on vectors (element-wise on x,y components)
    BinaryVec {
        op: OpType,
        left: Box<OpNode>,
        right: Box<OpNode>,
        mapper: IndexMapper,
    },

    /// Binary operation on scalars
    BinaryScalar {
        op: OpType,
        left: Box<OpNode>,
        right: Box<OpNode>,
        mapper: IndexMapper,
    },

    /// Scale vector by scalar (Vector op Scalar -> Vector)
    ScaleVec {
        op: OpType,
        vector: Box<OpNode>,
        scalar: Box<OpNode>,
        mapper: IndexMapper,
    },

    /// Displacement: Point - Point -> Vector
    Displacement {
        from: Box<OpNode>,
        to: Box<OpNode>,
        mapper: IndexMapper,
    },

    /// Magnitude: Vector -> Scalar
    Magnitude { parent: Box<OpNode> },

    /// Angle between two vectors: Vector x Vector -> Scalar (radians)
    Angle {
        from: Box<OpNode>,
        to: Box<OpNode>,
        mapper: IndexMapper,
    },

    /// Project vector onto another: Vector x Vector -> Vector
    Project {
        target: Box<OpNode>,
        onto: Box<OpNode>,
        mapper: IndexMapper,
    },

    /// Scalar projection coefficient: Vector x Vector -> Scalar
    /// Computes t = dot(target, onto) / dot(onto, onto)
    ProjectScalar {
        target: Box<OpNode>,
        onto: Box<OpNode>,
        mapper: IndexMapper,
    },

    /// Components along and across a direction: Vector x Vector -> Vector
    /// x is the signed length along `onto`, y the signed length across it.
    ProjectComponents {
        target: Box<OpNode>,
        onto: Box<OpNode>,
        mapper: IndexMapper,
    },

    /// Vector rejection: Vector x Vector -> Vector
    /// Computes the component of target perpendicular to onto:
    /// reject(target, onto) = target - project(target, onto)
    Reject {
        target: Box<OpNode>,
        onto: Box<OpNode>,
        mapper: IndexMapper,
    },

    /// Cosine similarity: Vector x Vector -> Scalar
    /// Computes dot(a, b) / (|a| * |b|). A zero-length operand gives NaN.
    Alignment {
        left: Box<OpNode>,
        right: Box<OpNode>,
        mapper: IndexMapper,
    },

    /// Binary reduction operation: Scalar x Scalar -> Scalar (min/max)
    BinaryReduce {
        op: ReduceOp,
        left: Box<OpNode>,
        right: Box<OpNode>,
        mapper: IndexMapper,
    },

    /// Let `inner` compute the feature that the mapper gives for k.
    ///
    /// A reduction selects its features this way.
    Remap {
        inner: Box<OpNode>,
        mapper: IndexMapper,
    },

    /// The features of `inner` at several time offsets.
    ///
    /// It emits no instruction. The loads below it find the feature and the offset
    /// for each output feature in the k-context.
    ShiftAxis {
        inner: Box<OpNode>,
        size: usize,
        offsets: Vec<i32>,
        element_wise: bool,
    },

    /// The features of `left`, then those of `right`, both scalars.
    Concatenate {
        left: Box<OpNode>,
        right: Box<OpNode>,
        left_cardinality: usize,
    },

    /// The components of points or vectors as scalars:
    /// `[x0, y0, x1, y1, ..., xN-1, yN-1]`
    ///
    /// The output feature k is the component k % 2 of the feature k / 2.
    Flatten {
        parent: Box<OpNode>,
        parent_cardinality: usize,
    },

    /// Absolute value of scalars.
    Absolute {
        parent: Box<OpNode>,
        /// The features it applies to, or all.
        mask: Option<Vec<bool>>,
    },

    /// Wrap an angle into [-pi, pi).
    WrapAngle { parent: Box<OpNode> },

    /// Replace every non-finite component with a finite constant.
    FillNonFinite { parent: Box<OpNode>, value: f64 },

    /// Absolute value of the components `abs_x` and `abs_y` of vectors.
    VectorAbs {
        parent: Box<OpNode>,
        /// The features it applies to, or all.
        mask: Option<Vec<bool>>,
        abs_x: bool,
        abs_y: bool,
    },

    /// Load from a cache buffer, which is computed before its reads.
    CacheLoad {
        /// Position of the cache in the order they are computed in
        cache_idx: usize,
        /// Features of the cache
        source_indices: Vec<usize>,
        /// The entries of each time offset in the buffer. Empty for a static
        /// cache, which has one entry per feature for all offsets.
        slot_map: Vec<CacheSlot>,
        /// The offsets that the body of the cache reads, for all of its features
        /// together. A mask above this load covers them if the program is compiled
        /// without its caches. A kernel covers those of the feature that is read.
        body_reach: Reach,
        mapper: IndexMapper,
        /// Values per feature: 1 for scalars, 2 for points and vectors.
        dimensionality: usize,
    },

    /// Fill the rows of `parent` whose reads do not all fall inside the time axis.
    ///
    /// Each output feature has a reach `lo..=hi`, the offsets of the reads below
    /// this node that it uses. Row `t` is a boundary row of the feature when
    /// `t + lo < 0` or `t + hi >= T`. It takes the constant of `fill`, or NaN
    /// without one, in every component. With [`FillMode::Edge`] it is a copy of
    /// the nearest row that is no boundary row, or NaN where every row is one.
    RowMask {
        parent: Box<OpNode>,
        fill: Option<FillMode>,
    },
}

impl OpNode {
    pub fn load(
        source_name: impl Into<String>,
        source_indices: Vec<usize>,
        shifts: Vec<i32>,
        mapper: IndexMapper,
        dimensionality: usize,
        declared_cardinality: usize,
    ) -> Self {
        OpNode::Load {
            source_name: source_name.into(),
            source_indices,
            shifts,
            mapper,
            dimensionality,
            declared_cardinality,
        }
    }

    pub fn load_static(
        source_name: impl Into<String>,
        source_indices: Vec<usize>,
        mapper: IndexMapper,
        dimensionality: usize,
        declared_cardinality: usize,
    ) -> Self {
        OpNode::LoadStatic {
            source_name: source_name.into(),
            source_indices,
            mapper,
            dimensionality,
            declared_cardinality,
        }
    }

    pub fn shift_value(shifts: Vec<i32>, mapper: IndexMapper) -> Self {
        OpNode::ShiftValue { shifts, mapper }
    }

    pub fn val(v: f64) -> Self {
        OpNode::Val(v)
    }

    pub fn displacement(from: OpNode, to: OpNode, mapper: IndexMapper) -> Self {
        OpNode::Displacement {
            from: Box::new(from),
            to: Box::new(to),
            mapper,
        }
    }

    pub fn magnitude(parent: OpNode) -> Self {
        OpNode::Magnitude {
            parent: Box::new(parent),
        }
    }

    pub fn angle(from: OpNode, to: OpNode, mapper: IndexMapper) -> Self {
        OpNode::Angle {
            from: Box::new(from),
            to: Box::new(to),
            mapper,
        }
    }

    pub fn project(target: OpNode, onto: OpNode, mapper: IndexMapper) -> Self {
        OpNode::Project {
            target: Box::new(target),
            onto: Box::new(onto),
            mapper,
        }
    }

    pub fn project_scalar(target: OpNode, onto: OpNode, mapper: IndexMapper) -> Self {
        OpNode::ProjectScalar {
            target: Box::new(target),
            onto: Box::new(onto),
            mapper,
        }
    }

    pub fn project_components(target: OpNode, onto: OpNode, mapper: IndexMapper) -> Self {
        OpNode::ProjectComponents {
            target: Box::new(target),
            onto: Box::new(onto),
            mapper,
        }
    }

    pub fn reject(target: OpNode, onto: OpNode, mapper: IndexMapper) -> Self {
        OpNode::Reject {
            target: Box::new(target),
            onto: Box::new(onto),
            mapper,
        }
    }

    pub fn alignment(left: OpNode, right: OpNode, mapper: IndexMapper) -> Self {
        OpNode::Alignment {
            left: Box::new(left),
            right: Box::new(right),
            mapper,
        }
    }

    pub fn binary_vec(op: OpType, left: OpNode, right: OpNode, mapper: IndexMapper) -> Self {
        OpNode::BinaryVec {
            op,
            left: Box::new(left),
            right: Box::new(right),
            mapper,
        }
    }

    pub fn binary_scalar(op: OpType, left: OpNode, right: OpNode, mapper: IndexMapper) -> Self {
        OpNode::BinaryScalar {
            op,
            left: Box::new(left),
            right: Box::new(right),
            mapper,
        }
    }

    pub fn scale_vec(op: OpType, vector: OpNode, scalar: OpNode, mapper: IndexMapper) -> Self {
        OpNode::ScaleVec {
            op,
            vector: Box::new(vector),
            scalar: Box::new(scalar),
            mapper,
        }
    }

    pub fn binary_reduce(op: ReduceOp, left: OpNode, right: OpNode, mapper: IndexMapper) -> Self {
        OpNode::BinaryReduce {
            op,
            left: Box::new(left),
            right: Box::new(right),
            mapper,
        }
    }

    pub fn remap(inner: OpNode, mapper: IndexMapper) -> Self {
        OpNode::Remap {
            inner: Box::new(inner),
            mapper,
        }
    }

    pub fn shift_axis(inner: OpNode, size: usize, offsets: Vec<i32>, element_wise: bool) -> OpNode {
        OpNode::ShiftAxis {
            inner: Box::new(inner),
            size,
            offsets,
            element_wise,
        }
    }

    pub fn concatenate(left: OpNode, right: OpNode, left_cardinality: usize) -> Self {
        OpNode::Concatenate {
            left: Box::new(left),
            right: Box::new(right),
            left_cardinality,
        }
    }

    pub fn flatten(parent: OpNode, parent_cardinality: usize) -> Self {
        OpNode::Flatten {
            parent: Box::new(parent),
            parent_cardinality,
        }
    }

    pub fn absolute(parent: OpNode, mask: Option<Vec<bool>>) -> Self {
        OpNode::Absolute {
            parent: Box::new(parent),
            mask,
        }
    }

    pub fn wrap_angle(parent: OpNode) -> Self {
        OpNode::WrapAngle {
            parent: Box::new(parent),
        }
    }

    pub fn fill_non_finite(parent: OpNode, value: f64) -> Self {
        OpNode::FillNonFinite {
            parent: Box::new(parent),
            value,
        }
    }

    pub fn vector_abs(parent: OpNode, mask: Option<Vec<bool>>, abs_x: bool, abs_y: bool) -> Self {
        OpNode::VectorAbs {
            parent: Box::new(parent),
            mask,
            abs_x,
            abs_y,
        }
    }

    pub fn cache_load(
        cache_idx: usize,
        source_indices: Vec<usize>,
        slot_map: Vec<CacheSlot>,
        body_reach: Reach,
        mapper: IndexMapper,
        dimensionality: usize,
    ) -> Self {
        OpNode::CacheLoad {
            cache_idx,
            source_indices,
            slot_map,
            body_reach,
            mapper,
            dimensionality,
        }
    }

    pub fn row_mask(parent: OpNode, fill: Option<FillMode>) -> Self {
        OpNode::RowMask {
            parent: Box::new(parent),
            fill,
        }
    }

    // ========================================================================
    // Accessors
    // ========================================================================

    /// The mapper of an operation with two operands, and None for all other nodes.
    pub fn mapper(&self) -> Option<&IndexMapper> {
        match self {
            OpNode::Displacement { mapper, .. }
            | OpNode::Angle { mapper, .. }
            | OpNode::Project { mapper, .. }
            | OpNode::ProjectScalar { mapper, .. }
            | OpNode::ProjectComponents { mapper, .. }
            | OpNode::Reject { mapper, .. }
            | OpNode::Alignment { mapper, .. }
            | OpNode::BinaryVec { mapper, .. }
            | OpNode::BinaryScalar { mapper, .. }
            | OpNode::ScaleVec { mapper, .. }
            | OpNode::BinaryReduce { mapper, .. } => Some(mapper),
            _ => None,
        }
    }

    /// Whether this is an operation with two operands.
    pub fn is_binary(&self) -> bool {
        self.mapper().is_some()
    }

    // ========================================================================
    // Bytecode Compilation
    // ========================================================================

    /// Returns true if this node produces a scalar output, false for vector.
    pub fn is_scalar_output(&self) -> bool {
        match self {
            OpNode::Load { dimensionality, .. } => *dimensionality == 1,
            OpNode::LoadStatic { dimensionality, .. } => *dimensionality == 1,
            OpNode::ShiftValue { .. } => true,
            OpNode::Val(_) => true,
            OpNode::Magnitude { .. } => true,
            OpNode::Displacement { .. } => false,
            OpNode::Angle { .. } => true,
            OpNode::Alignment { .. } => true,
            OpNode::Project { .. } => false,
            OpNode::ProjectScalar { .. } => true,
            OpNode::ProjectComponents { .. } => false,
            OpNode::Reject { .. } => false,
            OpNode::BinaryVec { .. } => false,
            OpNode::BinaryScalar { .. } => true,
            OpNode::BinaryReduce { .. } => true,
            OpNode::ScaleVec { .. } => false,
            OpNode::Remap { inner, .. } => inner.is_scalar_output(),
            OpNode::ShiftAxis { inner, .. } => inner.is_scalar_output(),
            OpNode::Concatenate { .. } => true,
            OpNode::Flatten { .. } => true,
            OpNode::Absolute { .. } => true,
            OpNode::WrapAngle { .. } => true,
            OpNode::FillNonFinite { parent, .. } => parent.is_scalar_output(),
            OpNode::VectorAbs { .. } => false,
            OpNode::CacheLoad { dimensionality, .. } => *dimensionality == 1,
            OpNode::RowMask { parent, .. } => parent.is_scalar_output(),
        }
    }

    /// Emit the instructions of this node after those of its children.
    pub fn emit_bytecode(&self, ctx: &mut CompileCtx, k_context: &mut Vec<KTransform>) {
        match self {
            OpNode::Load {
                source_name,
                source_indices,
                shifts,
                mapper,
                dimensionality,
                declared_cardinality,
            } => {
                let source_idx = ctx.get_source_idx(source_name);
                let load_info = LoadInfo {
                    source_idx,
                    source_indices: source_indices.clone(),
                    shifts: shifts.clone(),
                    mapper: mapper.clone(),
                    dimensionality: *dimensionality,
                    declared_cardinality: *declared_cardinality,
                };
                let load_idx = ctx.add_load(load_info, k_context);

                ctx.emit(Instruction::LoadValue {
                    load_idx,
                    source_idx,
                });
            }

            OpNode::LoadStatic {
                source_name,
                source_indices,
                mapper,
                dimensionality,
                declared_cardinality,
            } => {
                let source_idx = ctx.get_static_source_idx(source_name);
                let load_info = LoadInfo {
                    source_idx,
                    source_indices: source_indices.clone(),
                    shifts: vec![],
                    mapper: mapper.clone(),
                    dimensionality: *dimensionality,
                    declared_cardinality: *declared_cardinality,
                };
                let load_idx = ctx.add_static_load(load_info, k_context);

                ctx.emit(Instruction::LoadStaticValue {
                    load_idx,
                    source_idx,
                });
            }

            OpNode::ShiftValue { shifts, mapper } => {
                let shift_info = ShiftInfo {
                    shifts: shifts.clone(),
                    mapper: mapper.clone(),
                };
                let shift_idx = ctx.add_shift_value(shift_info, k_context);

                ctx.emit(Instruction::LoadShiftValue { shift_idx });
            }

            OpNode::Val(v) => {
                ctx.emit(Instruction::Const(*v));
            }

            OpNode::Magnitude { parent } => {
                parent.emit_bytecode(ctx, k_context);
                ctx.emit(Instruction::Magnitude);
            }

            OpNode::Displacement { from, to, mapper } => {
                self.emit_binary(ctx, k_context, from, to, mapper, Instruction::Displacement);
            }

            OpNode::Angle { from, to, mapper } => {
                self.emit_binary(ctx, k_context, from, to, mapper, Instruction::AngleBetween);
            }

            OpNode::Project {
                target,
                onto,
                mapper,
            } => {
                self.emit_binary(ctx, k_context, target, onto, mapper, Instruction::Project);
            }

            OpNode::ProjectScalar {
                target,
                onto,
                mapper,
            } => {
                self.emit_binary(
                    ctx,
                    k_context,
                    target,
                    onto,
                    mapper,
                    Instruction::ProjectScalar,
                );
            }

            OpNode::ProjectComponents {
                target,
                onto,
                mapper,
            } => {
                self.emit_binary(
                    ctx,
                    k_context,
                    target,
                    onto,
                    mapper,
                    Instruction::ProjectComponents,
                );
            }

            OpNode::Reject {
                target,
                onto,
                mapper,
            } => {
                self.emit_binary(ctx, k_context, target, onto, mapper, Instruction::Reject);
            }

            OpNode::Alignment {
                left,
                right,
                mapper,
            } => {
                self.emit_binary(ctx, k_context, left, right, mapper, Instruction::Alignment);
            }

            OpNode::BinaryVec {
                op,
                left,
                right,
                mapper,
            } => {
                self.emit_binary(
                    ctx,
                    k_context,
                    left,
                    right,
                    mapper,
                    Instruction::vec_op(*op),
                );
            }

            OpNode::BinaryScalar {
                op,
                left,
                right,
                mapper,
            } => {
                self.emit_binary(
                    ctx,
                    k_context,
                    left,
                    right,
                    mapper,
                    Instruction::scalar_op(*op),
                );
            }

            OpNode::ScaleVec {
                op,
                vector,
                scalar,
                mapper,
            } => {
                self.emit_binary(
                    ctx,
                    k_context,
                    vector,
                    scalar,
                    mapper,
                    Instruction::scale_vec_op(*op),
                );
            }

            OpNode::BinaryReduce {
                op,
                left,
                right,
                mapper,
            } => {
                self.emit_binary(
                    ctx,
                    k_context,
                    left,
                    right,
                    mapper,
                    Instruction::reduce_op(*op),
                );
            }

            OpNode::Remap { inner, mapper } => {
                k_context.push(KTransform::Remap(mapper.clone()));
                inner.emit_bytecode(ctx, k_context);
                k_context.pop();
            }

            OpNode::ShiftAxis {
                inner,
                size,
                offsets,
                element_wise,
            } => {
                k_context.push(if *element_wise {
                    KTransform::OffsetDiagonal {
                        offsets: offsets.clone(),
                    }
                } else {
                    KTransform::OffsetProduct {
                        size: *size,
                        offsets: offsets.clone(),
                    }
                });
                inner.emit_bytecode(ctx, k_context);
                k_context.pop();
            }

            OpNode::Concatenate {
                left,
                right,
                left_cardinality,
            } => {
                // The select is resolved for the output features, before a frame for
                // the operands is pushed.
                let select_idx = ctx.add_concat_select(
                    ConcatSelectInfo {
                        left_cardinality: *left_cardinality,
                    },
                    k_context,
                );

                // No result depends on its values for k >= left_cardinality.
                k_context.push(KTransform::ConcatenateLeft {
                    left_cardinality: *left_cardinality,
                });
                left.emit_bytecode(ctx, k_context);
                k_context.pop();

                // No result depends on its values for k < left_cardinality.
                k_context.push(KTransform::ConcatenateRight {
                    left_cardinality: *left_cardinality,
                });
                right.emit_bytecode(ctx, k_context);
                k_context.pop();

                ctx.emit(Instruction::ConcatenateSelect { select_idx });
            }

            OpNode::Flatten { parent, .. } => {
                // The select is resolved for the output features, as above.
                let select_idx = ctx.add_flatten_select(FlattenSelectInfo, k_context);

                // The parent computes the feature k / 2.
                k_context.push(KTransform::Flatten);
                parent.emit_bytecode(ctx, k_context);
                k_context.pop();

                ctx.emit(Instruction::FlattenSelect { select_idx });
            }

            OpNode::Absolute { parent, mask } => {
                parent.emit_bytecode(ctx, k_context);

                let select_idx = match mask {
                    None => None,
                    Some(m) => {
                        let idx = ctx.add_abs_select(AbsSelectInfo { mask: m.clone() }, k_context);
                        Some(idx)
                    }
                };

                ctx.emit(Instruction::ScalarAbs { select_idx });
            }

            OpNode::WrapAngle { parent } => {
                parent.emit_bytecode(ctx, k_context);
                ctx.emit(Instruction::ScalarWrapAngle);
            }

            OpNode::FillNonFinite { parent, value } => {
                parent.emit_bytecode(ctx, k_context);
                ctx.emit(Instruction::FillNonFinite(*value));
            }

            OpNode::VectorAbs {
                parent,
                mask,
                abs_x,
                abs_y,
            } => {
                parent.emit_bytecode(ctx, k_context);

                let select_idx = match mask {
                    None => None,
                    Some(m) => {
                        let idx = ctx.add_abs_select(AbsSelectInfo { mask: m.clone() }, k_context);
                        Some(idx)
                    }
                };

                ctx.emit(Instruction::VectorAbs {
                    select_idx,
                    abs_x: *abs_x,
                    abs_y: *abs_y,
                });
            }

            OpNode::CacheLoad {
                cache_idx,
                source_indices,
                slot_map,
                body_reach,
                mapper,
                dimensionality,
            } => {
                let info = CacheLoadInfo {
                    cache_idx: *cache_idx,
                    source_indices: source_indices.clone(),
                    slot_map: slot_map.clone(),
                    body_reach: *body_reach,
                    mapper: mapper.clone(),
                };
                let load_idx = ctx.add_cache_load(info, k_context);
                let buffer_idx = ctx.cache_buffer_idx(*cache_idx);
                let is_scalar = *dimensionality == 1;
                ctx.emit(Instruction::LoadCacheValue {
                    load_idx,
                    cache_idx: buffer_idx,
                    is_scalar,
                });
            }

            OpNode::RowMask { parent, fill } => {
                // The mask is recorded before its frame opens: its row is
                // read at the offsets between it and the fill around it.
                let mask_idx = ctx.add_row_mask(RowMaskInfo { fill: *fill }, k_context);
                // The reads emitted until the frame closes are its reach.
                ctx.open_row_mask(mask_idx);
                if matches!(fill, Some(FillMode::Edge)) {
                    // The reads below are offset from the row of this scope.
                    ctx.emit(Instruction::EnterRowScope { mask_idx });
                    k_context.push(KTransform::RowScope);
                    parent.emit_bytecode(ctx, k_context);
                    k_context.pop();
                } else {
                    parent.emit_bytecode(ctx, k_context);
                }
                ctx.close_row_mask();
                ctx.emit(Instruction::RowMask { mask_idx });
            }
        }
    }

    /// Emit both operands and then the instruction.
    fn emit_binary(
        &self,
        ctx: &mut CompileCtx,
        k_context: &mut Vec<KTransform>,
        left: &OpNode,
        right: &OpNode,
        mapper: &IndexMapper,
        final_instr: Instruction,
    ) {
        let needs_index_mgmt = !matches!(mapper, IndexMapper::Identity);

        if needs_index_mgmt {
            k_context.push(KTransform::Left(mapper.clone()));
        }
        left.emit_bytecode(ctx, k_context);
        if needs_index_mgmt {
            k_context.pop();
        }

        if needs_index_mgmt {
            k_context.push(KTransform::Right(mapper.clone()));
        }
        right.emit_bytecode(ctx, k_context);
        if needs_index_mgmt {
            k_context.pop();
        }

        ctx.emit(final_instr);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::input::InputData;
    use crate::kernel::Kernel;
    use approx::assert_relative_eq;
    use ndarray::{Array3, array};

    fn make_test_data() -> Array3<f64> {
        // 3 time steps, 4 points, 2 coords (x, y)
        // Point 0: (0,0), (1,1), (2,2) over time
        // Point 1: (1,0), (2,1), (3,2)
        // Point 2: (0,1), (1,2), (2,3)
        // Point 3: (3,4), (4,5), (5,6)
        array![
            [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [3.0, 4.0]],
            [[1.0, 1.0], [2.0, 1.0], [1.0, 2.0], [4.0, 5.0]],
            [[2.0, 2.0], [3.0, 2.0], [2.0, 3.0], [5.0, 6.0]],
        ]
    }

    fn make_inputs(data: &Array3<f64>) -> InputData<'_> {
        InputData::new().add("pose", data.view()).unwrap()
    }

    fn single_shift_mapper() -> IndexMapper {
        IndexMapper::cross(IndexMapper::identity(), IndexMapper::broadcast_zero(), 1)
    }

    #[test]
    fn test_load_basic() {
        let data = make_test_data();
        let inputs = make_inputs(&data);
        let node = OpNode::load("pose", vec![0, 1, 2], vec![0], single_shift_mapper(), 2, 4);
        let kernel = Kernel::new(node, 3, 2, vec!["pose".to_string()], vec![]).unwrap();
        let result = kernel.compute(&inputs, None).unwrap();

        // At t=0, k=0 (point 0): (0, 0)
        assert_eq!(result[[0, 0, 0]], 0.0);
        assert_eq!(result[[0, 0, 1]], 0.0);

        // At t=1, k=1 (point 1): (2, 1)
        assert_eq!(result[[1, 1, 0]], 2.0);
        assert_eq!(result[[1, 1, 1]], 1.0);
    }

    #[test]
    fn test_load_with_shift() {
        let data = make_test_data();
        let inputs = make_inputs(&data);
        let load = OpNode::load("pose", vec![0], vec![-1], single_shift_mapper(), 2, 4);
        let node = OpNode::row_mask(load, Some(FillMode::Edge));
        let kernel = Kernel::new(node, 1, 2, vec!["pose".to_string()], vec![]).unwrap();
        let result = kernel.compute(&inputs, None).unwrap();

        // At t=0 the read is out of range. The row copies t=1, which
        // reads t=0: (0, 0)
        assert_eq!(result[[0, 0, 0]], 0.0);
        assert_eq!(result[[0, 0, 1]], 0.0);

        // At t=2, shift=-1 -> effective t=1: (1, 1)
        assert_eq!(result[[2, 0, 0]], 1.0);
        assert_eq!(result[[2, 0, 1]], 1.0);
    }

    #[test]
    fn test_load_with_nan_padding() {
        let data = make_test_data();
        let inputs = make_inputs(&data);
        let load = OpNode::load("pose", vec![0], vec![-1], single_shift_mapper(), 2, 4);
        let node = OpNode::row_mask(load, None);
        let kernel = Kernel::new(node, 1, 2, vec!["pose".to_string()], vec![]).unwrap();
        let result = kernel.compute(&inputs, None).unwrap();

        // At t=0 the read is out of range and no fill resolves it -> NaN
        assert!(result[[0, 0, 0]].is_nan());
        assert!(result[[0, 0, 1]].is_nan());
    }

    #[test]
    fn test_val() {
        let data = make_test_data();
        let inputs = make_inputs(&data);
        let node = OpNode::val(42.0);
        let kernel = Kernel::new(node, 1, 1, vec!["pose".to_string()], vec![]).unwrap();
        let result = kernel.compute(&inputs, None).unwrap();

        for t in 0..3 {
            assert_eq!(result[[t, 0, 0]], 42.0);
        }
    }

    #[test]
    fn test_displacement() {
        let data = make_test_data();
        let inputs = make_inputs(&data);
        let from = OpNode::load("pose", vec![0], vec![0], single_shift_mapper(), 2, 4);
        let to = OpNode::load("pose", vec![1], vec![0], single_shift_mapper(), 2, 4);
        let node = OpNode::displacement(from, to, IndexMapper::identity());
        let kernel = Kernel::new(node, 1, 2, vec!["pose".to_string()], vec![]).unwrap();
        let result = kernel.compute(&inputs, None).unwrap();

        // At t=0: to(1,0) - from(0,0) = (1,0)
        assert_eq!(result[[0, 0, 0]], 1.0);
        assert_eq!(result[[0, 0, 1]], 0.0);
    }

    #[test]
    fn test_magnitude() {
        let data = make_test_data();
        let inputs = make_inputs(&data);
        // Point 3 at t=0 is (3, 4), magnitude should be 5
        let load = OpNode::load("pose", vec![3], vec![0], single_shift_mapper(), 2, 4);
        let node = OpNode::magnitude(load);
        let kernel = Kernel::new(node, 1, 1, vec!["pose".to_string()], vec![]).unwrap();
        let result = kernel.compute(&inputs, None).unwrap();

        assert_relative_eq!(result[[0, 0, 0]], 5.0);
    }

    #[test]
    fn test_angle_perpendicular() {
        let data = make_test_data();
        let inputs = make_inputs(&data);
        // Create two perpendicular vectors: (1,0) and (0,1)

        // Vector (1,0): from point0 to point1 at t=0: (1,0)-(0,0)=(1,0)
        let from1 = OpNode::load("pose", vec![0], vec![0], single_shift_mapper(), 2, 4);
        let to1 = OpNode::load("pose", vec![1], vec![0], single_shift_mapper(), 2, 4);
        let v1 = OpNode::displacement(from1, to1, IndexMapper::identity());

        // Vector (0,1): from point0 to point2 at t=0: (0,1)-(0,0)=(0,1)
        let from2 = OpNode::load("pose", vec![0], vec![0], single_shift_mapper(), 2, 4);
        let to2 = OpNode::load("pose", vec![2], vec![0], single_shift_mapper(), 2, 4);
        let v2 = OpNode::displacement(from2, to2, IndexMapper::identity());

        let node = OpNode::angle(v1, v2, IndexMapper::identity());
        let kernel = Kernel::new(node, 1, 1, vec!["pose".to_string()], vec![]).unwrap();
        let result = kernel.compute(&inputs, None).unwrap();

        assert_relative_eq!(
            result[[0, 0, 0]],
            std::f64::consts::FRAC_PI_2,
            epsilon = 1e-10
        );
    }

    #[test]
    fn test_angle_same_direction() {
        let data = make_test_data();
        let inputs = make_inputs(&data);
        // Load point 1 which is (1,0) at t=0
        let load1 = OpNode::load("pose", vec![1], vec![0], single_shift_mapper(), 2, 4);
        let load2 = OpNode::load("pose", vec![1], vec![0], single_shift_mapper(), 2, 4);
        let node = OpNode::angle(load1, load2, IndexMapper::identity());
        let kernel = Kernel::new(node, 1, 1, vec!["pose".to_string()], vec![]).unwrap();
        let result = kernel.compute(&inputs, None).unwrap();

        assert!(result[[0, 0, 0]].abs() < 1e-10);
    }

    #[test]
    fn test_project() {
        let data = make_test_data();
        let inputs = make_inputs(&data);
        // Project (3,4) onto (1,0) -> should give (3,0)
        let target = OpNode::load("pose", vec![3], vec![0], single_shift_mapper(), 2, 4);
        let onto = OpNode::load("pose", vec![1], vec![0], single_shift_mapper(), 2, 4); // (1,0) at t=0

        let node = OpNode::project(target, onto, IndexMapper::identity());
        let kernel = Kernel::new(node, 1, 2, vec!["pose".to_string()], vec![]).unwrap();
        let result = kernel.compute(&inputs, None).unwrap();

        // proj_(1,0)(3,4) = ((3*1 + 4*0) / 1) * (1,0) = (3, 0)
        assert_relative_eq!(result[[0, 0, 0]], 3.0, epsilon = 1e-10);
        assert_relative_eq!(result[[0, 0, 1]], 0.0, epsilon = 1e-10);
    }

    #[test]
    fn test_project_onto_zero() {
        let data = array![[[0.0, 0.0], [1.0, 2.0]]];
        let inputs = make_inputs(&data);
        let target = OpNode::load("pose", vec![1], vec![0], single_shift_mapper(), 2, 2);
        let onto = OpNode::load("pose", vec![0], vec![0], single_shift_mapper(), 2, 2); // (0,0)

        let node = OpNode::project(target, onto, IndexMapper::identity());
        let kernel = Kernel::new(node, 1, 2, vec!["pose".to_string()], vec![]).unwrap();
        let result = kernel.compute(&inputs, None).unwrap();

        // The projection scale is 0/0 here, so both components are NaN.
        assert!(result[[0, 0, 0]].is_nan());
        assert!(result[[0, 0, 1]].is_nan());
    }

    #[test]
    fn test_binary_vec_add() {
        let data = make_test_data();
        let inputs = make_inputs(&data);
        let left = OpNode::load("pose", vec![2], vec![0], single_shift_mapper(), 2, 4);
        let right = OpNode::load("pose", vec![3], vec![0], single_shift_mapper(), 2, 4);
        let node = OpNode::binary_vec(OpType::Add, left, right, IndexMapper::identity());
        let kernel = Kernel::new(node, 1, 2, vec!["pose".to_string()], vec![]).unwrap();
        let result = kernel.compute(&inputs, None).unwrap();

        // t=0: (0,1) + (3,4) = (3,5)
        assert_eq!(result[[0, 0, 0]], 3.0);
        assert_eq!(result[[0, 0, 1]], 5.0);
    }

    #[test]
    fn test_binary_scalar_mul() {
        let data = make_test_data();
        let inputs = make_inputs(&data);
        let left = OpNode::val(3.0);
        let right = OpNode::val(4.0);
        let node = OpNode::binary_scalar(OpType::Mul, left, right, IndexMapper::identity());
        let kernel = Kernel::new(node, 1, 1, vec!["pose".to_string()], vec![]).unwrap();
        let result = kernel.compute(&inputs, None).unwrap();

        assert_eq!(result[[0, 0, 0]], 12.0);
    }

    #[test]
    fn test_scale_vec() {
        let data = make_test_data();
        let inputs = make_inputs(&data);
        let vector = OpNode::load("pose", vec![1], vec![0], single_shift_mapper(), 2, 4); // (1,0) at t=0
        let scalar = OpNode::val(2.0);
        let node = OpNode::scale_vec(OpType::Mul, vector, scalar, IndexMapper::identity());
        let kernel = Kernel::new(node, 1, 2, vec!["pose".to_string()], vec![]).unwrap();
        let result = kernel.compute(&inputs, None).unwrap();

        // (1,0) * 2 = (2, 0)
        assert_eq!(result[[0, 0, 0]], 2.0);
        assert_eq!(result[[0, 0, 1]], 0.0);
    }

    #[test]
    fn test_cross_mapper_displacement() {
        let data = make_test_data();
        let inputs = make_inputs(&data);
        // Cross product: 2 sources x 2 targets = 4 displacements
        let from = OpNode::load("pose", vec![0, 1], vec![0], single_shift_mapper(), 2, 4);
        let to = OpNode::load("pose", vec![2, 3], vec![0], single_shift_mapper(), 2, 4);
        let mapper = IndexMapper::cross(IndexMapper::identity(), IndexMapper::identity(), 2);
        let node = OpNode::displacement(from, to, mapper);
        let kernel = Kernel::new(node, 4, 2, vec!["pose".to_string()], vec![]).unwrap();
        let result = kernel.compute(&inputs, None).unwrap();

        // k=0: from[0]=point0, to[0]=point2 -> (0,1)-(0,0)=(0,1)
        assert_eq!(result[[0, 0, 0]], 0.0);
        assert_eq!(result[[0, 0, 1]], 1.0);

        // k=1: from[0]=point0, to[1]=point3 -> (3,4)-(0,0)=(3,4)
        assert_eq!(result[[0, 1, 0]], 3.0);
        assert_eq!(result[[0, 1, 1]], 4.0);

        // k=2: from[1]=point1, to[0]=point2 -> (0,1)-(1,0)=(-1,1)
        assert_eq!(result[[0, 2, 0]], -1.0);
        assert_eq!(result[[0, 2, 1]], 1.0);

        // k=3: from[1]=point1, to[1]=point3 -> (3,4)-(1,0)=(2,4)
        assert_eq!(result[[0, 3, 0]], 2.0);
        assert_eq!(result[[0, 3, 1]], 4.0);
    }

    #[test]
    fn test_chained_operations() {
        let data = make_test_data();
        let inputs = make_inputs(&data);
        let current = OpNode::load("pose", vec![0], vec![0], single_shift_mapper(), 2, 4);
        let previous = OpNode::load("pose", vec![0], vec![-1], single_shift_mapper(), 2, 4);

        let displacement = OpNode::displacement(previous, current, IndexMapper::identity());
        let magnitude = OpNode::magnitude(displacement);
        let masked = OpNode::row_mask(magnitude, Some(FillMode::Edge));
        let kernel = Kernel::new(masked, 1, 1, vec!["pose".to_string()], vec![]).unwrap();
        let result = kernel.compute(&inputs, None).unwrap();

        // At t=0 the whole expression copies t=1 and the step is a real one
        assert_relative_eq!(result[[0, 0, 0]], (2.0_f64).sqrt(), epsilon = 1e-10);

        // At t=1: current=(1,1), previous=(0,0), displacement=(1,1), magnitude=sqrt(2)
        assert_relative_eq!(result[[1, 0, 0]], (2.0_f64).sqrt(), epsilon = 1e-10);
    }

    #[test]
    fn test_load_with_multiple_shifts() {
        let data = make_test_data();
        let inputs = make_inputs(&data);
        // 2 points x 2 shifts = 4 outputs
        let mapper = IndexMapper::cross(IndexMapper::identity(), IndexMapper::identity(), 2);
        let load = OpNode::load("pose", vec![0, 1], vec![-1, 0], mapper, 2, 4);
        let node = OpNode::row_mask(load, Some(FillMode::Edge));
        let kernel = Kernel::new(node, 4, 2, vec!["pose".to_string()], vec![]).unwrap();
        let result = kernel.compute(&inputs, None).unwrap();

        // k=0: src=0, shift=-1 -> point0 at t-1
        // At t=1: effective_t=0, point0=(0,0)
        assert_eq!(result[[1, 0, 0]], 0.0);
        assert_eq!(result[[1, 0, 1]], 0.0);

        // k=1: src=0, shift=0 -> point0 at t
        // At t=1: point0=(1,1)
        assert_eq!(result[[1, 1, 0]], 1.0);
        assert_eq!(result[[1, 1, 1]], 1.0);

        // k=2: src=1, shift=-1 -> point1 at t-1
        // At t=1: effective_t=0, point1=(1,0)
        assert_eq!(result[[1, 2, 0]], 1.0);
        assert_eq!(result[[1, 2, 1]], 0.0);

        // k=3: src=1, shift=0 -> point1 at t
        // At t=1: point1=(2,1)
        assert_eq!(result[[1, 3, 0]], 2.0);
        assert_eq!(result[[1, 3, 1]], 1.0);
    }

    #[test]
    fn test_shift_value_basic() {
        let data = make_test_data();
        let inputs = make_inputs(&data);
        // A shift value alone reads no source and cannot be compiled.
        let load = OpNode::load("pose", vec![0, 0, 0], vec![0], single_shift_mapper(), 2, 4);
        let shift_val = OpNode::shift_value(vec![-1, -2, -3], IndexMapper::identity());
        let mag = OpNode::magnitude(load);
        let node = OpNode::binary_scalar(OpType::Div, mag, shift_val, IndexMapper::identity());
        let kernel = Kernel::new(node, 3, 1, vec!["pose".to_string()], vec![]).unwrap();
        let result = kernel.compute(&inputs, None).unwrap();

        // At t=0, point0=(0,0), magnitude=0, divided by shift values 1,2,3 = 0,0,0
        assert_eq!(result[[0, 0, 0]], 0.0);
        assert_eq!(result[[0, 1, 0]], 0.0);
        assert_eq!(result[[0, 2, 0]], 0.0);
    }

    #[test]
    fn test_shift_value_with_cross_mapper() {
        let data = make_test_data();
        let inputs = make_inputs(&data);
        let constant = OpNode::val(10.0);
        let mapper = IndexMapper::cross(IndexMapper::identity(), IndexMapper::identity(), 2);
        let shift_val = OpNode::shift_value(vec![-1, -5], mapper.clone());
        let node = OpNode::binary_scalar(OpType::Div, constant, shift_val, mapper);
        let kernel = Kernel::new(node, 2, 1, vec!["pose".to_string()], vec![]).unwrap();
        let result = kernel.compute(&inputs, None).unwrap();

        // k=0: shift=-1, abs=1 -> 10/1 = 10
        assert_relative_eq!(result[[0, 0, 0]], 10.0, epsilon = 1e-10);
        // k=1: shift=-5, abs=5 -> 10/5 = 2
        assert_relative_eq!(result[[0, 1, 0]], 2.0, epsilon = 1e-10);
    }

    #[test]
    fn test_binary_reduce_min() {
        let data = make_test_data();
        let inputs = make_inputs(&data);
        // Two scalar constants: min(7, 3) = 3
        let left = OpNode::val(7.0);
        let right = OpNode::val(3.0);
        let node = OpNode::binary_reduce(
            ReduceOp::Min { exclude_nan: true },
            left,
            right,
            IndexMapper::identity(),
        );
        let kernel = Kernel::new(node, 1, 1, vec!["pose".to_string()], vec![]).unwrap();
        let result = kernel.compute(&inputs, None).unwrap();

        assert_relative_eq!(result[[0, 0, 0]], 3.0, epsilon = 1e-10);
    }

    #[test]
    fn test_binary_reduce_max() {
        let data = make_test_data();
        let inputs = make_inputs(&data);
        // Two scalar constants: max(7, 3) = 7
        let left = OpNode::val(7.0);
        let right = OpNode::val(3.0);
        let node = OpNode::binary_reduce(
            ReduceOp::Max { exclude_nan: true },
            left,
            right,
            IndexMapper::identity(),
        );
        let kernel = Kernel::new(node, 1, 1, vec!["pose".to_string()], vec![]).unwrap();
        let result = kernel.compute(&inputs, None).unwrap();

        assert_relative_eq!(result[[0, 0, 0]], 7.0, epsilon = 1e-10);
    }

    #[test]
    fn test_binary_reduce_min_magnitudes() {
        let data = make_test_data();
        let inputs = make_inputs(&data);
        // Compute magnitudes of two points and take min
        // Point 1 at t=0: (1, 0), magnitude = 1
        // Point 3 at t=0: (3, 4), magnitude = 5
        // min(1, 5) = 1
        let p1 = OpNode::load("pose", vec![1], vec![0], single_shift_mapper(), 2, 4);
        let p3 = OpNode::load("pose", vec![3], vec![0], single_shift_mapper(), 2, 4);
        let mag1 = OpNode::magnitude(p1);
        let mag3 = OpNode::magnitude(p3);
        let node = OpNode::binary_reduce(
            ReduceOp::Min { exclude_nan: true },
            mag1,
            mag3,
            IndexMapper::identity(),
        );
        let kernel = Kernel::new(node, 1, 1, vec!["pose".to_string()], vec![]).unwrap();
        let result = kernel.compute(&inputs, None).unwrap();

        assert_relative_eq!(result[[0, 0, 0]], 1.0, epsilon = 1e-10);
    }

    #[test]
    fn test_binary_reduce_max_magnitudes() {
        let data = make_test_data();
        let inputs = make_inputs(&data);
        // Compute magnitudes of two points and take max
        // Point 1 at t=0: (1, 0), magnitude = 1
        // Point 3 at t=0: (3, 4), magnitude = 5
        // max(1, 5) = 5
        let p1 = OpNode::load("pose", vec![1], vec![0], single_shift_mapper(), 2, 4);
        let p3 = OpNode::load("pose", vec![3], vec![0], single_shift_mapper(), 2, 4);
        let mag1 = OpNode::magnitude(p1);
        let mag3 = OpNode::magnitude(p3);
        let node = OpNode::binary_reduce(
            ReduceOp::Max { exclude_nan: true },
            mag1,
            mag3,
            IndexMapper::identity(),
        );
        let kernel = Kernel::new(node, 1, 1, vec!["pose".to_string()], vec![]).unwrap();
        let result = kernel.compute(&inputs, None).unwrap();

        assert_relative_eq!(result[[0, 0, 0]], 5.0, epsilon = 1e-10);
    }

    #[test]
    fn test_binary_reduce_with_cross_mapper() {
        let data = make_test_data();
        let inputs = make_inputs(&data);
        // Two sets of magnitudes with cross product
        // Points 0,1 have magnitudes at t=0: 0, 1 (from positions (0,0) and (1,0))
        // Points 2,3 have magnitudes at t=0: 1, 5 (from positions (0,1) and (3,4))
        // Cross product min:
        // k=0: min(|p0|=0, |p2|=1) = 0
        // k=1: min(|p0|=0, |p3|=5) = 0
        // k=2: min(|p1|=1, |p2|=1) = 1
        // k=3: min(|p1|=1, |p3|=5) = 1
        let p01 = OpNode::load("pose", vec![0, 1], vec![0], single_shift_mapper(), 2, 4);
        let p23 = OpNode::load("pose", vec![2, 3], vec![0], single_shift_mapper(), 2, 4);
        let mag01 = OpNode::magnitude(p01);
        let mag23 = OpNode::magnitude(p23);
        let mapper = IndexMapper::cross(IndexMapper::identity(), IndexMapper::identity(), 2);
        let node = OpNode::binary_reduce(ReduceOp::Min { exclude_nan: true }, mag01, mag23, mapper);
        let kernel = Kernel::new(node, 4, 1, vec!["pose".to_string()], vec![]).unwrap();
        let result = kernel.compute(&inputs, None).unwrap();

        assert_relative_eq!(result[[0, 0, 0]], 0.0, epsilon = 1e-10); // min(0, 1)
        assert_relative_eq!(result[[0, 1, 0]], 0.0, epsilon = 1e-10); // min(0, 5)
        assert_relative_eq!(result[[0, 2, 0]], 1.0, epsilon = 1e-10); // min(1, 1)
        assert_relative_eq!(result[[0, 3, 0]], 1.0, epsilon = 1e-10); // min(1, 5)
    }

    // ========================================================================
    // Remap Tests
    // ========================================================================

    #[test]
    fn test_remap_gather_single() {
        let data = make_test_data();
        let inputs = make_inputs(&data);
        // Load 4 points, remap to select only feature 2
        // Point 2 at t=0: (0, 1), magnitude = 1
        let load = OpNode::load(
            "pose",
            vec![0, 1, 2, 3],
            vec![0],
            single_shift_mapper(),
            2,
            4,
        );
        let mag = OpNode::magnitude(load);
        let remapped = OpNode::remap(mag, IndexMapper::gather(vec![2]));

        let kernel = Kernel::new(remapped, 1, 1, vec!["pose".to_string()], vec![]).unwrap();
        let result = kernel.compute(&inputs, None).unwrap();

        // Point 2 at t=0 is (0, 1), magnitude = 1
        assert_relative_eq!(result[[0, 0, 0]], 1.0, epsilon = 1e-10);
    }

    #[test]
    fn test_remap_gather_multiple() {
        let data = make_test_data();
        let inputs = make_inputs(&data);
        // Load 4 points, remap to select features [3, 1]
        // Point 3 at t=0: (3, 4), magnitude = 5
        // Point 1 at t=0: (1, 0), magnitude = 1
        let load = OpNode::load(
            "pose",
            vec![0, 1, 2, 3],
            vec![0],
            single_shift_mapper(),
            2,
            4,
        );
        let mag = OpNode::magnitude(load);
        let remapped = OpNode::remap(mag, IndexMapper::gather(vec![3, 1]));

        let kernel = Kernel::new(remapped, 2, 1, vec!["pose".to_string()], vec![]).unwrap();
        let result = kernel.compute(&inputs, None).unwrap();

        // k=0 -> feature 3 -> point 3, magnitude = 5
        assert_relative_eq!(result[[0, 0, 0]], 5.0, epsilon = 1e-10);
        // k=1 -> feature 1 -> point 1, magnitude = 1
        assert_relative_eq!(result[[0, 1, 0]], 1.0, epsilon = 1e-10);
    }

    #[test]
    fn test_remap_identity() {
        let data = make_test_data();
        let inputs = make_inputs(&data);
        let load = OpNode::load("pose", vec![0, 1, 2], vec![0], single_shift_mapper(), 2, 4);
        let mag = OpNode::magnitude(load);
        let remapped = OpNode::remap(mag, IndexMapper::identity());

        let kernel = Kernel::new(remapped, 3, 1, vec!["pose".to_string()], vec![]).unwrap();
        let result = kernel.compute(&inputs, None).unwrap();

        // Same as without remap
        // Point 0: (0, 0), magnitude = 0
        // Point 1: (1, 0), magnitude = 1
        // Point 2: (0, 1), magnitude = 1
        assert_relative_eq!(result[[0, 0, 0]], 0.0, epsilon = 1e-10);
        assert_relative_eq!(result[[0, 1, 0]], 1.0, epsilon = 1e-10);
        assert_relative_eq!(result[[0, 2, 0]], 1.0, epsilon = 1e-10);
    }

    #[test]
    fn test_remap_nested_binary() {
        let data = make_test_data();
        let inputs = make_inputs(&data);
        // Two loads with different source indices, add them, then remap to select feature 1
        // Load1: points [0, 1, 2, 3] at t=0
        // Load2: points [1, 2, 3, 0] at t=0 (different order)
        let load1 = OpNode::load(
            "pose",
            vec![0, 1, 2, 3],
            vec![0],
            single_shift_mapper(),
            2,
            4,
        );
        let load2 = OpNode::load(
            "pose",
            vec![1, 2, 3, 0],
            vec![0],
            single_shift_mapper(),
            2,
            4,
        );
        let mag1 = OpNode::magnitude(load1);
        let mag2 = OpNode::magnitude(load2);
        let sum = OpNode::binary_scalar(OpType::Add, mag1, mag2, IndexMapper::identity());
        let remapped = OpNode::remap(sum, IndexMapper::gather(vec![1]));

        let kernel = Kernel::new(remapped, 1, 1, vec!["pose".to_string()], vec![]).unwrap();
        let result = kernel.compute(&inputs, None).unwrap();

        // Feature 1: mag(point1) + mag(point2) = 1 + 1 = 2
        assert_relative_eq!(result[[0, 0, 0]], 2.0, epsilon = 1e-10);
    }

    #[test]
    fn test_remap_select_from_cross() {
        let data = make_test_data();
        let inputs = make_inputs(&data);
        // Cross product: 2 x 2 = 4 features, then select specific ones
        // Points 0,1 magnitudes: 0, 1
        // Points 2,3 magnitudes: 1, 5
        // Cross min produces:
        //   k=0: min(0, 1) = 0
        //   k=1: min(0, 5) = 0
        //   k=2: min(1, 1) = 1
        //   k=3: min(1, 5) = 1
        // Remap to select [2, 0] -> [1, 0]
        let p01 = OpNode::load("pose", vec![0, 1], vec![0], single_shift_mapper(), 2, 4);
        let p23 = OpNode::load("pose", vec![2, 3], vec![0], single_shift_mapper(), 2, 4);
        let mag01 = OpNode::magnitude(p01);
        let mag23 = OpNode::magnitude(p23);
        let cross_mapper = IndexMapper::cross(IndexMapper::identity(), IndexMapper::identity(), 2);
        let cross_min = OpNode::binary_reduce(
            ReduceOp::Min { exclude_nan: true },
            mag01,
            mag23,
            cross_mapper,
        );
        let remapped = OpNode::remap(cross_min, IndexMapper::gather(vec![2, 0]));

        let kernel = Kernel::new(remapped, 2, 1, vec!["pose".to_string()], vec![]).unwrap();
        let result = kernel.compute(&inputs, None).unwrap();

        // k=0 -> inner k=2 -> min(1, 1) = 1
        assert_relative_eq!(result[[0, 0, 0]], 1.0, epsilon = 1e-10);
        // k=1 -> inner k=0 -> min(0, 1) = 0
        assert_relative_eq!(result[[0, 1, 0]], 0.0, epsilon = 1e-10);
    }

    #[test]
    fn test_remap_is_scalar_output() {
        let load = OpNode::load("pose", vec![0, 1, 2], vec![0], single_shift_mapper(), 2, 4);
        let mag = OpNode::magnitude(load);
        let remapped = OpNode::remap(mag, IndexMapper::gather(vec![1]));
        assert!(remapped.is_scalar_output());

        let load_vec = OpNode::load("pose", vec![0, 1, 2], vec![0], single_shift_mapper(), 2, 4);
        let remapped_vec = OpNode::remap(load_vec, IndexMapper::gather(vec![1]));
        assert!(!remapped_vec.is_scalar_output());
    }

    #[test]
    fn test_cache_load_is_scalar_output() {
        let scalar_cache = OpNode::cache_load(
            0,
            vec![0, 1, 2],
            vec![],
            Reach::ROW,
            IndexMapper::identity(),
            1,
        );
        assert!(scalar_cache.is_scalar_output());

        let vector_cache = OpNode::cache_load(
            0,
            vec![0, 1, 2],
            vec![],
            Reach::ROW,
            IndexMapper::identity(),
            2,
        );
        assert!(!vector_cache.is_scalar_output());
    }

    #[test]
    fn test_cache_load_constructor() {
        let node = OpNode::cache_load(
            2,
            vec![0, 1, 3],
            vec![],
            Reach::ROW,
            IndexMapper::identity(),
            1,
        );
        match &node {
            OpNode::CacheLoad {
                cache_idx,
                source_indices,
                dimensionality,
                ..
            } => {
                assert_eq!(*cache_idx, 2);
                assert_eq!(source_indices, &[0, 1, 3]);
                assert_eq!(*dimensionality, 1);
            }
            _ => panic!("Expected CacheLoad variant"),
        }
    }
}
