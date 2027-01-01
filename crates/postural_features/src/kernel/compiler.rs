//! Lowers a graph of `LogicalNode`s to a tree of `OpNode`s.

use crate::logical::time_span::{Span, feature_spans};
use crate::logical::{CacheReferencer, LogicalNode, ReduceOp};
use crate::physical::{CacheSlot, IndexMapper, OpNode, ShiftArityMismatch};
use crate::primitives::{BroadcastMode, FillMode, OpType, Reach, broadcast_expand};

/// Compilation errors.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum CompileError {
    EmptySelection,
    /// `divide_dt` of an expression without a shift.
    NoShiftInAncestry,
    /// `divide_dt` over a time span of zero.
    ZeroTimeDelta,
    /// `divide_dt` over a reduction whose inputs cover different time spans.
    MixedTimeDelta,
    Jit(String),
    /// `flatten` of a scalar expression.
    InvalidFlatten {
        dimensionality: usize,
    },
    /// A reference to a cache that the expression does not define.
    CacheNotFound(String),
    /// Two caches of one name.
    DuplicateCacheName(String),
    /// A cache that refers to itself, directly or through other caches.
    CircularCacheDependency {
        cycle: Vec<String>,
    },
    /// A reference with another number of features than the cache.
    CacheCardinalityMismatch {
        name: String,
        /// The `cached_*` function of the reference.
        referencer: CacheReferencer,
        /// Cardinality of the cache.
        expected: usize,
        /// Cardinality of the reference.
        found: usize,
    },
    /// A reference with another dimensionality than the cache.
    CacheDimensionalityMismatch {
        name: String,
        /// The `cached_*` function of the reference, which gives the expected
        /// [`CacheReferencer::dimensionality`].
        referencer: CacheReferencer,
        /// Dimensionality of the cache.
        found: usize,
    },
    /// A load reads a feature that it does not have, found while a shift is
    /// stacked on it. [`crate::physical::BytecodeError::UnresolvableShift`] is the
    /// same error for any other load. No expression leads to it.
    UnresolvableShift(ShiftArityMismatch),
}

impl From<super::jit::JitError> for CompileError {
    fn from(e: super::jit::JitError) -> Self {
        CompileError::Jit(e.to_string())
    }
}

impl std::fmt::Display for CompileError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CompileError::EmptySelection => write!(f, "Empty selection is not allowed"),
            CompileError::NoShiftInAncestry => {
                write!(f, "No shift found in ancestry for divide_dt operation")
            }
            CompileError::ZeroTimeDelta => {
                write!(
                    f,
                    "divide_dt() cannot divide by a time of zero: the samples of a feature \
                     are all at the same timestamp. Shift by at least one timestamp, for \
                     example with .shift([-1], cross=False)"
                )
            }
            CompileError::MixedTimeDelta => {
                write!(
                    f,
                    "divide_dt() needs one time to divide by, but the features of the \
                     reduction before it (min, max, mean or sum) cover different times, \
                     alone or together with a later shift or operand. Call divide_dt() \
                     before the reduction. If min(), max() or mean() combines a shifted \
                     scalar with an unshifted one, write shifted.min(unshifted, cross=False)"
                )
            }
            CompileError::Jit(msg) => f.write_str(msg),
            CompileError::InvalidFlatten { dimensionality } => {
                write!(
                    f,
                    "Cannot flatten expression with dimensionality {dimensionality}: expected 2"
                )
            }
            CompileError::CacheNotFound(name) => {
                write!(
                    f,
                    "Cache '{name}' referenced but not defined. \
                     Add .cache(\"{name}\") to an expression in this compilation."
                )
            }
            CompileError::DuplicateCacheName(name) => {
                write!(
                    f,
                    "Duplicate cache name '{name}': cache names must be unique \
                     within a compiled expression."
                )
            }
            CompileError::CircularCacheDependency { cycle } => {
                let names: Vec<String> = cycle.iter().map(|name| format!("'{name}'")).collect();
                write!(
                    f,
                    "The caches depend on each other in a circle: {}. A cached expression \
                     cannot read itself, neither directly nor through another cache.",
                    names.join(" -> ")
                )
            }
            CompileError::CacheCardinalityMismatch {
                name,
                referencer,
                expected,
                found,
            } => {
                write!(
                    f,
                    "Cache '{name}' has cardinality {expected} (from .cache()), \
                     but {referencer}(\"{name}\", {found}) specifies cardinality {found}."
                )
            }
            CompileError::CacheDimensionalityMismatch {
                name,
                referencer,
                found,
            } => {
                let expected = referencer.dimensionality();
                write!(
                    f,
                    "Cache '{name}' has dimensionality {found} \
                     but {referencer} expects dimensionality {expected}."
                )
            }
            CompileError::UnresolvableShift(mismatch) => write!(f, "{mismatch}"),
        }
    }
}

impl std::error::Error for CompileError {}

/// A lowered node.
#[derive(Clone, Debug)]
pub struct CompiledNode {
    pub op_node: OpNode,
    /// Number of output features.
    pub cardinality: usize,
    /// 1 for a scalar, 2 for a point or a vector.
    pub dimensionality: usize,
}

use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::sync::Arc;

/// What the reads of a cache need to know about it.
#[derive(Clone, Debug)]
pub struct CacheInfo {
    /// Position in the order the caches are computed in, and index of the buffer.
    pub idx: usize,
    /// Number of features of the cached expression.
    pub cardinality: usize,
    /// 1 for a scalar, 2 for a point or a vector.
    pub dimensionality: usize,
    /// The offsets the expression reads, relative to the row it is computed for.
    pub reach: Reach,
    /// Where in the buffer each offset is that the cache is read at. A cache under
    /// no shift has one entry, at offset zero.
    ///
    /// Empty for a static cache, which is computed once: a static source has no
    /// time axis, and every offset reads that one entry.
    pub slot_map: Vec<CacheSlot>,
}

/// The sources and caches of the graph being lowered.
#[derive(Clone, Debug, Default)]
pub struct CompileContext {
    /// Cardinality of each temporal source.
    pub source_cardinalities: HashMap<String, usize>,
    /// Cardinality of each static source.
    pub static_source_cardinalities: HashMap<String, usize>,
    /// The caches lowered so far, filled by `compile_with_caches`.
    pub cache_infos: HashMap<String, CacheInfo>,
    /// The expression of each cache, filled by `compile_with_caches`.
    ///
    /// It gives the offsets that a mask above a read of the cache must cover, and
    /// an edge fill lowers it in place of the read.
    pub cache_bodies: HashMap<String, Arc<LogicalNode>>,
}

impl CompileContext {
    pub fn new() -> Self {
        Self::default()
    }

    /// The context of a graph, with its sources.
    pub fn from_ast(node: &LogicalNode) -> Self {
        let mut ctx = Self::new();
        ctx.collect_sources(node);
        ctx
    }

    fn collect_sources(&mut self, node: &LogicalNode) {
        match node {
            LogicalNode::InputSource {
                name, cardinality, ..
            } => {
                self.source_cardinalities.insert(name.clone(), *cardinality);
            }
            LogicalNode::StaticInputSource {
                name, cardinality, ..
            } => {
                self.static_source_cardinalities
                    .insert(name.clone(), *cardinality);
            }
            _ => {
                for child in node.children().iter() {
                    self.collect_sources(child);
                }
            }
        }
    }

    /// Names of the temporal sources, sorted.
    pub fn required_sources(&self) -> Vec<String> {
        let mut names: Vec<String> = self.source_cardinalities.keys().cloned().collect();
        names.sort();
        names
    }

    /// Names of the static sources, sorted.
    pub fn required_static_sources(&self) -> Vec<String> {
        let mut names: Vec<String> = self.static_source_cardinalities.keys().cloned().collect();
        names.sort();
        names
    }
}

/// The offsets `node` reads, relative to the row it computes.
///
/// The walk stops at a `FinalizeShift`, which has resolved the boundary rows below
/// it. It continues through a cache read into the expression of the cache.
fn reach_of(node: &LogicalNode, ctx: &CompileContext) -> Reach {
    let mut memo: HashMap<*const LogicalNode, Reach> = HashMap::new();
    reach_walk(node, ctx, &mut memo).spanning_the_row()
}

fn reach_walk(
    node: &LogicalNode,
    ctx: &CompileContext,
    memo: &mut HashMap<*const LogicalNode, Reach>,
) -> Reach {
    let key = node as *const LogicalNode;
    if let Some(known) = memo.get(&key) {
        return *known;
    }
    let reach = match node {
        LogicalNode::FinalizeShift { .. } => Reach::ROW,
        // It lowers to constants and reads no source.
        LogicalNode::TimeDelta { .. } => Reach::ROW,
        LogicalNode::Shift { parent, shifts, .. } => {
            reach_walk(parent, ctx, memo).shifted_by(shifts)
        }
        LogicalNode::CacheLoad { name, .. } => match ctx.cache_bodies.get(name) {
            Some(body) => reach_walk(body, ctx, memo),
            None => Reach::ROW,
        },
        _ => node.children().iter().fold(Reach::ROW, |reach, child| {
            reach.union(reach_walk(child, ctx, memo))
        }),
    };
    memo.insert(key, reach);
    reach
}

/// Lower a graph.
///
/// A `FinalizeShift` resolves the rows a shift cannot compute. Where the graph
/// still has open shifts, its root gets NaN in those rows.
pub fn compile(node: &LogicalNode, ctx: &CompileContext) -> Result<CompiledNode, CompileError> {
    let mut compiled = compile_node(node, ctx, false)?;
    if !reach_of(node, ctx).covers_every_row() {
        compiled.op_node = OpNode::row_mask(compiled.op_node, None);
    }
    Ok(compiled)
}

/// Lower a node.
///
/// `moved_rows` is true below an edge fill, which computes its subtree at another
/// row. A cache buffer contains the timestamp being computed, and such a subtree
/// gets the expression of the cache in its place.
fn compile_node(
    node: &LogicalNode,
    ctx: &CompileContext,
    moved_rows: bool,
) -> Result<CompiledNode, CompileError> {
    let compile = |node: &LogicalNode, ctx: &CompileContext| compile_node(node, ctx, moved_rows);
    match node {
        LogicalNode::InputSource {
            name,
            cardinality,
            dimensionality,
            ..
        } => {
            let indices: Vec<usize> = (0..*cardinality).collect();
            let mapper =
                IndexMapper::cross(IndexMapper::identity(), IndexMapper::broadcast_zero(), 1);
            Ok(CompiledNode {
                op_node: OpNode::load(
                    name.clone(),
                    indices,
                    vec![0],
                    mapper,
                    *dimensionality,
                    *cardinality,
                ),
                cardinality: *cardinality,
                dimensionality: *dimensionality,
            })
        }

        LogicalNode::StaticInputSource {
            name,
            cardinality,
            dimensionality,
            ..
        } => {
            let indices: Vec<usize> = (0..*cardinality).collect();
            let mapper = IndexMapper::identity();
            Ok(CompiledNode {
                op_node: OpNode::load_static(
                    name.clone(),
                    indices,
                    mapper,
                    *dimensionality,
                    *cardinality,
                ),
                cardinality: *cardinality,
                dimensionality: *dimensionality,
            })
        }

        LogicalNode::Constant(v) => Ok(CompiledNode {
            op_node: OpNode::val(*v),
            cardinality: 1,
            dimensionality: 1,
        }),

        LogicalNode::Select { parent, indices } => {
            if indices.is_empty() {
                return Err(CompileError::EmptySelection);
            }

            let parent_compiled = compile(parent, ctx)?;

            match &parent_compiled.op_node {
                OpNode::CacheLoad {
                    cache_idx,
                    source_indices,
                    slot_map,
                    body_reach,
                    mapper,
                    dimensionality,
                } => {
                    let selected: Vec<usize> = indices.iter().map(|&i| source_indices[i]).collect();
                    Ok(CompiledNode {
                        op_node: OpNode::cache_load(
                            *cache_idx,
                            selected,
                            slot_map.clone(),
                            *body_reach,
                            mapper.clone(),
                            *dimensionality,
                        ),
                        cardinality: indices.len(),
                        dimensionality: parent_compiled.dimensionality,
                    })
                }
                // The selection becomes part of the load where the load has one feature per
                // source index. A load of several offsets has more, and gets a `Remap`.
                OpNode::Load { .. } | OpNode::LoadStatic { .. }
                    if parent_compiled.cardinality
                        == get_source_indices(&parent_compiled.op_node).len() =>
                {
                    let source_indices = resolve_indices(&parent_compiled.op_node, indices);
                    let mapper = get_mapper(&parent_compiled.op_node);

                    let dimensionality = get_dimensionality(&parent_compiled.op_node);
                    let declared = get_declared_cardinality(&parent_compiled.op_node);
                    let op_node = if is_static_source(&parent_compiled.op_node) {
                        OpNode::load_static(
                            get_source_name(&parent_compiled.op_node),
                            source_indices,
                            mapper,
                            dimensionality,
                            declared,
                        )
                    } else {
                        let shifts =
                            select_shifts(get_shifts(&parent_compiled.op_node), &mapper, indices);
                        OpNode::load(
                            get_source_name(&parent_compiled.op_node),
                            source_indices,
                            shifts,
                            mapper,
                            dimensionality,
                            declared,
                        )
                    };

                    Ok(CompiledNode {
                        op_node,
                        cardinality: indices.len(),
                        dimensionality: parent_compiled.dimensionality,
                    })
                }

                _ => Ok(CompiledNode {
                    op_node: OpNode::remap(
                        parent_compiled.op_node,
                        IndexMapper::gather(indices.clone()),
                    ),
                    cardinality: indices.len(),
                    dimensionality: parent_compiled.dimensionality,
                }),
            }
        }

        LogicalNode::Shift {
            parent,
            shifts,
            mode,
            cardinality,
        } => {
            let parent_compiled = compile(parent, ctx)?;
            // Over a single feature, an element-wise shift is the same as a
            // product: every output feature reads that feature.
            let element_wise = matches!(mode, BroadcastMode::ElementWise)
                && parent_compiled.cardinality == shifts.len();

            // A load takes the offsets into its tables. Any other parent gets a
            // `ShiftAxis`.
            if !matches!(
                parent_compiled.op_node,
                OpNode::Load { .. } | OpNode::LoadStatic { .. }
            ) {
                return Ok(CompiledNode {
                    op_node: OpNode::shift_axis(
                        parent_compiled.op_node,
                        shifts.len(),
                        shifts.clone(),
                        element_wise,
                    ),
                    cardinality: *cardinality,
                    dimensionality: parent_compiled.dimensionality,
                });
            }

            let num_shifts = shifts.len();

            let source_name = get_source_name(&parent_compiled.op_node);
            let declared = get_declared_cardinality(&parent_compiled.op_node);
            let source_indices = get_source_indices(&parent_compiled.op_node).to_vec();
            let base_shifts = get_shifts(&parent_compiled.op_node).to_vec();
            let parent_mapper = get_mapper(&parent_compiled.op_node);

            // A shift that is not stacked on another one.
            if is_unshifted_load(&parent_mapper, &base_shifts) {
                let mapper = if num_shifts == 1 {
                    // k -> (k, 0)
                    IndexMapper::cross(IndexMapper::identity(), IndexMapper::broadcast_zero(), 1)
                } else if element_wise {
                    IndexMapper::identity()
                } else {
                    IndexMapper::cross(IndexMapper::identity(), IndexMapper::identity(), num_shifts)
                };
                return Ok(CompiledNode {
                    op_node: OpNode::load(
                        source_name,
                        source_indices,
                        shifts.clone(),
                        mapper,
                        parent_compiled.dimensionality,
                        declared,
                    ),
                    cardinality: *cardinality,
                    dimensionality: parent_compiled.dimensionality,
                });
            }

            // A stacked shift. The parent becomes one (source index, offset) pair
            // per feature, and each pair is combined with the new offsets. No
            // mapper expresses this for an element-wise parent: its feature k reads
            // `source_indices[k]` at `shifts[k]`, and under a product with n
            // offsets both indices would have to be k / n.
            let parent_rows = parent_load_rows(
                &parent_mapper,
                &source_indices,
                &base_shifts,
                parent_compiled.cardinality,
                source_name,
            )?;

            // `broadcast_expand` also orders the feature names.
            let composed: Vec<(usize, i32)> = broadcast_expand(
                &parent_rows,
                shifts,
                *mode,
                *cardinality,
                |(index, base), offset| (*index, base + offset),
            );
            let (composed_indices, composed_shifts): (Vec<usize>, Vec<i32>) =
                composed.into_iter().unzip();

            Ok(CompiledNode {
                op_node: OpNode::load(
                    source_name,
                    composed_indices,
                    composed_shifts,
                    IndexMapper::identity(),
                    parent_compiled.dimensionality,
                    declared,
                ),
                cardinality: *cardinality,
                dimensionality: parent_compiled.dimensionality,
            })
        }

        LogicalNode::TimeDelta { parent } => {
            let op_node = compile_time_delta(parent, ctx)?;
            let parent_compiled = compile(parent, ctx)?;

            Ok(CompiledNode {
                op_node,
                cardinality: parent_compiled.cardinality,
                dimensionality: 1,
            })
        }

        LogicalNode::FinalizeShift { parent, fill } => {
            let edge = matches!(fill, FillMode::Edge);
            let compiled = compile_node(parent, ctx, moved_rows || edge)?;
            Ok(CompiledNode {
                op_node: OpNode::row_mask(compiled.op_node, Some(*fill)),
                cardinality: compiled.cardinality,
                dimensionality: compiled.dimensionality,
            })
        }

        LogicalNode::Displacement {
            from,
            to,
            mode,
            cardinality,
        } => {
            let from_compiled = compile(from, ctx)?;
            let to_compiled = compile(to, ctx)?;

            let mapper = make_mapper(from_compiled.cardinality, to_compiled.cardinality, *mode);

            Ok(CompiledNode {
                op_node: OpNode::displacement(from_compiled.op_node, to_compiled.op_node, mapper),
                cardinality: *cardinality,
                dimensionality: 2,
            })
        }

        LogicalNode::Magnitude(parent) => {
            let parent_compiled = compile(parent, ctx)?;

            Ok(CompiledNode {
                op_node: OpNode::magnitude(parent_compiled.op_node),
                cardinality: parent_compiled.cardinality,
                dimensionality: 1,
            })
        }

        LogicalNode::Angle {
            from,
            to,
            mode,
            cardinality,
        } => {
            let from_compiled = compile(from, ctx)?;
            let to_compiled = compile(to, ctx)?;

            let mapper = make_mapper(from_compiled.cardinality, to_compiled.cardinality, *mode);

            Ok(CompiledNode {
                op_node: OpNode::angle(from_compiled.op_node, to_compiled.op_node, mapper),
                cardinality: *cardinality,
                dimensionality: 1,
            })
        }

        LogicalNode::Alignment {
            left,
            right,
            mode,
            cardinality,
        } => {
            let left_compiled = compile(left, ctx)?;
            let right_compiled = compile(right, ctx)?;

            let mapper = make_mapper(left_compiled.cardinality, right_compiled.cardinality, *mode);

            Ok(CompiledNode {
                op_node: OpNode::alignment(left_compiled.op_node, right_compiled.op_node, mapper),
                cardinality: *cardinality,
                dimensionality: 1,
            })
        }

        LogicalNode::Project {
            target,
            onto,
            mode,
            cardinality,
        } => {
            let target_compiled = compile(target, ctx)?;
            let onto_compiled = compile(onto, ctx)?;

            let mapper = make_mapper(
                target_compiled.cardinality,
                onto_compiled.cardinality,
                *mode,
            );

            Ok(CompiledNode {
                op_node: OpNode::project(target_compiled.op_node, onto_compiled.op_node, mapper),
                cardinality: *cardinality,
                dimensionality: 2,
            })
        }

        LogicalNode::ProjectScalar {
            target,
            onto,
            mode,
            cardinality,
        } => {
            let target_compiled = compile(target, ctx)?;
            let onto_compiled = compile(onto, ctx)?;

            let mapper = make_mapper(
                target_compiled.cardinality,
                onto_compiled.cardinality,
                *mode,
            );

            Ok(CompiledNode {
                op_node: OpNode::project_scalar(
                    target_compiled.op_node,
                    onto_compiled.op_node,
                    mapper,
                ),
                cardinality: *cardinality,
                dimensionality: 1,
            })
        }

        LogicalNode::ProjectComponents {
            target,
            onto,
            mode,
            cardinality,
        } => {
            let target_compiled = compile(target, ctx)?;
            let onto_compiled = compile(onto, ctx)?;

            let mapper = make_mapper(
                target_compiled.cardinality,
                onto_compiled.cardinality,
                *mode,
            );

            Ok(CompiledNode {
                op_node: OpNode::project_components(
                    target_compiled.op_node,
                    onto_compiled.op_node,
                    mapper,
                ),
                cardinality: *cardinality,
                dimensionality: 2,
            })
        }

        LogicalNode::Reject {
            target,
            onto,
            mode,
            cardinality,
        } => {
            let target_compiled = compile(target, ctx)?;
            let onto_compiled = compile(onto, ctx)?;

            let mapper = make_mapper(
                target_compiled.cardinality,
                onto_compiled.cardinality,
                *mode,
            );

            Ok(CompiledNode {
                op_node: OpNode::reject(target_compiled.op_node, onto_compiled.op_node, mapper),
                cardinality: *cardinality,
                dimensionality: 2,
            })
        }

        LogicalNode::BinaryOp {
            op,
            left,
            right,
            mode,
            cardinality,
        } => {
            let left_compiled = compile(left, ctx)?;
            let right_compiled = compile(right, ctx)?;

            let mapper = make_mapper(left_compiled.cardinality, right_compiled.cardinality, *mode);

            let op_node = if left_compiled.dimensionality == 2 && right_compiled.dimensionality == 2
            {
                OpNode::binary_vec(*op, left_compiled.op_node, right_compiled.op_node, mapper)
            } else if left_compiled.dimensionality == 2 && right_compiled.dimensionality == 1 {
                OpNode::scale_vec(*op, left_compiled.op_node, right_compiled.op_node, mapper)
            } else if left_compiled.dimensionality == 1 && right_compiled.dimensionality == 1 {
                OpNode::binary_scalar(*op, left_compiled.op_node, right_compiled.op_node, mapper)
            } else {
                // The builders have no scalar operation on a vector.
                OpNode::binary_scalar(*op, left_compiled.op_node, right_compiled.op_node, mapper)
            };

            let dimensionality = if left_compiled.dimensionality == 2 {
                2
            } else {
                right_compiled.dimensionality
            };

            Ok(CompiledNode {
                op_node,
                cardinality: *cardinality,
                dimensionality,
            })
        }

        LogicalNode::BinaryReduce {
            op,
            left,
            right,
            mode,
            cardinality,
        } => {
            let left_compiled = compile(left, ctx)?;
            let right_compiled = compile(right, ctx)?;

            let mapper = make_mapper(left_compiled.cardinality, right_compiled.cardinality, *mode);

            let op_node = match op {
                ReduceOp::Mean => {
                    // (left + right) / 2
                    let sum = OpNode::binary_scalar(
                        OpType::Add,
                        left_compiled.op_node,
                        right_compiled.op_node,
                        mapper,
                    );
                    let divisor = OpNode::val(2.0);
                    OpNode::binary_scalar(OpType::Div, sum, divisor, IndexMapper::identity())
                }
                _ => OpNode::binary_reduce(
                    *op,
                    left_compiled.op_node,
                    right_compiled.op_node,
                    mapper,
                ),
            };

            Ok(CompiledNode {
                op_node,
                cardinality: *cardinality,
                dimensionality: 1,
            })
        }

        LogicalNode::Reduce { parent, op } => {
            let parent_compiled = compile(parent, ctx)?;
            let n = parent_compiled.cardinality;

            if n == 1 {
                return Ok(parent_compiled);
            }

            let indices: Vec<usize> = (0..n).collect();

            let tree = match op {
                ReduceOp::Mean => {
                    let sum_tree =
                        build_reduction_tree(&parent_compiled.op_node, &indices, ReduceOp::Sum);
                    let divisor = OpNode::val(n as f64);
                    OpNode::binary_scalar(OpType::Div, sum_tree, divisor, IndexMapper::identity())
                }
                _ => build_reduction_tree(&parent_compiled.op_node, &indices, *op),
            };

            Ok(CompiledNode {
                op_node: tree,
                cardinality: 1,
                dimensionality: 1,
            })
        }

        LogicalNode::Concatenate {
            left,
            right,
            cardinality,
        } => {
            let left_compiled = compile(left, ctx)?;
            let right_compiled = compile(right, ctx)?;

            Ok(CompiledNode {
                op_node: OpNode::concatenate(
                    left_compiled.op_node,
                    right_compiled.op_node,
                    left_compiled.cardinality,
                ),
                cardinality: *cardinality,
                dimensionality: 1,
            })
        }

        LogicalNode::Flatten {
            parent,
            cardinality,
            ..
        } => {
            let parent_compiled = compile(parent, ctx)?;

            if parent_compiled.dimensionality != 2 {
                return Err(CompileError::InvalidFlatten {
                    dimensionality: parent_compiled.dimensionality,
                });
            }

            Ok(CompiledNode {
                op_node: OpNode::flatten(parent_compiled.op_node, parent_compiled.cardinality),
                cardinality: *cardinality,
                dimensionality: 1,
            })
        }

        LogicalNode::WrapAngle(parent) => {
            let parent_compiled = compile(parent, ctx)?;

            Ok(CompiledNode {
                op_node: OpNode::wrap_angle(parent_compiled.op_node),
                cardinality: parent_compiled.cardinality,
                dimensionality: 1,
            })
        }

        LogicalNode::FillNonFinite { parent, value } => {
            let parent_compiled = compile(parent, ctx)?;

            Ok(CompiledNode {
                op_node: OpNode::fill_non_finite(parent_compiled.op_node, *value),
                cardinality: parent_compiled.cardinality,
                dimensionality: parent_compiled.dimensionality,
            })
        }

        LogicalNode::Absolute {
            parent,
            indices,
            dim,
        } => {
            let parent_compiled = compile(parent, ctx)?;

            let indices_to_mask = |idx: &Option<Vec<usize>>, size: usize| -> Option<Vec<bool>> {
                idx.as_ref().map(|v| {
                    let mut mask = vec![false; size];
                    for &i in v {
                        mask[i] = true;
                    }
                    mask
                })
            };

            match (dim, parent_compiled.dimensionality) {
                (0, 1) => {
                    // dim 0: the features to take the absolute value of.
                    let mask = indices_to_mask(indices, parent_compiled.cardinality);
                    Ok(CompiledNode {
                        op_node: OpNode::absolute(parent_compiled.op_node, mask),
                        cardinality: parent_compiled.cardinality,
                        dimensionality: 1,
                    })
                }
                (0, 2) => {
                    let mask = indices_to_mask(indices, parent_compiled.cardinality);
                    Ok(CompiledNode {
                        op_node: OpNode::vector_abs(parent_compiled.op_node, mask, true, true),
                        cardinality: parent_compiled.cardinality,
                        dimensionality: 2,
                    })
                }
                (1, 2) => {
                    // dim 1: the components, for all features.
                    let (abs_x, abs_y) = match indices {
                        None => (true, true),
                        Some(idx) => (idx.contains(&0), idx.contains(&1)),
                    };
                    Ok(CompiledNode {
                        op_node: OpNode::vector_abs(parent_compiled.op_node, None, abs_x, abs_y),
                        cardinality: parent_compiled.cardinality,
                        dimensionality: 2,
                    })
                }
                // The builders and the config refuse any other `dim`.
                _ => unreachable!(
                    "invalid (dim={}, dimensionality={}) should be rejected by builder",
                    dim, parent_compiled.dimensionality
                ),
            }
        }

        LogicalNode::Cache { parent, name } => {
            if moved_rows {
                return compile(parent, ctx);
            }
            let info = ctx
                .cache_infos
                .get(name)
                .ok_or_else(|| CompileError::CacheNotFound(name.clone()))?;
            let source_indices: Vec<usize> = (0..info.cardinality).collect();
            Ok(CompiledNode {
                op_node: OpNode::cache_load(
                    info.idx,
                    source_indices,
                    info.slot_map.clone(),
                    info.reach,
                    IndexMapper::identity(),
                    info.dimensionality,
                ),
                cardinality: info.cardinality,
                dimensionality: info.dimensionality,
            })
        }

        LogicalNode::Named { parent, .. } => compile(parent, ctx),

        LogicalNode::CacheLoad {
            name,
            cardinality,
            referencer,
            ..
        } => {
            let read = if moved_rows {
                let body = ctx
                    .cache_bodies
                    .get(name)
                    .ok_or_else(|| CompileError::CacheNotFound(name.clone()))?;
                compile(body, ctx)?
            } else {
                let info = ctx
                    .cache_infos
                    .get(name)
                    .ok_or_else(|| CompileError::CacheNotFound(name.clone()))?;
                let source_indices: Vec<usize> = (0..info.cardinality).collect();
                CompiledNode {
                    op_node: OpNode::cache_load(
                        info.idx,
                        source_indices,
                        info.slot_map.clone(),
                        info.reach,
                        IndexMapper::identity(),
                        info.dimensionality,
                    ),
                    cardinality: *cardinality,
                    dimensionality: info.dimensionality,
                }
            };
            if referencer.dimensionality() != read.dimensionality {
                return Err(CompileError::CacheDimensionalityMismatch {
                    name: name.clone(),
                    referencer: *referencer,
                    found: read.dimensionality,
                });
            }
            Ok(read)
        }
    }
}

/// A balanced binary tree over the features of `parent`.
///
/// For N=5: min(min(k0,k1), min(k2, min(k3,k4)))
///
/// Each leaf holds a clone of `parent`.
fn build_reduction_tree(parent: &OpNode, indices: &[usize], op: ReduceOp) -> OpNode {
    match indices.len() {
        0 => unreachable!("build_reduction_tree called with empty indices"),

        1 => OpNode::remap(parent.clone(), IndexMapper::gather(vec![indices[0]])),

        n => {
            let mid = n / 2;
            let left = build_reduction_tree(parent, &indices[..mid], op);
            let right = build_reduction_tree(parent, &indices[mid..], op);

            match op {
                ReduceOp::Min { .. } | ReduceOp::Max { .. } => {
                    OpNode::binary_reduce(op, left, right, IndexMapper::identity())
                }
                ReduceOp::Sum => {
                    OpNode::binary_scalar(OpType::Add, left, right, IndexMapper::identity())
                }
                ReduceOp::Mean => {
                    // The caller divides the sum.
                    OpNode::binary_scalar(OpType::Add, left, right, IndexMapper::identity())
                }
            }
        }
    }
}

/// The features of both operands that each output feature reads.
fn make_mapper(left_card: usize, right_card: usize, mode: BroadcastMode) -> IndexMapper {
    match mode {
        BroadcastMode::ElementWise => {
            if left_card == right_card {
                IndexMapper::identity()
            } else if right_card == 1 {
                IndexMapper::cross(IndexMapper::identity(), IndexMapper::broadcast_zero(), 1)
            } else if left_card == 1 {
                IndexMapper::cross(
                    IndexMapper::broadcast_zero(),
                    IndexMapper::identity(),
                    right_card,
                )
            } else {
                // `LogicalNode` refuses these cardinalities.
                IndexMapper::identity()
            }
        }
        BroadcastMode::Cross => {
            IndexMapper::cross(IndexMapper::identity(), IndexMapper::identity(), right_card)
        }
    }
}

/// The source indices behind the features `indices` of a load.
fn resolve_indices(op_node: &OpNode, indices: &[usize]) -> Vec<usize> {
    match op_node {
        OpNode::Load { source_indices, .. } => indices.iter().map(|&i| source_indices[i]).collect(),
        OpNode::LoadStatic { source_indices, .. } => {
            indices.iter().map(|&i| source_indices[i]).collect()
        }
        _ => indices.to_vec(),
    }
}

fn get_shifts(op_node: &OpNode) -> &[i32] {
    match op_node {
        OpNode::Load { shifts, .. } => shifts,
        _ => &[],
    }
}

/// Name of the source of a load, empty for any other node.
fn get_source_name(op_node: &OpNode) -> &str {
    match op_node {
        OpNode::Load { source_name, .. } => source_name,
        OpNode::LoadStatic { source_name, .. } => source_name,
        _ => "",
    }
}

/// Source indices of a load, empty for any other node.
fn get_source_indices(op_node: &OpNode) -> &[usize] {
    match op_node {
        OpNode::Load { source_indices, .. } => source_indices,
        OpNode::LoadStatic { source_indices, .. } => source_indices,
        _ => &[],
    }
}

/// Values per point that a load reads, 2 for any other node.
fn get_dimensionality(op_node: &OpNode) -> usize {
    match op_node {
        OpNode::Load { dimensionality, .. } => *dimensionality,
        OpNode::LoadStatic { dimensionality, .. } => *dimensionality,
        _ => 2,
    }
}

/// Number of points the source of a load is declared with, 0 for any other node.
fn get_declared_cardinality(op_node: &OpNode) -> usize {
    match op_node {
        OpNode::Load {
            declared_cardinality,
            ..
        } => *declared_cardinality,
        OpNode::LoadStatic {
            declared_cardinality,
            ..
        } => *declared_cardinality,
        _ => 0,
    }
}

/// Whether a load has no shift yet: a single offset of zero for all features, or
/// no offsets at all (`LoadStatic`).
///
/// A first shift keeps its offsets as a table with a mapper. A stacked shift is
/// expanded in place.
fn is_unshifted_load(mapper: &IndexMapper, shifts: &[i32]) -> bool {
    match shifts {
        [] => true,
        [0] => matches!(
            mapper,
            IndexMapper::Cross {
                right,
                right_cardinality: 1,
                ..
            } if matches!(**right, IndexMapper::BroadcastZero)
        ),
        _ => false,
    }
}

/// The offsets of a load that keeps the features `indices`.
///
/// Under `IndexMapper::Identity`, feature k reads `source_indices[k]` at
/// `shifts[k]`, and both tables are narrowed. Any other mapper computes the offset
/// from k.
///
/// `LogicalNode::select` has checked the indices.
fn select_shifts(shifts: &[i32], mapper: &IndexMapper, indices: &[usize]) -> Vec<i32> {
    match mapper {
        IndexMapper::Identity => indices.iter().map(|&index| shifts[index]).collect(),
        _ => shifts.to_vec(),
    }
}

/// The (source index, offset) pair of each feature of a load.
///
/// The error is a mapper that reads a source index past the table.
fn parent_load_rows(
    mapper: &IndexMapper,
    source_indices: &[usize],
    shifts: &[i32],
    cardinality: usize,
    source_name: &str,
) -> Result<Vec<(usize, i32)>, CompileError> {
    let mismatch = |available: usize, requested: usize| {
        CompileError::UnresolvableShift(ShiftArityMismatch {
            source: source_name.to_string(),
            offsets: shifts.to_vec(),
            available,
            requested,
        })
    };

    (0..cardinality)
        .map(|k| {
            let (source_k, shift_k) = mapper.resolve(k);
            let index = *source_indices
                .get(source_k)
                .ok_or_else(|| mismatch(source_indices.len(), source_k))?;
            let offset = *shifts
                .get(shift_k)
                .ok_or_else(|| mismatch(shifts.len(), shift_k))?;
            Ok((index, offset))
        })
        .collect()
}

fn get_mapper(op_node: &OpNode) -> IndexMapper {
    match op_node {
        OpNode::Load { mapper, .. } => mapper.clone(),
        OpNode::LoadStatic { mapper, .. } => mapper.clone(),
        _ => IndexMapper::identity(),
    }
}

fn is_static_source(op_node: &OpNode) -> bool {
    matches!(op_node, OpNode::LoadStatic { .. })
}

/// Build the divisor of a `divide_dt` over `node`: the time span of each of
/// its features, or one value where all of them share it.
fn compile_time_delta(node: &LogicalNode, ctx: &CompileContext) -> Result<OpNode, CompileError> {
    let spans = feature_spans(node, &ctx.cache_bodies)
        .into_iter()
        .map(|span| match span {
            Span::Unshifted => Err(CompileError::NoShiftInAncestry),
            Span::Mixed => Err(CompileError::MixedTimeDelta),
            Span::Step(0) | Span::Reduced(0) => Err(CompileError::ZeroTimeDelta),
            Span::Step(span) | Span::Reduced(span) => Ok(span),
        })
        .collect::<Result<Vec<i32>, CompileError>>()?;
    let common = spans
        .first()
        .filter(|first| spans.iter().all(|span| span == *first));
    Ok(match common {
        Some(&span) => OpNode::shift_value(
            vec![span],
            IndexMapper::cross(IndexMapper::identity(), IndexMapper::broadcast_zero(), 1),
        ),
        None => OpNode::shift_value(spans, IndexMapper::identity()),
    })
}

/// The definitions found for each cache name. More than one is an error.
type CacheDefs = HashMap<String, Vec<Arc<LogicalNode>>>;

/// Collect the cache definitions of a graph.
///
/// A definition that several paths reach counts once. Sameness is `Arc` identity.
fn discover_cache_definitions(node: &LogicalNode) -> CacheDefs {
    let mut defs: CacheDefs = HashMap::new();
    let mut visited: HashSet<*const LogicalNode> = HashSet::new();
    discover_cache_definitions_inner(node, &mut defs, &mut visited);
    defs
}

fn discover_cache_definitions_inner(
    node: &LogicalNode,
    defs: &mut CacheDefs,
    visited: &mut HashSet<*const LogicalNode>,
) {
    if !visited.insert(node as *const LogicalNode) {
        return;
    }

    if let LogicalNode::Cache { parent, name } = node {
        let entry = defs.entry(name.clone()).or_default();
        if !entry.iter().any(|existing| Arc::ptr_eq(existing, parent)) {
            entry.push(Arc::clone(parent));
        }
    }
    for child in node.children().iter() {
        discover_cache_definitions_inner(child, defs, visited);
    }
}

/// Refuse two definitions of one name.
fn validate_unique_cache_names(defs: &CacheDefs) -> Result<(), CompileError> {
    for (name, parents) in defs {
        if parents.len() > 1 {
            return Err(CompileError::DuplicateCacheName(name.clone()));
        }
    }
    Ok(())
}

/// Check that every reference names a cache of the same shape.
fn validate_cache_references(node: &LogicalNode, defs: &CacheDefs) -> Result<(), CompileError> {
    if let LogicalNode::CacheLoad {
        name,
        cardinality,
        referencer,
        ..
    } = node
    {
        let parents = defs
            .get(name)
            .ok_or_else(|| CompileError::CacheNotFound(name.clone()))?;
        let parent = &parents[0];
        let cache_cardinality = parent.cardinality();
        if *cardinality != cache_cardinality {
            return Err(CompileError::CacheCardinalityMismatch {
                name: name.clone(),
                referencer: *referencer,
                expected: cache_cardinality,
                found: *cardinality,
            });
        }
    }
    for child in node.children().iter() {
        validate_cache_references(child, defs)?;
    }
    Ok(())
}

/// The caches each cache depends on: those its expression refers to and those it
/// defines.
fn build_cache_dependency_graph(defs: &CacheDefs) -> HashMap<String, Vec<String>> {
    let mut deps: HashMap<String, Vec<String>> = HashMap::new();
    for (name, parents) in defs {
        let mut cache_deps = Vec::new();
        collect_cache_deps(&parents[0], &mut cache_deps);
        deps.insert(name.clone(), cache_deps);
    }
    for name in defs.keys() {
        deps.entry(name.clone()).or_default();
    }
    deps
}

fn collect_cache_deps(node: &LogicalNode, deps: &mut Vec<String>) {
    match node {
        LogicalNode::CacheLoad { name, .. } => {
            if !deps.contains(name) {
                deps.push(name.clone());
            }
        }
        LogicalNode::Cache { name, .. } => {
            if !deps.contains(name) {
                deps.push(name.clone());
            }
            // What is below belongs to the nested cache.
        }
        _ => {
            for child in node.children().iter() {
                collect_cache_deps(child, deps);
            }
        }
    }
}

/// Refuse a cycle, found with a depth-first search.
fn check_circular_deps(deps: &HashMap<String, Vec<String>>) -> Result<(), CompileError> {
    let mut visited = HashSet::new();
    let mut rec_stack = Vec::new();

    for name in deps.keys() {
        if !visited.contains(name) {
            check_circular_deps_dfs(name, deps, &mut visited, &mut rec_stack)?;
        }
    }
    Ok(())
}

fn check_circular_deps_dfs(
    name: &str,
    deps: &HashMap<String, Vec<String>>,
    visited: &mut HashSet<String>,
    rec_stack: &mut Vec<String>,
) -> Result<(), CompileError> {
    visited.insert(name.to_string());
    rec_stack.push(name.to_string());

    if let Some(neighbors) = deps.get(name) {
        for dep in neighbors {
            if !visited.contains(dep.as_str()) {
                check_circular_deps_dfs(dep, deps, visited, rec_stack)?;
            } else if rec_stack.contains(dep) {
                let cycle_start = rec_stack
                    .iter()
                    .position(|n| n == dep)
                    .expect("the stack contains the dependency");
                let mut cycle: Vec<String> = rec_stack[cycle_start..].to_vec();
                cycle.push(dep.clone());
                return Err(CompileError::CircularCacheDependency { cycle });
            }
        }
    }

    rec_stack.pop();
    Ok(())
}

/// Cache names with every dependency before its dependents (Kahn's algorithm).
///
/// The graph must have no cycle.
fn topological_sort(deps: &HashMap<String, Vec<String>>) -> Vec<String> {
    let mut in_degree: HashMap<String, usize> = HashMap::new();
    for name in deps.keys() {
        in_degree.entry(name.clone()).or_insert(0);
    }
    for (name, dependencies) in deps {
        let count = dependencies
            .iter()
            .filter(|d| deps.contains_key(d.as_str()))
            .count();
        in_degree.insert(name.clone(), count);
    }

    let mut queue: VecDeque<String> = in_degree
        .iter()
        .filter(|&(_, &deg)| deg == 0)
        .map(|(name, _)| name.clone())
        .collect();

    // For the same order in every process.
    let mut queue_vec: Vec<String> = queue.drain(..).collect();
    queue_vec.sort();
    let mut queue: VecDeque<String> = queue_vec.into();

    let mut result = Vec::new();
    while let Some(name) = queue.pop_front() {
        result.push(name.clone());
        for (dependent, dependencies) in deps.iter() {
            if dependencies.contains(&name)
                && let Some(deg) = in_degree.get_mut(dependent)
            {
                *deg -= 1;
                if *deg == 0 {
                    queue.push_back(dependent.clone());
                }
            }
        }
    }

    result
}

/// Whether the value of a subtree is the same at each timestamp: it reads static data alone,
/// and has no fill, which depends on the timestamp.
fn is_static_only(node: &LogicalNode, static_caches: &HashMap<String, bool>) -> bool {
    match node {
        LogicalNode::InputSource { .. } | LogicalNode::FinalizeShift { .. } => false,
        LogicalNode::StaticInputSource { .. } | LogicalNode::Constant(_) => true,
        LogicalNode::CacheLoad { name, .. } => static_caches.get(name).copied().unwrap_or(false),
        _ => node
            .children()
            .iter()
            .all(|c| is_static_only(c, static_caches)),
    }
}

/// Which caches have the same value at each timestamp. `order` has dependencies first.
fn static_cache_flags(defs: &CacheDefs, order: &[String]) -> HashMap<String, bool> {
    let mut flags: HashMap<String, bool> = HashMap::new();
    for name in order {
        let Some(parents) = defs.get(name) else {
            continue;
        };
        let is_static = is_static_only(&parents[0], &flags);
        flags.insert(name.clone(), is_static);
    }
    flags
}

/// The time offsets each cache is read at.
type CacheReads = HashMap<String, BTreeSet<i32>>;

/// The time offsets each node is read at.
type OffsetsByNode = HashMap<*const LogicalNode, BTreeSet<i32>>;

/// The time offsets at which a graph reads its caches and its nodes.
struct OffsetPrePass {
    /// The offsets each cache buffer holds, see [`cache_layouts`].
    caches: HashMap<String, Vec<i32>>,
    /// For [`offset_multiplicity`].
    nodes: OffsetsByNode,
}

/// How many entries per feature a cache over a node would have: one for each time
/// offset the node is read at.
///
/// The count is too high for a static subtree below a shift, which a cache computes
/// once. Such a cache can be declined although it would be cheap.
pub(crate) struct OffsetMultiplicity {
    by_node: OffsetsByNode,
}

impl OffsetMultiplicity {
    /// The count for `node`. It is 1 for a node the walk did not reach, such as one
    /// below an edge fill, where caches are lowered in place.
    pub(crate) fn of(&self, node: &Arc<LogicalNode>) -> usize {
        self.by_node
            .get(&Arc::as_ptr(node))
            .map_or(1, |offsets| offsets.len().max(1))
    }
}

/// The offset counts of a graph before it has caches.
pub(crate) fn offset_multiplicity(root: &Arc<LogicalNode>) -> OffsetMultiplicity {
    let defs = discover_cache_definitions(root);
    let deps = build_cache_dependency_graph(&defs);
    let sorted = topological_sort(&deps);
    let static_caches = static_cache_flags(&defs, &sorted);
    let by_node = cache_layouts(root, &defs, &sorted, &static_caches).nodes;
    OffsetMultiplicity { by_node }
}

/// The time offsets each cache buffer holds.
///
/// A cache buffer contains a single timestamp. A cache under a shift is computed
/// once per offset it is read at, and its bytecode has an entry for each. The
/// compiled code computes the entries that something reads, see `compile_programs`.
///
/// The offsets of a cache are the sums of the shifts on every path from the root to
/// it, sorted and without duplicates. The position of an offset is where a read
/// finds it. Sums that no output feature uses are included: `finalize_bytecode`
/// resolves every read for all features, also for those a concatenation discards.
///
/// The walk stops at an edge fill, which lowers the caches below it in place.
///
/// A cache read at offsets `D` computes its expression at `D`, and the caches in
/// that expression are read there as well. The sweep over the caches repeats until
/// no offset is added.
///
/// A static cache has offset zero alone. A static source has no time axis.
///
/// The result leaves out a cache that only edge fills read. Such a cache is not
/// computed by itself. The walk therefore has to visit every read that
/// `compile_node` makes with `moved_rows` false.
fn cache_layouts(
    root: &LogicalNode,
    defs: &CacheDefs,
    order: &[String],
    static_caches: &HashMap<String, bool>,
) -> OffsetPrePass {
    let unshifted: BTreeSet<i32> = BTreeSet::from([0]);
    let mut reached: CacheReads = HashMap::new();
    let mut nodes: OffsetsByNode = HashMap::new();

    accumulate_cache_reads(root, &unshifted, static_caches, &mut reached, &mut nodes);

    loop {
        let mut changed = false;
        for name in order.iter().rev() {
            let (Some(parents), Some(offsets)) = (defs.get(name), reached.get(name).cloned())
            else {
                continue;
            };
            let before = materialized_entries(&reached);
            accumulate_cache_reads(
                &parents[0],
                &offsets,
                static_caches,
                &mut reached,
                &mut nodes,
            );
            changed |= materialized_entries(&reached) != before;
        }
        if !changed {
            break;
        }
    }

    let caches = reached
        .into_iter()
        .map(|(name, offsets)| (name, offsets.into_iter().collect()))
        .collect();
    OffsetPrePass { caches, nodes }
}

/// Number of recorded offsets, which grows until the sweep is done.
fn materialized_entries(reached: &CacheReads) -> usize {
    reached.values().map(|offsets| offsets.len()).sum()
}

/// Record `offsets`, with the shifts on the way, for every cache below `subtree`.
///
/// A path ends at a `Cache` or a `CacheLoad`, whose expression is walked on its
/// own, and at an edge fill, which reads no buffer.
///
/// A shared node is walked again only when a new offset arrives at it. That memo
/// belongs to one call: shared between calls it would skip caches that the next
/// call has to record.
fn accumulate_cache_reads(
    subtree: &LogicalNode,
    offsets: &BTreeSet<i32>,
    static_caches: &HashMap<String, bool>,
    reached: &mut CacheReads,
    nodes: &mut OffsetsByNode,
) {
    let mut seen: OffsetsByNode = HashMap::new();
    let mut worklist: Vec<(&LogicalNode, BTreeSet<i32>)> = vec![(subtree, offsets.clone())];

    while let Some((node, arriving)) = worklist.pop() {
        let visited = seen.entry(node as *const LogicalNode).or_default();
        if arriving.iter().all(|offset| visited.contains(offset)) {
            continue;
        }
        visited.extend(arriving);
        let here = visited.clone();

        match node {
            LogicalNode::FinalizeShift {
                fill: FillMode::Edge,
                ..
            } => {}
            LogicalNode::Cache { name, .. } | LogicalNode::CacheLoad { name, .. } => {
                record_cache_reads(name, &here, static_caches, reached);
            }
            LogicalNode::Shift { parent, shifts, .. } => {
                let composed: BTreeSet<i32> = here
                    .iter()
                    .flat_map(|base| shifts.iter().map(|shift| base.saturating_add(*shift)))
                    .collect();
                worklist.push((parent, composed));
            }
            _ => {
                for child in node.children().iter() {
                    worklist.push((child, here.clone()));
                }
            }
        }
    }

    for (node, offsets) in seen {
        nodes.entry(node).or_default().extend(offsets);
    }
}

/// Record that the cache `name` is read at `offsets`.
fn record_cache_reads(
    name: &str,
    offsets: &BTreeSet<i32>,
    static_caches: &HashMap<String, bool>,
    reached: &mut CacheReads,
) {
    let offsets = if static_caches.get(name).copied().unwrap_or(false) {
        &BTreeSet::from([0])
    } else {
        offsets
    };
    reached.entry(name.to_string()).or_default().extend(offsets);
}

/// A lowered cache.
#[derive(Clone, Debug)]
pub struct CacheKernelDef {
    pub name: String,
    pub compiled: CompiledNode,
    /// Whether it reads static data alone.
    pub is_static: bool,
}

/// A lowered expression with its caches.
#[derive(Clone, Debug)]
pub struct CompiledExpression {
    /// The caches in the order they are computed, dependencies first.
    pub cache_kernels: Vec<CacheKernelDef>,
    pub main: CompiledNode,
}

/// Lower an expression with caches: check them, sort them by dependency, and lower
/// each one before the main expression.
pub fn compile_with_caches(
    node: &LogicalNode,
    ctx: &CompileContext,
) -> Result<CompiledExpression, CompileError> {
    let cache_defs = discover_cache_definitions(node);

    validate_unique_cache_names(&cache_defs)?;

    validate_cache_references(node, &cache_defs)?;

    let deps = build_cache_dependency_graph(&cache_defs);
    check_circular_deps(&deps)?;

    let sorted = topological_sort(&deps);

    let static_caches = static_cache_flags(&cache_defs, &sorted);
    let layouts = cache_layouts(node, &cache_defs, &sorted, &static_caches).caches;

    let mut cache_ctx = ctx.clone();
    cache_ctx.cache_bodies = cache_defs
        .iter()
        .map(|(name, parents)| (name.clone(), Arc::clone(&parents[0])))
        .collect();
    let mut cache_kernels = Vec::new();

    let buffered = sorted
        .iter()
        .filter_map(|name| layouts.get(name).map(|offsets| (name, offsets)));
    for (idx, (name, offsets)) in buffered.enumerate() {
        let parent = &cache_defs[name][0];

        let is_static = static_caches.get(name).copied().unwrap_or(false);
        // Without a mask of its own. The mask above the read covers the offsets of
        // this expression as well.
        let mut compiled = compile_node(parent, &cache_ctx, false)?;
        let cardinality = compiled.cardinality;
        let dimensionality = compiled.dimensionality;

        // Entry `c * m + j` of the buffer is feature `c` at `offsets[j]`, as in an
        // `OpNode::ShiftAxis`. A `LogicalNode::Shift` would count as a shift of the
        // expression in `divide_dt`.
        let stride = offsets.len();
        if offsets != &[0] {
            compiled.op_node = OpNode::shift_axis(
                compiled.op_node,
                stride,
                offsets.clone(),
                // Every feature at every offset.
                false,
            );
        }
        let slot_map: Vec<CacheSlot> = offsets
            .iter()
            .enumerate()
            .map(|(position, offset)| CacheSlot {
                offset: *offset,
                addend: position,
                stride,
            })
            .collect();
        compiled.cardinality = cardinality * stride;

        cache_ctx.cache_infos.insert(
            name.clone(),
            CacheInfo {
                idx,
                cardinality,
                dimensionality,
                reach: reach_of(parent, &cache_ctx),
                slot_map: if is_static { Vec::new() } else { slot_map },
            },
        );

        cache_kernels.push(CacheKernelDef {
            name: name.clone(),
            compiled,
            is_static,
        });
    }

    let main = compile(node, &cache_ctx)?;

    Ok(CompiledExpression {
        cache_kernels,
        main,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builder::{ExprBuilder, StaticPoint, cached_scalar, concatenate};
    use crate::logical::LogicalNode;
    use crate::types::Point;

    fn offsets_of(root: &Arc<LogicalNode>) -> HashMap<String, Vec<i32>> {
        let defs = discover_cache_definitions(root);
        let deps = build_cache_dependency_graph(&defs);
        let sorted = topological_sort(&deps);
        let statics = static_cache_flags(&defs, &sorted);
        cache_layouts(root, &defs, &sorted, &statics).caches
    }

    #[test]
    fn a_cache_below_a_shift_records_that_shifts_offsets() {
        let pose = ExprBuilder::<Point>::new("pose", 2);
        let graph = pose
            .cache("c")
            .flatten()
            .shift(&[-1, -2], BroadcastMode::Cross)
            .expect("shift")
            .n();

        assert_eq!(offsets_of(&graph).get("c"), Some(&vec![-2, -1]));
    }

    /// Two stacked shifts can give one sum twice.
    #[test]
    fn stacked_shifts_over_a_cache_record_their_deduped_sums() {
        let pose = ExprBuilder::<Point>::new("pose", 2);
        let graph = pose
            .cache("c")
            .flatten()
            .shift(&[-1, -2], BroadcastMode::Cross)
            .expect("inner shift")
            .shift(&[-3, -4], BroadcastMode::Cross)
            .expect("outer shift")
            .n();

        // -1-3, -1-4, -2-3, -2-4
        assert_eq!(offsets_of(&graph).get("c"), Some(&vec![-6, -5, -4]));
    }

    #[test]
    fn a_cache_read_shifted_and_unshifted_records_both() {
        let pose = ExprBuilder::<Point>::new("pose", 2);
        let cached = pose.flatten().cache("c");
        let shifted = cached
            .select(&[0, 1, 2, 3])
            .expect("select")
            .shift(&[-1], BroadcastMode::ElementWise)
            .expect("shift")
            .finalize_shift(FillMode::Constant(0.0));
        let graph = concatenate([&cached, &shifted]).n();

        assert_eq!(offsets_of(&graph).get("c"), Some(&vec![-1, 0]));
    }

    #[test]
    fn a_cache_that_only_an_edge_fill_reads_has_no_buffer() {
        let pose = ExprBuilder::<Point>::new("pose", 2);
        let cached = pose.flatten().cache("c");
        let graph = cached
            .select(&[0, 1, 2, 3])
            .expect("select")
            .shift(&[-1], BroadcastMode::ElementWise)
            .expect("shift")
            .finalize_shift(FillMode::Edge)
            .n();

        assert_eq!(offsets_of(&graph).get("c"), None);

        let compiled = compile_with_caches(&graph, &CompileContext::from_ast(&graph))
            .expect("the read is lowered in place");
        assert!(compiled.cache_kernels.is_empty());
    }

    #[test]
    fn an_offset_reaching_a_cache_reaches_the_cache_it_reads() {
        let pose = ExprBuilder::<Point>::new("pose", 4);
        let anchor = ExprBuilder::<Point>::new("pose", 4)
            .select(&[0])
            .expect("select");
        let inner = pose
            .to(&anchor, true)
            .expect("to")
            .magnitude()
            .cache("inner");
        let outer = cached_scalar("inner", 4).reduce_min(true).cache("outer");
        let shifted = outer
            .select(&[0])
            .expect("select")
            .shift(&[-1], BroadcastMode::ElementWise)
            .expect("shift")
            .finalize_shift(FillMode::Constant(0.0));
        let graph = concatenate([&inner, &shifted]).n();

        let offsets = offsets_of(&graph);
        assert_eq!(offsets.get("outer"), Some(&vec![-1]));
        assert_eq!(
            offsets.get("inner"),
            Some(&vec![-1, 0]),
            "the outer cache's offset must reach the cache its body reads",
        );
    }

    #[test]
    fn a_static_cache_records_no_offsets() {
        let landmarks = StaticPoint::new("landmarks", 3);
        let anchored = landmarks
            .to(&landmarks, true)
            .expect("to")
            .magnitude()
            .cache("s");
        let pose = ExprBuilder::<Point>::new("pose", 2)
            .select(&[0])
            .expect("select");
        let graph = pose
            .to(&pose, true)
            .expect("to")
            .magnitude()
            .multiply(&anchored)
            .expect("multiply")
            .shift(&[-1, -2], BroadcastMode::Cross)
            .expect("shift")
            .n();

        assert_eq!(offsets_of(&graph).get("s"), Some(&vec![0]));
    }

    #[test]
    fn a_load_that_reads_a_missing_feature_asks_for_a_report() {
        let message = parent_load_rows(
            &IndexMapper::cross(IndexMapper::identity(), IndexMapper::identity(), 2),
            &[0],
            &[-11, -21],
            4,
            "pose",
        )
        .expect_err("a one-row read cannot supply two source rows")
        .to_string();

        assert!(
            message.contains("read of 'pose'") && message.contains("supplies 1 feature,"),
            "expected the read and its width, got: {message}"
        );
        assert!(
            message.contains("needs at least 2") && message.contains("Please report"),
            "expected the demand and the inconsistency, got: {message}"
        );
    }

    #[test]
    fn a_lowering_time_shift_mismatch_is_not_labelled_a_jit_failure() {
        let message = parent_load_rows(&IndexMapper::identity(), &[0], &[-1, -2, -3], 3, "pose")
            .expect_err("a one-feature read cannot carry three paired offsets")
            .to_string();

        assert!(
            !message.contains("JIT"),
            "a lowering failure must not be labelled a JIT one, got: {message}"
        );
        assert!(
            message.starts_with("The read of 'pose'"),
            "expected the explanation to lead, got: {message}"
        );
    }

    #[test]
    fn test_collect_sources_cache_recurses() {
        let input = std::sync::Arc::new(LogicalNode::input("pose", 4, 2, None).unwrap());
        let cache = LogicalNode::Cache {
            parent: input,
            name: "test".to_string(),
        };
        let ctx = CompileContext::from_ast(&cache);
        assert!(ctx.source_cardinalities.contains_key("pose"));
        assert_eq!(ctx.source_cardinalities["pose"], 4);
    }

    #[test]
    fn test_collect_sources_cache_load_no_sources() {
        let load = LogicalNode::CacheLoad {
            name: "test".to_string(),
            cardinality: 3,
            referencer: CacheReferencer::Scalar,
        };
        let ctx = CompileContext::from_ast(&load);
        assert!(ctx.source_cardinalities.is_empty());
        assert!(ctx.static_source_cardinalities.is_empty());
    }

    #[test]
    fn required_sources_are_returned_in_sorted_order() {
        // A HashMap has another order in every instance, and many contexts would show it.
        let temporal = ["recipient", "actor", "bystander", "focal", "target"];
        let statics = ["scale", "arena", "midline", "baseline"];

        let mut expected_temporal: Vec<String> =
            temporal.iter().map(|s| (*s).to_string()).collect();
        expected_temporal.sort();
        let mut expected_static: Vec<String> = statics.iter().map(|s| (*s).to_string()).collect();
        expected_static.sort();

        for _ in 0..64 {
            let mut ctx = CompileContext::new();
            for (i, name) in temporal.iter().enumerate() {
                ctx.source_cardinalities.insert((*name).to_string(), i + 1);
            }
            for (i, name) in statics.iter().enumerate() {
                ctx.static_source_cardinalities
                    .insert((*name).to_string(), i + 1);
            }
            assert_eq!(ctx.required_sources(), expected_temporal);
            assert_eq!(ctx.required_static_sources(), expected_static);
        }
    }

    #[test]
    fn test_discover_cache_definitions() {
        let input = Arc::new(LogicalNode::input("pose", 4, 2, None).unwrap());
        let cache = LogicalNode::Cache {
            parent: input,
            name: "speed".to_string(),
        };
        let defs = discover_cache_definitions(&cache);
        assert_eq!(defs.len(), 1);
        assert!(defs.contains_key("speed"));
        assert_eq!(defs["speed"].len(), 1);
    }

    #[test]
    fn test_discover_cache_dedup_same_arc() {
        let input = Arc::new(LogicalNode::input("pose", 4, 2, None).unwrap());
        let cache_node = Arc::new(LogicalNode::Cache {
            parent: input.clone(),
            name: "speed".to_string(),
        });
        let concat = LogicalNode::concatenate(Arc::clone(&cache_node), Arc::clone(&cache_node));
        let defs = discover_cache_definitions(&concat);
        assert_eq!(defs.len(), 1);
        assert_eq!(defs["speed"].len(), 1);
    }

    #[test]
    fn test_validate_unique_cache_names_duplicate() {
        let input1 = Arc::new(LogicalNode::input("a", 3, 2, None).unwrap());
        let input2 = Arc::new(LogicalNode::input("b", 3, 2, None).unwrap());
        let cache1 = Arc::new(LogicalNode::Cache {
            parent: input1,
            name: "dup".to_string(),
        });
        let cache2 = Arc::new(LogicalNode::Cache {
            parent: input2,
            name: "dup".to_string(),
        });
        let concat = LogicalNode::concatenate(cache1, cache2);
        let defs = discover_cache_definitions(&concat);
        let result = validate_unique_cache_names(&defs);
        assert!(result.is_err());
        assert!(matches!(
            result.unwrap_err(),
            CompileError::DuplicateCacheName(name) if name == "dup"
        ));
    }

    #[test]
    fn test_validate_cache_references_missing() {
        let cache_load = LogicalNode::CacheLoad {
            name: "nonexistent".to_string(),
            cardinality: 3,
            referencer: CacheReferencer::Scalar,
        };
        let defs = HashMap::new();
        let result = validate_cache_references(&cache_load, &defs);
        assert!(result.is_err());
        assert!(matches!(
            result.unwrap_err(),
            CompileError::CacheNotFound(name) if name == "nonexistent"
        ));
    }

    #[test]
    fn test_validate_cache_references_cardinality_mismatch() {
        let input = Arc::new(LogicalNode::input("pose", 4, 2, None).unwrap());
        let cache = Arc::new(LogicalNode::Cache {
            parent: input,
            name: "speed".to_string(),
        });
        let cache_load = LogicalNode::CacheLoad {
            name: "speed".to_string(),
            cardinality: 7,
            referencer: CacheReferencer::Scalar,
        };
        let concat = LogicalNode::concatenate(cache, Arc::new(cache_load));
        let defs = discover_cache_definitions(&concat);
        let result = validate_cache_references(&concat, &defs);
        assert!(result.is_err());
        assert!(matches!(
            result.unwrap_err(),
            CompileError::CacheCardinalityMismatch {
                name,
                referencer: CacheReferencer::Scalar,
                expected: 4,
                found: 7,
            } if name == "speed"
        ));
    }

    #[test]
    fn test_build_dependency_graph() {
        let input = Arc::new(LogicalNode::input("pose", 3, 2, None).unwrap());
        let cache_a = Arc::new(LogicalNode::Cache {
            parent: input,
            name: "a".to_string(),
        });
        let load_a = Arc::new(LogicalNode::CacheLoad {
            name: "a".to_string(),
            cardinality: 3,
            referencer: CacheReferencer::Scalar,
        });
        let cache_b_node = LogicalNode::Cache {
            parent: load_a,
            name: "b".to_string(),
        };
        let concat = LogicalNode::concatenate(cache_a, Arc::new(cache_b_node));
        let defs = discover_cache_definitions(&concat);
        let deps = build_cache_dependency_graph(&defs);
        assert!(deps["a"].is_empty());
        assert!(deps["b"].contains(&"a".to_string()));
    }

    #[test]
    fn test_circular_dependency_detection() {
        let mut deps = HashMap::new();
        deps.insert("a".to_string(), vec!["b".to_string()]);
        deps.insert("b".to_string(), vec!["a".to_string()]);
        let result = check_circular_deps(&deps);
        assert!(result.is_err());
        assert!(matches!(
            result.unwrap_err(),
            CompileError::CircularCacheDependency { .. }
        ));
    }

    #[test]
    fn test_topological_sort_ordering() {
        let mut deps = HashMap::new();
        deps.insert("a".to_string(), vec![]);
        deps.insert("b".to_string(), vec!["a".to_string()]);
        let sorted = topological_sort(&deps);
        assert_eq!(sorted, vec!["a".to_string(), "b".to_string()]);
    }

    #[test]
    fn test_topological_sort_diamond() {
        let mut deps = HashMap::new();
        deps.insert("a".to_string(), vec![]);
        deps.insert("b".to_string(), vec!["a".to_string()]);
        deps.insert("c".to_string(), vec!["a".to_string(), "b".to_string()]);
        let sorted = topological_sort(&deps);
        let pos_a = sorted.iter().position(|n| n == "a").unwrap();
        let pos_b = sorted.iter().position(|n| n == "b").unwrap();
        let pos_c = sorted.iter().position(|n| n == "c").unwrap();
        assert!(pos_a < pos_b);
        assert!(pos_b < pos_c);
    }

    #[test]
    fn test_compile_cache_arm() {
        let input = Arc::new(LogicalNode::input("pose", 3, 2, None).unwrap());
        let cache = LogicalNode::Cache {
            parent: input,
            name: "speed".to_string(),
        };
        let mut ctx = CompileContext::from_ast(&cache);
        ctx.cache_infos.insert(
            "speed".to_string(),
            CacheInfo {
                idx: 0,
                cardinality: 3,
                dimensionality: 1,
                reach: Reach::ROW,
                slot_map: vec![CacheSlot {
                    offset: 0,
                    addend: 0,
                    stride: 1,
                }],
            },
        );
        let result = compile(&cache, &ctx).unwrap();
        assert_eq!(result.cardinality, 3);
        assert_eq!(result.dimensionality, 1);
        match &result.op_node {
            OpNode::CacheLoad {
                cache_idx,
                source_indices,
                dimensionality,
                ..
            } => {
                assert_eq!(*cache_idx, 0);
                assert_eq!(source_indices, &[0, 1, 2]);
                assert_eq!(*dimensionality, 1);
            }
            _ => panic!("Expected CacheLoad OpNode"),
        }
    }

    #[test]
    fn test_compile_cache_load_arm_dimensionality_mismatch() {
        let cache_load = LogicalNode::CacheLoad {
            name: "speed".to_string(),
            cardinality: 3,
            referencer: CacheReferencer::Vector,
        };
        let mut ctx = CompileContext::new();
        ctx.cache_infos.insert(
            "speed".to_string(),
            CacheInfo {
                idx: 0,
                cardinality: 3,
                dimensionality: 1,
                reach: Reach::ROW,
                slot_map: vec![CacheSlot {
                    offset: 0,
                    addend: 0,
                    stride: 1,
                }],
            },
        );
        let result = compile(&cache_load, &ctx);
        assert!(result.is_err());
        assert!(matches!(
            result.unwrap_err(),
            CompileError::CacheDimensionalityMismatch {
                name,
                referencer: CacheReferencer::Vector,
                found: 1,
            } if name == "speed"
        ));
    }

    #[test]
    fn test_compile_cache_not_found() {
        let input = Arc::new(LogicalNode::input("pose", 3, 2, None).unwrap());
        let cache = LogicalNode::Cache {
            parent: input,
            name: "missing".to_string(),
        };
        let ctx = CompileContext::from_ast(&cache);
        let result = compile(&cache, &ctx);
        assert!(result.is_err());
        assert!(matches!(
            result.unwrap_err(),
            CompileError::CacheNotFound(name) if name == "missing"
        ));
    }

    #[test]
    fn test_compile_cache_load_arm() {
        let cache_load = LogicalNode::CacheLoad {
            name: "speed".to_string(),
            cardinality: 3,
            referencer: CacheReferencer::Scalar,
        };
        let mut ctx = CompileContext::new();
        ctx.cache_infos.insert(
            "speed".to_string(),
            CacheInfo {
                idx: 2,
                cardinality: 3,
                dimensionality: 1,
                reach: Reach::ROW,
                slot_map: vec![CacheSlot {
                    offset: 0,
                    addend: 0,
                    stride: 1,
                }],
            },
        );
        let result = compile(&cache_load, &ctx).unwrap();
        assert_eq!(result.cardinality, 3);
        assert_eq!(result.dimensionality, 1);
        match &result.op_node {
            OpNode::CacheLoad {
                cache_idx,
                source_indices,
                dimensionality,
                ..
            } => {
                assert_eq!(*cache_idx, 2);
                assert_eq!(source_indices, &[0, 1, 2]);
                assert_eq!(*dimensionality, 1);
            }
            _ => panic!("Expected CacheLoad OpNode"),
        }
    }

    /// A node above a cache read has the cardinality of the cached expression. The number
    /// of buffer entries is larger under several offsets.
    #[test]
    fn a_cache_read_is_sized_by_slots_and_presented_at_its_cardinality() {
        let input = Arc::new(LogicalNode::input("pose", 3, 2, None).unwrap());
        let cache = Arc::new(LogicalNode::Cache {
            parent: input,
            name: "speed".to_string(),
        });
        let other = Arc::new(LogicalNode::input("other", 2, 2, None).unwrap());
        let concatenated = LogicalNode::concatenate(Arc::clone(&cache), Arc::clone(&other));

        let mut ctx = CompileContext::from_ast(&concatenated);
        ctx.cache_infos.insert(
            "speed".to_string(),
            CacheInfo {
                idx: 0,
                cardinality: 3,
                dimensionality: 1,
                reach: Reach::ROW,
                slot_map: vec![
                    CacheSlot {
                        offset: -1,
                        addend: 0,
                        stride: 2,
                    },
                    CacheSlot {
                        offset: 0,
                        addend: 1,
                        stride: 2,
                    },
                ],
            },
        );

        let read = compile(&cache, &ctx).unwrap();
        assert_eq!(
            read.cardinality, 3,
            "the read presents the cache's features, not its slots",
        );
        match &read.op_node {
            OpNode::CacheLoad { source_indices, .. } => {
                assert_eq!(
                    source_indices,
                    &[0, 1, 2],
                    "the index table addresses the cache's features",
                );
            }
            other => panic!("expected a CacheLoad, got {other:?}"),
        }

        let compiled = compile(&concatenated, &ctx).unwrap();
        match &compiled.op_node {
            OpNode::Concatenate {
                left_cardinality, ..
            } => assert_eq!(
                *left_cardinality, 3,
                "the concatenate threshold is the cache's feature count",
            ),
            other => panic!("expected a Concatenate, got {other:?}"),
        }
    }

    #[test]
    fn test_compile_shift_on_load_chain_compiles_ok() {
        use crate::logical::LogicalNode;
        use crate::primitives::BroadcastMode;
        use std::sync::Arc;

        let input = Arc::new(LogicalNode::input("a", 3, 2, None).unwrap());
        let shift_node = LogicalNode::Shift {
            parent: input,
            shifts: vec![-1],
            mode: BroadcastMode::ElementWise,
            cardinality: 3,
        };
        let ctx = CompileContext::from_ast(&shift_node);
        let result = compile(&shift_node, &ctx);
        assert!(
            result.is_ok(),
            "Shift{{InputSource}} should compile cleanly, got {result:?}"
        );
    }

    #[test]
    fn test_compile_shift_on_static_input_compiles_ok() {
        use crate::logical::LogicalNode;
        use crate::primitives::BroadcastMode;
        use std::sync::Arc;

        let sinput = Arc::new(LogicalNode::static_input("s", 3, 2, None).unwrap());
        let shift_node = LogicalNode::Shift {
            parent: sinput,
            shifts: vec![-1],
            mode: BroadcastMode::ElementWise,
            cardinality: 3,
        };
        let ctx = CompileContext::from_ast(&shift_node);
        let result = compile(&shift_node, &ctx);
        assert!(
            result.is_ok(),
            "Shift{{StaticInputSource}} should compile cleanly, got {result:?}"
        );
    }

    #[test]
    fn test_compile_shift_on_derived_parent_lowers_to_an_offset_axis() {
        use crate::logical::LogicalNode;
        use crate::primitives::BroadcastMode;
        use std::sync::Arc;

        let a = Arc::new(LogicalNode::input("a", 3, 2, None).unwrap());
        let b = Arc::new(LogicalNode::input("b", 3, 2, None).unwrap());
        let disp = Arc::new(LogicalNode::displacement(a, b, BroadcastMode::ElementWise).unwrap());
        let sel = Arc::new(LogicalNode::select(disp, vec![0]).unwrap());

        let shift_node = LogicalNode::Shift {
            parent: sel,
            shifts: vec![-1, -2],
            mode: BroadcastMode::Cross,
            cardinality: 2,
        };

        let ctx = CompileContext::from_ast(&shift_node);
        let compiled = compile(&shift_node, &ctx).expect("a derived parent lowers");
        assert_eq!(compiled.cardinality, 2);
        // The root of an open shift is a mask with NaN.
        match compiled.op_node {
            OpNode::RowMask { parent, fill, .. } => {
                assert!(fill.is_none());
                assert!(matches!(*parent, OpNode::ShiftAxis { .. }));
            }
            other => panic!("expected a RowMask over a ShiftAxis, got {other:?}"),
        }
    }

    #[test]
    fn a_shift_over_a_cache_read_lowers_to_an_offset_axis() {
        use crate::logical::LogicalNode;
        use crate::primitives::BroadcastMode;
        use std::sync::Arc;

        let cache_load = Arc::new(LogicalNode::CacheLoad {
            name: "foo".to_string(),
            cardinality: 3,
            referencer: CacheReferencer::Scalar,
        });
        let shift_node = LogicalNode::Shift {
            parent: cache_load,
            shifts: vec![-1],
            mode: BroadcastMode::ElementWise,
            cardinality: 3,
        };
        let mut ctx = CompileContext::from_ast(&shift_node);
        ctx.cache_infos.insert(
            "foo".to_string(),
            CacheInfo {
                idx: 0,
                cardinality: 3,
                dimensionality: 1,
                reach: Reach::ROW,
                slot_map: vec![
                    CacheSlot {
                        offset: -1,
                        addend: 0,
                        stride: 2,
                    },
                    CacheSlot {
                        offset: 0,
                        addend: 1,
                        stride: 2,
                    },
                ],
            },
        );
        let compiled = compile(&shift_node, &ctx).expect("a cache read lowers");
        assert_eq!(compiled.cardinality, 3);
        let OpNode::RowMask { parent: axis, .. } = &compiled.op_node else {
            panic!("expected a RowMask at the root, got {:?}", compiled.op_node);
        };
        match axis.as_ref() {
            OpNode::ShiftAxis { inner, offsets, .. } => {
                assert_eq!(offsets, &[-1]);
                match inner.as_ref() {
                    OpNode::CacheLoad {
                        source_indices,
                        slot_map,
                        ..
                    } => {
                        assert_eq!(source_indices, &[0, 1, 2]);
                        assert_eq!(
                            slot_map,
                            &[
                                CacheSlot {
                                    offset: -1,
                                    addend: 0,
                                    stride: 2,
                                },
                                CacheSlot {
                                    offset: 0,
                                    addend: 1,
                                    stride: 2,
                                },
                            ]
                        );
                    }
                    other => panic!("expected a CacheLoad under the axis, got {other:?}"),
                }
            }
            other => panic!("expected a ShiftAxis, got {other:?}"),
        }
    }
}
