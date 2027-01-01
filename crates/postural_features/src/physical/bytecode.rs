//! The bytecode of a kernel, from which the native code is generated.
//!
//! What an instruction needs per output feature (the point it reads, its shift, the
//! side of a select) is a table with one entry per feature.

use std::fmt;

use crate::logical::ReduceOp;
use crate::primitives::{FillMode, OpType, Reach};

use super::IndexMapper;
use super::OpNode;
use super::op_node::CacheSlot;
use super::section::{Stretch, num_operands};

// ============================================================================
// Instructions
// ============================================================================

/// An instruction of a stack machine. A vector takes one place on the stack.
#[derive(Clone, Copy, Debug)]
pub enum Instruction {
    /// Push the value of a temporal source.
    LoadValue {
        /// Index into `load_resolved`
        load_idx: u32,
        /// Index into `source_names`
        source_idx: u32,
    },

    /// Push the value of a static source.
    LoadStaticValue {
        /// Index into `static_load_resolved`
        load_idx: u32,
        /// Index into `static_source_names`
        source_idx: u32,
    },

    /// Push the time span that `divide_dt` divides by.
    LoadShiftValue {
        /// Index into `shift_resolved`
        shift_idx: u32,
    },

    /// Push a scalar.
    Const(f64),

    /// Length of a vector.
    Magnitude,
    /// atan2(y, x) of a vector.
    Angle2,

    /// to - from.
    Displacement,
    /// Angle between two vectors, a scalar.
    AngleBetween,
    /// dot(a, b) / (|a| * |b|). A vector of length zero gives NaN.
    Alignment,
    /// Projection of the first vector onto the second.
    Project,
    /// dot(target, onto) / dot(onto, onto).
    ProjectScalar,
    /// The target along and across the other vector, as (x, y).
    ProjectComponents,
    /// The target minus its projection.
    Reject,

    VecAdd,
    VecSub,
    VecMul,
    VecDiv,

    ScalarAdd,
    ScalarSub,
    ScalarMul,
    ScalarDiv,

    /// Minimum of two scalars. With `exclude_nan` a NaN loses against a number, and
    /// without it the result is NaN.
    ScalarMin {
        exclude_nan: bool,
    },
    /// Maximum of two scalars, see `ScalarMin`.
    ScalarMax {
        exclude_nan: bool,
    },

    /// Multiply a vector by a scalar.
    ScaleVecMul,
    /// Divide a vector by a scalar.
    ScaleVecDiv,

    /// The left or the right scalar, for each feature.
    ConcatenateSelect {
        /// Index into `concat_select_resolved`
        select_idx: u32,
    },

    /// x or y of a vector, for each feature.
    FlattenSelect {
        /// Index into `flatten_select_resolved`
        select_idx: u32,
    },

    /// Wrap an angle into [-pi, pi): x - 2*pi * floor((x + pi) / (2*pi)).
    ScalarWrapAngle,

    /// Replace NaN and infinity by the constant, in each component.
    FillNonFinite(f64),

    /// Absolute value of a scalar.
    ScalarAbs {
        /// Index into `abs_select_resolved`, or None for all features
        select_idx: Option<u32>,
    },

    /// Absolute value of components of a vector.
    VectorAbs {
        /// Index into `abs_select_resolved`, or None for all features
        select_idx: Option<u32>,
        abs_x: bool,
        abs_y: bool,
    },

    /// Push a value of a cache buffer. A scalar has y = 0.
    LoadCacheValue {
        /// Index into `cache_load_resolved`
        load_idx: u32,
        /// Index of the cache
        cache_idx: u32,
        /// Whether the cache contains scalars
        is_scalar: bool,
    },

    /// Start an edge fill: everything up to the matching [`Instruction::RowMask`] is
    /// computed at the nearest row whose reads all fall inside the time axis.
    EnterRowScope {
        /// Index into the row-mask table
        mask_idx: u32,
    },

    /// Replace the rows whose reads fall outside the time axis.
    RowMask {
        /// Index into the row-mask table
        mask_idx: u32,
    },
}

/// With `u32` operands an instruction has 16 bytes, which `Const` needs anyway.
#[cfg(target_pointer_width = "64")]
const _: () = assert!(std::mem::size_of::<Instruction>() == 16);

impl Instruction {
    pub fn vec_op(op: OpType) -> Self {
        match op {
            OpType::Add => Instruction::VecAdd,
            OpType::Sub => Instruction::VecSub,
            OpType::Mul => Instruction::VecMul,
            OpType::Div => Instruction::VecDiv,
        }
    }

    pub fn scalar_op(op: OpType) -> Self {
        match op {
            OpType::Add => Instruction::ScalarAdd,
            OpType::Sub => Instruction::ScalarSub,
            OpType::Mul => Instruction::ScalarMul,
            OpType::Div => Instruction::ScalarDiv,
        }
    }

    pub fn scale_vec_op(op: OpType) -> Self {
        match op {
            OpType::Mul => Instruction::ScaleVecMul,
            OpType::Div => Instruction::ScaleVecDiv,
            _ => Instruction::ScaleVecMul, // no builder adds a scalar to a vector
        }
    }

    /// The index of the table entry that has a value for each feature, if there is one.
    fn table_index(&self) -> Option<u32> {
        match *self {
            Instruction::LoadValue { load_idx, .. }
            | Instruction::LoadStaticValue { load_idx, .. }
            | Instruction::LoadCacheValue { load_idx, .. } => Some(load_idx),
            Instruction::LoadShiftValue { shift_idx } => Some(shift_idx),
            Instruction::ConcatenateSelect { select_idx }
            | Instruction::FlattenSelect { select_idx } => Some(select_idx),
            Instruction::ScalarAbs { select_idx } | Instruction::VectorAbs { select_idx, .. } => {
                select_idx
            }
            Instruction::EnterRowScope { mask_idx } | Instruction::RowMask { mask_idx } => {
                Some(mask_idx)
            }
            _ => None,
        }
    }

    /// The instruction of a min or a max. The compiler lowers a sum to additions and a
    /// mean to a sum and a division.
    pub fn reduce_op(op: ReduceOp) -> Self {
        match op {
            ReduceOp::Min { exclude_nan } => Instruction::ScalarMin { exclude_nan },
            ReduceOp::Max { exclude_nan } => Instruction::ScalarMax { exclude_nan },
            ReduceOp::Sum => unreachable!("Sum uses ScalarAdd via binary_scalar, not reduce_op"),
            ReduceOp::Mean => unreachable!("Mean expands to Sum/N in compiler, not reduce_op"),
        }
    }
}

// ============================================================================
// ByteCode
// ============================================================================

/// A program with its tables. Those named `*_resolved` are indexed by the operand of
/// the instruction and by the output feature `k`.
#[derive(Clone, Debug)]
pub struct ByteCode {
    instructions: Vec<Instruction>,
    /// Names of the temporal sources
    source_names: Vec<String>,
    /// Names of the static sources
    static_source_names: Vec<String>,
    /// Point and time shift of each temporal load
    load_resolved: Vec<Vec<(usize, i32)>>,
    /// Point of each static load
    static_load_resolved: Vec<Vec<usize>>,
    /// Size of the time span of each `divide_dt`
    shift_resolved: Vec<Vec<f64>>,
    /// True for the left operand
    concat_select_resolved: Vec<Vec<bool>>,
    /// True for x
    flatten_select_resolved: Vec<Vec<bool>>,
    /// True where the absolute value is taken
    abs_select_resolved: Vec<Vec<bool>>,
    /// Entry of the cache buffer
    cache_load_resolved: Vec<Vec<usize>>,
    /// Whether the feature k reads the entry k, for each cache load
    cache_load_is_sequential: Vec<bool>,
    /// Indexed by `mask_idx`
    row_masks: Vec<ResolvedRowMask>,
    /// Whether a load has a shift other than zero
    load_has_shift: Vec<bool>,
    /// Whether the feature k reads the point k, for each load
    load_is_sequential: Vec<bool>,
    /// The shift of a load where all features share it
    load_constant_shift: Vec<Option<i32>>,
    /// Values per point of each load: 1 for a scalar source, 2 for points and vectors
    load_dimensionality: Vec<usize>,
    /// Values per point of each static load
    static_load_dimensionality: Vec<usize>,
    /// The shape each temporal source must have, in the order of `source_names`.
    /// `None` for a source that no load reads.
    source_requirements: Vec<Option<SourceRequirement>>,
    static_source_requirements: Vec<Option<SourceRequirement>>,
    is_scalar_output: bool,
}

impl ByteCode {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        instructions: Vec<Instruction>,
        source_names: Vec<String>,
        static_source_names: Vec<String>,
        load_resolved: Vec<Vec<(usize, i32)>>,
        static_load_resolved: Vec<Vec<usize>>,
        shift_resolved: Vec<Vec<f64>>,
        concat_select_resolved: Vec<Vec<bool>>,
        flatten_select_resolved: Vec<Vec<bool>>,
        abs_select_resolved: Vec<Vec<bool>>,
        cache_load_resolved: Vec<Vec<usize>>,
        cache_load_is_sequential: Vec<bool>,
        row_masks: Vec<ResolvedRowMask>,
        load_has_shift: Vec<bool>,
        load_is_sequential: Vec<bool>,
        load_constant_shift: Vec<Option<i32>>,
        load_dimensionality: Vec<usize>,
        static_load_dimensionality: Vec<usize>,
        source_requirements: Vec<Option<SourceRequirement>>,
        static_source_requirements: Vec<Option<SourceRequirement>>,
        is_scalar_output: bool,
    ) -> Self {
        Self {
            instructions,
            source_names,
            static_source_names,
            load_resolved,
            static_load_resolved,
            shift_resolved,
            concat_select_resolved,
            flatten_select_resolved,
            abs_select_resolved,
            cache_load_resolved,
            cache_load_is_sequential,
            row_masks,
            load_has_shift,
            load_is_sequential,
            load_constant_shift,
            load_dimensionality,
            static_load_dimensionality,
            source_requirements,
            static_source_requirements,
            is_scalar_output,
        }
    }

    /// The program of a section that consists of `stretches`. The instructions of each
    /// stretch do the same as those of the others, with other entries of the tables.
    pub(crate) fn section(&self, stretches: &[Stretch]) -> ByteCode {
        // The compiled code knows a source by its index. The names and the shapes of the
        // sources stay with the program.
        let mut section = ByteCode {
            instructions: Vec::with_capacity(stretches[0].instructions.len()),
            source_names: vec![],
            static_source_names: vec![],
            load_resolved: vec![],
            static_load_resolved: vec![],
            shift_resolved: vec![],
            concat_select_resolved: vec![],
            flatten_select_resolved: vec![],
            abs_select_resolved: vec![],
            cache_load_resolved: vec![],
            cache_load_is_sequential: vec![],
            row_masks: vec![],
            load_has_shift: vec![],
            load_is_sequential: vec![],
            load_constant_shift: vec![],
            load_dimensionality: vec![],
            static_load_dimensionality: vec![],
            source_requirements: vec![],
            static_source_requirements: vec![],
            is_scalar_output: self.is_scalar_output,
        };
        // The two instructions of an edge fill share a mask.
        let mut masks: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
        for (i, &first) in stretches[0].instructions.iter().enumerate() {
            let mut instruction = self.instructions[first];
            match &mut instruction {
                Instruction::LoadValue { load_idx, .. } => {
                    let load = *load_idx as usize;
                    let reads = self.columns(stretches, i, |load| &self.load_resolved[load]);
                    section.load_has_shift.push(has_shift(&reads));
                    section
                        .load_is_sequential
                        .push(is_sequential(reads.iter().map(|(n_idx, _)| *n_idx)));
                    section.load_constant_shift.push(constant_shift(&reads));
                    section
                        .load_dimensionality
                        .push(self.load_dimensionality[load]);
                    *load_idx = append(&mut section.load_resolved, reads);
                }
                Instruction::LoadStaticValue { load_idx, .. } => {
                    let load = *load_idx as usize;
                    section
                        .static_load_dimensionality
                        .push(self.static_load_dimensionality[load]);
                    *load_idx = append(
                        &mut section.static_load_resolved,
                        self.columns(stretches, i, |load| &self.static_load_resolved[load]),
                    );
                }
                Instruction::LoadShiftValue { shift_idx } => {
                    let spans = self.columns(stretches, i, |shift| &self.shift_resolved[shift]);
                    *shift_idx = append(&mut section.shift_resolved, spans);
                }
                Instruction::ConcatenateSelect { .. } => {
                    unreachable!("a section contains one operand of a concatenation")
                }
                Instruction::FlattenSelect { select_idx } => {
                    let sides =
                        self.columns(stretches, i, |select| &self.flatten_select_resolved[select]);
                    *select_idx = append(&mut section.flatten_select_resolved, sides);
                }
                Instruction::ScalarAbs {
                    select_idx: Some(select_idx),
                }
                | Instruction::VectorAbs {
                    select_idx: Some(select_idx),
                    ..
                } => {
                    let taken =
                        self.columns(stretches, i, |select| &self.abs_select_resolved[select]);
                    *select_idx = append(&mut section.abs_select_resolved, taken);
                }
                Instruction::LoadCacheValue { load_idx, .. } => {
                    let reads = self.columns(stretches, i, |load| &self.cache_load_resolved[load]);
                    section
                        .cache_load_is_sequential
                        .push(is_sequential(reads.iter().copied()));
                    *load_idx = append(&mut section.cache_load_resolved, reads);
                }
                Instruction::EnterRowScope { mask_idx } | Instruction::RowMask { mask_idx } => {
                    let fill = self.row_masks[*mask_idx as usize].fill;
                    *mask_idx = *masks.entry(*mask_idx).or_insert_with(|| {
                        append(
                            &mut section.row_masks,
                            ResolvedRowMask {
                                fill,
                                offsets: self
                                    .columns(stretches, i, |mask| &self.row_masks[mask].offsets),
                                reaches: self
                                    .columns(stretches, i, |mask| &self.row_masks[mask].reaches),
                            },
                        )
                    });
                }
                _ => {}
            }
            section.instructions.push(instruction);
        }
        section
    }

    /// What a section does alike for all of its features, as text: the instructions and the
    /// fills. Sections with the same text differ only in the entries of their tables.
    ///
    /// The derived `Debug` writes each field, and floats with all digits and the sign of zero.
    /// It leaves out the bits of a NaN. They affect only results that are NaN.
    pub(crate) fn operations(&self) -> String {
        let fills: Vec<_> = self.row_masks.iter().map(|mask| mask.fill).collect();
        format!("{:?} {fills:?}", self.instructions)
    }

    /// The reaches of the features of this program, which reads `caches`.
    ///
    /// It runs the program with the offsets that a value depends on in place of the value.
    fn reaches(&self, num_features: usize, caches: &[CacheProgram]) -> FeatureReaches {
        let mut stack: Vec<FeatureReaches> = Vec::new();
        for instruction in &self.instructions {
            let mut operands = stack.split_off(stack.len() - num_operands(instruction));
            let (right, left) = (operands.pop(), operands.pop());
            stack.push(match (*instruction, left, right) {
                (Instruction::EnterRowScope { .. }, ..) => continue,
                (Instruction::LoadValue { load_idx, .. }, ..) => {
                    let reads = &self.load_resolved[load_idx as usize];
                    reads.iter().map(|(_, shift)| Reach::at(*shift)).collect()
                }
                (
                    Instruction::LoadCacheValue {
                        load_idx,
                        cache_idx,
                        ..
                    },
                    ..,
                ) => {
                    let cache = &caches[cache_idx as usize];
                    let entries = self.cache_load_resolved[load_idx as usize].iter();
                    // A concatenate select discards an entry that the cache does not have.
                    let reaches = entries.map(|entry| cache.reach_of(*entry));
                    reaches.map(|reach| reach.unwrap_or(Reach::ROW)).collect()
                }
                // A mask gives a value to every row, and the reads below it do not count.
                (Instruction::RowMask { mask_idx }, ..) => {
                    let offsets = &self.row_masks[mask_idx as usize].offsets;
                    offsets.iter().map(|offset| Reach::at(*offset)).collect()
                }
                (Instruction::ConcatenateSelect { select_idx }, Some(left), Some(right)) => {
                    let takes_left = &self.concat_select_resolved[select_idx as usize];
                    let sides = takes_left.iter().zip(left.into_iter().zip(right));
                    sides
                        .map(|(takes_left, (left, right))| if *takes_left { left } else { right })
                        .collect()
                }
                (_, Some(left), Some(right)) => {
                    let operands = left.into_iter().zip(right);
                    operands.map(|(left, right)| left.union(right)).collect()
                }
                (_, None, Some(operand)) => operand,
                // A number, a static source or a time span.
                _ => vec![Reach::ROW; num_features],
            });
        }
        stack.pop().expect("a program has a result")
    }

    /// Replace each entry that a section reads by its place in the buffer of the cache.
    ///
    /// The cache loads of a section do not share table entries, and each is replaced once.
    pub(crate) fn number_cache_entries(&mut self, caches: &[CacheProgram]) {
        for instruction in &self.instructions {
            let Instruction::LoadCacheValue {
                load_idx,
                cache_idx,
                ..
            } = *instruction
            else {
                continue;
            };
            let entries = &mut self.cache_load_resolved[load_idx as usize];
            for entry in entries.iter_mut() {
                *entry = caches[cache_idx as usize]
                    .place_of(*entry)
                    .expect("a cache computes each entry that is read");
            }
            self.cache_load_is_sequential[load_idx as usize] =
                is_sequential(entries.iter().copied());
        }
    }

    /// The values of all features of a section, for the instruction at `position` of its
    /// `stretches`. `table` returns an entry of the table that the instruction reads.
    fn columns<'a, T: Copy + 'a>(
        &self,
        stretches: &[Stretch],
        position: usize,
        table: impl Fn(usize) -> &'a [T],
    ) -> Vec<T> {
        let columns = stretches.iter().map(|stretch| {
            let instruction = self.instructions[stretch.instructions[position]];
            let entry = instruction
                .table_index()
                .expect("the instruction reads a table");
            &table(entry as usize)[stretch.features.clone()]
        });
        columns.collect::<Vec<_>>().concat()
    }

    /// Values per point of each temporal load.
    #[inline]
    pub fn load_dimensionality(&self) -> &[usize] {
        &self.load_dimensionality
    }

    /// Values per point of each static load.
    #[inline]
    pub fn static_load_dimensionality(&self) -> &[usize] {
        &self.static_load_dimensionality
    }

    /// The shape each temporal source must have, in the order of
    /// [`ByteCode::source_names`].
    ///
    /// It comes from the loads. The names a kernel is created with can lack a source
    /// that the graph reads.
    #[inline]
    pub fn source_requirements(&self) -> &[Option<SourceRequirement>] {
        &self.source_requirements
    }

    #[inline]
    pub fn static_source_requirements(&self) -> &[Option<SourceRequirement>] {
        &self.static_source_requirements
    }

    /// Add the source requirements of a cache.
    ///
    /// Only the main program of a kernel with caches is kept, and it must check the
    /// sources that a cache alone reads.
    ///
    /// # Errors
    /// [`SourceDeclarationConflict`] if the two programs declare a source differently.
    pub fn absorb_source_requirements(
        &mut self,
        other: &ByteCode,
    ) -> Result<(), SourceDeclarationConflict> {
        fn absorb(
            into: &mut Vec<Option<SourceRequirement>>,
            from: &[Option<SourceRequirement>],
            names: &[String],
        ) -> Result<(), SourceDeclarationConflict> {
            if into.len() < from.len() {
                into.resize(from.len(), None);
            }
            for (idx, (slot, extra)) in into.iter_mut().zip(from).enumerate() {
                let Some(extra) = extra else { continue };
                let name = names.get(idx).map_or("", String::as_str);
                *slot = Some(match *slot {
                    Some(existing) => existing.reconcile(*extra, name)?,
                    None => *extra,
                });
            }
            Ok(())
        }
        absorb(
            &mut self.source_requirements,
            &other.source_requirements,
            &self.source_names,
        )?;
        absorb(
            &mut self.static_source_requirements,
            &other.static_source_requirements,
            &self.static_source_names,
        )
    }

    #[inline]
    pub fn source_names(&self) -> &[String] {
        &self.source_names
    }

    #[inline]
    pub fn static_source_names(&self) -> &[String] {
        &self.static_source_names
    }

    pub fn instructions(&self) -> &[Instruction] {
        &self.instructions
    }

    #[inline]
    pub fn is_scalar_output(&self) -> bool {
        self.is_scalar_output
    }

    #[inline]
    pub fn load_resolved(&self) -> &[Vec<(usize, i32)>] {
        &self.load_resolved
    }

    #[inline]
    pub fn static_load_resolved(&self) -> &[Vec<usize>] {
        &self.static_load_resolved
    }

    #[inline]
    pub fn shift_resolved(&self) -> &[Vec<f64>] {
        &self.shift_resolved
    }

    #[inline]
    pub fn concat_select_resolved(&self) -> &[Vec<bool>] {
        &self.concat_select_resolved
    }

    #[inline]
    pub fn flatten_select_resolved(&self) -> &[Vec<bool>] {
        &self.flatten_select_resolved
    }

    #[inline]
    pub fn abs_select_resolved(&self) -> &[Vec<bool>] {
        &self.abs_select_resolved
    }

    #[inline]
    pub fn load_has_shift(&self) -> &[bool] {
        &self.load_has_shift
    }

    #[inline]
    pub fn load_is_sequential(&self) -> &[bool] {
        &self.load_is_sequential
    }

    #[inline]
    pub fn load_constant_shift(&self) -> &[Option<i32>] {
        &self.load_constant_shift
    }

    #[inline]
    pub fn cache_load_resolved(&self) -> &[Vec<usize>] {
        &self.cache_load_resolved
    }

    #[inline]
    pub fn cache_load_is_sequential(&self) -> &[bool] {
        &self.cache_load_is_sequential
    }

    #[inline]
    pub fn row_masks(&self) -> &[ResolvedRowMask] {
        &self.row_masks
    }
}

/// Append an entry to a table and return its index.
///
/// A section has at most the entries of its program, whose indices fit into a `u32`.
fn append<T>(table: &mut Vec<T>, entry: T) -> u32 {
    table.push(entry);
    (table.len() - 1) as u32
}

// ============================================================================
// Compilation context
// ============================================================================

/// A load.
#[derive(Clone)]
pub struct LoadInfo {
    /// Index of the source.
    pub source_idx: u32,
    pub source_indices: Vec<usize>,
    pub shifts: Vec<i32>,
    pub mapper: IndexMapper,
    /// Values per point: 1 for a scalar source, 2 for points and vectors.
    pub dimensionality: usize,
    /// Number of points the source is declared with. A load can read fewer.
    pub declared_cardinality: usize,
}

/// The shape a source must have, as the expression declares it.
///
/// An expression that selects two of seven keypoints still needs the array with
/// seven: index 3 of an array with four points is another keypoint. All
/// declarations of a name must agree.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SourceRequirement {
    /// Number of points.
    pub cardinality: usize,
    /// Values per point.
    pub dimensionality: usize,
}

impl SourceRequirement {
    /// The common requirement of the source `name`, or the difference between the two.
    fn reconcile(self, other: Self, name: &str) -> Result<Self, SourceDeclarationConflict> {
        let difference = if self.cardinality != other.cardinality {
            SourceDifference::Cardinality {
                established: self.cardinality,
                conflicting: other.cardinality,
            }
        } else if self.dimensionality != other.dimensionality {
            SourceDifference::Width {
                established: self.dimensionality,
                conflicting: other.dimensionality,
            }
        } else {
            return Ok(self);
        };
        Err(SourceDeclarationConflict {
            name: name.to_owned(),
            difference,
        })
    }
}

/// The difference between two declarations of a source. The sizes are those of the
/// first declaration and of the other one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SourceDifference {
    /// Number of points.
    Cardinality {
        established: usize,
        conflicting: usize,
    },
    /// Values per point.
    Width {
        established: usize,
        conflicting: usize,
    },
    /// Temporal in one place and static in the other.
    TimeAxis,
}

/// A source name that is declared in two ways in one expression, such as points and
/// scalars, seven points and four, or temporal and static.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceDeclarationConflict {
    /// Name of the source.
    pub name: String,
    pub difference: SourceDifference,
}

impl fmt::Display for SourceDeclarationConflict {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self { name, difference } = self;
        match difference {
            SourceDifference::Cardinality {
                established,
                conflicting,
            } => write!(
                f,
                "source '{name}' is declared with {established} point(s) in one place and \
                 {conflicting} in another. A source has one point count: declare it \
                 identically in both places, or give the two declarations different names."
            ),
            SourceDifference::Width {
                established,
                conflicting,
            } => write!(
                f,
                "source '{name}' is declared with {established} value(s) per point in one \
                 place and {conflicting} in another. A source has one kind of value: \
                 declare it identically in both places, or give the two declarations \
                 different names."
            ),
            SourceDifference::TimeAxis => write!(
                f,
                "source '{name}' is declared as temporal in one place and as static in \
                 another. A source is one of the two: declare it identically in both \
                 places, or give the two declarations different names."
            ),
        }
    }
}

impl std::error::Error for SourceDeclarationConflict {}

/// One requirement per source, `None` for a source that no load reads.
///
/// # Errors
/// [`SourceDeclarationConflict`] if two loads declare a source differently.
fn fold_source_requirements(
    loads: &[LoadInfo],
    source_names: &[String],
) -> Result<Vec<Option<SourceRequirement>>, SourceDeclarationConflict> {
    let mut slots: Vec<Option<SourceRequirement>> = vec![None; source_names.len()];
    for load in loads {
        let required = SourceRequirement {
            cardinality: load.declared_cardinality,
            dimensionality: load.dimensionality,
        };
        let idx = load.source_idx as usize;
        let Some(slot) = slots.get_mut(idx) else {
            continue;
        };
        *slot = Some(match *slot {
            Some(existing) => existing.reconcile(required, &source_names[idx])?,
            None => required,
        });
    }
    Ok(slots)
}

/// Refuse a name that is declared temporal and static.
///
/// [`InputData`](crate::input::InputData) accepts one source per name, and a kernel
/// that reads both could not be computed.
fn refuse_temporal_and_static(
    source_names: &[String],
    static_source_names: &[String],
) -> Result<(), SourceDeclarationConflict> {
    match source_names
        .iter()
        .find(|name| static_source_names.contains(name))
    {
        Some(name) => Err(SourceDeclarationConflict {
            name: name.clone(),
            difference: SourceDifference::TimeAxis,
        }),
        None => Ok(()),
    }
}

/// The time spans of a `divide_dt`.
#[derive(Clone)]
pub struct ShiftInfo {
    pub shifts: Vec<i32>,
    pub mapper: IndexMapper,
}

/// The select of a concatenation.
#[derive(Clone)]
pub struct ConcatSelectInfo {
    pub left_cardinality: usize,
}

/// The select of a flatten: x for an even k, y for an odd one.
#[derive(Clone)]
pub struct FlattenSelectInfo;

/// The select of an absolute value, with one entry per feature.
#[derive(Clone)]
pub struct AbsSelectInfo {
    pub mask: Vec<bool>,
}

/// A cache read.
#[derive(Clone)]
pub struct CacheLoadInfo {
    /// Index of the cache
    pub cache_idx: usize,
    /// Features of the cache
    pub source_indices: Vec<usize>,
    /// Where in the buffer each offset is. Empty for a static cache, whose one entry
    /// answers every offset.
    pub slot_map: Vec<CacheSlot>,
    /// The offsets that the cached expression reads, for all of its features together.
    /// See [`OpNode::CacheLoad`].
    pub body_reach: Reach,
    pub mapper: IndexMapper,
}

/// A row mask.
#[derive(Clone)]
pub struct RowMaskInfo {
    /// The fill of a boundary row. `None` is an open shift, whose boundary rows are
    /// NaN.
    pub fill: Option<FillMode>,
}

/// A read below a row mask. An inner mask is a read of the outer one, and what it
/// reads itself does not concern the outer one.
#[derive(Clone, Copy, Debug)]
enum MaskRead {
    /// A temporal load, by its index.
    Load(usize),
    /// A cache read, by its index.
    Cache(usize),
    /// A mask below this one, by its index.
    Mask(usize),
}

/// For each feature of a program, the timestamp that is computed and the offsets of its
/// reads outside of the row masks.
pub(crate) type FeatureReaches = Vec<Reach>;

/// A row mask, resolved per output feature.
#[derive(Clone, Debug)]
pub struct ResolvedRowMask {
    /// The fill of a boundary row.
    pub fill: Option<FillMode>,
    /// The offset each feature reads this mask at, from the row of the enclosing
    /// fill.
    pub offsets: Vec<i32>,
    /// The offsets the reads of each feature use, relative to its row.
    pub reaches: Vec<Reach>,
}

impl ResolvedRowMask {
    /// Whether an [`Instruction::EnterRowScope`] starts this mask.
    pub(crate) fn is_edge_fill(&self) -> bool {
        matches!(self.fill, Some(FillMode::Edge))
    }

    /// The offset, where all features share it.
    pub fn constant_offset(&self) -> Option<i32> {
        let first = *self.offsets.first()?;
        self.offsets
            .iter()
            .all(|offset| *offset == first)
            .then_some(first)
    }

    /// The reach, where all features share it.
    pub fn constant_reach(&self) -> Option<Reach> {
        let first = *self.reaches.first()?;
        self.reaches
            .iter()
            .all(|reach| *reach == first)
            .then_some(first)
    }
}

/// How a node maps the index k of its output feature to the feature of a child.
#[derive(Clone)]
pub enum KTransform {
    /// Left operand: k -> mapper.resolve(k).0
    Left(IndexMapper),
    /// Right operand: k -> mapper.resolve(k).1
    Right(IndexMapper),
    /// k -> mapper.resolve_unary(k)
    Remap(IndexMapper),
    /// Left side of a concatenation: k -> min(k, left_cardinality - 1). No result
    /// depends on what the clamped indices read.
    ConcatenateLeft { left_cardinality: usize },
    /// Right side of a concatenation: k -> max(0, k - left_cardinality).
    ConcatenateRight { left_cardinality: usize },
    /// k -> k / 2
    Flatten,
    /// A shift by several offsets, each for every feature: k -> k / size, at
    /// `offsets[k % size]`.
    OffsetProduct { size: usize, offsets: Vec<i32> },
    /// A shift by one offset per feature: k -> k, at `offsets[k]`.
    OffsetDiagonal { offsets: Vec<i32> },
    /// An edge fill: k -> k. The offsets below it count from the row it picks.
    RowScope,
}

impl KTransform {
    /// The feature of the child.
    pub fn apply(&self, k: usize) -> usize {
        match self {
            KTransform::Left(mapper) => mapper.resolve(k).0,
            KTransform::Right(mapper) => mapper.resolve(k).1,
            KTransform::Remap(mapper) => mapper.resolve_unary(k),
            KTransform::ConcatenateLeft { left_cardinality } => {
                k.min(left_cardinality.saturating_sub(1))
            }
            KTransform::ConcatenateRight { left_cardinality } => {
                k.saturating_sub(*left_cardinality)
            }
            KTransform::Flatten => k / 2,
            KTransform::OffsetProduct { size, .. } => k / size,
            KTransform::OffsetDiagonal { .. } => k,
            KTransform::RowScope => k,
        }
    }

    /// The time offset the node adds for the output feature `k`, the index before
    /// [`KTransform::apply`].
    ///
    /// Both lookups are in range. `size` is the number of offsets, and an
    /// element-wise shift has as many output features as offsets.
    pub fn offset(&self, k: usize) -> i32 {
        match self {
            KTransform::OffsetProduct { size, offsets } => offsets[k % size],
            KTransform::OffsetDiagonal { offsets } => offsets[k],
            _ => 0,
        }
    }
}

/// A table that an [`Instruction`] operand indexes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotKind {
    /// Temporal sources.
    Source,
    /// Static sources.
    StaticSource,
    /// Temporal loads.
    Load,
    /// Static loads.
    StaticLoad,
    /// Time spans of `divide_dt`.
    ShiftValue,
    /// Concatenate selects.
    ConcatSelect,
    /// Flatten selects.
    FlattenSelect,
    /// Absolute-value selects.
    AbsSelect,
    /// Cache loads.
    CacheLoad,
    /// Cache buffers.
    CacheBuffer,
    /// Row masks.
    RowMask,
}

impl SlotKind {
    /// Name for error messages.
    pub fn as_str(self) -> &'static str {
        match self {
            SlotKind::Source => "source names",
            SlotKind::StaticSource => "static source names",
            SlotKind::Load => "loads",
            SlotKind::StaticLoad => "static loads",
            SlotKind::ShiftValue => "shift values",
            SlotKind::ConcatSelect => "concatenate selects",
            SlotKind::FlattenSelect => "flatten selects",
            SlotKind::AbsSelect => "absolute-value selects",
            SlotKind::CacheLoad => "cache loads",
            SlotKind::CacheBuffer => "cache buffers",
            SlotKind::RowMask => "row masks",
        }
    }
}

impl fmt::Display for SlotKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// More entries in a table than a `u32` can index.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotOverflow {
    pub kind: SlotKind,
}

impl fmt::Display for SlotOverflow {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "too many {} in one compiled expression to index with {} bits",
            self.kind,
            u32::BITS
        )
    }
}

impl std::error::Error for SlotOverflow {}

/// A load whose mapper reads a feature that the load does not have.
///
/// No expression leads to it. The error shows that the lowering of a shift and the
/// number of its features disagree.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShiftArityMismatch {
    /// Name of the source.
    pub source: String,
    /// The offsets of the shift.
    pub offsets: Vec<i32>,
    /// Number of features of the load.
    pub available: usize,
    /// The first missing feature.
    pub requested: usize,
}

impl fmt::Display for ShiftArityMismatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self {
            source,
            offsets,
            available,
            requested,
        } = self;
        let plural = if *available == 1 { "" } else { "s" };
        write!(
            f,
            "The read of '{source}' that a shift by {offsets:?} was folded into \
             supplies {available} feature{plural}, but the shift's layout needs at \
             least {}. This is an inconsistency in this crate, not an error in the \
             expression. Please report the expression that produced it.",
            requested + 1
        )
    }
}

impl std::error::Error for ShiftArityMismatch {}

/// An error of the compilation to bytecode.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BytecodeError {
    /// More entries in a table than a `u32` can index.
    TooManySlots(SlotOverflow),
    UnresolvableShift(ShiftArityMismatch),
    UnmaterializedCacheOffset(UnmaterializedCacheOffset),
    SourceDeclarationConflict(SourceDeclarationConflict),
}

/// A cache read at a time offset that its buffer does not hold.
///
/// No expression leads to it. `compiler::cache_layouts` collects the offsets, and
/// this error shows that the two disagree.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnmaterializedCacheOffset {
    /// Index of the cache.
    pub cache_idx: usize,
    /// The offset of the read.
    pub offset: i32,
    /// The offsets the buffer holds.
    pub materialized: Vec<i32>,
}

impl fmt::Display for UnmaterializedCacheOffset {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "cache {} is read at offset {} but materializes {:?}",
            self.cache_idx, self.offset, self.materialized
        )
    }
}

impl From<SlotOverflow> for BytecodeError {
    fn from(overflow: SlotOverflow) -> Self {
        BytecodeError::TooManySlots(overflow)
    }
}

impl From<ShiftArityMismatch> for BytecodeError {
    fn from(mismatch: ShiftArityMismatch) -> Self {
        BytecodeError::UnresolvableShift(mismatch)
    }
}

impl From<UnmaterializedCacheOffset> for BytecodeError {
    fn from(missing: UnmaterializedCacheOffset) -> Self {
        BytecodeError::UnmaterializedCacheOffset(missing)
    }
}

impl From<SourceDeclarationConflict> for BytecodeError {
    fn from(conflict: SourceDeclarationConflict) -> Self {
        BytecodeError::SourceDeclarationConflict(conflict)
    }
}

/// Collects the instructions and what their tables are resolved from.
///
/// Every index comes from `next_slot_idx`, which records a table that outgrows
/// `u32`. Each `*_k_contexts` has the path from the root to the instruction.
pub struct CompileCtx {
    instructions: Vec<Instruction>,
    source_names: Vec<String>,
    source_idx_map: std::collections::HashMap<String, u32>,
    static_source_names: Vec<String>,
    static_source_idx_map: std::collections::HashMap<String, u32>,
    loads: Vec<LoadInfo>,
    static_loads: Vec<LoadInfo>,
    shift_values: Vec<ShiftInfo>,
    concat_selects: Vec<ConcatSelectInfo>,
    flatten_selects: Vec<FlattenSelectInfo>,
    load_k_contexts: Vec<Vec<KTransform>>,
    static_load_k_contexts: Vec<Vec<KTransform>>,
    shift_k_contexts: Vec<Vec<KTransform>>,
    concat_select_k_contexts: Vec<Vec<KTransform>>,
    flatten_select_k_contexts: Vec<Vec<KTransform>>,
    abs_selects: Vec<AbsSelectInfo>,
    abs_select_k_contexts: Vec<Vec<KTransform>>,
    cache_loads: Vec<CacheLoadInfo>,
    cache_load_k_contexts: Vec<Vec<KTransform>>,
    row_masks: Vec<RowMaskInfo>,
    row_mask_k_contexts: Vec<Vec<KTransform>>,
    /// The reads below each row mask
    row_mask_reads: Vec<Vec<MaskRead>>,
    /// The row masks around the current node, innermost last
    open_row_masks: Vec<usize>,
    /// The first table that outgrew `u32`
    overflow: Option<SlotKind>,
}

impl CompileCtx {
    pub fn new() -> Self {
        Self {
            instructions: Vec::new(),
            source_names: Vec::new(),
            source_idx_map: std::collections::HashMap::new(),
            static_source_names: Vec::new(),
            static_source_idx_map: std::collections::HashMap::new(),
            loads: Vec::new(),
            static_loads: Vec::new(),
            shift_values: Vec::new(),
            concat_selects: Vec::new(),
            flatten_selects: Vec::new(),
            load_k_contexts: Vec::new(),
            static_load_k_contexts: Vec::new(),
            shift_k_contexts: Vec::new(),
            concat_select_k_contexts: Vec::new(),
            flatten_select_k_contexts: Vec::new(),
            abs_selects: Vec::new(),
            abs_select_k_contexts: Vec::new(),
            cache_loads: Vec::new(),
            cache_load_k_contexts: Vec::new(),
            row_masks: Vec::new(),
            row_mask_k_contexts: Vec::new(),
            row_mask_reads: Vec::new(),
            open_row_masks: Vec::new(),
            overflow: None,
        }
    }

    /// A context with given indices for the sources, which all programs of a kernel with
    /// caches share.
    pub fn with_sources(
        source_idx_map: std::collections::HashMap<String, u32>,
        static_source_idx_map: std::collections::HashMap<String, u32>,
    ) -> Self {
        let source_names: Vec<String> = {
            let mut pairs: Vec<_> = source_idx_map.iter().collect();
            pairs.sort_by_key(|&(_, &idx)| idx);
            pairs.into_iter().map(|(name, _)| name.clone()).collect()
        };
        let static_source_names: Vec<String> = {
            let mut pairs: Vec<_> = static_source_idx_map.iter().collect();
            pairs.sort_by_key(|&(_, &idx)| idx);
            pairs.into_iter().map(|(name, _)| name.clone()).collect()
        };
        Self {
            instructions: Vec::new(),
            source_names,
            source_idx_map,
            static_source_names,
            static_source_idx_map,
            loads: Vec::new(),
            static_loads: Vec::new(),
            shift_values: Vec::new(),
            concat_selects: Vec::new(),
            flatten_selects: Vec::new(),
            load_k_contexts: Vec::new(),
            static_load_k_contexts: Vec::new(),
            shift_k_contexts: Vec::new(),
            concat_select_k_contexts: Vec::new(),
            flatten_select_k_contexts: Vec::new(),
            abs_selects: Vec::new(),
            abs_select_k_contexts: Vec::new(),
            cache_loads: Vec::new(),
            cache_load_k_contexts: Vec::new(),
            row_masks: Vec::new(),
            row_mask_k_contexts: Vec::new(),
            row_mask_reads: Vec::new(),
            open_row_masks: Vec::new(),
            overflow: None,
        }
    }

    /// The index of the next entry of a table with `len` entries. A table that is too
    /// long is recorded, see [`CompileCtx::overflow`].
    fn next_slot_idx(&mut self, len: usize, kind: SlotKind) -> u32 {
        match u32::try_from(len) {
            Ok(idx) => idx,
            Err(_) => {
                self.overflow.get_or_insert(kind);
                u32::MAX
            }
        }
    }

    /// The first table that outgrew `u32`.
    pub fn overflow(&self) -> Option<SlotOverflow> {
        self.overflow.map(|kind| SlotOverflow { kind })
    }

    /// The index of a cache buffer, which the kernel compiler numbers.
    pub fn cache_buffer_idx(&mut self, cache_idx: usize) -> u32 {
        self.next_slot_idx(cache_idx, SlotKind::CacheBuffer)
    }

    /// The index of a temporal source, new for a new name.
    pub fn get_source_idx(&mut self, name: &str) -> u32 {
        if let Some(&idx) = self.source_idx_map.get(name) {
            idx
        } else {
            let idx = self.next_slot_idx(self.source_names.len(), SlotKind::Source);
            self.source_names.push(name.to_string());
            self.source_idx_map.insert(name.to_string(), idx);
            idx
        }
    }

    /// The index of a static source, new for a new name.
    pub fn get_static_source_idx(&mut self, name: &str) -> u32 {
        if let Some(&idx) = self.static_source_idx_map.get(name) {
            idx
        } else {
            let idx = self.next_slot_idx(self.static_source_names.len(), SlotKind::StaticSource);
            self.static_source_names.push(name.to_string());
            self.static_source_idx_map.insert(name.to_string(), idx);
            idx
        }
    }

    pub fn add_load(&mut self, info: LoadInfo, k_context: &[KTransform]) -> u32 {
        let idx = self.next_slot_idx(self.loads.len(), SlotKind::Load);
        self.record_mask_read(MaskRead::Load(self.loads.len()));
        self.loads.push(info);
        self.load_k_contexts.push(k_context.to_vec());
        idx
    }

    pub fn add_static_load(&mut self, info: LoadInfo, k_context: &[KTransform]) -> u32 {
        let idx = self.next_slot_idx(self.static_loads.len(), SlotKind::StaticLoad);
        self.static_loads.push(info);
        self.static_load_k_contexts.push(k_context.to_vec());
        idx
    }

    pub fn add_shift_value(&mut self, info: ShiftInfo, k_context: &[KTransform]) -> u32 {
        let idx = self.next_slot_idx(self.shift_values.len(), SlotKind::ShiftValue);
        self.shift_values.push(info);
        self.shift_k_contexts.push(k_context.to_vec());
        idx
    }

    pub fn add_concat_select(&mut self, info: ConcatSelectInfo, k_context: &[KTransform]) -> u32 {
        let idx = self.next_slot_idx(self.concat_selects.len(), SlotKind::ConcatSelect);
        self.concat_selects.push(info);
        self.concat_select_k_contexts.push(k_context.to_vec());
        idx
    }

    pub fn add_flatten_select(&mut self, info: FlattenSelectInfo, k_context: &[KTransform]) -> u32 {
        let idx = self.next_slot_idx(self.flatten_selects.len(), SlotKind::FlattenSelect);
        self.flatten_selects.push(info);
        self.flatten_select_k_contexts.push(k_context.to_vec());
        idx
    }

    pub fn add_abs_select(&mut self, info: AbsSelectInfo, k_context: &[KTransform]) -> u32 {
        let idx = self.next_slot_idx(self.abs_selects.len(), SlotKind::AbsSelect);
        self.abs_selects.push(info);
        self.abs_select_k_contexts.push(k_context.to_vec());
        idx
    }

    pub fn add_cache_load(&mut self, info: CacheLoadInfo, k_context: &[KTransform]) -> u32 {
        let idx = self.next_slot_idx(self.cache_loads.len(), SlotKind::CacheLoad);
        self.record_mask_read(MaskRead::Cache(self.cache_loads.len()));
        self.cache_loads.push(info);
        self.cache_load_k_contexts.push(k_context.to_vec());
        idx
    }

    /// Add a row mask, before the enclosing mask is closed: it is a read of that mask.
    pub fn add_row_mask(&mut self, info: RowMaskInfo, k_context: &[KTransform]) -> u32 {
        let idx = self.next_slot_idx(self.row_masks.len(), SlotKind::RowMask);
        self.record_mask_read(MaskRead::Mask(self.row_masks.len()));
        self.row_masks.push(info);
        self.row_mask_k_contexts.push(k_context.to_vec());
        self.row_mask_reads.push(Vec::new());
        idx
    }

    /// Start a mask: the reads that follow belong to it.
    pub fn open_row_mask(&mut self, mask_idx: u32) {
        self.open_row_masks.push(mask_idx as usize);
    }

    /// End the innermost mask.
    pub fn close_row_mask(&mut self) {
        self.open_row_masks.pop();
    }

    /// Record a read of the innermost mask.
    ///
    /// The table has no entry after an overflow, which `finalize_bytecode` reports.
    fn record_mask_read(&mut self, read: MaskRead) {
        let Some(&mask_idx) = self.open_row_masks.last() else {
            return;
        };
        if let Some(reads) = self.row_mask_reads.get_mut(mask_idx) {
            reads.push(read);
        }
    }

    pub fn emit(&mut self, instr: Instruction) {
        self.instructions.push(instr);
    }
}

impl Default for CompileCtx {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// Bytecode Compiler
// ============================================================================

/// The feature an instruction reads for the output feature `k`.
fn apply_k_context(k: usize, context: &[KTransform]) -> usize {
    apply_k_context_with_offset(k, context).0
}

/// Whether the output feature `k` depends on a read under `context`. It depends on one
/// side of a concatenation.
fn feeds(k: usize, context: &[KTransform]) -> bool {
    let mut current = k;
    for transform in context {
        match transform {
            KTransform::ConcatenateLeft { left_cardinality } if current >= *left_cardinality => {
                return false;
            }
            KTransform::ConcatenateRight { left_cardinality } if current < *left_cardinality => {
                return false;
            }
            _ => {}
        }
        current = transform.apply(current);
    }
    true
}

/// The feature an instruction reads for the output feature `k`, and the sum of the
/// shifts above it.
///
/// The offset of a node is taken before the node divides the index. An edge fill
/// restarts the sum, and the offsets below it count from the row it picks.
fn apply_k_context_with_offset(k: usize, context: &[KTransform]) -> (usize, i32) {
    let mut current_k = k;
    let mut offset = 0i32;
    for transform in context {
        if matches!(transform, KTransform::RowScope) {
            offset = 0;
        }
        offset += transform.offset(current_k);
        current_k = transform.apply(current_k);
    }
    (current_k, offset)
}

/// The size of a program.
///
/// A sub-expression in a cache counts once, plus one load per reference. Any other
/// counts for each of its references. `kernel::slots::slot_counts_of` adds the
/// programs of a kernel.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SlotCounts {
    /// Instructions.
    pub instructions: usize,
    /// Temporal loads.
    pub loads: usize,
    /// Static loads.
    pub static_loads: usize,
    /// Cache loads.
    pub cache_loads: usize,
    /// Selects of concatenations, flattens and absolute values.
    pub selects: usize,
}

impl std::ops::Add for SlotCounts {
    type Output = SlotCounts;

    fn add(self, other: SlotCounts) -> SlotCounts {
        SlotCounts {
            instructions: self.instructions + other.instructions,
            loads: self.loads + other.loads,
            static_loads: self.static_loads + other.static_loads,
            cache_loads: self.cache_loads + other.cache_loads,
            selects: self.selects + other.selects,
        }
    }
}

/// Count what a tree compiles to, without the tables and the native code.
///
/// It emits all instructions, and takes long for a graph that expands.
///
/// # Errors
/// [`SlotOverflow`] if a table has more entries than a `u32` can index.
pub fn count_bytecode_slots(root: &OpNode) -> Result<SlotCounts, SlotOverflow> {
    let mut ctx = CompileCtx::new();
    let mut k_context = Vec::new();

    root.emit_bytecode(&mut ctx, &mut k_context);

    if let Some(overflow) = ctx.overflow() {
        return Err(overflow);
    }

    Ok(SlotCounts {
        instructions: ctx.instructions.len(),
        loads: ctx.loads.len(),
        static_loads: ctx.static_loads.len(),
        cache_loads: ctx.cache_loads.len(),
        selects: ctx.concat_selects.len() + ctx.flatten_selects.len() + ctx.abs_selects.len(),
    })
}

/// Compile a tree to bytecode.
///
/// # Errors
/// See [`BytecodeError`].
pub fn compile_bytecode(root: &OpNode, num_features: usize) -> Result<ByteCode, BytecodeError> {
    compile_bytecode_with_sources(root, num_features, Default::default(), Default::default())
}

/// Compile a tree to bytecode with given indices for the sources, which all programs
/// of a kernel with caches share.
///
/// # Errors
/// See [`BytecodeError`].
pub fn compile_bytecode_with_sources(
    root: &OpNode,
    num_features: usize,
    source_idx_map: std::collections::HashMap<String, u32>,
    static_source_idx_map: std::collections::HashMap<String, u32>,
) -> Result<ByteCode, BytecodeError> {
    let features = (0..num_features).collect();
    let program = emit_program(root, features, source_idx_map, static_source_idx_map)?;
    finalize_bytecode(program, &[])
}

/// A program of a kernel whose instructions are emitted. Its tables need the programs of the
/// caches that it reads.
pub(crate) struct Program {
    ctx: CompileCtx,
    is_scalar_output: bool,
    /// The features to compute, in ascending order. The tables have an entry for each.
    features: Vec<usize>,
    /// Entry of the cache buffer, for each cache load
    cache_load_resolved: Vec<Vec<usize>>,
}

/// The program of a cache, for the entries that a later program reads.
pub(crate) struct CacheProgram {
    /// The entries, in ascending order. Each has a place in the buffer.
    pub(crate) entries: Vec<usize>,
    /// It computes the entry `entries[k]` as the feature `k`.
    pub(crate) bytecode: ByteCode,
    /// The reach of each of the entries.
    pub(crate) reaches: FeatureReaches,
}

impl CacheProgram {
    /// The place of an entry in the buffer. An entry that nothing reads has none.
    fn place_of(&self, entry: usize) -> Option<usize> {
        self.entries.binary_search(&entry).ok()
    }

    fn reach_of(&self, entry: usize) -> Option<Reach> {
        self.place_of(entry).map(|place| self.reaches[place])
    }
}

/// The error of a load that reads a missing feature.
fn shift_arity_mismatch(
    ctx: &CompileCtx,
    load_idx: usize,
    load_info: &LoadInfo,
    requested: usize,
) -> ShiftArityMismatch {
    let source = ctx
        .instructions
        .iter()
        .find_map(|instruction| match instruction {
            Instruction::LoadValue {
                load_idx: emitted,
                source_idx,
                ..
            } if *emitted as usize == load_idx => ctx.source_names.get(*source_idx as usize),
            _ => None,
        })
        .cloned()
        .unwrap_or_default();

    ShiftArityMismatch {
        source,
        offsets: load_info.shifts.clone(),
        available: load_info.source_indices.len(),
        requested,
    }
}

/// Whether the feature k reads the entry k, for all features.
fn is_sequential(entries: impl IntoIterator<Item = usize>) -> bool {
    entries.into_iter().enumerate().all(|(k, entry)| entry == k)
}

/// Whether a load has a shift other than zero.
fn has_shift(reads: &[(usize, i32)]) -> bool {
    reads.iter().any(|(_, shift)| *shift != 0)
}

/// The shift of a load where all features share it.
fn constant_shift(reads: &[(usize, i32)]) -> Option<i32> {
    let (_, first) = *reads.first()?;
    reads
        .iter()
        .all(|(_, shift)| *shift == first)
        .then_some(first)
}

impl Program {
    /// The cache loads: the cache, whether it contains scalars, and the entry of each feature.
    pub(crate) fn cache_loads(&self) -> impl Iterator<Item = (usize, bool, &[usize])> {
        self.ctx.instructions.iter().filter_map(|instruction| {
            let Instruction::LoadCacheValue {
                load_idx,
                cache_idx,
                is_scalar,
            } = *instruction
            else {
                return None;
            };
            let entries = &self.cache_load_resolved[load_idx as usize];
            Some((cache_idx as usize, is_scalar, &entries[..]))
        })
    }

    /// The caches and the entries that the features depend on. A feature depends on one
    /// operand of a concatenation, and the loads of the other one do not count.
    pub(crate) fn cache_reads(&self) -> impl Iterator<Item = (usize, usize)> {
        let loads = self.ctx.cache_loads.iter();
        let contexts = self.ctx.cache_load_k_contexts.iter();
        let loads = loads.zip(contexts).zip(&self.cache_load_resolved);
        loads.flat_map(|((load, context), entries)| {
            let reads = self.features.iter().zip(entries);
            let reads = reads.filter(|(k, _)| feeds(**k, context));
            reads.map(|(_, entry)| (load.cache_idx, *entry))
        })
    }
}

/// Emit the instructions of a tree, for these `features`. The source indices are as in
/// [`compile_bytecode_with_sources`].
///
/// # Errors
/// See [`BytecodeError`].
pub(crate) fn emit_program(
    root: &OpNode,
    features: Vec<usize>,
    source_idx_map: std::collections::HashMap<String, u32>,
    static_source_idx_map: std::collections::HashMap<String, u32>,
) -> Result<Program, BytecodeError> {
    let mut ctx = CompileCtx::with_sources(source_idx_map, static_source_idx_map);
    root.emit_bytecode(&mut ctx, &mut Vec::new());
    // The indices are wrong after an overflow.
    if let Some(overflow) = ctx.overflow() {
        return Err(overflow.into());
    }
    let cache_load_resolved = resolve_cache_loads(&ctx, &features)?;
    Ok(Program {
        ctx,
        is_scalar_output: root.is_scalar_output(),
        features,
        cache_load_resolved,
    })
}

/// Resolve the tables of a cache. `caches` are those before it.
///
/// # Errors
/// See [`BytecodeError`].
pub(crate) fn finalize_cache(
    program: Program,
    caches: &[CacheProgram],
) -> Result<CacheProgram, BytecodeError> {
    let entries = program.features.clone();
    let bytecode = finalize_bytecode(program, caches)?;
    Ok(CacheProgram {
        reaches: bytecode.reaches(entries.len(), caches),
        entries,
        bytecode,
    })
}

/// Resolve the tables.
///
/// # Errors
/// See [`BytecodeError`].
pub(crate) fn finalize_bytecode(
    program: Program,
    caches: &[CacheProgram],
) -> Result<ByteCode, BytecodeError> {
    let Program { ctx, features, .. } = &program;

    // A mapper stays within both tables. The check turns a lowering that breaks
    // this into an error.
    let load_resolved: Vec<Vec<(usize, i32)>> = ctx
        .loads
        .iter()
        .zip(ctx.load_k_contexts.iter())
        .enumerate()
        .map(|(load_idx, (load_info, k_ctx))| {
            features
                .iter()
                .map(|&k| {
                    let (local_k, axis_offset) = apply_k_context_with_offset(k, k_ctx);
                    let (src_k, shift_k) = load_info.mapper.resolve(local_k);
                    let n_idx = *load_info
                        .source_indices
                        .get(src_k)
                        .ok_or_else(|| shift_arity_mismatch(ctx, load_idx, load_info, src_k))?;
                    let shift = load_info.shifts[shift_k] + axis_offset;
                    Ok((n_idx, shift))
                })
                .collect::<Result<Vec<_>, ShiftArityMismatch>>()
        })
        .collect::<Result<Vec<_>, _>>()?;

    // No shift widens a static load, and its mapper stays within
    // `source_indices`. The same is true of a cache load.
    let static_load_resolved: Vec<Vec<usize>> = ctx
        .static_loads
        .iter()
        .zip(ctx.static_load_k_contexts.iter())
        .map(|(load_info, k_ctx)| {
            features
                .iter()
                .map(|&k| {
                    let local_k = apply_k_context(k, k_ctx);
                    let (src_k, _) = load_info.mapper.resolve(local_k);
                    load_info.source_indices[src_k]
                })
                .collect()
        })
        .collect();

    let row_masks = resolve_row_masks(&program, &load_resolved, caches);
    let cache_load_is_sequential: Vec<bool> = program
        .cache_load_resolved
        .iter()
        .map(|entries| is_sequential(entries.iter().copied()))
        .collect();

    let shift_resolved: Vec<Vec<f64>> = ctx
        .shift_values
        .iter()
        .zip(ctx.shift_k_contexts.iter())
        .map(|(shift_info, k_ctx)| {
            features
                .iter()
                .map(|&k| {
                    let local_k = apply_k_context(k, k_ctx);
                    let (_, shift_k) = shift_info.mapper.resolve(local_k);
                    shift_info.shifts[shift_k].abs() as f64
                })
                .collect()
        })
        .collect();

    let concat_select_resolved: Vec<Vec<bool>> = ctx
        .concat_selects
        .iter()
        .zip(ctx.concat_select_k_contexts.iter())
        .map(|(select_info, k_ctx)| {
            features
                .iter()
                .map(|&k| {
                    let transformed_k = apply_k_context(k, k_ctx);
                    transformed_k < select_info.left_cardinality
                })
                .collect()
        })
        .collect();

    let flatten_select_resolved: Vec<Vec<bool>> = ctx
        .flatten_selects
        .iter()
        .zip(ctx.flatten_select_k_contexts.iter())
        .map(|(_, k_ctx)| {
            features
                .iter()
                .map(|&k| {
                    let transformed_k = apply_k_context(k, k_ctx);
                    transformed_k.is_multiple_of(2)
                })
                .collect()
        })
        .collect();

    let abs_select_resolved: Vec<Vec<bool>> = ctx
        .abs_selects
        .iter()
        .zip(ctx.abs_select_k_contexts.iter())
        .map(|(abs_info, k_ctx)| {
            features
                .iter()
                .map(|&k| {
                    let transformed_k = apply_k_context(k, k_ctx);
                    abs_info.mask.get(transformed_k).copied().unwrap_or(false)
                })
                .collect()
        })
        .collect();

    let load_has_shift: Vec<bool> = load_resolved.iter().map(|reads| has_shift(reads)).collect();
    let load_is_sequential: Vec<bool> = load_resolved
        .iter()
        .map(|reads| is_sequential(reads.iter().map(|(n_idx, _)| *n_idx)))
        .collect();
    let load_constant_shift: Vec<Option<i32>> = load_resolved
        .iter()
        .map(|reads| constant_shift(reads))
        .collect();

    let load_dimensionality: Vec<usize> =
        ctx.loads.iter().map(|load| load.dimensionality).collect();
    let static_load_dimensionality: Vec<usize> = ctx
        .static_loads
        .iter()
        .map(|load| load.dimensionality)
        .collect();
    let source_requirements = fold_source_requirements(&ctx.loads, &ctx.source_names)?;
    let static_source_requirements =
        fold_source_requirements(&ctx.static_loads, &ctx.static_source_names)?;
    refuse_temporal_and_static(&ctx.source_names, &ctx.static_source_names)?;

    Ok(ByteCode::new(
        program.ctx.instructions,
        program.ctx.source_names,
        program.ctx.static_source_names,
        load_resolved,
        static_load_resolved,
        shift_resolved,
        concat_select_resolved,
        flatten_select_resolved,
        abs_select_resolved,
        program.cache_load_resolved,
        cache_load_is_sequential,
        row_masks,
        load_has_shift,
        load_is_sequential,
        load_constant_shift,
        load_dimensionality,
        static_load_dimensionality,
        source_requirements,
        static_source_requirements,
        program.is_scalar_output,
    ))
}

/// The row masks, with the reach of each feature. `load_resolved` has the temporal loads.
fn resolve_row_masks(
    program: &Program,
    load_resolved: &[Vec<(usize, i32)>],
    caches: &[CacheProgram],
) -> Vec<ResolvedRowMask> {
    let Program { ctx, features, .. } = program;
    // The offset between a mask and the fill around it.
    let mask_offsets: Vec<Vec<i32>> = ctx
        .row_mask_k_contexts
        .iter()
        .map(|k_ctx| {
            features
                .iter()
                .map(|&k| apply_k_context_with_offset(k, k_ctx).1)
                .collect()
        })
        .collect();
    // The offsets that a read uses for the feature `k`, or `None` where the feature does not
    // depend on the read. The entry of `k` in each table is at `column`.
    let read_reach = |read: MaskRead, column: usize, k: usize| {
        let context = match read {
            MaskRead::Load(idx) => &ctx.load_k_contexts[idx],
            MaskRead::Cache(idx) => &ctx.cache_load_k_contexts[idx],
            MaskRead::Mask(idx) => &ctx.row_mask_k_contexts[idx],
        };
        feeds(k, context).then(|| match read {
            MaskRead::Load(idx) => Reach::ROW.shifted_by(&[load_resolved[idx][column].1]),
            MaskRead::Mask(idx) => Reach::ROW.shifted_by(&[mask_offsets[idx][column]]),
            MaskRead::Cache(idx) => {
                let load = &ctx.cache_loads[idx];
                match caches.get(load.cache_idx) {
                    Some(cache) => cache
                        .reach_of(program.cache_load_resolved[idx][column])
                        .expect("a cache computes each entry that is read"),
                    // A program that is compiled without its caches.
                    None => {
                        let (_, offset) = apply_k_context_with_offset(k, context);
                        load.body_reach.shifted_by(&[offset])
                    }
                }
            }
        })
    };
    let masks = ctx.row_masks.iter().zip(&ctx.row_mask_reads);
    masks
        .zip(&mask_offsets)
        .map(|((mask, reads), offsets)| {
            let reaches = features.iter().enumerate().map(|(column, &k)| {
                // The reads below an edge fill count from the row it picks, those below
                // another mask from the row of the enclosing fill.
                let own = match mask.fill {
                    Some(FillMode::Edge) => 0,
                    _ => offsets[column],
                };
                reads
                    .iter()
                    .filter_map(|read| read_reach(*read, column, k))
                    .fold(Reach::ROW, |reach, read| {
                        reach.union(read.shifted_by(&[-own]))
                    })
                    .spanning_the_row()
            });
            ResolvedRowMask {
                fill: mask.fill,
                offsets: offsets.clone(),
                reaches: reaches.collect(),
            }
        })
        .collect()
}

/// The entry of the cache buffer that each of the `features` reads, for each cache load.
fn resolve_cache_loads(
    ctx: &CompileCtx,
    features: &[usize],
) -> Result<Vec<Vec<usize>>, UnmaterializedCacheOffset> {
    // A cache buffer contains a single timestamp, with an entry for each offset the
    // cache is read at. The slot map has the place of an offset, and the read is at
    // `addend + feature * stride`.
    ctx.cache_loads
        .iter()
        .zip(ctx.cache_load_k_contexts.iter())
        .map(|(load_info, k_ctx)| {
            features
                .iter()
                .map(|&k| {
                    let (local_k, axis_offset) = apply_k_context_with_offset(k, k_ctx);
                    let (src_k, _) = load_info.mapper.resolve(local_k);
                    let feature = load_info.source_indices[src_k];
                    if load_info.slot_map.is_empty() {
                        return Ok(feature);
                    }
                    let slot = load_info
                        .slot_map
                        .iter()
                        .find(|slot| slot.offset == axis_offset)
                        .ok_or_else(|| UnmaterializedCacheOffset {
                            cache_idx: load_info.cache_idx,
                            offset: axis_offset,
                            materialized: load_info
                                .slot_map
                                .iter()
                                .map(|slot| slot.offset)
                                .collect(),
                        })?;
                    Ok(slot.addend + feature * slot.stride)
                })
                .collect::<Result<Vec<_>, UnmaterializedCacheOffset>>()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg(target_pointer_width = "64")]
    fn slot_index_past_operand_width_is_reported_not_wrapped() {
        let mut ctx = CompileCtx::new();

        let idx = ctx.cache_buffer_idx(u32::MAX as usize + 1);

        assert_eq!(idx, u32::MAX, "must not wrap onto an addressable slot");
        assert_eq!(
            ctx.overflow(),
            Some(SlotOverflow {
                kind: SlotKind::CacheBuffer
            }),
        );
    }

    #[test]
    fn counted_slots_match_what_compiling_actually_emits() {
        let pose = OpNode::load(
            "pose",
            (0..4).collect(),
            vec![0; 4],
            IndexMapper::identity(),
            2,
            4,
        );
        let other = OpNode::load(
            "pose",
            (0..4).collect(),
            vec![0; 4],
            IndexMapper::identity(),
            2,
            4,
        );
        let node = OpNode::binary_vec(OpType::Sub, pose, other, IndexMapper::identity());

        let counts = count_bytecode_slots(&node).expect("count");
        let bytecode = compile_bytecode(&node, 4).expect("compile");

        assert_eq!(counts.instructions, bytecode.instructions().len());
        assert_eq!(counts.loads, bytecode.load_resolved().len());
        assert_eq!(counts.static_loads, bytecode.static_load_resolved().len());
        assert_eq!(counts.cache_loads, bytecode.cache_load_resolved().len());
        assert_eq!(
            counts.selects,
            bytecode.concat_select_resolved().len()
                + bytecode.flatten_select_resolved().len()
                + bytecode.abs_select_resolved().len(),
        );
    }

    #[test]
    fn slot_index_within_operand_width_is_not_an_overflow() {
        let mut ctx = CompileCtx::new();

        assert_eq!(ctx.cache_buffer_idx(7), 7);
        assert_eq!(ctx.overflow(), None);
    }

    #[test]
    fn test_ktransform_left() {
        let mapper = IndexMapper::cross(IndexMapper::identity(), IndexMapper::identity(), 3);
        let transform = KTransform::Left(mapper);
        // k -> (k / 3, k % 3)
        assert_eq!(transform.apply(0), 0);
        assert_eq!(transform.apply(2), 0);
        assert_eq!(transform.apply(3), 1);
        assert_eq!(transform.apply(5), 1);
    }

    #[test]
    fn test_ktransform_right() {
        let mapper = IndexMapper::cross(IndexMapper::identity(), IndexMapper::identity(), 3);
        let transform = KTransform::Right(mapper);
        // k -> (k / 3, k % 3)
        assert_eq!(transform.apply(0), 0);
        assert_eq!(transform.apply(1), 1);
        assert_eq!(transform.apply(2), 2);
        assert_eq!(transform.apply(3), 0);
        assert_eq!(transform.apply(5), 2);
    }

    #[test]
    fn test_ktransform_remap_gather() {
        let transform = KTransform::Remap(IndexMapper::gather(vec![5, 3, 1]));
        assert_eq!(transform.apply(0), 5);
        assert_eq!(transform.apply(1), 3);
        assert_eq!(transform.apply(2), 1);
    }

    #[test]
    fn test_ktransform_remap_identity() {
        let transform = KTransform::Remap(IndexMapper::identity());
        assert_eq!(transform.apply(0), 0);
        assert_eq!(transform.apply(5), 5);
        assert_eq!(transform.apply(99), 99);
    }

    #[test]
    fn test_ktransform_remap_broadcast_zero() {
        let transform = KTransform::Remap(IndexMapper::broadcast_zero());
        assert_eq!(transform.apply(0), 0);
        assert_eq!(transform.apply(5), 0);
        assert_eq!(transform.apply(99), 0);
    }

    #[test]
    fn test_cache_load_phase2c_resolution() {
        let node = OpNode::cache_load(
            0,
            vec![10, 20, 30],
            vec![],
            Reach::ROW,
            IndexMapper::identity(),
            1,
        );
        let bytecode = compile_bytecode(&node, 3).unwrap();

        assert_eq!(bytecode.cache_load_resolved().len(), 1);
        assert_eq!(bytecode.cache_load_resolved()[0], vec![10, 20, 30]);

        assert!(!bytecode.cache_load_is_sequential()[0]);
    }

    #[test]
    fn test_cache_load_sequential_detection() {
        let node = OpNode::cache_load(
            0,
            vec![0, 1, 2],
            vec![],
            Reach::ROW,
            IndexMapper::identity(),
            1,
        );
        let bytecode = compile_bytecode(&node, 3).unwrap();

        assert_eq!(bytecode.cache_load_resolved()[0], vec![0, 1, 2]);
        assert!(bytecode.cache_load_is_sequential()[0]);
    }

    #[test]
    fn test_cache_load_with_remap() {
        let inner = OpNode::cache_load(
            0,
            vec![10, 20, 30],
            vec![],
            Reach::ROW,
            IndexMapper::identity(),
            1,
        );
        let node = OpNode::remap(inner, IndexMapper::gather(vec![2, 0]));
        let bytecode = compile_bytecode(&node, 2).unwrap();

        // k=0 -> remap -> inner k=2 -> source_indices[2] = 30
        // k=1 -> remap -> inner k=0 -> source_indices[0] = 10
        assert_eq!(bytecode.cache_load_resolved()[0], vec![30, 10]);
        assert!(!bytecode.cache_load_is_sequential()[0]);
    }

    #[test]
    fn test_add_cache_load_returns_sequential_indices() {
        let mut ctx = CompileCtx::new();
        let info1 = CacheLoadInfo {
            cache_idx: 0,
            source_indices: vec![0],
            slot_map: vec![],
            body_reach: Reach::ROW,
            mapper: IndexMapper::identity(),
        };
        let info2 = CacheLoadInfo {
            cache_idx: 1,
            source_indices: vec![0, 1],
            slot_map: vec![],
            body_reach: Reach::ROW,
            mapper: IndexMapper::identity(),
        };
        let idx1 = ctx.add_cache_load(info1, &[]);
        let idx2 = ctx.add_cache_load(info2, &[]);
        assert_eq!(idx1, 0);
        assert_eq!(idx2, 1);
    }

    #[test]
    fn an_offset_product_divides_the_index_and_selects_an_offset() {
        let frame = KTransform::OffsetProduct {
            size: 2,
            offsets: vec![-1, -2],
        };
        // k = feature * 2 + offset_index
        assert_eq!((frame.apply(0), frame.offset(0)), (0, -1));
        assert_eq!((frame.apply(1), frame.offset(1)), (0, -2));
        assert_eq!((frame.apply(2), frame.offset(2)), (1, -1));
        assert_eq!((frame.apply(5), frame.offset(5)), (2, -2));
    }

    #[test]
    fn an_offset_diagonal_keeps_the_index_and_pairs_one_offset_per_feature() {
        let frame = KTransform::OffsetDiagonal {
            offsets: vec![-1, -3, -5],
        };
        for k in 0..3 {
            assert_eq!(frame.apply(k), k, "the diagonal does not move the index");
        }
        assert_eq!(frame.offset(0), -1);
        assert_eq!(frame.offset(1), -3);
        assert_eq!(frame.offset(2), -5);
    }

    #[test]
    fn every_other_transform_contributes_no_offset() {
        for frame in [
            KTransform::Flatten,
            KTransform::Remap(IndexMapper::gather(vec![2, 0, 1])),
            KTransform::ConcatenateLeft {
                left_cardinality: 2,
            },
            KTransform::ConcatenateRight {
                left_cardinality: 2,
            },
        ] {
            assert_eq!(frame.offset(0), 0);
            assert_eq!(frame.offset(1), 0);
        }
    }

    #[test]
    fn stacked_offset_frames_divide_twice_and_sum_their_offsets() {
        // The parent varies slowest, and the offsets are added.
        let context = vec![
            KTransform::OffsetProduct {
                size: 2,
                offsets: vec![-10, -20],
            },
            KTransform::OffsetProduct {
                size: 2,
                offsets: vec![-1, -2],
            },
        ];
        let resolved: Vec<(usize, i32)> = (0..8)
            .map(|k| apply_k_context_with_offset(k, &context))
            .collect();
        assert_eq!(
            resolved,
            vec![
                (0, -11),
                (0, -21),
                (0, -12),
                (0, -22),
                (1, -11),
                (1, -21),
                (1, -12),
                (1, -22),
            ]
        );
    }

    #[test]
    fn the_offset_is_read_before_the_frame_divides_the_index() {
        // Taken after the divide it would be offsets[(k / 2) % 2].
        let context = vec![KTransform::OffsetProduct {
            size: 2,
            offsets: vec![-1, -2],
        }];
        assert_eq!(apply_k_context_with_offset(3, &context), (1, -2));
    }
}
