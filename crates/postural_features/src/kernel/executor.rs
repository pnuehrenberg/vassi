//! Kernel executor: JIT-compiled execution over time dimension.

use ndarray::{Array2, Array3, ArrayView, Axis, CowArray, Dimension, Ix2, Ix3};
use rayon::prelude::*;

use std::collections::HashMap;
use std::sync::Arc;

use crate::input::InputData;
use crate::logical::LogicalNode;
use crate::logical::names;
use crate::physical::{
    ByteCode, CacheProgram, Instruction, OpNode, Program, SlotKind, SlotOverflow,
    SourceRequirement, emit_program, finalize_bytecode, finalize_cache,
};

use super::compiler::{CompiledExpression, CompiledNode};

use super::jit::{JitCompiler, JitContext, JitError, JitKernel, SourceStrides};

/// Number a kernel's sources for the shared source-index maps, in the order of their
/// `names`. A name that is given twice has one number.
///
/// The index becomes a bytecode operand, so a count past the operand width is
/// an error rather than a wrap that would alias two sources onto one slot.
fn number_sources(
    names: &[String],
    kind: SlotKind,
) -> Result<std::collections::HashMap<String, u32>, JitError> {
    let mut numbers = std::collections::HashMap::new();
    for name in names {
        let next = u32::try_from(numbers.len()).map_err(|_| SlotOverflow { kind })?;
        numbers.entry(name.clone()).or_insert(next);
    }
    Ok(numbers)
}

// ============================================================================
// Source access
// ============================================================================

/// Borrow a source whose values of one point are neighbors in memory, and copy
/// any other.
///
/// The compiled code takes the strides of the time and point axes and reads
/// the values of a point from consecutive addresses.
fn with_adjacent_values<D: Dimension>(source: ArrayView<'_, f64, D>) -> CowArray<'_, f64, D> {
    let values = Axis(source.ndim() - 1);
    if source.len_of(values) == 1 || source.stride_of(values) == 1 {
        source.into()
    } else {
        source.as_standard_layout().into_owned().into()
    }
}

/// Data prepared for JIT static source access.
///
/// `source_ptrs` points into `sources`.
struct StaticSourceData<'a> {
    #[allow(dead_code)]
    sources: Vec<CowArray<'a, f64, Ix2>>,
    /// Address of each source.
    source_ptrs: Vec<*const f64>,
    /// Stride of the point axis of each source, in bytes.
    strides: Vec<usize>,
}

// ============================================================================
// ComputeError
// ============================================================================

/// Error that can occur during kernel computation.
#[derive(Debug, Clone)]
pub enum ComputeError {
    /// A required temporal data source was not provided in the InputData.
    MissingSource {
        /// The name of the missing source.
        name: String,
        /// All required source names for this kernel.
        required: Vec<String>,
    },
    /// A required static data source was not provided in the InputData.
    MissingStaticSource {
        /// The name of the missing static source.
        name: String,
        /// All required static source names for this kernel.
        required: Vec<String>,
    },
    /// An index in `at` is past the end of the input.
    InvalidIndex {
        /// The out-of-range index.
        index: usize,
        /// The number of timestamps in the input.
        t_len: usize,
    },
    /// The pre-allocated output array has the wrong shape.
    ShapeMismatch {
        expected: Vec<usize>,
        actual: Vec<usize>,
    },
    /// The pre-allocated output array is not C-contiguous (standard layout).
    NonContiguousOutput,
    /// A source array carries a different number of values per point than the
    /// expression reading it declared.
    SourceWidthMismatch {
        /// The name of the source.
        name: String,
        /// Values per point the expression reads.
        expected: usize,
        /// Values per point the array carries.
        actual: usize,
    },
    /// A source array carries a different number of points than the
    /// expression reading it declares.
    SourceCardinalityMismatch {
        /// The name of the source.
        name: String,
        /// Points the expression declares.
        required: usize,
        /// Points the array carries.
        actual: usize,
    },
}

impl std::fmt::Display for ComputeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ComputeError::MissingSource { name, required } => {
                write!(
                    f,
                    "Missing required source '{name}'. Required sources: {required:?}"
                )
            }
            ComputeError::MissingStaticSource { name, required } => {
                write!(
                    f,
                    "Missing required static source '{name}'. Required static sources: {required:?}"
                )
            }
            ComputeError::InvalidIndex { index, t_len } => {
                write!(
                    f,
                    "index {index} in 'at' is out of range for an input with {t_len} timestamps"
                )
            }
            ComputeError::ShapeMismatch { expected, actual } => {
                write!(
                    f,
                    "Output shape mismatch: expected {expected:?}, got {actual:?}"
                )
            }
            ComputeError::SourceWidthMismatch {
                name,
                expected,
                actual,
            } => {
                write!(
                    f,
                    "Source '{name}' has the wrong number of values per point: the array has \
                     {actual}, and the expression declares {expected}. A Point or Vector \
                     needs an array of the shape (T, N, 2) and a Scalar one of the shape \
                     (T, N), for T timestamps and N features. For a static source, leave out T"
                )
            }
            ComputeError::SourceCardinalityMismatch {
                name,
                required,
                actual,
            } => {
                write!(
                    f,
                    "Source '{name}' has the wrong number of points or features: the array \
                     has {actual}, and the expression declares {required}"
                )
            }
            ComputeError::NonContiguousOutput => {
                write!(f, "Output array must be C-contiguous (standard layout)")
            }
        }
    }
}

impl std::error::Error for ComputeError {}

/// Derive feature names from an optional AST.
///
/// Shared implementation for `Kernel::names()` and `StaticKernel::names()`.
fn derive_names_from_ast(
    ast: &Option<Arc<LogicalNode>>,
    depth: Option<usize>,
    max_args: usize,
    max_reduce_args: usize,
) -> Result<Vec<String>, String> {
    match ast.as_ref() {
        None => Ok(Vec::new()),
        Some(ast) => match depth {
            Some(0) => names::derive_names(ast, max_args, max_reduce_args),
            Some(n) => names::derive_names_at_depth(ast, n, max_args, max_reduce_args),
            None => names::derive_expanded_names(ast, max_args, max_reduce_args),
        },
    }
}

// ============================================================================
// Programs
// ============================================================================

/// Compile the caches of an expression, each for the entries that a later program reads, and
/// the main program.
///
/// # Errors
/// See [`BytecodeError`](crate::physical::BytecodeError) and [`collect_reads`].
fn compile_programs(
    compiled: &CompiledExpression,
    source_idx_map: &HashMap<String, u32>,
    static_source_idx_map: &HashMap<String, u32>,
) -> Result<(Vec<CacheProgram>, ByteCode), JitError> {
    let emit = |node: &CompiledNode, features| {
        emit_program(
            &node.op_node,
            features,
            source_idx_map.clone(),
            static_source_idx_map.clone(),
        )
    };
    let cache_kernels = compiled.cache_kernels.iter();
    let nodes: Vec<&CompiledNode> = cache_kernels.map(|cache| &cache.compiled).collect();

    // From the main program to the first cache: the entries of each cache that something
    // reads.
    let mut read = vec![Vec::new(); nodes.len()];
    let main = emit(&compiled.main, (0..compiled.main.cardinality).collect())?;
    collect_reads(&main, &nodes, &mut read)?;
    let mut programs = Vec::with_capacity(nodes.len());
    while let Some(mut entries) = read.pop() {
        entries.sort_unstable();
        entries.dedup();
        let program = emit(nodes[read.len()], entries)?;
        collect_reads(&program, &nodes, &mut read)?;
        programs.push(program);
    }

    // From the first cache to the main program: the tables. A row mask needs the reaches of
    // the caches that it reads.
    let mut caches = Vec::with_capacity(nodes.len());
    while let Some(program) = programs.pop() {
        caches.push(finalize_cache(program, &caches)?);
    }
    let main = finalize_bytecode(main, &caches)?;
    Ok((caches, main))
}

/// Add the entries that `program` reads to `read`, the lists of the caches before it.
///
/// # Errors
/// [`JitError::Codegen`] for a load that does not fit its cache, one of the `nodes`. Only
/// nodes that the builder did not make have one.
fn collect_reads(
    program: &Program,
    nodes: &[&CompiledNode],
    read: &mut [Vec<usize>],
) -> Result<(), JitError> {
    for (cache, is_scalar, entries) in program.cache_loads() {
        if cache >= read.len() || nodes[cache].op_node.is_scalar_output() != is_scalar {
            return Err(JitError::Codegen(format!(
                "the cache {cache} is computed after its reader or has another number of \
                 values per feature"
            )));
        }
        check_entries(entries.iter().copied(), "cache", nodes[cache].cardinality)?;
    }
    for (cache, entry) in program.cache_reads() {
        read[cache].push(entry);
    }
    Ok(())
}

/// Refuse programs that the compiled code would run outside of its arrays.
///
/// The expressions of the builder pass. A caller can also make a kernel from other nodes,
/// or with another width. [`collect_reads`] checks the loads of the caches.
fn check_programs(
    caches: &[CacheProgram],
    main: &ByteCode,
    dimensionality: usize,
) -> Result<(), JitError> {
    let refuse = |reason: String| Err(JitError::Codegen(reason));
    let points_of =
        |source: Option<SourceRequirement>| source.map_or(0, |source| source.cardinality);

    let width = if main.is_scalar_output() { 1 } else { 2 };
    if dimensionality != width {
        return refuse(format!(
            "{dimensionality} values per feature are requested, and the expression has {width}"
        ));
    }
    for program in caches.iter().map(|cache| &cache.bytecode).chain([main]) {
        // The programs share the arrays of the sources, which follow the names of `main`.
        if !main.source_names().starts_with(program.source_names())
            || !main
                .static_source_names()
                .starts_with(program.static_source_names())
        {
            return refuse("a cache reads a source that the names of the sources lack".into());
        }
        for instruction in program.instructions() {
            match *instruction {
                Instruction::LoadValue {
                    load_idx,
                    source_idx,
                } => check_entries(
                    program.load_resolved()[load_idx as usize]
                        .iter()
                        .map(|(point, _)| *point),
                    "source",
                    points_of(program.source_requirements()[source_idx as usize]),
                )?,
                Instruction::LoadStaticValue {
                    load_idx,
                    source_idx,
                } => check_entries(
                    program.static_load_resolved()[load_idx as usize]
                        .iter()
                        .copied(),
                    "source",
                    points_of(program.static_source_requirements()[source_idx as usize]),
                )?,
                _ => {}
            }
        }
    }
    Ok(())
}

/// Refuse a load of an entry that a source or a cache with `len` entries does not have.
fn check_entries(
    mut entries: impl Iterator<Item = usize>,
    array: &str,
    len: usize,
) -> Result<(), JitError> {
    match entries.find(|entry| *entry >= len) {
        Some(entry) => Err(JitError::Codegen(format!(
            "a load reads the entry {entry} of a {array} with {len}"
        ))),
        None => Ok(()),
    }
}

// ============================================================================
// BaseKernel
// ============================================================================

/// What `Kernel` (temporal) and `StaticKernel` share: the compiled code, its
/// bytecode and the shape of the output.
pub struct BaseKernel {
    jit_kernel: JitKernel,
    /// Bytecode of the main expression, with its resolved index tables.
    bytecode: ByteCode,
    /// Number of output features
    num_features: usize,
    /// Output dimensionality (1 for scalar, 2 for vector)
    dimensionality: usize,
}

impl std::fmt::Debug for BaseKernel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BaseKernel")
            .field("bytecode", &self.bytecode)
            .field("num_features", &self.num_features)
            .field("dimensionality", &self.dimensionality)
            .finish()
    }
}

impl BaseKernel {
    /// Compile a tree of `OpNode`s to bytecode and then to native code.
    pub fn new(root: OpNode, num_features: usize, dimensionality: usize) -> Result<Self, JitError> {
        let compiled = CompiledExpression {
            cache_kernels: vec![],
            main: CompiledNode {
                op_node: root,
                cardinality: num_features,
                dimensionality,
            },
        };
        Self::with_caches(compiled, HashMap::new(), HashMap::new())
    }

    /// Compile the caches and the main expression of `compiled` into one native
    /// function.
    fn with_caches(
        compiled: CompiledExpression,
        source_idx_map: HashMap<String, u32>,
        static_source_idx_map: HashMap<String, u32>,
    ) -> Result<Self, JitError> {
        let (caches, mut bytecode) =
            compile_programs(&compiled, &source_idx_map, &static_source_idx_map)?;
        // Only the main bytecode is kept. It takes over what the caches read, and
        // `validate_sources` checks a source that is read inside a cache alone.
        for cache in &caches {
            bytecode.absorb_source_requirements(&cache.bytecode)?;
        }
        let num_features = compiled.main.cardinality;
        let dimensionality = compiled.main.dimensionality;
        check_programs(&caches, &bytecode, dimensionality)?;
        let jit_kernel = JitCompiler::new()?.compile(&caches, &bytecode, num_features)?;
        Ok(Self {
            jit_kernel,
            bytecode,
            num_features,
            dimensionality,
        })
    }

    /// Refuse a kernel that reads a temporal source. The names of the main program
    /// include those of the caches, see `check_programs`.
    fn without_time(self) -> Result<Self, JitError> {
        match self.bytecode.source_names().first() {
            Some(name) => Err(JitError::Codegen(format!(
                "a static kernel reads the temporal source '{name}'"
            ))),
            None => Ok(self),
        }
    }

    /// Get the number of output features
    pub fn num_features(&self) -> usize {
        self.num_features
    }

    /// Get the output dimensionality
    pub fn dimensionality(&self) -> usize {
        self.dimensionality
    }

    /// Get reference to the bytecode (for debugging/testing).
    pub fn bytecode(&self) -> &ByteCode {
        &self.bytecode
    }

    /// Check every source this kernel reads against the array supplied for it.
    ///
    /// The compiled code trusts the declared point count and the values per
    /// point, and reads outside an array that differs.
    ///
    /// The names come from the bytecode. A source that the graph reads and the
    /// required-source list omits is reported here, where `resolve_sources`
    /// would panic.
    fn validate_sources(&self, inputs: &InputData) -> Result<(), ComputeError> {
        for (name, required) in self
            .bytecode
            .source_names()
            .iter()
            .zip(self.bytecode.source_requirements())
        {
            let Some(view) = inputs.get(name) else {
                return Err(ComputeError::MissingSource {
                    name: name.clone(),
                    required: self.bytecode.source_names().to_vec(),
                });
            };
            Self::check_source(name, required, view.shape()[1], view.shape()[2])?;
        }
        for (name, required) in self
            .bytecode
            .static_source_names()
            .iter()
            .zip(self.bytecode.static_source_requirements())
        {
            let Some(view) = inputs.get_static(name) else {
                return Err(ComputeError::MissingStaticSource {
                    name: name.clone(),
                    required: self.bytecode.static_source_names().to_vec(),
                });
            };
            Self::check_source(name, required, view.shape()[0], view.shape()[1])?;
        }
        Ok(())
    }

    /// Check one supplied array against what its declaration demands.
    ///
    /// A source no load reads imposes nothing, so it passes whatever it holds.
    fn check_source(
        name: &str,
        required: &Option<SourceRequirement>,
        points: usize,
        width: usize,
    ) -> Result<(), ComputeError> {
        let Some(required) = required else {
            return Ok(());
        };
        if width != required.dimensionality {
            return Err(ComputeError::SourceWidthMismatch {
                name: name.to_string(),
                expected: required.dimensionality,
                actual: width,
            });
        }
        if points != required.cardinality {
            return Err(ComputeError::SourceCardinalityMismatch {
                name: name.to_string(),
                required: required.cardinality,
                actual: points,
            });
        }
        Ok(())
    }

    /// Collect the addresses and strides of the static sources.
    fn prepare_static_sources<'a>(&self, inputs: &InputData<'a>) -> StaticSourceData<'a> {
        let sources: Vec<CowArray<'a, f64, Ix2>> = inputs
            .resolve_static_sources(self.bytecode.static_source_names())
            .expect("missing required static source")
            .into_iter()
            .map(with_adjacent_values)
            .collect();

        let source_ptrs: Vec<*const f64> = sources.iter().map(|arr| arr.as_ptr()).collect();

        let strides: Vec<usize> = sources
            .iter()
            .map(|arr| (arr.strides()[0] * std::mem::size_of::<f64>() as isize) as usize)
            .collect();

        StaticSourceData {
            sources,
            source_ptrs,
            strides,
        }
    }
}

// ============================================================================
// dispatch_parallel
// ============================================================================

/// Call `f` for every row of the output, in parallel over the rows.
///
/// Row `i` is the timestamp `at[i]`, or `i` without `at`. The rows that a thread computes
/// one after another share a state from `new_state`.
fn dispatch_parallel<S>(
    result: &mut ndarray::ArrayViewMut3<'_, f64>,
    at: Option<&[usize]>,
    new_state: impl Fn() -> S + Sync + Send,
    f: impl Fn(&mut S, usize, &mut ndarray::ArrayViewMut2<f64>) + Sync + Send,
) {
    match at {
        None => {
            result
                .axis_iter_mut(Axis(0))
                .into_par_iter()
                .enumerate()
                .for_each_init(new_state, |state, (t, mut slice)| f(state, t, &mut slice));
        }
        Some(indices) => {
            result
                .axis_iter_mut(Axis(0))
                .into_par_iter()
                .zip(indices.par_iter())
                .for_each_init(new_state, |state, (mut slice, &t)| f(state, t, &mut slice));
        }
    }
}

// ============================================================================
// Kernel
// ============================================================================

/// Compiled kernel for temporal data.
///
/// It runs once per timestamp, in parallel over the timestamps, and computes several
/// features at once.
pub struct Kernel {
    base: BaseKernel,
    /// Required temporal source names
    required_sources: Vec<String>,
    /// Required static source names
    required_static_sources: Vec<String>,
    /// Expression the names come from. None for a kernel made from `OpNode`s.
    ast: Option<Arc<LogicalNode>>,
}

impl std::fmt::Debug for Kernel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Kernel")
            .field("base", &self.base)
            .field("required_sources", &self.required_sources)
            .field("required_static_sources", &self.required_static_sources)
            .field("has_ast", &self.ast.is_some())
            .finish()
    }
}

impl Kernel {
    /// Compile a tree of `OpNode`s to bytecode and then to native code.
    pub fn new(
        root: OpNode,
        num_features: usize,
        dimensionality: usize,
        required_sources: Vec<String>,
        required_static_sources: Vec<String>,
    ) -> Result<Self, JitError> {
        let base = BaseKernel::new(root, num_features, dimensionality)?;

        Ok(Self {
            base,
            required_sources,
            required_static_sources,
            ast: None,
        })
    }

    /// Create a kernel with an attached AST for name derivation.
    pub fn new_with_ast(
        root: OpNode,
        num_features: usize,
        dimensionality: usize,
        required_sources: Vec<String>,
        required_static_sources: Vec<String>,
        ast: Arc<LogicalNode>,
    ) -> Result<Self, JitError> {
        let base = BaseKernel::new(root, num_features, dimensionality)?;

        Ok(Self {
            base,
            required_sources,
            required_static_sources,
            ast: Some(ast),
        })
    }

    /// Compile an expression with caches into one native function.
    ///
    /// # Arguments
    /// * `compiled` - Result of `compile_with_caches()`: the caches and the main
    ///   expression
    /// * `required_sources` - Names of required temporal data sources
    /// * `required_static_sources` - Names of required static data sources
    ///
    /// # Errors
    /// Returns `JitError` if JIT compilation fails.
    pub fn with_caches(
        compiled: CompiledExpression,
        required_sources: Vec<String>,
        required_static_sources: Vec<String>,
    ) -> Result<Self, JitError> {
        let source_idx_map = number_sources(&required_sources, SlotKind::Source)?;
        let static_source_idx_map =
            number_sources(&required_static_sources, SlotKind::StaticSource)?;

        let base = BaseKernel::with_caches(compiled, source_idx_map, static_source_idx_map)?;

        Ok(Self {
            base,
            required_sources,
            required_static_sources,
            ast: None,
        })
    }

    /// Create a kernel with caches and an attached AST for name derivation.
    pub fn with_caches_and_ast(
        compiled: CompiledExpression,
        required_sources: Vec<String>,
        required_static_sources: Vec<String>,
        ast: Arc<LogicalNode>,
    ) -> Result<Self, JitError> {
        let source_idx_map = number_sources(&required_sources, SlotKind::Source)?;
        let static_source_idx_map =
            number_sources(&required_static_sources, SlotKind::StaticSource)?;

        let base = BaseKernel::with_caches(compiled, source_idx_map, static_source_idx_map)?;

        Ok(Self {
            base,
            required_sources,
            required_static_sources,
            ast: Some(ast),
        })
    }

    /// Get the required temporal source names
    pub fn required_sources(&self) -> &[String] {
        &self.required_sources
    }

    /// Get the required static source names
    pub fn required_static_sources(&self) -> &[String] {
        &self.required_static_sources
    }

    /// Compute the features of every timestamp, or of those in `at`.
    ///
    /// # Arguments
    /// * `inputs` - InputData containing named input arrays
    /// * `at` - Indices of the timestamps to compute. Row `i` of the output is
    ///   the timestamp `at[i]`. `None` computes all of them.
    ///
    /// # Returns
    /// * `Ok(Array3<f64>)` - Output array of shape (T, num_features, dimensionality),
    ///   where T is `at.len()`, or the input length without `at`.
    ///
    /// # Errors
    /// Returns `ComputeError::MissingSource` or `ComputeError::MissingStaticSource`
    /// if a required source is not provided in inputs.
    /// Returns `ComputeError::SourceWidthMismatch` or
    /// `ComputeError::SourceCardinalityMismatch` if a source array does not
    /// carry exactly the point count and the values per point the expression
    /// reading it declares.
    /// Returns `ComputeError::InvalidIndex` if any index in `at` is out of range.
    pub fn compute(
        &self,
        inputs: &InputData,
        at: Option<&[usize]>,
    ) -> Result<Array3<f64>, ComputeError> {
        let t_len = inputs.t_len();
        let out_len = at.map_or(t_len, |idx| idx.len());
        let mut result =
            Array3::<f64>::zeros((out_len, self.base.num_features, self.base.dimensionality));
        self.compute_into(inputs, at, &mut result.view_mut())?;
        Ok(result)
    }

    /// Check that every source this kernel reads is supplied as declared.
    pub(crate) fn check_sources(&self, inputs: &InputData) -> Result<(), ComputeError> {
        for source in &self.required_sources {
            if inputs.get(source).is_none() {
                return Err(ComputeError::MissingSource {
                    name: source.clone(),
                    required: self.required_sources.clone(),
                });
            }
        }

        for source in &self.required_static_sources {
            if inputs.get_static(source).is_none() {
                return Err(ComputeError::MissingStaticSource {
                    name: source.clone(),
                    required: self.required_static_sources.clone(),
                });
            }
        }

        self.base.validate_sources(inputs)
    }

    /// Compute the features into an existing array.
    ///
    /// # Arguments
    /// * `inputs` - InputData containing named input arrays
    /// * `at` - Indices of the timestamps to compute, as in [`compute`](Self::compute)
    /// * `output` - C-contiguous array of the shape
    ///   `[out_len, num_features, dimensionality]`
    ///
    /// # Errors
    /// Returns `ComputeError::ShapeMismatch` if `output` has the wrong shape.
    /// Returns `ComputeError::NonContiguousOutput` if `output` is not C-contiguous.
    /// Returns the errors of [`compute`](Self::compute) otherwise.
    pub fn compute_into(
        &self,
        inputs: &InputData,
        at: Option<&[usize]>,
        output: &mut ndarray::ArrayViewMut3<'_, f64>,
    ) -> Result<(), ComputeError> {
        self.check_sources(inputs)?;

        let t_len = inputs.t_len();
        if let Some(indices) = at {
            for &idx in indices {
                if idx >= t_len {
                    return Err(ComputeError::InvalidIndex { index: idx, t_len });
                }
            }
        }

        let n_feats = self.base.num_features;
        let dim = self.base.dimensionality;
        let out_len = at.map_or(t_len, |idx| idx.len());
        let expected = [out_len, n_feats, dim];
        let actual = output.shape();
        if actual != expected {
            return Err(ComputeError::ShapeMismatch {
                expected: expected.to_vec(),
                actual: actual.to_vec(),
            });
        }

        // The compiled code writes the features of a timestamp to consecutive addresses.
        if !output.is_standard_layout() {
            return Err(ComputeError::NonContiguousOutput);
        }

        let resolved_sources: Vec<CowArray<f64, Ix3>> = inputs
            .resolve_sources(self.base.bytecode.source_names())
            .expect("missing required source")
            .into_iter()
            .map(with_adjacent_values)
            .collect();

        let source_ptrs: Vec<*const f64> =
            resolved_sources.iter().map(|arr| arr.as_ptr()).collect();
        let source_strides: Vec<SourceStrides> = resolved_sources
            .iter()
            .map(|arr| {
                let strides = arr.strides();
                SourceStrides {
                    t_stride: (strides[0] * std::mem::size_of::<f64>() as isize) as usize,
                    n_stride: (strides[1] * std::mem::size_of::<f64>() as isize) as usize,
                }
            })
            .collect();

        let static_data = self.base.prepare_static_sources(inputs);

        // The closure holds these addresses as numbers, and the compiler sees no
        // borrow: the arrays must live until `dispatch_parallel` returns.
        let source_ptrs_ptr = source_ptrs.as_ptr() as usize;
        let source_strides_ptr = source_strides.as_ptr() as usize;
        let static_source_ptrs_ptr = static_data.source_ptrs.as_ptr() as usize;
        let static_source_strides_ptr = static_data.strides.as_ptr() as usize;

        let jit_kernel = &self.base.jit_kernel;
        let new_state = || {
            // SAFETY: the arrays live until `dispatch_parallel` returns.
            let ctx = unsafe {
                JitContext::new(
                    source_ptrs_ptr as *const *const f64,
                    t_len,
                    source_strides_ptr as *const SourceStrides,
                    static_source_ptrs_ptr as *const *const f64,
                    static_source_strides_ptr as *const usize,
                )
            };
            (ctx, jit_kernel.cache_buffer())
        };
        dispatch_parallel(output, at, new_state, |(ctx, cache_values), t, slice| {
            ctx.t = t;
            // SAFETY: `check_programs` accepted the reads and the width of the values, and
            // `check_sources` the shapes of the arrays. `cache_values` is the buffer of this
            // kernel, and `slice` a row of `output`, whose shape and layout are checked above.
            unsafe { jit_kernel.execute_all(ctx, cache_values, slice.as_mut_ptr()) };
        });

        Ok(())
    }

    /// Get the number of output features
    pub fn num_features(&self) -> usize {
        self.base.num_features()
    }

    /// Get the output dimensionality
    pub fn dimensionality(&self) -> usize {
        self.base.dimensionality()
    }

    /// Get the expected output shape for given input length
    pub fn output_shape(&self, t_len: usize) -> (usize, usize, usize) {
        (t_len, self.base.num_features, self.base.dimensionality)
    }

    /// Derive the names of the features.
    ///
    /// `depth` is the number of defined names to look into, and `None` spells out
    /// the whole expression. `max_args` limits the inputs listed for a defined
    /// name, and `max_reduce_args` the features listed for a reduction.
    ///
    /// Returns an empty vec for a kernel made without its expression.
    pub fn names(
        &self,
        depth: Option<usize>,
        max_args: usize,
        max_reduce_args: usize,
    ) -> Result<Vec<String>, String> {
        derive_names_from_ast(&self.ast, depth, max_args, max_reduce_args)
    }

    /// The graph this kernel was built with. `build_kernel` keeps the one the
    /// caller wrote, and names cannot tell it from the rewritten one.
    #[cfg(test)]
    pub(crate) fn ast(&self) -> Option<&Arc<LogicalNode>> {
        self.ast.as_ref()
    }

    /// Instructions times lanes, over all batches of a timestamp.
    #[cfg(test)]
    pub(crate) fn evaluated_values(&self) -> usize {
        self.base.jit_kernel.evaluated_values
    }

    /// Get reference to the bytecode (for debugging/testing).
    pub fn bytecode(&self) -> &ByteCode {
        self.base.bytecode()
    }
}

// ============================================================================
// StaticKernel
// ============================================================================

/// Compiled kernel for static data. Its output has no time axis.
pub struct StaticKernel {
    base: BaseKernel,
    /// Required static source names
    required_static_sources: Vec<String>,
    /// Expression the names come from. None for a kernel made from `OpNode`s.
    ast: Option<Arc<LogicalNode>>,
}

impl std::fmt::Debug for StaticKernel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StaticKernel")
            .field("base", &self.base)
            .field("required_static_sources", &self.required_static_sources)
            .field("has_ast", &self.ast.is_some())
            .finish()
    }
}

impl StaticKernel {
    /// Compile a tree of `OpNode`s to bytecode and then to native code.
    pub fn new(
        root: OpNode,
        num_features: usize,
        dimensionality: usize,
        required_static_sources: Vec<String>,
    ) -> Result<Self, JitError> {
        let base = BaseKernel::new(root, num_features, dimensionality)?.without_time()?;

        Ok(Self {
            base,
            required_static_sources,
            ast: None,
        })
    }

    /// Create a static kernel with an attached AST for name derivation.
    pub fn new_with_ast(
        root: OpNode,
        num_features: usize,
        dimensionality: usize,
        required_static_sources: Vec<String>,
        ast: Arc<LogicalNode>,
    ) -> Result<Self, JitError> {
        let base = BaseKernel::new(root, num_features, dimensionality)?.without_time()?;

        Ok(Self {
            base,
            required_static_sources,
            ast: Some(ast),
        })
    }

    /// Compile an expression with caches into one native function.
    ///
    /// # Arguments
    /// * `compiled` - Result of `compile_with_caches()`: the caches and the main
    ///   expression
    /// * `required_static_sources` - Names of required static data sources
    ///
    /// # Errors
    /// Returns `JitError` if JIT compilation fails.
    pub fn with_caches(
        compiled: CompiledExpression,
        required_static_sources: Vec<String>,
    ) -> Result<Self, JitError> {
        let source_idx_map = std::collections::HashMap::new();
        let static_source_idx_map =
            number_sources(&required_static_sources, SlotKind::StaticSource)?;

        let base = BaseKernel::with_caches(compiled, source_idx_map, static_source_idx_map)?
            .without_time()?;

        Ok(Self {
            base,
            required_static_sources,
            ast: None,
        })
    }

    /// Create a static kernel with caches and an attached AST for name derivation.
    pub fn with_caches_and_ast(
        compiled: CompiledExpression,
        required_static_sources: Vec<String>,
        ast: Arc<LogicalNode>,
    ) -> Result<Self, JitError> {
        let source_idx_map = std::collections::HashMap::new();
        let static_source_idx_map =
            number_sources(&required_static_sources, SlotKind::StaticSource)?;

        let base = BaseKernel::with_caches(compiled, source_idx_map, static_source_idx_map)?
            .without_time()?;

        Ok(Self {
            base,
            required_static_sources,
            ast: Some(ast),
        })
    }

    /// Get the required static source names
    pub fn required_static_sources(&self) -> &[String] {
        &self.required_static_sources
    }

    /// Compute the features.
    ///
    /// # Arguments
    /// * `inputs` - InputData containing named input arrays
    ///
    /// # Returns
    /// * `Ok(Array2<f64>)` - Output array of shape (num_features, dimensionality)
    ///
    /// # Errors
    /// Returns `ComputeError::MissingStaticSource` if a required static source
    /// is not provided in inputs.
    /// Returns `ComputeError::SourceWidthMismatch` or
    /// `ComputeError::SourceCardinalityMismatch` if a static source array does
    /// not carry exactly the point count and the values per point the
    /// expression reading it declares.
    pub fn compute(&self, inputs: &InputData) -> Result<Array2<f64>, ComputeError> {
        for source in &self.required_static_sources {
            if inputs.get_static(source).is_none() {
                return Err(ComputeError::MissingStaticSource {
                    name: source.clone(),
                    required: self.required_static_sources.clone(),
                });
            }
        }

        self.base.validate_sources(inputs)?;

        let static_data = self.base.prepare_static_sources(inputs);

        let n_feats = self.base.num_features;
        let dim = self.base.dimensionality;

        let mut result = Array2::<f64>::zeros((n_feats, dim));

        // SAFETY: `without_time` refused temporal sources, and `check_programs` accepted the
        // reads and the width of the values. `validate_sources` accepted the shapes of the
        // arrays, which live until the end of this function. The values of the caches are
        // written to the buffer of this kernel.
        unsafe {
            let mut ctx = JitContext::new(
                std::ptr::null(),
                1,
                std::ptr::null(),
                static_data.source_ptrs.as_ptr(),
                static_data.strides.as_ptr(),
            );
            let jit_kernel = &self.base.jit_kernel;
            jit_kernel.execute_all(
                &mut ctx,
                &mut jit_kernel.cache_buffer(),
                result.as_mut_ptr(),
            );
        }

        Ok(result)
    }

    /// Get the number of output features
    pub fn num_features(&self) -> usize {
        self.base.num_features()
    }

    /// Get the output dimensionality
    pub fn dimensionality(&self) -> usize {
        self.base.dimensionality()
    }

    /// Get the expected output shape
    pub fn output_shape(&self) -> (usize, usize) {
        (self.base.num_features, self.base.dimensionality)
    }

    /// Derive the names of the features.
    ///
    /// `depth` is the number of defined names to look into, and `None` spells out
    /// the whole expression. `max_args` limits the inputs listed for a defined
    /// name, and `max_reduce_args` the features listed for a reduction.
    ///
    /// Returns an empty vec for a kernel made without its expression.
    pub fn names(
        &self,
        depth: Option<usize>,
        max_args: usize,
        max_reduce_args: usize,
    ) -> Result<Vec<String>, String> {
        derive_names_from_ast(&self.ast, depth, max_args, max_reduce_args)
    }

    /// The graph this kernel was built with, see [`Kernel::ast`].
    #[cfg(test)]
    pub(crate) fn ast(&self) -> Option<&Arc<LogicalNode>> {
        self.ast.as_ref()
    }

    /// Get reference to the bytecode (for debugging/testing).
    pub fn bytecode(&self) -> &ByteCode {
        self.base.bytecode()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builder::{ExprBuilder, StaticPoint, concatenate};
    use crate::kernel::{CompileContext, compile_with_caches};
    use crate::logical::ReduceOp;
    use crate::physical::IndexMapper;
    use crate::primitives::{FillMode, OpType};
    use crate::types::Scalar;
    use approx::assert_relative_eq;
    use ndarray::ShapeBuilder;
    use ndarray::array;

    fn make_test_data() -> Array3<f64> {
        array![
            [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [3.0, 4.0]],
            [[1.0, 1.0], [2.0, 1.0], [1.0, 2.0], [4.0, 5.0]],
            [[2.0, 2.0], [3.0, 2.0], [2.0, 3.0], [5.0, 6.0]],
            [[3.0, 3.0], [4.0, 3.0], [3.0, 4.0], [6.0, 7.0]],
            [[4.0, 4.0], [5.0, 4.0], [4.0, 5.0], [7.0, 8.0]],
        ]
    }

    fn make_inputs(data: &Array3<f64>) -> InputData<'_> {
        InputData::new().add("pose", data.view()).unwrap()
    }

    fn single_shift_mapper() -> IndexMapper {
        IndexMapper::cross(IndexMapper::identity(), IndexMapper::broadcast_zero(), 1)
    }

    #[test]
    fn test_kernel_load_single_point() {
        let data = make_test_data();
        let inputs = make_inputs(&data);
        let root = OpNode::load("pose", vec![0], vec![0], single_shift_mapper(), 2, 4);
        let kernel = Kernel::new(root, 1, 2, vec!["pose".to_string()], vec![]).unwrap();

        let result = kernel.compute(&inputs, None).unwrap();

        assert_eq!(result.shape(), &[5, 1, 2]);

        assert_eq!(result[[0, 0, 0]], 0.0);
        assert_eq!(result[[0, 0, 1]], 0.0);
        assert_eq!(result[[2, 0, 0]], 2.0);
        assert_eq!(result[[2, 0, 1]], 2.0);
    }

    #[test]
    fn test_kernel_load_multiple_points() {
        let data = make_test_data();
        let inputs = make_inputs(&data);
        let root = OpNode::load("pose", vec![0, 1, 2], vec![0], single_shift_mapper(), 2, 4);
        let kernel = Kernel::new(root, 3, 2, vec!["pose".to_string()], vec![]).unwrap();

        let result = kernel.compute(&inputs, None).unwrap();

        assert_eq!(result.shape(), &[5, 3, 2]);

        // t=0, k=0 (point 0): (0, 0)
        assert_eq!(result[[0, 0, 0]], 0.0);
        assert_eq!(result[[0, 0, 1]], 0.0);

        // t=0, k=1 (point 1): (1, 0)
        assert_eq!(result[[0, 1, 0]], 1.0);
        assert_eq!(result[[0, 1, 1]], 0.0);
    }

    #[test]
    fn test_kernel_displacement() {
        let data = make_test_data();
        let inputs = make_inputs(&data);
        // Displacement from point 0 to point 1
        let from = OpNode::load("pose", vec![0], vec![0], single_shift_mapper(), 2, 4);
        let to = OpNode::load("pose", vec![1], vec![0], single_shift_mapper(), 2, 4);
        let root = OpNode::displacement(from, to, IndexMapper::identity());
        let kernel = Kernel::new(root, 1, 2, vec!["pose".to_string()], vec![]).unwrap();

        let result = kernel.compute(&inputs, None).unwrap();

        assert_eq!(result.shape(), &[5, 1, 2]);

        // t=0: (1,0) - (0,0) = (1, 0)
        assert_eq!(result[[0, 0, 0]], 1.0);
        assert_eq!(result[[0, 0, 1]], 0.0);
    }

    #[test]
    fn test_kernel_magnitude() {
        let data = make_test_data();
        let inputs = make_inputs(&data);
        // Point 3 at t=0 is (3, 4), magnitude = 5
        let load = OpNode::load("pose", vec![3], vec![0], single_shift_mapper(), 2, 4);
        let root = OpNode::magnitude(load);
        let kernel = Kernel::new(root, 1, 1, vec!["pose".to_string()], vec![]).unwrap();

        let result = kernel.compute(&inputs, None).unwrap();

        assert_eq!(result.shape(), &[5, 1, 1]);
        assert_relative_eq!(result[[0, 0, 0]], 5.0);

        // t=1: (4, 5), magnitude = sqrt(41)
        assert_relative_eq!(result[[1, 0, 0]], (41.0_f64).sqrt());
    }

    /// An edge fill over a single lag: row 0 cannot read t = -1, so it copies
    /// row 1, whose read is t = 0.
    #[test]
    fn test_kernel_shift_edge_padding() {
        let data = make_test_data();
        let inputs = make_inputs(&data);
        let load = OpNode::load("pose", vec![0], vec![-1], single_shift_mapper(), 2, 4);
        let root = OpNode::row_mask(load, Some(FillMode::Edge));
        let kernel = Kernel::new(root, 1, 2, vec!["pose".to_string()], vec![]).unwrap();

        let result = kernel.compute(&inputs, None).unwrap();

        // t=0 is a boundary row and copies t=1, which reads t=0
        assert_eq!(result[[0, 0, 0]], 0.0);
        assert_eq!(result[[0, 0, 1]], 0.0);

        // t=1 with shift=-1 reads t=0
        assert_eq!(result[[1, 0, 0]], 0.0);
        assert_eq!(result[[1, 0, 1]], 0.0);

        // t=2 with shift=-1 reads t=1
        assert_eq!(result[[2, 0, 0]], 1.0);
        assert_eq!(result[[2, 0, 1]], 1.0);
    }

    /// An edge fill covers a whole expression. The mask spans the two offsets
    /// the displacement reads, so row 0 copies row 1; a fill applied to each
    /// read on its way in would subtract a timestamp from itself.
    #[test]
    fn test_kernel_velocity() {
        let data = make_test_data();
        let inputs = make_inputs(&data);
        // velocity = magnitude(current - previous)
        let current = OpNode::load("pose", vec![0], vec![0], single_shift_mapper(), 2, 4);
        let previous = OpNode::load("pose", vec![0], vec![-1], single_shift_mapper(), 2, 4);
        let displacement = OpNode::displacement(previous, current, IndexMapper::identity());
        let root = OpNode::row_mask(OpNode::magnitude(displacement), Some(FillMode::Edge));
        let kernel = Kernel::new(root, 1, 1, vec!["pose".to_string()], vec![]).unwrap();

        let result = kernel.compute(&inputs, None).unwrap();

        // t=0 is a boundary row and copies t=1: sqrt(2), a real step rather
        // than the zero a read clamped against itself would give.
        assert_relative_eq!(result[[0, 0, 0]], (2.0_f64).sqrt());

        // t=1: current=(1,1), previous=(0,0), displacement=(1,1), magnitude=sqrt(2)
        assert_relative_eq!(result[[1, 0, 0]], (2.0_f64).sqrt());
    }

    #[test]
    fn test_kernel_cross_product() {
        let data = make_test_data();
        let inputs = make_inputs(&data);
        // 2 sources x 2 targets = 4 displacements
        let from = OpNode::load("pose", vec![0, 1], vec![0], single_shift_mapper(), 2, 4);
        let to = OpNode::load("pose", vec![2, 3], vec![0], single_shift_mapper(), 2, 4);
        let mapper = IndexMapper::cross(IndexMapper::identity(), IndexMapper::identity(), 2);
        let root = OpNode::displacement(from, to, mapper);
        let kernel = Kernel::new(root, 4, 2, vec!["pose".to_string()], vec![]).unwrap();

        let result = kernel.compute(&inputs, None).unwrap();

        assert_eq!(result.shape(), &[5, 4, 2]);

        // t=0, k=0: from[0]->to[0] = (0,1)-(0,0) = (0, 1)
        assert_eq!(result[[0, 0, 0]], 0.0);
        assert_eq!(result[[0, 0, 1]], 1.0);

        // t=0, k=1: from[0]->to[1] = (3,4)-(0,0) = (3, 4)
        assert_eq!(result[[0, 1, 0]], 3.0);
        assert_eq!(result[[0, 1, 1]], 4.0);
    }

    #[test]
    fn test_kernel_binary_scalar() {
        let data = make_test_data();
        let inputs = make_inputs(&data);
        // Compute magnitude and divide by 2
        let load = OpNode::load("pose", vec![3], vec![0], single_shift_mapper(), 2, 4);
        let magnitude = OpNode::magnitude(load);
        let divisor = OpNode::val(2.0);
        let root = OpNode::binary_scalar(OpType::Div, magnitude, divisor, IndexMapper::identity());
        let kernel = Kernel::new(root, 1, 1, vec!["pose".to_string()], vec![]).unwrap();

        let result = kernel.compute(&inputs, None).unwrap();

        // t=0: magnitude of (3,4) = 5, divided by 2 = 2.5
        assert_relative_eq!(result[[0, 0, 0]], 2.5);
    }

    #[test]
    fn test_kernel_scale_vector() {
        let data = make_test_data();
        let inputs = make_inputs(&data);
        // Scale point 1 (1,0) by 3
        let vector = OpNode::load("pose", vec![1], vec![0], single_shift_mapper(), 2, 4);
        let scalar = OpNode::val(3.0);
        let root = OpNode::scale_vec(OpType::Mul, vector, scalar, IndexMapper::identity());
        let kernel = Kernel::new(root, 1, 2, vec!["pose".to_string()], vec![]).unwrap();

        let result = kernel.compute(&inputs, None).unwrap();

        // t=0: (1,0) * 3 = (3, 0)
        assert_eq!(result[[0, 0, 0]], 3.0);
        assert_eq!(result[[0, 0, 1]], 0.0);
    }

    #[test]
    fn test_kernel_output_shape() {
        let root = OpNode::load("pose", vec![0, 1, 2], vec![0], single_shift_mapper(), 2, 4);
        let kernel = Kernel::new(root, 3, 2, vec!["pose".to_string()], vec![]).unwrap();

        assert_eq!(kernel.output_shape(100), (100, 3, 2));
        assert_eq!(kernel.num_features(), 3);
        assert_eq!(kernel.dimensionality(), 2);
    }

    #[test]
    fn test_kernel_angle() {
        let data = make_test_data();
        let inputs = make_inputs(&data);
        // Angle between vectors (1,0) and (0,1)
        let v1_from = OpNode::load("pose", vec![0], vec![0], single_shift_mapper(), 2, 4);
        let v1_to = OpNode::load("pose", vec![1], vec![0], single_shift_mapper(), 2, 4);
        let v1 = OpNode::displacement(v1_from, v1_to, IndexMapper::identity());

        let v2_from = OpNode::load("pose", vec![0], vec![0], single_shift_mapper(), 2, 4);
        let v2_to = OpNode::load("pose", vec![2], vec![0], single_shift_mapper(), 2, 4);
        let v2 = OpNode::displacement(v2_from, v2_to, IndexMapper::identity());

        let root = OpNode::angle(v1, v2, IndexMapper::identity());
        let kernel = Kernel::new(root, 1, 1, vec!["pose".to_string()], vec![]).unwrap();

        let result = kernel.compute(&inputs, None).unwrap();

        // Angle between (1,0) and (0,1) should be pi/2
        assert_relative_eq!(
            result[[0, 0, 0]],
            std::f64::consts::FRAC_PI_2,
            epsilon = 1e-10
        );
    }

    #[test]
    fn test_kernel_project() {
        let data = make_test_data();
        let inputs = make_inputs(&data);
        // Project (3,4) onto (1,0) -> should give (3,0)
        let target = OpNode::load("pose", vec![3], vec![0], single_shift_mapper(), 2, 4);
        let onto = OpNode::load("pose", vec![1], vec![0], single_shift_mapper(), 2, 4);
        let root = OpNode::project(target, onto, IndexMapper::identity());
        let kernel = Kernel::new(root, 1, 2, vec!["pose".to_string()], vec![]).unwrap();

        let result = kernel.compute(&inputs, None).unwrap();

        // proj_(1,0)(3,4) = 3 * (1,0) = (3, 0)
        assert_relative_eq!(result[[0, 0, 0]], 3.0, epsilon = 1e-10);
        assert_relative_eq!(result[[0, 0, 1]], 0.0, epsilon = 1e-10);
    }

    #[test]
    fn test_execute_missing_source() {
        let data = make_test_data();
        let root = OpNode::load("pose", vec![0], vec![0], single_shift_mapper(), 2, 4);
        let kernel = Kernel::new(root, 1, 2, vec!["pose".to_string()], vec![]).unwrap();

        let inputs = InputData::new().add("other", data.view()).unwrap();
        let result = kernel.compute(&inputs, None);

        assert!(result.is_err());
        let err = result.unwrap_err();
        match err {
            ComputeError::MissingSource { name, required } => {
                assert_eq!(name, "pose");
                assert_eq!(required, vec!["pose".to_string()]);
            }
            other => {
                panic!("Expected MissingSource, got {other:?}")
            }
        }
    }

    /// The first feature reads the cache "doubled", and the other two read "cached". The entry
    /// 50 is the operand of a feature that is not selected.
    #[test]
    fn the_tables_of_a_cache_have_the_entries_that_something_reads() {
        let cached = ExprBuilder::<Scalar>::new("x", 100).add(1.0).unwrap();
        let cached = cached.cache("cached");
        let doubled = cached.multiply(2.0).unwrap().cache("doubled");
        let (first, next) = (doubled.select(&[7]), cached.select(&[90, 3]));
        let joined = concatenate([first, next, cached.select(&[50])].map(Result::unwrap));
        let graph = joined.select(&[0, 1, 2]).unwrap().n();

        let lowered = compile_with_caches(&graph, &CompileContext::from_ast(&graph)).unwrap();
        let sources = HashMap::from([("x".to_string(), 0)]);
        let (caches, main) = compile_programs(&lowered, &sources, &HashMap::new()).unwrap();

        let [cached, doubled] = &caches[..] else {
            panic!("{} caches", caches.len());
        };
        assert_eq!(cached.entries, [3, 7, 90]);
        assert_eq!(cached.bytecode.load_resolved(), [[(3, 0), (7, 0), (90, 0)]]);
        assert_eq!(doubled.entries, [7]);
        assert_eq!(doubled.bytecode.cache_load_resolved(), [[7]]);
        let all = [[7, 7, 7], [90, 90, 3], [50, 50, 50]];
        assert_eq!(main.cache_load_resolved(), all);
    }

    #[test]
    fn the_caches_use_every_value_of_their_buffer_and_none_behind_it() {
        let data = Array2::from_shape_fn((3, 2), |(point, axis)| (point + axis) as f64);
        let inputs = InputData::new().add_static("pose", data.view()).unwrap();
        let pose = StaticPoint::new("pose", 3);
        let displacements = pose.to(&pose, true).unwrap().cache("displacements");
        let distances = displacements.magnitude().cache("distances");
        let base = distances.multiply(2.0).unwrap().compile().unwrap().base;

        let len = base.jit_kernel.cache_buffer().len();
        let mut cache_values = vec![f64::INFINITY; len + 1];
        let mut output = [0.0; 9];
        let sources = base.prepare_static_sources(&inputs);
        // SAFETY: the kernel reads the static points alone, and writes 9 scalars.
        unsafe {
            let mut ctx = JitContext::new(
                std::ptr::null(),
                1,
                std::ptr::null(),
                sources.source_ptrs.as_ptr(),
                sources.strides.as_ptr(),
            );
            let output = output.as_mut_ptr();
            base.jit_kernel
                .execute_all(&mut ctx, &mut cache_values, output);
        }

        let (behind, values) = cache_values.split_last().unwrap();
        assert!(values.iter().all(|value| value.is_finite()), "{values:?}");
        assert_eq!(*behind, f64::INFINITY);
    }

    #[test]
    fn test_execute_multi_source() {
        let human_data: Array3<f64> = array![
            [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]],
            [[0.0, 1.0], [1.0, 1.0], [2.0, 1.0], [3.0, 1.0]],
            [[0.0, 2.0], [1.0, 2.0], [2.0, 2.0], [3.0, 2.0]],
            [[0.0, 3.0], [1.0, 3.0], [2.0, 3.0], [3.0, 3.0]],
            [[0.0, 4.0], [1.0, 4.0], [2.0, 4.0], [3.0, 4.0]],
        ];

        let dog_data: Array3<f64> = array![
            [[10.0, 0.0], [11.0, 0.0], [12.0, 0.0], [13.0, 0.0]],
            [[10.0, 1.0], [11.0, 1.0], [12.0, 1.0], [13.0, 1.0]],
            [[10.0, 2.0], [11.0, 2.0], [12.0, 2.0], [13.0, 2.0]],
            [[10.0, 3.0], [11.0, 3.0], [12.0, 3.0], [13.0, 3.0]],
            [[10.0, 4.0], [11.0, 4.0], [12.0, 4.0], [13.0, 4.0]],
        ];

        // displacement from human point 0 to dog point 0
        let human_load = OpNode::load("human", vec![0], vec![0], single_shift_mapper(), 2, 4);
        let dog_load = OpNode::load("dog", vec![0], vec![0], single_shift_mapper(), 2, 4);
        let displacement = OpNode::displacement(human_load, dog_load, IndexMapper::identity());
        let distance = OpNode::magnitude(displacement);

        let kernel = Kernel::new(
            distance,
            1,
            1,
            vec!["human".to_string(), "dog".to_string()],
            vec![],
        )
        .unwrap();

        let inputs = InputData::new()
            .add("human", human_data.view())
            .unwrap()
            .add("dog", dog_data.view())
            .unwrap();

        let result = kernel.compute(&inputs, None).unwrap();

        assert_eq!(result.shape(), &[5, 1, 1]);

        for t in 0..5 {
            assert_relative_eq!(result[[t, 0, 0]], 10.0, epsilon = 1e-10);
        }
    }

    #[test]
    fn test_kernel_constant() {
        let data = make_test_data();
        let inputs = make_inputs(&data);

        let root = OpNode::val(42.0);
        let kernel = Kernel::new(root, 1, 1, vec!["pose".to_string()], vec![]).unwrap();

        let result = kernel.compute(&inputs, None).unwrap();

        assert_eq!(result.shape(), &[5, 1, 1]);
        for t in 0..5 {
            assert_relative_eq!(result[[t, 0, 0]], 42.0);
        }
    }

    #[test]
    fn test_kernel_multiple_features() {
        let data = make_test_data();
        let inputs = make_inputs(&data);

        // 5 features: tests the partial batch handling (5 = 4 + 1)
        let from = OpNode::load(
            "pose",
            vec![0, 0, 1, 1, 2],
            vec![0],
            single_shift_mapper(),
            2,
            4,
        );
        let to = OpNode::load(
            "pose",
            vec![1, 2, 2, 3, 3],
            vec![0],
            single_shift_mapper(),
            2,
            4,
        );
        let displacement = OpNode::displacement(from, to, IndexMapper::identity());
        let root = OpNode::magnitude(displacement);

        let kernel = Kernel::new(root, 5, 1, vec!["pose".to_string()], vec![]).unwrap();

        let result = kernel.compute(&inputs, None).unwrap();

        assert_eq!(result.shape(), &[5, 5, 1]);

        for t in 0..5 {
            for k in 0..5 {
                assert!(result[[t, k, 0]] >= 0.0);
            }
        }
    }

    // ========================================================================
    // Unary Reduce Execution Tests
    // ========================================================================

    #[test]
    fn test_reduce_min_execution() {
        // 4 points with known magnitudes from origin: 5, 3, 4, 10
        let data = array![
            [[3.0, 4.0], [0.0, 3.0], [0.0, 4.0], [6.0, 8.0]], // t=0
            [[3.0, 4.0], [0.0, 3.0], [0.0, 4.0], [6.0, 8.0]], // t=1 (same)
        ];
        let inputs = InputData::new().add("pose", data.view()).unwrap();

        // Build tree: min(min(m0, m1), min(m2, m3))
        // magnitudes: [5.0, 3.0, 4.0, 10.0]
        let load = OpNode::load(
            "pose",
            vec![0, 1, 2, 3],
            vec![0],
            single_shift_mapper(),
            2,
            4,
        );
        let magnitudes = OpNode::magnitude(load);

        let leaf0 = OpNode::remap(magnitudes.clone(), IndexMapper::gather(vec![0]));
        let leaf1 = OpNode::remap(magnitudes.clone(), IndexMapper::gather(vec![1]));
        let leaf2 = OpNode::remap(magnitudes.clone(), IndexMapper::gather(vec![2]));
        let leaf3 = OpNode::remap(magnitudes.clone(), IndexMapper::gather(vec![3]));

        let left = OpNode::binary_reduce(
            ReduceOp::Min { exclude_nan: true },
            leaf0,
            leaf1,
            IndexMapper::identity(),
        );
        let right = OpNode::binary_reduce(
            ReduceOp::Min { exclude_nan: true },
            leaf2,
            leaf3,
            IndexMapper::identity(),
        );
        let root = OpNode::binary_reduce(
            ReduceOp::Min { exclude_nan: true },
            left,
            right,
            IndexMapper::identity(),
        );

        let kernel = Kernel::new(root, 1, 1, vec!["pose".to_string()], vec![]).unwrap();
        let result = kernel.compute(&inputs, None).unwrap();

        assert_eq!(result.shape(), &[2, 1, 1]);
        assert_relative_eq!(result[[0, 0, 0]], 3.0, epsilon = 1e-10); // min of [5, 3, 4, 10]
        assert_relative_eq!(result[[1, 0, 0]], 3.0, epsilon = 1e-10);
    }

    #[test]
    fn test_reduce_max_execution() {
        let data = array![
            [[3.0, 4.0], [0.0, 3.0], [0.0, 4.0], [6.0, 8.0]], // magnitudes: 5, 3, 4, 10
        ];
        let inputs = InputData::new().add("pose", data.view()).unwrap();

        let load = OpNode::load(
            "pose",
            vec![0, 1, 2, 3],
            vec![0],
            single_shift_mapper(),
            2,
            4,
        );
        let magnitudes = OpNode::magnitude(load);

        let leaf0 = OpNode::remap(magnitudes.clone(), IndexMapper::gather(vec![0]));
        let leaf1 = OpNode::remap(magnitudes.clone(), IndexMapper::gather(vec![1]));
        let leaf2 = OpNode::remap(magnitudes.clone(), IndexMapper::gather(vec![2]));
        let leaf3 = OpNode::remap(magnitudes.clone(), IndexMapper::gather(vec![3]));

        let left = OpNode::binary_reduce(
            ReduceOp::Max { exclude_nan: true },
            leaf0,
            leaf1,
            IndexMapper::identity(),
        );
        let right = OpNode::binary_reduce(
            ReduceOp::Max { exclude_nan: true },
            leaf2,
            leaf3,
            IndexMapper::identity(),
        );
        let root = OpNode::binary_reduce(
            ReduceOp::Max { exclude_nan: true },
            left,
            right,
            IndexMapper::identity(),
        );

        let kernel = Kernel::new(root, 1, 1, vec!["pose".to_string()], vec![]).unwrap();
        let result = kernel.compute(&inputs, None).unwrap();

        assert_eq!(result.shape(), &[1, 1, 1]);
        assert_relative_eq!(result[[0, 0, 0]], 10.0, epsilon = 1e-10); // max of [5, 3, 4, 10]
    }

    #[test]
    fn test_reduce_sum_execution() {
        let data = array![
            [[3.0, 4.0], [0.0, 3.0], [0.0, 4.0], [6.0, 8.0]], // magnitudes: 5, 3, 4, 10
        ];
        let inputs = InputData::new().add("pose", data.view()).unwrap();

        let load = OpNode::load(
            "pose",
            vec![0, 1, 2, 3],
            vec![0],
            single_shift_mapper(),
            2,
            4,
        );
        let magnitudes = OpNode::magnitude(load);

        let leaf0 = OpNode::remap(magnitudes.clone(), IndexMapper::gather(vec![0]));
        let leaf1 = OpNode::remap(magnitudes.clone(), IndexMapper::gather(vec![1]));
        let leaf2 = OpNode::remap(magnitudes.clone(), IndexMapper::gather(vec![2]));
        let leaf3 = OpNode::remap(magnitudes.clone(), IndexMapper::gather(vec![3]));

        let left = OpNode::binary_scalar(OpType::Add, leaf0, leaf1, IndexMapper::identity());
        let right = OpNode::binary_scalar(OpType::Add, leaf2, leaf3, IndexMapper::identity());
        let root = OpNode::binary_scalar(OpType::Add, left, right, IndexMapper::identity());

        let kernel = Kernel::new(root, 1, 1, vec!["pose".to_string()], vec![]).unwrap();
        let result = kernel.compute(&inputs, None).unwrap();

        assert_eq!(result.shape(), &[1, 1, 1]);
        assert_relative_eq!(result[[0, 0, 0]], 22.0, epsilon = 1e-10); // sum of [5, 3, 4, 10]
    }

    #[test]
    fn test_reduce_with_nan_min() {
        let data = array![
            [[f64::NAN, 0.0], [0.0, 3.0], [0.0, 4.0]], // magnitudes: NaN, 3, 4
        ];
        let inputs = InputData::new().add("pose", data.view()).unwrap();

        let load = OpNode::load("pose", vec![0, 1, 2], vec![0], single_shift_mapper(), 2, 3);
        let magnitudes = OpNode::magnitude(load);

        // min(m0, min(m1, m2))
        let leaf0 = OpNode::remap(magnitudes.clone(), IndexMapper::gather(vec![0]));
        let leaf1 = OpNode::remap(magnitudes.clone(), IndexMapper::gather(vec![1]));
        let leaf2 = OpNode::remap(magnitudes.clone(), IndexMapper::gather(vec![2]));

        let right = OpNode::binary_reduce(
            ReduceOp::Min { exclude_nan: true },
            leaf1,
            leaf2,
            IndexMapper::identity(),
        );
        let root = OpNode::binary_reduce(
            ReduceOp::Min { exclude_nan: true },
            leaf0,
            right,
            IndexMapper::identity(),
        );

        let kernel = Kernel::new(root, 1, 1, vec!["pose".to_string()], vec![]).unwrap();
        let result = kernel.compute(&inputs, None).unwrap();

        // NaN loses to a number (IEEE 754 minNum).
        assert_relative_eq!(result[[0, 0, 0]], 3.0, epsilon = 1e-10);
    }

    // ========================================================================
    // compute_into tests
    // ========================================================================

    #[test]
    fn test_compute_into_matches_compute() {
        let data = make_test_data();
        let inputs = make_inputs(&data);
        let root = OpNode::load("pose", vec![0, 1], vec![0], single_shift_mapper(), 2, 4);
        let kernel = Kernel::new(root, 2, 2, vec!["pose".to_string()], vec![]).unwrap();

        let expected = kernel.compute(&inputs, None).unwrap();

        let mut output = Array3::<f64>::zeros(expected.raw_dim());
        kernel
            .compute_into(&inputs, None, &mut output.view_mut())
            .unwrap();

        assert_eq!(output.shape(), expected.shape());
        for (&a, &b) in output.iter().zip(expected.iter()) {
            assert_relative_eq!(a, b, epsilon = 1e-10);
        }
    }

    #[test]
    fn test_compute_into_sparse_matches_compute() {
        let data = make_test_data();
        let inputs = make_inputs(&data);
        let root = OpNode::load("pose", vec![0, 1], vec![0], single_shift_mapper(), 2, 4);
        let kernel = Kernel::new(root, 2, 2, vec!["pose".to_string()], vec![]).unwrap();

        let at = &[0, 2, 4];
        let expected = kernel.compute(&inputs, Some(at)).unwrap();

        let mut output = Array3::<f64>::zeros(expected.raw_dim());
        kernel
            .compute_into(&inputs, Some(at), &mut output.view_mut())
            .unwrap();

        assert_eq!(output.shape(), expected.shape());
        for (&a, &b) in output.iter().zip(expected.iter()) {
            assert_relative_eq!(a, b, epsilon = 1e-10);
        }
    }

    #[test]
    fn test_compute_into_shape_mismatch() {
        let data = make_test_data();
        let inputs = make_inputs(&data);
        let root = OpNode::load("pose", vec![0], vec![0], single_shift_mapper(), 2, 4);
        let kernel = Kernel::new(root, 1, 2, vec!["pose".to_string()], vec![]).unwrap();

        // Wrong number of features
        let mut output = Array3::<f64>::zeros((5, 999, 2));
        let result = kernel.compute_into(&inputs, None, &mut output.view_mut());
        assert!(result.is_err());
        match result.unwrap_err() {
            ComputeError::ShapeMismatch { expected, actual } => {
                assert_eq!(expected, vec![5, 1, 2]);
                assert_eq!(actual, vec![5, 999, 2]);
            }
            other => panic!("Expected ShapeMismatch, got {other:?}"),
        }
    }

    #[test]
    fn test_compute_into_non_contiguous() {
        let data = make_test_data();
        let inputs = make_inputs(&data);
        let root = OpNode::load("pose", vec![0], vec![0], single_shift_mapper(), 2, 4);
        let kernel = Kernel::new(root, 1, 2, vec!["pose".to_string()], vec![]).unwrap();

        // F-order array is not C-contiguous
        let mut output = Array3::<f64>::zeros((5, 1, 2).f());
        let result = kernel.compute_into(&inputs, None, &mut output.view_mut());
        assert!(result.is_err());
        match result.unwrap_err() {
            ComputeError::NonContiguousOutput => {}
            other => panic!("Expected NonContiguousOutput, got {other:?}"),
        }
    }

    #[test]
    fn test_compute_into_parallel_row_slices() {
        use rayon::join;

        let data = make_test_data(); // 5 timestamps
        let inputs = make_inputs(&data);
        let root = OpNode::load("pose", vec![0, 1], vec![0], single_shift_mapper(), 2, 4);
        let kernel = Kernel::new(root, 2, 2, vec!["pose".to_string()], vec![]).unwrap();

        let expected = kernel.compute(&inputs, None).unwrap();

        let mut output = Array3::<f64>::zeros(expected.raw_dim());
        let (mut top, mut bot) = output.view_mut().split_at(Axis(0), 3);

        join(
            || {
                kernel
                    .compute_into(&inputs, Some(&[0, 1, 2]), &mut top)
                    .unwrap()
            },
            || {
                kernel
                    .compute_into(&inputs, Some(&[3, 4]), &mut bot)
                    .unwrap()
            },
        );

        for (&a, &b) in output.iter().zip(expected.iter()) {
            assert_relative_eq!(a, b, epsilon = 1e-10);
        }
    }
}
