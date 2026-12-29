//! Kernel executor: JIT-compiled execution over time dimension.

use ndarray::{Array2, Array3, ArrayView, Axis, CowArray, Dimension, Ix2, Ix3};
use rayon::prelude::*;

use std::sync::Arc;

use crate::input::InputData;
use crate::logical::LogicalNode;
use crate::logical::names;
use crate::physical::{
    ByteCode, BytecodeError, OpNode, SlotKind, SlotOverflow, SourceRequirement, compile_bytecode,
    compile_bytecode_with_sources,
};

use super::compiler::CompiledExpression;

use super::jit::{JitCompiler, JitContext, JitKernel, LoadResolved, SourceStrides};

/// Number a kernel's sources for the shared source-index maps.
///
/// The index becomes a bytecode operand, so a count past the operand width is
/// an error rather than a wrap that would alias two sources onto one slot.
fn number_sources(
    names: &[String],
    kind: SlotKind,
) -> Result<std::collections::HashMap<String, u32>, super::jit::JitError> {
    names
        .iter()
        .enumerate()
        .map(|(i, name)| {
            let idx = u32::try_from(i).map_err(|_| SlotOverflow { kind })?;
            Ok((name.clone(), idx))
        })
        .collect()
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
/// The pointer fields point into `sources` and `resolved_indices`.
struct StaticSourceData<'a> {
    #[allow(dead_code)]
    sources: Vec<CowArray<'a, f64, Ix2>>,
    /// Address of each source.
    source_ptrs: Vec<*const f64>,
    /// Points each load reads. `resolved_ptrs` points into them.
    #[allow(dead_code)]
    resolved_indices: Vec<Vec<usize>>,
    resolved_ptrs: Vec<*const usize>,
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

/// Array with the alignment of a vector of four f64 lanes, which the compiled
/// code stores as a whole.
#[repr(C, align(32))]
struct AlignedF64x4([f64; 4]);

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
    pub fn new(
        root: OpNode,
        num_features: usize,
        dimensionality: usize,
    ) -> Result<Self, super::jit::JitError> {
        let bytecode = compile_bytecode(&root, num_features)?;

        let compiler = JitCompiler::new()?;
        let jit_kernel = compiler.compile(&bytecode)?;

        Ok(Self {
            jit_kernel,
            bytecode,
            num_features,
            dimensionality,
        })
    }

    /// Compile the caches and the main expression of `compiled` into one native
    /// function.
    fn with_caches(
        compiled: CompiledExpression,
        source_idx_map: std::collections::HashMap<String, u32>,
        static_source_idx_map: std::collections::HashMap<String, u32>,
    ) -> Result<Self, super::jit::JitError> {
        let cache_bytecodes: Vec<(ByteCode, usize, bool)> = compiled
            .cache_kernels
            .iter()
            .map(|cache_def| {
                let bytecode = compile_bytecode_with_sources(
                    &cache_def.compiled.op_node,
                    cache_def.compiled.cardinality,
                    source_idx_map.clone(),
                    static_source_idx_map.clone(),
                )?;
                let is_scalar = cache_def.compiled.dimensionality == 1;
                Ok((bytecode, cache_def.compiled.cardinality, is_scalar))
            })
            .collect::<Result<_, BytecodeError>>()?;

        let mut main_bytecode = compile_bytecode_with_sources(
            &compiled.main.op_node,
            compiled.main.cardinality,
            source_idx_map,
            static_source_idx_map,
        )?;
        // Only the main bytecode is kept. It takes over what the caches read, and
        // `validate_sources` checks a source that is read inside a cache alone.
        for (cache_bytecode, _, _) in &cache_bytecodes {
            main_bytecode.absorb_source_requirements(cache_bytecode)?;
        }
        let main_num_features = compiled.main.cardinality;
        let dimensionality = compiled.main.dimensionality;

        let compiler = JitCompiler::new()?;
        let jit_kernel =
            compiler.compile_with_caches(&cache_bytecodes, &main_bytecode, main_num_features)?;

        Ok(Self {
            jit_kernel,
            bytecode: main_bytecode,
            num_features: main_num_features,
            dimensionality,
        })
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

    /// Get whether this kernel produces scalar output
    fn is_scalar(&self) -> bool {
        self.jit_kernel.is_scalar()
    }

    /// Get the SIMD lane count
    fn lanes(&self) -> usize {
        self.jit_kernel.lanes()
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

        let resolved_indices: Vec<Vec<usize>> = self.bytecode.static_load_resolved().to_vec();
        let resolved_ptrs: Vec<*const usize> =
            resolved_indices.iter().map(|v| v.as_ptr()).collect();

        StaticSourceData {
            sources,
            source_ptrs,
            resolved_indices,
            resolved_ptrs,
            strides,
        }
    }

    /// Compute one timestamp into `slice`.
    ///
    /// # Safety
    /// - `ctx` holds valid pointers
    /// - `slice` has the shape (num_features, dimensionality) and is contiguous
    unsafe fn execute_timestep(
        &self,
        ctx: &mut JitContext,
        slice: &mut ndarray::ArrayViewMut2<f64>,
    ) {
        // A kernel with caches is one function that computes all features.
        if let Some(execute_all) = self.jit_kernel.execute_all() {
            // SAFETY: `execute_all` writes num_features * dimensionality values. The
            // caller guarantees a valid context and a contiguous slice of that size.
            unsafe {
                execute_all(ctx as *mut JitContext, slice.as_mut_ptr());
            }
            return;
        }

        let n_feats = self.num_features;
        let is_scalar = self.is_scalar();
        let lanes = self.lanes();
        let num_batches = n_feats.div_ceil(lanes);
        let full_batches = n_feats / lanes;

        let mut out_xs = AlignedF64x4([0.0f64; 4]);
        let mut out_ys = AlignedF64x4([0.0f64; 4]);

        for batch in 0..full_batches {
            ctx.k_base = batch * lanes;

            // SAFETY: the context is valid, and the batch lies below num_features.
            unsafe {
                self.jit_kernel
                    .execute_full(ctx, &mut out_xs.0, &mut out_ys.0);
            }

            if is_scalar {
                for i in 0..lanes {
                    slice[[ctx.k_base + i, 0]] = out_xs.0[i];
                }
            } else {
                for i in 0..lanes {
                    slice[[ctx.k_base + i, 0]] = out_xs.0[i];
                    slice[[ctx.k_base + i, 1]] = out_ys.0[i];
                }
            }
        }

        if full_batches < num_batches {
            ctx.k_base = full_batches * lanes;

            // SAFETY: the context is valid.
            unsafe {
                self.jit_kernel
                    .execute_partial(ctx, &mut out_xs.0, &mut out_ys.0);
            }

            let remaining = n_feats - ctx.k_base;
            if is_scalar {
                for i in 0..remaining {
                    slice[[ctx.k_base + i, 0]] = out_xs.0[i];
                }
            } else {
                for i in 0..remaining {
                    slice[[ctx.k_base + i, 0]] = out_xs.0[i];
                    slice[[ctx.k_base + i, 1]] = out_ys.0[i];
                }
            }
        }
    }
}

// ============================================================================
// prepare_select_resolved
// ============================================================================

/// Turn the tables of a select into bytes and the addresses the compiled code
/// reads them from. The addresses are valid as long as the bytes live.
fn prepare_select_resolved(source: &[Vec<bool>]) -> (Vec<Vec<u8>>, Vec<*const u8>) {
    let data: Vec<Vec<u8>> = source
        .iter()
        .map(|resolved| resolved.iter().map(|&b| b as u8).collect())
        .collect();
    let ptrs: Vec<*const u8> = data.iter().map(|v| v.as_ptr()).collect();
    (data, ptrs)
}

// ============================================================================
// dispatch_parallel
// ============================================================================

/// Call `f` for every row of the output, in parallel over the rows.
///
/// Row `i` is the timestamp `at[i]`, or `i` without `at`.
fn dispatch_parallel<F>(result: &mut ndarray::ArrayViewMut3<'_, f64>, at: Option<&[usize]>, f: F)
where
    F: Fn(usize, &mut ndarray::ArrayViewMut2<f64>) + Sync,
{
    match at {
        None => {
            result
                .axis_iter_mut(Axis(0))
                .into_par_iter()
                .enumerate()
                .for_each(|(t, mut slice)| f(t, &mut slice));
        }
        Some(indices) => {
            result
                .axis_iter_mut(Axis(0))
                .into_par_iter()
                .zip(indices.par_iter())
                .for_each(|(mut slice, &t)| f(t, &mut slice));
        }
    }
}

// ============================================================================
// Kernel
// ============================================================================

/// Compiled kernel for temporal data.
///
/// It runs once per timestamp, in parallel over the timestamps, and computes the
/// features in batches of one vector.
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
    ) -> Result<Self, super::jit::JitError> {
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
    ) -> Result<Self, super::jit::JitError> {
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
    ) -> Result<Self, super::jit::JitError> {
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
    ) -> Result<Self, super::jit::JitError> {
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
        let static_load_resolved_ptrs_ptr = static_data.resolved_ptrs.as_ptr() as usize;
        let static_source_strides_ptr = static_data.strides.as_ptr() as usize;

        if self.base.jit_kernel.execute_all().is_some() {
            // `execute_all` fills the null fields, `k_base` and `num_features` for each
            // cache and for the main expression.

            let base = &self.base;

            dispatch_parallel(output, at, |t, slice| {
                let mut ctx = unsafe {
                    JitContext::new(
                        t,
                        0, // k_base
                        source_ptrs_ptr as *const *const f64,
                        t_len,
                        std::ptr::null(), // load_resolved
                        std::ptr::null(), // shift_resolved
                        0,                // num_features
                        source_strides_ptr as *const SourceStrides,
                        static_source_ptrs_ptr as *const *const f64,
                        std::ptr::null(), // static_load_resolved
                        static_source_strides_ptr as *const usize,
                        std::ptr::null(), // concat_select_resolved
                        std::ptr::null(), // flatten_select_resolved
                        std::ptr::null(), // abs_select_resolved
                        std::ptr::null(), // cache_ptrs
                    )
                };

                unsafe {
                    base.execute_timestep(&mut ctx, slice);
                }
            });
        } else {
            let load_resolved_data: Vec<Vec<LoadResolved>> = self
                .base
                .bytecode
                .load_resolved()
                .iter()
                .map(|resolved| {
                    resolved
                        .iter()
                        .map(|&(n_idx, shift)| LoadResolved { n_idx, shift })
                        .collect()
                })
                .collect();

            let load_resolved_ptrs: Vec<*const LoadResolved> =
                load_resolved_data.iter().map(|v| v.as_ptr()).collect();
            let shift_resolved_ptrs: Vec<*const f64> = self
                .base
                .bytecode
                .shift_resolved()
                .iter()
                .map(|v| v.as_ptr())
                .collect();

            // Each `_` value owns what the addresses beside it point to.
            let (_concat_select_resolved_data, concat_select_resolved_ptrs) =
                prepare_select_resolved(self.base.bytecode.concat_select_resolved());
            let (_flatten_select_resolved_data, flatten_select_resolved_ptrs) =
                prepare_select_resolved(self.base.bytecode.flatten_select_resolved());
            let (_abs_select_resolved_data, abs_select_resolved_ptrs) =
                prepare_select_resolved(self.base.bytecode.abs_select_resolved());

            // Numbers like those above: these arrays must live as long.
            let load_resolved_ptrs_ptr = load_resolved_ptrs.as_ptr() as usize;
            let shift_resolved_ptrs_ptr = shift_resolved_ptrs.as_ptr() as usize;
            let concat_select_resolved_ptrs_ptr = concat_select_resolved_ptrs.as_ptr() as usize;
            let flatten_select_resolved_ptrs_ptr = flatten_select_resolved_ptrs.as_ptr() as usize;
            let abs_select_resolved_ptrs_ptr = abs_select_resolved_ptrs.as_ptr() as usize;

            let base = &self.base;

            dispatch_parallel(output, at, |t, slice| {
                let mut ctx = unsafe {
                    JitContext::new(
                        t,
                        0,
                        source_ptrs_ptr as *const *const f64,
                        t_len,
                        load_resolved_ptrs_ptr as *const *const LoadResolved,
                        shift_resolved_ptrs_ptr as *const *const f64,
                        n_feats,
                        source_strides_ptr as *const SourceStrides,
                        static_source_ptrs_ptr as *const *const f64,
                        static_load_resolved_ptrs_ptr as *const *const usize,
                        static_source_strides_ptr as *const usize,
                        concat_select_resolved_ptrs_ptr as *const *const u8,
                        flatten_select_resolved_ptrs_ptr as *const *const u8,
                        abs_select_resolved_ptrs_ptr as *const *const u8,
                        std::ptr::null(), // cache_ptrs
                    )
                };

                unsafe {
                    base.execute_timestep(&mut ctx, slice);
                }
            });
        }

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
    ) -> Result<Self, super::jit::JitError> {
        let base = BaseKernel::new(root, num_features, dimensionality)?;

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
    ) -> Result<Self, super::jit::JitError> {
        let base = BaseKernel::new(root, num_features, dimensionality)?;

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
    ) -> Result<Self, super::jit::JitError> {
        let source_idx_map = std::collections::HashMap::new();
        let static_source_idx_map =
            number_sources(&required_static_sources, SlotKind::StaticSource)?;

        let base = BaseKernel::with_caches(compiled, source_idx_map, static_source_idx_map)?;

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
    ) -> Result<Self, super::jit::JitError> {
        let source_idx_map = std::collections::HashMap::new();
        let static_source_idx_map =
            number_sources(&required_static_sources, SlotKind::StaticSource)?;

        let base = BaseKernel::with_caches(compiled, source_idx_map, static_source_idx_map)?;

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

        let empty_source_ptrs: Vec<*const f64> = Vec::new();
        let empty_source_strides: Vec<SourceStrides> = Vec::new();

        if self.base.jit_kernel.execute_all().is_some() {
            // `execute_all` fills the null fields, `k_base` and `num_features` for each
            // cache and for the main expression.
            let mut ctx = unsafe {
                JitContext::new(
                    0, // t
                    0, // k_base
                    empty_source_ptrs.as_ptr(),
                    1,                // t_len
                    std::ptr::null(), // load_resolved
                    std::ptr::null(), // shift_resolved
                    0,                // num_features
                    empty_source_strides.as_ptr(),
                    static_data.source_ptrs.as_ptr(),
                    std::ptr::null(), // static_load_resolved
                    static_data.strides.as_ptr(),
                    std::ptr::null(), // concat_select_resolved
                    std::ptr::null(), // flatten_select_resolved
                    std::ptr::null(), // abs_select_resolved
                    std::ptr::null(), // cache_ptrs
                )
            };

            unsafe {
                self.base.execute_timestep(&mut ctx, &mut result.view_mut());
            }
        } else {
            let empty_load_resolved_ptrs: Vec<*const LoadResolved> = Vec::new();
            let empty_shift_resolved_ptrs: Vec<*const f64> = Vec::new();

            // Each `_` value owns what the addresses beside it point to.
            let (_concat_select_resolved_data, concat_select_resolved_ptrs) =
                prepare_select_resolved(self.base.bytecode.concat_select_resolved());
            let (_flatten_select_resolved_data, flatten_select_resolved_ptrs) =
                prepare_select_resolved(self.base.bytecode.flatten_select_resolved());
            let (_abs_select_resolved_data, abs_select_resolved_ptrs) =
                prepare_select_resolved(self.base.bytecode.abs_select_resolved());

            let mut ctx = unsafe {
                JitContext::new(
                    0, // t
                    0, // k_base
                    empty_source_ptrs.as_ptr(),
                    1, // t_len
                    empty_load_resolved_ptrs.as_ptr(),
                    empty_shift_resolved_ptrs.as_ptr(),
                    n_feats,
                    empty_source_strides.as_ptr(),
                    static_data.source_ptrs.as_ptr(),
                    static_data.resolved_ptrs.as_ptr(),
                    static_data.strides.as_ptr(),
                    concat_select_resolved_ptrs.as_ptr(),
                    flatten_select_resolved_ptrs.as_ptr(),
                    abs_select_resolved_ptrs.as_ptr(),
                    std::ptr::null(), // cache_ptrs
                )
            };

            unsafe {
                self.base.execute_timestep(&mut ctx, &mut result.view_mut());
            }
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
    use crate::logical::ReduceOp;
    use crate::physical::IndexMapper;
    use crate::primitives::{FillMode, OpType};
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
