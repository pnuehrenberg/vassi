//! Compiles bytecode to native code with LLVM, through Inkwell.
//!
//! The code computes as many features at once as a vector has lanes: four f64
//! on a CPU with AVX2 and two otherwise. LLVM generates code for the generic CPU
//! of the target, and a vector wider than its registers runs in halves. Code for
//! the host CPU gives the same values and runs slower where it includes AVX-512.

use std::collections::HashMap;
use std::fmt;

use inkwell::builder::Builder;
use inkwell::context::Context;
use inkwell::execution_engine::{ExecutionEngine, JitFunction};
use inkwell::module::{Linkage, Module};
use inkwell::targets::{CodeModel, InitializationConfig, RelocMode, Target, TargetMachine};
use inkwell::values::{FunctionValue, IntValue, PointerValue};
use inkwell::{AddressSpace, IntPredicate, OptimizationLevel};

use super::simd::{SimdConfig, SimdError};
use crate::physical::{
    ByteCode, BytecodeError, Instruction, ShiftArityMismatch, SlotOverflow,
    SourceDeclarationConflict, UnmaterializedCacheOffset,
};

use super::ctx_offsets;
use super::emit_ops::{
    ArithOp, MinMaxOp, emit_alignment, emit_angle_between, emit_angle2, emit_displacement,
    emit_fill_non_finite, emit_magnitude, emit_project, emit_project_components,
    emit_project_scalar, emit_reject, emit_scalar_binary, emit_scalar_minmax, emit_scale_vec,
    emit_vec_binary, emit_wrap_angle,
};
use super::kernel::{ExecuteAllFn, JitKernel, ScalarFn, VectorFn};
use super::loads::{
    LlvmEnv, LoadMode, emit_load_cache_value, emit_load_shift_value, emit_load_static_value,
    emit_load_value,
};
use super::rows::{emit_enter_row_scope, emit_row_mask, timestamp_rows};
use super::select::{
    SelectInputs, SelectKind, emit_const, emit_scalar_abs, emit_select_operation, emit_vector_abs,
};
use super::utils::JitStackValue;
use crate::primitives::FillMode;

// ============================================================================
// Error Type
// ============================================================================

/// Error type for JIT compilation.
#[derive(Debug)]
pub enum JitError {
    /// LLVM initialization error
    Initialization(String),
    /// LLVM module error
    Module(String),
    /// LLVM codegen error
    Codegen(String),
    /// No supported SIMD instruction set (AVX2, SSE4, or NEON)
    UnsupportedPlatform,
    /// A bytecode slot table outgrew its index operand
    TooManySlots(SlotOverflow),
    /// A shift's offsets could not be resolved against the read they landed on
    UnresolvableShift(ShiftArityMismatch),
    /// One source was declared two ways
    SourceDeclarationConflict(SourceDeclarationConflict),
    /// A cache was read at a time offset its buffer does not hold
    UnmaterializedCacheOffset(UnmaterializedCacheOffset),
}

impl fmt::Display for JitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            JitError::Initialization(msg) => write!(f, "JIT initialization error: {msg}"),
            JitError::Module(msg) => write!(f, "JIT module error: {msg}"),
            JitError::Codegen(msg) => write!(f, "JIT codegen error: {msg}"),
            JitError::UnsupportedPlatform => {
                write!(
                    f,
                    "No supported SIMD instruction set found (requires AVX2, SSE4, or NEON)"
                )
            }
            JitError::TooManySlots(overflow) => write!(f, "{overflow}"),
            JitError::UnresolvableShift(mismatch) => write!(f, "{mismatch}"),
            JitError::UnmaterializedCacheOffset(missing) => write!(f, "{missing}"),
            JitError::SourceDeclarationConflict(conflict) => write!(f, "{conflict}"),
        }
    }
}

impl From<SlotOverflow> for JitError {
    fn from(overflow: SlotOverflow) -> Self {
        JitError::TooManySlots(overflow)
    }
}

impl From<BytecodeError> for JitError {
    fn from(err: BytecodeError) -> Self {
        match err {
            BytecodeError::TooManySlots(overflow) => JitError::TooManySlots(overflow),
            BytecodeError::UnresolvableShift(mismatch) => JitError::UnresolvableShift(mismatch),
            BytecodeError::UnmaterializedCacheOffset(missing) => {
                JitError::UnmaterializedCacheOffset(missing)
            }
            BytecodeError::SourceDeclarationConflict(conflict) => {
                JitError::SourceDeclarationConflict(conflict)
            }
        }
    }
}

impl From<SourceDeclarationConflict> for JitError {
    fn from(conflict: SourceDeclarationConflict) -> Self {
        JitError::SourceDeclarationConflict(conflict)
    }
}

impl std::error::Error for JitError {}

impl From<SimdError> for JitError {
    fn from(_: SimdError) -> Self {
        JitError::UnsupportedPlatform
    }
}

// ============================================================================
// JIT Compiler
// ============================================================================

/// JIT compiler using Inkwell/LLVM.
pub struct JitCompiler;

impl JitCompiler {
    /// Create a new JIT compiler.
    pub fn new() -> Result<Self, JitError> {
        Target::initialize_native(&InitializationConfig::default())
            .map_err(|e| JitError::Initialization(e.to_string()))?;

        Ok(Self)
    }

    /// Compile bytecode to native code.
    ///
    /// The kernel gets two functions: one for a full batch, and one for the last
    /// batch, which checks each lane against the number of features.
    ///
    /// # Errors
    ///
    /// Returns `JitError::UnsupportedPlatform` if the CPU has none of AVX2, SSE4
    /// and NEON.
    pub fn compile(self, bytecode: &ByteCode) -> Result<JitKernel, JitError> {
        let simd_config = SimdConfig::detect()?;
        let lanes = simd_config.lanes;

        let context = Box::new(Context::create());
        let is_scalar = bytecode.is_scalar_output();

        // The scope ends the borrow of the context, which moves into the JitKernel.
        let execution_engine = {
            let module = context.create_module("jit_kernel");

            set_native_layout(&module)?;

            let builder = context.create_builder();

            if is_scalar {
                build_scalar_function(
                    &context,
                    &module,
                    &builder,
                    bytecode,
                    LoadMode::Full,
                    "jit_scalar_full",
                    lanes,
                )?;
                build_scalar_function(
                    &context,
                    &module,
                    &builder,
                    bytecode,
                    LoadMode::Partial,
                    "jit_scalar_partial",
                    lanes,
                )?;
            } else {
                build_vector_function(
                    &context,
                    &module,
                    &builder,
                    bytecode,
                    LoadMode::Full,
                    "jit_vector_full",
                    lanes,
                )?;
                build_vector_function(
                    &context,
                    &module,
                    &builder,
                    bytecode,
                    LoadMode::Partial,
                    "jit_vector_partial",
                    lanes,
                )?;
            }

            verified_execution_engine(module)?
        };

        let (vector_fn_full, vector_fn_partial, scalar_fn_full, scalar_fn_partial) = if is_scalar {
            let func_full: JitFunction<ScalarFn> = unsafe {
                execution_engine
                    .get_function("jit_scalar_full")
                    .map_err(|e| JitError::Module(e.to_string()))?
            };
            // SAFETY: the engine that owns the code is never dropped, see below.
            let raw_fn_full: ScalarFn = unsafe { func_full.as_raw() };
            drop(func_full);

            let func_partial: JitFunction<ScalarFn> = unsafe {
                execution_engine
                    .get_function("jit_scalar_partial")
                    .map_err(|e| JitError::Module(e.to_string()))?
            };
            // SAFETY: the engine that owns the code is never dropped, see below.
            let raw_fn_partial: ScalarFn = unsafe { func_partial.as_raw() };
            drop(func_partial);

            (None, None, Some(raw_fn_full), Some(raw_fn_partial))
        } else {
            let func_full: JitFunction<VectorFn> = unsafe {
                execution_engine
                    .get_function("jit_vector_full")
                    .map_err(|e| JitError::Module(e.to_string()))?
            };
            // SAFETY: the engine that owns the code is never dropped, see below.
            let raw_fn_full: VectorFn = unsafe { func_full.as_raw() };
            drop(func_full);

            let func_partial: JitFunction<VectorFn> = unsafe {
                execution_engine
                    .get_function("jit_vector_partial")
                    .map_err(|e| JitError::Module(e.to_string()))?
            };
            // SAFETY: the engine that owns the code is never dropped, see below.
            let raw_fn_partial: VectorFn = unsafe { func_partial.as_raw() };
            drop(func_partial);

            (Some(raw_fn_full), Some(raw_fn_partial), None, None)
        };

        // The engine owns the machine code that the function pointers address.
        // Dropping it would leave them dangling, and it is leaked on purpose.
        std::mem::forget(execution_engine);

        Ok(JitKernel {
            _context: context,
            vector_fn_full,
            vector_fn_partial,
            scalar_fn_full,
            scalar_fn_partial,
            is_scalar,
            lanes: lanes as usize,
            execute_all: None,
        })
    }

    /// Compile caches and a main expression into one function, `execute_all`.
    ///
    /// It allocates a buffer per cache on the stack, fills the caches in order and
    /// then writes the main features to the output. Before each of these sections
    /// it stores the index tables of the section in the context.
    ///
    /// # Arguments
    ///
    /// * `cache_bytecodes` - (ByteCode, num_features, is_scalar) of each cache. A
    ///   cache comes after the caches it reads.
    /// * `main_bytecode` - The ByteCode of the main expression.
    /// * `main_num_features` - Number of output features of the main expression.
    pub fn compile_with_caches(
        self,
        cache_bytecodes: &[(ByteCode, usize, bool)],
        main_bytecode: &ByteCode,
        main_num_features: usize,
    ) -> Result<JitKernel, JitError> {
        let simd_config = SimdConfig::detect()?;
        let lanes = simd_config.lanes;
        let context = Box::new(Context::create());
        let is_scalar = main_bytecode.is_scalar_output();

        let execution_engine = {
            let module = context.create_module("jit_kernel_cached");

            set_native_layout(&module)?;

            let builder = context.create_builder();

            for (i, (bytecode, _num_features, cache_is_scalar)) in
                cache_bytecodes.iter().enumerate()
            {
                if *cache_is_scalar {
                    build_scalar_function(
                        &context,
                        &module,
                        &builder,
                        bytecode,
                        LoadMode::Full,
                        &format!("cache_{i}_scalar_full"),
                        lanes,
                    )?;
                    build_scalar_function(
                        &context,
                        &module,
                        &builder,
                        bytecode,
                        LoadMode::Partial,
                        &format!("cache_{i}_scalar_partial"),
                        lanes,
                    )?;
                } else {
                    build_vector_function(
                        &context,
                        &module,
                        &builder,
                        bytecode,
                        LoadMode::Full,
                        &format!("cache_{i}_vector_full"),
                        lanes,
                    )?;
                    build_vector_function(
                        &context,
                        &module,
                        &builder,
                        bytecode,
                        LoadMode::Partial,
                        &format!("cache_{i}_vector_partial"),
                        lanes,
                    )?;
                }
            }

            if is_scalar {
                build_scalar_function(
                    &context,
                    &module,
                    &builder,
                    main_bytecode,
                    LoadMode::Full,
                    "main_scalar_full",
                    lanes,
                )?;
                build_scalar_function(
                    &context,
                    &module,
                    &builder,
                    main_bytecode,
                    LoadMode::Partial,
                    "main_scalar_partial",
                    lanes,
                )?;
            } else {
                build_vector_function(
                    &context,
                    &module,
                    &builder,
                    main_bytecode,
                    LoadMode::Full,
                    "main_vector_full",
                    lanes,
                )?;
                build_vector_function(
                    &context,
                    &module,
                    &builder,
                    main_bytecode,
                    LoadMode::Partial,
                    "main_vector_partial",
                    lanes,
                )?;
            }

            // Nothing outside the module calls these functions.
            for (i, (_bytecode, _num_features, cache_is_scalar)) in
                cache_bytecodes.iter().enumerate()
            {
                if *cache_is_scalar {
                    if let Some(f) = module.get_function(&format!("cache_{i}_scalar_full")) {
                        f.set_linkage(Linkage::Internal);
                    }
                    if let Some(f) = module.get_function(&format!("cache_{i}_scalar_partial")) {
                        f.set_linkage(Linkage::Internal);
                    }
                } else {
                    if let Some(f) = module.get_function(&format!("cache_{i}_vector_full")) {
                        f.set_linkage(Linkage::Internal);
                    }
                    if let Some(f) = module.get_function(&format!("cache_{i}_vector_partial")) {
                        f.set_linkage(Linkage::Internal);
                    }
                }
            }
            if is_scalar {
                if let Some(f) = module.get_function("main_scalar_full") {
                    f.set_linkage(Linkage::Internal);
                }
                if let Some(f) = module.get_function("main_scalar_partial") {
                    f.set_linkage(Linkage::Internal);
                }
            } else {
                if let Some(f) = module.get_function("main_vector_full") {
                    f.set_linkage(Linkage::Internal);
                }
                if let Some(f) = module.get_function("main_vector_partial") {
                    f.set_linkage(Linkage::Internal);
                }
            }

            let cache_tables: Vec<EmbeddedTables> = cache_bytecodes
                .iter()
                .enumerate()
                .map(|(i, (bytecode, _, _))| {
                    embed_bytecode_tables(&context, &module, &format!("cache_{i}"), bytecode)
                })
                .collect();

            let main_tables = embed_bytecode_tables(&context, &module, "main", main_bytecode);

            let ptr_type = context.ptr_type(AddressSpace::default());
            let fn_type = context
                .void_type()
                .fn_type(&[ptr_type.into(), ptr_type.into()], false);
            let wrapper = module.add_function("execute_all", fn_type, None);
            let entry = context.append_basic_block(wrapper, "entry");
            builder.position_at_end(entry);

            let ctx_ptr = wrapper.get_nth_param(0).unwrap().into_pointer_value();
            let output_ptr = wrapper.get_nth_param(1).unwrap().into_pointer_value();

            let f64_type = context.f64_type();
            let i64_zero = context.i64_type().const_int(0, false);

            let mut xs_allocas: Vec<PointerValue> = Vec::with_capacity(cache_bytecodes.len());
            let mut ys_allocas: Vec<Option<PointerValue>> =
                Vec::with_capacity(cache_bytecodes.len());

            // A partial batch stores every lane, and the padding it reaches
            // contains no feature. No read reaches the padding.
            debug_assert!(
                cache_bytecodes
                    .iter()
                    .map(|(bytecode, _, _)| bytecode)
                    .chain([main_bytecode])
                    .all(|bytecode| cache_reads_stay_below_the_padding(bytecode, cache_bytecodes)),
                "a cache read resolves past the features of its cache"
            );

            for (i, (_bytecode, num_features, cache_is_scalar)) in
                cache_bytecodes.iter().enumerate()
            {
                let padded = num_features.div_ceil(lanes as usize) * lanes as usize;
                let array_type = f64_type.array_type(padded as u32);

                let xs_alloca = builder
                    .build_alloca(array_type, &format!("cache_{i}_xs"))
                    .map_err(|e| JitError::Codegen(e.to_string()))?;
                xs_alloca
                    .as_instruction()
                    .unwrap()
                    .set_alignment(32)
                    .unwrap();
                xs_allocas.push(xs_alloca);

                if !cache_is_scalar {
                    let ys_alloca = builder
                        .build_alloca(array_type, &format!("cache_{i}_ys"))
                        .map_err(|e| JitError::Codegen(e.to_string()))?;
                    ys_alloca
                        .as_instruction()
                        .unwrap()
                        .set_alignment(32)
                        .unwrap();
                    ys_allocas.push(Some(ys_alloca));
                } else {
                    ys_allocas.push(None);
                }
            }

            if !cache_bytecodes.is_empty() {
                let num_cache_ptr_entries = cache_bytecodes.len() * 2;
                let ptr_array_type = ptr_type.array_type(num_cache_ptr_entries as u32);
                let cache_ptrs_alloca = builder
                    .build_alloca(ptr_array_type, "cache_ptrs")
                    .map_err(|e| JitError::Codegen(e.to_string()))?;

                for (i, (_bytecode, _num_features, cache_is_scalar)) in
                    cache_bytecodes.iter().enumerate()
                {
                    let xs_gep = unsafe {
                        builder.build_gep(
                            ptr_array_type,
                            cache_ptrs_alloca,
                            &[
                                i64_zero,
                                context.i64_type().const_int((i * 2) as u64, false),
                            ],
                            &format!("cache_ptrs_{i}_xs_slot"),
                        )
                    }
                    .map_err(|e| JitError::Codegen(e.to_string()))?;
                    builder
                        .build_store(xs_gep, xs_allocas[i])
                        .map_err(|e| JitError::Codegen(e.to_string()))?;

                    // The y pointer of a scalar cache is null.
                    let ys_gep = unsafe {
                        builder.build_gep(
                            ptr_array_type,
                            cache_ptrs_alloca,
                            &[
                                i64_zero,
                                context.i64_type().const_int((i * 2 + 1) as u64, false),
                            ],
                            &format!("cache_ptrs_{i}_ys_slot"),
                        )
                    }
                    .map_err(|e| JitError::Codegen(e.to_string()))?;

                    if *cache_is_scalar {
                        builder
                            .build_store(ys_gep, ptr_type.const_null())
                            .map_err(|e| JitError::Codegen(e.to_string()))?;
                    } else {
                        builder
                            .build_store(ys_gep, ys_allocas[i].unwrap())
                            .map_err(|e| JitError::Codegen(e.to_string()))?;
                    }
                }

                store_ctx_ptr(
                    &builder,
                    ctx_ptr,
                    ctx_offsets::CACHE_PTRS,
                    cache_ptrs_alloca,
                )?;
            }

            for (i, (_bytecode, num_features, cache_is_scalar)) in
                cache_bytecodes.iter().enumerate()
            {
                store_section_tables(&builder, ctx_ptr, &cache_tables[i], *num_features, &context)?;

                let (full_fn, partial_fn) = if *cache_is_scalar {
                    (
                        module
                            .get_function(&format!("cache_{i}_scalar_full"))
                            .unwrap(),
                        module
                            .get_function(&format!("cache_{i}_scalar_partial"))
                            .unwrap(),
                    )
                } else {
                    (
                        module
                            .get_function(&format!("cache_{i}_vector_full"))
                            .unwrap(),
                        module
                            .get_function(&format!("cache_{i}_vector_partial"))
                            .unwrap(),
                    )
                };

                emit_batch_loop(
                    &builder,
                    &context,
                    *num_features,
                    lanes,
                    full_fn,
                    partial_fn,
                    ctx_ptr,
                    BatchOutput::Cache {
                        xs_ptr: xs_allocas[i],
                        ys_ptr: ys_allocas[i],
                        is_scalar: *cache_is_scalar,
                    },
                )?;
            }

            store_section_tables(&builder, ctx_ptr, &main_tables, main_num_features, &context)?;

            let (main_full_fn, main_partial_fn) = if is_scalar {
                (
                    module.get_function("main_scalar_full").unwrap(),
                    module.get_function("main_scalar_partial").unwrap(),
                )
            } else {
                (
                    module.get_function("main_vector_full").unwrap(),
                    module.get_function("main_vector_partial").unwrap(),
                )
            };

            emit_batch_loop(
                &builder,
                &context,
                main_num_features,
                lanes,
                main_full_fn,
                main_partial_fn,
                ctx_ptr,
                BatchOutput::Main {
                    output_ptr,
                    is_scalar,
                },
            )?;

            builder
                .build_return(None)
                .map_err(|e| JitError::Codegen(e.to_string()))?;

            verified_execution_engine(module)?
        };

        let execute_all_jit: JitFunction<ExecuteAllFn> = unsafe {
            execution_engine
                .get_function("execute_all")
                .map_err(|e| JitError::Module(e.to_string()))?
        };
        let raw_execute_all: ExecuteAllFn = unsafe { execute_all_jit.as_raw() };
        drop(execute_all_jit);

        // The function pointer needs the code of the engine, as in `compile`.
        std::mem::forget(execution_engine);

        Ok(JitKernel {
            _context: context,
            vector_fn_full: None,
            vector_fn_partial: None,
            scalar_fn_full: None,
            scalar_fn_partial: None,
            is_scalar,
            lanes: lanes as usize,
            execute_all: Some(raw_execute_all),
        })
    }
}

impl Default for JitCompiler {
    fn default() -> Self {
        Self::new().expect("Failed to create JIT compiler")
    }
}

/// Give `module` the triple and the data layout of this machine.
///
/// The data layout is the same for every CPU of a target.
fn set_native_layout(module: &Module<'_>) -> Result<(), JitError> {
    let triple = TargetMachine::get_default_triple();
    module.set_triple(&triple);
    let layout = Target::from_triple(&triple)
        .map_err(|e| JitError::Module(e.to_string()))?
        .create_target_machine(
            &triple,
            "generic",
            "",
            OptimizationLevel::Aggressive,
            RelocMode::Default,
            CodeModel::JITDefault,
        )
        .ok_or_else(|| JitError::Module("Failed to create target machine".to_string()))?
        .get_target_data()
        .get_data_layout();
    module.set_data_layout(&layout);
    Ok(())
}

/// Verify `module` and hand it to an execution engine.
///
/// The optimization level applies to code generation. No pass runs on the LLVM
/// IR, and nothing is inlined.
fn verified_execution_engine<'ctx>(
    module: Module<'ctx>,
) -> Result<ExecutionEngine<'ctx>, JitError> {
    module.verify().map_err(|e| {
        JitError::Codegen(format!(
            "Module verification failed: {}",
            e.to_string_lossy()
        ))
    })?;
    module
        .create_jit_execution_engine(OptimizationLevel::Aggressive)
        .map_err(|e| JitError::Module(e.to_string()))
}

// ============================================================================
// Cached Compilation Helpers
// ============================================================================

/// Whether every cache read of `bytecode` takes an entry below the feature
/// count of the cache it reads.
fn cache_reads_stay_below_the_padding(
    bytecode: &ByteCode,
    cache_bytecodes: &[(ByteCode, usize, bool)],
) -> bool {
    bytecode.instructions().iter().all(|instr| match *instr {
        Instruction::LoadCacheValue {
            load_idx,
            cache_idx,
            ..
        } => {
            let (_, num_features, _) = cache_bytecodes[cache_idx as usize];
            bytecode.cache_load_resolved()[load_idx as usize]
                .iter()
                .all(|entry| *entry < num_features)
        }
        _ => true,
    })
}

/// Output destination for a batch loop.
enum BatchOutput<'ctx> {
    /// A cache buffer, with the x and the y values apart.
    Cache {
        xs_ptr: PointerValue<'ctx>,
        ys_ptr: Option<PointerValue<'ctx>>,
        is_scalar: bool,
    },
    /// The output, with the x and the y value of a feature side by side.
    Main {
        output_ptr: PointerValue<'ctx>,
        is_scalar: bool,
    },
}

/// Store a pointer value into a JitContext field at the given byte offset.
fn store_ctx_ptr<'ctx>(
    builder: &Builder<'ctx>,
    ctx_ptr: PointerValue<'ctx>,
    offset: usize,
    value: PointerValue<'ctx>,
) -> Result<(), JitError> {
    let context = builder.get_insert_block().unwrap().get_context();
    let field_ptr = unsafe {
        builder.build_gep(
            context.i8_type(),
            ctx_ptr,
            &[context.i64_type().const_int(offset as u64, false)],
            "ctx_field",
        )
    }
    .map_err(|e| JitError::Codegen(e.to_string()))?;
    builder
        .build_store(field_ptr, value)
        .map_err(|e| JitError::Codegen(e.to_string()))?;
    Ok(())
}

/// Store an integer value into a JitContext field at the given byte offset.
fn store_ctx_value<'ctx>(
    builder: &Builder<'ctx>,
    ctx_ptr: PointerValue<'ctx>,
    offset: usize,
    value: IntValue<'ctx>,
) -> Result<(), JitError> {
    let context = builder.get_insert_block().unwrap().get_context();
    let field_ptr = unsafe {
        builder.build_gep(
            context.i8_type(),
            ctx_ptr,
            &[context.i64_type().const_int(offset as u64, false)],
            "ctx_field",
        )
    }
    .map_err(|e| JitError::Codegen(e.to_string()))?;
    builder
        .build_store(field_ptr, value)
        .map_err(|e| JitError::Codegen(e.to_string()))?;
    Ok(())
}

/// Embed a `load_resolved` table as LLVM global constants.
///
/// Each inner `Vec<(usize, i32)>` becomes a global `[{i64, i32} x N]` array.
/// Returns a pointer array global pointing to each inner array.
fn embed_load_resolved_globals<'ctx>(
    context: &'ctx Context,
    module: &Module<'ctx>,
    prefix: &str,
    load_resolved: &[Vec<(usize, i32)>],
) -> PointerValue<'ctx> {
    let ptr_type = context.ptr_type(AddressSpace::default());

    if load_resolved.is_empty() {
        return ptr_type.const_null();
    }

    let struct_type = context.struct_type(
        &[context.i64_type().into(), context.i32_type().into()],
        false,
    );

    let mut ptrs: Vec<PointerValue<'ctx>> = Vec::with_capacity(load_resolved.len());
    for (i, entries) in load_resolved.iter().enumerate() {
        if entries.is_empty() {
            ptrs.push(ptr_type.const_null());
            continue;
        }
        let values: Vec<_> = entries
            .iter()
            .map(|(n, s)| {
                struct_type.const_named_struct(&[
                    context.i64_type().const_int(*n as u64, false).into(),
                    context.i32_type().const_int(*s as u64, true).into(),
                ])
            })
            .collect();
        let array_type = struct_type.array_type(values.len() as u32);
        let init = struct_type.const_array(&values);
        let name = format!("{prefix}_load_resolved_{i}");
        let global = module.add_global(array_type, None, &name);
        global.set_initializer(&init);
        global.set_constant(true);
        global.set_unnamed_addr(true);
        ptrs.push(global.as_pointer_value());
    }

    let outer_name = format!("{prefix}_load_resolved_ptrs");
    embed_ptr_array(context, module, &outer_name, &ptrs)
}

/// Embed a `Vec<Vec<f64>>` table (shift_resolved) as LLVM global constants.
fn embed_f64_table_globals<'ctx>(
    context: &'ctx Context,
    module: &Module<'ctx>,
    prefix: &str,
    table_name: &str,
    data: &[Vec<f64>],
) -> PointerValue<'ctx> {
    let ptr_type = context.ptr_type(AddressSpace::default());
    let f64_type = context.f64_type();

    if data.is_empty() {
        return ptr_type.const_null();
    }

    let mut ptrs: Vec<PointerValue<'ctx>> = Vec::with_capacity(data.len());
    for (i, entries) in data.iter().enumerate() {
        if entries.is_empty() {
            ptrs.push(ptr_type.const_null());
            continue;
        }
        let values: Vec<_> = entries.iter().map(|&v| f64_type.const_float(v)).collect();
        let array_type = f64_type.array_type(values.len() as u32);
        let init = f64_type.const_array(&values);
        let name = format!("{prefix}_{table_name}_{i}");
        let global = module.add_global(array_type, None, &name);
        global.set_initializer(&init);
        global.set_constant(true);
        global.set_unnamed_addr(true);
        ptrs.push(global.as_pointer_value());
    }

    let outer_name = format!("{prefix}_{table_name}_ptrs");
    embed_ptr_array(context, module, &outer_name, &ptrs)
}

/// Embed a `Vec<Vec<usize>>` table (static_load_resolved) as LLVM global constants.
fn embed_usize_table_globals<'ctx>(
    context: &'ctx Context,
    module: &Module<'ctx>,
    prefix: &str,
    table_name: &str,
    data: &[Vec<usize>],
) -> PointerValue<'ctx> {
    let ptr_type = context.ptr_type(AddressSpace::default());
    let i64_type = context.i64_type();

    if data.is_empty() {
        return ptr_type.const_null();
    }

    let mut ptrs: Vec<PointerValue<'ctx>> = Vec::with_capacity(data.len());
    for (i, entries) in data.iter().enumerate() {
        if entries.is_empty() {
            ptrs.push(ptr_type.const_null());
            continue;
        }
        let values: Vec<_> = entries
            .iter()
            .map(|&v| i64_type.const_int(v as u64, false))
            .collect();
        let array_type = i64_type.array_type(values.len() as u32);
        let init = i64_type.const_array(&values);
        let name = format!("{prefix}_{table_name}_{i}");
        let global = module.add_global(array_type, None, &name);
        global.set_initializer(&init);
        global.set_constant(true);
        global.set_unnamed_addr(true);
        ptrs.push(global.as_pointer_value());
    }

    let outer_name = format!("{prefix}_{table_name}_ptrs");
    embed_ptr_array(context, module, &outer_name, &ptrs)
}

/// Embed a `Vec<Vec<bool>>` table (concat/flatten/abs select) as LLVM global constants.
fn embed_bool_table_globals<'ctx>(
    context: &'ctx Context,
    module: &Module<'ctx>,
    prefix: &str,
    table_name: &str,
    data: &[Vec<bool>],
) -> PointerValue<'ctx> {
    let ptr_type = context.ptr_type(AddressSpace::default());
    let i8_type = context.i8_type();

    if data.is_empty() {
        return ptr_type.const_null();
    }

    let mut ptrs: Vec<PointerValue<'ctx>> = Vec::with_capacity(data.len());
    for (i, entries) in data.iter().enumerate() {
        if entries.is_empty() {
            ptrs.push(ptr_type.const_null());
            continue;
        }
        let values: Vec<_> = entries
            .iter()
            .map(|&v| i8_type.const_int(v as u64, false))
            .collect();
        let array_type = i8_type.array_type(values.len() as u32);
        let init = i8_type.const_array(&values);
        let name = format!("{prefix}_{table_name}_{i}");
        let global = module.add_global(array_type, None, &name);
        global.set_initializer(&init);
        global.set_constant(true);
        global.set_unnamed_addr(true);
        ptrs.push(global.as_pointer_value());
    }

    let outer_name = format!("{prefix}_{table_name}_ptrs");
    embed_ptr_array(context, module, &outer_name, &ptrs)
}

/// Create an LLVM global constant array of pointers.
fn embed_ptr_array<'ctx>(
    context: &'ctx Context,
    module: &Module<'ctx>,
    name: &str,
    ptrs: &[PointerValue<'ctx>],
) -> PointerValue<'ctx> {
    let ptr_type = context.ptr_type(AddressSpace::default());
    let array_type = ptr_type.array_type(ptrs.len() as u32);
    let init = ptr_type.const_array(ptrs);
    let global = module.add_global(array_type, None, name);
    global.set_initializer(&init);
    global.set_constant(true);
    global.set_unnamed_addr(true);
    global.as_pointer_value()
}

/// Addresses of the index tables of one bytecode, embedded as constants.
struct EmbeddedTables<'ctx> {
    load_resolved: PointerValue<'ctx>,
    shift_resolved: PointerValue<'ctx>,
    static_load_resolved: PointerValue<'ctx>,
    concat_select: PointerValue<'ctx>,
    flatten_select: PointerValue<'ctx>,
    abs_select: PointerValue<'ctx>,
}

fn embed_bytecode_tables<'ctx>(
    context: &'ctx Context,
    module: &Module<'ctx>,
    prefix: &str,
    bytecode: &ByteCode,
) -> EmbeddedTables<'ctx> {
    EmbeddedTables {
        load_resolved: embed_load_resolved_globals(
            context,
            module,
            prefix,
            bytecode.load_resolved(),
        ),
        shift_resolved: embed_f64_table_globals(
            context,
            module,
            prefix,
            "shift_resolved",
            bytecode.shift_resolved(),
        ),
        static_load_resolved: embed_usize_table_globals(
            context,
            module,
            prefix,
            "static_load_resolved",
            bytecode.static_load_resolved(),
        ),
        concat_select: embed_bool_table_globals(
            context,
            module,
            prefix,
            "concat_select",
            bytecode.concat_select_resolved(),
        ),
        flatten_select: embed_bool_table_globals(
            context,
            module,
            prefix,
            "flatten_select",
            bytecode.flatten_select_resolved(),
        ),
        abs_select: embed_bool_table_globals(
            context,
            module,
            prefix,
            "abs_select",
            bytecode.abs_select_resolved(),
        ),
    }
}

/// Store the tables and the number of features of a section in the context.
fn store_section_tables<'ctx>(
    builder: &Builder<'ctx>,
    ctx_ptr: PointerValue<'ctx>,
    tables: &EmbeddedTables<'ctx>,
    num_features: usize,
    context: &'ctx Context,
) -> Result<(), JitError> {
    store_ctx_ptr(
        builder,
        ctx_ptr,
        ctx_offsets::LOAD_RESOLVED,
        tables.load_resolved,
    )?;
    store_ctx_ptr(
        builder,
        ctx_ptr,
        ctx_offsets::SHIFT_RESOLVED,
        tables.shift_resolved,
    )?;
    store_ctx_ptr(
        builder,
        ctx_ptr,
        ctx_offsets::STATIC_LOAD_RESOLVED,
        tables.static_load_resolved,
    )?;
    store_ctx_ptr(
        builder,
        ctx_ptr,
        ctx_offsets::CONCAT_SELECT_RESOLVED,
        tables.concat_select,
    )?;
    store_ctx_ptr(
        builder,
        ctx_ptr,
        ctx_offsets::FLATTEN_SELECT_RESOLVED,
        tables.flatten_select,
    )?;
    store_ctx_ptr(
        builder,
        ctx_ptr,
        ctx_offsets::ABS_SELECT_RESOLVED,
        tables.abs_select,
    )?;
    store_ctx_value(
        builder,
        ctx_ptr,
        ctx_offsets::NUM_FEATURES,
        context.i64_type().const_int(num_features as u64, false),
    )?;
    Ok(())
}

/// Emit a loop over the full batches of a section and a call for the rest.
#[allow(clippy::too_many_arguments)]
fn emit_batch_loop<'ctx>(
    builder: &Builder<'ctx>,
    context: &'ctx Context,
    num_features: usize,
    lanes: u32,
    full_fn: FunctionValue<'ctx>,
    partial_fn: FunctionValue<'ctx>,
    ctx_ptr: PointerValue<'ctx>,
    output: BatchOutput<'ctx>,
) -> Result<(), JitError> {
    let i64_type = context.i64_type();
    let f64_type = context.f64_type();
    let lanes_val = i64_type.const_int(lanes as u64, false);

    let full_batches = num_features / lanes as usize;
    let remainder = num_features % lanes as usize;
    let has_partial = remainder != 0;

    let current_fn = builder.get_insert_block().unwrap().get_parent().unwrap();

    let is_scalar_output = match &output {
        BatchOutput::Cache { is_scalar, .. } => *is_scalar,
        BatchOutput::Main { is_scalar, .. } => *is_scalar,
    };

    let tmp_xs = builder
        .build_alloca(f64_type.array_type(lanes), "tmp_xs")
        .map_err(|e| JitError::Codegen(e.to_string()))?;
    tmp_xs.as_instruction().unwrap().set_alignment(32).unwrap();

    let tmp_ys = if !is_scalar_output {
        let a = builder
            .build_alloca(f64_type.array_type(lanes), "tmp_ys")
            .map_err(|e| JitError::Codegen(e.to_string()))?;
        a.as_instruction().unwrap().set_alignment(32).unwrap();
        Some(a)
    } else {
        None
    };

    if full_batches > 0 {
        let loop_header = context.append_basic_block(current_fn, "batch_header");
        let loop_body = context.append_basic_block(current_fn, "batch_body");
        let loop_exit = context.append_basic_block(current_fn, "batch_exit");

        builder
            .build_unconditional_branch(loop_header)
            .map_err(|e| JitError::Codegen(e.to_string()))?;

        builder.position_at_end(loop_header);
        let batch_phi = builder
            .build_phi(i64_type, "batch")
            .map_err(|e| JitError::Codegen(e.to_string()))?;
        let batch = batch_phi.as_basic_value().into_int_value();
        let full_batches_val = i64_type.const_int(full_batches as u64, false);
        let done = builder
            .build_int_compare(IntPredicate::UGE, batch, full_batches_val, "done")
            .map_err(|e| JitError::Codegen(e.to_string()))?;
        builder
            .build_conditional_branch(done, loop_exit, loop_body)
            .map_err(|e| JitError::Codegen(e.to_string()))?;

        builder.position_at_end(loop_body);

        // k_base = batch * lanes
        let k_base = builder
            .build_int_mul(batch, lanes_val, "k_base")
            .map_err(|e| JitError::Codegen(e.to_string()))?;

        store_ctx_value(builder, ctx_ptr, ctx_offsets::K_BASE, k_base)?;

        emit_batch_call_and_store(
            builder, context, &output, full_fn, ctx_ptr, k_base, tmp_xs, tmp_ys, lanes,
        )?;

        let next_batch = builder
            .build_int_add(batch, i64_type.const_int(1, false), "next_batch")
            .map_err(|e| JitError::Codegen(e.to_string()))?;

        let loop_body_end = builder.get_insert_block().unwrap();
        builder
            .build_unconditional_branch(loop_header)
            .map_err(|e| JitError::Codegen(e.to_string()))?;

        batch_phi.add_incoming(&[
            (
                &i64_type.const_int(0, false),
                loop_header.get_previous_basic_block().unwrap(),
            ),
            (&next_batch, loop_body_end),
        ]);

        builder.position_at_end(loop_exit);
    }

    if has_partial {
        let partial_k_base = i64_type.const_int((full_batches * lanes as usize) as u64, false);

        store_ctx_value(builder, ctx_ptr, ctx_offsets::K_BASE, partial_k_base)?;

        emit_batch_call_and_store(
            builder,
            context,
            &output,
            partial_fn,
            ctx_ptr,
            partial_k_base,
            tmp_xs,
            tmp_ys,
            remainder as u32,
        )?;
    }

    Ok(())
}

/// Call a batch function and store its results.
///
/// `num_to_copy` is the number of lanes that contain a feature: `lanes`, or
/// `num_features % lanes` for the last batch.
#[allow(clippy::too_many_arguments)]
fn emit_batch_call_and_store<'ctx>(
    builder: &Builder<'ctx>,
    context: &'ctx Context,
    output: &BatchOutput<'ctx>,
    batch_fn: FunctionValue<'ctx>,
    ctx_ptr: PointerValue<'ctx>,
    k_base: IntValue<'ctx>,
    tmp_xs: PointerValue<'ctx>,
    tmp_ys: Option<PointerValue<'ctx>>,
    num_to_copy: u32,
) -> Result<(), JitError> {
    let f64_type = context.f64_type();
    let i64_type = context.i64_type();

    match output {
        BatchOutput::Cache {
            xs_ptr,
            ys_ptr,
            is_scalar,
        } => {
            // The batch function writes into the cache buffer.
            let offset_xs =
                unsafe { builder.build_gep(f64_type, *xs_ptr, &[k_base], "cache_xs_offset") }
                    .map_err(|e| JitError::Codegen(e.to_string()))?;

            if *is_scalar {
                builder
                    .build_call(batch_fn, &[ctx_ptr.into(), offset_xs.into()], "")
                    .map_err(|e| JitError::Codegen(e.to_string()))?;
            } else {
                let offset_ys = unsafe {
                    builder.build_gep(f64_type, ys_ptr.unwrap(), &[k_base], "cache_ys_offset")
                }
                .map_err(|e| JitError::Codegen(e.to_string()))?;

                builder
                    .build_call(
                        batch_fn,
                        &[ctx_ptr.into(), offset_xs.into(), offset_ys.into()],
                        "",
                    )
                    .map_err(|e| JitError::Codegen(e.to_string()))?;
            }
        }

        BatchOutput::Main {
            output_ptr,
            is_scalar,
        } => {
            if *is_scalar {
                // The batch function stores a whole vector, which needs an alignment of 32
                // bytes. The output has 8, and the values go through a buffer.
                builder
                    .build_call(batch_fn, &[ctx_ptr.into(), tmp_xs.into()], "")
                    .map_err(|e| JitError::Codegen(e.to_string()))?;

                for i in 0..num_to_copy {
                    let idx = i64_type.const_int(i as u64, false);
                    let src = unsafe { builder.build_gep(f64_type, tmp_xs, &[idx], "tmp_xs_i") }
                        .map_err(|e| JitError::Codegen(e.to_string()))?;
                    let val = builder
                        .build_load(f64_type, src, "tmp_v")
                        .map_err(|e| JitError::Codegen(e.to_string()))?;

                    let out_idx = builder
                        .build_int_add(k_base, idx, "out_idx")
                        .map_err(|e| JitError::Codegen(e.to_string()))?;
                    let dst =
                        unsafe { builder.build_gep(f64_type, *output_ptr, &[out_idx], "out_i") }
                            .map_err(|e| JitError::Codegen(e.to_string()))?;
                    builder
                        .build_store(dst, val)
                        .map_err(|e| JitError::Codegen(e.to_string()))?;
                }
            } else {
                let ys = tmp_ys.unwrap();

                builder
                    .build_call(batch_fn, &[ctx_ptr.into(), tmp_xs.into(), ys.into()], "")
                    .map_err(|e| JitError::Codegen(e.to_string()))?;

                // Interleave: output[(k_base + i) * 2 + 0] = xs[i],
                //             output[(k_base + i) * 2 + 1] = ys[i]
                for i in 0..num_to_copy {
                    let idx = i64_type.const_int(i as u64, false);

                    let xs_ptr_i = unsafe { builder.build_gep(f64_type, tmp_xs, &[idx], "xs_i") }
                        .map_err(|e| JitError::Codegen(e.to_string()))?;
                    let xs_val = builder
                        .build_load(f64_type, xs_ptr_i, "xs_v")
                        .map_err(|e| JitError::Codegen(e.to_string()))?;

                    let ys_ptr_i = unsafe { builder.build_gep(f64_type, ys, &[idx], "ys_i") }
                        .map_err(|e| JitError::Codegen(e.to_string()))?;
                    let ys_val = builder
                        .build_load(f64_type, ys_ptr_i, "ys_v")
                        .map_err(|e| JitError::Codegen(e.to_string()))?;

                    let k_plus_i = builder
                        .build_int_add(k_base, idx, "k_plus_i")
                        .map_err(|e| JitError::Codegen(e.to_string()))?;
                    let out_idx_x = builder
                        .build_int_mul(k_plus_i, i64_type.const_int(2, false), "out_idx_x")
                        .map_err(|e| JitError::Codegen(e.to_string()))?;
                    let out_idx_y = builder
                        .build_int_add(out_idx_x, i64_type.const_int(1, false), "out_idx_y")
                        .map_err(|e| JitError::Codegen(e.to_string()))?;

                    let out_ptr_x =
                        unsafe { builder.build_gep(f64_type, *output_ptr, &[out_idx_x], "out_x") }
                            .map_err(|e| JitError::Codegen(e.to_string()))?;
                    builder
                        .build_store(out_ptr_x, xs_val)
                        .map_err(|e| JitError::Codegen(e.to_string()))?;

                    let out_ptr_y =
                        unsafe { builder.build_gep(f64_type, *output_ptr, &[out_idx_y], "out_y") }
                            .map_err(|e| JitError::Codegen(e.to_string()))?;
                    builder
                        .build_store(out_ptr_y, ys_val)
                        .map_err(|e| JitError::Codegen(e.to_string()))?;
                }
            }
        }
    }

    Ok(())
}

// ============================================================================
// Function Builders
// ============================================================================

/// Build scalar output function.
fn build_scalar_function<'ctx>(
    context: &'ctx Context,
    module: &Module<'ctx>,
    builder: &Builder<'ctx>,
    bytecode: &ByteCode,
    load_mode: LoadMode,
    fn_name: &str,
    lanes: u32,
) -> Result<(), JitError> {
    let ptr_type = context.ptr_type(AddressSpace::default());

    // fn(ctx: *const JitContext, out: *mut f64)
    let fn_type = context
        .void_type()
        .fn_type(&[ptr_type.into(), ptr_type.into()], false);

    let function = module.add_function(fn_name, fn_type, None);
    let entry = context.append_basic_block(function, "entry");
    builder.position_at_end(entry);

    let ctx_ptr = function.get_nth_param(0).unwrap().into_pointer_value();
    let out_ptr = function.get_nth_param(1).unwrap().into_pointer_value();

    let result = process_instructions(
        context, module, builder, bytecode, ctx_ptr, load_mode, lanes,
    )?;

    store_scalar_results(builder, result, out_ptr);

    builder
        .build_return(None)
        .map_err(|e| JitError::Codegen(e.to_string()))?;

    Ok(())
}

/// Build vector output function.
fn build_vector_function<'ctx>(
    context: &'ctx Context,
    module: &Module<'ctx>,
    builder: &Builder<'ctx>,
    bytecode: &ByteCode,
    load_mode: LoadMode,
    fn_name: &str,
    lanes: u32,
) -> Result<(), JitError> {
    let ptr_type = context.ptr_type(AddressSpace::default());

    // fn(ctx: *const JitContext, out_xs: *mut f64, out_ys: *mut f64)
    let fn_type = context
        .void_type()
        .fn_type(&[ptr_type.into(), ptr_type.into(), ptr_type.into()], false);

    let function = module.add_function(fn_name, fn_type, None);
    let entry = context.append_basic_block(function, "entry");
    builder.position_at_end(entry);

    let ctx_ptr = function.get_nth_param(0).unwrap().into_pointer_value();
    let out_xs_ptr = function.get_nth_param(1).unwrap().into_pointer_value();
    let out_ys_ptr = function.get_nth_param(2).unwrap().into_pointer_value();

    let result = process_instructions(
        context, module, builder, bytecode, ctx_ptr, load_mode, lanes,
    )?;

    store_vector_results(builder, result, out_xs_ptr, out_ys_ptr);

    builder
        .build_return(None)
        .map_err(|e| JitError::Codegen(e.to_string()))?;

    Ok(())
}

// ============================================================================
// Instruction Processing
// ============================================================================

/// Pop a value from the JIT stack, returning an error on underflow.
fn pop_stack<'ctx>(stack: &mut Vec<JitStackValue<'ctx>>) -> Result<JitStackValue<'ctx>, JitError> {
    stack
        .pop()
        .ok_or_else(|| JitError::Codegen("stack underflow: malformed bytecode".into()))
}

/// Embed the entries a cache load reads as a constant array and return its
/// address.
fn get_cache_load_resolved_global<'ctx>(
    context: &'ctx Context,
    module: &Module<'ctx>,
    load_idx: usize,
    cache_load_resolved: &[Vec<usize>],
) -> PointerValue<'ctx> {
    let i64_type = context.i64_type();

    if load_idx >= cache_load_resolved.len() || cache_load_resolved[load_idx].is_empty() {
        // A sequential load does not read the table.
        return context.ptr_type(AddressSpace::default()).const_null();
    }

    let resolved = &cache_load_resolved[load_idx];
    let values: Vec<_> = resolved
        .iter()
        .map(|&idx| i64_type.const_int(idx as u64, false))
        .collect();
    let array_type = i64_type.array_type(values.len() as u32);
    let array_val = i64_type.const_array(&values);

    let global_name = format!("cache_load_resolved_{load_idx}");
    let global = module.add_global(array_type, None, &global_name);
    global.set_initializer(&array_val);
    global.set_constant(true);
    global.set_unnamed_addr(true);

    global.as_pointer_value()
}

/// What a load reads: its source, and the entry each feature takes from it.
///
/// Two loads with one key read the same values wherever they are computed for
/// the same rows. The width of a read is not part of its key: bytecode
/// finalization refuses one source declared at two widths.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum LoadKey<'a> {
    Temporal {
        source_idx: u32,
        resolved: &'a [(usize, i32)],
    },
    Static {
        source_idx: u32,
        resolved: &'a [usize],
    },
    Cache {
        cache_idx: u32,
        resolved: &'a [usize],
    },
}

impl<'a> LoadKey<'a> {
    /// The key of a load from a source or a cache, and `None` for every other
    /// instruction. `LoadShiftValue` has none: its table contains floats, which
    /// have no hash.
    fn of(instruction: Instruction, bytecode: &'a ByteCode) -> Option<Self> {
        match instruction {
            Instruction::LoadValue {
                load_idx,
                source_idx,
            } => Some(LoadKey::Temporal {
                source_idx,
                resolved: &bytecode.load_resolved()[load_idx as usize],
            }),
            Instruction::LoadStaticValue {
                load_idx,
                source_idx,
            } => Some(LoadKey::Static {
                source_idx,
                resolved: &bytecode.static_load_resolved()[load_idx as usize],
            }),
            Instruction::LoadCacheValue {
                load_idx,
                cache_idx,
                ..
            } => Some(LoadKey::Cache {
                cache_idx,
                resolved: &bytecode.cache_load_resolved()[load_idx as usize],
            }),
            _ => None,
        }
    }
}

/// The rows a stretch of instructions is computed for, one per lane, and the
/// values already loaded for them.
///
/// A loaded value dominates each of its later uses: a generated function is one
/// basic block.
struct RowScope<'a, 'ctx> {
    rows: Vec<IntValue<'ctx>>,
    loaded: HashMap<LoadKey<'a>, JitStackValue<'ctx>>,
}

impl<'ctx> RowScope<'_, 'ctx> {
    fn at(rows: Vec<IntValue<'ctx>>) -> Self {
        Self {
            rows,
            loaded: HashMap::new(),
        }
    }
}

/// Process bytecode instructions and build IR.
///
/// A load from a source or a cache is emitted once per row scope, and every
/// repetition takes the value of the first. A reduction repeats its whole
/// operand per feature it reduces, and over the pairs of two point sets those
/// repetitions read each point many times.
fn process_instructions<'ctx>(
    context: &'ctx Context,
    module: &Module<'ctx>,
    builder: &Builder<'ctx>,
    bytecode: &ByteCode,
    ctx_ptr: PointerValue<'ctx>,
    load_mode: LoadMode,
    lanes: u32,
) -> Result<JitStackValue<'ctx>, JitError> {
    let mut stack: Vec<JitStackValue<'ctx>> = Vec::with_capacity(8);

    let env = LlvmEnv { context, builder };

    // An edge fill pushes the rows it picks and the mask closing it pops them
    // again. Every load reads from the top of this stack.
    let mut scopes = vec![RowScope::at(timestamp_rows(&env, ctx_ptr, lanes))];

    for instr in bytecode.instructions() {
        let load_key = LoadKey::of(*instr, bytecode);
        if let Some(loaded) = load_key.and_then(|key| current_scope(&mut scopes).loaded.get(&key)) {
            stack.push(*loaded);
            continue;
        }

        match *instr {
            Instruction::Const(v) => {
                let val = emit_const(context, builder, v, lanes);
                stack.push(val);
            }

            Instruction::LoadValue {
                load_idx,
                source_idx,
            } => {
                let has_shift = bytecode.load_has_shift()[load_idx as usize];
                let is_sequential = bytecode.load_is_sequential()[load_idx as usize];
                let constant_shift = bytecode.load_constant_shift()[load_idx as usize];
                let is_scalar = bytecode.load_dimensionality()[load_idx as usize] == 1;
                let moved_rows = scopes.len() > 1;
                let val = emit_load_value(
                    &env,
                    ctx_ptr,
                    &current_scope(&mut scopes).rows,
                    moved_rows,
                    load_idx as usize,
                    source_idx as usize,
                    has_shift,
                    is_sequential,
                    constant_shift,
                    is_scalar,
                    load_mode,
                    lanes,
                );
                stack.push(val);
            }

            Instruction::LoadShiftValue { shift_idx } => {
                let val =
                    emit_load_shift_value(&env, ctx_ptr, shift_idx as usize, load_mode, lanes);
                stack.push(val);
            }

            Instruction::LoadStaticValue {
                load_idx,
                source_idx,
            } => {
                let val = emit_load_static_value(
                    &env,
                    ctx_ptr,
                    load_idx as usize,
                    source_idx as usize,
                    bytecode.static_load_dimensionality()[load_idx as usize] == 1,
                    load_mode,
                    lanes,
                );
                stack.push(val);
            }

            Instruction::Magnitude => {
                let v = pop_stack(&mut stack)?;
                let result = emit_magnitude(context, module, builder, v, lanes);
                stack.push(result);
            }

            Instruction::Angle2 => {
                let v = pop_stack(&mut stack)?;
                let result = emit_angle2(context, module, builder, v, lanes);
                stack.push(result);
            }

            Instruction::Displacement => {
                let to = pop_stack(&mut stack)?;
                let from = pop_stack(&mut stack)?;
                let result = emit_displacement(builder, from, to);
                stack.push(result);
            }

            Instruction::AngleBetween => {
                let b = pop_stack(&mut stack)?;
                let a = pop_stack(&mut stack)?;
                let result = emit_angle_between(context, module, builder, a, b, lanes);
                stack.push(result);
            }

            Instruction::Project => {
                let onto = pop_stack(&mut stack)?;
                let target = pop_stack(&mut stack)?;
                let result = emit_project(builder, target, onto);
                stack.push(result);
            }

            Instruction::ProjectScalar => {
                let onto = pop_stack(&mut stack)?;
                let target = pop_stack(&mut stack)?;
                let result = emit_project_scalar(context, builder, target, onto, lanes);
                stack.push(result);
            }

            Instruction::ProjectComponents => {
                let onto = pop_stack(&mut stack)?;
                let target = pop_stack(&mut stack)?;
                let result = emit_project_components(context, module, builder, target, onto, lanes);
                stack.push(result);
            }

            Instruction::Reject => {
                let onto = pop_stack(&mut stack)?;
                let target = pop_stack(&mut stack)?;
                let result = emit_reject(builder, target, onto);
                stack.push(result);
            }

            Instruction::Alignment => {
                let b = pop_stack(&mut stack)?;
                let a = pop_stack(&mut stack)?;
                let result = emit_alignment(context, module, builder, a, b, lanes);
                stack.push(result);
            }

            Instruction::VecAdd
            | Instruction::VecSub
            | Instruction::VecMul
            | Instruction::VecDiv => {
                let op = match instr {
                    Instruction::VecAdd => ArithOp::Add,
                    Instruction::VecSub => ArithOp::Sub,
                    Instruction::VecMul => ArithOp::Mul,
                    _ => ArithOp::Div,
                };
                let r = pop_stack(&mut stack)?;
                let l = pop_stack(&mut stack)?;
                stack.push(emit_vec_binary(builder, l, r, op));
            }

            Instruction::ScalarAdd
            | Instruction::ScalarSub
            | Instruction::ScalarMul
            | Instruction::ScalarDiv => {
                let op = match instr {
                    Instruction::ScalarAdd => ArithOp::Add,
                    Instruction::ScalarSub => ArithOp::Sub,
                    Instruction::ScalarMul => ArithOp::Mul,
                    _ => ArithOp::Div,
                };
                let r = pop_stack(&mut stack)?;
                let l = pop_stack(&mut stack)?;
                stack.push(emit_scalar_binary(context, builder, l, r, op, lanes));
            }

            Instruction::ScalarMin { exclude_nan } | Instruction::ScalarMax { exclude_nan } => {
                let op = if matches!(instr, Instruction::ScalarMin { .. }) {
                    MinMaxOp::Min { exclude_nan }
                } else {
                    MinMaxOp::Max { exclude_nan }
                };
                let r = pop_stack(&mut stack)?;
                let l = pop_stack(&mut stack)?;
                stack.push(emit_scalar_minmax(
                    context, module, builder, l, r, lanes, op,
                ));
            }

            Instruction::ScaleVecMul | Instruction::ScaleVecDiv => {
                let op = if matches!(instr, Instruction::ScaleVecMul) {
                    ArithOp::Mul
                } else {
                    ArithOp::Div
                };
                let s = pop_stack(&mut stack)?;
                let v = pop_stack(&mut stack)?;
                stack.push(emit_scale_vec(builder, v, s, op));
            }

            Instruction::ConcatenateSelect { select_idx } => {
                let right = pop_stack(&mut stack)?;
                let left = pop_stack(&mut stack)?;
                let result = emit_select_operation(
                    context,
                    None,
                    builder,
                    ctx_ptr,
                    SelectInputs {
                        primary: left,
                        secondary: Some(right),
                    },
                    select_idx as usize,
                    load_mode,
                    lanes,
                    SelectKind::Concatenate,
                );
                stack.push(result);
            }

            Instruction::FlattenSelect { select_idx } => {
                let v = pop_stack(&mut stack)?;
                let result = emit_select_operation(
                    context,
                    None,
                    builder,
                    ctx_ptr,
                    SelectInputs {
                        primary: v,
                        secondary: None,
                    },
                    select_idx as usize,
                    load_mode,
                    lanes,
                    SelectKind::Flatten,
                );
                stack.push(result);
            }

            Instruction::ScalarWrapAngle => {
                let v = pop_stack(&mut stack)?;
                let result = emit_wrap_angle(context, module, builder, v, lanes);
                stack.push(result);
            }

            Instruction::FillNonFinite(value) => {
                let v = pop_stack(&mut stack)?;
                let result = emit_fill_non_finite(context, module, builder, v, value, lanes);
                stack.push(result);
            }

            Instruction::ScalarAbs { select_idx } => {
                let v = pop_stack(&mut stack)?;
                let result = emit_scalar_abs(
                    context, module, builder, ctx_ptr, bytecode, v, select_idx, load_mode, lanes,
                );
                stack.push(result);
            }

            Instruction::VectorAbs {
                select_idx,
                abs_x,
                abs_y,
            } => {
                let v = pop_stack(&mut stack)?;
                let result = emit_vector_abs(
                    context, module, builder, ctx_ptr, v, select_idx, abs_x, abs_y, load_mode,
                    lanes,
                );
                stack.push(result);
            }

            Instruction::LoadCacheValue {
                load_idx,
                cache_idx,
                is_scalar,
            } => {
                let is_sequential = bytecode.cache_load_is_sequential()[load_idx as usize];

                let resolved_global = get_cache_load_resolved_global(
                    context,
                    module,
                    load_idx as usize,
                    bytecode.cache_load_resolved(),
                );

                let val = emit_load_cache_value(
                    &env,
                    ctx_ptr,
                    load_idx as usize,
                    cache_idx as usize,
                    is_scalar,
                    is_sequential,
                    resolved_global,
                    load_mode,
                    lanes,
                );
                stack.push(val);
            }

            Instruction::EnterRowScope { mask_idx } => {
                let mask = &bytecode.row_masks()[mask_idx as usize];
                let scoped = emit_enter_row_scope(
                    &env,
                    module,
                    ctx_ptr,
                    &current_scope(&mut scopes).rows,
                    mask,
                    mask_idx as usize,
                    load_mode,
                    lanes,
                );
                scopes.push(RowScope::at(scoped));
            }

            Instruction::RowMask { mask_idx } => {
                let mask = &bytecode.row_masks()[mask_idx as usize];
                if matches!(mask.fill, Some(FillMode::Edge)) {
                    scopes.pop();
                }
                let value = pop_stack(&mut stack)?;
                let masked = emit_row_mask(
                    &env,
                    module,
                    ctx_ptr,
                    &current_scope(&mut scopes).rows,
                    value,
                    mask,
                    mask_idx as usize,
                    load_mode,
                    lanes,
                );
                stack.push(masked);
            }
        }

        if let (Some(key), Some(value)) = (load_key, stack.last()) {
            current_scope(&mut scopes).loaded.insert(key, *value);
        }
    }

    pop_stack(&mut stack)
}

/// The scope in force: the innermost edge fill's, or the timestamp being
/// computed where no edge fill is open.
fn current_scope<'s, 'a, 'ctx>(scopes: &'s mut [RowScope<'a, 'ctx>]) -> &'s mut RowScope<'a, 'ctx> {
    scopes
        .last_mut()
        .expect("the scope of the timestamp being computed is never popped")
}

// ============================================================================
// Result Storage
// ============================================================================

fn store_scalar_results<'ctx>(
    builder: &Builder<'ctx>,
    result: JitStackValue<'ctx>,
    out_ptr: PointerValue<'ctx>,
) {
    builder.build_store(out_ptr, result.xs).unwrap();
}

fn store_vector_results<'ctx>(
    builder: &Builder<'ctx>,
    result: JitStackValue<'ctx>,
    out_xs_ptr: PointerValue<'ctx>,
    out_ys_ptr: PointerValue<'ctx>,
) {
    builder.build_store(out_xs_ptr, result.xs).unwrap();
    builder.build_store(out_ys_ptr, result.ys).unwrap();
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use inkwell::values::{InstructionOpcode, InstructionValue};

    use super::*;
    use crate::builder::{ExprBuilder, StaticPoint};
    use crate::kernel::{CompileContext, compile_with_caches};
    use crate::logical::LogicalNode;
    use crate::physical::compile_bytecode;
    use crate::primitives::BroadcastMode;
    use crate::types::{CombineDim, Dimensionality, Point, Temporal, Unshifted};

    const LANES: u32 = 4;

    /// How many instructions matching `counted` the main program of `graph`
    /// is emitted with.
    fn count_emitted(
        graph: &Arc<LogicalNode>,
        load_mode: LoadMode,
        counted: fn(&InstructionValue) -> bool,
    ) -> usize {
        let ctx = CompileContext::from_ast(graph);
        let compiled = compile_with_caches(graph, &ctx).expect("lowering").main;
        let bytecode = compile_bytecode(&compiled.op_node, compiled.cardinality).expect("bytecode");

        let context = Context::create();
        let module = context.create_module("counted");
        let builder = context.create_builder();
        build_scalar_function(
            &context, &module, &builder, &bytecode, load_mode, "counted", LANES,
        )
        .expect("emission");

        module
            .get_function("counted")
            .expect("the function was just built")
            .get_basic_block_iter()
            .flat_map(|block| block.get_instructions())
            .filter(counted)
            .count()
    }

    /// A read of one component of one source point, or of one cache entry.
    /// Every table and context field is an integer or a pointer.
    fn reads_a_value(instruction: &InstructionValue) -> bool {
        instruction.get_opcode() == InstructionOpcode::Load
            && instruction.get_type().is_float_type()
    }

    /// A select between values of a lane or of a whole batch. A select between
    /// rows or feature indices is an integer one.
    fn selects_a_value(instruction: &InstructionValue) -> bool {
        instruction.get_opcode() == InstructionOpcode::Select
            && !instruction.get_type().is_int_type()
    }

    /// The smallest distance between the `points` points of an animal and the
    /// `target` points, one timestamp back, with an edge fill.
    fn lagged_gap_to<D>(
        target: &ExprBuilder<Point, Unshifted, D>,
        points: usize,
    ) -> Arc<LogicalNode>
    where
        D: Dimensionality,
        Temporal: CombineDim<D, Output = Temporal>,
    {
        ExprBuilder::<Point>::new("actor", points)
            .to(target, true)
            .expect("to")
            .magnitude()
            .reduce_min(true)
            .shift(&[-1], BroadcastMode::ElementWise)
            .expect("shift")
            .finalize_shift(FillMode::Edge)
            .n()
    }

    #[test]
    fn a_reduction_over_pairs_reads_each_point_once() {
        for points in [2, 3, 6] {
            let graph = lagged_gap_to(&ExprBuilder::<Point>::new("recipient", points), points);
            for load_mode in [LoadMode::Full, LoadMode::Partial] {
                assert_eq!(
                    count_emitted(&graph, load_mode, reads_a_value),
                    // Two animals, two components per point.
                    2 * points * 2 * LANES as usize,
                    "{points} points per animal, {load_mode:?}",
                );
            }
        }
    }

    #[test]
    fn a_reduction_over_pairs_reads_each_static_point_once() {
        let points = 3;
        let graph = lagged_gap_to(&StaticPoint::new("corners", points), points);

        assert_eq!(
            count_emitted(&graph, LoadMode::Full, reads_a_value),
            2 * points * 2 * LANES as usize,
        );
    }

    #[test]
    fn two_reductions_over_one_cache_read_each_entry_once() {
        let points = 3;
        let distances = ExprBuilder::<Point>::new("actor", points)
            .to(&ExprBuilder::<Point>::new("recipient", points), true)
            .expect("to")
            .magnitude()
            .cache("distances");
        let graph = distances
            .reduce_max(true)
            .subtract(&distances.reduce_min(true))
            .expect("subtract")
            .n();

        assert_eq!(
            count_emitted(&graph, LoadMode::Full, reads_a_value),
            points * points * LANES as usize,
        );
    }

    #[test]
    fn a_partial_batch_selects_no_more_values_than_a_full_one() {
        let pose = ExprBuilder::<Point>::new("pose", 3);
        let corner = StaticPoint::new("corner", 1);
        let distance = pose.to(&corner, true).expect("to").magnitude();
        let speed = distance
            .shift(&[-1], BroadcastMode::ElementWise)
            .expect("shift")
            .divide_dt()
            .finalize_shift(FillMode::Edge);
        let cached = distance.cache("distance").reduce_min(true);

        for (label, graph) in [
            ("temporal and static reads", distance.n()),
            ("a time step read", speed.n()),
            ("cache reads", cached.n()),
        ] {
            assert_eq!(
                count_emitted(&graph, LoadMode::Partial, selects_a_value),
                count_emitted(&graph, LoadMode::Full, selects_a_value),
                "{label}",
            );
        }
    }

    #[test]
    fn test_jit_compiler_creation() {
        let compiler = JitCompiler::new();
        assert!(compiler.is_ok());
    }

    #[test]
    fn test_compile_without_caches_has_no_execute_all() {
        let bytecode = ByteCode::new(
            vec![Instruction::Const(1.0)],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            true,
        );
        let compiler = JitCompiler::new().unwrap();
        let kernel = compiler.compile(&bytecode).unwrap();
        assert!(kernel.execute_all().is_none());
        assert!(kernel.is_scalar());
    }

    #[test]
    fn test_compile_with_caches_basic() {
        let cache_bytecode = ByteCode::new(
            vec![Instruction::Const(42.0)],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            true,
        );

        let main_bytecode = ByteCode::new(
            vec![Instruction::Const(99.0)],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            true,
        );

        let compiler = JitCompiler::new().unwrap();
        let kernel = compiler
            .compile_with_caches(&[(cache_bytecode, 1, true)], &main_bytecode, 1)
            .unwrap();

        assert!(kernel.execute_all().is_some());
        assert!(kernel.is_scalar());
    }

    #[test]
    fn test_compile_with_caches_execute_all_produces_output() {
        // A scalar cache of 42.0 and a scalar main expression of 99.0.
        let cache_bytecode = ByteCode::new(
            vec![Instruction::Const(42.0)],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            true,
        );

        let main_bytecode = ByteCode::new(
            vec![Instruction::Const(99.0)],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            true,
        );

        let compiler = JitCompiler::new().unwrap();
        let kernel = compiler
            .compile_with_caches(&[(cache_bytecode, 1, true)], &main_bytecode, 1)
            .unwrap();

        let execute_all_fn = kernel.execute_all().unwrap();

        let mut output = [0.0f64; 4];
        let mut ctx = super::super::JitContext {
            t: 0,
            k_base: 0,
            sources: std::ptr::null(),
            t_len: 1,
            load_resolved: std::ptr::null(),
            shift_resolved: std::ptr::null(),
            num_features: 1,
            source_strides: std::ptr::null(),
            static_sources: std::ptr::null(),
            static_load_resolved: std::ptr::null(),
            static_source_strides: std::ptr::null(),
            concat_select_resolved: std::ptr::null(),
            flatten_select_resolved: std::ptr::null(),
            abs_select_resolved: std::ptr::null(),
            cache_ptrs: std::ptr::null(),
        };

        unsafe {
            execute_all_fn(&mut ctx as *mut _, output.as_mut_ptr());
        }

        assert_eq!(output[0], 99.0);
    }
}
