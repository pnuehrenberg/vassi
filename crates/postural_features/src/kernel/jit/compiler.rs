//! Compiles bytecode to native code with LLVM, through Inkwell.
//!
//! A full batch has as many features as a vector has lanes: four f64 on a CPU
//! with AVX2 and two otherwise. LLVM generates code for the generic CPU
//! of the target, and a vector wider than its registers runs in halves. Code for
//! the host CPU gives the same values and runs slower where it includes AVX-512.

use std::collections::HashMap;
use std::fmt;

use inkwell::builder::Builder;
use inkwell::context::Context;
use inkwell::execution_engine::{ExecutionEngine, JitFunction};
use inkwell::module::{Linkage, Module};
use inkwell::targets::{CodeModel, InitializationConfig, RelocMode, Target, TargetMachine};
use inkwell::types::VectorType;
use inkwell::values::{BasicValue, FunctionValue, IntValue, PointerValue, VectorValue};
use inkwell::{AddressSpace, IntPredicate, OptimizationLevel};

use super::simd::{SimdConfig, SimdError};
use crate::physical::{
    ByteCode, BytecodeError, Instruction, Section, ShiftArityMismatch, SlotOverflow,
    SourceDeclarationConflict, UnmaterializedCacheOffset, divide_kernel,
};

use super::ctx_offsets;
use super::emit_ops::{
    ArithOp, MinMaxOp, emit_alignment, emit_angle_between, emit_angle2, emit_displacement,
    emit_fill_non_finite, emit_magnitude, emit_project, emit_project_components,
    emit_project_scalar, emit_reject, emit_scalar_binary, emit_scalar_minmax, emit_scale_vec,
    emit_vec_binary, emit_wrap_angle,
};
use super::kernel::{ExecuteAllFn, JitKernel};
use super::loads::{
    LlvmEnv, emit_load_cache_value, emit_load_places, emit_load_shift_value,
    emit_load_static_value, emit_load_value,
};
use super::rows::{emit_enter_row_scope, emit_row_mask, timestamp_rows};
use super::select::{
    SelectKind, emit_const, emit_scalar_abs, emit_select_operation, emit_vector_abs,
};
use super::utils::JitStackValue;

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

    /// Compile caches and a main expression into one function, `execute_all`.
    ///
    /// It allocates a buffer per cache on the stack, fills the buffers in order with the
    /// entries that something reads, and then writes the main features to the output. Each
    /// of these programs is divided into sections. Before each section it stores the index
    /// tables of the section in the context.
    ///
    /// # Arguments
    ///
    /// * `cache_bytecodes` - The ByteCode of each cache. A cache comes after the caches
    ///   it reads.
    /// * `main_bytecode` - The ByteCode of the main expression.
    /// * `main_num_features` - Number of output features of the main expression.
    pub(crate) fn compile(
        self,
        cache_bytecodes: &[ByteCode],
        main_bytecode: &ByteCode,
        main_num_features: usize,
    ) -> Result<JitKernel, JitError> {
        let simd_config = SimdConfig::detect()?;
        let lanes = simd_config.lanes;
        let programs = divide_kernel(cache_bytecodes, main_bytecode, main_num_features);
        let context = Box::new(Context::create());
        let is_scalar = main_bytecode.is_scalar_output();
        #[cfg(test)]
        let evaluated_values;

        let execution_engine = {
            let module = context.create_module("jit_kernel");

            set_native_layout(&module)?;

            let ptr_type = context.ptr_type(AddressSpace::default());
            let fn_type = context
                .void_type()
                .fn_type(&[ptr_type.into(), ptr_type.into()], false);
            let wrapper = module.add_function("execute_all", fn_type, None);
            let builder = context.create_builder();
            builder.position_at_end(context.append_basic_block(wrapper, "entry"));

            let ctx_ptr = wrapper.get_nth_param(0).unwrap().into_pointer_value();
            let output_ptr = wrapper.get_nth_param(1).unwrap().into_pointer_value();

            let mut execute_all = ExecuteAll {
                context: &context,
                module: &module,
                builder: &builder,
                ctx_ptr,
                lanes,
                #[cfg(test)]
                evaluated_values: 0,
            };
            let caches = programs.iter().zip(cache_bytecodes);
            let buffers: Vec<_> = caches
                .map(|(sections, bytecode)| {
                    let num_places = sections.iter().map(|section| section.places.len()).sum();
                    (num_places, bytecode.is_scalar_output())
                })
                .collect();
            let mut outputs = execute_all.emit_cache_buffers(&buffers)?;
            outputs.push(if is_scalar {
                BatchOutput::Scalars(output_ptr)
            } else {
                BatchOutput::Pairs(output_ptr)
            });

            for (i, (sections, output)) in programs.iter().zip(&outputs).enumerate() {
                for (j, section) in sections.iter().enumerate() {
                    let name = format!("program_{i}_section_{j}");
                    execute_all.emit_section(&name, section, output)?;
                }
            }
            #[cfg(test)]
            {
                evaluated_values = execute_all.evaluated_values;
            }

            builder
                .build_return(None)
                .map_err(|e| JitError::Codegen(e.to_string()))?;

            verified_execution_engine(module)?
        };

        // SAFETY: `execute_all` was built with the parameters of `ExecuteAllFn`.
        let function: JitFunction<ExecuteAllFn> =
            unsafe { execution_engine.get_function("execute_all") }
                .map_err(|e| JitError::Module(e.to_string()))?;
        // SAFETY: the engine that owns the code stays in memory, see below.
        let execute_all = unsafe { function.as_raw() };
        drop(function);

        // The engine owns the machine code that the function pointer addresses.
        // Dropping it would leave the pointer dangling, and it is leaked on purpose.
        std::mem::forget(execution_engine);

        Ok(JitKernel {
            _context: context,
            execute_all,
            #[cfg(test)]
            evaluated_values,
        })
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
// The Function `execute_all`
// ============================================================================

/// Where the batches of a section store their values.
enum BatchOutput<'ctx> {
    /// The output of a scalar expression, or the buffer of a scalar cache.
    Scalars(PointerValue<'ctx>),
    /// The buffer of a vector cache, with the x and the y values apart.
    Vectors {
        xs: PointerValue<'ctx>,
        ys: PointerValue<'ctx>,
    },
    /// The output of a vector expression, with the x and the y value of a feature
    /// side by side.
    Pairs(PointerValue<'ctx>),
}

/// Emits `execute_all`, the function that computes all programs of a kernel.
struct ExecuteAll<'a, 'ctx> {
    context: &'ctx Context,
    module: &'a Module<'ctx>,
    /// Stands at the end of the function.
    builder: &'a Builder<'ctx>,
    ctx_ptr: PointerValue<'ctx>,
    /// Number of features of a full batch.
    lanes: u32,
    /// Instructions times lanes, over all calls of batch functions.
    #[cfg(test)]
    evaluated_values: usize,
}

impl<'ctx> ExecuteAll<'_, 'ctx> {
    /// Allocate a buffer per cache on the stack and store their addresses in the
    /// context. `buffers` contains the number of places of each buffer, and whether the
    /// values are scalars.
    fn emit_cache_buffers(
        &self,
        buffers: &[(usize, bool)],
    ) -> Result<Vec<BatchOutput<'ctx>>, JitError> {
        if buffers.is_empty() {
            return Ok(Vec::new());
        }

        let ptr_type = self.context.ptr_type(AddressSpace::default());
        let cache_ptrs = self
            .builder
            .build_alloca(ptr_type.array_type(2 * buffers.len() as u32), "cache_ptrs")
            .map_err(|e| JitError::Codegen(e.to_string()))?;

        let mut outputs = Vec::with_capacity(buffers.len());
        for (i, &(num_places, is_scalar)) in buffers.iter().enumerate() {
            let xs = self.reserve_values(num_places)?;
            // The y pointer of a scalar cache is null.
            let (ys, output) = if is_scalar {
                (ptr_type.const_null(), BatchOutput::Scalars(xs))
            } else {
                let ys = self.reserve_values(num_places)?;
                (ys, BatchOutput::Vectors { xs, ys })
            };
            for (component, address) in [xs, ys].into_iter().enumerate() {
                let index = self.index(2 * i + component);
                // SAFETY: `cache_ptrs` has two pointers for each cache.
                let entry = unsafe {
                    self.builder
                        .build_gep(ptr_type, cache_ptrs, &[index], "cache_ptr")
                }
                .map_err(|e| JitError::Codegen(e.to_string()))?;
                self.builder
                    .build_store(entry, address)
                    .map_err(|e| JitError::Codegen(e.to_string()))?;
            }
            outputs.push(output);
        }

        store_ctx_field(
            self.builder,
            self.ctx_ptr,
            ctx_offsets::CACHE_PTRS,
            cache_ptrs,
        )?;
        Ok(outputs)
    }

    /// The part of an output that starts at the feature `first`.
    fn output_from(
        &self,
        output: &BatchOutput<'ctx>,
        first: usize,
    ) -> Result<BatchOutput<'ctx>, JitError> {
        let from = |values, index| self.value_address(values, self.index(index));
        Ok(match *output {
            BatchOutput::Scalars(values) => BatchOutput::Scalars(from(values, first)?),
            BatchOutput::Vectors { xs, ys } => BatchOutput::Vectors {
                xs: from(xs, first)?,
                ys: from(ys, first)?,
            },
            BatchOutput::Pairs(values) => BatchOutput::Pairs(from(values, 2 * first)?),
        })
    }

    /// Compute the features of a section, in full batches and one batch for the rest.
    fn emit_section(
        &mut self,
        name: &str,
        section: &Section,
        output: &BatchOutput<'ctx>,
    ) -> Result<(), JitError> {
        let bytecode = &section.bytecode;
        let tables = embed_bytecode_tables(self.context, self.module, name, bytecode);
        store_section_tables(self.builder, self.ctx_ptr, &tables)?;

        let places = &section.places;
        let is_a_row = places.windows(2).all(|pair| pair[1] == pair[0] + 1);
        let (output, table) = if is_a_row {
            (&self.output_from(output, places[0])?, None)
        } else {
            let name = format!("{name}_places");
            let table = embed_indices(self.context, self.module, &name, places);
            (output, Some(table))
        };

        let lanes = self.lanes as usize;
        let full_batches = places.len() / lanes;
        let rest = places.len() % lanes;
        if full_batches > 0 {
            self.emit_batches(bytecode, 0, full_batches, self.lanes, output, table)?;
        }
        if rest > 0 {
            let first = full_batches * lanes;
            self.emit_batches(bytecode, first, 1, rest as u32, output, table)?;
        }
        Ok(())
    }

    /// Compute `batches` batches of `lanes` features each, from the feature `first` on.
    ///
    /// `places` is a table with the place of each feature in `output`. Without it, the
    /// features stand in a row.
    fn emit_batches(
        &mut self,
        bytecode: &ByteCode,
        first: usize,
        batches: usize,
        lanes: u32,
        output: &BatchOutput<'ctx>,
        places: Option<PointerValue<'ctx>>,
    ) -> Result<(), JitError> {
        let function = build_batch_function(
            self.context,
            self.module,
            bytecode,
            output,
            places,
            "batch",
            lanes,
        );
        // Nothing outside the module calls it.
        function.set_linkage(Linkage::Internal);
        #[cfg(test)]
        {
            self.evaluated_values += bytecode.instructions().len() * lanes as usize * batches;
        }

        if batches == 1 {
            return self.emit_batch(function, self.index(first), output, places.is_some());
        }

        let builder = self.builder;
        let before = builder.get_insert_block().unwrap();
        let execute_all = before.get_parent().unwrap();
        let body = self.context.append_basic_block(execute_all, "batches");
        let after = self.context.append_basic_block(execute_all, "after");
        builder
            .build_unconditional_branch(body)
            .map_err(|e| JitError::Codegen(e.to_string()))?;

        builder.position_at_end(body);
        let phi = builder
            .build_phi(self.context.i64_type(), "k_base")
            .map_err(|e| JitError::Codegen(e.to_string()))?;
        let k_base = phi.as_basic_value().into_int_value();
        self.emit_batch(function, k_base, output, places.is_some())?;
        let next = builder
            .build_int_add(k_base, self.index(lanes as usize), "next_k_base")
            .map_err(|e| JitError::Codegen(e.to_string()))?;
        let end = self.index(first + batches * lanes as usize);
        let more = builder
            .build_int_compare(IntPredicate::ULT, next, end, "more")
            .map_err(|e| JitError::Codegen(e.to_string()))?;
        builder
            .build_conditional_branch(more, body, after)
            .map_err(|e| JitError::Codegen(e.to_string()))?;
        phi.add_incoming(&[(&self.index(first), before), (&next, body)]);

        builder.position_at_end(after);
        Ok(())
    }

    /// Call a batch function for the features from `k_base` on.
    ///
    /// The function gets the address of its first value, or that of the whole output if it
    /// `has_places`.
    fn emit_batch(
        &self,
        function: FunctionValue<'ctx>,
        k_base: IntValue<'ctx>,
        output: &BatchOutput<'ctx>,
        has_places: bool,
    ) -> Result<(), JitError> {
        store_ctx_field(self.builder, self.ctx_ptr, ctx_offsets::K_BASE, k_base)?;
        let first = if has_places { self.index(0) } else { k_base };

        // Where the function stores: an address for each component of the values.
        let addresses = match *output {
            BatchOutput::Scalars(values) => vec![self.value_address(values, first)?],
            BatchOutput::Vectors { xs, ys } => vec![
                self.value_address(xs, first)?,
                self.value_address(ys, first)?,
            ],
            BatchOutput::Pairs(values) => {
                let first = self
                    .builder
                    .build_int_mul(first, self.index(2), "first_value")
                    .map_err(|e| JitError::Codegen(e.to_string()))?;
                vec![self.value_address(values, first)?]
            }
        };
        let arguments: Vec<_> = [self.ctx_ptr]
            .into_iter()
            .chain(addresses)
            .map(Into::into)
            .collect();
        self.builder
            .build_call(function, &arguments, "")
            .map_err(|e| JitError::Codegen(e.to_string()))?;

        Ok(())
    }

    /// Reserve memory for `len` values in the frame of the function.
    fn reserve_values(&self, len: usize) -> Result<PointerValue<'ctx>, JitError> {
        self.builder
            .build_alloca(self.context.f64_type().array_type(len as u32), "values")
            .map_err(|e| JitError::Codegen(e.to_string()))
    }

    /// The address of the value `index` of an array.
    fn value_address(
        &self,
        values: PointerValue<'ctx>,
        index: IntValue<'ctx>,
    ) -> Result<PointerValue<'ctx>, JitError> {
        // SAFETY: a single index into values of one type is well formed. Each caller
        // passes the index of a feature or a lane that the array has a place for.
        unsafe {
            self.builder
                .build_gep(self.context.f64_type(), values, &[index], "value_address")
        }
        .map_err(|e| JitError::Codegen(e.to_string()))
    }

    fn index(&self, index: usize) -> IntValue<'ctx> {
        self.context.i64_type().const_int(index as u64, false)
    }
}

/// Store a value into a JitContext field at the given byte offset.
fn store_ctx_field<'ctx>(
    builder: &Builder<'ctx>,
    ctx_ptr: PointerValue<'ctx>,
    offset: usize,
    value: impl BasicValue<'ctx>,
) -> Result<(), JitError> {
    let context = builder.get_insert_block().unwrap().get_context();
    // SAFETY: the callers pass an offset from `ctx_offsets`, which is inside of the
    // struct.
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

/// Embed an array of indices as a constant and return its address. The address of an
/// empty array is null.
fn embed_indices<'ctx>(
    context: &'ctx Context,
    module: &Module<'ctx>,
    name: &str,
    indices: &[usize],
) -> PointerValue<'ctx> {
    if indices.is_empty() {
        return context.ptr_type(AddressSpace::default()).const_null();
    }
    let i64_type = context.i64_type();
    let values: Vec<_> = indices
        .iter()
        .map(|&index| i64_type.const_int(index as u64, false))
        .collect();
    let global = module.add_global(i64_type.array_type(values.len() as u32), None, name);
    global.set_initializer(&i64_type.const_array(&values));
    global.set_constant(true);
    global.set_unnamed_addr(true);
    global.as_pointer_value()
}

/// Embed a `Vec<Vec<usize>>` table (static_load_resolved) as LLVM global constants.
fn embed_usize_table_globals<'ctx>(
    context: &'ctx Context,
    module: &Module<'ctx>,
    prefix: &str,
    table_name: &str,
    data: &[Vec<usize>],
) -> PointerValue<'ctx> {
    if data.is_empty() {
        return context.ptr_type(AddressSpace::default()).const_null();
    }

    let ptrs: Vec<PointerValue<'ctx>> = data
        .iter()
        .enumerate()
        .map(|(i, entries)| {
            let name = format!("{prefix}_{table_name}_{i}");
            embed_indices(context, module, &name, entries)
        })
        .collect();

    let outer_name = format!("{prefix}_{table_name}_ptrs");
    embed_ptr_array(context, module, &outer_name, &ptrs)
}

/// Embed a `Vec<Vec<bool>>` table (flatten/abs select) as LLVM global constants.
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

/// Addresses of the index tables of a section, embedded as constants. A section has no
/// concatenate select.
struct EmbeddedTables<'ctx> {
    load_resolved: PointerValue<'ctx>,
    shift_resolved: PointerValue<'ctx>,
    static_load_resolved: PointerValue<'ctx>,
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

/// Store the tables of a section in the context.
fn store_section_tables<'ctx>(
    builder: &Builder<'ctx>,
    ctx_ptr: PointerValue<'ctx>,
    tables: &EmbeddedTables<'ctx>,
) -> Result<(), JitError> {
    for (offset, table) in [
        (ctx_offsets::LOAD_RESOLVED, tables.load_resolved),
        (ctx_offsets::SHIFT_RESOLVED, tables.shift_resolved),
        (
            ctx_offsets::STATIC_LOAD_RESOLVED,
            tables.static_load_resolved,
        ),
        (ctx_offsets::FLATTEN_SELECT_RESOLVED, tables.flatten_select),
        (ctx_offsets::ABS_SELECT_RESOLVED, tables.abs_select),
    ] {
        // The address of an empty table is null. The instructions do not read it.
        if !table.is_null() {
            store_ctx_field(builder, ctx_ptr, offset, table)?;
        }
    }
    Ok(())
}

// ============================================================================
// Function Builders
// ============================================================================

/// Build the function that computes `lanes` features of a bytecode and stores them as in
/// `output`: `fn(ctx, values)`, or `fn(ctx, xs, ys)` for x and y values apart.
///
/// The features stand in a row from these addresses on, or each at its place in the table
/// `places`.
fn build_batch_function<'ctx>(
    context: &'ctx Context,
    module: &Module<'ctx>,
    bytecode: &ByteCode,
    output: &BatchOutput<'ctx>,
    places: Option<PointerValue<'ctx>>,
    name: &str,
    lanes: u32,
) -> FunctionValue<'ctx> {
    let ptr_type = context.ptr_type(AddressSpace::default());
    let apart = matches!(output, BatchOutput::Vectors { .. });
    let params = vec![ptr_type.into(); if apart { 3 } else { 2 }];
    let function = module.add_function(name, context.void_type().fn_type(&params, false), None);
    let builder = context.create_builder();
    builder.position_at_end(context.append_basic_block(function, "entry"));
    let param = |i| function.get_nth_param(i).unwrap().into_pointer_value();

    let result = process_instructions(context, module, &builder, bytecode, param(0), lanes);

    // The values to store, and how many of them stand side by side for each feature.
    let stores = match output {
        BatchOutput::Scalars(_) => vec![(param(1), result.xs, 1)],
        BatchOutput::Vectors { .. } => vec![(param(1), result.xs, 1), (param(2), result.ys, 1)],
        BatchOutput::Pairs(_) => {
            // x of the first lane, y of the first lane, x of the second lane, ...
            let order = (0..lanes).flat_map(|lane| [lane, lanes + lane]);
            let pairs = shuffled(&builder, result.xs, result.ys, order);
            vec![(param(1), pairs, 2)]
        }
    };
    let env = LlvmEnv {
        context,
        builder: &builder,
    };
    let places = places.map(|table| emit_load_places(&env, param(0), table, lanes));
    for (address, values, width) in stores {
        match &places {
            None => store_values(&builder, address, values),
            Some(places) => {
                let feature = context.f64_type().vec_type(width);
                for (lane, place) in (0..lanes).zip(places) {
                    // SAFETY: the output has `width` values for each feature, and a place
                    // is the index of a feature.
                    let address =
                        unsafe { builder.build_gep(feature, address, &[*place], "place") };
                    let of_lane = lane * width..(lane + 1) * width;
                    let values = shuffled(&builder, values, values, of_lane);
                    store_values(&builder, address.unwrap(), values);
                }
            }
        }
    }
    builder.build_return(None).unwrap();

    function
}

/// The values of `a` and then of `b`, in the given `order`.
fn shuffled<'ctx>(
    builder: &Builder<'ctx>,
    a: VectorValue<'ctx>,
    b: VectorValue<'ctx>,
    order: impl Iterator<Item = u32>,
) -> VectorValue<'ctx> {
    let i32_type = a.get_type().get_context().i32_type();
    let order: Vec<_> = order
        .map(|place| i32_type.const_int(place.into(), false))
        .collect();
    builder
        .build_shuffle_vector(a, b, VectorType::const_vector(&order), "shuffled")
        .unwrap()
}

/// Store a vector at an address that is aligned for one value. LLVM assumes the alignment
/// of the whole vector by default.
fn store_values<'ctx>(
    builder: &Builder<'ctx>,
    address: PointerValue<'ctx>,
    values: VectorValue<'ctx>,
) {
    let store = builder.build_store(address, values).unwrap();
    store.set_alignment(align_of::<f64>() as u32).unwrap();
}

// ============================================================================
// Instruction Processing
// ============================================================================

/// Take an operand of an instruction, or the result of the program, from the stack.
fn pop_stack<'ctx>(stack: &mut Vec<JitStackValue<'ctx>>) -> JitStackValue<'ctx> {
    stack
        .pop()
        .expect("an instruction comes after its operands")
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
    lanes: u32,
) -> JitStackValue<'ctx> {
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
                    lanes,
                );
                stack.push(val);
            }

            Instruction::LoadShiftValue { shift_idx } => {
                let val = emit_load_shift_value(&env, ctx_ptr, shift_idx as usize, lanes);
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
                    lanes,
                );
                stack.push(val);
            }

            Instruction::Magnitude => {
                let v = pop_stack(&mut stack);
                let result = emit_magnitude(context, module, builder, v, lanes);
                stack.push(result);
            }

            Instruction::Angle2 => {
                let v = pop_stack(&mut stack);
                let result = emit_angle2(context, module, builder, v, lanes);
                stack.push(result);
            }

            Instruction::Displacement => {
                let to = pop_stack(&mut stack);
                let from = pop_stack(&mut stack);
                let result = emit_displacement(builder, from, to);
                stack.push(result);
            }

            Instruction::AngleBetween => {
                let b = pop_stack(&mut stack);
                let a = pop_stack(&mut stack);
                let result = emit_angle_between(context, module, builder, a, b, lanes);
                stack.push(result);
            }

            Instruction::Project => {
                let onto = pop_stack(&mut stack);
                let target = pop_stack(&mut stack);
                let result = emit_project(builder, target, onto);
                stack.push(result);
            }

            Instruction::ProjectScalar => {
                let onto = pop_stack(&mut stack);
                let target = pop_stack(&mut stack);
                let result = emit_project_scalar(context, builder, target, onto, lanes);
                stack.push(result);
            }

            Instruction::ProjectComponents => {
                let onto = pop_stack(&mut stack);
                let target = pop_stack(&mut stack);
                let result = emit_project_components(context, module, builder, target, onto, lanes);
                stack.push(result);
            }

            Instruction::Reject => {
                let onto = pop_stack(&mut stack);
                let target = pop_stack(&mut stack);
                let result = emit_reject(builder, target, onto);
                stack.push(result);
            }

            Instruction::Alignment => {
                let b = pop_stack(&mut stack);
                let a = pop_stack(&mut stack);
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
                let r = pop_stack(&mut stack);
                let l = pop_stack(&mut stack);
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
                let r = pop_stack(&mut stack);
                let l = pop_stack(&mut stack);
                stack.push(emit_scalar_binary(context, builder, l, r, op, lanes));
            }

            Instruction::ScalarMin { exclude_nan } | Instruction::ScalarMax { exclude_nan } => {
                let op = if matches!(instr, Instruction::ScalarMin { .. }) {
                    MinMaxOp::Min { exclude_nan }
                } else {
                    MinMaxOp::Max { exclude_nan }
                };
                let r = pop_stack(&mut stack);
                let l = pop_stack(&mut stack);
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
                let s = pop_stack(&mut stack);
                let v = pop_stack(&mut stack);
                stack.push(emit_scale_vec(builder, v, s, op));
            }

            Instruction::ConcatenateSelect { .. } => {
                unreachable!("a section contains one operand of a concatenation")
            }

            Instruction::FlattenSelect { select_idx } => {
                let v = pop_stack(&mut stack);
                let result = emit_select_operation(
                    context,
                    None,
                    builder,
                    ctx_ptr,
                    v,
                    select_idx as usize,
                    lanes,
                    SelectKind::Flatten,
                );
                stack.push(result);
            }

            Instruction::ScalarWrapAngle => {
                let v = pop_stack(&mut stack);
                let result = emit_wrap_angle(context, module, builder, v, lanes);
                stack.push(result);
            }

            Instruction::FillNonFinite(value) => {
                let v = pop_stack(&mut stack);
                let result = emit_fill_non_finite(context, module, builder, v, value, lanes);
                stack.push(result);
            }

            Instruction::ScalarAbs { select_idx } => {
                let v = pop_stack(&mut stack);
                let result = emit_scalar_abs(
                    context, module, builder, ctx_ptr, bytecode, v, select_idx, lanes,
                );
                stack.push(result);
            }

            Instruction::VectorAbs {
                select_idx,
                abs_x,
                abs_y,
            } => {
                let v = pop_stack(&mut stack);
                let result = emit_vector_abs(
                    context, module, builder, ctx_ptr, v, select_idx, abs_x, abs_y, lanes,
                );
                stack.push(result);
            }

            Instruction::LoadCacheValue {
                load_idx,
                cache_idx,
                is_scalar,
            } => {
                let is_sequential = bytecode.cache_load_is_sequential()[load_idx as usize];

                let resolved_global = embed_indices(
                    context,
                    module,
                    "cache_load_resolved",
                    &bytecode.cache_load_resolved()[load_idx as usize],
                );

                let val = emit_load_cache_value(
                    &env,
                    ctx_ptr,
                    load_idx as usize,
                    cache_idx as usize,
                    is_scalar,
                    is_sequential,
                    resolved_global,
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
                    lanes,
                );
                scopes.push(RowScope::at(scoped));
            }

            Instruction::RowMask { mask_idx } => {
                let mask = &bytecode.row_masks()[mask_idx as usize];
                if mask.is_edge_fill() {
                    scopes.pop();
                }
                let value = pop_stack(&mut stack);
                let masked = emit_row_mask(
                    &env,
                    module,
                    ctx_ptr,
                    &current_scope(&mut scopes).rows,
                    value,
                    mask,
                    mask_idx as usize,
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
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use inkwell::values::{InstructionOpcode, InstructionValue};

    use super::super::JitContext;
    use super::*;
    use crate::builder::{ExprBuilder, StaticPoint};
    use crate::kernel::{CompileContext, compile_with_caches};
    use crate::logical::LogicalNode;
    use crate::physical::compile_bytecode;
    use crate::primitives::{BroadcastMode, FillMode};
    use crate::types::{CombineDim, Dimensionality, Point, Temporal, Unshifted};

    const LANES: u32 = 4;

    /// How many instructions matching `counted` the main program of `graph`
    /// is emitted with.
    fn count_emitted(graph: &Arc<LogicalNode>, counted: fn(&InstructionValue) -> bool) -> usize {
        let ctx = CompileContext::from_ast(graph);
        let compiled = compile_with_caches(graph, &ctx).expect("lowering").main;
        let bytecode = compile_bytecode(&compiled.op_node, compiled.cardinality).expect("bytecode");

        let context = Context::create();
        let module = context.create_module("counted");
        let output = BatchOutput::Scalars(context.ptr_type(AddressSpace::default()).const_null());
        build_batch_function(
            &context, &module, &bytecode, &output, None, "counted", LANES,
        )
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
            assert_eq!(
                count_emitted(&graph, reads_a_value),
                // Two animals, two components per point.
                2 * points * 2 * LANES as usize,
                "{points} points per animal",
            );
        }
    }

    #[test]
    fn a_reduction_over_pairs_reads_each_static_point_once() {
        let points = 3;
        let graph = lagged_gap_to(&StaticPoint::new("corners", points), points);

        assert_eq!(
            count_emitted(&graph, reads_a_value),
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
            count_emitted(&graph, reads_a_value),
            points * points * LANES as usize,
        );
    }

    #[test]
    fn test_jit_compiler_creation() {
        let compiler = JitCompiler::new();
        assert!(compiler.is_ok());
    }

    #[test]
    fn execute_all_computes_the_caches_and_then_the_output() {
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
            .compile(&[cache_bytecode], &main_bytecode, 1)
            .unwrap();

        let mut output = [0.0f64; 4];
        // SAFETY: the two constants do not read a source.
        unsafe {
            let mut ctx = JitContext::new(
                0,
                std::ptr::null(),
                1,
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
            );
            kernel.execute_all(&mut ctx, output.as_mut_ptr());
        }

        assert_eq!(output[0], 99.0);
    }
}
