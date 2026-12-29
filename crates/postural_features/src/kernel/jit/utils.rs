//! Helpers that several JIT modules use.

use inkwell::AddressSpace;
use inkwell::builder::Builder;
use inkwell::context::Context;
use inkwell::module::Module;
use inkwell::values::{FloatValue, FunctionValue, IntValue, PointerValue, VectorValue};

// ============================================================================
// Types
// ============================================================================

/// A value on the stack of the bytecode, one feature per lane.
///
/// A scalar has zeros in `ys`.
#[derive(Clone, Copy)]
pub(crate) struct JitStackValue<'ctx> {
    pub xs: VectorValue<'ctx>,
    pub ys: VectorValue<'ctx>,
}

// ============================================================================
// Vector Construction Helpers
// ============================================================================

/// Create a zero vector.
pub(crate) fn zero_vector<'ctx>(
    context: &'ctx Context,
    builder: &Builder<'ctx>,
    lanes: u32,
) -> VectorValue<'ctx> {
    let f64_type = context.f64_type();
    let vec_type = f64_type.vec_type(lanes);
    let zero = f64_type.const_float(0.0);
    let i32_type = context.i32_type();

    let mut vec = vec_type.get_undef();
    for i in 0..lanes {
        vec = builder
            .build_insert_element(vec, zero, i32_type.const_int(i as u64, false), "zero_vec")
            .unwrap();
    }
    vec
}

/// Splat a scalar value to all lanes of a vector.
pub(crate) fn splat_to_vector<'ctx>(
    context: &'ctx Context,
    builder: &Builder<'ctx>,
    val: FloatValue<'ctx>,
    lanes: u32,
) -> VectorValue<'ctx> {
    let f64_type = context.f64_type();
    let vec_type = f64_type.vec_type(lanes);
    let i32_type = context.i32_type();

    let mut vec = vec_type.get_undef();
    for i in 0..lanes {
        vec = builder
            .build_insert_element(vec, val, i32_type.const_int(i as u64, false), "splat")
            .unwrap();
    }
    vec
}

/// Pack f64 values into a vector.
pub(crate) fn pack_f64_vec<'ctx>(
    context: &'ctx Context,
    builder: &Builder<'ctx>,
    vals: &[FloatValue<'ctx>],
    lanes: u32,
) -> VectorValue<'ctx> {
    let f64_type = context.f64_type();
    let vec_type = f64_type.vec_type(lanes);
    let i32_type = context.i32_type();

    let mut vec = vec_type.get_undef();
    for (i, val) in vals.iter().take(lanes as usize).enumerate() {
        vec = builder
            .build_insert_element(
                vec,
                *val,
                i32_type.const_int(i as u64, false),
                &format!("vec_{i}"),
            )
            .unwrap();
    }
    vec
}

// ============================================================================
// Context Field Loaders
// ============================================================================

/// Load a field from JitContext at the given byte offset.
pub(crate) fn load_ctx_field<'ctx>(
    context: &'ctx Context,
    builder: &Builder<'ctx>,
    ctx_ptr: PointerValue<'ctx>,
    offset: usize,
) -> IntValue<'ctx> {
    let i64_type = context.i64_type();

    let byte_ptr = unsafe {
        builder
            .build_gep(
                context.i8_type(),
                ctx_ptr,
                &[i64_type.const_int(offset as u64, false)],
                "field_ptr",
            )
            .unwrap()
    };

    builder
        .build_load(i64_type, byte_ptr, "field")
        .unwrap()
        .into_int_value()
}

/// Load a pointer field from JitContext at the given byte offset.
pub(crate) fn load_ctx_ptr_field<'ctx>(
    context: &'ctx Context,
    builder: &Builder<'ctx>,
    ctx_ptr: PointerValue<'ctx>,
    offset: usize,
) -> PointerValue<'ctx> {
    let i64_type = context.i64_type();
    let ptr_type = context.ptr_type(AddressSpace::default());

    let byte_ptr = unsafe {
        builder
            .build_gep(
                context.i8_type(),
                ctx_ptr,
                &[i64_type.const_int(offset as u64, false)],
                "field_ptr",
            )
            .unwrap()
    };

    builder
        .build_load(ptr_type, byte_ptr, "field")
        .unwrap()
        .into_pointer_value()
}

// ============================================================================
// LLVM Intrinsic Helpers
// ============================================================================

/// Get or declare a vector intrinsic (arity: 1=sqrt/fabs, 2=minnum/maxnum).
pub(crate) fn get_vector_intrinsic<'ctx>(
    context: &'ctx Context,
    module: &Module<'ctx>,
    intrinsic_base: &str,
    lanes: u32,
    arity: usize,
) -> FunctionValue<'ctx> {
    let f64_type = context.f64_type();
    let vec_type = f64_type.vec_type(lanes);

    let args: Vec<_> = (0..arity).map(|_| vec_type.into()).collect();
    let fn_type = vec_type.fn_type(&args, false);

    let intrinsic_name = format!("{intrinsic_base}.v{lanes}f64");

    if let Some(func) = module.get_function(&intrinsic_name) {
        func
    } else {
        module.add_function(&intrinsic_name, fn_type, None)
    }
}

/// Vector sqrt intrinsic.
pub(crate) fn get_vector_sqrt_intrinsic<'ctx>(
    context: &'ctx Context,
    module: &Module<'ctx>,
    lanes: u32,
) -> FunctionValue<'ctx> {
    get_vector_intrinsic(context, module, "llvm.sqrt", lanes, 1)
}

/// Vector min intrinsic.
///
/// `exclude_nan` picks `llvm.minnum`, IEEE 754-2008 minNum, which returns the
/// non-NaN operand; clearing it picks `llvm.minimum`, which returns NaN.
pub(crate) fn get_vector_min_intrinsic<'ctx>(
    context: &'ctx Context,
    module: &Module<'ctx>,
    lanes: u32,
    exclude_nan: bool,
) -> FunctionValue<'ctx> {
    let base = if exclude_nan {
        "llvm.minnum"
    } else {
        "llvm.minimum"
    };
    get_vector_intrinsic(context, module, base, lanes, 2)
}

/// Vector max intrinsic, with the same `exclude_nan` rule as the min one.
pub(crate) fn get_vector_max_intrinsic<'ctx>(
    context: &'ctx Context,
    module: &Module<'ctx>,
    lanes: u32,
    exclude_nan: bool,
) -> FunctionValue<'ctx> {
    let base = if exclude_nan {
        "llvm.maxnum"
    } else {
        "llvm.maximum"
    };
    get_vector_intrinsic(context, module, base, lanes, 2)
}

/// Vector floor intrinsic.
pub(crate) fn get_vector_floor_intrinsic<'ctx>(
    context: &'ctx Context,
    module: &Module<'ctx>,
    lanes: u32,
) -> FunctionValue<'ctx> {
    get_vector_intrinsic(context, module, "llvm.floor", lanes, 1)
}

/// Vector fabs intrinsic.
pub(crate) fn get_vector_fabs_intrinsic<'ctx>(
    context: &'ctx Context,
    module: &Module<'ctx>,
    lanes: u32,
) -> FunctionValue<'ctx> {
    get_vector_intrinsic(context, module, "llvm.fabs", lanes, 1)
}

/// Scalar fabs intrinsic.
pub(crate) fn get_scalar_fabs_intrinsic<'ctx>(
    context: &'ctx Context,
    module: &Module<'ctx>,
) -> FunctionValue<'ctx> {
    let f64_type = context.f64_type();
    let fn_type = f64_type.fn_type(&[f64_type.into()], false);

    let intrinsic_name = "llvm.fabs.f64";

    if let Some(func) = module.get_function(intrinsic_name) {
        func
    } else {
        module.add_function(intrinsic_name, fn_type, None)
    }
}

// ============================================================================
// SIMD Operation Helpers
// ============================================================================

/// SIMD sqrt via llvm.sqrt.vNf64.
pub(crate) fn emit_vector_sqrt<'ctx>(
    context: &'ctx Context,
    module: &Module<'ctx>,
    builder: &Builder<'ctx>,
    v: VectorValue<'ctx>,
    lanes: u32,
) -> VectorValue<'ctx> {
    let sqrt_fn = get_vector_sqrt_intrinsic(context, module, lanes);

    let call_result = builder
        .build_call(sqrt_fn, &[v.into()], "sqrt_vec")
        .unwrap()
        .try_as_basic_value();

    call_result
        .basic()
        .expect("sqrt intrinsic should return a value")
        .into_vector_value()
}

/// SIMD fabs via llvm.fabs.vNf64.
pub(crate) fn emit_vector_fabs<'ctx>(
    context: &'ctx Context,
    module: &Module<'ctx>,
    builder: &Builder<'ctx>,
    v: VectorValue<'ctx>,
    lanes: u32,
) -> VectorValue<'ctx> {
    let fabs_fn = get_vector_fabs_intrinsic(context, module, lanes);

    let call_result = builder
        .build_call(fabs_fn, &[v.into()], "fabs_vec")
        .unwrap()
        .try_as_basic_value();

    call_result
        .basic()
        .expect("fabs intrinsic should return a value")
        .into_vector_value()
}

/// SIMD floor via llvm.floor.vNf64.
pub(crate) fn emit_vector_floor<'ctx>(
    context: &'ctx Context,
    module: &Module<'ctx>,
    builder: &Builder<'ctx>,
    v: VectorValue<'ctx>,
    lanes: u32,
) -> VectorValue<'ctx> {
    let floor_fn = get_vector_floor_intrinsic(context, module, lanes);

    let call_result = builder
        .build_call(floor_fn, &[v.into()], "floor_vec")
        .unwrap()
        .try_as_basic_value();

    call_result
        .basic()
        .expect("floor intrinsic should return a value")
        .into_vector_value()
}
