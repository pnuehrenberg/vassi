//! Emits constants, selects between operands or components, and absolute values.

use inkwell::builder::Builder;
use inkwell::context::Context;
use inkwell::module::Module;
use inkwell::values::PointerValue;
use inkwell::{AddressSpace, IntPredicate};

use crate::physical::ByteCode;

use super::ctx_offsets;
use super::loads::{LoadMode, clamp_k_for_partial_mode};
use super::utils::{
    JitStackValue, emit_vector_fabs, get_scalar_fabs_intrinsic, load_ctx_field, splat_to_vector,
    zero_vector,
};

// ============================================================================
// Types
// ============================================================================

/// What a select chooses between, by the table entry of each feature.
#[derive(Clone, Copy)]
pub(super) enum SelectKind {
    /// The left and the right operand.
    Concatenate,
    /// The x and the y component.
    Flatten,
    /// The absolute value and the value.
    AbsSelective,
}

/// Inputs for select operations.
pub(super) struct SelectInputs<'ctx> {
    pub primary: JitStackValue<'ctx>,
    /// The right operand of a concatenation.
    pub secondary: Option<JitStackValue<'ctx>>,
}

// ============================================================================
// Constant Emission
// ============================================================================

/// The same constant in every lane.
pub(super) fn emit_const<'ctx>(
    context: &'ctx Context,
    builder: &Builder<'ctx>,
    v: f64,
    lanes: u32,
) -> JitStackValue<'ctx> {
    let f64_type = context.f64_type();
    let val = f64_type.const_float(v);

    let xs = splat_to_vector(context, builder, val, lanes);
    let ys = zero_vector(context, builder, lanes);

    JitStackValue { xs, ys }
}

// ============================================================================
// Select Operations
// ============================================================================

/// Choose per lane by the table of `kind`.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_select_operation<'ctx>(
    context: &'ctx Context,
    module: Option<&Module<'ctx>>,
    builder: &Builder<'ctx>,
    ctx_ptr: PointerValue<'ctx>,
    inputs: SelectInputs<'ctx>,
    select_idx: usize,
    load_mode: LoadMode,
    lanes: u32,
    kind: SelectKind,
) -> JitStackValue<'ctx> {
    let i64_type = context.i64_type();
    let i32_type = context.i32_type();
    let i8_type = context.i8_type();
    let f64_type = context.f64_type();
    let vec_type = f64_type.vec_type(lanes);
    let ptr_type = context.ptr_type(AddressSpace::default());

    let (ctx_offset, name_prefix) = match kind {
        SelectKind::Concatenate => (ctx_offsets::CONCAT_SELECT_RESOLVED, "concat"),
        SelectKind::Flatten => (ctx_offsets::FLATTEN_SELECT_RESOLVED, "flatten"),
        SelectKind::AbsSelective => (ctx_offsets::ABS_SELECT_RESOLVED, "abs"),
    };

    let k_base = load_ctx_field(context, builder, ctx_ptr, ctx_offsets::K_BASE);

    let num_features = if load_mode == LoadMode::Partial {
        load_ctx_field(context, builder, ctx_ptr, ctx_offsets::NUM_FEATURES)
    } else {
        i64_type.const_zero()
    };

    let resolved_ptr_ptr = unsafe {
        builder
            .build_gep(
                i8_type,
                ctx_ptr,
                &[i64_type.const_int(ctx_offset as u64, false)],
                &format!("{name_prefix}_resolved_ptr_ptr"),
            )
            .unwrap()
    };
    let resolved_base = builder
        .build_load(
            ptr_type,
            resolved_ptr_ptr,
            &format!("{name_prefix}_resolved_base"),
        )
        .unwrap()
        .into_pointer_value();

    // resolved[select_idx], a byte per feature
    let select_resolved_ptr_ptr = unsafe {
        builder
            .build_gep(
                ptr_type,
                resolved_base,
                &[i64_type.const_int(select_idx as u64, false)],
                &format!("{name_prefix}_select_ptr_ptr"),
            )
            .unwrap()
    };
    let select_resolved_ptr = builder
        .build_load(
            ptr_type,
            select_resolved_ptr_ptr,
            &format!("{name_prefix}_select_ptr"),
        )
        .unwrap()
        .into_pointer_value();

    let fabs_fn = if matches!(kind, SelectKind::AbsSelective) {
        Some(get_scalar_fabs_intrinsic(
            context,
            module.expect("module required for AbsSelective"),
        ))
    } else {
        None
    };

    let mut result_xs = vec_type.get_undef();

    for i in 0..lanes {
        let k = builder
            .build_int_add(
                k_base,
                i64_type.const_int(i as u64, false),
                &format!("{name_prefix}_k_{i}"),
            )
            .unwrap();

        let k_clamped = clamp_k_for_partial_mode(context, builder, k, num_features, load_mode);

        let cond_ptr = unsafe {
            builder
                .build_gep(
                    i8_type,
                    select_resolved_ptr,
                    &[k_clamped],
                    &format!("{name_prefix}_cond_ptr_{i}"),
                )
                .unwrap()
        };
        let cond_byte = builder
            .build_load(i8_type, cond_ptr, &format!("{name_prefix}_cond_byte_{i}"))
            .unwrap()
            .into_int_value();
        let cond = builder
            .build_int_compare(
                IntPredicate::NE,
                cond_byte,
                i8_type.const_int(0, false),
                &format!("{name_prefix}_cond_{i}"),
            )
            .unwrap();

        let selected = match kind {
            SelectKind::Concatenate => {
                let left_val = builder
                    .build_extract_element(
                        inputs.primary.xs,
                        i32_type.const_int(i as u64, false),
                        &format!("{name_prefix}_left_{i}"),
                    )
                    .unwrap()
                    .into_float_value();

                let right_val = builder
                    .build_extract_element(
                        inputs
                            .secondary
                            .expect("secondary required for Concatenate")
                            .xs,
                        i32_type.const_int(i as u64, false),
                        &format!("{name_prefix}_right_{i}"),
                    )
                    .unwrap()
                    .into_float_value();

                builder
                    .build_select(cond, left_val, right_val, &format!("{name_prefix}_sel_{i}"))
                    .unwrap()
                    .into_float_value()
            }
            SelectKind::Flatten => {
                let x_val = builder
                    .build_extract_element(
                        inputs.primary.xs,
                        i32_type.const_int(i as u64, false),
                        &format!("{name_prefix}_x_{i}"),
                    )
                    .unwrap()
                    .into_float_value();

                let y_val = builder
                    .build_extract_element(
                        inputs.primary.ys,
                        i32_type.const_int(i as u64, false),
                        &format!("{name_prefix}_y_{i}"),
                    )
                    .unwrap()
                    .into_float_value();

                builder
                    .build_select(cond, x_val, y_val, &format!("{name_prefix}_sel_{i}"))
                    .unwrap()
                    .into_float_value()
            }
            SelectKind::AbsSelective => {
                let x_val = builder
                    .build_extract_element(
                        inputs.primary.xs,
                        i32_type.const_int(i as u64, false),
                        &format!("{name_prefix}_x_{i}"),
                    )
                    .unwrap()
                    .into_float_value();

                let abs_val = builder
                    .build_call(
                        fabs_fn.expect("fabs_fn required for AbsSelective"),
                        &[x_val.into()],
                        &format!("{name_prefix}_fabs_{i}"),
                    )
                    .unwrap()
                    .try_as_basic_value()
                    .basic()
                    .expect("fabs should return a value")
                    .into_float_value();

                builder
                    .build_select(cond, abs_val, x_val, &format!("{name_prefix}_sel_{i}"))
                    .unwrap()
                    .into_float_value()
            }
        };

        result_xs = builder
            .build_insert_element(
                result_xs,
                selected,
                i32_type.const_int(i as u64, false),
                &format!("{name_prefix}_result_{i}"),
            )
            .unwrap();
    }

    let ys = zero_vector(context, builder, lanes);
    JitStackValue { xs: result_xs, ys }
}

/// Absolute value of a scalar: of every feature, or of those in the mask `select_idx`.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_scalar_abs<'ctx>(
    context: &'ctx Context,
    module: &Module<'ctx>,
    builder: &Builder<'ctx>,
    ctx_ptr: PointerValue<'ctx>,
    _bytecode: &ByteCode,
    v: JitStackValue<'ctx>,
    select_idx: Option<u32>,
    load_mode: LoadMode,
    lanes: u32,
) -> JitStackValue<'ctx> {
    match select_idx {
        None => {
            let abs_result = emit_vector_fabs(context, module, builder, v.xs, lanes);
            let ys = zero_vector(context, builder, lanes);
            JitStackValue { xs: abs_result, ys }
        }
        Some(idx) => emit_select_operation(
            context,
            Some(module),
            builder,
            ctx_ptr,
            SelectInputs {
                primary: v,
                secondary: None,
            },
            idx as usize,
            load_mode,
            lanes,
            SelectKind::AbsSelective,
        ),
    }
}

/// Absolute value of a vector.
///
/// Without `select_idx` it applies to the components `abs_x` and `abs_y` of every
/// feature, and with it to both components of the features in the mask.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_vector_abs<'ctx>(
    context: &'ctx Context,
    module: &Module<'ctx>,
    builder: &Builder<'ctx>,
    ctx_ptr: PointerValue<'ctx>,
    v: JitStackValue<'ctx>,
    select_idx: Option<u32>,
    abs_x: bool,
    abs_y: bool,
    load_mode: LoadMode,
    lanes: u32,
) -> JitStackValue<'ctx> {
    match select_idx {
        None => {
            let xs = if abs_x {
                emit_vector_fabs(context, module, builder, v.xs, lanes)
            } else {
                v.xs
            };
            let ys = if abs_y {
                emit_vector_fabs(context, module, builder, v.ys, lanes)
            } else {
                v.ys
            };
            JitStackValue { xs, ys }
        }
        Some(idx) => {
            // A select works on xs. The second call gets ys in their place.
            let result_xs = emit_select_operation(
                context,
                Some(module),
                builder,
                ctx_ptr,
                SelectInputs {
                    primary: JitStackValue {
                        xs: v.xs,
                        ys: zero_vector(context, builder, lanes),
                    },
                    secondary: None,
                },
                idx as usize,
                load_mode,
                lanes,
                SelectKind::AbsSelective,
            );
            let result_ys = emit_select_operation(
                context,
                Some(module),
                builder,
                ctx_ptr,
                SelectInputs {
                    primary: JitStackValue {
                        xs: v.ys,
                        ys: zero_vector(context, builder, lanes),
                    },
                    secondary: None,
                },
                idx as usize,
                load_mode,
                lanes,
                SelectKind::AbsSelective,
            );
            JitStackValue {
                xs: result_xs.xs,
                ys: result_ys.xs,
            }
        }
    }
}
