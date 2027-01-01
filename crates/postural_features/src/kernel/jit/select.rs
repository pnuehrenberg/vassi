//! Emits constants, selects between components, and absolute values.

use inkwell::IntPredicate;
use inkwell::builder::Builder;
use inkwell::context::Context;
use inkwell::values::PointerValue;

use super::ctx_offsets;
use super::loads::{LlvmEnv, lane_feature};
use super::tables::emit_table_entry;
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
    /// The x and the y component.
    Flatten,
    /// The absolute value and the value.
    AbsSelective,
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

/// Choose per lane: where `takes_first` is true, the first value of `kind`.
pub(super) fn emit_select_operation<'ctx>(
    env: &LlvmEnv<'_, 'ctx>,
    ctx_ptr: PointerValue<'ctx>,
    value: JitStackValue<'ctx>,
    takes_first: &[bool],
    lanes: u32,
    kind: SelectKind,
) -> JitStackValue<'ctx> {
    let LlvmEnv {
        context,
        module,
        builder,
    } = *env;
    let i32_type = context.i32_type();
    let i8_type = context.i8_type();
    let f64_type = context.f64_type();
    let vec_type = f64_type.vec_type(lanes);

    let name_prefix = match kind {
        SelectKind::Flatten => "flatten",
        SelectKind::AbsSelective => "abs",
    };

    let k_base = load_ctx_field(context, builder, ctx_ptr, ctx_offsets::K_BASE);

    let fabs_fn = matches!(kind, SelectKind::AbsSelective)
        .then(|| get_scalar_fabs_intrinsic(context, module));

    let mut result_xs = vec_type.get_undef();

    for i in 0..lanes {
        let k = lane_feature(env, k_base, i);

        let cond_byte =
            emit_table_entry(env, takes_first, 0, k, i8_type, "cond_byte").into_int_value();
        let cond = builder
            .build_int_compare(
                IntPredicate::NE,
                cond_byte,
                i8_type.const_int(0, false),
                &format!("{name_prefix}_cond_{i}"),
            )
            .unwrap();

        let selected = match kind {
            SelectKind::Flatten => {
                let x_val = builder
                    .build_extract_element(
                        value.xs,
                        i32_type.const_int(i as u64, false),
                        &format!("{name_prefix}_x_{i}"),
                    )
                    .unwrap()
                    .into_float_value();

                let y_val = builder
                    .build_extract_element(
                        value.ys,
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
                        value.xs,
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

/// Absolute value of a scalar: of every feature, or of those where `taken` is true.
pub(super) fn emit_scalar_abs<'ctx>(
    env: &LlvmEnv<'_, 'ctx>,
    ctx_ptr: PointerValue<'ctx>,
    v: JitStackValue<'ctx>,
    taken: Option<&[bool]>,
    lanes: u32,
) -> JitStackValue<'ctx> {
    let LlvmEnv {
        context,
        module,
        builder,
    } = *env;
    match taken {
        None => {
            let abs_result = emit_vector_fabs(context, module, builder, v.xs, lanes);
            let ys = zero_vector(context, builder, lanes);
            JitStackValue { xs: abs_result, ys }
        }
        Some(taken) => {
            emit_select_operation(env, ctx_ptr, v, taken, lanes, SelectKind::AbsSelective)
        }
    }
}

/// Absolute value of a vector.
///
/// Without `taken` it applies to the components `abs_x` and `abs_y` of every feature, and
/// with it to both components of the features where it is true.
pub(super) fn emit_vector_abs<'ctx>(
    env: &LlvmEnv<'_, 'ctx>,
    ctx_ptr: PointerValue<'ctx>,
    v: JitStackValue<'ctx>,
    taken: Option<&[bool]>,
    abs_x: bool,
    abs_y: bool,
    lanes: u32,
) -> JitStackValue<'ctx> {
    let LlvmEnv {
        context,
        module,
        builder,
    } = *env;
    match taken {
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
        Some(taken) => {
            // A select works on xs. The second call gets ys in their place.
            let result_xs = emit_select_operation(
                env,
                ctx_ptr,
                JitStackValue {
                    xs: v.xs,
                    ys: zero_vector(context, builder, lanes),
                },
                taken,
                lanes,
                SelectKind::AbsSelective,
            );
            let result_ys = emit_select_operation(
                env,
                ctx_ptr,
                JitStackValue {
                    xs: v.ys,
                    ys: zero_vector(context, builder, lanes),
                },
                taken,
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
