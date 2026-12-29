//! Row scopes and row masks: which timestamp a subtree is computed for, and
//! what a boundary row of it takes.
//!
//! Each output feature has a reach, the offsets the reads feeding it use. Row
//! `t` of a feature is valid when `t + lo >= 0` and `t + hi < T` for that
//! feature's reach, and a boundary row otherwise. A constant fill writes its
//! value into every component of a boundary row; an absent fill writes NaN. An
//! edge fill opens a scope instead, computing the subtree at `t` clamped into
//! `[-lo, T - 1 - hi]`. A boundary row is then a copy of the nearest row whose
//! reads all fall inside the time axis.
//!
//! A lane is a feature, so each of these is a per-lane value. Where every
//! feature of a mask agrees on its offset and its reach, one comparison
//! decides the whole batch.

use inkwell::IntPredicate;
use inkwell::context::Context;
use inkwell::module::Module;
use inkwell::values::{IntValue, PointerValue, VectorValue};

use crate::physical::ResolvedRowMask;
use crate::primitives::FillMode;

use super::ctx_offsets;
use super::loads::{LlvmEnv, LoadMode, clamp_k_for_partial_mode};
use super::utils::{JitStackValue, load_ctx_field, splat_to_vector};

/// The rows a subtree is computed for when nothing above it moved them: the
/// timestamp the kernel was called with, one entry per lane.
pub(super) fn timestamp_rows<'ctx>(
    env: &LlvmEnv<'_, 'ctx>,
    ctx_ptr: PointerValue<'ctx>,
    lanes: u32,
) -> Vec<IntValue<'ctx>> {
    let t = load_ctx_field(env.context, env.builder, ctx_ptr, ctx_offsets::T);
    vec![t; lanes as usize]
}

/// One mask operand as the lanes see it: a compile-time constant where every
/// feature agrees on it, a table indexed by the feature otherwise.
enum FeatureValue<'ctx> {
    Same(i32),
    Table(PointerValue<'ctx>),
}

impl<'ctx> FeatureValue<'ctx> {
    /// `values` as a constant where they agree, and as a global constant array
    /// otherwise. The table is part of the compiled module, which leaves the
    /// executor no pointer to keep current between sections.
    fn of(
        context: &'ctx Context,
        module: &Module<'ctx>,
        name: &str,
        values: &[i32],
        shared: Option<i32>,
    ) -> Self {
        if let Some(value) = shared {
            return FeatureValue::Same(value);
        }
        let i32_type = context.i32_type();
        let entries: Vec<_> = values
            .iter()
            .map(|value| i32_type.const_int(*value as u64, true))
            .collect();
        let global = module.add_global(i32_type.array_type(entries.len() as u32), None, name);
        global.set_initializer(&i32_type.const_array(&entries));
        global.set_constant(true);
        global.set_unnamed_addr(true);
        FeatureValue::Table(global.as_pointer_value())
    }

    /// This operand for the feature `k` addresses.
    fn read(&self, env: &LlvmEnv<'_, 'ctx>, k: IntValue<'ctx>, name: &str) -> IntValue<'ctx> {
        let i32_type = env.context.i32_type();
        match self {
            FeatureValue::Same(value) => i32_type.const_int(*value as u64, true),
            FeatureValue::Table(table) => {
                let entry = unsafe {
                    env.builder
                        .build_gep(i32_type, *table, &[k], &format!("{name}_ptr"))
                        .unwrap()
                };
                env.builder
                    .build_load(i32_type, entry, name)
                    .unwrap()
                    .into_int_value()
            }
        }
    }
}

/// What one mask asks of each lane: the row it is read at, and the first and
/// last row that lane can be computed from real samples at.
///
/// `uniform` says the three values are the same for every lane. That is the
/// shape of a mask with no shift above it and one reach across its features.
struct MaskLanes<'ctx> {
    at: Vec<IntValue<'ctx>>,
    first: Vec<IntValue<'ctx>>,
    last: Vec<IntValue<'ctx>>,
    uniform: bool,
}

/// Resolve a mask against the lanes of one batch.
#[allow(clippy::too_many_arguments)]
fn mask_lanes<'ctx>(
    env: &LlvmEnv<'_, 'ctx>,
    module: &Module<'ctx>,
    ctx_ptr: PointerValue<'ctx>,
    rows: &[IntValue<'ctx>],
    mask: &ResolvedRowMask,
    mask_idx: usize,
    load_mode: LoadMode,
    lanes: u32,
) -> MaskLanes<'ctx> {
    let context = env.context;
    let builder = env.builder;
    let i32_type = context.i32_type();
    let i64_type = context.i64_type();

    let shared_offset = mask.constant_offset();
    let shared_reach = mask.constant_reach();
    let uniform =
        shared_offset.is_some() && shared_reach.is_some() && rows.iter().all(|row| *row == rows[0]);

    let offsets = FeatureValue::of(
        context,
        module,
        &format!("row_mask_offsets_{mask_idx}"),
        &mask.offsets,
        shared_offset,
    );
    let earliest = FeatureValue::of(
        context,
        module,
        &format!("row_mask_first_{mask_idx}"),
        &mask
            .reaches
            .iter()
            .map(|reach| -reach.lo)
            .collect::<Vec<_>>(),
        shared_reach.map(|reach| -reach.lo),
    );
    let span = FeatureValue::of(
        context,
        module,
        &format!("row_mask_span_{mask_idx}"),
        &mask
            .reaches
            .iter()
            .map(|reach| reach.hi + 1)
            .collect::<Vec<_>>(),
        shared_reach.map(|reach| reach.hi + 1),
    );

    let t_len = load_ctx_field(context, builder, ctx_ptr, ctx_offsets::T_LEN);
    let t_len_i32 = builder
        .build_int_truncate(t_len, i32_type, "mask_t_len")
        .unwrap();
    let k_base = load_ctx_field(context, builder, ctx_ptr, ctx_offsets::K_BASE);
    let num_features = if load_mode == LoadMode::Partial {
        load_ctx_field(context, builder, ctx_ptr, ctx_offsets::NUM_FEATURES)
    } else {
        i64_type.const_zero()
    };

    let mut resolved = MaskLanes {
        at: Vec::with_capacity(lanes as usize),
        first: Vec::with_capacity(lanes as usize),
        last: Vec::with_capacity(lanes as usize),
        uniform,
    };
    for lane in 0..lanes {
        if uniform && lane > 0 {
            resolved.at.push(resolved.at[0]);
            resolved.first.push(resolved.first[0]);
            resolved.last.push(resolved.last[0]);
            continue;
        }
        let k = builder
            .build_int_add(
                k_base,
                i64_type.const_int(lane as u64, false),
                &format!("mask_k_{lane}"),
            )
            .unwrap();
        let k = clamp_k_for_partial_mode(context, builder, k, num_features, load_mode);

        let row = builder
            .build_int_truncate(rows[lane as usize], i32_type, &format!("mask_row_{lane}"))
            .unwrap();
        let offset = offsets.read(env, k, &format!("mask_off_{lane}"));
        resolved.at.push(
            builder
                .build_int_add(row, offset, &format!("mask_at_{lane}"))
                .unwrap(),
        );
        resolved
            .first
            .push(earliest.read(env, k, &format!("mask_first_{lane}")));
        let after = span.read(env, k, &format!("mask_span_{lane}"));
        resolved.last.push(
            builder
                .build_int_sub(t_len_i32, after, &format!("mask_last_{lane}"))
                .unwrap(),
        );
    }
    resolved
}

/// Emit `EnterRowScope`: the rows the subtree below an edge fill is computed
/// for, each clamped into the rows that lane's reads all fall inside.
///
/// A time axis shorter than a lane's reach leaves that range empty and the
/// clamp falls outside the axis. The loads below clamp again, and the mask
/// closing the scope writes NaN over that lane.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_enter_row_scope<'ctx>(
    env: &LlvmEnv<'_, 'ctx>,
    module: &Module<'ctx>,
    ctx_ptr: PointerValue<'ctx>,
    rows: &[IntValue<'ctx>],
    mask: &ResolvedRowMask,
    mask_idx: usize,
    load_mode: LoadMode,
    lanes: u32,
) -> Vec<IntValue<'ctx>> {
    let builder = env.builder;
    let i64_type = env.context.i64_type();
    let resolved = mask_lanes(env, module, ctx_ptr, rows, mask, mask_idx, load_mode, lanes);

    (0..lanes as usize)
        .map(|lane| {
            let (at, first, last) = (resolved.at[lane], resolved.first[lane], resolved.last[lane]);
            let too_early = builder
                .build_int_compare(IntPredicate::SLT, at, first, &format!("early_{lane}"))
                .unwrap();
            let raised = builder
                .build_select(too_early, first, at, &format!("raised_{lane}"))
                .unwrap()
                .into_int_value();
            let too_late = builder
                .build_int_compare(IntPredicate::SGT, raised, last, &format!("late_{lane}"))
                .unwrap();
            let clamped = builder
                .build_select(too_late, last, raised, &format!("scope_row_{lane}"))
                .unwrap()
                .into_int_value();
            builder
                .build_int_s_extend(clamped, i64_type, &format!("scope_row_i64_{lane}"))
                .unwrap()
        })
        .collect()
}

/// Emit `RowMask`: replace every boundary row of `value`.
///
/// Under an edge fill the subtree was computed at a valid row already. The
/// rows left to replace are those of a lane whose reach the time axis is too
/// short to contain.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_row_mask<'ctx>(
    env: &LlvmEnv<'_, 'ctx>,
    module: &Module<'ctx>,
    ctx_ptr: PointerValue<'ctx>,
    rows: &[IntValue<'ctx>],
    value: JitStackValue<'ctx>,
    mask: &ResolvedRowMask,
    mask_idx: usize,
    load_mode: LoadMode,
    lanes: u32,
) -> JitStackValue<'ctx> {
    let context = env.context;
    let builder = env.builder;
    let f64_type = context.f64_type();

    let fill = match mask.fill {
        Some(FillMode::Constant(value)) => f64_type.const_float(value),
        _ => f64_type.const_float(f64::NAN),
    };
    let fill = splat_to_vector(context, builder, fill, lanes);
    let resolved = mask_lanes(env, module, ctx_ptr, rows, mask, mask_idx, load_mode, lanes);
    let edge = matches!(mask.fill, Some(FillMode::Edge));

    let valid: Vec<IntValue<'ctx>> = (0..lanes as usize)
        .map(|lane| {
            let (at, first, last) = (resolved.at[lane], resolved.first[lane], resolved.last[lane]);
            if edge {
                // The row this lane was computed at lies in `[first, last]`
                // whenever that range contains a row at all.
                return builder
                    .build_int_compare(IntPredicate::SLE, first, last, &format!("has_row_{lane}"))
                    .unwrap();
            }
            let not_early = builder
                .build_int_compare(IntPredicate::SGE, at, first, &format!("not_early_{lane}"))
                .unwrap();
            let not_late = builder
                .build_int_compare(IntPredicate::SLE, at, last, &format!("not_late_{lane}"))
                .unwrap();
            builder
                .build_and(not_early, not_late, &format!("valid_{lane}"))
                .unwrap()
        })
        .collect();

    if resolved.uniform {
        return JitStackValue {
            xs: builder
                .build_select(valid[0], value.xs, fill, "mask_xs")
                .unwrap()
                .into_vector_value(),
            ys: builder
                .build_select(valid[0], value.ys, fill, "mask_ys")
                .unwrap()
                .into_vector_value(),
        };
    }

    JitStackValue {
        xs: blend_lanes(env, &valid, value.xs, fill, "mask_xs"),
        ys: blend_lanes(env, &valid, value.ys, fill, "mask_ys"),
    }
}

/// Take each lane from `value` where its condition is true, and from `fill`
/// otherwise.
fn blend_lanes<'ctx>(
    env: &LlvmEnv<'_, 'ctx>,
    conditions: &[IntValue<'ctx>],
    value: VectorValue<'ctx>,
    fill: VectorValue<'ctx>,
    name: &str,
) -> VectorValue<'ctx> {
    let builder = env.builder;
    let i32_type = env.context.i32_type();
    let mut blended = value;
    for (lane, condition) in conditions.iter().enumerate() {
        let position = i32_type.const_int(lane as u64, false);
        let kept = builder
            .build_extract_element(value, position, &format!("{name}_kept_{lane}"))
            .unwrap()
            .into_float_value();
        let filled = builder
            .build_extract_element(fill, position, &format!("{name}_fill_{lane}"))
            .unwrap()
            .into_float_value();
        let chosen = builder
            .build_select(*condition, kept, filled, &format!("{name}_sel_{lane}"))
            .unwrap()
            .into_float_value();
        blended = builder
            .build_insert_element(blended, chosen, position, &format!("{name}_{lane}"))
            .unwrap();
    }
    blended
}
