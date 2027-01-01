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

use std::mem::offset_of;

use inkwell::IntPredicate;
use inkwell::values::{IntValue, PointerValue, VectorValue};

use crate::physical::ResolvedRowMask;
use crate::primitives::{FillMode, Reach};

use super::ctx_offsets;
use super::loads::{LlvmEnv, lane_feature};
use super::tables::emit_table_entry;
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

/// A number of a mask for the feature `k`: the constant that all features share, or the
/// number at `offset` bytes in its entry of `table`.
fn mask_number<'ctx, T>(
    env: &LlvmEnv<'_, 'ctx>,
    shared: Option<i32>,
    table: &[T],
    offset: usize,
    k: IntValue<'ctx>,
    name: &str,
) -> IntValue<'ctx> {
    let i32_type = env.context.i32_type();
    match shared {
        Some(value) => i32_type.const_int(value as u64, true),
        None => emit_table_entry(env, table, offset, k, i32_type, name).into_int_value(),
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
fn mask_lanes<'ctx>(
    env: &LlvmEnv<'_, 'ctx>,
    ctx_ptr: PointerValue<'ctx>,
    rows: &[IntValue<'ctx>],
    mask: &ResolvedRowMask,
    lanes: u32,
) -> MaskLanes<'ctx> {
    let context = env.context;
    let builder = env.builder;
    let i32_type = context.i32_type();

    let shared_offset = mask.constant_offset();
    let shared_reach = mask.constant_reach();
    let uniform =
        shared_offset.is_some() && shared_reach.is_some() && rows.iter().all(|row| *row == rows[0]);

    let t_len = load_ctx_field(context, builder, ctx_ptr, ctx_offsets::T_LEN);
    let t_len_i32 = builder
        .build_int_truncate(t_len, i32_type, "mask_t_len")
        .unwrap();
    let last_row = builder
        .build_int_sub(t_len_i32, i32_type.const_int(1, false), "mask_last_row")
        .unwrap();
    let k_base = load_ctx_field(context, builder, ctx_ptr, ctx_offsets::K_BASE);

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
        let k = lane_feature(env, k_base, lane);

        let row = builder
            .build_int_truncate(rows[lane as usize], i32_type, &format!("mask_row_{lane}"))
            .unwrap();
        let offset = mask_number(env, shared_offset, &mask.offsets, 0, k, "mask_offset");
        let (lo, hi) = (offset_of!(Reach, lo), offset_of!(Reach, hi));
        let shared_lo = shared_reach.map(|reach| reach.lo);
        let lo = mask_number(env, shared_lo, &mask.reaches, lo, k, "mask_lo");
        let shared_hi = shared_reach.map(|reach| reach.hi);
        let hi = mask_number(env, shared_hi, &mask.reaches, hi, k, "mask_hi");

        let at = builder.build_int_add(row, offset, &format!("mask_at_{lane}"));
        resolved.at.push(at.unwrap());
        let first = builder.build_int_neg(lo, &format!("mask_first_{lane}"));
        resolved.first.push(first.unwrap());
        let last = builder.build_int_sub(last_row, hi, &format!("mask_last_{lane}"));
        resolved.last.push(last.unwrap());
    }
    resolved
}

/// Emit `EnterRowScope`: the rows the subtree below an edge fill is computed
/// for, each clamped into the rows that lane's reads all fall inside.
///
/// A time axis shorter than a lane's reach leaves that range empty and the
/// clamp falls outside the axis. The loads below clamp again, and the mask
/// closing the scope writes NaN over that lane.
pub(super) fn emit_enter_row_scope<'ctx>(
    env: &LlvmEnv<'_, 'ctx>,
    ctx_ptr: PointerValue<'ctx>,
    rows: &[IntValue<'ctx>],
    mask: &ResolvedRowMask,
    lanes: u32,
) -> Vec<IntValue<'ctx>> {
    let builder = env.builder;
    let i64_type = env.context.i64_type();
    let resolved = mask_lanes(env, ctx_ptr, rows, mask, lanes);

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
pub(super) fn emit_row_mask<'ctx>(
    env: &LlvmEnv<'_, 'ctx>,
    ctx_ptr: PointerValue<'ctx>,
    rows: &[IntValue<'ctx>],
    value: JitStackValue<'ctx>,
    mask: &ResolvedRowMask,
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
    let resolved = mask_lanes(env, ctx_ptr, rows, mask, lanes);
    let edge = mask.is_edge_fill();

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
