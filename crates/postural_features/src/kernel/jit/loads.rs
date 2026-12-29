//! Emits the loads from sources, static sources, shift tables and caches.

use inkwell::builder::Builder;
use inkwell::context::Context;
use inkwell::values::{FloatValue, IntValue, PointerValue};
use inkwell::{AddressSpace, IntPredicate};

use super::utils::{JitStackValue, load_ctx_field, load_ctx_ptr_field, pack_f64_vec, zero_vector};
use super::{ctx_offsets, struct_layout};

// ============================================================================
// Types
// ============================================================================

/// The LLVM context and the builder.
pub(super) struct LlvmEnv<'a, 'ctx> {
    pub context: &'ctx Context,
    pub builder: &'a Builder<'ctx>,
}

/// Source memory layout for 2D array access.
pub(super) struct SourceLayout<'ctx> {
    pub base_ptr: PointerValue<'ctx>,
    pub t_stride: IntValue<'ctx>,
    pub n_stride: IntValue<'ctx>,
    /// Whether each point of the source carries a single value. A scalar
    /// source has no second component to read, so the y load is never emitted
    /// for one.
    pub is_scalar: bool,
}

/// Whether the lanes of a batch are checked against the number of features.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum LoadMode {
    /// Every lane has a feature: `k_base + lanes <= num_features`.
    Full,
    /// The last batch of `num_features % lanes` features. The lanes past the
    /// last feature load that feature again, and no result is read from them.
    Partial,
}

// ============================================================================
// Main Load Functions
// ============================================================================

/// Emit LoadValue instruction.
///
/// `rows` is the row each lane reads from before this load's offset is added,
/// one entry per lane, and `moved_rows` says whether an edge fill above this
/// load put them there. Where it did not, they are the timestamp being
/// computed.
///
/// A load at the timestamp being computed and at offset zero reads a timestamp
/// of the source. Only the other reads are clamped into the time axis.
// These parameters are all semantically distinct and required for correct code generation.
// Grouping them further would add complexity without benefit.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_load_value<'ctx>(
    env: &LlvmEnv<'_, 'ctx>,
    ctx_ptr: PointerValue<'ctx>,
    rows: &[IntValue<'ctx>],
    moved_rows: bool,
    load_idx: usize,
    source_idx: usize,
    has_shift: bool,
    is_sequential: bool,
    constant_shift: Option<i32>,
    is_scalar: bool,
    load_mode: LoadMode,
    lanes: u32,
) -> JitStackValue<'ctx> {
    let context = env.context;
    let builder = env.builder;
    let i64_type = context.i64_type();
    let i32_type = context.i32_type();
    let ptr_type = context.ptr_type(AddressSpace::default());

    // A row an edge fill moved is some other timestamp, so a load under one is
    // clamped at offset zero as well.
    let needs_clamp = has_shift || moved_rows;

    let k_base = load_ctx_field(context, builder, ctx_ptr, ctx_offsets::K_BASE);
    let sources = load_ctx_ptr_field(context, builder, ctx_ptr, ctx_offsets::SOURCES);
    let t_len = if needs_clamp {
        load_ctx_field(context, builder, ctx_ptr, ctx_offsets::T_LEN)
    } else {
        // Not read: nothing is clamped.
        i64_type.const_zero()
    };
    let needs_resolved_table = !is_sequential || (needs_clamp && constant_shift.is_none());
    let load_resolved = if needs_resolved_table {
        load_ctx_ptr_field(context, builder, ctx_ptr, ctx_offsets::LOAD_RESOLVED)
    } else {
        // Not read: no table is used.
        ptr_type.const_null()
    };
    let num_features = if load_mode == LoadMode::Partial {
        load_ctx_field(context, builder, ctx_ptr, ctx_offsets::NUM_FEATURES)
    } else {
        i64_type.const_zero() // not read in Full mode
    };
    let source_strides = load_ctx_ptr_field(context, builder, ctx_ptr, ctx_offsets::SOURCE_STRIDES);

    // sources[source_idx]
    let source_ptr_ptr = unsafe {
        builder
            .build_gep(
                ptr_type,
                sources,
                &[i64_type.const_int(source_idx as u64, false)],
                "source_ptr_ptr",
            )
            .unwrap()
    };
    let source_ptr = builder
        .build_load(ptr_type, source_ptr_ptr, "source_ptr")
        .unwrap()
        .into_pointer_value();

    // source_strides[source_idx]
    let stride_ptr = unsafe {
        builder
            .build_gep(
                context.i8_type(),
                source_strides,
                &[i64_type.const_int(
                    (source_idx * struct_layout::SOURCE_STRIDES_SIZE) as u64,
                    false,
                )],
                "stride_ptr",
            )
            .unwrap()
    };
    let t_stride = builder
        .build_load(i64_type, stride_ptr, "t_stride")
        .unwrap()
        .into_int_value();
    let stride_ptr_n = unsafe {
        builder
            .build_gep(
                context.i8_type(),
                source_strides,
                &[i64_type.const_int(
                    (source_idx * struct_layout::SOURCE_STRIDES_SIZE
                        + struct_layout::SOURCE_STRIDES_N_STRIDE_OFFSET) as u64,
                    false,
                )],
                "stride_ptr_n",
            )
            .unwrap()
    };
    let n_stride = builder
        .build_load(i64_type, stride_ptr_n, "n_stride")
        .unwrap()
        .into_int_value();

    let layout = SourceLayout {
        base_ptr: source_ptr,
        t_stride,
        n_stride,
        is_scalar,
    };

    // load_resolved[load_idx]
    let resolved_ptr = if needs_resolved_table {
        let resolved_ptr_ptr = unsafe {
            builder
                .build_gep(
                    ptr_type,
                    load_resolved,
                    &[i64_type.const_int(load_idx as u64, false)],
                    "resolved_ptr_ptr",
                )
                .unwrap()
        };
        builder
            .build_load(ptr_type, resolved_ptr_ptr, "resolved_ptr")
            .unwrap()
            .into_pointer_value()
    } else {
        // Not read: no table is used.
        ptr_type.const_null()
    };

    let mut xs_vals = Vec::with_capacity(lanes as usize);
    let mut ys_vals = Vec::with_capacity(lanes as usize);

    for i in 0..lanes {
        let k = lane_feature(env, k_base, i, num_features, load_mode);

        let n_idx = if is_sequential {
            k
        } else {
            // load_resolved[load_idx][k].n_idx
            let resolved_offset = builder
                .build_int_mul(
                    k,
                    i64_type.const_int(struct_layout::LOAD_RESOLVED_SIZE as u64, false),
                    "resolved_offset",
                )
                .unwrap();
            let resolved_entry = unsafe {
                builder
                    .build_gep(
                        context.i8_type(),
                        resolved_ptr,
                        &[resolved_offset],
                        "resolved_entry",
                    )
                    .unwrap()
            };
            builder
                .build_load(i64_type, resolved_entry, "n_idx")
                .unwrap()
                .into_int_value()
        };

        let (x_val, y_val) = if needs_clamp {
            // A read that can leave the time axis: the row is clamped.
            let shift = if let Some(const_shift) = constant_shift {
                i32_type.const_int(const_shift as u64, true)
            } else {
                // load_resolved[load_idx][k].shift
                let resolved_offset = builder
                    .build_int_mul(
                        k,
                        i64_type.const_int(struct_layout::LOAD_RESOLVED_SIZE as u64, false),
                        "resolved_offset_shift",
                    )
                    .unwrap();
                let resolved_entry_for_shift = unsafe {
                    builder
                        .build_gep(
                            context.i8_type(),
                            resolved_ptr,
                            &[resolved_offset],
                            "resolved_entry_shift",
                        )
                        .unwrap()
                };
                let shift_ptr = unsafe {
                    builder
                        .build_gep(
                            context.i8_type(),
                            resolved_entry_for_shift,
                            &[i64_type.const_int(
                                struct_layout::LOAD_RESOLVED_SHIFT_OFFSET as u64,
                                false,
                            )],
                            "shift_ptr",
                        )
                        .unwrap()
                };
                builder
                    .build_load(i32_type, shift_ptr, "shift")
                    .unwrap()
                    .into_int_value()
            };

            let row = builder
                .build_int_truncate(rows[i as usize], i32_type, &format!("row_{i}"))
                .unwrap();
            let effective_t = builder.build_int_add(row, shift, "effective_t").unwrap();

            emit_clamped_load(env, &layout, effective_t, n_idx, t_len)
        } else {
            load_coord_at_address(env, &layout, rows[i as usize], n_idx)
        };

        xs_vals.push(x_val);
        ys_vals.push(y_val);
    }

    // A scalar source leaves ys zeroed, the shape every other scalar-producing
    // instruction pushes.
    let xs = pack_f64_vec(context, builder, &xs_vals, lanes);
    let ys = if is_scalar {
        zero_vector(context, builder, lanes)
    } else {
        pack_f64_vec(context, builder, &ys_vals, lanes)
    };

    JitStackValue { xs, ys }
}

/// Load shift values from pre-resolved table.
pub(super) fn emit_load_shift_value<'ctx>(
    env: &LlvmEnv<'_, 'ctx>,
    ctx_ptr: PointerValue<'ctx>,
    shift_idx: usize,
    load_mode: LoadMode,
    lanes: u32,
) -> JitStackValue<'ctx> {
    let LlvmEnv { context, builder } = *env;
    let f64_type = context.f64_type();
    let i64_type = context.i64_type();
    let ptr_type = context.ptr_type(AddressSpace::default());

    let k_base = load_ctx_field(context, builder, ctx_ptr, ctx_offsets::K_BASE);
    let shift_resolved = load_ctx_ptr_field(context, builder, ctx_ptr, ctx_offsets::SHIFT_RESOLVED);
    let num_features = if load_mode == LoadMode::Partial {
        load_ctx_field(context, builder, ctx_ptr, ctx_offsets::NUM_FEATURES)
    } else {
        i64_type.const_zero() // not read in Full mode
    };

    // shift_resolved[shift_idx]
    let resolved_ptr_ptr = unsafe {
        builder
            .build_gep(
                ptr_type,
                shift_resolved,
                &[i64_type.const_int(shift_idx as u64, false)],
                "shift_ptr_ptr",
            )
            .unwrap()
    };
    let resolved_ptr = builder
        .build_load(ptr_type, resolved_ptr_ptr, "shift_ptr")
        .unwrap()
        .into_pointer_value();

    let mut vals = Vec::with_capacity(lanes as usize);

    for i in 0..lanes {
        let k = lane_feature(env, k_base, i, num_features, load_mode);

        let value_ptr = unsafe {
            builder
                .build_gep(f64_type, resolved_ptr, &[k], &format!("value_ptr_{i}"))
                .unwrap()
        };
        let value = builder
            .build_load(f64_type, value_ptr, &format!("value_{i}"))
            .unwrap()
            .into_float_value();

        vals.push(value);
    }

    let xs = pack_f64_vec(context, builder, &vals, lanes);
    let ys = zero_vector(context, builder, lanes);

    JitStackValue { xs, ys }
}

/// Load values from static sources (N×2 for points and vectors, N for scalars;
/// no time dimension).
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_load_static_value<'ctx>(
    env: &LlvmEnv<'_, 'ctx>,
    ctx_ptr: PointerValue<'ctx>,
    load_idx: usize,
    source_idx: usize,
    is_scalar: bool,
    load_mode: LoadMode,
    lanes: u32,
) -> JitStackValue<'ctx> {
    let LlvmEnv { context, builder } = *env;
    let f64_type = context.f64_type();
    let i64_type = context.i64_type();
    let ptr_type = context.ptr_type(AddressSpace::default());

    let k_base = load_ctx_field(context, builder, ctx_ptr, ctx_offsets::K_BASE);
    let static_sources = load_ctx_ptr_field(context, builder, ctx_ptr, ctx_offsets::STATIC_SOURCES);
    let static_load_resolved =
        load_ctx_ptr_field(context, builder, ctx_ptr, ctx_offsets::STATIC_LOAD_RESOLVED);
    let static_source_strides = load_ctx_ptr_field(
        context,
        builder,
        ctx_ptr,
        ctx_offsets::STATIC_SOURCE_STRIDES,
    );
    let num_features = if load_mode == LoadMode::Partial {
        load_ctx_field(context, builder, ctx_ptr, ctx_offsets::NUM_FEATURES)
    } else {
        i64_type.const_zero()
    };

    // static_sources[source_idx]
    let source_ptr_ptr = unsafe {
        builder
            .build_gep(
                ptr_type,
                static_sources,
                &[i64_type.const_int(source_idx as u64, false)],
                "static_src_ptr_ptr",
            )
            .unwrap()
    };
    let source_ptr = builder
        .build_load(ptr_type, source_ptr_ptr, "static_src_ptr")
        .unwrap()
        .into_pointer_value();

    // static_source_strides[source_idx]
    let stride_ptr = unsafe {
        builder
            .build_gep(
                i64_type,
                static_source_strides,
                &[i64_type.const_int(source_idx as u64, false)],
                "static_stride_ptr",
            )
            .unwrap()
    };
    let n_stride = builder
        .build_load(i64_type, stride_ptr, "static_n_stride")
        .unwrap()
        .into_int_value();

    // static_load_resolved[load_idx]
    let resolved_ptr_ptr = unsafe {
        builder
            .build_gep(
                ptr_type,
                static_load_resolved,
                &[i64_type.const_int(load_idx as u64, false)],
                "static_resolved_ptr_ptr",
            )
            .unwrap()
    };
    let resolved_ptr = builder
        .build_load(ptr_type, resolved_ptr_ptr, "static_resolved_ptr")
        .unwrap()
        .into_pointer_value();

    let mut xs = Vec::with_capacity(lanes as usize);
    let mut ys = Vec::with_capacity(lanes as usize);

    for i in 0..lanes {
        let k = lane_feature(env, k_base, i, num_features, load_mode);

        // static_load_resolved[load_idx][k]
        let n_idx_ptr = unsafe {
            builder
                .build_gep(
                    i64_type,
                    resolved_ptr,
                    &[k],
                    &format!("static_n_idx_ptr_{i}"),
                )
                .unwrap()
        };
        let n_idx = builder
            .build_load(i64_type, n_idx_ptr, &format!("static_n_idx_{i}"))
            .unwrap()
            .into_int_value();

        let offset = builder
            .build_int_mul(n_idx, n_stride, &format!("static_offset_{i}"))
            .unwrap();

        let x_addr = unsafe {
            builder
                .build_gep(
                    context.i8_type(),
                    source_ptr,
                    &[offset],
                    &format!("static_x_addr_{i}"),
                )
                .unwrap()
        };
        let x = builder
            .build_load(f64_type, x_addr, &format!("static_x_{i}"))
            .unwrap()
            .into_float_value();

        // A scalar source has no second component to read.
        let y = if is_scalar {
            f64_type.const_float(0.0)
        } else {
            let offset_y = builder
                .build_int_add(
                    offset,
                    i64_type.const_int(struct_layout::COORD_Y_OFFSET as u64, false),
                    &format!("static_offset_y_{i}"),
                )
                .unwrap();
            let y_addr = unsafe {
                builder
                    .build_gep(
                        context.i8_type(),
                        source_ptr,
                        &[offset_y],
                        &format!("static_y_addr_{i}"),
                    )
                    .unwrap()
            };
            builder
                .build_load(f64_type, y_addr, &format!("static_y_{i}"))
                .unwrap()
                .into_float_value()
        };

        xs.push(x);
        ys.push(y);
    }

    // A scalar source leaves ys zeroed, the shape every other scalar-producing
    // instruction pushes.
    let xs_vec = pack_f64_vec(context, builder, &xs, lanes);
    let ys_vec = if is_scalar {
        zero_vector(context, builder, lanes)
    } else {
        pack_f64_vec(context, builder, &ys, lanes)
    };

    JitStackValue {
        xs: xs_vec,
        ys: ys_vec,
    }
}

/// Emit LoadCacheValue instruction.
///
/// `resolved_global` is a constant array in the module: the entry of the cache
/// the feature `k` reads. A sequential load reads the entry `k` and leaves the
/// array alone.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_load_cache_value<'ctx>(
    env: &LlvmEnv<'_, 'ctx>,
    ctx_ptr: PointerValue<'ctx>,
    _load_idx: usize,
    cache_idx: usize,
    is_scalar: bool,
    is_sequential: bool,
    resolved_global: PointerValue<'ctx>,
    load_mode: LoadMode,
    lanes: u32,
) -> JitStackValue<'ctx> {
    let LlvmEnv { context, builder } = *env;
    let f64_type = context.f64_type();
    let i64_type = context.i64_type();
    let ptr_type = context.ptr_type(AddressSpace::default());

    let k_base = load_ctx_field(context, builder, ctx_ptr, ctx_offsets::K_BASE);
    let cache_ptrs = load_ctx_ptr_field(context, builder, ctx_ptr, ctx_offsets::CACHE_PTRS);
    let num_features = if load_mode == LoadMode::Partial {
        load_ctx_field(context, builder, ctx_ptr, ctx_offsets::NUM_FEATURES)
    } else {
        i64_type.const_zero() // not read in Full mode
    };

    // cache_ptrs[cache_idx * 2]
    let xs_ptr_ptr = unsafe {
        builder
            .build_gep(
                ptr_type,
                cache_ptrs,
                &[i64_type.const_int((cache_idx * 2) as u64, false)],
                "cache_xs_ptr_ptr",
            )
            .unwrap()
    };
    let xs_buffer = builder
        .build_load(ptr_type, xs_ptr_ptr, "cache_xs_buffer")
        .unwrap()
        .into_pointer_value();

    // cache_ptrs[cache_idx * 2 + 1]
    let ys_buffer = if !is_scalar {
        let ys_ptr_ptr = unsafe {
            builder
                .build_gep(
                    ptr_type,
                    cache_ptrs,
                    &[i64_type.const_int((cache_idx * 2 + 1) as u64, false)],
                    "cache_ys_ptr_ptr",
                )
                .unwrap()
        };
        Some(
            builder
                .build_load(ptr_type, ys_ptr_ptr, "cache_ys_buffer")
                .unwrap()
                .into_pointer_value(),
        )
    } else {
        None
    };

    let mut xs_vals = Vec::with_capacity(lanes as usize);
    let mut ys_vals = Vec::with_capacity(lanes as usize);

    for i in 0..lanes {
        let k = lane_feature(env, k_base, i, num_features, load_mode);

        let cache_k = if is_sequential {
            k
        } else {
            let resolved_entry_ptr = unsafe {
                builder
                    .build_gep(
                        i64_type,
                        resolved_global,
                        &[k],
                        &format!("cache_resolved_ptr_{i}"),
                    )
                    .unwrap()
            };
            builder
                .build_load(i64_type, resolved_entry_ptr, &format!("cache_k_{i}"))
                .unwrap()
                .into_int_value()
        };

        let x_addr = unsafe {
            builder
                .build_gep(
                    f64_type,
                    xs_buffer,
                    &[cache_k],
                    &format!("cache_x_addr_{i}"),
                )
                .unwrap()
        };
        let x = builder
            .build_load(f64_type, x_addr, &format!("cache_x_{i}"))
            .unwrap()
            .into_float_value();

        let y = if let Some(ys_buf) = ys_buffer {
            let y_addr = unsafe {
                builder
                    .build_gep(f64_type, ys_buf, &[cache_k], &format!("cache_y_addr_{i}"))
                    .unwrap()
            };
            builder
                .build_load(f64_type, y_addr, &format!("cache_y_{i}"))
                .unwrap()
                .into_float_value()
        } else {
            f64_type.const_float(0.0)
        };

        xs_vals.push(x);
        ys_vals.push(y);
    }

    let xs_vec = pack_f64_vec(context, builder, &xs_vals, lanes);
    let ys_vec = pack_f64_vec(context, builder, &ys_vals, lanes);

    JitStackValue {
        xs: xs_vec,
        ys: ys_vec,
    }
}

// ============================================================================
// Internal Load Helpers
// ============================================================================

/// Load (x, y) at base_ptr + t * t_stride + n_idx * n_stride.
///
/// A scalar source stores one value per point, so its y is not read and comes
/// back as zero, matching what every other scalar-producing instruction leaves
/// on the stack.
fn load_coord_at_address<'ctx>(
    env: &LlvmEnv<'_, 'ctx>,
    layout: &SourceLayout<'ctx>,
    t: IntValue<'ctx>, // i64
    n_idx: IntValue<'ctx>,
) -> (FloatValue<'ctx>, FloatValue<'ctx>) {
    let f64_type = env.context.f64_type();
    let i64_type = env.context.i64_type();

    let t_offset = env
        .builder
        .build_int_mul(t, layout.t_stride, "t_offset")
        .unwrap();
    let n_offset = env
        .builder
        .build_int_mul(n_idx, layout.n_stride, "n_offset")
        .unwrap();
    let coord_offset = env
        .builder
        .build_int_add(t_offset, n_offset, "coord_offset")
        .unwrap();
    let addr = unsafe {
        env.builder
            .build_gep(
                env.context.i8_type(),
                layout.base_ptr,
                &[coord_offset],
                "addr",
            )
            .unwrap()
    };

    let x = env
        .builder
        .build_load(f64_type, addr, "x")
        .unwrap()
        .into_float_value();

    if layout.is_scalar {
        return (x, f64_type.const_float(0.0));
    }

    let y_ptr = unsafe {
        env.builder
            .build_gep(
                env.context.i8_type(),
                addr,
                &[i64_type.const_int(struct_layout::COORD_Y_OFFSET as u64, false)],
                "y_ptr",
            )
            .unwrap()
    };
    let y = env
        .builder
        .build_load(f64_type, y_ptr, "y")
        .unwrap()
        .into_float_value();

    (x, y)
}

/// Emit a load whose row is clamped into the time axis.
///
/// A read this far out is a boundary row of the mask above it, which overwrites
/// the whole row afterwards, so the value read there is never part of a
/// result. Clamping makes it a defined value instead of a read past the end of
/// the array. The nearest timestamp costs one pair of comparisons and reads
/// memory the source owns.
fn emit_clamped_load<'ctx>(
    env: &LlvmEnv<'_, 'ctx>,
    layout: &SourceLayout<'ctx>,
    effective_t: IntValue<'ctx>, // i32
    n_idx: IntValue<'ctx>,
    t_len: IntValue<'ctx>,
) -> (FloatValue<'ctx>, FloatValue<'ctx>) {
    let i32_type = env.context.i32_type();
    let i64_type = env.context.i64_type();

    let zero = i32_type.const_int(0, false);
    let t_len_i32 = env
        .builder
        .build_int_truncate(t_len, i32_type, "t_len_i32")
        .unwrap();
    let max_t = env
        .builder
        .build_int_sub(t_len_i32, i32_type.const_int(1, false), "max_t")
        .unwrap();

    let is_negative = env
        .builder
        .build_int_compare(IntPredicate::SLT, effective_t, zero, "is_negative")
        .unwrap();
    let clamped_low = env
        .builder
        .build_select(is_negative, zero, effective_t, "clamped_low")
        .unwrap()
        .into_int_value();
    let is_too_large = env
        .builder
        .build_int_compare(IntPredicate::SGT, clamped_low, max_t, "is_too_large")
        .unwrap();
    let clamped = env
        .builder
        .build_select(is_too_large, max_t, clamped_low, "clamped")
        .unwrap()
        .into_int_value();

    let clamped_i64 = env
        .builder
        .build_int_s_extend(clamped, i64_type, "clamped_i64")
        .unwrap();

    load_coord_at_address(env, layout, clamped_i64, n_idx)
}

/// The feature a lane loads for.
///
/// A lane of a partial batch past the last feature loads for the last one,
/// which keeps every index it computes inside the table and the source it
/// addresses. Every operation works on each lane alone, and only the lanes with
/// a feature of their own reach a result.
fn lane_feature<'ctx>(
    env: &LlvmEnv<'_, 'ctx>,
    k_base: IntValue<'ctx>,
    lane: u32,
    num_features: IntValue<'ctx>,
    load_mode: LoadMode,
) -> IntValue<'ctx> {
    let offset = env.context.i64_type().const_int(lane as u64, false);
    let k = env
        .builder
        .build_int_add(k_base, offset, &format!("k_{lane}"))
        .unwrap();
    clamp_k_for_partial_mode(env.context, env.builder, k, num_features, load_mode)
}

/// The feature whose table entries a lane reads.
///
/// In a partial batch `k` can be past the last feature, and the last feature
/// takes its place. In a full batch `k` is returned unchanged.
pub(super) fn clamp_k_for_partial_mode<'ctx>(
    context: &'ctx Context,
    builder: &Builder<'ctx>,
    k: IntValue<'ctx>,
    num_features: IntValue<'ctx>,
    load_mode: LoadMode,
) -> IntValue<'ctx> {
    if load_mode == LoadMode::Full {
        return k;
    }

    let i64_type = context.i64_type();
    let one = i64_type.const_int(1, false);
    // At least 1: the subtraction must not wrap.
    let safe_nf = builder
        .build_select(
            builder
                .build_int_compare(
                    IntPredicate::UGT,
                    num_features,
                    i64_type.const_zero(),
                    "nf_gt_zero",
                )
                .unwrap(),
            num_features,
            one,
            "nf_at_least_one",
        )
        .unwrap()
        .into_int_value();
    let max_k = builder.build_int_sub(safe_nf, one, "max_k").unwrap();
    builder
        .build_select(
            builder
                .build_int_compare(IntPredicate::ULT, k, num_features, "k_lt_max")
                .unwrap(),
            k,
            max_k,
            "k_clamped",
        )
        .unwrap()
        .into_int_value()
}
