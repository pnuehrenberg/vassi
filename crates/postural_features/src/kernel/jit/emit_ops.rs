//! Emits arithmetic, geometric operations and projections.

use inkwell::FloatPredicate;
use inkwell::builder::Builder;
use inkwell::context::Context;
use inkwell::module::Module;
use inkwell::values::VectorValue;

use super::utils::{
    JitStackValue, emit_vector_fabs, emit_vector_floor, emit_vector_sqrt, get_vector_max_intrinsic,
    get_vector_min_intrinsic, pack_f64_vec, splat_to_vector, zero_vector,
};

// ============================================================================
// Arithmetic Operations
// ============================================================================

/// Arithmetic operation type.
#[derive(Clone, Copy)]
pub(super) enum ArithOp {
    Add,
    Sub,
    Mul,
    Div,
}

impl ArithOp {
    pub fn name(self) -> &'static str {
        match self {
            ArithOp::Add => "add",
            ArithOp::Sub => "sub",
            ArithOp::Mul => "mul",
            ArithOp::Div => "div",
        }
    }
}

/// Min/max operation type, carrying the NaN rule so the two cannot separate.
#[derive(Clone, Copy)]
pub(super) enum MinMaxOp {
    Min { exclude_nan: bool },
    Max { exclude_nan: bool },
}

/// Binary arithmetic on vectors (both xs and ys).
pub(super) fn emit_vec_binary<'ctx>(
    builder: &Builder<'ctx>,
    a: JitStackValue<'ctx>,
    b: JitStackValue<'ctx>,
    op: ArithOp,
) -> JitStackValue<'ctx> {
    let name = op.name();
    let (xs, ys) = match op {
        ArithOp::Add => (
            builder
                .build_float_add(a.xs, b.xs, &format!("vec_{name}_xs"))
                .unwrap(),
            builder
                .build_float_add(a.ys, b.ys, &format!("vec_{name}_ys"))
                .unwrap(),
        ),
        ArithOp::Sub => (
            builder
                .build_float_sub(a.xs, b.xs, &format!("vec_{name}_xs"))
                .unwrap(),
            builder
                .build_float_sub(a.ys, b.ys, &format!("vec_{name}_ys"))
                .unwrap(),
        ),
        ArithOp::Mul => (
            builder
                .build_float_mul(a.xs, b.xs, &format!("vec_{name}_xs"))
                .unwrap(),
            builder
                .build_float_mul(a.ys, b.ys, &format!("vec_{name}_ys"))
                .unwrap(),
        ),
        ArithOp::Div => (
            builder
                .build_float_div(a.xs, b.xs, &format!("vec_{name}_xs"))
                .unwrap(),
            builder
                .build_float_div(a.ys, b.ys, &format!("vec_{name}_ys"))
                .unwrap(),
        ),
    };
    JitStackValue { xs, ys }
}

/// Binary arithmetic on scalars (xs only).
pub(super) fn emit_scalar_binary<'ctx>(
    context: &'ctx Context,
    builder: &Builder<'ctx>,
    a: JitStackValue<'ctx>,
    b: JitStackValue<'ctx>,
    op: ArithOp,
    lanes: u32,
) -> JitStackValue<'ctx> {
    let name = op.name();
    let xs = match op {
        ArithOp::Add => builder
            .build_float_add(a.xs, b.xs, &format!("scalar_{name}_xs"))
            .unwrap(),
        ArithOp::Sub => builder
            .build_float_sub(a.xs, b.xs, &format!("scalar_{name}_xs"))
            .unwrap(),
        ArithOp::Mul => builder
            .build_float_mul(a.xs, b.xs, &format!("scalar_{name}_xs"))
            .unwrap(),
        ArithOp::Div => builder
            .build_float_div(a.xs, b.xs, &format!("scalar_{name}_xs"))
            .unwrap(),
    };
    let ys = zero_vector(context, builder, lanes);
    JitStackValue { xs, ys }
}

/// Scalar min/max operations.
pub(super) fn emit_scalar_minmax<'ctx>(
    context: &'ctx Context,
    module: &Module<'ctx>,
    builder: &Builder<'ctx>,
    a: JitStackValue<'ctx>,
    b: JitStackValue<'ctx>,
    lanes: u32,
    op: MinMaxOp,
) -> JitStackValue<'ctx> {
    let ys = zero_vector(context, builder, lanes);
    let (intrinsic_fn, name) = match op {
        MinMaxOp::Min { exclude_nan } => (
            get_vector_min_intrinsic(context, module, lanes, exclude_nan),
            "scalar_min_xs",
        ),
        MinMaxOp::Max { exclude_nan } => (
            get_vector_max_intrinsic(context, module, lanes, exclude_nan),
            "scalar_max_xs",
        ),
    };
    let result = builder
        .build_call(intrinsic_fn, &[a.xs.into(), b.xs.into()], name)
        .unwrap()
        .try_as_basic_value()
        .basic()
        .expect("minmax intrinsic should return a value")
        .into_vector_value();
    JitStackValue { xs: result, ys }
}

/// Scale a vector by a scalar (multiply or divide both components).
pub(super) fn emit_scale_vec<'ctx>(
    builder: &Builder<'ctx>,
    vec: JitStackValue<'ctx>,
    scalar: JitStackValue<'ctx>,
    op: ArithOp,
) -> JitStackValue<'ctx> {
    let name = op.name();
    let (xs, ys) = match op {
        ArithOp::Mul => (
            builder
                .build_float_mul(vec.xs, scalar.xs, &format!("scale_vec_{name}_xs"))
                .unwrap(),
            builder
                .build_float_mul(vec.ys, scalar.xs, &format!("scale_vec_{name}_ys"))
                .unwrap(),
        ),
        ArithOp::Div => (
            builder
                .build_float_div(vec.xs, scalar.xs, &format!("scale_vec_{name}_xs"))
                .unwrap(),
            builder
                .build_float_div(vec.ys, scalar.xs, &format!("scale_vec_{name}_ys"))
                .unwrap(),
        ),
        _ => unreachable!("emit_scale_vec only supports Mul and Div"),
    };
    JitStackValue { xs, ys }
}

// ============================================================================
// Geometric Operations
// ============================================================================

/// Emit magnitude: sqrt(x^2 + y^2)
pub(super) fn emit_magnitude<'ctx>(
    context: &'ctx Context,
    module: &Module<'ctx>,
    builder: &Builder<'ctx>,
    v: JitStackValue<'ctx>,
    lanes: u32,
) -> JitStackValue<'ctx> {
    // x^2 + y^2
    let x_sq = builder.build_float_mul(v.xs, v.xs, "x_sq").unwrap();
    let y_sq = builder.build_float_mul(v.ys, v.ys, "y_sq").unwrap();
    let sum = builder.build_float_add(x_sq, y_sq, "sum").unwrap();

    let sqrt_result = emit_vector_sqrt(context, module, builder, sum, lanes);

    let ys = zero_vector(context, builder, lanes);

    JitStackValue {
        xs: sqrt_result,
        ys,
    }
}

/// Emit displacement: to - from
pub(super) fn emit_displacement<'ctx>(
    builder: &Builder<'ctx>,
    from: JitStackValue<'ctx>,
    to: JitStackValue<'ctx>,
) -> JitStackValue<'ctx> {
    let xs = builder.build_float_sub(to.xs, from.xs, "disp_xs").unwrap();
    let ys = builder.build_float_sub(to.ys, from.ys, "disp_ys").unwrap();
    JitStackValue { xs, ys }
}

/// Emit angle2: atan2(y, x)
pub(super) fn emit_angle2<'ctx>(
    context: &'ctx Context,
    module: &Module<'ctx>,
    builder: &Builder<'ctx>,
    v: JitStackValue<'ctx>,
    lanes: u32,
) -> JitStackValue<'ctx> {
    let i32_type = context.i32_type();

    let mut results = Vec::with_capacity(lanes as usize);
    for i in 0..lanes {
        let idx = i32_type.const_int(i as u64, false);
        let x = builder
            .build_extract_element(v.xs, idx, &format!("x_{i}"))
            .unwrap()
            .into_float_value();
        let y = builder
            .build_extract_element(v.ys, idx, &format!("y_{i}"))
            .unwrap()
            .into_float_value();

        let angle = emit_atan2_call(context, module, builder, y, x, &format!("angle_{i}"));
        results.push(angle);
    }

    let xs = pack_f64_vec(context, builder, &results, lanes);
    let ys = zero_vector(context, builder, lanes);

    JitStackValue { xs, ys }
}

/// Emit angle_between: atan2(cross, dot), and 0.0 where an operand has zero
/// length.
///
/// A zero-length operand makes both `cross` and `dot` zero, but with signs
/// taken from the other operand's components, and `atan2` reads those signs:
/// `atan2(0.0, -0.0)` is pi. The lane is selected to 0.0 instead.
pub(super) fn emit_angle_between<'ctx>(
    context: &'ctx Context,
    module: &Module<'ctx>,
    builder: &Builder<'ctx>,
    a: JitStackValue<'ctx>,
    b: JitStackValue<'ctx>,
    lanes: u32,
) -> JitStackValue<'ctx> {
    let i32_type = context.i32_type();

    // cross = ax*by - ay*bx
    let axby = builder.build_float_mul(a.xs, b.ys, "axby").unwrap();
    let aybx = builder.build_float_mul(a.ys, b.xs, "aybx").unwrap();
    let cross = builder.build_float_sub(axby, aybx, "cross").unwrap();

    // dot = ax*bx + ay*by
    let dot = emit_dot(builder, &a, &b, "ab");

    let mut results = Vec::with_capacity(lanes as usize);
    for i in 0..lanes {
        let idx = i32_type.const_int(i as u64, false);
        let cross_val = builder
            .build_extract_element(cross, idx, &format!("cross_{i}"))
            .unwrap()
            .into_float_value();
        let dot_val = builder
            .build_extract_element(dot, idx, &format!("dot_{i}"))
            .unwrap()
            .into_float_value();

        let angle = emit_atan2_call(
            context,
            module,
            builder,
            cross_val,
            dot_val,
            &format!("angle_between_{i}"),
        );
        results.push(angle);
    }

    let angles = pack_f64_vec(context, builder, &results, lanes);
    let zeros = zero_vector(context, builder, lanes);
    let cross_is_zero = builder
        .build_float_compare(FloatPredicate::OEQ, cross, zeros, "cross_is_zero")
        .unwrap();
    let dot_is_zero = builder
        .build_float_compare(FloatPredicate::OEQ, dot, zeros, "dot_is_zero")
        .unwrap();
    let zero_length = builder
        .build_and(cross_is_zero, dot_is_zero, "zero_length")
        .unwrap();
    let xs = builder
        .build_select(zero_length, zeros, angles, "angle_between")
        .unwrap()
        .into_vector_value();
    let ys = zero_vector(context, builder, lanes);

    JitStackValue { xs, ys }
}

/// Call atan2 of the C library.
pub(super) fn emit_atan2_call<'ctx>(
    context: &'ctx Context,
    module: &Module<'ctx>,
    builder: &Builder<'ctx>,
    y: inkwell::values::FloatValue<'ctx>,
    x: inkwell::values::FloatValue<'ctx>,
    name: &str,
) -> inkwell::values::FloatValue<'ctx> {
    let f64_type = context.f64_type();
    let fn_type = f64_type.fn_type(&[f64_type.into(), f64_type.into()], false);

    let atan2_fn = if let Some(func) = module.get_function("atan2") {
        func
    } else {
        module.add_function("atan2", fn_type, Some(inkwell::module::Linkage::External))
    };

    builder
        .build_call(atan2_fn, &[y.into(), x.into()], name)
        .unwrap()
        .try_as_basic_value()
        .basic()
        .expect("atan2 should return a value")
        .into_float_value()
}

// ============================================================================
// Dot Product Helper
// ============================================================================

/// a.x * b.x + a.y * b.y
fn emit_dot<'ctx>(
    builder: &Builder<'ctx>,
    a: &JitStackValue<'ctx>,
    b: &JitStackValue<'ctx>,
    prefix: &str,
) -> VectorValue<'ctx> {
    let axbx = builder
        .build_float_mul(a.xs, b.xs, &format!("{prefix}_axbx"))
        .unwrap();
    let ayby = builder
        .build_float_mul(a.ys, b.ys, &format!("{prefix}_ayby"))
        .unwrap();
    builder
        .build_float_add(axbx, ayby, &format!("{prefix}_dot"))
        .unwrap()
}

// ============================================================================
// Projection Operations
// ============================================================================

/// Result of computing dot products for projection operations.
struct ProjectionDotProducts<'ctx> {
    /// dot(target, onto)
    dot_ab: VectorValue<'ctx>,
    /// dot(onto, onto) - squared length of onto
    onto_len_sq: VectorValue<'ctx>,
    /// dot(target, onto) / dot(onto, onto) - the projection scale.
    /// A zero-length `onto` divides 0 by 0 and yields NaN.
    scale: VectorValue<'ctx>,
}

/// Compute the dot products and the scale factor for projection.
fn emit_projection_dots<'ctx>(
    builder: &Builder<'ctx>,
    target: JitStackValue<'ctx>,
    onto: JitStackValue<'ctx>,
) -> ProjectionDotProducts<'ctx> {
    let dot_ab = emit_dot(builder, &target, &onto, "proj");

    let onto_len_sq = emit_dot(builder, &onto, &onto, "onto");

    let scale = builder
        .build_float_div(dot_ab, onto_len_sq, "scale")
        .unwrap();

    ProjectionDotProducts {
        dot_ab,
        onto_len_sq,
        scale,
    }
}

/// Emit project: (dot(target, onto) / dot(onto, onto)) * onto
///
/// A zero-length `onto` makes the scale 0/0, so both components are NaN.
pub(super) fn emit_project<'ctx>(
    builder: &Builder<'ctx>,
    target: JitStackValue<'ctx>,
    onto: JitStackValue<'ctx>,
) -> JitStackValue<'ctx> {
    let dots = emit_projection_dots(builder, target, onto);

    let xs = builder
        .build_float_mul(dots.scale, onto.xs, "proj_xs")
        .unwrap();
    let ys = builder
        .build_float_mul(dots.scale, onto.ys, "proj_ys")
        .unwrap();

    JitStackValue { xs, ys }
}

/// Emit scalar projection coefficient: t = dot(target, onto) / dot(onto, onto)
///
/// A zero-length `onto` divides 0 by 0, so the coefficient is NaN.
pub(super) fn emit_project_scalar<'ctx>(
    context: &'ctx Context,
    builder: &Builder<'ctx>,
    target: JitStackValue<'ctx>,
    onto: JitStackValue<'ctx>,
    lanes: u32,
) -> JitStackValue<'ctx> {
    let dots = emit_projection_dots(builder, target, onto);
    let ys = zero_vector(context, builder, lanes);

    JitStackValue { xs: dots.scale, ys }
}

/// Emit project_components: the components along and across `onto`.
///
/// - proj = dot(target, onto) / |onto|, the signed parallel component
/// - rej = cross(onto, target) / |onto|, the signed perpendicular component,
///   counter-clockwise positive around `onto`
///
/// Output: Vector where x=proj, y=rej. A zero-length `onto` divides 0 by 0,
/// so both components are NaN.
pub(super) fn emit_project_components<'ctx>(
    context: &'ctx Context,
    module: &Module<'ctx>,
    builder: &Builder<'ctx>,
    target: JitStackValue<'ctx>,
    onto: JitStackValue<'ctx>,
    lanes: u32,
) -> JitStackValue<'ctx> {
    let dots = emit_projection_dots(builder, target, onto);

    // cross = onto.x * target.y - onto.y * target.x
    // The reference `onto` is the first operand, as in emit_angle_between, so a
    // target counter-clockwise from `onto` gives a positive perpendicular component.
    let oxty = builder.build_float_mul(onto.xs, target.ys, "oxty").unwrap();
    let oytx = builder.build_float_mul(onto.ys, target.xs, "oytx").unwrap();
    let cross_ab = builder.build_float_sub(oxty, oytx, "cross_ab").unwrap();

    let mag = emit_vector_sqrt(context, module, builder, dots.onto_len_sq, lanes);

    let xs = builder
        .build_float_div(dots.dot_ab, mag, "proj_vec")
        .unwrap();
    let ys = builder.build_float_div(cross_ab, mag, "rej_vec").unwrap();

    JitStackValue { xs, ys }
}

/// Emit reject: target - project(target, onto)
///
/// A zero-length `onto` makes the projection NaN, and subtracting it leaves
/// NaN in both components.
pub(super) fn emit_reject<'ctx>(
    builder: &Builder<'ctx>,
    target: JitStackValue<'ctx>,
    onto: JitStackValue<'ctx>,
) -> JitStackValue<'ctx> {
    let projection = emit_project(builder, target, onto);
    emit_vec_binary(builder, target, projection, ArithOp::Sub)
}

/// Emit alignment: cosine similarity = dot(a, b) / sqrt(|a|^2 * |b|^2)
///
/// A single square root over the product of the two squared lengths replaces
/// one square root per operand. A zero-length operand divides 0 by 0, so the
/// cosine is NaN.
pub(super) fn emit_alignment<'ctx>(
    context: &'ctx Context,
    module: &Module<'ctx>,
    builder: &Builder<'ctx>,
    a: JitStackValue<'ctx>,
    b: JitStackValue<'ctx>,
    lanes: u32,
) -> JitStackValue<'ctx> {
    let dot_ab = emit_dot(builder, &a, &b, "align");

    let len_sq_a = emit_dot(builder, &a, &a, "align_a");
    let len_sq_b = emit_dot(builder, &b, &b, "align_b");

    let product_len_sq = builder
        .build_float_mul(len_sq_a, len_sq_b, "product_len_sq")
        .unwrap();
    let denom = emit_vector_sqrt(context, module, builder, product_len_sq, lanes);

    let xs = builder.build_float_div(dot_ab, denom, "alignment").unwrap();
    let ys = zero_vector(context, builder, lanes);

    JitStackValue { xs, ys }
}

/// Replace every non-finite lane of `component` with `value`.
///
/// `fabs(x) < inf` is false for both infinities and for NaN.
fn emit_replace_non_finite<'ctx>(
    context: &'ctx Context,
    module: &Module<'ctx>,
    builder: &Builder<'ctx>,
    component: VectorValue<'ctx>,
    value: f64,
    lanes: u32,
    name: &str,
) -> VectorValue<'ctx> {
    let f64_type = context.f64_type();
    let infinity = splat_to_vector(context, builder, f64_type.const_float(f64::INFINITY), lanes);
    let fill = splat_to_vector(context, builder, f64_type.const_float(value), lanes);

    let magnitude = emit_vector_fabs(context, module, builder, component, lanes);
    let is_finite = builder
        .build_float_compare(
            FloatPredicate::OLT,
            magnitude,
            infinity,
            &format!("{name}_is_finite"),
        )
        .unwrap();
    builder
        .build_select(is_finite, component, fill, name)
        .unwrap()
        .into_vector_value()
}

/// Emit fill_non_finite: replace NaN, +inf and -inf with a finite constant.
///
/// Each spatial component is tested on its own, so a value with one
/// non-finite component keeps the other.
pub(super) fn emit_fill_non_finite<'ctx>(
    context: &'ctx Context,
    module: &Module<'ctx>,
    builder: &Builder<'ctx>,
    v: JitStackValue<'ctx>,
    value: f64,
    lanes: u32,
) -> JitStackValue<'ctx> {
    JitStackValue {
        xs: emit_replace_non_finite(context, module, builder, v.xs, value, lanes, "fill_xs"),
        ys: emit_replace_non_finite(context, module, builder, v.ys, value, lanes, "fill_ys"),
    }
}

/// Emit wrap_angle: x - 2*pi * floor((x + pi) / (2*pi)), in [-pi, pi)
///
/// `frem` would keep the sign of a negative input.
pub(super) fn emit_wrap_angle<'ctx>(
    context: &'ctx Context,
    module: &Module<'ctx>,
    builder: &Builder<'ctx>,
    v: JitStackValue<'ctx>,
    lanes: u32,
) -> JitStackValue<'ctx> {
    let f64_type = context.f64_type();

    let pi_vec = splat_to_vector(
        context,
        builder,
        f64_type.const_float(std::f64::consts::PI),
        lanes,
    );
    let two_pi_vec = splat_to_vector(
        context,
        builder,
        f64_type.const_float(2.0 * std::f64::consts::PI),
        lanes,
    );

    let shifted = builder
        .build_float_add(v.xs, pi_vec, "wrap_shifted")
        .unwrap();
    let divided = builder
        .build_float_div(shifted, two_pi_vec, "wrap_divided")
        .unwrap();
    let floored = emit_vector_floor(context, module, builder, divided, lanes);
    let correction = builder
        .build_float_mul(two_pi_vec, floored, "wrap_correction")
        .unwrap();
    let result = builder
        .build_float_sub(v.xs, correction, "wrap_result")
        .unwrap();

    let ys = zero_vector(context, builder, lanes);
    JitStackValue { xs: result, ys }
}
