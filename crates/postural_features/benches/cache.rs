//! Benchmarks for caching feature.
//!
//! Two halves, measuring two different things.
//!
//! The `cache_reuse`, `cache_overhead` and `cache_scaling` groups compare a
//! hand-written `.cache()` against no cache at all, on the common reuse pattern
//! `speed + speed.min() + speed.mean() + speed.max()`.
//!
//! **Their no-cache arms are compiled with the elimination pass off, and must
//! stay that way.** `ExprBuilder::compile()` runs the pass, and the pass admits
//! a cache on two of these baselines all by itself — `4x_reuse_no_cache`'s
//! `speed` sits at `C = 10, R = 31, K = 13` and `no_cache/N`'s magnitude at
//! `C = 10, R = 21, K = 12`, all three admission conjuncts satisfied. Compiled
//! through the ordinary entry point they measure auto-cached against
//! hand-cached, which is not what their names say and not the baseline the
//! groups exist to provide.
//!
//! The `cse_compile_time` and `cse_throughput` groups measure the pass itself,
//! off against on. See the section comment above them.

use criterion::{
    BenchmarkGroup, BenchmarkId, Criterion, black_box, criterion_group, criterion_main,
    measurement::WallTime,
};
use ndarray::Array3;
use postural_features::builder::cached_scalar;
use postural_features::concatenate;
use postural_features::kernel::{CompileContext, compile};
use postural_features::prelude::*;
use std::time::Duration;

fn benchmark_group<'a>(c: &'a mut Criterion, name: &str) -> BenchmarkGroup<'a, WallTime> {
    let mut group = c.benchmark_group(name);
    group.warm_up_time(Duration::from_secs(3));
    group.measurement_time(Duration::from_secs(10));
    group.sample_size(200);
    group.noise_threshold(0.03);
    group
}

fn make_test_data(t_len: usize, n_points: usize) -> Array3<f64> {
    let mut data = Array3::<f64>::zeros((t_len, n_points, 2));
    for t in 0..t_len {
        for n in 0..n_points {
            data[[t, n, 0]] = (t + n) as f64;
            data[[t, n, 1]] = (t * 2 + n) as f64;
        }
    }
    data
}

/// Build the speed expression: displacement magnitude between adjacent frames.
fn build_speed(n_points: usize) -> ExprBuilder<Scalar, Unshifted, Temporal> {
    let coords = ExprBuilder::<Point>::new("pose", 33);
    let indices: Vec<usize> = (0..n_points).collect();
    let current = coords.select(&indices).unwrap();
    let previous = current.shift(&[-1], BroadcastMode::ElementWise).unwrap();
    previous
        .to(&current, false)
        .unwrap()
        .magnitude()
        .finalize_shift(FillMode::Edge)
}

fn cache_reuse_benchmarks(c: &mut Criterion) {
    let mut group = benchmark_group(c, "cache_reuse");

    let t_len = 10000;
    let data = make_test_data(t_len, 33);
    let inputs = InputData::new().add("pose", data.view()).unwrap();
    let n_feat = 10;

    // Non-cached: speed is recomputed 4 times. Compiled with the pass off, or
    // it is not recomputed at all — the pass admits `speed` here (see the
    // module doc), and this arm would measure an auto-cached kernel against a
    // hand-cached one.
    let speed = build_speed(n_feat);
    let no_cache_result = concatenate![
        &speed,
        &speed.reduce_min(true),
        &speed.reduce_mean(),
        &speed.reduce_max(true),
    ];
    let no_cache_kernel = compile_with_the_pass_off(&no_cache_result);

    group.bench_function("4x_reuse_no_cache", |b| {
        b.iter(|| no_cache_kernel.compute(black_box(&inputs), None).unwrap());
    });

    // Cached: speed is computed once, reused via cache
    let speed = build_speed(n_feat);
    let cache_result = concatenate![
        &speed.cache("speed"),
        &cached_scalar("speed", n_feat).reduce_min(true),
        &cached_scalar("speed", n_feat).reduce_mean(),
        &cached_scalar("speed", n_feat).reduce_max(true),
    ];
    let cache_kernel = cache_result.compile().unwrap();

    // Two ways of producing one answer, or the timings compare nothing.
    assert_arms_agree("4x_reuse", &no_cache_kernel, &cache_kernel, &inputs);

    group.bench_function("4x_reuse_with_cache", |b| {
        b.iter(|| cache_kernel.compute(black_box(&inputs), None).unwrap());
    });

    group.finish();
}

fn cache_overhead_benchmarks(c: &mut Criterion) {
    let mut group = benchmark_group(c, "cache_overhead");

    let t_len = 10000;
    let data = make_test_data(t_len, 33);
    let inputs = InputData::new().add("pose", data.view()).unwrap();
    let n_feat = 10;

    // Non-cached: compute speed once. The ordinary entry point is correct here,
    // and this is the one group where it is: with no reuse there is nothing for
    // the pass to admit, so the two arms differ only in the hand-written cache.
    // Verified rather than assumed — `choose` admits **nothing** on this graph,
    // while it admits one cache on each of the other two groups' baselines.
    let speed = build_speed(n_feat);
    let no_cache_kernel = speed.compile().unwrap();

    group.bench_function("1x_no_cache", |b| {
        b.iter(|| no_cache_kernel.compute(black_box(&inputs), None).unwrap());
    });

    // Cached but used only once: measures pure cache overhead
    let speed = build_speed(n_feat);
    let cache_kernel = speed.cache("speed").compile().unwrap();

    group.bench_function("1x_with_cache", |b| {
        b.iter(|| cache_kernel.compute(black_box(&inputs), None).unwrap());
    });

    group.finish();
}

fn cache_scaling_benchmarks(c: &mut Criterion) {
    let mut group = benchmark_group(c, "cache_scaling");

    let t_len = 10000;
    let data = make_test_data(t_len, 33);
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    // Vary cardinality: measure cache benefit at different scales
    for n_feat in [10, 25].iter() {
        let indices: Vec<usize> = (0..*n_feat).collect();

        // Non-cached, and compiled with the pass off for the same reason as
        // `cache_reuse`'s baseline: this shape is `wide_shared_graph`, which the
        // admission rule is pinned to admit
        // (`cse::admit::tests::still_admits_a_body_no_wider_than_the_section_that_holds_it`).
        let coords = ExprBuilder::<Point>::new("pose", 33);
        let p = coords.select(&indices).unwrap();
        let t = coords.select(&indices).unwrap();
        let distances = p.to(&t, false).unwrap().magnitude();
        let no_cache_result = concatenate![
            &distances,
            &distances.reduce_min(true),
            &distances.reduce_max(true),
        ];
        let no_cache_kernel = compile_with_the_pass_off(&no_cache_result);

        group.bench_with_input(
            BenchmarkId::new("no_cache", n_feat),
            &inputs,
            |b, inputs| {
                b.iter(|| no_cache_kernel.compute(black_box(inputs), None).unwrap());
            },
        );

        // Cached
        let coords = ExprBuilder::<Point>::new("pose", 33);
        let p = coords.select(&indices).unwrap();
        let t = coords.select(&indices).unwrap();
        let distances = p.to(&t, false).unwrap().magnitude();
        let cache_result = concatenate![
            &distances.cache("d"),
            &cached_scalar("d", *n_feat).reduce_min(true),
            &cached_scalar("d", *n_feat).reduce_max(true),
        ];
        let cache_kernel = cache_result.compile().unwrap();

        assert_arms_agree(
            &format!("scaling_{n_feat}"),
            &no_cache_kernel,
            &cache_kernel,
            &inputs,
        );

        group.bench_with_input(
            BenchmarkId::new("with_cache", n_feat),
            &inputs,
            |b, inputs| {
                b.iter(|| cache_kernel.compute(black_box(inputs), None).unwrap());
            },
        );
    }

    group.finish();
}

// ---------------------------------------------------------------------------
// Automatic common-subexpression elimination: pass off vs pass on.
//
// The pass itself is `pub(crate)`, and every compile entry point applies it, so
// two `ExprBuilder::compile()` arms would exercise the identical code path and
// report "no regression" with no failure signal. The off arm is therefore built
// from the public lowering API — `CompileContext::from_ast` plus `compile` plus
// `Kernel::new` — which is exactly what `ExprBuilder::compile` does minus the
// pass. It calls plain `compile`, so every expression benchmarked here must be
// free of user `.cache()` calls or it fails with `CacheNotFound`; that is why
// these shapes are built fresh rather than reusing this file's cached ones.
//
// Read the numbers as curve shape and order of magnitude only. Differences below
// a factor of 2 can come from other load on the computer.
// ---------------------------------------------------------------------------

/// Compile `expr` with the elimination pass **off**.
fn compile_with_the_pass_off(expr: &ExprBuilder<Scalar, Unshifted, Temporal>) -> Kernel {
    let ctx = CompileContext::from_ast(expr.node());
    let compiled = compile(expr.node(), &ctx).expect("compile");
    Kernel::new(
        compiled.op_node,
        compiled.cardinality,
        compiled.dimensionality,
        ctx.required_sources(),
        ctx.required_static_sources(),
    )
    .expect("kernel")
}

/// Compile `expr` with the elimination pass **on** — the ordinary entry point.
fn compile_with_the_pass_on(expr: &ExprBuilder<Scalar, Unshifted, Temporal>) -> Kernel {
    expr.compile().expect("compile")
}

/// Fail the run unless the two arms really are two code paths.
///
/// The failure mode this exists for is silent: if the off arm ever stopped
/// being pass-free, both arms would compile the identical graph and every
/// comparison below would report "no difference" while measuring nothing.
/// `Kernel::bytecode` exposes the **main** program only — the per-cache
/// bytecodes are consumed by the JIT and dropped — so an admitted cache shows
/// up here as a main program that shrank.
fn assert_the_arms_differ(name: &str, off: &Kernel, on: &Kernel) {
    let off_instructions = off.bytecode().instructions().len();
    let on_instructions = on.bytecode().instructions().len();
    assert!(
        on_instructions < off_instructions,
        "{name}: the pass admitted nothing, so both arms are the same code path \
         ({off_instructions} instructions off, {on_instructions} on)",
    );
}

/// Fail the run unless the pass left this shape alone.
///
/// The counterpart of [`assert_the_arms_differ`], for the shapes the admission
/// rule declines by design. Admitting nothing makes the pass return its input
/// `Arc`, so both arms compile the identical graph — and that is the result
/// under test here, not a broken harness. Equal main-program instruction counts
/// plus no resolved cache loads is as close as the public API gets to "the pass
/// admitted nothing": `Kernel::bytecode` exposes the main program only, so a
/// cache would show up as a main program that shrank and as a cache load that
/// resolved.
///
/// **This cannot detect an off arm that stopped being pass-free**, because an
/// off arm that silently ran the pass would produce the identical instruction
/// count too and pass this assertion. That protection rests entirely on the
/// shapes that use [`assert_the_arms_differ`]: the two admitted throughput
/// shapes and every depth of the compile-time group. Do not flip the last of
/// those to this function.
fn assert_the_pass_declined(name: &str, off: &Kernel, on: &Kernel) {
    let off_instructions = off.bytecode().instructions().len();
    let on_instructions = on.bytecode().instructions().len();
    assert_eq!(
        on_instructions, off_instructions,
        "{name}: the pass was expected to decline this shape",
    );
    assert!(
        on.bytecode().cache_load_resolved().is_empty(),
        "{name}: the pass was expected to decline this shape, but it minted a cache",
    );
}

/// Fail the run unless the two arms compute the same thing.
///
/// Comparing the throughput of two kernels only says something if they are two
/// ways of producing one answer. Elementwise with a tolerance rather than
/// `assert_eq!`, because a cache section evaluates its body in its own section
/// and need not reproduce the inlined arm bit for bit — and because a NaN,
/// which never compares equal, must fail here rather than pass by accident.
fn assert_arms_agree(name: &str, off: &Kernel, on: &Kernel, inputs: &InputData) {
    let left = off.compute(inputs, None).unwrap();
    let right = on.compute(inputs, None).unwrap();
    assert_eq!(left.shape(), right.shape(), "{name}: output shapes differ");
    assert!(
        left.iter()
            .zip(right.iter())
            .all(|(a, b)| (a - b).abs() < 1e-10),
        "{name}: the two arms must compute the same values to be comparable",
    );
}

/// One expression re-referenced twice per level, `depth` levels deep.
///
/// Output stays at 2 features whatever the depth; only the lowered cost grows,
/// doubling per level with the pass off. The shape the pass exists for.
fn build_nested_reuse(depth: usize) -> ExprBuilder<Scalar, Unshifted, Temporal> {
    let pose = ExprBuilder::<Point>::new("pose", 33);
    let a = pose
        .select(&[0])
        .unwrap()
        .to(&pose.select(&[1]).unwrap(), false)
        .unwrap()
        .magnitude();
    let b = pose
        .select(&[2])
        .unwrap()
        .to(&pose.select(&[3]).unwrap(), false)
        .unwrap()
        .magnitude();
    let mut v = concatenate([&a, &b]);
    for _ in 0..depth {
        v = concatenate([&v.select(&[0]).unwrap(), &v.select(&[1]).unwrap()]);
    }
    v
}

/// A wide body every consumer reads in full: the distances from the first
/// `n_points` points to point 0, alongside their minimum and maximum.
///
/// The benign reuse shape. The two reductions each replicate the body once per
/// output element with the pass off, so caching it is unambiguously cheaper.
fn build_wide_shared(n_points: usize) -> ExprBuilder<Scalar, Unshifted, Temporal> {
    let indices: Vec<usize> = (0..n_points).collect();
    let pose = ExprBuilder::<Point>::new("pose", 33)
        .select(&indices)
        .unwrap();
    let anchor = ExprBuilder::<Point>::new("pose", 33).select(&[0]).unwrap();
    let wide = pose.to(&anchor, true).unwrap().magnitude();
    concatenate([&wide, &wide.reduce_min(true), &wide.reduce_max(true)])
}

/// A `n_points * n_anchors`-feature body whose two consumers each keep a single
/// feature of it.
///
/// The adversarial reuse shape, and the one that tests the no-runtime-cost
/// claim rather than restating it. A cache section runs its batch loop over
/// **all** of its body's features every timestep
/// (`emit_batch_loop`), and inlining the body does not
/// narrow it either: there is no lane-level pruning anywhere, so the inlined
/// copies run over every feature of the *enclosing* section — here the root's
/// two. Caching this body therefore trades `2 * 2` lane-operations for
/// `n_points * n_anchors`, which is why the admission rule cannot price
/// instructions alone. The pass declines both sizes; the arms below are two
/// compilations of one program, and the comparison is the neutrality check.
fn build_narrowing_consumers(
    n_points: usize,
    n_anchors: usize,
) -> ExprBuilder<Scalar, Unshifted, Temporal> {
    let points: Vec<usize> = (0..n_points).collect();
    let anchors: Vec<usize> = (0..n_anchors).collect();
    let pose = ExprBuilder::<Point>::new("pose", 33)
        .select(&points)
        .unwrap();
    let anchor = ExprBuilder::<Point>::new("pose", 33)
        .select(&anchors)
        .unwrap();
    let wide = pose.to(&anchor, true).unwrap().magnitude();
    concatenate([&wide.select(&[0]).unwrap(), &wide.select(&[1]).unwrap()])
}

/// Compile wall time against nesting depth, pass off vs pass on.
///
/// The off arm's cost doubles per level and its JIT cost grows faster than
/// that, so the depth range stops where a single compile still finishes in
/// seconds: depth 8 alone costs minutes per iteration.
fn cse_compile_time_benchmarks(c: &mut Criterion) {
    let mut group = c.benchmark_group("cse_compile_time");
    group.warm_up_time(Duration::from_millis(500));
    group.measurement_time(Duration::from_secs(5));
    group.sample_size(10);

    for depth in [3usize, 4, 5, 6] {
        let expr = build_nested_reuse(depth);
        assert_the_arms_differ(
            &format!("nested_reuse_{depth}"),
            &compile_with_the_pass_off(&expr),
            &compile_with_the_pass_on(&expr),
        );

        group.bench_with_input(BenchmarkId::new("pass_off", depth), &expr, |b, expr| {
            b.iter(|| compile_with_the_pass_off(black_box(expr)));
        });
        group.bench_with_input(BenchmarkId::new("pass_on", depth), &expr, |b, expr| {
            b.iter(|| compile_with_the_pass_on(black_box(expr)));
        });
    }

    group.finish();
}

/// Execution throughput, pass off vs pass on, on four reuse shapes.
///
/// Compilation happens once per arm, outside the timed loop: what is measured
/// here is `compute`, so a compile-time win cannot be mistaken for a runtime
/// one.
fn cse_throughput_benchmarks(c: &mut Criterion) {
    let mut group = c.benchmark_group("cse_throughput");
    group.warm_up_time(Duration::from_secs(1));
    group.measurement_time(Duration::from_secs(5));
    group.sample_size(50);

    let t_len = 10000;
    let data = make_test_data(t_len, 33);
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    // The flag is which side of the admission rule each shape falls on: the
    // first two are the reuse the pass exists for, the two narrowing shapes are
    // the ones its cardinality guard declines. A declined shape compiles to one
    // program twice.
    let shapes: [(&str, ExprBuilder<Scalar, Unshifted, Temporal>, bool); 4] = [
        ("nested_reuse_6", build_nested_reuse(6), true),
        ("wide_shared_33", build_wide_shared(33), true),
        ("narrowing_33", build_narrowing_consumers(33, 1), false),
        ("narrowing_1089", build_narrowing_consumers(33, 33), false),
    ];

    for (name, expr, admitted) in shapes.iter() {
        let off = compile_with_the_pass_off(expr);
        let on = compile_with_the_pass_on(expr);
        if *admitted {
            assert_the_arms_differ(name, &off, &on);
        } else {
            assert_the_pass_declined(name, &off, &on);
        }
        assert_arms_agree(name, &off, &on, &inputs);

        group.bench_with_input(BenchmarkId::new("pass_off", name), &inputs, |b, inputs| {
            b.iter(|| off.compute(black_box(inputs), None).unwrap());
        });
        group.bench_with_input(BenchmarkId::new("pass_on", name), &inputs, |b, inputs| {
            b.iter(|| on.compute(black_box(inputs), None).unwrap());
        });
    }

    group.finish();
}

criterion_group!(
    cache_benches,
    cache_reuse_benchmarks,
    cache_overhead_benchmarks,
    cache_scaling_benchmarks,
    cse_compile_time_benchmarks,
    cse_throughput_benchmarks
);
criterion_main!(cache_benches);
