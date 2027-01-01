//! The pass must not change what a graph computes, or the names of its features.
//!
//! Each graph is compiled with and without the pass, and the two kernels are
//! compared.
//!
//! A compile entry point that does not call the pass computes the same values.
//! Further tests read the instruction counts of the kernels that the entry points
//! return.

use std::sync::Arc;

use ndarray::s;

use super::{eliminate_common_subexpressions, testing};
use crate::builder::{ExprBuilder, cached_scalar, concatenate, has_cache_nodes};
use crate::config::{ConfigKernel, load_config_str};
use crate::input::InputData;
use crate::kernel::slots::slot_counts_of;
use crate::kernel::{CompileContext, Kernel, StaticKernel, compile, compile_with_caches};
use crate::logical::LogicalNode;
use crate::primitives::{BroadcastMode, FillMode};
use crate::types::Point;

/// Nesting depth of the graphs that are compiled to native code. Without the pass
/// the instructions double per level: 639 at this depth.
const JIT_DEPTH: usize = 6;

/// Nesting depth of the graphs whose instructions are only counted: 2559 without
/// the pass.
const PRICED_DEPTH: usize = 8;

/// `build_kernel` for a temporal kernel, without the pass.
pub(crate) fn compile_without_pass(graph: &Arc<LogicalNode>) -> Kernel {
    let ctx = CompileContext::from_ast(graph);
    let ast = Arc::clone(graph);
    if has_cache_nodes(graph) {
        let compiled = compile_with_caches(graph, &ctx).expect("compile with caches");
        Kernel::with_caches_and_ast(
            compiled,
            ctx.required_sources(),
            ctx.required_static_sources(),
            ast,
        )
        .expect("kernel with caches")
    } else {
        let compiled = compile(graph, &ctx).expect("compile");
        Kernel::new_with_ast(
            compiled.op_node,
            compiled.cardinality,
            compiled.dimensionality,
            ctx.required_sources(),
            ctx.required_static_sources(),
            ast,
        )
        .expect("kernel")
    }
}

/// `build_kernel` for a static kernel, without the pass.
fn compile_static_without_pass(graph: &Arc<LogicalNode>) -> StaticKernel {
    let ctx = CompileContext::from_ast(graph);
    let ast = Arc::clone(graph);
    if has_cache_nodes(graph) {
        let compiled = compile_with_caches(graph, &ctx).expect("compile with caches");
        StaticKernel::with_caches_and_ast(compiled, ctx.required_static_sources(), ast)
            .expect("static kernel with caches")
    } else {
        let compiled = compile(graph, &ctx).expect("compile");
        StaticKernel::new_with_ast(
            compiled.op_node,
            compiled.cardinality,
            compiled.dimensionality,
            ctx.required_static_sources(),
            ast,
        )
        .expect("static kernel")
    }
}

/// Run the pass and check that it rewrote `graph`. A graph the pass declines
/// would be compared with itself.
pub(crate) fn assert_rewritten(label: &str, graph: &Arc<LogicalNode>) -> Arc<LogicalNode> {
    let rewritten = eliminate_common_subexpressions(graph);
    let before = testing::collect_cache_arcs(graph).len();
    let after = testing::collect_cache_arcs(&rewritten).len();

    assert!(
        !Arc::ptr_eq(&rewritten, graph),
        "{label}: the pass returned its input, so both arms would compile one graph",
    );
    assert!(
        after > before,
        "{label}: expected the pass to add caches, got {before} -> {after}",
    );
    rewritten
}

/// Both kernels give the same values and the same names.
fn assert_equivalent(label: &str, graph: &Arc<LogicalNode>) {
    let data = testing::test_data(8, 4);
    let inputs = InputData::new().add("pose", data.view()).expect("add");

    let off = compile_without_pass(graph);
    let on = compile_without_pass(&assert_rewritten(label, graph));

    let off_out = off.compute(&inputs, None).expect("compute off");
    let on_out = on.compute(&inputs, None).expect("compute on");

    assert!(
        testing::kernel_outputs_equal(&off_out, &on_out),
        "{label}: values differ, including the t = 0 boundary",
    );
    assert_eq!(
        off.names(None, 4, 4).expect("names off"),
        on.names(None, 4, 4).expect("names on"),
        "{label}: derived feature names differ",
    );
}

/// The pass returns the `Arc` it was given, and the graph computes finite values.
///
/// The second check has an effect for a graph with a shift alone: its boundary
/// rows are NaN without the fill.
fn assert_declined(label: &str, graph: &Arc<LogicalNode>) {
    let rewritten = eliminate_common_subexpressions(graph);
    assert!(
        Arc::ptr_eq(&rewritten, graph),
        "{label}: the pass was expected to admit nothing here",
    );

    let data = testing::test_data(8, 4);
    let inputs = InputData::new().add("pose", data.view()).expect("add");
    let out = compile_without_pass(&rewritten)
        .compute(&inputs, None)
        .expect("compute");
    assert!(
        out.iter().all(|v| v.is_finite()),
        "{label}: a declined graph must still compute finite values",
    );
}

/// The name of the one `Cache` node in the graph.
fn sole_cache_name(graph: &Arc<LogicalNode>) -> String {
    let caches = testing::collect_cache_arcs(graph);
    assert_eq!(caches.len(), 1, "expected exactly one cache definition");
    match caches[0].as_ref() {
        LogicalNode::Cache { name, .. } => name.clone(),
        other => panic!("expected a Cache node, got {other:?}"),
    }
}

#[test]
fn the_pass_preserves_values_and_names() {
    let (diamond, _) = testing::diamond_graph();
    assert_equivalent("nested reuse", &testing::nested_reuse_graph(JIT_DEPTH));
    assert_equivalent("diamond", &diamond);
    assert_equivalent("wide reduction", &testing::wide_reduction_graph());
    assert_equivalent("divide_dt", &testing::divide_dt_graph());
    assert_equivalent("one node under two fills", &testing::two_fill_graph());
    assert_equivalent(
        "a user cache alongside an admitted one",
        &testing::user_cache_composition_graph(),
    );
}

/// `linear_graph` has no cache, and `filled_cache_graph` has one written by hand
/// below a fill.
#[test]
fn the_pass_leaves_a_graph_without_admissible_reuse_untouched() {
    assert_declined("linear, no admissible reuse", &testing::linear_graph());
    assert_declined(
        "fill over a hand-written cache",
        &testing::filled_cache_graph(),
    );
}

#[test]
fn the_pass_reduces_the_instruction_count_on_nested_reuse() {
    let original = testing::nested_reuse_graph(PRICED_DEPTH);
    let rewritten = eliminate_common_subexpressions(&original);

    let before = testing::instructions_for(&original);
    let after = testing::instructions_for(&rewritten);

    // Fixed by the graph and by `compile()`.
    assert_eq!(
        before, 2559,
        "nested reuse at this depth must still expand exponentially",
    );
    // The exact count, 33, depends on `FLOOR`.
    assert!(
        after * 10 < before,
        "expected a collapse, got {before} -> {after}",
    );
}

#[test]
fn the_pass_preserves_values_and_names_on_a_static_kernel() {
    let graph = testing::static_graph();
    let data = testing::static_test_data(4);
    let inputs = InputData::new()
        .add_static("pts", data.view())
        .expect("add");

    let off = compile_static_without_pass(&graph);
    let on = compile_static_without_pass(&assert_rewritten("static", &graph));

    assert!(
        testing::static_outputs_equal(
            &off.compute(&inputs).expect("compute off"),
            &on.compute(&inputs).expect("compute on"),
        ),
        "static: values differ",
    );
    assert_eq!(
        off.names(None, 4, 4).expect("names off"),
        on.names(None, 4, 4).expect("names on"),
        "static: derived feature names differ",
    );
}

#[test]
fn the_pass_reduces_the_instruction_count_on_a_static_graph() {
    let original = testing::static_graph();
    let rewritten = eliminate_common_subexpressions(&original);

    let before = testing::instructions_for(&original);
    let after = testing::instructions_for(&rewritten);

    // The pass saves one lowering of a body of 4 instructions: 9 to 7.
    assert_eq!(before, 9, "the static fixture must still lower twice");
    assert!(
        after < before,
        "expected a collapse, got {before} -> {after}",
    );
}

/// A graph the pass declines costs what it costs without the pass, and stays
/// without caches. `tests/config_cost.rs` finds the same 9 instructions for the
/// config form of this graph.
#[test]
fn a_graph_with_no_admissible_reuse_costs_what_it_always_cost() {
    let rewritten = eliminate_common_subexpressions(&testing::linear_graph());

    assert!(
        !has_cache_nodes(&rewritten),
        "a declined graph must stay on the uncached path",
    );
    let counts = slot_counts_of(&rewritten, &CompileContext::from_ast(&rewritten)).expect("price");
    assert_eq!(counts.instructions, 9, "the cost must not move");
    assert_eq!(counts.cache_loads, 0, "no caches means no cache loads");
}

/// Deep reuse below a wide concatenation compiles and runs.
///
/// Each of the 13 caches adds a level to the recursive walks of `compile()`.
#[test]
fn deep_and_wide_reuse_compiles_with_the_pass_on() {
    let graph = testing::deep_and_wide_graph(12, 32);
    let rewritten = eliminate_common_subexpressions(&graph);
    assert!(
        !testing::collect_cache_arcs(&rewritten).is_empty(),
        "the shape under test must actually admit caches",
    );

    let data = testing::test_data(8, 4);
    let inputs = InputData::new().add("pose", data.view()).expect("add");
    let out = compile_without_pass(&rewritten)
        .compute(&inputs, None)
        .expect("compute");

    assert_eq!(out.shape()[1], 64, "2 features per copy, 32 copies");
    assert!(out.iter().all(|v| v.is_finite()), "no leaked NaN");
}

/// A bare read of a cache returns the unshifted values of its definition,
/// whatever shift and fill another reader applies.
#[test]
fn a_bare_cache_read_returns_the_unshifted_values_of_its_definition() {
    let data = testing::test_data(8, 4);
    let inputs = InputData::new().add("pose", data.view()).expect("add");

    let pose = ExprBuilder::<Point>::new("pose", 4);
    let anchor = ExprBuilder::<Point>::new("pose", 4)
        .select(&[0])
        .expect("select");
    let base = pose.to(&anchor, true).expect("to").magnitude();

    let filled = base
        .cache("c")
        .shift(&[-1], BroadcastMode::ElementWise)
        .expect("shift")
        .finalize_shift(FillMode::Edge);
    let bare = cached_scalar(&sole_cache_name(&filled.n()), 4);
    let out = concatenate([&filled, &bare])
        .compile()
        .expect("compile")
        .compute(&inputs, None)
        .expect("compute");
    let filled = out.slice(s![.., ..4, ..]);
    let bare = out.slice(s![.., 4.., ..]);

    let expected = base
        .compile()
        .expect("compile uncached")
        .compute(&inputs, None)
        .expect("compute uncached");

    // Exact: both sides have the same arithmetic.
    assert_eq!(bare, expected);
    // The fill agrees with the unshifted value at the first timestamp only.
    assert_ne!(filled, expected);
}

/// `ExprBuilder::<_, _, Temporal>::compile` runs the pass.
///
/// The Python helper calls the same `build_kernel::<Kernel>`, and nothing a
/// Python kernel exposes tells whether the pass ran.
///
/// `Kernel::bytecode()` contains the main program alone. The pass moves the
/// expansion out of it into the caches.
#[test]
fn the_temporal_builder_entry_point_runs_the_pass() {
    let through_entry_point = testing::nested_reuse_builder(JIT_DEPTH)
        .compile()
        .expect("compile");
    let expanded = testing::instructions_for(&testing::nested_reuse_graph(JIT_DEPTH));

    assert!(
        !through_entry_point
            .bytecode()
            .cache_load_resolved()
            .is_empty(),
        "the entry point must lower a cached graph",
    );
    let main = through_entry_point.bytecode().instructions().len();
    assert!(
        main < expanded,
        "the main program is still the full expansion: {main} vs {expanded}",
    );
}

/// `ExprBuilder::<_, _, Static>::compile` runs the pass, through the
/// `BuildableKernel` impl of `StaticKernel`.
#[test]
fn the_static_builder_entry_point_runs_the_pass() {
    let builder = testing::static_nested_reuse_builder(JIT_DEPTH);
    let through_entry_point = builder.compile().expect("compile");
    let expanded = testing::instructions_for(&builder.n());

    assert!(
        !through_entry_point
            .bytecode()
            .cache_load_resolved()
            .is_empty(),
        "the static entry point must lower a cached graph",
    );
    let main = through_entry_point.bytecode().instructions().len();
    assert!(
        main < expanded,
        "the main program is still the full expansion: {main} vs {expanded}",
    );
}

/// `ConfigInterpreter::do_compile` runs the pass. The other path of a config,
/// `count_slots`, is tested in `cse::tests`.
#[test]
fn the_config_compile_entry_point_runs_the_pass() {
    let src = testing::nested_reuse_config(JIT_DEPTH);
    let ConfigKernel::Temporal(through_entry_point) =
        load_config_str(&src, "<test>").expect("load")
    else {
        panic!("nested_reuse_config compiles to a temporal kernel");
    };
    let expanded = testing::instructions_for(&testing::nested_reuse_graph(JIT_DEPTH));

    assert!(
        !through_entry_point
            .bytecode()
            .cache_load_resolved()
            .is_empty(),
        "the config compile path must lower a cached graph",
    );
    let main = through_entry_point.bytecode().instructions().len();
    assert!(
        main < expanded,
        "the main program is still the full expansion: {main} vs {expanded}",
    );
}
