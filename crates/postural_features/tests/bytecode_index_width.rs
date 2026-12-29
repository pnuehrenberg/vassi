//! Tests for the width of the bytecode index operands.
//!
//! The `Instruction` index operands bound how many distinct sources and
//! instruction slots (loads, shift values, selects, cache loads) one compiled
//! kernel can hold. A graph that exceeds a slot table must not crash the
//! process, and the ceiling must be high enough that ordinary configs cannot
//! reach it.
//!
//! One index space is deliberately left to unit tests rather than covered
//! here: exceeding 255 cache *buffers* needs 256 separate `.cache()` nodes,
//! each its own JIT-compiled sub-kernel, which is expensive for a path that
//! shares its narrowing with the tables below and has no distinct logic left.

use postural_features::builder::{ExprBuilder, cached_scalar};
use postural_features::config::{ConfigKernel, load_config_str};
use postural_features::prelude::*;

/// Build a config that concatenates `n` separately-defined features, each
/// reading two distinct keypoints.
///
/// Every `select` names a distinct index, so no two reads collapse: the graph
/// consumes `2 * n` load slots.
fn flat_concatenation_config(n: usize) -> String {
    let mut src = String::from(
        "from vassi.postural_features.expressions.temporal import Point\n\
         from vassi.postural_features import concatenate\n",
    );
    src.push_str(&format!("pose = Point(\"pose\", {})\n", 2 * n));
    for i in 0..n {
        src.push_str(&format!(
            "f{i} = pose.select([{}]).to(pose.select([{}]), cross=False).magnitude()\n",
            2 * i,
            2 * i + 1,
        ));
    }
    let names: Vec<String> = (0..n).map(|i| format!("f{i}")).collect();
    src.push_str(&format!("concatenate([{}]).compile()\n", names.join(", ")));
    src
}

#[test]
fn compiles_more_than_255_distinct_load_slots() {
    // 150 features x 2 reads = 300 load slots, more than a byte can index.
    let src = flat_concatenation_config(150);

    let kernel = load_config_str(&src, "<test>")
        .expect("a 300-load flat concatenation should compile, not exceed a slot table");

    match &kernel {
        ConfigKernel::Temporal(k) => {
            assert_eq!(k.num_features(), 150);
            // Pin the slot count itself: a pass that collapses the reads would
            // otherwise leave the test passing with fewer slots.
            assert!(
                k.bytecode().load_resolved().len() > 255,
                "expected over 255 load slots, got {}",
                k.bytecode().load_resolved().len(),
            );
        }
        ConfigKernel::Static(_) => panic!("expected Temporal kernel"),
    }
}

/// The slot tables are independent budgets that trade off against each other:
/// re-expressing a graph from "read the source directly" to "cache once, then
/// select" moves the cost off the load table, which this graph barely touches
/// (two reads feed the cache), and onto the cache-load table, with the wide
/// concatenation charging the concat-select table on top. Both of those pass
/// 255 here, so neither ceiling can come back on its own.
#[test]
fn compiles_a_graph_exceeding_the_cache_load_and_concat_select_tables() {
    let n = 300;

    let pts = ExprBuilder::<Point>::new("pose", n);
    let target = ExprBuilder::<Point>::new("pose", n)
        .select(&[0])
        .expect("select target");
    let cache_def = pts.to(&target, true).expect("to").magnitude().cache("m");

    // One cache-load slot per select, more than a byte can index.
    let reads: Vec<_> = (0..n)
        .map(|i| {
            cached_scalar("m", n)
                .select(&[i])
                .expect("select from cache")
        })
        .collect();

    let mut items = vec![&cache_def];
    items.extend(reads.iter());

    let kernel = concatenate(items)
        .compile()
        .expect("300 cache-load slots should compile, not exceed a slot table");

    // n from the cache definition, n from the cache reads.
    assert_eq!(kernel.num_features(), 2 * n);

    let bytecode = kernel.bytecode();
    assert!(
        bytecode.cache_load_resolved().len() > 255,
        "expected over 255 cache-load slots, got {}",
        bytecode.cache_load_resolved().len(),
    );
    assert!(
        bytecode.concat_select_resolved().len() > 255,
        "expected over 255 concat-select slots, got {}",
        bytecode.concat_select_resolved().len(),
    );
}

/// Build `n` one-source features, each measuring its own source against the
/// first. Every source name is distinct, so the graph needs `n` source slots.
fn distinct_source_features(n: usize) -> Vec<ExprBuilder<Scalar>> {
    let anchor = ExprBuilder::<Point>::new("s0", 1);
    (0..n)
        .map(|i| {
            ExprBuilder::<Point>::new(&format!("s{i}"), 1)
                .to(&anchor, false)
                .expect("to")
                .magnitude()
        })
        .collect()
}

/// Distinct source names are numbered in two different places, and only one of
/// them runs per compile. Without a cache, `CompileCtx` numbers them itself as
/// it walks the graph.
#[test]
fn compiles_more_than_255_distinct_source_names() {
    let n = 260;

    let kernel = concatenate(distinct_source_features(n).iter())
        .compile()
        .expect("260 distinct sources should compile, not exceed a slot table");

    assert!(
        kernel.bytecode().source_names().len() > 255,
        "expected over 255 source-table slots, got {}",
        kernel.bytecode().source_names().len(),
    );
}

/// With a cache in the graph the executor numbers the sources up front instead,
/// into a map shared by every cache sub-kernel, and hands `CompileCtx` the
/// finished map — so the counter above never runs.
#[test]
fn compiles_more_than_255_distinct_source_names_with_a_cache() {
    let n = 260;

    let features = distinct_source_features(n);
    let cache_def = features[0].cache("m");
    let cache_read = cached_scalar("m", 1);

    let mut items = vec![&cache_def, &cache_read];
    items.extend(features[1..].iter());

    let kernel = concatenate(items)
        .compile()
        .expect("260 distinct sources should compile, not exceed a slot table");

    assert!(
        kernel.required_sources().len() > 255,
        "expected over 255 distinct sources, got {}",
        kernel.required_sources().len(),
    );
}
