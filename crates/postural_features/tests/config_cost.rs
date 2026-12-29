//! `ConfigInfo` reports what a graph will cost to compile.
//!
//! Before lowering, compilation substitutes one shared cache at every
//! reference site of a heavily-reused sub-expression, so it is emitted once
//! instead of once per reference. These counts describe that optimized graph —
//! the one the JIT is actually handed — so a config can be priced before the
//! JIT is paid for, and reuse shows up as cache reads rather than as an
//! expansion a config author would otherwise discover as a long wait.

use postural_features::config::validate_config_str;

/// A config whose every sub-expression is used once.
fn linear_config() -> String {
    "from vassi.postural_features.expressions.temporal import Point\n\
     from vassi.postural_features import concatenate\n\
     pose = Point(\"pose\", 4)\n\
     a = pose.select([0]).to(pose.select([1]), cross=False).magnitude()\n\
     b = pose.select([2]).to(pose.select([3]), cross=False).magnitude()\n\
     concatenate([a, b]).compile()\n"
        .to_string()
}

/// A config that re-references one expression twice per level, `depth` levels
/// deep. Output stays at 2 features throughout; lowered without memoization
/// its cost doubles at every level, which is what the elimination pass exists
/// to collapse.
fn shared_config(depth: usize) -> String {
    let mut src = String::from(
        "from vassi.postural_features.expressions.temporal import Point\n\
         from vassi.postural_features import concatenate\n\
         pose = Point(\"pose\", 4)\n\
         v0 = concatenate([pose.select([0]).to(pose.select([1]), cross=False).magnitude(), \
         pose.select([2]).to(pose.select([3]), cross=False).magnitude()])\n",
    );
    for level in 0..depth {
        src.push_str(&format!(
            "v{} = concatenate([v{level}.select([0]), v{level}.select([1])])\n",
            level + 1
        ));
    }
    src.push_str(&format!("v{depth}.compile()\n"));
    src
}

#[test]
fn reports_the_compiled_cost_of_a_linear_config() {
    let info = validate_config_str(&linear_config(), "<test>").expect("validate");

    assert_eq!(info.num_features, 2);
    // Two loads per feature, one per selected keypoint.
    assert_eq!(info.num_loads, 4);
    assert_eq!(info.num_instructions, 9);
    // One concatenate, no caches.
    assert_eq!(info.num_selects, 1);
    assert_eq!(info.num_cache_loads, 0);
}

/// A static config reads its sources through a separate slot table, which the
/// reported load count has to include or it reads as zero however large the
/// graph gets.
#[test]
fn counts_the_source_reads_of_a_static_config() {
    let src = "from vassi.postural_features.expressions.static import StaticPoint\n\
               from vassi.postural_features.common import distance\n\
               pts = StaticPoint(\"pts\", 3)\n\
               distance(pts.select([0]), pts.select([1]), cross=False).compile()\n";

    let info = validate_config_str(src, "<test>").expect("validate");

    assert!(info.is_static);
    assert!(
        info.num_loads > 0,
        "a static config reads two points, so its load count must not be zero",
    );
}

/// Caching a reused sub-expression collapses the cost, and the author no
/// longer has to ask for it: the same config written without a single
/// `cache()` call must reach the cost that hand-caching reaches.
#[test]
fn caching_a_reused_expression_collapses_the_reported_cost() {
    // No `cache()` anywhere — every level just re-references the level below.
    let automatic = validate_config_str(&shared_config(8), "<test>").expect("validate");

    let cached_src = "from vassi.postural_features.expressions.temporal import Point, cached_scalar\n\
                      from vassi.postural_features import concatenate\n\
                      pose = Point(\"pose\", 4)\n\
                      base = concatenate([\
                      pose.select([0]).to(pose.select([1]), cross=False).magnitude(), \
                      pose.select([2]).to(pose.select([3]), cross=False).magnitude()])\n\
                      shared = base.cache(\"shared\")\n\
                      concatenate([shared.select([0]), \
                      cached_scalar(\"shared\", 2).select([1])]).compile()\n";
    let hand_cached = validate_config_str(cached_src, "<test>").expect("validate cached");

    assert_eq!(automatic.num_features, hand_cached.num_features);
    assert!(
        hand_cached.num_cache_loads > 0,
        "the hand-cached config should report cache reads, got {}",
        hand_cached.num_cache_loads,
    );
    assert!(
        automatic.num_cache_loads > 0,
        "the config that asks for no cache at all should be cached anyway, \
         got {} cache reads",
        automatic.num_cache_loads,
    );
    // The source reads are the sharpest measure: unmemoized, eight levels of
    // reuse read the pose 1024 times for two features. Automatic caching must
    // bring that back to exactly what hand-caching achieves, not merely near
    // it — a shared sub-expression lowered once reads its sources once.
    assert_eq!(
        automatic.num_loads, hand_cached.num_loads,
        "automatic caching must collapse the source reads to the hand-cached \
         figure: {} vs {}",
        automatic.num_loads, hand_cached.num_loads,
    );
    // Instructions stay within an order of magnitude rather than matching:
    // hand-caching names one cache for the whole graph, while the pass admits
    // one per level it finds worth caching, so the two need not agree exactly.
    assert!(
        automatic.num_instructions < hand_cached.num_instructions * 10,
        "automatic caching should reach a cost comparable to hand-caching: \
         {} vs {}",
        automatic.num_instructions,
        hand_cached.num_instructions,
    );
}

/// At 8 levels this graph produces the same 2 features as at 2 levels. Without
/// caches it lowers to 2559 instructions against 39. The pass collapses that, so
/// the two depths report costs of the same order.
#[test]
fn reports_a_bounded_cost_while_output_width_stays_fixed() {
    let shallow = validate_config_str(&shared_config(2), "<test>").expect("validate");
    let deep = validate_config_str(&shared_config(8), "<test>").expect("validate");

    assert_eq!(shallow.num_features, 2);
    assert_eq!(deep.num_features, 2);

    assert!(
        deep.num_instructions < shallow.num_instructions * 10,
        "a graph reusing one expression 8 levels deep should report a cost of \
         the same order as the same output at 2 levels: {} vs {}",
        deep.num_instructions,
        shallow.num_instructions,
    );
    // Reuse does not multiply the source reads, and six further levels of it add
    // none. Without caches it is 1024 loads against the shallow graph's 16.
    assert_eq!(
        deep.num_loads, shallow.num_loads,
        "six further levels of reuse must add no source reads: {} vs {}",
        deep.num_loads, shallow.num_loads,
    );
}

/// Pricing must not build the per-feature resolution tables, whose size is the
/// product of the slot counts and the feature count. Nothing observable
/// distinguishes that from the outside, so assert the shape of the reported
/// cost instead: it tracks the graph, not the output — and the graph it tracks
/// is the optimized one, whose reuse is caches rather than expansion.
#[test]
fn reported_cost_tracks_the_graph_rather_than_the_output() {
    let shallow = validate_config_str(&shared_config(2), "<test>").expect("validate");
    let info = validate_config_str(&shared_config(9), "<test>").expect("validate");

    assert_eq!(info.num_features, 2);
    assert!(
        info.num_cache_loads > 0,
        "nine levels of reuse must be lowered as cache reads, got {}",
        info.num_cache_loads,
    );
    // Still the graph's cost rather than the output's — nine levels cost more
    // than the two features they produce...
    assert!(
        info.num_instructions > info.num_features,
        "the cost tracks the graph, not the output: {} instructions",
        info.num_instructions,
    );
    // ...but the graph priced is the optimized one, so it does not double per
    // level. Measured against the shallow graph rather than a fixed ceiling, so
    // the bound is scale-free: a `FLOOR` recalibration that declined one level
    // would move both sides, where a constant would absorb it silently.
    // Without caches it is 5119 instructions against the shallow graph's 39.
    assert!(
        info.num_instructions < shallow.num_instructions * 10,
        "nine levels of reuse must stay within an order of magnitude of two: \
         {} vs {}",
        info.num_instructions,
        shallow.num_instructions,
    );
}
