//! A cache that is read below `finalize_shift("edge")`.
//!
//! An edge fill computes its subtree at another row, and a cache buffer contains
//! the row being computed. The fill lowers the expression of the cache in place.

mod common;

use common::temporal_kernel;
use ndarray::{Array2, Array3};
use postural_features::config::{load_config_str, validate_config_str};
use postural_features::input::InputData;

/// A body that the elimination pass rewrites: `sum()` reads each distance once per
/// feature.
const SUMMED_DISTANCE: &str = "x.to(y, cross=False).magnitude().sum()";

/// The definitions of caches in the configs of this file.
const CACHE_CALLS: [&str; 2] = [".cache(\"c\")", ".cache(\"other\")"];

/// A config over two temporal sources and a static one.
fn config(body: &str) -> String {
    format!(
        "from vassi.postural_features import concatenate\n\
         from vassi.postural_features.expressions.temporal import Point, cached_scalar, cached_vector\n\
         from vassi.postural_features.expressions.static import StaticPoint\n\
         x = Point(\"x\", 2)\n\
         y = Point(\"y\", 2)\n\
         landmarks = StaticPoint(\"landmarks\", 3)\n\
         {body}\n"
    )
}

/// The bits of every output value over `t_len` timestamps.
fn output_bits(source: &str, t_len: usize) -> Vec<u64> {
    let coordinate = |t: usize, n: usize, d: usize, phase: f64| {
        (0.7 * t as f64 + 1.9 * n as f64 + 0.4 * d as f64 + phase).sin()
    };
    let x = Array3::from_shape_fn((t_len, 2, 2), |(t, n, d)| coordinate(t, n, d, 0.0));
    let y = Array3::from_shape_fn((t_len, 2, 2), |(t, n, d)| coordinate(t, n, d, 1.1));
    let landmarks = Array2::from_shape_fn((3, 2), |(n, d)| coordinate(0, n, d, 2.3));
    let inputs = InputData::new()
        .add("x", x.view())
        .expect("x")
        .add("y", y.view())
        .expect("y")
        .add_static("landmarks", landmarks.view())
        .expect("landmarks");

    temporal_kernel(source)
        .compute(&inputs, None)
        .expect("compute")
        .iter()
        .map(|value| value.to_bits())
        .collect()
}

/// `source` and `reference` compute the same bits in every row, for a sequence
/// shorter than the offsets and for one with inner rows.
fn assert_same_bits(label: &str, source: &str, reference: &str) {
    for t_len in [1, 2, 9] {
        assert_eq!(
            output_bits(source, t_len),
            output_bits(reference, t_len),
            "{label}, {t_len} timestamps",
        );
    }
}

/// The config computes the same bits without its caches.
fn assert_caches_change_no_value(label: &str, body: &str) {
    let cached = config(body);
    let bare = CACHE_CALLS
        .iter()
        .fold(cached.clone(), |source, call| source.replace(call, ""));
    assert_ne!(cached, bare, "{label}: expected a cache in the config");
    assert_same_bits(label, &cached, &bare);
}

#[test]
fn a_cache_read_in_an_edge_fill_and_outside_changes_no_value() {
    let consumers = [
        (
            "one offset",
            "concatenate([c.shift([-1], cross=True).finalize_shift(\"edge\"), c])",
        ),
        (
            "the outside read first",
            "concatenate([c, c.shift([-1], cross=True).finalize_shift(\"edge\")])",
        ),
        (
            "several offsets",
            "concatenate([c.shift([-3, -1, 2], cross=True).finalize_shift(\"edge\"), c])",
        ),
        (
            "an edge fill in an edge fill",
            "concatenate([c.shift([-1], cross=True).finalize_shift(\"edge\")\
             .shift([-2], cross=True).finalize_shift(\"edge\"), c])",
        ),
        (
            "a constant fill in an edge fill",
            "concatenate([c.shift([-1], cross=True).finalize_shift(0.0)\
             .shift([-2], cross=True).finalize_shift(\"edge\"), c])",
        ),
        (
            "an edge fill in a constant fill",
            "concatenate([c.shift([-1], cross=True).finalize_shift(\"edge\")\
             .shift([-2], cross=True).finalize_shift(0.0), c])",
        ),
        (
            "both fills",
            "concatenate([c.shift([-1], cross=True).finalize_shift(\"edge\"), \
             c.shift([-1], cross=True).finalize_shift(0.0)])",
        ),
        (
            "a named feature",
            "concatenate([c.define(\"n\").shift([-1], cross=True)\
             .finalize_shift(\"edge\").define(\"lagged\"), c.define(\"n\")])",
        ),
        (
            "a rate of change",
            "concatenate([c.shift([-2], cross=True).subtract(c, cross=False)\
             .divide_dt().finalize_shift(\"edge\"), c])",
        ),
    ];

    for (label, consumer) in consumers {
        assert_caches_change_no_value(
            label,
            &format!("c = {SUMMED_DISTANCE}.cache(\"c\")\n{consumer}.compile()"),
        );
    }
}

#[test]
fn two_caches_read_in_an_edge_fill_and_outside_change_no_value() {
    let bodies = [
        (
            "side by side",
            "x.to(y, cross=True).magnitude().max()".to_string(),
        ),
        (
            "one in the other",
            "c.multiply(x.to(y, cross=True).magnitude(), cross=True).sum()".to_string(),
        ),
    ];

    for (label, body) in bodies {
        assert_caches_change_no_value(
            label,
            &format!(
                "c = {SUMMED_DISTANCE}.cache(\"c\")\n\
                 other = {body}.cache(\"other\")\n\
                 concatenate([c.shift([-1], cross=True).finalize_shift(\"edge\"), \
                 other.shift([-2], cross=True).finalize_shift(\"edge\"), c, other]).compile()"
            ),
        );
    }
}

#[test]
fn a_static_cache_read_in_an_edge_fill_and_outside_changes_no_value() {
    assert_caches_change_no_value(
        "static cache",
        "c = landmarks.to(landmarks, cross=True).magnitude().sum().cache(\"c\")\n\
         scaled = x.to(y, cross=False).magnitude().multiply(c, cross=True)\n\
         concatenate([scaled.shift([-1], cross=True).finalize_shift(\"edge\"), scaled])\
         .compile()",
    );
}

/// `.cache()` called twice on one expression defines one cache.
#[test]
fn one_expression_cached_twice_is_one_cache_in_an_edge_fill_and_outside() {
    assert_caches_change_no_value(
        "two calls",
        &format!(
            "d = {SUMMED_DISTANCE}\n\
             concatenate([d.cache(\"c\").shift([-1], cross=True).finalize_shift(\"edge\"), \
             d.cache(\"c\")]).compile()"
        ),
    );
}

#[test]
fn a_reference_by_name_reads_the_cache_on_either_side_of_an_edge_fill() {
    let reading = |inside: &str, outside: &str| {
        config(&format!(
            "c = {SUMMED_DISTANCE}.cache(\"c\")\n\
             concatenate([{inside}.shift([-1], cross=True).finalize_shift(\"edge\"), \
             {outside}]).compile()"
        ))
    };
    let by_name = "cached_scalar(\"c\", 1)";

    let reference = reading(SUMMED_DISTANCE, SUMMED_DISTANCE);
    assert_same_bits("name outside", &reading("c", by_name), &reference);
    assert_same_bits("name inside", &reading(by_name, "c"), &reference);

    let in_a_second_fill =
        |read: &str| format!("{read}.shift([-2], cross=True).finalize_shift(\"edge\")");
    assert_same_bits(
        "name and definition in two fills",
        &reading(by_name, &in_a_second_fill("c")),
        &reading(SUMMED_DISTANCE, &in_a_second_fill(SUMMED_DISTANCE)),
    );
}

/// The outer cache is read in the edge fill alone, and reads the inner one at an
/// offset that no other expression uses.
#[test]
fn a_cache_read_in_an_edge_fill_alone_can_read_another_cache_at_an_offset() {
    for (label, outside) in [
        ("the inner cache is read outside", ", c"),
        ("neither cache is read outside", ""),
    ] {
        assert_caches_change_no_value(
            label,
            &format!(
                "c = x.to(y, cross=False).magnitude().cache(\"c\")\n\
                 other = c.shift([-1], cross=True).finalize_shift(0.0).cache(\"other\")\n\
                 concatenate([other.shift([-2], cross=True).finalize_shift(\"edge\")\
                 {outside}]).compile()"
            ),
        );
    }
}

/// The pass caches the distances for the two reductions outside of the edge fill. The
/// cache in the fill reads the same distances at an offset.
#[test]
fn a_cache_read_in_an_edge_fill_alone_can_share_a_part_with_the_features_outside() {
    assert_caches_change_no_value(
        "shared distances",
        "distances = x.to(y, cross=False).magnitude()\n\
         c = distances.shift([-1], cross=True).finalize_shift(0.0).sum().cache(\"c\")\n\
         concatenate([c.shift([-2], cross=True).finalize_shift(\"edge\"), \
         distances.sum(), distances.max()]).compile()",
    );
}

/// Every read of the cache is lowered in place, and the kernel has the instructions
/// of the config without the cache.
#[test]
fn a_cache_read_in_an_edge_fill_alone_adds_no_instruction() {
    let lagged = |cache: &str| {
        config(&format!(
            "{SUMMED_DISTANCE}{cache}.shift([-1], cross=True).finalize_shift(\"edge\").compile()"
        ))
    };
    let instructions = |source: &str| {
        validate_config_str(source, "<test>")
            .expect("validate")
            .num_instructions
    };

    assert_eq!(
        instructions(&lagged(".cache(\"c\")")),
        instructions(&lagged(""))
    );
}

#[test]
fn a_reference_of_another_dimensionality_is_refused_in_an_edge_fill() {
    let source = config(
        "c = x.to(y, cross=False).magnitude().cache(\"c\")\n\
         concatenate([cached_vector(\"c\", 2).magnitude().shift([-1], cross=True)\
         .finalize_shift(\"edge\"), c]).compile()",
    );
    let error = load_config_str(&source, "<test>").expect_err("a scalar read as a vector");
    assert!(
        error
            .to_string()
            .contains("Cache 'c' has dimensionality 1 but cached_vector expects dimensionality 2."),
        "{error}",
    );
}

#[test]
fn two_expressions_under_one_name_are_refused_on_either_side_of_an_edge_fill() {
    for (label, outside) in [
        (
            "another expression",
            "x.to(y, cross=False).magnitude().max()",
        ),
        ("the same expression, written out again", SUMMED_DISTANCE),
    ] {
        let source = config(&format!(
            "concatenate([{SUMMED_DISTANCE}.cache(\"c\").shift([-1], cross=True)\
             .finalize_shift(\"edge\"), {outside}.cache(\"c\")]).compile()"
        ));
        let error = load_config_str(&source, "<test>")
            .err()
            .unwrap_or_else(|| panic!("{label}: the config compiles"));
        assert!(
            error.to_string().contains("Duplicate cache name 'c'"),
            "{label}: {error}",
        );
    }
}
