//! A shift over a subtree that reads from a cache.
//!
//! A cache is a materialization point, so it carries across itself whatever the
//! path from the root was carrying: it materializes one entry per distinct
//! accumulated offset that reaches it, under the fill in force there. These
//! tests pin the two spellings that must agree, the union a cache read at
//! several offsets materializes, the fill travelling with the offset, and the
//! propagation through a cache that reads another cache.

mod common;

use common::{EPSILON, make_static_test_data, make_test_data};
use postural_features::builder::{ExprBuilder, StaticPoint, cached_scalar};
use postural_features::prelude::*;

/// A fill is part of what the path carries, so it reaches the buffer too.
///
/// One cache, read at one offset under `Edge` and at another under a constant.
/// The two offsets want different boundary values out of the same body, so the
/// buffer holds a run per fill and each read draws from its own. A single run
/// would give one of the two legs the other's boundary rows — or `NaN`, if
/// neither fill reached the body at all.
#[test]
fn a_cache_read_under_two_fills_materializes_a_run_for_each() {
    let data = make_test_data(40, 4);
    let inputs = InputData::new().add("pose", data.view()).expect("add");

    let pose = ExprBuilder::<Point>::new("pose", 4);
    let anchor = ExprBuilder::<Point>::new("pose", 4)
        .select(&[0])
        .expect("select");

    let build = |cache: bool| {
        let base = pose.to(&anchor, true).expect("to").magnitude();
        let base = if cache { base.cache("c") } else { base };
        let edge = base
            .shift(&[-1], BroadcastMode::ElementWise)
            .expect("shift")
            .finalize_shift(FillMode::Edge);
        let zero = base
            .shift(&[-2], BroadcastMode::ElementWise)
            .expect("shift")
            .finalize_shift(FillMode::Constant(0.0));
        concatenate([&edge, &zero]).compile().expect("compile")
    };

    let cached = build(true);
    let uncached = build(false);
    assert_eq!(cached.num_features(), uncached.num_features());

    let expected = uncached.compute(&inputs, None).expect("compute");
    let actual = cached.compute(&inputs, None).expect("compute");
    for ((t, k, d), value) in expected.indexed_iter() {
        assert!(
            (value - actual[[t, k, d]]).abs() < EPSILON,
            "cached and uncached differ at ({t}, {k}, {d}): {value} vs {}",
            actual[[t, k, d]],
        );
    }

    // The boundary rows the two fills produce, so the test fails if both runs
    // silently took one fill and the comparison above compared two identically
    // wrong kernels. The constant leg reads its constant everywhere at t = 0;
    // the edge leg clamps to a real distance, which differs from it on every
    // point except the anchor itself.
    let width = cached.num_features() / 2;
    for k in 0..width {
        assert!(
            actual[[0, width + k, 0]].abs() < EPSILON,
            "the constant leg must read 0.0 at t = 0, got {}",
            actual[[0, width + k, 0]],
        );
    }
    assert!(
        (1..width).any(|k| (actual[[0, k, 0]] - actual[[0, width + k, 0]]).abs() > EPSILON),
        "the edge leg must clamp rather than take the other leg's constant",
    );
}

/// Where the cache sits on the path must not change what the path computes.
///
/// `pose.flatten().cache("c").shift(...)` puts the cache directly under the
/// shift; `pose.cache("c").flatten().shift(...)` puts it two levels down, with
/// a `Flatten` in between. Both are expressions a caller reaches by stacking
/// operations that each compose, and both denote the same eight features.
#[test]
fn a_cache_directly_under_a_shift_and_one_deeper_agree() {
    let data = make_test_data(40, 2);
    let inputs = InputData::new().add("pose", data.view()).expect("add");

    let pose = ExprBuilder::<Point>::new("pose", 2);

    let shallow = pose
        .flatten()
        .cache("c")
        .shift(&[-1, -2], BroadcastMode::Cross)
        .expect("shift over a cache directly under it")
        .finalize_shift(FillMode::Edge)
        .compile()
        .expect("a cache directly under a shift compiles");

    let deep = pose
        .cache("c")
        .flatten()
        .shift(&[-1, -2], BroadcastMode::Cross)
        .expect("shift over a subtree that reads a cache")
        .finalize_shift(FillMode::Edge)
        .compile()
        .expect("a cache deeper under a shift compiles");

    // The same expression with no cache at all is the reference for both.
    let bare = pose
        .flatten()
        .shift(&[-1, -2], BroadcastMode::Cross)
        .expect("shift")
        .finalize_shift(FillMode::Edge)
        .compile()
        .expect("compile uncached");

    assert_eq!(shallow.num_features(), 8);
    assert_eq!(deep.num_features(), 8);
    assert_eq!(bare.num_features(), 8);

    let shallow_values = shallow.compute(&inputs, None).expect("compute");
    let deep_values = deep.compute(&inputs, None).expect("compute");
    let bare_values = bare.compute(&inputs, None).expect("compute");

    for ((t, k, d), expected) in bare_values.indexed_iter() {
        assert!(
            (expected - shallow_values[[t, k, d]]).abs() < EPSILON,
            "shallow cache differs from uncached at ({t}, {k}, {d}): \
             {expected} vs {}",
            shallow_values[[t, k, d]],
        );
        assert!(
            (expected - deep_values[[t, k, d]]).abs() < EPSILON,
            "deep cache differs from uncached at ({t}, {k}, {d}): \
             {expected} vs {}",
            deep_values[[t, k, d]],
        );
    }
}

/// One definition, one buffer, holding the union of what its callers need.
///
/// The same cache is read unshifted, at one offset, and across three more. The
/// buffer materializes one entry per distinct accumulated offset, so all four
/// reads come out of one definition and agree with the same expression written
/// without a cache.
#[test]
fn one_cache_read_at_several_offsets_materializes_their_union() {
    let data = make_test_data(40, 4);
    let inputs = InputData::new().add("pose", data.view()).expect("add");

    let pose = ExprBuilder::<Point>::new("pose", 4);
    let anchor = ExprBuilder::<Point>::new("pose", 4)
        .select(&[0])
        .expect("select");

    let build = |cache: bool| {
        let base = pose.to(&anchor, true).expect("to").magnitude();
        let base = if cache { base.cache("c") } else { base };
        let one = base
            .shift(&[-1], BroadcastMode::ElementWise)
            .expect("shift")
            .finalize_shift(FillMode::Edge);
        let many = base
            .shift(&[-3, -1, 2], BroadcastMode::Cross)
            .expect("shift")
            .finalize_shift(FillMode::Edge);
        concatenate([&base, &one, &many])
            .compile()
            .expect("compile")
    };

    let cached = build(true);
    let uncached = build(false);

    assert_eq!(cached.num_features(), uncached.num_features());

    let expected = uncached.compute(&inputs, None).expect("compute");
    let actual = cached.compute(&inputs, None).expect("compute");
    for ((t, k, d), value) in expected.indexed_iter() {
        assert!(
            (value - actual[[t, k, d]]).abs() < EPSILON,
            "cached and uncached differ at ({t}, {k}, {d}): {value} vs {}",
            actual[[t, k, d]],
        );
    }
}

/// A lag list that includes the present, read beside the unshifted expression.
///
/// The shifted leg accumulates offset zero for its first lag, and the direct
/// leg reads at offset zero too — under no fill, since nothing finalizes it.
/// Same offset, two fills: the buffer answers each from its own run, or the
/// direct read takes the shifted leg's boundary values.
#[test]
fn a_lag_list_including_the_present_reads_beside_the_unshifted_expression() {
    let data = make_test_data(40, 4);
    let inputs = InputData::new().add("pose", data.view()).expect("add");

    let pose = ExprBuilder::<Point>::new("pose", 4);
    let anchor = ExprBuilder::<Point>::new("pose", 4)
        .select(&[0])
        .expect("select");

    let build = |cache: bool| {
        let base = pose.to(&anchor, true).expect("to").magnitude();
        let base = if cache { base.cache("c") } else { base };
        let lagged = base
            .shift(&[0, -1], BroadcastMode::Cross)
            .expect("shift")
            .finalize_shift(FillMode::Edge);
        concatenate([&base, &lagged]).compile().expect("compile")
    };

    let cached = build(true);
    let uncached = build(false);
    assert_eq!(cached.num_features(), uncached.num_features());

    let expected = uncached.compute(&inputs, None).expect("compute");
    let actual = cached.compute(&inputs, None).expect("compute");
    for ((t, k, d), value) in expected.indexed_iter() {
        assert!(
            (value - actual[[t, k, d]]).abs() < EPSILON,
            "cached and uncached differ at ({t}, {k}, {d}): {value} vs {}",
            actual[[t, k, d]],
        );
    }
}

/// Stacked shifts that cancel land back on offset zero.
///
/// `shift(-1)` then `shift(1)` accumulates to zero, so the shifted leg reaches
/// the cache at the same offset the unshifted leg does, again under a different
/// fill. Nothing in the spelling says "no shift", so a buffer keyed on the
/// offset alone cannot tell the two reads apart.
#[test]
fn stacked_shifts_that_cancel_read_beside_the_unshifted_expression() {
    let data = make_test_data(40, 4);
    let inputs = InputData::new().add("pose", data.view()).expect("add");

    let pose = ExprBuilder::<Point>::new("pose", 4);
    let anchor = ExprBuilder::<Point>::new("pose", 4)
        .select(&[0])
        .expect("select");

    let build = |cache: bool| {
        let base = pose.to(&anchor, true).expect("to").magnitude();
        let base = if cache { base.cache("c") } else { base };
        let cancelled = base
            .shift(&[-1], BroadcastMode::ElementWise)
            .expect("shift down")
            .shift(&[1], BroadcastMode::ElementWise)
            .expect("shift back up")
            .finalize_shift(FillMode::Edge);
        concatenate([&base, &cancelled]).compile().expect("compile")
    };

    let cached = build(true);
    let uncached = build(false);
    assert_eq!(cached.num_features(), uncached.num_features());

    let expected = uncached.compute(&inputs, None).expect("compute");
    let actual = cached.compute(&inputs, None).expect("compute");
    for ((t, k, d), value) in expected.indexed_iter() {
        assert!(
            (value - actual[[t, k, d]]).abs() < EPSILON,
            "cached and uncached differ at ({t}, {k}, {d}): {value} vs {}",
            actual[[t, k, d]],
        );
    }
}

/// A cache reached under a shift compiles its body under that offset, so a
/// cache the body reads must materialize the same offset.
///
/// Without dependents-first propagation the offset vanishes at the inner
/// buffer and the outer cache reads unshifted values.
#[test]
fn an_offset_propagates_into_a_cache_read_by_a_shifted_cache() {
    let data = make_test_data(40, 4);
    let inputs = InputData::new().add("pose", data.view()).expect("add");

    let pose = ExprBuilder::<Point>::new("pose", 4);
    let anchor = ExprBuilder::<Point>::new("pose", 4)
        .select(&[0])
        .expect("select");

    let inner = pose.to(&anchor, true).expect("to").magnitude();
    let cached_inner = inner.cache("inner");
    let outer = cached_scalar("inner", 4).reduce_min(true).cache("outer");
    let shifted = outer
        .shift(&[-1], BroadcastMode::ElementWise)
        .expect("shift")
        .finalize_shift(FillMode::Edge);
    let cached = concatenate([&cached_inner, &shifted])
        .compile()
        .expect("a shifted cache over a cache compiles");

    let bare_outer = inner.reduce_min(true);
    let bare_shifted = bare_outer
        .shift(&[-1], BroadcastMode::ElementWise)
        .expect("shift")
        .finalize_shift(FillMode::Edge);
    let uncached = concatenate([&inner, &bare_shifted])
        .compile()
        .expect("compile uncached");

    let expected = uncached.compute(&inputs, None).expect("compute");
    let actual = cached.compute(&inputs, None).expect("compute");
    assert_eq!(expected.shape(), actual.shape());
    for ((t, k, d), value) in expected.indexed_iter() {
        assert!(
            (value - actual[[t, k, d]]).abs() < EPSILON,
            "cache over cache differs from uncached at ({t}, {k}, {d}): \
             {value} vs {}",
            actual[[t, k, d]],
        );
    }
}

/// A cache with no temporal input has no time axis to widen.
///
/// A static read resolves without the axis offset, so materializing one copy
/// per offset would store the same value `m` times. The cache stays one entry
/// per feature and the shifted read of it is the unshifted value.
#[test]
fn a_static_cache_under_a_shift_is_not_widened() {
    let data = make_test_data(40, 4);
    let static_data = make_static_test_data(3);
    let inputs = InputData::new()
        .add("pose", data.view())
        .expect("add")
        .add_static("landmarks", static_data.view())
        .expect("add static");

    let pose = ExprBuilder::<Point>::new("pose", 4)
        .select(&[0])
        .expect("select");
    let landmarks = StaticPoint::new("landmarks", 3);

    let build = |cache: bool| {
        let base = landmarks.to(&landmarks, true).expect("to").magnitude();
        let base = if cache { base.cache("s") } else { base };
        // A temporal expression the static one is combined with, so the shift
        // has a temporal path to act on as well.
        let moving = pose.to(&pose, true).expect("to").magnitude();
        moving
            .multiply(&base)
            .expect("multiply")
            .shift(&[-1, -2], BroadcastMode::Cross)
            .expect("shift")
            .finalize_shift(FillMode::Edge)
            .compile()
            .expect("compile")
    };

    let cached = build(true);
    let uncached = build(false);
    assert_eq!(cached.num_features(), uncached.num_features());

    let expected = uncached.compute(&inputs, None).expect("compute");
    let actual = cached.compute(&inputs, None).expect("compute");
    for ((t, k, d), value) in expected.indexed_iter() {
        assert!(
            (value - actual[[t, k, d]]).abs() < EPSILON,
            "static cache differs from uncached at ({t}, {k}, {d}): {value} vs {}",
            actual[[t, k, d]],
        );
    }
}
