//! Integration tests for Layout integration with ExprBuilder and LogicalNode.
//!
//! Tests the end-to-end flow: Layout → new → select by name → compile → compute.

mod common;

use common::{EPSILON, make_static_test_data, make_test_data};
use postural_features::builder::{
    ExprBuilder, StaticPoint, cached_point, cached_scalar, cached_static_point,
    cached_static_scalar, cached_static_vector, cached_vector,
};
use postural_features::concatenate;
use postural_features::layout::Layout;
use postural_features::prelude::*;

fn body_layout() -> Layout {
    Layout::new()
        .entry("nose")
        .unwrap()
        .entry("left_eye")
        .unwrap()
        .entry("right_eye")
        .unwrap()
        .entry("left_shoulder")
        .unwrap()
        .entry("right_shoulder")
        .unwrap()
}

// =========================================================================
// Layout → new → select by name → compile → compute
// =========================================================================

#[test]
fn test_layout_select_by_name() {
    let body = body_layout();
    let coords = ExprBuilder::<Point>::new("pose", &body);
    assert_eq!(coords.cardinality(), 5);

    // Select by name
    let subset = coords.select(&["nose", "left_eye"]).unwrap();
    assert_eq!(subset.cardinality(), 2);
}

#[test]
fn test_layout_select_by_name_compile_compute() {
    let body = body_layout();
    let data = make_test_data(10, 5);
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    let coords = ExprBuilder::<Point>::new("pose", &body);

    // Select by name, compute distance
    let nose = coords.select(&["nose"]).unwrap();
    let left_eye = coords.select(&["left_eye"]).unwrap();
    let distance = nose.to(&left_eye, false).unwrap().magnitude();

    let kernel = distance.compile().unwrap();
    assert_eq!(kernel.num_features(), 1);
    let output = kernel.compute(&inputs, None).unwrap();
    assert_eq!(output.shape(), &[10, 1, 1]);

    // Same result via index-based select
    let coords_idx = ExprBuilder::<Point>::new("pose", 5);
    let nose_idx = coords_idx.select(&[0]).unwrap();
    let left_eye_idx = coords_idx.select(&[1]).unwrap();
    let distance_idx = nose_idx.to(&left_eye_idx, false).unwrap().magnitude();
    let kernel_idx = distance_idx.compile().unwrap();
    let output_idx = kernel_idx.compute(&inputs, None).unwrap();

    // Results should match
    for t in 0..10 {
        let named = output[[t, 0, 0]];
        let indexed = output_idx[[t, 0, 0]];
        assert!(
            (named - indexed).abs() < EPSILON,
            "t={t}: named {named} vs indexed {indexed}"
        );
    }
}

#[test]
fn test_layout_select_by_index() {
    let body = body_layout();
    let coords = ExprBuilder::<Point>::new("pose", &body);

    let subset = coords.select(&[0, 2, 4]).unwrap();
    assert_eq!(subset.cardinality(), 3);
}

#[test]
fn test_layout_select_by_name_error() {
    let body = body_layout();
    let coords = ExprBuilder::<Point>::new("pose", &body);

    let err = coords.select(&["nonexistent"]).unwrap_err();
    assert!(err.contains("not found"), "Error: {err}");
}

#[test]
fn test_layout_select_without_layout_name_error() {
    let coords = ExprBuilder::<Point>::new("pose", 5);

    let err = coords.select(&["nose"]).unwrap_err();
    assert!(err.contains("no layout available"), "Error: {err}");
}

#[test]
fn test_layout_select_preserves_sub_layout() {
    let body = body_layout();
    let coords = ExprBuilder::<Point>::new("pose", &body);

    // Select a subset
    let subset = coords.select(&["nose", "right_shoulder"]).unwrap();

    // The sub-layout should allow further name-based select
    let nose_only = subset.select(&["nose"]).unwrap();
    assert_eq!(nose_only.cardinality(), 1);
}

#[test]
fn test_layout_select_sub_layout_reindexed() {
    let body = body_layout();
    let coords = ExprBuilder::<Point>::new("pose", &body);

    // Entries 2 and 4 of the parent become entries 0 and 1 of the selection.
    let subset = coords.select(&["right_eye", "right_shoulder"]).unwrap();

    // Each name has to come back with the feature it named in the parent, so
    // assert the derived name rather than the count: a sub-layout that kept
    // both names in the wrong order also has a cardinality of one here.
    let right_eye = subset.select(&["right_eye"]).unwrap();
    assert_eq!(right_eye.names(Some(0), 4, 4).unwrap(), ["pose.right_eye"]);

    let right_shoulder = subset.select(&["right_shoulder"]).unwrap();
    assert_eq!(
        right_shoulder.names(Some(0), 4, 4).unwrap(),
        ["pose.right_shoulder"]
    );
}

// =========================================================================
// Layout reuse across sources
// =========================================================================

#[test]
fn test_layout_reuse_across_sources() {
    let body = body_layout();
    let data = make_test_data(10, 5);
    let inputs = InputData::new()
        .add("cam1", data.view())
        .unwrap()
        .add("cam2", data.view())
        .unwrap();

    let cam1 = ExprBuilder::<Point>::new("cam1", &body);
    let cam2 = ExprBuilder::<Point>::new("cam2", &body);

    // Same layout, different sources
    let nose1 = cam1.select(&["nose"]).unwrap();
    let nose2 = cam2.select(&["nose"]).unwrap();

    let distance = nose1.to(&nose2, false).unwrap().magnitude();
    let kernel = distance.compile().unwrap();
    let output = kernel.compute(&inputs, None).unwrap();

    assert_eq!(output.shape(), &[10, 1, 1]);
    // Same data → distance should be 0
    for t in 0..10 {
        let val = output[[t, 0, 0]];
        assert!(val.abs() < EPSILON, "t={t}: expected 0, got {val}");
    }
}

// =========================================================================
// Static point with layout
// =========================================================================

#[test]
fn test_static_point_layout() {
    let body = body_layout();
    let data = make_static_test_data(5);
    let inputs = InputData::new().add_static("ref", data.view()).unwrap();

    let sp = StaticPoint::new("ref", &body);
    let nose = sp.select(&["nose"]).unwrap();
    let left_eye = sp.select(&["left_eye"]).unwrap();

    let distance = nose.to(&left_eye, false).unwrap().magnitude();
    let kernel = distance.compile().unwrap();
    let output = kernel.compute(&inputs).unwrap();

    assert_eq!(output.shape(), &[1, 1]);
}

// =========================================================================
// CachedPoint with layout
// =========================================================================

#[test]
fn test_cached_point_with_layout() {
    let body = Layout::new()
        .entry("a")
        .unwrap()
        .entry("b")
        .unwrap()
        .entry("c")
        .unwrap();
    let data = make_test_data(10, 3);
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    let coords = ExprBuilder::<Point>::new("pose", &body);
    let target = coords.select(&["c"]).unwrap();

    // Cache with layout, then load with layout — use full cardinality
    let result = concatenate![
        &coords.cache("pts").to(&target, true).unwrap().magnitude(),
        &cached_point("pts", &body)
            .to(&target, true)
            .unwrap()
            .magnitude(),
    ];

    let kernel = result.compile().unwrap();
    let output = kernel.compute(&inputs, None).unwrap();

    // Both halves: 3 (all points cross 1 target) = 6 total
    assert_eq!(output.shape(), &[10, 6, 1]);

    // Both halves should produce identical results
    for t in 0..10 {
        for k in 0..3 {
            let first = output[[t, k, 0]];
            let second = output[[t, k + 3, 0]];
            assert!(
                (first - second).abs() < EPSILON,
                "t={t}, k={k}: first {first} vs second {second}"
            );
        }
    }
}

#[test]
fn test_cached_point_layout_propagation() {
    // cached_point with layout should expose get_layout()
    let body = Layout::new().entry("a").unwrap().entry("b").unwrap();
    let cp = cached_point("pts", &body);
    let layout = cp.get_layout().unwrap();
    assert_eq!(layout.cardinality(), 2);
    assert_eq!(layout.get("a").unwrap(), 0);
    assert_eq!(layout.get("b").unwrap(), 1);
}

#[test]
fn test_cached_static_point_with_layout() {
    let body = Layout::new()
        .entry("a")
        .unwrap()
        .entry("b")
        .unwrap()
        .entry("c")
        .unwrap();
    let data = make_static_test_data(3);
    let inputs = InputData::new().add_static("ref", data.view()).unwrap();

    let sp = StaticPoint::new("ref", &body);
    let origin = sp.select(&["a"]).unwrap();

    let result = concatenate_static([
        &sp.cache("pts").to(&origin, true).unwrap().magnitude(),
        &cached_static_point("pts", &body)
            .to(&origin, true)
            .unwrap()
            .magnitude(),
    ]);

    let kernel = result.compile().unwrap();
    let output = kernel.compute(&inputs).unwrap();

    // Both: 3 (all cross 1) + 3 = 6
    assert_eq!(output.shape(), &[6, 1]);
}

// =========================================================================
// Cross-product with layout
// =========================================================================

#[test]
fn test_layout_cross_product() {
    let body = body_layout();
    let data = make_test_data(10, 5);
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    let coords = ExprBuilder::<Point>::new("pose", &body);
    let eyes = coords.select(&["left_eye", "right_eye"]).unwrap();
    let shoulders = coords.select(&["left_shoulder", "right_shoulder"]).unwrap();

    // Cross product: 2 eyes × 2 shoulders = 4 features
    let distances = eyes.to(&shoulders, true).unwrap().magnitude();

    let kernel = distances.compile().unwrap();
    assert_eq!(kernel.num_features(), 4);

    let output = kernel.compute(&inputs, None).unwrap();
    assert_eq!(output.shape(), &[10, 4, 1]);
}

// =========================================================================
// get_layout accessor
// =========================================================================

#[test]
fn test_get_layout() {
    let body = body_layout();
    let coords = ExprBuilder::<Point>::new("pose", &body);
    let layout = coords.get_layout().unwrap();
    assert_eq!(layout.cardinality(), 5);
    assert_eq!(layout.get("nose").unwrap(), 0);
}

#[test]
fn test_get_layout_none_for_usize() {
    let coords = ExprBuilder::<Point>::new("pose", 5);
    assert!(coords.get_layout().is_none());
}

#[test]
fn test_layout_propagated_through_shift() {
    let body = body_layout();
    let coords = ExprBuilder::<Point>::new("pose", &body);

    // Shift should preserve layout
    let shifted = coords.shift(&[-1], BroadcastMode::ElementWise).unwrap();
    let subset = shifted.select(&["nose", "left_eye"]).unwrap();
    assert_eq!(subset.cardinality(), 2);
}

/// A cross shift over several offsets pairs every entry with every offset, so
/// the entry names no longer address a position and the layout ends there.
///
/// `select` by name is the reason this matters on the builder as much as on
/// the bindings: a layout left in place over an axis that has moved answers a
/// name with the wrong column instead of refusing it.
#[test]
fn test_a_multi_offset_cross_shift_ends_the_builder_layout() {
    let body = body_layout();
    let coords = ExprBuilder::<Point>::new("pose", &body);

    let crossed = coords.shift(&[-1, -2], BroadcastMode::Cross).unwrap();
    assert_eq!(crossed.cardinality(), 10);
    assert!(crossed.get_layout().is_none());
    assert!(crossed.select(&["left_eye"]).is_err());
}

#[test]
fn test_a_single_offset_cross_shift_keeps_the_builder_layout() {
    let body = body_layout();
    let coords = ExprBuilder::<Point>::new("pose", &body);

    let crossed = coords.shift(&[-1], BroadcastMode::Cross).unwrap();
    assert_eq!(crossed.cardinality(), 5);
    assert_eq!(crossed.select(&["left_eye"]).unwrap().cardinality(), 1);
}

/// Several offsets on a source with one entry give one feature per offset.
#[test]
fn test_offsets_broadcast_over_one_entry_end_the_builder_layout() {
    let solo = Layout::new().entry("solo").unwrap();
    let coords = ExprBuilder::<Point>::new("pose", &solo);

    let shifted = coords.shift(&[-1, -2], BroadcastMode::ElementWise).unwrap();
    assert_eq!(shifted.cardinality(), 2);
    assert!(shifted.get_layout().is_none());
}

// =========================================================================
// A Layout on every cache referencer
// =========================================================================

fn three_part_layout() -> Layout {
    Layout::new()
        .entry("head")
        .unwrap()
        .entry("middle")
        .unwrap()
        .entry("tail")
        .unwrap()
}

/// Every `cached_*` door reads its cardinality off a `Layout` and carries the
/// layout onto the reference it returns.
#[test]
fn test_every_cache_referencer_takes_a_layout() {
    let body = three_part_layout();

    assert_eq!(cached_scalar("s", &body).cardinality(), 3);
    assert_eq!(cached_vector("v", &body).cardinality(), 3);
    assert_eq!(cached_point("p", &body).cardinality(), 3);
    assert_eq!(cached_static_scalar("ss", &body).cardinality(), 3);
    assert_eq!(cached_static_vector("sv", &body).cardinality(), 3);
    assert_eq!(cached_static_point("sp", &body).cardinality(), 3);

    assert!(cached_scalar("s", &body).get_layout().is_some());
    assert!(cached_vector("v", &body).get_layout().is_some());
    assert!(cached_point("p", &body).get_layout().is_some());
    assert!(cached_static_scalar("ss", &body).get_layout().is_some());
    assert!(cached_static_vector("sv", &body).get_layout().is_some());
    assert!(cached_static_point("sp", &body).get_layout().is_some());

    // An integer leaves the reference with no layout, as it always has.
    assert!(cached_scalar("s", 3usize).get_layout().is_none());
    assert!(cached_static_point("sp", 3usize).get_layout().is_none());
}

/// A name selected through a cache reference reads the column the definition
/// wrote to that position.
///
/// The definition and the name-selected reference are compiled into one
/// kernel, so the selected feature is read against the definition's own
/// output. The definition's three points carry different values, so matching
/// one of them names which was selected.
#[test]
fn test_a_name_selected_cache_reference_reads_the_column_the_definition_wrote() {
    let body = three_part_layout();
    let data = make_test_data(6, 3);
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    let coords = ExprBuilder::<Point>::new("pose", &body);
    let picked = cached_point("pts", &body).select(&["tail"]).unwrap();
    let result = concatenate![&coords.cache("pts").flatten(), &picked.flatten()];

    let kernel = result.compile().unwrap();
    let output = kernel.compute(&inputs, None).unwrap();

    // Three points flattened to six features, plus the selected point's two.
    assert_eq!(output.shape(), &[6, 8, 1]);
    for t in 0..6 {
        for component in 0..2 {
            let selected = output[[t, 6 + component, 0]];
            let third = output[[t, 4 + component, 0]];
            let first = output[[t, component, 0]];
            assert!(
                (selected - third).abs() < EPSILON,
                "t={t}, component={component}: {selected} vs the third point's {third}"
            );
            assert!(
                (selected - first).abs() > EPSILON,
                "t={t}, component={component}: {selected} matches the first point too"
            );
        }
    }
}

/// The static counterpart of the temporal case above.
#[test]
fn test_a_name_selected_static_cache_reference_reads_the_same_column() {
    let body = three_part_layout();
    let data = make_static_test_data(3);
    let inputs = InputData::new().add_static("ref", data.view()).unwrap();

    let reference = StaticPoint::new("ref", &body);
    let picked = cached_static_point("pts", &body).select(&["tail"]).unwrap();
    let result = concatenate_static([&reference.cache("pts").flatten(), &picked.flatten()]);

    let kernel = result.compile().unwrap();
    let output = kernel.compute(&inputs).unwrap();

    assert_eq!(output.shape(), &[8, 1]);
    for component in 0..2 {
        let selected = output[[6 + component, 0]];
        let third = output[[4 + component, 0]];
        let first = output[[component, 0]];
        assert!(
            (selected - third).abs() < EPSILON,
            "component={component}: {selected} vs the third point's {third}"
        );
        assert!(
            (selected - first).abs() > EPSILON,
            "component={component}: {selected} matches the first point too"
        );
    }
}
