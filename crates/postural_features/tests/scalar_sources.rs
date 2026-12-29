//! Integration tests for sources of scalars.
//!
//! A scalar source carries one value per point instead of a coordinate pair,
//! entering as a `(T, N)` array (or `(N,)` when static) rather than as fake
//! coordinates packed into a point source.

use ndarray::{Array1, Array2, Array3};
use postural_features::builder::{ExprBuilder, StaticPoint, StaticScalar, cached_scalar};
use postural_features::concatenate;
use postural_features::config::load_config_str;
use postural_features::input::{InputData, InputError, SourceShape};
use postural_features::kernel::{ComputeError, Kernel};
use postural_features::physical::SourceRequirement;
use postural_features::types::{Point, Scalar};

/// The remedy both declaration-conflict messages offer.
const CONFLICT_REMEDY: &str =
    "declare it identically in both places, or give the two declarations different names.";

/// `(T, N)` values that are distinct per timestep and per point.
fn temporal_scalars(t_len: usize, n_points: usize) -> Array2<f64> {
    Array2::from_shape_fn((t_len, n_points), |(t, n)| t as f64 * 10.0 + n as f64)
}

#[test]
fn temporal_scalar_source_computes_every_point() {
    let kernel = ExprBuilder::<Scalar>::new("body_length", 3)
        .multiply(2.0)
        .unwrap()
        .compile()
        .unwrap();
    assert_eq!(kernel.num_features(), 3);
    assert_eq!(kernel.dimensionality(), 1);

    let data = temporal_scalars(4, 3);
    let inputs = InputData::new()
        .add_scalar("body_length", data.view())
        .unwrap();
    let out = kernel.compute(&inputs, None).unwrap();

    assert_eq!(out.shape(), &[4, 3, 1]);
    for t in 0..4 {
        for n in 0..3 {
            assert_eq!(out[[t, n, 0]], data[[t, n]] * 2.0);
        }
    }
}

#[test]
fn static_scalar_source_computes_every_point() {
    let kernel = StaticScalar::new("size_prior", 3)
        .add(1.0)
        .unwrap()
        .compile()
        .unwrap();
    let data = Array1::from_vec(vec![2.0, 5.0, 9.0]);
    let inputs = InputData::new()
        .add_static_scalar("size_prior", data.view())
        .unwrap();
    let out = kernel.compute(&inputs).unwrap();

    assert_eq!(out.shape(), &[3, 1]);
    assert_eq!(out[[0, 0]], 3.0);
    assert_eq!(out[[1, 0]], 6.0);
    assert_eq!(out[[2, 0]], 10.0);
}

#[test]
fn a_scalar_source_mixes_with_a_point_source() {
    // Distance from each point to a fixed reference, scaled by a per-point
    // static prior: the shapes a scalar source exists to carry.
    let reference = StaticPoint::new("reference", 3);
    let distance = ExprBuilder::<Point>::new("pose", 3)
        .to(&reference, false)
        .unwrap()
        .magnitude();
    let kernel = distance
        .multiply(&StaticScalar::new("weight", 3))
        .unwrap()
        .compile()
        .unwrap();

    let pose = Array3::from_shape_fn((2, 3, 2), |(_, n, d)| if d == 0 { n as f64 } else { 0.0 });
    let reference_points = Array2::<f64>::zeros((3, 2));
    let weights = Array1::from_vec(vec![1.0, 2.0, 3.0]);
    let inputs = InputData::new()
        .add("pose", pose.view())
        .unwrap()
        .add_static("reference", reference_points.view())
        .unwrap()
        .add_static_scalar("weight", weights.view())
        .unwrap();

    let out = kernel.compute(&inputs, None).unwrap();
    assert_eq!(out.shape(), &[2, 3, 1]);
    for t in 0..2 {
        for n in 0..3 {
            assert_eq!(out[[t, n, 0]], n as f64 * (n as f64 + 1.0));
        }
    }
}

#[test]
fn a_degenerate_trailing_axis_is_not_a_scalar_source() {
    // One shape per meaning: the scalar door takes (T, N), and (T, N, 1) is
    // rejected rather than quietly accepted as the same thing.
    let data = Array3::<f64>::zeros((4, 3, 1));
    assert!(matches!(
        InputData::new().add("body_length", data.view()),
        Err(InputError::ShapeMismatch {
            expected: SourceShape::Temporal,
            ..
        })
    ));
}

#[test]
fn a_point_source_supplied_to_a_scalar_expression_is_rejected() {
    let kernel = ExprBuilder::<Scalar>::new("body_length", 3)
        .multiply(2.0)
        .unwrap()
        .compile()
        .unwrap();
    let data = Array3::<f64>::zeros((4, 3, 2));
    let inputs = InputData::new().add("body_length", data.view()).unwrap();

    assert!(matches!(
        kernel.compute(&inputs, None),
        Err(ComputeError::SourceWidthMismatch {
            expected: 1,
            actual: 2,
            ..
        })
    ));
}

#[test]
fn a_scalar_source_supplied_to_a_point_expression_is_rejected() {
    // The read the expression compiled to is two values wide; a one-value
    // source would be read past its end.
    let kernel = ExprBuilder::<Point>::new("pose", 3)
        .flatten()
        .compile()
        .unwrap();
    let data = temporal_scalars(4, 3);
    let inputs = InputData::new().add_scalar("pose", data.view()).unwrap();

    assert!(matches!(
        kernel.compute(&inputs, None),
        Err(ComputeError::SourceWidthMismatch {
            expected: 2,
            actual: 1,
            ..
        })
    ));
}

#[test]
fn a_source_with_too_few_points_is_rejected() {
    let kernel = ExprBuilder::<Point>::new("pose", 8)
        .flatten()
        .compile()
        .unwrap();
    let data = Array3::<f64>::zeros((4, 3, 2));
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    assert!(matches!(
        kernel.compute(&inputs, None),
        Err(ComputeError::SourceCardinalityMismatch {
            required: 8,
            actual: 3,
            ..
        })
    ));
}

#[test]
fn a_source_with_too_many_points_is_rejected() {
    let kernel = ExprBuilder::<Point>::new("pose", 3)
        .flatten()
        .compile()
        .unwrap();
    let data = Array3::<f64>::zeros((4, 5, 2));
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    assert!(matches!(
        kernel.compute(&inputs, None),
        Err(ComputeError::SourceCardinalityMismatch {
            required: 3,
            actual: 5,
            ..
        })
    ));
}

#[test]
fn a_scalar_source_reaches_its_last_point() {
    // The read of the final point must stay inside the buffer: reading it two
    // values wide would take the first value of whatever follows the array.
    let kernel = ExprBuilder::<Scalar>::new("body_length", 3)
        .select(&[2])
        .unwrap()
        .compile()
        .unwrap();
    let data = temporal_scalars(2, 3);
    let inputs = InputData::new()
        .add_scalar("body_length", data.view())
        .unwrap();

    let out = kernel.compute(&inputs, None).unwrap();
    assert_eq!(out.shape(), &[2, 1, 1]);
    assert_eq!(out[[0, 0, 0]], 2.0);
    assert_eq!(out[[1, 0, 0]], 12.0);
}

// =========================================================================
// A source read only inside a cache
//
// A cached expression compiles one bytecode per cache alongside the main
// one and keeps only the main one, so a source no main-graph load touches
// has to have its requirement carried over from the cache's bytecode.
// =========================================================================

/// An expression whose only read of `name` sits under a cache.
fn read_only_under_a_cache(name: &str, cardinality: usize) -> ExprBuilder<Scalar> {
    let cached = ExprBuilder::<Scalar>::new(name, cardinality).cache("cached_body");
    concatenate!(&cached, &cached_scalar("cached_body", cardinality))
}

#[test]
fn a_cache_only_source_is_checked_for_its_width() {
    let kernel = read_only_under_a_cache("body_length", 3).compile().unwrap();
    let data = Array3::<f64>::zeros((4, 3, 2));
    let inputs = InputData::new().add("body_length", data.view()).unwrap();

    assert!(
        matches!(
            kernel.compute(&inputs, None),
            Err(ComputeError::SourceWidthMismatch {
                expected: 1,
                actual: 2,
                ..
            })
        ),
        "a source read only inside a cache must still be checked"
    );
}

#[test]
fn a_cache_only_source_is_checked_for_its_point_count() {
    let kernel = read_only_under_a_cache("body_length", 8).compile().unwrap();
    let data = temporal_scalars(4, 3);
    let inputs = InputData::new()
        .add_scalar("body_length", data.view())
        .unwrap();

    assert!(
        matches!(
            kernel.compute(&inputs, None),
            Err(ComputeError::SourceCardinalityMismatch {
                required: 8,
                actual: 3,
                ..
            })
        ),
        "a source read only inside a cache must still be checked"
    );
}

#[test]
fn a_cache_only_source_computes_when_it_matches() {
    let kernel = read_only_under_a_cache("body_length", 3).compile().unwrap();
    let data = temporal_scalars(4, 3);
    let inputs = InputData::new()
        .add_scalar("body_length", data.view())
        .unwrap();

    let out = kernel.compute(&inputs, None).unwrap();
    assert_eq!(out.shape(), &[4, 6, 1]);
    for t in 0..4 {
        for n in 0..3 {
            assert_eq!(out[[t, n, 0]], data[[t, n]]);
            assert_eq!(out[[t, n + 3, 0]], data[[t, n]]);
        }
    }
}

// =========================================================================
// One source, two widths
// =========================================================================

#[test]
fn a_source_read_at_two_widths_is_refused_at_compile_time() {
    // Nothing binds a source name to one geometry, so an expression can
    // declare the same name twice at different widths. Only one of the two
    // readings can be right about the array supplied for it.
    let flattened = ExprBuilder::<Point>::new("x", 3).flatten();
    let as_scalars = ExprBuilder::<Scalar>::new("x", 3);
    let result = concatenate!(&flattened, &as_scalars).compile();

    let message = format!(
        "{}",
        result.expect_err("a source read at two widths cannot compile")
    );
    assert!(
        message.contains("is declared with 2 value(s) per point in one place and 1 in another"),
        "expected a width-conflict message, got {message}"
    );
    assert!(
        message.contains(CONFLICT_REMEDY),
        "expected the shared remedy, got {message}"
    );
}

#[test]
fn a_source_read_at_two_widths_across_a_cache_is_refused() {
    // The same conflict, with the two readings landing in different
    // bytecodes: one in a cache body, one in the main graph.
    let cached = ExprBuilder::<Scalar>::new("x", 3).cache("cached_x");
    let flattened = ExprBuilder::<Point>::new("x", 3).flatten();
    let result = concatenate!(&cached, &cached_scalar("cached_x", 3), &flattened).compile();

    let message = format!(
        "{}",
        result.expect_err("a source read at two widths cannot compile")
    );
    assert!(
        message.contains("source 'x' is declared with"),
        "expected a width-conflict message, got {message}"
    );
}

// =========================================================================
// One source, two point counts
// =========================================================================

/// The requirement folded for `name`, which must be the sole temporal source.
fn sole_requirement(kernel: &Kernel, name: &str) -> SourceRequirement {
    let bytecode = kernel.bytecode();
    assert_eq!(
        bytecode.source_names(),
        &[name.to_string()],
        "expected one temporal source"
    );
    bytecode.source_requirements()[0].expect("a source the kernel reads has a requirement")
}

#[test]
fn a_selection_demands_the_points_its_source_declares() {
    // The expression names a seven-point body plan and reads two of them. The
    // array it is handed carries the whole plan, not the range it addresses.
    let kernel = ExprBuilder::<Point>::new("pose", 7)
        .select(&[0, 3])
        .unwrap()
        .flatten()
        .compile()
        .unwrap();

    assert_eq!(
        sole_requirement(&kernel, "pose"),
        SourceRequirement {
            cardinality: 7,
            dimensionality: 2,
        }
    );
}

#[test]
fn a_one_point_scalar_source_demands_one_point() {
    let kernel = ExprBuilder::<Scalar>::new("ratio", 1)
        .multiply(2.0)
        .unwrap()
        .compile()
        .unwrap();

    assert_eq!(
        sole_requirement(&kernel, "ratio"),
        SourceRequirement {
            cardinality: 1,
            dimensionality: 1,
        }
    );
}

#[test]
fn two_readings_of_one_declaration_fold_into_one_requirement() {
    let head = ExprBuilder::<Point>::new("pose", 7)
        .select(&[0])
        .unwrap()
        .flatten();
    let tail = ExprBuilder::<Point>::new("pose", 7)
        .select(&[6])
        .unwrap()
        .flatten();
    let kernel = concatenate!(&head, &tail).compile().unwrap();

    assert_eq!(
        sole_requirement(&kernel, "pose"),
        SourceRequirement {
            cardinality: 7,
            dimensionality: 2,
        }
    );
}

#[test]
fn a_source_narrower_than_its_declaration_is_rejected() {
    // Index 3 of a four-point array is not the keypoint index 3 of the seven
    // the expression names.
    let kernel = ExprBuilder::<Point>::new("pose", 7)
        .select(&[0, 3])
        .unwrap()
        .flatten()
        .compile()
        .unwrap();
    let data = Array3::<f64>::zeros((4, 4, 2));
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    assert!(matches!(
        kernel.compute(&inputs, None),
        Err(ComputeError::SourceCardinalityMismatch {
            required: 7,
            actual: 4,
            ..
        })
    ));
}

#[test]
fn a_source_declared_at_two_point_counts_is_refused_at_compile_time() {
    // Nothing binds a source name to one body plan, so an expression can
    // declare the same name at two arities. Only one of the two can be right
    // about the array supplied for it.
    let wide = ExprBuilder::<Point>::new("x", 7).flatten();
    let narrow = ExprBuilder::<Point>::new("x", 4).flatten();
    let result = concatenate!(&wide, &narrow).compile();

    let message = format!(
        "{}",
        result.expect_err("a source declared at two point counts cannot compile")
    );
    assert!(
        message.contains("is declared with 7 point(s) in one place and 4 in another"),
        "expected a point-count conflict message, got {message}"
    );
    assert!(
        message.contains(CONFLICT_REMEDY),
        "expected the shared remedy, got {message}"
    );
}

#[test]
fn a_source_declared_at_two_point_counts_across_a_cache_is_refused() {
    // The same conflict, with the two readings landing in different
    // bytecodes: one in a cache body, one in the main graph.
    let cached = ExprBuilder::<Scalar>::new("x", 7).cache("cached_x");
    let narrow = ExprBuilder::<Scalar>::new("x", 4);
    let result = concatenate!(&cached, &cached_scalar("cached_x", 7), &narrow).compile();

    let message = format!(
        "{}",
        result.expect_err("a source declared at two point counts cannot compile")
    );
    assert!(
        message.contains("is declared with"),
        "expected a point-count conflict message, got {message}"
    );
}

// =========================================================================
// One source, temporal and static
// =========================================================================

/// `InputData` accepts one source per name, temporal or static.
fn assert_refused_as_temporal_and_static(error: impl std::fmt::Display) {
    let message = error.to_string();
    assert!(
        message
            .contains("source 'p' is declared as temporal in one place and as static in another."),
        "expected the temporal and static declarations, got {message}"
    );
    assert!(
        message.contains(CONFLICT_REMEDY),
        "expected the shared remedy, got {message}"
    );
}

#[test]
fn a_source_declared_temporal_and_static_is_refused_at_compile_time() {
    let displacement = ExprBuilder::<Point>::new("p", 2)
        .to(&StaticPoint::new("p", 2), false)
        .unwrap();

    assert_refused_as_temporal_and_static(displacement.compile().unwrap_err());
}

#[test]
fn a_source_declared_temporal_and_static_across_a_cache_is_refused() {
    let cached = ExprBuilder::<Scalar>::new("p", 2).cache("cached_p");
    let scaled = ExprBuilder::<Scalar>::new("q", 2)
        .multiply(&StaticScalar::new("p", 2))
        .unwrap();
    let result = concatenate!(&cached, &cached_scalar("cached_p", 2), &scaled).compile();

    assert_refused_as_temporal_and_static(result.unwrap_err());
}

#[test]
fn a_config_with_a_source_declared_temporal_and_static_does_not_load() {
    let source = "from vassi.postural_features.expressions.temporal import Point\n\
                  from vassi.postural_features.expressions.static import StaticPoint\n\
                  Point(\"p\", 2).to(StaticPoint(\"p\", 2), cross=False).compile()\n";

    assert_refused_as_temporal_and_static(load_config_str(source, "<test>").unwrap_err());
}
