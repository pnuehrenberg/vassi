//! Integration tests for the config file module.

use postural_features::config::{
    ConfigErrorKind, ConfigKernel, load_config_str, validate_config_str,
};
use postural_features::input::InputData;

use approx::assert_relative_eq;
use ndarray::{Array3, array};

mod common;
use common::{compute_one, make_test_data, temporal_kernel};

// =========================================================================
// Import validation
// =========================================================================

#[test]
fn test_empty_config_errors() {
    let result = load_config_str("", "<test>");
    assert!(result.is_err());
    let err = result.unwrap_err();
    assert!(matches!(err.kind, ConfigErrorKind::ImportValidation(_)));
}

#[test]
fn test_wrong_import_module() {
    let result = load_config_str("from os import *\n", "<test>");
    assert!(result.is_err());
    let err = result.unwrap_err();
    assert!(matches!(err.kind, ConfigErrorKind::ImportValidation(_)));
}

#[test]
fn test_targeted_import_works() {
    let src = r#"from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import distance
pose = Point("pose", 4)
a = pose.select([0, 1])
b = pose.select([2, 3])
distance(a, b, cross=False).compile()
"#;
    let k = temporal_kernel(src);
    assert_eq!(k.num_features(), 2);
}

#[test]
fn test_targeted_import_unknown_name() {
    let result = load_config_str(
        "from vassi.postural_features.expressions.temporal import Point, Nonexistent\n",
        "<test>",
    );
    assert!(result.is_err());
    let err = result.unwrap_err();
    assert!(matches!(err.kind, ConfigErrorKind::ImportValidation(_)));
}

#[test]
fn test_targeted_import_alias_rejected() {
    let result = load_config_str(
        "from vassi.postural_features.expressions.temporal import Point as P\n",
        "<test>",
    );
    assert!(result.is_err());
    let err = result.unwrap_err();
    assert!(matches!(err.kind, ConfigErrorKind::ImportValidation(_)));
}

#[test]
fn test_targeted_import_missing_name_errors_at_use() {
    // Import only Point, then try to use distance (not imported)
    let src = r#"from vassi.postural_features.expressions.temporal import Point
pose = Point("pose", 4)
a = pose.select([0, 1])
b = pose.select([2, 3])
distance(a, b, cross=False).compile()
"#;
    let result = load_config_str(src, "<test>");
    assert!(result.is_err());
    let err = result.unwrap_err();
    assert!(matches!(
        err.kind,
        ConfigErrorKind::UndefinedVariable { .. }
    ));
}

#[test]
fn test_import_not_first() {
    let result = load_config_str(
        "x = 1\nfrom vassi.postural_features.expressions.temporal import Point\n",
        "<test>",
    );
    assert!(result.is_err());
}

#[test]
fn test_star_import_rejected() {
    let src = "from vassi.postural_features.expressions.temporal import *\n";
    let result = load_config_str(src, "<test>");
    assert!(result.is_err());
    let err = result.unwrap_err();
    assert!(matches!(err.kind, ConfigErrorKind::ImportValidation(_)));
    assert!(err.to_string().contains("star imports"));
}

#[test]
fn test_configure_module_rejected() {
    let src = "from vassi.postural_features.configure import Point\n";
    let result = load_config_str(src, "<test>");
    assert!(result.is_err());
    let err = result.unwrap_err();
    assert!(matches!(err.kind, ConfigErrorKind::ImportValidation(_)));
    assert!(err.to_string().contains("unknown module"));
}

#[test]
fn test_multi_import_works() {
    let src = r#"from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import distance
pose = Point("pose", 4)
a = pose.select([0, 1])
b = pose.select([2, 3])
distance(a, b, cross=False).compile()
"#;
    let k = temporal_kernel(src);
    assert_eq!(k.num_features(), 2);
}

// =========================================================================
// Forbidden syntax
// =========================================================================

#[test]
fn test_if_statement_rejected() {
    let src = "from vassi.postural_features.expressions.temporal import Point\nif True:\n  pass\n";
    let result = load_config_str(src, "<test>");
    assert!(result.is_err());
    let err = result.unwrap_err();
    assert!(matches!(err.kind, ConfigErrorKind::UnsupportedSyntax(_)));
    assert!(err.to_string().contains("if"));
}

#[test]
fn test_for_loop_rejected() {
    let src =
        "from vassi.postural_features.expressions.temporal import Point\nfor i in [1]:\n  pass\n";
    let result = load_config_str(src, "<test>");
    assert!(result.is_err());
    let err = result.unwrap_err();
    assert!(matches!(err.kind, ConfigErrorKind::UnsupportedSyntax(_)));
}

#[test]
fn test_def_rejected() {
    let src =
        "from vassi.postural_features.expressions.temporal import Point\ndef foo():\n  pass\n";
    let result = load_config_str(src, "<test>");
    assert!(result.is_err());
}

#[test]
fn test_class_rejected() {
    let src =
        "from vassi.postural_features.expressions.temporal import Point\nclass Foo:\n  pass\n";
    let result = load_config_str(src, "<test>");
    assert!(result.is_err());
}

#[test]
fn test_operators_rejected() {
    let src = "from vassi.postural_features.expressions.temporal import Point\nx = 1 + 2\n";
    let result = load_config_str(src, "<test>");
    assert!(result.is_err());
    let err = result.unwrap_err();
    assert!(err.to_string().contains("operator"));
}

#[test]
fn test_augmented_assignment_rejected() {
    let src = "from vassi.postural_features.expressions.temporal import Point\nx = Point(\"p\", 3)\nx += 1\n";
    let result = load_config_str(src, "<test>");
    assert!(result.is_err());
}

#[test]
fn test_builtin_reassignment_rejected() {
    let src = "from vassi.postural_features.expressions.temporal import Point\nPoint = 42\n";
    let result = load_config_str(src, "<test>");
    assert!(result.is_err());
    let err = result.unwrap_err();
    assert!(matches!(err.kind, ConfigErrorKind::BuiltinReassignment(_)));
}

// =========================================================================
// Missing/multiple compile
// =========================================================================

#[test]
fn test_missing_compile() {
    let src = "from vassi.postural_features.expressions.temporal import Point\npose = Point(\"pose\", 3)\n";
    let result = load_config_str(src, "<test>");
    assert!(result.is_err());
    let err = result.unwrap_err();
    assert!(matches!(err.kind, ConfigErrorKind::MissingCompile));
}

#[test]
fn test_multiple_compile() {
    let src = r#"from vassi.postural_features.expressions.temporal import Point
pose = Point("pose", 3)
target = Point("target", 1)
pose.to(target, cross=True).magnitude().compile()
pose.to(target, cross=True).magnitude().compile()
"#;
    let result = load_config_str(src, "<test>");
    assert!(result.is_err(), "expected error, got {result:?}");
    let err = result.unwrap_err();
    assert!(
        matches!(err.kind, ConfigErrorKind::MultipleCompile { .. }),
        "expected MultipleCompile, got: {err}"
    );
}

// =========================================================================
// Undefined variable
// =========================================================================

#[test]
fn test_undefined_variable() {
    let src = r#"from vassi.postural_features.expressions.temporal import Point
x = undefined_var
"#;
    let result = load_config_str(src, "<test>");
    assert!(result.is_err());
    let err = result.unwrap_err();
    assert!(matches!(
        err.kind,
        ConfigErrorKind::UndefinedVariable { .. }
    ));
}

#[test]
fn test_undefined_variable_with_suggestion() {
    let src = r#"from vassi.postural_features.expressions.temporal import Point
pose = Pont("pose", 3)
"#;
    let result = load_config_str(src, "<test>");
    assert!(result.is_err());
    let err = result.unwrap_err();
    match &err.kind {
        ConfigErrorKind::UndefinedVariable { hint, .. } => {
            assert_eq!(hint.as_deref(), Some("did you mean 'Point'?"));
        }
        _ => panic!("expected UndefinedVariable, got {:?}", err.kind),
    }
}

// =========================================================================
// Basic construction and compilation
// =========================================================================

#[test]
fn test_basic_point_to_magnitude_compile() {
    let src = r#"from vassi.postural_features.expressions.temporal import Point
pose = Point("pose", 3)
target = Point("target", 1)
pose.to(target, cross=True).magnitude().compile()
"#;
    let k = temporal_kernel(src);
    assert_eq!(k.num_features(), 3);
    assert_eq!(k.dimensionality(), 1);
}

#[test]
fn test_static_kernel() {
    let src = r#"from vassi.postural_features.expressions.static import StaticPoint
from vassi.postural_features.common import distance
ref_pts = StaticPoint("skeleton", 3)
a = ref_pts.select([0])
b = ref_pts.select([1])
distance(a, b, cross=False).compile()
"#;
    let kernel = load_config_str(src, "<test>").unwrap();
    assert!(matches!(kernel, ConfigKernel::Static(_)));
}

#[test]
fn test_layout_construction() {
    let src = r#"from vassi.postural_features import Layout
from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import distance
body = Layout().entry("nose").entry("left_eye").entry("right_eye")
pose = Point("pose", body)
nose = pose.select(["nose"])
eyes = pose.select(["left_eye", "right_eye"])
distance(nose, eyes, cross=True).compile()
"#;
    let k = temporal_kernel(src);
    assert_eq!(k.num_features(), 2);
}

#[test]
fn test_select_rejects_a_list_mixing_positions_and_names() {
    for indices in [r#"[0, "right_eye"]"#, r#"["nose", 2]"#] {
        let src = format!(
            r#"from vassi.postural_features import Layout
from vassi.postural_features.expressions.temporal import Point
body = Layout().entry("nose").entry("left_eye").entry("right_eye")
Point("pose", body).select({indices}).flatten().compile()
"#
        );
        let err = load_config_str(&src, "<test>").unwrap_err();
        assert!(
            err.to_string()
                .contains("select indices must be all integers or all names, got both"),
            "unexpected rejection for {indices}: {err}"
        );
    }
}

#[test]
fn test_scalar_constant() {
    let src = r#"from vassi.postural_features.expressions.temporal import Point
pose = Point("pose", 3)
target = Point("target", 1)
d = pose.to(target, cross=True).magnitude()
d.multiply(2.0).compile()
"#;
    let k = temporal_kernel(src);
    assert_eq!(k.num_features(), 3);
}

// =========================================================================
// Speed / velocity with windows
// =========================================================================

#[test]
fn test_speed_function() {
    let src = r#"from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import speed
pose = Point("pose", 5)
speed(pose, windows=[-3], fill="edge", cross=False).compile()
"#;
    let k = temporal_kernel(src);
    assert_eq!(k.num_features(), 5);
    assert_eq!(k.dimensionality(), 1);
}

#[test]
fn test_velocity_function() {
    let src = r#"from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import velocity
pose = Point("pose", 3)
velocity(pose, windows=[-3], fill="edge", cross=False).compile()
"#;
    let k = temporal_kernel(src);
    assert_eq!(k.num_features(), 3);
    assert_eq!(k.dimensionality(), 2);
}

// =========================================================================
// Concatenation
// =========================================================================

#[test]
fn test_concatenate_function() {
    let src = r#"from vassi.postural_features import concatenate
from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import speed
pose = Point("pose", 5)
target = Point("target", 1)
d = pose.to(target, cross=True).magnitude()
spd = speed(pose.select([0, 1, 2]), windows=[-3], fill="edge", cross=False)
concatenate([d, spd]).compile()
"#;
    let k = temporal_kernel(src);
    assert_eq!(k.num_features(), 8); // 5 distances + 3 speeds
}

#[test]
fn test_concatenate_rejects_shifted_mix() {
    // .shift() works on a Scalar, so b.flatten().shift([1]) is a valid
    // shifted Scalar. Mixing that with an unshifted Scalar (a.flatten())
    // must be rejected by concatenate() itself, even though
    // finalize_shift+compile would otherwise succeed on the combined
    // HasShift result.
    let src = r#"from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features import concatenate
a = Point("a", 2)
b = Point("b", 2)
concatenate([a.flatten(), b.flatten().shift([1], cross=False)]).finalize_shift("edge").compile()
"#;
    let result = load_config_str(src, "<test>");
    assert!(
        result.is_err(),
        "expected config to reject mixing shifted+unshifted in concatenate()"
    );
    let err = result.unwrap_err();
    let msg = format!("{err:?}");
    assert!(
        msg.to_lowercase().contains("mix") || msg.contains("shifted and unshifted"),
        "expected mix-rejection error from concatenate(), got: {msg}. \
         (If this matches 'cannot compile shifted' or similar, the test \
         is accidentally triggered by a downstream error and the fix is \
         not actually in the concatenate call path.)"
    );
}

#[test]
fn test_concatenate_rejects_a_shifted_item_beside_a_static_one_or_a_number() {
    for other in ["StaticScalar(\"scale\", 1)", "2.0", "2", "Scalar(\"t\", 1)"] {
        for items in [format!("shifted, {other}"), format!("{other}, shifted")] {
            let source = format!(
                "from vassi.postural_features import concatenate\n\
                 from vassi.postural_features.expressions.static import StaticScalar\n\
                 from vassi.postural_features.expressions.temporal import Scalar\n\
                 shifted = Scalar(\"s\", 2).shift([1], cross=False)\n\
                 concatenate([{items}]).finalize_shift(\"edge\").compile()\n"
            );
            let message = load_config_str(&source, "<test>")
                .err()
                .unwrap_or_else(|| panic!("[{items}] compiles"))
                .to_string();
            assert!(message.contains("mix"), "[{items}]: {message}");
        }
    }
}

#[test]
fn test_method_concatenate_rejects_shifted_mix() {
    // Same drift via the .concatenate() method path.
    let src = r#"from vassi.postural_features.expressions.temporal import Point
a = Point("a", 2)
b = Point("b", 2)
a.flatten().concatenate(b.flatten().shift([1], cross=False)).finalize_shift("edge").compile()
"#;
    let result = load_config_str(src, "<test>");
    assert!(
        result.is_err(),
        "expected .concatenate() method to reject shifted+unshifted mix"
    );
}

// =========================================================================
// Validate config
// =========================================================================

#[test]
fn test_validate_config() {
    let src = r#"from vassi.postural_features.expressions.temporal import Point
pose = Point("pose", 3)
target = Point("target", 1)
pose.to(target, cross=True).magnitude().compile()
"#;
    let info = validate_config_str(src, "<test>").unwrap();
    assert_eq!(info.num_features, 3);
    assert_eq!(info.dimensionality, 1);
    assert!(!info.is_static);
    assert!(info.required_sources.contains(&"pose".to_string()));
    assert!(info.required_sources.contains(&"target".to_string()));
}

// =========================================================================
// End-to-end compute
// =========================================================================

#[test]
fn test_end_to_end_compute() {
    let src = r#"from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import distance
pose = Point("pose", 4)
a = pose.select([0, 1])
b = pose.select([2, 3])
distance(a, b, cross=False).compile()
"#;
    let data = Array3::from_shape_fn((10, 4, 2), |(t, n, c)| (t * 10 + n * 2 + c) as f64);
    let result = compute_one(&temporal_kernel(src), "pose", data.view());
    assert_eq!(result.shape(), &[10, 2, 1]);
}

#[test]
fn test_end_to_end_static_compute() {
    let src = r#"from vassi.postural_features.expressions.static import StaticPoint
from vassi.postural_features.common import distance
pts = StaticPoint("pts", 3)
a = pts.select([0])
b = pts.select([1])
distance(a, b, cross=False).compile()
"#;
    let kernel = load_config_str(src, "<test>").unwrap();
    match kernel {
        ConfigKernel::Static(k) => {
            let data = ndarray::array![[0.0, 0.0], [3.0, 4.0], [1.0, 1.0]];
            let inputs = InputData::new().add_static("pts", data.view()).unwrap();
            let result = k.compute(&inputs).unwrap();
            assert_eq!(result.shape(), &[1, 1]);
            // distance between (0,0) and (3,4) = 5.0
            assert!((result[[0, 0]] - 5.0).abs() < 1e-10);
        }
        ConfigKernel::Temporal(_) => panic!("expected Static kernel"),
    }
}

// =========================================================================
// Type mismatch errors
// =========================================================================

// =========================================================================
// Attribute / property / method dispatch errors
// =========================================================================

#[test]
fn test_method_accessed_as_attribute_hints_parens() {
    // `seg.direction` is a method (chainable expression construction).
    // Attribute access should explain it's a method.
    let src = r#"from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import segment
pose = Point("pose", 3)
seg = segment(pose.select([0]), pose.select([1]), cross=False)
seg.direction.compile()
"#;
    let result = load_config_str(src, "<test>");
    let err = result.unwrap_err().to_string();
    assert!(err.contains("method"), "expected 'method' in: {err}");
    assert!(
        err.contains("write .direction() with parentheses"),
        "expected paren hint in: {err}"
    );
}

#[test]
fn test_property_called_with_parens_hints_no_parens() {
    // `seg.cardinality` is a property. Calling it should explain the
    // property form symmetric to the attribute-on-method hint.
    let src = r#"from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import segment
pose = Point("pose", 3)
seg = segment(pose.select([0]), pose.select([1]), cross=False)
n = seg.cardinality()
"#;
    let result = load_config_str(src, "<test>");
    let err = result.unwrap_err().to_string();
    assert!(err.contains("property"), "expected 'property' in: {err}");
    assert!(
        err.contains("without parentheses"),
        "expected no-parens hint in: {err}"
    );
}

#[test]
fn test_attribute_on_non_dispatchable_receiver_errors() {
    // Int has no dispatched attribute surface; the error should name
    // what was attempted and the receiver type, not just bail.
    let src = r#"from vassi.postural_features.expressions.temporal import Point
pose = Point("pose", 3)
n = 5
y = n.foo
"#;
    let result = load_config_str(src, "<test>");
    let err = result.unwrap_err().to_string();
    assert!(
        err.contains("read attribute") && err.contains("foo"),
        "expected attribute-on-int error in: {err}"
    );
}

#[test]
fn test_unknown_attribute_errors() {
    // Segment has no attribute `wibble` — neither method nor property.
    let src = r#"from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import segment
pose = Point("pose", 3)
seg = segment(pose.select([0]), pose.select([1]), cross=False)
x = seg.wibble
"#;
    let result = load_config_str(src, "<test>");
    let err = result.unwrap_err().to_string();
    assert!(
        err.contains("no attribute") && err.contains("wibble"),
        "expected unknown-attribute error in: {err}"
    );
}

#[test]
fn test_magnitude_on_point_errors() {
    let src = r#"from vassi.postural_features.expressions.temporal import Point
pose = Point("pose", 3)
pose.magnitude().compile()
"#;
    let result = load_config_str(src, "<test>");
    assert!(result.is_err());
    assert!(result.unwrap_err().to_string().contains("magnitude"));
}

#[test]
fn test_shift_on_static_errors() {
    let src = r#"from vassi.postural_features.expressions.static import StaticPoint
pts = StaticPoint("pts", 3)
pts.shift([-1], cross=False).compile()
"#;
    let result = load_config_str(src, "<test>");
    assert!(result.is_err());
    assert!(result.unwrap_err().to_string().contains("temporal"));
}

// =========================================================================
// Segment, angle, clamped_projection, segment_distance
// =========================================================================

#[test]
fn test_segment_function() {
    let src = r#"from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import segment
pose = Point("pose", 4)
seg = segment(pose.select([0]), pose.select([1]), cross=False)
seg.magnitude().compile()
"#;
    let k = temporal_kernel(src);
    assert_eq!(k.num_features(), 1);
    assert_eq!(k.dimensionality(), 1);
}

#[test]
fn test_angle_function() {
    let src = r#"from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import angle, segment
pose = Point("pose", 5)
s1 = segment(pose.select([0]), pose.select([1]), cross=False)
s2 = segment(pose.select([1]), pose.select([2]), cross=False)
angle(s1.direction(), s2.direction(), cross=False).compile()
"#;
    let k = temporal_kernel(src);
    assert_eq!(k.num_features(), 1);
    assert_eq!(k.dimensionality(), 1);
}

#[test]
fn test_alignment_method() {
    let src = r#"from vassi.postural_features.expressions.temporal import Point
pose = Point("pose", 5)
v1 = pose.select([0]).to(pose.select([1]), cross=False)
v2 = pose.select([0]).to(pose.select([2]), cross=False)
v1.alignment(v2, cross=False).compile()
"#;
    let k = temporal_kernel(src);
    assert_eq!(k.num_features(), 1);
    assert_eq!(k.dimensionality(), 1);
}

// =========================================================================
// Caching
// =========================================================================

#[test]
fn test_cache_and_cache_load() {
    let src = r#"from vassi.postural_features.expressions.temporal import Point, cached_scalar
pose = Point("pose", 3)
target = Point("target", 1)
d = pose.to(target, cross=True).magnitude().cache("distances")
mean_d = cached_scalar("distances", 3).mean()
d.divide(mean_d, cross=True).compile()
"#;
    let k = temporal_kernel(src);
    assert_eq!(k.num_features(), 3);
}

// =========================================================================
// Define
// =========================================================================

#[test]
fn test_define_preserves_type() {
    let src = r#"from vassi.postural_features.expressions.temporal import Point
pose = Point("pose", 3)
target = Point("target", 1)
d = pose.to(target, cross=True).magnitude().define("my_distance")
d.compile()
"#;
    let _kernel = load_config_str(src, "<test>").unwrap();
    let info = validate_config_str(
        r#"from vassi.postural_features.expressions.temporal import Point
pose = Point("pose", 3)
target = Point("target", 1)
d = pose.to(target, cross=True).magnitude().define("my_distance")
d.compile()
"#,
        "<test>",
    )
    .unwrap();
    assert_eq!(info.names.len(), 3);
    assert!(info.names[0].starts_with("my_distance("));
}

// =========================================================================
// Complex example
// =========================================================================

#[test]
fn test_complex_feature_engineering() {
    let src = r#"from vassi.postural_features import concatenate
from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import segment, speed
pose = Point("pose", 33)
hip = pose.select([0])
knee = pose.select([1])
ankle = pose.select([2])

upper_leg = segment(hip, knee, cross=False)
lower_leg = segment(knee, ankle, cross=False)
knee_angle = upper_leg.direction().angle(lower_leg.direction(), cross=False).define("knee_angle")
leg_length = upper_leg.magnitude().add(lower_leg.magnitude(), cross=False).define("leg_length")

joint_speed = speed(pose.select([0, 1, 2]), windows=[-3], fill="edge", cross=False)

concatenate([knee_angle, leg_length, joint_speed]).compile()
"#;
    let k = temporal_kernel(src);
    // 1 knee_angle + 1 leg_length + 3 speeds = 5
    assert_eq!(k.num_features(), 5);
    assert_eq!(k.dimensionality(), 1);
}

// =========================================================================
// Mixed temporal/static
// =========================================================================

#[test]
fn test_mixed_temporal_static() {
    let src = r#"from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.expressions.static import StaticPoint
pose = Point("pose", 3)
ref_pt = StaticPoint("reference", 1)
d = pose.to(ref_pt, cross=True).magnitude()
d.compile()
"#;
    assert_eq!(temporal_kernel(src).num_features(), 3);
}

// =========================================================================
// Flatten
// =========================================================================

#[test]
fn test_flatten_point() {
    let src = r#"from vassi.postural_features.expressions.temporal import Point
pose = Point("pose", 3)
pose.flatten().compile()
"#;
    let k = temporal_kernel(src);
    assert_eq!(k.num_features(), 6); // 3 points * 2 coords
    assert_eq!(k.dimensionality(), 1);
}

/// A scalar has one value per position already, so its `flatten` is the
/// no-op the binding of the same name is.
#[test]
fn test_flatten_scalar_leaves_the_feature_axis_alone() {
    let src = r#"from vassi.postural_features.expressions.temporal import Scalar
Scalar("length", 3).flatten().compile()
"#;
    let k = temporal_kernel(src);
    assert_eq!(k.num_features(), 3);
    assert_eq!(k.dimensionality(), 1);
}

#[test]
fn test_flatten_static_scalar_leaves_the_feature_axis_alone() {
    let src = r#"from vassi.postural_features.expressions.static import StaticScalar
StaticScalar("size", 3).flatten().compile()
"#;
    let kernel = load_config_str(src, "<test>").unwrap();
    match &kernel {
        ConfigKernel::Static(k) => {
            assert_eq!(k.num_features(), 3);
            assert_eq!(k.dimensionality(), 1);
        }
        ConfigKernel::Temporal(_) => panic!("expected Static kernel"),
    }
}

// =========================================================================
// Scalar reductions
// =========================================================================

#[test]
fn test_scalar_reduce_min() {
    let src = r#"from vassi.postural_features.expressions.temporal import Point
pose = Point("pose", 5)
target = Point("target", 1)
d = pose.to(target, cross=True).magnitude()
d.min().compile()
"#;
    let k = temporal_kernel(src);
    assert_eq!(k.num_features(), 1);
}

// =========================================================================
// Absolute
// =========================================================================

#[test]
fn test_min_max_take_the_exclude_nan_flag() {
    // Feature 0 of "a" is NaN. The default drops it, exclude_nan=False keeps it.
    let src = r#"from vassi.postural_features.expressions.temporal import Scalar
a = Scalar("a", 2)
b = Scalar("b", 2)
a.min(b, cross=False).concatenate(a.min(b, cross=False, exclude_nan=False)).compile()
"#;
    let k = temporal_kernel(src);
    let a = array![[f64::NAN, 3.0]];
    let b = array![[1.0, 5.0]];
    let inputs = InputData::new()
        .add_scalar("a", a.view())
        .unwrap()
        .add_scalar("b", b.view())
        .unwrap();
    // The two halves are the same subexpression under different flags
    // and must stay apart, in value and in name.
    let names = k.names(Some(0), 4, 4).unwrap();
    assert_ne!(names[0], names[2], "the two forms share a feature name");
    let result = k.compute(&inputs, None).unwrap();
    assert_eq!(result[[0, 0, 0]], 1.0);
    assert!(result[[0, 2, 0]].is_nan());
}

#[test]
fn test_mean_rejects_the_exclude_nan_flag() {
    let src = r#"from vassi.postural_features.expressions.temporal import Scalar
Scalar("a", 2).mean(exclude_nan=False).compile()
"#;
    let err = load_config_str(src, "<test>").unwrap_err();
    assert!(
        err.to_string().contains("exclude_nan"),
        "unexpected error: {err}"
    );
}

#[test]
fn test_absolute_all() {
    let src = r#"from vassi.postural_features.expressions.temporal import Point
pose = Point("pose", 3)
target = Point("target", 1)
d = pose.to(target, cross=True).magnitude()
d.absolute().compile()
"#;
    let k = temporal_kernel(src);
    assert_eq!(k.num_features(), 3);
}

#[test]
fn test_absolute_selective() {
    let src = r#"from vassi.postural_features.expressions.temporal import Point
pose = Point("pose", 3)
target = Point("target", 1)
d = pose.to(target, cross=True).magnitude()
d.absolute(indices=[0, 2]).compile()
"#;
    let k = temporal_kernel(src);
    assert_eq!(k.num_features(), 3);
}

#[test]
fn test_absolute_positional_indices() {
    // PyO3 signature: absolute(indices=None, *, dim=0)
    // Positional indices should work, as should kwarg indices, as should
    // no-arg.
    let src = r#"from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import distance
a = Point("a", 3)
b = Point("b", 3)
distance(a, b, cross=False).absolute([0, 1]).compile()
"#;
    let k = temporal_kernel(src);
    assert_eq!(k.num_features(), 3);
}

#[test]
fn test_fill_non_finite_replaces_a_degenerate_projection() {
    let src = r#"from vassi.postural_features.expressions.temporal import Point
pose = Point("pose", 2)
target = pose.select([0]).to(pose.select([1]), cross=False)
onto = pose.select([0]).to(pose.select([0]), cross=False)
target.project_scalar(onto, cross=False).fill_non_finite(0.0).compile()
"#;
    let data = array![[[0.0, 0.0], [3.0, 4.0]]];
    let result = compute_one(&temporal_kernel(src), "pose", data.view());
    assert_eq!(result[[0, 0, 0]], 0.0);
}

#[test]
fn test_fill_non_finite_rejects_a_non_finite_value() {
    // 1e400 overflows the float literal to inf, the only non-finite value the
    // config syntax can express.
    let src = r#"from vassi.postural_features.expressions.temporal import Point
pose = Point("pose", 2)
pose.fill_non_finite(1e400).compile()
"#;
    let err = load_config_str(src, "<test>").unwrap_err();
    assert!(
        matches!(err.kind, ConfigErrorKind::ArgumentError(_)),
        "unexpected error: {err:?}"
    );
    assert!(err.to_string().contains("finite"), "unexpected: {err}");
}

#[test]
fn test_absolute_no_args() {
    let src = r#"from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import distance
a = Point("a", 3)
b = Point("b", 3)
distance(a, b, cross=False).absolute().compile()
"#;
    let k = temporal_kernel(src);
    assert_eq!(k.num_features(), 3);
}

// =========================================================================
// Comments are fine
// =========================================================================

#[test]
fn test_comments_allowed() {
    let src = r#"from vassi.postural_features.expressions.temporal import Point
# This is a comment
pose = Point("pose", 3)  # inline comment
target = Point("target", 1)
# Another comment
pose.to(target, cross=True).magnitude().compile()
"#;
    let _kernel = load_config_str(src, "<test>").unwrap();
}

// =========================================================================
// Cross kwarg rejection on float operand in reduce ops
// =========================================================================

#[test]
fn test_reduce_cross_forbidden_with_float() {
    // cross= must be rejected when the operand is a float literal
    let src = r#"from vassi.postural_features.expressions.temporal import Point
pose = Point("pose", 3)
target = Point("target", 1)
d = pose.to(target, cross=True).magnitude()
d.min(2.0, cross=True).compile()
"#;
    let result = load_config_str(src, "<test>");
    assert!(
        result.is_err(),
        "expected error for cross= with float argument"
    );
    assert!(
        result
            .unwrap_err()
            .to_string()
            .contains("unexpected keyword argument")
    );
}

// =========================================================================
// clamped_projection
// =========================================================================

#[test]
fn test_clamped_projection_function() {
    let src = r#"from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import segment, clamped_projection
pose = Point("pose", 4)
v1 = segment(pose.select([0]), pose.select([1]), cross=False).direction()
v2 = segment(pose.select([2]), pose.select([3]), cross=False).direction()
clamped_projection(v1, v2, cross=False).compile()
"#;
    let k = temporal_kernel(src);
    assert_eq!(k.num_features(), 1);
    assert_eq!(k.dimensionality(), 1);
}

// =========================================================================
// project and project_scalar methods
// =========================================================================

#[test]
fn test_vector_project() {
    let src = r#"from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import segment
pose = Point("pose", 4)
v1 = segment(pose.select([0]), pose.select([1]), cross=False).direction()
v2 = segment(pose.select([2]), pose.select([3]), cross=False).direction()
v1.project(v2, cross=False).magnitude().compile()
"#;
    let k = temporal_kernel(src);
    assert_eq!(k.num_features(), 1);
    assert_eq!(k.dimensionality(), 1);
}

#[test]
fn test_vector_project_scalar() {
    let src = r#"from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import segment
pose = Point("pose", 4)
v1 = segment(pose.select([0]), pose.select([1]), cross=False).direction()
v2 = segment(pose.select([2]), pose.select([3]), cross=False).direction()
v1.project_scalar(v2, cross=False).compile()
"#;
    let k = temporal_kernel(src);
    assert_eq!(k.num_features(), 1);
    assert_eq!(k.dimensionality(), 1);
}

// =========================================================================
// StaticScalar.constant
// =========================================================================

#[test]
fn test_scalar_constant_explicit() {
    let src = r#"from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.expressions.static import StaticScalar
pose = Point("pose", 3)
target = Point("target", 1)
d = pose.to(target, cross=True).magnitude()
c = StaticScalar.constant([2.5])
d.multiply(c, cross=True).compile()
"#;
    let k = temporal_kernel(src);
    assert_eq!(k.num_features(), 3);
}

#[test]
fn test_static_scalar_constant() {
    let src = r#"from vassi.postural_features.expressions.static import StaticPoint, StaticScalar
from vassi.postural_features.common import distance
pts = StaticPoint("pts", 3)
a = pts.select([0])
b = pts.select([1])
d = distance(a, b, cross=False)
c = StaticScalar.constant([10.0])
d.divide(c, cross=True).compile()
"#;
    let kernel = load_config_str(src, "<test>").unwrap();
    assert!(matches!(kernel, ConfigKernel::Static(_)));
}

#[test]
fn test_static_scalar_constant_multi() {
    let src = r#"from vassi.postural_features.expressions.static import StaticPoint, StaticScalar
from vassi.postural_features.common import distance
pts = StaticPoint("pts", 3)
a = pts.select([0])
b = pts.select([1])
d = distance(a, b, cross=False)
c = StaticScalar.constant([10.0, 20.0])
d.concatenate(c).compile()
"#;
    let kernel = load_config_str(src, "<test>").unwrap();
    assert!(matches!(kernel, ConfigKernel::Static(_)));
}

#[test]
fn test_static_scalar_constant_bare_float_rejected() {
    let src = r#"from vassi.postural_features.expressions.static import StaticScalar
c = StaticScalar.constant(10.0)
c.compile()
"#;
    let err = load_config_str(src, "<test>").unwrap_err();
    assert!(err.to_string().contains("list"));
}

// =========================================================================
// divide_dt
// =========================================================================

#[test]
fn test_divide_dt() {
    let src = r#"from vassi.postural_features.expressions.temporal import Point
pose = Point("pose", 3)
shifted = pose.shift([-1], cross=False)
disp = shifted.to(pose, cross=False)
vel = disp.divide_dt().finalize_shift("edge")
vel.magnitude().compile()
"#;
    let k = temporal_kernel(src);
    assert_eq!(k.num_features(), 3);
    assert_eq!(k.dimensionality(), 1);
}

// =========================================================================
// finalize_shift
// =========================================================================

#[test]
fn test_finalize_shift_with_constant_fill() {
    let src = r#"from vassi.postural_features.expressions.temporal import Point
pose = Point("pose", 3)
shifted = pose.shift([-1], cross=False)
disp = shifted.to(pose, cross=False)
disp.finalize_shift(0.0).magnitude().compile()
"#;
    let k = temporal_kernel(src);
    assert_eq!(k.num_features(), 3);
}

#[test]
fn test_finalize_shift_rejects_a_fill_string_other_than_edge() {
    for spelling in ["nan", "inf"] {
        let src = format!(
            "from vassi.postural_features.expressions.temporal import Point\n\
             pose = Point(\"pose\", 3)\n\
             shifted = pose.shift([-1], cross=False)\n\
             disp = shifted.to(pose, cross=False)\n\
             disp.finalize_shift(\"{spelling}\").magnitude().compile()\n"
        );
        let err = load_config_str(&src, "<test>")
            .expect_err(&format!("\"{spelling}\" is not a fill spelling"));
        let ConfigErrorKind::ArgumentError(msg) = &err.kind else {
            panic!("expected an argument error, got {:?}", err.kind);
        };
        assert_eq!(
            msg,
            &format!("fill must be \"edge\" or a float, got '{spelling}'")
        );
    }
}

// =========================================================================
// sum reduction
// =========================================================================

#[test]
fn test_scalar_reduce_sum() {
    let src = r#"from vassi.postural_features.expressions.temporal import Point
pose = Point("pose", 5)
target = Point("target", 1)
d = pose.to(target, cross=True).magnitude()
d.sum().compile()
"#;
    let k = temporal_kernel(src);
    assert_eq!(k.num_features(), 1);
}

// =========================================================================
// Vector arithmetic
// =========================================================================

#[test]
fn test_vector_add() {
    let src = r#"from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import segment
pose = Point("pose", 4)
v1 = segment(pose.select([0]), pose.select([1]), cross=False).direction()
v2 = segment(pose.select([2]), pose.select([3]), cross=False).direction()
v1.add(v2, cross=False).magnitude().compile()
"#;
    let k = temporal_kernel(src);
    assert_eq!(k.num_features(), 1);
    assert_eq!(k.dimensionality(), 1);
}

#[test]
fn test_vector_subtract() {
    let src = r#"from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import segment
pose = Point("pose", 4)
v1 = segment(pose.select([0]), pose.select([1]), cross=False).direction()
v2 = segment(pose.select([2]), pose.select([3]), cross=False).direction()
v1.subtract(v2, cross=False).magnitude().compile()
"#;
    let k = temporal_kernel(src);
    assert_eq!(k.num_features(), 1);
    assert_eq!(k.dimensionality(), 1);
}

#[test]
fn test_vector_multiply_scalar() {
    let src = r#"from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import segment
pose = Point("pose", 4)
v = segment(pose.select([0]), pose.select([1]), cross=False).direction()
v.multiply(2.0).magnitude().compile()
"#;
    let k = temporal_kernel(src);
    assert_eq!(k.num_features(), 1);
    assert_eq!(k.dimensionality(), 1);
}

// =========================================================================
// negative/zero cardinality rejection
// =========================================================================

#[test]
fn test_zero_cardinality_rejected() {
    let src = r#"from vassi.postural_features.expressions.temporal import Point
pose = Point("pose", 0)
pose.compile()
"#;
    let result = load_config_str(src, "<test>");
    assert!(result.is_err());
    assert!(result.unwrap_err().to_string().contains("cardinality"));
}

#[test]
fn test_negative_cardinality_rejected() {
    let src = r#"from vassi.postural_features.expressions.temporal import Point
pose = Point("pose", -1)
pose.compile()
"#;
    let result = load_config_str(src, "<test>");
    assert!(result.is_err());
}

// =========================================================================
// segment_distance
// =========================================================================

#[test]
fn test_segment_distance_measures_to_the_nearest_position_on_the_segment() {
    // The segment runs from (0,0) to (4,0) and the point sits at (2,3), so the
    // closest position on the segment is (2,0) and the distance is 3.0. The
    // clamped projection this rests on divides by the squared segment length,
    // which the raw displacement supplies.
    let src = r#"from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import segment, segment_distance
pose = Point("pose", 3)
pt = pose.select([2])
seg = segment(pose.select([0]), pose.select([1]), cross=False)
segment_distance(pt, seg, cross=False).compile()
"#;
    let k = temporal_kernel(src);
    assert_eq!(k.num_features(), 1);
    assert_eq!(k.dimensionality(), 1);

    let data = array![[[0.0, 0.0], [4.0, 0.0], [2.0, 3.0]]];
    let result = compute_one(&k, "pose", data.view());
    assert_relative_eq!(result[[0, 0, 0]], 3.0, epsilon = 1e-10);
}

// =========================================================================
// reduce ops require cross with expression arg
// =========================================================================

#[test]
fn test_reduce_cross_required_with_expression() {
    // cross= must be required when the operand is an expression
    let src = r#"from vassi.postural_features.expressions.temporal import Point
pose = Point("pose", 3)
target = Point("target", 1)
d1 = pose.to(target, cross=True).magnitude()
d2 = pose.to(target, cross=True).magnitude()
d1.min(d2).compile()
"#;
    let result = load_config_str(src, "<test>");
    assert!(
        result.is_err(),
        "expected error: missing cross= with expression arg"
    );
    assert!(result.unwrap_err().to_string().contains("cross"));
}

// =========================================================================
// reduce cross= forbidden with int
// =========================================================================

#[test]
fn test_reduce_cross_forbidden_with_int() {
    let src = r#"from vassi.postural_features.expressions.temporal import Point
pose = Point("pose", 3)
target = Point("target", 1)
d = pose.to(target, cross=True).magnitude()
d.min(2, cross=True).compile()
"#;
    let result = load_config_str(src, "<test>");
    assert!(
        result.is_err(),
        "expected error for cross= with int argument"
    );
    assert!(
        result
            .unwrap_err()
            .to_string()
            .contains("unexpected keyword argument")
    );
}

// =========================================================================
// angular_change, angular_velocity, angular_speed, projected_velocity, target_angles
// =========================================================================

#[test]
fn test_angular_change_function() {
    let src = r#"from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import angular_change, segment
pose = Point("pose", 5)
direction = segment(pose.select([0, 1]), pose.select([2, 3]), cross=False).direction()
angular_change(direction, windows=[-3], fill="edge", cross=False).compile()
"#;
    let k = temporal_kernel(src);
    assert_eq!(k.num_features(), 2);
    assert_eq!(k.dimensionality(), 1);
}

#[test]
fn test_angular_velocity_function() {
    let src = r#"from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import angular_velocity, segment
pose = Point("pose", 5)
direction = segment(pose.select([0, 1]), pose.select([2, 3]), cross=False).direction()
angular_velocity(direction, windows=[-3], fill="edge", cross=False).compile()
"#;
    let k = temporal_kernel(src);
    assert_eq!(k.num_features(), 2);
    assert_eq!(k.dimensionality(), 1);
}

#[test]
fn test_angular_speed_function() {
    let src = r#"from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import angular_speed, segment
pose = Point("pose", 5)
direction = segment(pose.select([0, 1]), pose.select([2, 3]), cross=False).direction()
angular_speed(direction, windows=[-3], fill="edge", cross=False).compile()
"#;
    let k = temporal_kernel(src);
    assert_eq!(k.num_features(), 2);
    assert_eq!(k.dimensionality(), 1);
}

#[test]
fn test_projected_velocity_function() {
    let src = r#"from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import projected_velocity, segment
pose = Point("pose", 5)
point = pose.select([0])
direction = segment(pose.select([1]), pose.select([2]), cross=False).direction()
projected_velocity(point, direction, windows=[-3], fill="edge", cross=False).compile()
"#;
    let k = temporal_kernel(src);
    assert_eq!(k.num_features(), 1);
    assert_eq!(k.dimensionality(), 2);
}

#[test]
fn test_target_angles_function() {
    let src = r#"from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import target_angles, segment
pose = Point("pose", 5)
seg = segment(pose.select([0, 1]), pose.select([2, 3]), cross=False)
target = pose.select([4])
target_angles(seg, target, cross=True).compile()
"#;
    let k = temporal_kernel(src);
    // 2 orientations × 1 target = 2
    assert_eq!(k.num_features(), 2);
    assert_eq!(k.dimensionality(), 1);
}

#[test]
fn test_target_angles_computes_the_signed_angle() {
    // The segment runs from (0,0) to (1,0) and the target sits at (1,1), so the
    // vector from the segment target to it is (0,1), a quarter turn
    // counter-clockwise from the segment.
    let src = r#"from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import target_angles, segment
pose = Point("pose", 3)
seg = segment(pose.select([0]), pose.select([1]), cross=False)
target_angles(seg, pose.select([2]), cross=False).compile()
"#;
    let data = array![[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]];
    let result = compute_one(&temporal_kernel(src), "pose", data.view());
    assert_relative_eq!(
        result[[0, 0, 0]],
        std::f64::consts::FRAC_PI_2,
        epsilon = 1e-10
    );
}

// =========================================================================
// project_components and reject
// =========================================================================

#[test]
fn test_project_components_method() {
    let src = r#"from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import segment
pose = Point("pose", 4)
v1 = segment(pose.select([0]), pose.select([1]), cross=False).direction()
v2 = segment(pose.select([2]), pose.select([3]), cross=False).direction()
v1.project_components(v2, cross=False).compile()
"#;
    let k = temporal_kernel(src);
    assert_eq!(k.num_features(), 1);
    assert_eq!(k.dimensionality(), 2);
}

#[test]
fn test_project_components_method_signed_components() {
    // The config layer binds the two operands itself, so pin the decomposition
    // numerically rather than only checking the output shape. Both operands are
    // segment directions and therefore unit vectors: the target is (0.6,0.8) and
    // the reference direction is the x-axis (1,0), so
    //   parallel = dot((0.6,0.8),(1,0)) / |(1,0)| = 0.6
    //   lateral  = cross(onto, target) / |onto| = (1*0.8 - 0*0.6) / 1 = 0.8
    // The lateral is positive because (0.6,0.8) is counter-clockwise from the
    // x-axis.
    let src = r#"from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import segment
pose = Point("pose", 3)
target = segment(pose.select([0]), pose.select([1]), cross=False).direction()
onto = segment(pose.select([0]), pose.select([2]), cross=False).direction()
target.project_components(onto, cross=False).compile()
"#;
    let data = array![[[0.0, 0.0], [3.0, 4.0], [1.0, 0.0]]];
    let result = compute_one(&temporal_kernel(src), "pose", data.view());
    assert_eq!(result.shape(), &[1, 1, 2]);
    assert_relative_eq!(result[[0, 0, 0]], 0.6, epsilon = 1e-10);
    assert_relative_eq!(result[[0, 0, 1]], 0.8, epsilon = 1e-10);
}

#[test]
fn test_reject_method() {
    let src = r#"from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import segment
pose = Point("pose", 4)
v1 = segment(pose.select([0]), pose.select([1]), cross=False).direction()
v2 = segment(pose.select([2]), pose.select([3]), cross=False).direction()
v1.reject(v2, cross=False).compile()
"#;
    let k = temporal_kernel(src);
    assert_eq!(k.num_features(), 1);
    assert_eq!(k.dimensionality(), 2);
}

// =========================================================================
// New segment and alignment tests
// =========================================================================

#[test]
fn test_segment_direction_is_a_unit_vector() {
    // The segment runs from (0,0) to (3,4), length 5, so the unit direction is
    // (0.6, 0.8) and the published feature is labeled `direction`. Chaining
    // magnitude() onto a pair of directions keeps one scalar feature each.
    let src = r#"from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import segment
pose = Point("pose", 2)
segment(pose.select([0]), pose.select([1]), cross=False).direction().compile()
"#;
    let k = temporal_kernel(src);
    let names = k.names(Some(0), 4, 4).unwrap();
    assert!(names[0].starts_with("direction("), "got: {}", names[0]);

    let data = array![[[0.0, 0.0], [3.0, 4.0]]];
    let result = compute_one(&k, "pose", data.view());
    assert_eq!(result.shape(), &[1, 1, 2]);
    assert_relative_eq!(result[[0, 0, 0]], 0.6, epsilon = 1e-10);
    assert_relative_eq!(result[[0, 0, 1]], 0.8, epsilon = 1e-10);

    let chained = r#"from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import segment
pose = Point("pose", 4)
seg = segment(pose.select([0, 1]), pose.select([2, 3]), cross=False)
seg.direction().magnitude().compile()
"#;
    let k = temporal_kernel(chained);
    assert_eq!(k.num_features(), 2);
    assert_eq!(k.dimensionality(), 1);
}

#[test]
fn test_segment_direction_of_a_zero_length_segment_is_nan() {
    // Coincident endpoints divide zero by zero in both components.
    let src = r#"from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import segment
pose = Point("pose", 2)
segment(pose.select([0]), pose.select([0]), cross=False).direction().compile()
"#;
    let data = array![[[1.0, 1.0], [4.0, 5.0]]];
    let result = compute_one(&temporal_kernel(src), "pose", data.view());
    assert!(result[[0, 0, 0]].is_nan());
    assert!(result[[0, 0, 1]].is_nan());
}

#[test]
fn test_segment_magnitude_is_the_segment_length() {
    let src = r#"from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import segment
pose = Point("pose", 2)
segment(pose.select([0]), pose.select([1]), cross=False).magnitude().compile()
"#;
    let data = array![[[0.0, 0.0], [3.0, 4.0]]];
    let result = compute_one(&temporal_kernel(src), "pose", data.view());
    assert_relative_eq!(result[[0, 0, 0]], 5.0, epsilon = 1e-10);
}

#[test]
fn test_segment_origin_target() {
    let src = r#"from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import segment
pose = Point("pose", 4)
seg = segment(pose.select([0, 1]), pose.select([2, 3]), cross=False)
seg.origin.to(seg.target, cross=False).magnitude().compile()
"#;
    let k = temporal_kernel(src);
    assert_eq!(k.num_features(), 2);
    assert_eq!(k.dimensionality(), 1);
}

#[test]
fn test_segment_cross() {
    let src = r#"from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import segment
pose = Point("pose", 4)
seg = segment(pose.select([0, 1]), pose.select([2, 3]), cross=True)
seg.magnitude().compile()
"#;
    let k = temporal_kernel(src);
    // 2 x 2 = 4 cross features
    assert_eq!(k.num_features(), 4);
    assert_eq!(k.dimensionality(), 1);
}

#[test]
fn test_segment_wrong_arg_type() {
    let src = r#"from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import segment
pose = Point("pose", 4)
v = pose.select([0]).to(pose.select([1]), cross=False)
segment(v, pose.select([2]), cross=False)
"#;
    let result = load_config_str(src, "<test>");
    assert!(result.is_err());
    assert!(result.unwrap_err().to_string().contains("expects Point"));
}

#[test]
fn test_segment_distance_wrong_arg_type() {
    let src = r#"from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import segment_distance
pose = Point("pose", 5)
pt = pose.select([0])
segment_distance(pt, pt, cross=False).compile()
"#;
    let result = load_config_str(src, "<test>");
    assert!(result.is_err());
    assert!(result.unwrap_err().to_string().contains("expects Segment"));
}

#[test]
fn test_alignment_standalone_function() {
    let src = r#"from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import alignment, segment
pose = Point("pose", 4)
v1 = segment(pose.select([0]), pose.select([1]), cross=False).direction()
v2 = segment(pose.select([2]), pose.select([3]), cross=False).direction()
alignment(v1, v2, cross=False).compile()
"#;
    let k = temporal_kernel(src);
    assert_eq!(k.num_features(), 1);
    assert_eq!(k.dimensionality(), 1);
}

#[test]
fn test_angle_accepts_segment() {
    let src = r#"from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import angle, segment
pose = Point("pose", 4)
s1 = segment(pose.select([0]), pose.select([1]), cross=False)
s2 = segment(pose.select([2]), pose.select([3]), cross=False)
angle(s1, s2, cross=False).compile()
"#;
    let k = temporal_kernel(src);
    assert_eq!(k.num_features(), 1);
    assert_eq!(k.dimensionality(), 1);
}

#[test]
fn test_angular_change_accepts_segment() {
    let src = r#"from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import angular_change, segment
pose = Point("pose", 4)
seg = segment(pose.select([0]), pose.select([1]), cross=False)
angular_change(seg, windows=[-3], fill="edge", cross=False).compile()
"#;
    let k = temporal_kernel(src);
    assert_eq!(k.num_features(), 1);
    assert_eq!(k.dimensionality(), 1);
}

#[test]
fn test_segment_compile_rejected() {
    let src = r#"from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import segment
pose = Point("pose", 4)
seg = segment(pose.select([0]), pose.select([1]), cross=False)
seg.compile()
"#;
    let result = load_config_str(src, "<test>");
    assert!(result.is_err());
    assert!(
        result
            .unwrap_err()
            .to_string()
            .contains("cannot be compiled directly")
    );
}

#[test]
fn test_segment_define() {
    let src = r#"from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import segment
pose = Point("pose", 4)
seg = segment(pose.select([0]), pose.select([1]), cross=False).define("my_seg")
seg.magnitude().compile()
"#;
    let k = temporal_kernel(src);
    assert_eq!(k.num_features(), 1);
    assert_eq!(k.dimensionality(), 1);
}

#[test]
fn test_segment_define_shows_the_label_in_both_features() {
    // Pins the name format for a labeled segment: flat for magnitude(), one
    // level down for direction().
    let src = r#"from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import segment
pose = Point("pose", 4)
seg = segment(pose.select([0]), pose.select([1]), cross=False).define("body")
seg.%s.compile()
"#;
    let k = temporal_kernel(&src.replace("%s", "direction()"));
    assert_eq!(
        k.names(Some(0), 4, 4).unwrap(),
        vec!["direction(<pose.0, pose.1>)"]
    );
    assert_eq!(
        k.names(Some(1), 4, 4).unwrap(),
        vec!["body(<pose.0, pose.1>) / magnitude(body(<pose.0, pose.1>))"]
    );

    let k = temporal_kernel(&src.replace("%s", "magnitude()"));
    assert_eq!(
        k.names(Some(0), 4, 4).unwrap(),
        vec!["magnitude(body(<pose.0, pose.1>))"]
    );
}

// =========================================================================
// gradient
// =========================================================================

#[test]
fn test_config_gradient_displacement() {
    let src = r#"from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import gradient
pose = Point("pose", 3)
gradient(pose, "displacement", windows=[-3], fill="edge", cross=False).compile()
"#;
    let k = temporal_kernel(src);
    assert_eq!(k.num_features(), 3);
    assert_eq!(k.dimensionality(), 2);
}

#[test]
fn test_config_gradient_angle() {
    let src = r#"from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import gradient
pose = Point("pose", 2)
direction = pose.select([0]).to(pose.select([1]), cross=False)
gradient(direction, "angle", windows=[-3], fill="edge", cross=False).compile()
"#;
    let k = temporal_kernel(src);
    assert_eq!(k.num_features(), 1);
    assert_eq!(k.dimensionality(), 1);
}

#[test]
fn test_config_gradient_diff_scalar() {
    let src = r#"from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import gradient
pose = Point("pose", 2)
dist = pose.select([0]).to(pose.select([1]), cross=False).magnitude()
gradient(dist, "diff", windows=[-3], fill="edge", cross=False).compile()
"#;
    let k = temporal_kernel(src);
    assert_eq!(k.num_features(), 1);
    assert_eq!(k.dimensionality(), 1);
}

#[test]
fn test_config_gradient_wrapped_diff() {
    let src = r#"from vassi.postural_features.expressions.temporal import Scalar
from vassi.postural_features.common import gradient
heading = Scalar("heading", 1)
gradient(heading, "wrapped_diff", windows=[-3], fill="edge", cross=False, mode="change").compile()
"#;
    let k = temporal_kernel(src);
    assert_eq!(k.num_features(), 1);
    assert_eq!(k.dimensionality(), 1);

    // The heading grows by 0.1 per timestamp, from 3.0 to 3.4, and crosses pi.
    let turn = 2.0 * std::f64::consts::PI;
    let headings = array![[3.0], [3.1], [3.2 - turn], [3.3 - turn], [3.4 - turn]];
    let inputs = InputData::new()
        .add_scalar("heading", headings.view())
        .unwrap();
    let result = k.compute(&inputs, None).unwrap();
    assert_eq!(result.shape(), &[5, 1, 1]);
    for change in result {
        assert_relative_eq!(change, 0.2, epsilon = 1e-10);
    }
}

#[test]
fn test_config_gradient_wrapped_diff_multi_window_cross_on_derived_scalar() {
    // Tree shape:
    //   Angle { from: Select{Named{Displacement}, [0]},
    //           to:   Select{Named{Displacement}, [0]},
    //           mode: EW }
    //
    // The config below builds each `Named{Displacement, "segment"}` directly.
    // `.select([0])` on that produces `Select{Named{Displacement}, [0]}`, and
    // the `Angle` above it is a derived
    // expression that lowers to no single load. The shift stays where
    // `gradient` wrote it and the compiler carries its offsets as an axis over
    // the whole angle, giving cardinality = 1 x num_windows = 2.
    let src = r#"from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import angle, gradient
pose = Point("pose", 4)
v1 = pose.select([0]).to(pose.select([1]), cross=False).define("segment")
v2 = pose.select([2]).to(pose.select([3]), cross=False).define("segment")
# v1, v2 are Named{Displacement} labeled "segment", cardinality 1.
# .select([0]) -> Select{Named{Displacement}}.
body_angle = angle(v1.select([0]), v2.select([0]), cross=False)
gradient(body_angle, "wrapped_diff", windows=[-3, -5], fill="edge", cross=True).compile()
"#;
    let k = temporal_kernel(src);
    assert_eq!(k.num_features(), 2, "1 feature x 2 windows");
    assert_eq!(k.dimensionality(), 1);
    // Compute to force JIT + bytecode finalization.
    let data = Array3::from_shape_fn((20, 4, 2), |(t, n, c)| {
        ((t + 1) as f64) * (n as f64 + 1.0) + c as f64
    });
    let inputs = InputData::new().add("pose", data.view()).unwrap();
    let result = k.compute(&inputs, None).unwrap();
    assert_eq!(result.shape(), &[20, 2, 1]);
    // Output values at non-boundary time steps should be finite (edge fill).
    for t in 5..15 {
        for f in 0..2 {
            assert!(
                result[[t, f, 0]].is_finite(),
                "result[{t},{f},0] = {} is not finite",
                result[[t, f, 0]]
            );
        }
    }
}

#[test]
fn test_config_gradient_wrapped_diff_multi_cross_matches_per_window_single() {
    // Numerical correctness test for the offset axis a Cross shift lays over a
    // derived expression.
    //
    // The Cross-shifted `gradient(scalar, windows=[w0, w1], cross=True)` must
    // produce output features in the feature-slow, shift-fast layout:
    //   [feat0@w0, feat0@w1]    (for a single-feature input scalar)
    //
    // This test computes three configs on the same synthetic pose data:
    //   A) gradient(scalar, windows=[-3, -5], cross=True)  → 2 features
    //   B) gradient(scalar, windows=[-3],    cross=False) → 1 feature
    //   C) gradient(scalar, windows=[-5],    cross=False) → 1 feature
    //
    // and asserts A[:, 0, 0] == B[:, 0, 0] and A[:, 1, 0] == C[:, 0, 0].
    // This catches off-by-one, row/column flip, and cardinality propagation
    // bugs in the reindex formula.
    //
    // All three configs share the same scalar construction, a
    // `Named{Displacement, "segment"}` under a `.select([0])`, so config A is
    // guaranteed to lower a shift over a derived expression and gives
    // Select{Named{Displacement}} under Angle.

    let config_a = r#"from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import angle, gradient
pose = Point("pose", 4)
v1 = pose.select([0]).to(pose.select([1]), cross=False).define("segment")
v2 = pose.select([2]).to(pose.select([3]), cross=False).define("segment")
body_angle = angle(v1.select([0]), v2.select([0]), cross=False)
gradient(body_angle, "wrapped_diff", windows=[-3, -5], fill="edge", cross=True).compile()
"#;

    let config_b = r#"from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import angle, gradient
pose = Point("pose", 4)
v1 = pose.select([0]).to(pose.select([1]), cross=False).define("segment")
v2 = pose.select([2]).to(pose.select([3]), cross=False).define("segment")
body_angle = angle(v1.select([0]), v2.select([0]), cross=False)
gradient(body_angle, "wrapped_diff", windows=[-3], fill="edge", cross=False).compile()
"#;

    let config_c = r#"from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import angle, gradient
pose = Point("pose", 4)
v1 = pose.select([0]).to(pose.select([1]), cross=False).define("segment")
v2 = pose.select([2]).to(pose.select([3]), cross=False).define("segment")
body_angle = angle(v1.select([0]), v2.select([0]), cross=False)
gradient(body_angle, "wrapped_diff", windows=[-5], fill="edge", cross=False).compile()
"#;

    // Deterministic synthetic pose data (20 time steps, 4 points, 2 dims).
    let data = Array3::from_shape_fn((20, 4, 2), |(t, n, c)| {
        let x = (t as f64) * 0.3 + (n as f64) * 0.7 + (c as f64) * 1.1;
        x.sin() + (t as f64) * 0.05
    });
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    let kernel_a = temporal_kernel(config_a);
    let kernel_b = temporal_kernel(config_b);
    let kernel_c = temporal_kernel(config_c);

    let result_a = kernel_a.compute(&inputs, None).unwrap();
    let result_b = kernel_b.compute(&inputs, None).unwrap();
    let result_c = kernel_c.compute(&inputs, None).unwrap();

    assert_eq!(result_a.shape(), &[20, 2, 1]);
    assert_eq!(result_b.shape(), &[20, 1, 1]);
    assert_eq!(result_c.shape(), &[20, 1, 1]);

    // Feature-slow, shift-fast layout: for 1 input feature and 2 shifts,
    // cross[:, 0, :] ↔ window 0 (-3), cross[:, 1, :] ↔ window 1 (-5).
    // Every row, boundary rows included. Each feature resolves against the
    // window it reads, so the two windows together are the two single-window
    // configs stacked.
    for t in 0..20 {
        let a_w0 = result_a[[t, 0, 0]];
        let a_w1 = result_a[[t, 1, 0]];
        let b_val = result_b[[t, 0, 0]];
        let c_val = result_c[[t, 0, 0]];
        assert!(
            (a_w0 - b_val).abs() < 1e-10,
            "cross[t={t}, w=-3] = {a_w0} != per-window -3 = {b_val}"
        );
        assert!(
            (a_w1 - c_val).abs() < 1e-10,
            "cross[t={t}, w=-5] = {a_w1} != per-window -5 = {c_val}"
        );
    }
}

#[test]
fn test_config_gradient_with_order() {
    let src = r#"from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import gradient
pose = Point("pose", 3)
gradient(pose, "displacement", windows=[-3], fill="edge", cross=False, order=2).compile()
"#;
    let k = temporal_kernel(src);
    assert_eq!(k.num_features(), 3);
    assert_eq!(k.dimensionality(), 2);
}

#[test]
fn test_config_gradient_change_mode() {
    let src = r#"from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import gradient
pose = Point("pose", 2)
direction = pose.select([0]).to(pose.select([1]), cross=False)
gradient(direction, "angle", windows=[-3], fill="edge", cross=False, mode="change").compile()
"#;
    let k = temporal_kernel(src);
    assert_eq!(k.num_features(), 1);
    assert_eq!(k.dimensionality(), 1);
}

#[test]
fn test_config_gradient_diff_vector() {
    let src = r#"from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import gradient
pose = Point("pose", 2)
vec = pose.select([0]).to(pose.select([1]), cross=False)
gradient(vec, "diff", windows=[-3], fill="edge", cross=False).compile()
"#;
    let k = temporal_kernel(src);
    assert_eq!(k.num_features(), 1);
    assert_eq!(k.dimensionality(), 2);
}

// =========================================================================
// select() on non-Point receivers
// =========================================================================

#[test]
fn test_select_on_vector_scalar() {
    // Vector.select
    let src = r#"from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import distance
pose = Point("pose", 4)
target = Point("target", 4)
pose.to(target, cross=False).magnitude().select([0, 1]).compile()
"#;
    let k = temporal_kernel(src);
    assert_eq!(k.num_features(), 2);
}

#[test]
fn test_select_on_static_scalar() {
    let src = r#"from vassi.postural_features.expressions.static import StaticPoint
from vassi.postural_features.common import distance
pts = StaticPoint("pts", 4)
a = pts.select([0, 1])
b = pts.select([2, 3])
distance(a, b, cross=True).select([0]).compile()
"#;
    let kernel = load_config_str(src, "<test>").unwrap();
    match &kernel {
        ConfigKernel::Static(k) => assert_eq!(k.num_features(), 1),
        ConfigKernel::Temporal(_) => panic!("expected Static kernel"),
    }
}

// =========================================================================
// shift() on non-Point receivers, and chained shift
// =========================================================================

#[test]
fn test_shift_on_vector() {
    let src = r#"from vassi.postural_features.expressions.temporal import Point
pose = Point("pose", 3)
target = Point("target", 3)
pose.to(target, cross=False).shift([1], cross=False).finalize_shift("edge").compile()
"#;
    let k = temporal_kernel(src);
    assert_eq!(k.num_features(), 3);
}

#[test]
fn test_shift_on_scalar() {
    let src = r#"from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import distance
a = Point("a", 2)
b = Point("b", 2)
distance(a, b, cross=False).shift([1, 2], cross=True).finalize_shift("edge").compile()
"#;
    let k = temporal_kernel(src);
    assert_eq!(k.num_features(), 4);
}

#[test]
fn test_chained_shift() {
    // Shifted expressions can be shifted again (multi-lag feature).
    let src = r#"from vassi.postural_features.expressions.temporal import Point
pose = Point("pose", 2)
pose.shift([1], cross=False).shift([2], cross=False).finalize_shift("edge").compile()
"#;
    let k = temporal_kernel(src);
    assert_eq!(k.num_features(), 2);
}

#[test]
fn test_segment_default_cross() {
    let src = r#"from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import segment
a = Point("a", 3)
b = Point("b", 3)
segment(a, b).magnitude().compile()
"#;
    let k = temporal_kernel(src);
    assert_eq!(k.num_features(), 3);
}

#[test]
fn test_gradient_default_cross() {
    let src = r#"from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import gradient
pose = Point("pose", 3)
gradient(pose, "displacement", windows=[3], fill="edge").magnitude().compile()
"#;
    let k = temporal_kernel(src);
    assert_eq!(k.num_features(), 3);
}

#[test]
fn test_gradient_cross() {
    // With 2 windows and cross=True, the 3 pose features produce
    // 3 * 2 = 6 cross-broadcast features.
    let src = r#"from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import gradient
pose = Point("pose", 3)
gradient(pose, "displacement", windows=[3, 5], fill="edge", cross=True).magnitude().compile()
"#;
    let k = temporal_kernel(src);
    assert_eq!(k.num_features(), 6);
}

#[test]
fn test_layout_get() {
    let src = r#"from vassi.postural_features import Layout
from vassi.postural_features.expressions.temporal import Point
body = Layout().entry("nose").entry("left_eye")
pose = Point("pose", body)
pose.select([body.get("nose")]).compile()
"#;
    let k = temporal_kernel(src);
    assert_eq!(k.num_features(), 1);
}

#[test]
fn test_unshifted_to_shifted_rejected() {
    // Python: Point.to() rejects ShiftedPoint target. ShiftedPoint.to()
    // accepts any Point variant.
    let src = r#"from vassi.postural_features.expressions.temporal import Point
a = Point("a", 2)
b = Point("b", 2)
b_shifted = b.shift([1], cross=False)
a.to(b_shifted, cross=False).magnitude().compile()
"#;
    let result = load_config_str(src, "<test>");
    assert!(
        result.is_err(),
        "unshifted Point.to(ShiftedPoint) must be rejected"
    );
}

#[test]
fn test_a_shifted_operand_of_an_unshifted_expression_is_refused() {
    let source = |expression: &str| {
        format!(
            "from vassi.postural_features.expressions.static import StaticScalar\n\
             from vassi.postural_features.expressions.temporal import Scalar, Vector\n\
             s = Scalar(\"s\", 1)\n\
             v = Vector(\"v\", 1)\n\
             static = StaticScalar(\"r\", 1)\n\
             earlier = s.shift([-1], cross=False)\n\
             earlier_v = v.shift([-1], cross=False)\n\
             {expression}.finalize_shift(\"edge\").compile()\n"
        )
    };
    for (expression, method, name) in [
        ("s.subtract(earlier, cross=False)", "subtract()", "other"),
        ("s.min(earlier, cross=False)", "min()", "other"),
        ("v.project(earlier_v, cross=False)", "project()", "onto"),
    ] {
        let err = validate_config_str(&source(expression), "<test>")
            .err()
            .expect("the operand is shifted");
        assert!(matches!(err.kind, ConfigErrorKind::TypeMismatch(_)));
        let message = err.to_string();
        assert!(
            message.contains(&format!("{method} on an unshifted"))
                && message.contains(&format!("as '{name}'")),
            "{message}"
        );
    }
    for expression in [
        "s.shift([0], cross=False).subtract(earlier, cross=False)",
        "static.subtract(earlier, cross=False)",
        "earlier.subtract(s, cross=False)",
    ] {
        validate_config_str(&source(expression), "<test>").expect("the operands fit");
    }
}

#[test]
fn test_shifted_to_unshifted_accepted() {
    let src = r#"from vassi.postural_features.expressions.temporal import Point
a = Point("a", 2)
b = Point("b", 2)
a_shifted = a.shift([1], cross=False)
a_shifted.to(b, cross=False).magnitude().finalize_shift("edge").compile()
"#;
    let _ = load_config_str(src, "<test>").expect("ShiftedPoint.to(Point) should be accepted");
}

#[test]
fn test_gradient_order_overflow() {
    let src = r#"from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import gradient
pose = Point("pose", 3)
gradient(pose, "displacement", windows=[3], fill=0.0, order=99999999999).compile()
"#;
    let result = load_config_str(src, "<test>");
    assert!(
        result.is_err(),
        "expected gradient() to reject out-of-range order"
    );
    let err = result.unwrap_err();
    let msg = format!("{err:?}");
    assert!(
        msg.contains("order") || msg.contains("range") || msg.contains("u32"),
        "expected order-related error, got: {msg}"
    );
}

#[test]
fn test_arithmetic_cross_on_float() {
    // Python warns but accepts cross= on float operands; config should
    // accept and ignore it.
    let src = r#"from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import distance
a = Point("a", 2)
b = Point("b", 2)
(distance(a, b, cross=False).multiply(2.0, cross=True)).compile()
"#;
    let k = temporal_kernel(src);
    assert_eq!(k.num_features(), 2);
}

#[test]
fn test_segment_methods_reject_extra_args() {
    let src = r#"from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.common import segment
a = Point("a", 2)
b = Point("b", 2)
segment(a, b).magnitude(999).compile()
"#;
    let result = load_config_str(src, "<test>");
    assert!(
        result.is_err(),
        "magnitude() should reject extra positional args"
    );
}

#[test]
fn test_layout_cardinality() {
    // Layout.cardinality returns an Int via property access. Use it as
    // the cardinality argument to a Point constructor — every source
    // constructor accepts either a Layout or an int cardinality, and
    // resolves the cardinality argument through `eval_expr`, so a
    // Value::Int from a variable binding (`n = body.cardinality`) is
    // accepted.
    let src = r#"from vassi.postural_features import Layout
from vassi.postural_features.expressions.temporal import Point
body = Layout().entry("a").entry("b").entry("c")
n = body.cardinality
pose = Point("pose", n)
pose.select([0]).compile()
"#;
    let k = temporal_kernel(src);
    assert_eq!(k.num_features(), 1);
}

// =========================================================================
// The source constructor set
//
// Six constructors, one per (geometry, dimensionality) pairing, mirroring
// the six cache referencers.
// =========================================================================

#[test]
fn test_scalar_source_constructor() {
    let src = r#"from vassi.postural_features.expressions.temporal import Scalar
body_length = Scalar("body_length", 3)
body_length.multiply(2.0).compile()
"#;
    let k = temporal_kernel(src);
    assert_eq!(k.num_features(), 3);
    assert_eq!(k.dimensionality(), 1);
    assert_eq!(k.required_sources(), ["body_length"]);
}

#[test]
fn test_vector_source_constructor() {
    let src = r#"from vassi.postural_features.expressions.temporal import Vector
heading = Vector("heading", 2)
heading.magnitude().compile()
"#;
    let k = temporal_kernel(src);
    assert_eq!(k.num_features(), 2);
    assert_eq!(k.dimensionality(), 1);
}

#[test]
fn test_static_scalar_source_constructor() {
    let src = r#"from vassi.postural_features.expressions.static import StaticScalar
size_prior = StaticScalar("size_prior", 4)
size_prior.multiply(2.0).compile()
"#;
    let kernel = load_config_str(src, "<test>").unwrap();
    match &kernel {
        ConfigKernel::Static(k) => {
            assert_eq!(k.num_features(), 4);
            assert_eq!(k.dimensionality(), 1);
            assert_eq!(k.required_static_sources(), ["size_prior"]);
        }
        ConfigKernel::Temporal(_) => panic!("expected Static kernel"),
    }
}

#[test]
fn test_static_vector_source_constructor() {
    let src = r#"from vassi.postural_features.expressions.static import StaticVector
arena_axis = StaticVector("arena_axis", 2)
arena_axis.magnitude().compile()
"#;
    let kernel = load_config_str(src, "<test>").unwrap();
    match &kernel {
        ConfigKernel::Static(k) => assert_eq!(k.num_features(), 2),
        ConfigKernel::Temporal(_) => panic!("expected Static kernel"),
    }
}

#[test]
fn test_source_constructor_takes_a_layout() {
    // Every source constructor accepts a Layout in place of an integer,
    // and the layout's names reach the derived feature names.
    let src = r#"from vassi.postural_features import Layout
from vassi.postural_features.expressions.temporal import Scalar
body = Layout().entry("head").entry("tail")
Scalar("body_length", body).compile()
"#;
    let k = temporal_kernel(src);
    assert_eq!(
        k.names(None, 4, 4).unwrap(),
        ["body_length.head", "body_length.tail"]
    );
}

#[test]
fn test_source_constructor_rejects_an_empty_name() {
    let src = r#"from vassi.postural_features.expressions.temporal import Scalar
Scalar("", 3).compile()
"#;
    let err = load_config_str(src, "<test>").unwrap_err();
    assert!(
        matches!(&err.kind, ConfigErrorKind::ArgumentError(m) if m.contains("must not be empty")),
        "expected an empty-name rejection, got {:?}",
        err.kind
    );
}

#[test]
fn test_cache_referencer_names_itself_in_its_errors() {
    // Like the constructors, the referencers name the symbol that the config
    // called.
    let src = r#"from vassi.postural_features.expressions.static import cached_static_vector
cached_static_vector("v", 2, 3)
"#;
    let err = load_config_str(src, "<test>").unwrap_err();
    let message = format!("{err}");
    assert!(
        message.contains("cached_static_vector()"),
        "expected the symbol name in the message, got {message}"
    );
}

#[test]
fn test_a_scalar_source_computes_through_a_config() {
    let src = r#"from vassi.postural_features.expressions.temporal import Scalar
Scalar("body_length", 3).multiply(2.0).compile()
"#;
    let k = temporal_kernel(src);
    let data = ndarray::Array2::from_shape_fn((4, 3), |(t, n)| t as f64 + n as f64);
    let inputs = InputData::new()
        .add_scalar("body_length", data.view())
        .unwrap();
    let out = k.compute(&inputs, None).unwrap();
    assert_eq!(out.shape(), &[4, 3, 1]);
    assert_eq!(out[[3, 2, 0]], 10.0);
}

// =========================================================================
// Error message text
// =========================================================================

/// A config source for every error the interpreter reports in its own words,
/// paired with a fragment identifying which one it is.
///
/// Each entry provokes one message that hand-writes an explanation rather
/// than quoting a value back, which is where non-ASCII punctuation and
/// divergent phrasing creep in.
const FAILING_CONFIGS: &[(&str, &str)] = &[
    ("", "expected import statements"),
    ("from os import path\n", "unknown module"),
    (
        "from vassi.postural_features.expressions.temporal import *\n",
        "star imports",
    ),
    (
        "from vassi.postural_features.expressions.temporal import Point\n\
         import postural_features\n",
        "'import postural_features' is not allowed",
    ),
    (
        "from vassi.postural_features.expressions.temporal import Point\nPoint(\"pose\", 3)\n",
        "no .compile() call found",
    ),
    (
        "from vassi.postural_features.expressions.temporal import Point\n\
         pose = Point(\"pose\", 3)\n\
         pose.flatten().compile()\n\
         pose.flatten().compile()\n",
        "multiple .compile() calls found",
    ),
    (
        "from vassi.postural_features.expressions.temporal import Point\n\
         (Point(\"pose\", 3).cardinality + 1)\n",
        "are not allowed",
    ),
    (
        "from vassi.postural_features.expressions.temporal import Point\n\
         Point(\"pose\", 3).select.compile()\n",
        "Point.select is a method; write .select() with parentheses",
    ),
    (
        "from vassi.postural_features.expressions.temporal import Point\n\
         Point(\"pose\", 3).cardinality().compile()\n",
        "is a property",
    ),
    (
        "from vassi.postural_features import Layout\n\
         from vassi.postural_features.expressions.temporal import Scalar\n\
         Scalar(\"d\", 3).select([\"near_a\"]).compile()\n",
        "cannot select by name 'near_a': no layout available",
    ),
    (
        "from vassi.postural_features.expressions.temporal import Point\n\
         Point(\"pose\", 3).select([5]).compile()\n",
        "select index 5 is out of bounds for cardinality 3",
    ),
    (
        "from vassi.postural_features import Layout\n\
         from vassi.postural_features.expressions.temporal import Point\n\
         body = Layout().entry(\"nose\").entry(\"left_eye\")\n\
         Point(\"pose\", body).select([0, \"left_eye\"]).compile()\n",
        "select indices must be all integers or all names, got both",
    ),
    (
        "from vassi.postural_features.expressions.temporal import Point\n\
         Point(\"pose\", 3).select([-1]).compile()\n",
        "select index -1 is out of bounds for cardinality 3",
    ),
    (
        "from vassi.postural_features.expressions.temporal import Point\n\
         Point(\"pose\", 1).flatten().add(float(\"abc\")).compile()\n",
        "float() could not parse 'abc' as a number",
    ),
    (
        "from vassi.postural_features.expressions.temporal import Point\n\
         Point(\"pose\", 1).flatten().add(float(1, 2)).compile()\n",
        "float() takes at most 1 positional argument (2 given)",
    ),
    (
        "from vassi.postural_features.expressions.temporal import Point\n\
         Point(\"pose\", 4).select(range(0, 4, 0)).compile()\n",
        "range() step must not be zero",
    ),
    (
        "from vassi.postural_features.expressions.temporal import Point\n\
         Point(\"pose\", 4).select(range(1.5)).compile()\n",
        "range() arguments must be int, got float",
    ),
    (
        "from vassi.postural_features.expressions.temporal import Point\n\
         Point(\"pose\", 4).select(slice(0, 4, 0)).compile()\n",
        "slice() step must not be zero",
    ),
    (
        "from vassi.postural_features.expressions.temporal import Point\n\
         Point(\"pose\", 4).select(slice(1.5)).compile()\n",
        "slice() arguments must be int or None, got float",
    ),
    (
        "from vassi.postural_features.expressions.temporal import Point\n\
         Point(\"pose\", 3).shift(slice(2), cross=True).compile()\n",
        "expected a list, got slice",
    ),
    (
        "from vassi.postural_features.expressions.temporal import Point\n\
         Point(\"pose\", 2).select([float]).compile()\n",
        "select indices must be int or str, got type[float]",
    ),
    (
        "from vassi.postural_features.expressions.temporal import Point\n\
         float = 3\n\
         Point(\"pose\", 1).flatten().compile()\n",
        "'float' is the name of a function or class that a config can use",
    ),
    (
        "from vassi.postural_features.expressions.temporal import Point\n\
         pose = Point(\"pose\", 3)\n\
         shifted = pose.shift([-1], cross=False)\n\
         shifted.to(pose, cross=False).finalize_shift(\"nan\").compile()\n",
        "fill must be \"edge\" or a float, got 'nan'",
    ),
];

/// Every config error message is ASCII.
///
/// The house rule is ASCII-only in source, and these strings reach whoever
/// wrote the config file, so a long dash or a typographic quote lands in
/// their terminal.
#[test]
fn config_error_messages_are_ascii() {
    for (source, fragment) in FAILING_CONFIGS {
        let message = load_config_str(source, "<test>")
            .expect_err(&format!("expected an error naming {fragment}"))
            .to_string();
        assert!(
            message.is_ascii(),
            "non-ASCII in the message for {fragment}: {message}"
        );
    }
}

/// Each config error message says what it is meant to say.
///
/// Pinned alongside the ASCII rule so a rewrite for punctuation cannot
/// quietly drop the explanation the message carries.
#[test]
fn config_error_messages_name_their_condition() {
    for (source, fragment) in FAILING_CONFIGS {
        let message = load_config_str(source, "<test>")
            .expect_err(&format!("expected an error naming {fragment}"))
            .to_string();
        assert!(
            message.contains(fragment),
            "expected {fragment} in: {message}"
        );
    }
}

/// A selection index past the end reads the same through the config
/// interpreter and through the expression graph it builds.
#[test]
fn out_of_bounds_select_reads_the_same_from_both_front_ends() {
    let source = "from vassi.postural_features.expressions.temporal import Point\n\
                  Point(\"pose\", 3).select([5]).compile()\n";
    let from_config = load_config_str(source, "<test>").unwrap_err().to_string();
    let from_graph = postural_features::logical::LogicalNode::select(
        std::sync::Arc::new(
            postural_features::logical::LogicalNode::input("pose", 3, 2, None).unwrap(),
        ),
        vec![5],
    )
    .unwrap_err();

    assert!(
        from_config.contains(&from_graph),
        "config said {from_config}, the graph said {from_graph}"
    );
}

/// Every way a selection can be rejected reads the same through the config
/// interpreter and through the expression builder it targets.
///
/// The two front ends resolve the same indices against the same layout, so a
/// caller who moves a selection between a config file and Rust source should
/// meet one wording per condition.
#[test]
fn a_rejected_selection_reads_the_same_from_both_front_ends() {
    use postural_features::builder::ExprBuilder;
    use postural_features::layout::Layout;
    use postural_features::types::Point as PointKind;

    let preamble = "from vassi.postural_features import Layout\n\
                    from vassi.postural_features.expressions.temporal import Point\n\
                    body = Layout().entry(\"nose\").entry(\"left_eye\")\n";
    let named = Layout::new()
        .entry("nose")
        .unwrap()
        .entry("left_eye")
        .unwrap();

    let cases: [(String, String); 3] = [
        (
            format!("{preamble}Point(\"pose\", body).select([5]).compile()\n"),
            ExprBuilder::<PointKind>::new("pose", &named)
                .select(&[5usize])
                .unwrap_err(),
        ),
        (
            format!("{preamble}Point(\"pose\", body).select([\"tail\"]).compile()\n"),
            ExprBuilder::<PointKind>::new("pose", &named)
                .select(&["tail"])
                .unwrap_err(),
        ),
        (
            format!("{preamble}Point(\"pose\", 2).select([\"nose\"]).compile()\n"),
            ExprBuilder::<PointKind>::new("pose", 2usize)
                .select(&["nose"])
                .unwrap_err(),
        ),
    ];

    for (source, from_builder) in cases {
        let from_config = load_config_str(&source, "<test>").unwrap_err().to_string();
        assert!(
            from_config.contains(&from_builder),
            "config said {from_config}, the builder said {from_builder}"
        );
    }
}

// =========================================================================
// A Layout on every cache referencer, through a config file
// =========================================================================

/// Every `cached_*` function in a config file reads its cardinality off a
/// `Layout`, as its source-constructor counterpart always has.
#[test]
fn every_cache_referencer_takes_a_layout_from_a_config() {
    let src = r#"from vassi.postural_features import Layout, concatenate
from vassi.postural_features.expressions.temporal import (
    Point, Scalar, Vector, cached_point, cached_scalar, cached_vector
)
from vassi.postural_features.expressions.static import (
    StaticPoint, StaticScalar, StaticVector,
    cached_static_point, cached_static_scalar, cached_static_vector,
)
body = Layout().entry("head").entry("middle").entry("tail")
concatenate([
    Scalar("values", body).cache("s"),
    Vector("edges", body).cache("v").flatten(),
    Point("keypoints", body).cache("p").flatten(),
    StaticScalar("sizes", body).cache("ss"),
    StaticVector("axes", body).cache("sv").flatten(),
    StaticPoint("reference", body).cache("sp").flatten(),
    cached_scalar("s", body).select(["tail"]),
    cached_vector("v", body).select(["tail"]).flatten(),
    cached_point("p", body).select(["tail"]).flatten(),
    cached_static_scalar("ss", body).select(["tail"]),
    cached_static_vector("sv", body).select(["tail"]).flatten(),
    cached_static_point("sp", body).select(["tail"]).flatten(),
]).compile()
"#;
    // Definitions: two scalar sources at three each, four flattened sources at
    // six each. References: two selected scalars at one each, four selected
    // flattened entries at two each.
    assert_eq!(temporal_kernel(src).num_features(), 30 + 10);
}

/// A name selected through a cache reference in a config file reads the column
/// the definition wrote to that position.
///
/// The definition and the name-selected reference compile into one kernel, so
/// the selected feature is read against the definition's own output. The three
/// input points carry different values, so matching one of them names which
/// was selected.
#[test]
fn a_name_selected_cache_reference_in_a_config_reads_the_right_column() {
    let src = r#"from vassi.postural_features import Layout, concatenate
from vassi.postural_features.expressions.temporal import Point, cached_point
body = Layout().entry("head").entry("middle").entry("tail")
concatenate([
    Point("pose", body).cache("pts").flatten(),
    cached_point("pts", body).select(["tail"]).flatten(),
]).compile()
"#;
    let data = Array3::from_shape_fn((6, 3, 2), |(t, n, c)| {
        t as f64 * 0.1 + n as f64 * 0.5 + c as f64 * 0.03
    });
    let output = compute_one(&temporal_kernel(src), "pose", data.view());

    assert_eq!(output.shape(), &[6, 8, 1]);
    for t in 0..6 {
        for component in 0..2 {
            let selected = output[[t, 6 + component, 0]];
            let third = output[[t, 4 + component, 0]];
            let first = output[[t, component, 0]];
            assert!(
                (selected - third).abs() < 1e-10,
                "t={t}, component={component}: {selected} vs the third point's {third}"
            );
            assert!(
                (selected - first).abs() > 1e-10,
                "t={t}, component={component}: {selected} matches the first point too"
            );
        }
    }
}

/// A config file and the Python source it mirrors refuse the same name.
#[test]
fn a_cache_reference_with_an_integer_refuses_a_name_in_a_config() {
    let src = r#"from vassi.postural_features.expressions.temporal import cached_scalar
cached_scalar("s", 3).select(["tail"]).compile()
"#;
    let err = load_config_str(src, "<test>").unwrap_err();
    let message = format!("{err}");
    assert!(
        message.contains("no layout available"),
        "expected a no-layout refusal, got {message}"
    );
}

/// An empty `Layout()` is refused wherever a cardinality is read, on the
/// cache referencers and on the source constructors alike.
///
/// The `>= 1` check sits on the cardinality argument itself rather than inside
/// one of its two branches, so the layout form meets it as the integer form
/// always has.
#[test]
fn an_empty_layout_is_refused_wherever_a_cardinality_is_read() {
    let preamble = "from vassi.postural_features import Layout\n\
                    from vassi.postural_features.expressions.temporal import (\n\
                    Point, Scalar, Vector, cached_point, cached_scalar, cached_vector\n\
                    )\n\
                    from vassi.postural_features.expressions.static import (\n\
                    StaticPoint, StaticScalar, StaticVector,\n\
                    cached_static_point, cached_static_scalar, cached_static_vector,\n\
                    )\n";
    let symbols = [
        "cached_scalar",
        "cached_vector",
        "cached_point",
        "cached_static_scalar",
        "cached_static_vector",
        "cached_static_point",
        "Scalar",
        "Vector",
        "Point",
        "StaticScalar",
        "StaticVector",
        "StaticPoint",
    ];
    for symbol in symbols {
        let source = format!("{preamble}{symbol}(\"c\", Layout()).compile()\n");
        let err = load_config_str(&source, "<test>").unwrap_err();
        assert!(
            matches!(&err.kind, ConfigErrorKind::ArgumentError(m) if m.starts_with("cardinality must be >= 1, got ")),
            "{symbol} did not report the count condition, got {:?}",
            err.kind
        );
    }
}

// =========================================================================
// The Python builtins the grammar spells: float(), range() and slice()
// =========================================================================

/// The value `spelling` denotes, read back out of a compiled kernel.
///
/// The source is a single zeroed coordinate, so the one feature the kernel
/// produces is the added constant itself.
fn added_constant(spelling: &str) -> f64 {
    let src = format!(
        "from vassi.postural_features.expressions.temporal import Point\n\
         Point(\"pose\", 1).flatten().add({spelling}).compile()\n"
    );
    let kernel = temporal_kernel(&src);
    compute_one(&kernel, "pose", Array3::zeros((2, 1, 2)).view())[[0, 0, 0]]
}

/// The rejection a config file meets, without its location prefix.
fn config_rejection(source: &str) -> String {
    let err = load_config_str(source, "<test>")
        .err()
        .unwrap_or_else(|| panic!("expected a rejection from: {source}"));
    match &err.kind {
        ConfigErrorKind::ArgumentError(msg)
        | ConfigErrorKind::TypeMismatch(msg)
        | ConfigErrorKind::UnsupportedSyntax(msg) => msg.clone(),
        other => panic!("expected a message-carrying error, got {other:?}"),
    }
}

#[test]
fn float_converts_a_number_or_a_numeric_string() {
    for (spelling, expected) in [
        ("float(3)", 3.0),
        ("float(1.5)", 1.5),
        ("float(\"1.5\")", 1.5),
        ("float(\" 1.5 \")", 1.5),
        ("float(\"1e400\")", f64::INFINITY),
        ("float(\"inf\")", f64::INFINITY),
        ("float(\"INFINITY\")", f64::INFINITY),
        ("float(\"-inf\")", f64::NEG_INFINITY),
        ("-float(\"inf\")", f64::NEG_INFINITY),
    ] {
        assert_eq!(added_constant(spelling), expected, "{spelling}");
    }
}

#[test]
fn float_nan_is_the_float_spelling_of_nan() {
    assert!(added_constant("float(\"nan\")").is_nan());
}

/// `float("nan")` fills a boundary timestamp with NaN.
#[test]
fn float_nan_reaches_a_fill_parameter() {
    let src = r#"from vassi.postural_features.expressions.temporal import Point
pose = Point("pose", 3)
shifted = pose.shift([-1], cross=False)
disp = shifted.to(pose, cross=False)
disp.finalize_shift(float("nan")).magnitude().compile()
"#;
    let out = compute_one(&temporal_kernel(src), "pose", make_test_data(5, 3).view());
    for f in 0..3 {
        assert!(out[[0, f, 0]].is_nan(), "t=0 is a boundary timestamp");
        assert!(
            out[[1, f, 0]].is_finite(),
            "t=1 is not a boundary timestamp"
        );
    }
}

#[test]
fn float_names_what_it_cannot_convert() {
    let preamble = "from vassi.postural_features.expressions.temporal import Point\n";
    for (spelling, expected) in [
        (
            "float(\"abc\")",
            "float() could not parse 'abc' as a number",
        ),
        (
            "float([1])",
            "float() requires a number or a numeric string, got list",
        ),
        ("float()", "float() missing required argument 'x'"),
        (
            "float(1, 2)",
            "float() takes at most 1 positional argument (2 given)",
        ),
        (
            "float(x=1)",
            "float() got an unexpected keyword argument 'x'",
        ),
    ] {
        let source = format!("{preamble}Point(\"pose\", 1).flatten().add({spelling}).compile()\n");
        assert_eq!(config_rejection(&source), expected, "{spelling}");
    }
}

#[test]
fn a_builtin_name_cannot_be_reassigned() {
    for name in ["float", "range", "slice"] {
        let source = format!(
            "from vassi.postural_features.expressions.temporal import Point\n\
             {name} = 3\n\
             Point(\"pose\", 1).flatten().compile()\n"
        );
        let err = load_config_str(&source, "<test>").expect_err("a builtin name is not assignable");
        assert!(
            matches!(&err.kind, ConfigErrorKind::BuiltinReassignment(n) if n == name),
            "{name} was not guarded, got {:?}",
            err.kind
        );
    }
}

#[test]
fn a_bare_builtin_is_named_by_its_own_type() {
    for (name, type_name) in [
        ("float", "type[float]"),
        ("range", "type[range]"),
        ("slice", "type[slice]"),
    ] {
        let source = format!(
            "from vassi.postural_features.expressions.temporal import Point\n\
             Point(\"pose\", 2).select([{name}]).compile()\n"
        );
        assert_eq!(
            config_rejection(&source),
            format!("select indices must be int or str, got {type_name}"),
        );
    }
}

/// What a config file selecting `indices` from a four-entry source produces:
/// the feature names, or the rejection it meets.
fn select_outcome(indices: &str) -> Result<Vec<String>, String> {
    let source = format!(
        "from vassi.postural_features import Layout\n\
         from vassi.postural_features.expressions.temporal import Point\n\
         body = Layout().entry(\"a\").entry(\"b\").entry(\"c\").entry(\"d\")\n\
         Point(\"pose\", body).select({indices}).flatten().compile()\n"
    );
    validate_config_str(&source, "<test>")
        .map(|info| info.names)
        .map_err(|err| err.to_string())
}

#[test]
fn range_selects_what_the_list_it_spells_selects() {
    for (spelled, listed) in [
        ("range(3)", "[0, 1, 2]"),
        ("range(1, 3)", "[1, 2]"),
        ("range(0, 4, 2)", "[0, 2]"),
        ("range(3, 0, -1)", "[3, 2, 1]"),
    ] {
        assert_eq!(select_outcome(spelled), select_outcome(listed), "{spelled}");
    }
}

#[test]
fn range_shifts_by_the_offsets_the_list_it_spells_holds() {
    let source = |shifts: &str| {
        format!(
            "from vassi.postural_features.expressions.temporal import Point\n\
             Point(\"pose\", 3).shift({shifts}, cross=True).flatten().compile()\n"
        )
    };
    let spelled = validate_config_str(&source("range(-2, 1)"), "<test>").unwrap();
    let listed = validate_config_str(&source("[-2, -1, 0]"), "<test>").unwrap();
    assert_eq!(spelled.names, listed.names);
    assert_eq!(spelled.num_features, 18);
}

#[test]
fn range_takes_integers_and_a_nonzero_step() {
    let preamble = "from vassi.postural_features.expressions.temporal import Point\n";
    for (spelling, expected) in [
        ("range(0, 4, 0)", "range() step must not be zero"),
        ("range(1.5)", "range() arguments must be int, got float"),
        ("range(None)", "range() arguments must be int, got None"),
        (
            "range()",
            "range() takes at least 1 positional argument (0 given)",
        ),
        (
            "range(1, 2, 3, 4)",
            "range() takes at most 3 positional arguments (4 given)",
        ),
        (
            "range(stop=3)",
            "range() got an unexpected keyword argument 'stop'",
        ),
    ] {
        let source = format!("{preamble}Point(\"pose\", 4).select({spelling}).compile()\n");
        assert_eq!(config_rejection(&source), expected, "{spelling}");
    }
}

#[test]
fn slice_selects_what_the_list_it_spells_selects() {
    for (spelled, listed) in [
        ("slice(2)", "[0, 1]"),
        ("slice(1, 3)", "[1, 2]"),
        ("slice(0, 4, 2)", "[0, 2]"),
        ("slice(None)", "[0, 1, 2, 3]"),
        ("slice(None, None, -1)", "[3, 2, 1, 0]"),
        ("slice(1, None, 2)", "[1, 3]"),
        ("slice(-2, None)", "[2, 3]"),
        ("slice(None, -1)", "[0, 1, 2]"),
        ("slice(-10, 10)", "[0, 1, 2, 3]"),
    ] {
        assert_eq!(select_outcome(spelled), select_outcome(listed), "{spelled}");
    }
    assert_eq!(
        select_outcome("slice(1, 3)").unwrap(),
        ["pose.b.x", "pose.b.y", "pose.c.x", "pose.c.y"]
    );
}

/// An empty selection is refused at compile time, whichever spelling
/// addresses no position.
#[test]
fn an_empty_selection_is_refused_whichever_spelling_produces_it() {
    for spelling in [
        "[]",
        "range(2, 2)",
        "range(0)",
        "slice(3, 1)",
        "slice(2, 2)",
    ] {
        let message = select_outcome(spelling).expect_err(spelling);
        assert!(
            message.contains("Empty selection is not allowed"),
            "{spelling}: {message}"
        );
    }
}

#[test]
fn slice_takes_integers_or_none_and_a_nonzero_step() {
    let preamble = "from vassi.postural_features.expressions.temporal import Point\n";
    for (spelling, expected) in [
        ("slice(0, 4, 0)", "slice() step must not be zero"),
        (
            "slice(1.5)",
            "slice() arguments must be int or None, got float",
        ),
        (
            "slice()",
            "slice() takes at least 1 positional argument (0 given)",
        ),
        (
            "slice(1, 2, 3, 4)",
            "slice() takes at most 3 positional arguments (4 given)",
        ),
        (
            "slice(stop=3)",
            "slice() got an unexpected keyword argument 'stop'",
        ),
    ] {
        let source = format!("{preamble}Point(\"pose\", 4).select({spelling}).compile()\n");
        assert_eq!(config_rejection(&source), expected, "{spelling}");
    }
}

/// Only `select` reads a slice; every other parameter names the kind it got.
#[test]
fn a_slice_is_refused_where_a_list_of_integers_is_read() {
    let source = "from vassi.postural_features.expressions.temporal import Point\n\
                  Point(\"pose\", 3).shift(slice(2), cross=True).compile()\n";
    assert_eq!(config_rejection(source), "expected a list, got slice");
}

/// A sliced selection in a config file keeps the entries the expression
/// builder keeps for the list the slice stands for.
#[test]
fn a_sliced_selection_reads_the_same_from_both_front_ends() {
    use postural_features::builder::ExprBuilder;
    use postural_features::layout::Layout;
    use postural_features::types::Point as PointKind;

    let body = Layout::new()
        .entry("a")
        .unwrap()
        .entry("b")
        .unwrap()
        .entry("c")
        .unwrap()
        .entry("d")
        .unwrap();
    let from_builder = ExprBuilder::<PointKind>::new("pose", &body)
        .select(&[1usize, 2])
        .unwrap()
        .flatten()
        .names(Some(0), 4, 4)
        .unwrap();

    assert_eq!(select_outcome("slice(1, 3)").unwrap(), from_builder);
}

/// An integer that does not fit is reported with its own digits.
#[test]
fn test_integers_in_a_list_are_never_cut() {
    for (expression, value) in [
        (
            "s.shift([4294967299], cross=False).finalize_shift(\"edge\")",
            "4294967299",
        ),
        (
            "s.shift([-2147483649], cross=False).finalize_shift(\"edge\")",
            "-2147483649",
        ),
        (
            "gradient(s, \"diff\", windows=[4294967299], fill=\"edge\")",
            "4294967299",
        ),
        ("s.absolute([4294967296])", "4294967296"),
        ("s.absolute([-1])", "-1"),
    ] {
        let source = format!(
            "from vassi.postural_features.common import gradient\n\
             from vassi.postural_features.expressions.temporal import Scalar\n\
             s = Scalar(\"s\", 2)\n\
             {expression}.compile()\n"
        );
        let message = load_config_str(&source, "<test>")
            .err()
            .unwrap_or_else(|| panic!("{expression} compiles"))
            .to_string();
        assert!(
            message.contains(&format!(" {value} ")),
            "{expression}: {message}"
        );
    }
}
