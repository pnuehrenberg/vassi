//! `divide_dt` divides every feature by the time span of that feature.

mod common;

use common::temporal_kernel;
use ndarray::Array2;
use postural_features::builder::cached_scalar;
use postural_features::config::load_config_str;
use postural_features::input::InputData;
use postural_features::primitives::{BroadcastMode, FillMode};

const T: usize = 20;
/// A timestamp whose shifted reads all fall inside the series.
const ROW: usize = 10;

fn source(expression: &str) -> String {
    format!(
        "from vassi.postural_features import concatenate\n\
         from vassi.postural_features.expressions.static import StaticScalar\n\
         from vassi.postural_features.expressions.temporal import Point, Scalar\n\
         s = Scalar(\"s\", 2).select([0])\n\
         u = Scalar(\"s\", 2).select([1])\n\
         p = Point(\"p\", 1)\n\
         q = Point(\"q\", 1)\n\
         weight = StaticScalar(\"weight\", 1)\n\
         {expression}.finalize_shift(\"edge\").compile()\n"
    )
}

/// The features at `ROW`. `s` rises by 1 per timestamp, `u` by 3, `p` moves by
/// (1, 10), and `weight` is 2.
fn features(expression: &str) -> Vec<f64> {
    let scalars = Array2::from_shape_fn((T, 2), |(t, k)| t as f64 * [1.0, 3.0][k]);
    let points = ndarray::Array3::from_shape_fn((T, 1, 2), |(t, _, d)| t as f64 * [1.0, 10.0][d]);
    let other = points.mapv(|value| value * value);
    let weight = ndarray::array![2.0];
    let inputs = InputData::new()
        .add_scalar("s", scalars.view())
        .and_then(|inputs| inputs.add("p", points.view()))
        .and_then(|inputs| inputs.add("q", other.view()))
        .and_then(|inputs| inputs.add_static_scalar("weight", weight.view()))
        .expect("inputs");
    let result = temporal_kernel(&source(expression))
        .compute(&inputs, None)
        .expect("kernel computes");
    result
        .index_axis(ndarray::Axis(0), ROW)
        .iter()
        .copied()
        .collect()
}

/// The names of the features of `expression`.
fn names(expression: &str) -> Vec<String> {
    temporal_kernel(&source(expression))
        .names(Some(0), 4, 4)
        .expect("names")
}

/// The divisor each feature of `expression` gets from `divide_dt`, and the one
/// its name shows.
fn divisors(expression: &str) -> (Vec<f64>, Vec<String>) {
    let divided = format!("{expression}.divide_dt()");
    let sizes = features(expression)
        .iter()
        .zip(features(&divided))
        .map(|(numerator, quotient)| numerator / quotient)
        .collect();
    let shown = names(&divided)
        .iter()
        .map(|name| name.split_once(" / ").expect("a divisor").1.to_string())
        .collect();
    (sizes, shown)
}

fn compile_error(expression: &str) -> String {
    match load_config_str(&source(expression), "<test>") {
        Ok(_) => panic!("{expression} compiles"),
        Err(error) => error.to_string(),
    }
}

#[test]
fn flatten_keeps_the_span_of_each_feature() {
    let displacement = "p.shift([-1, -2], cross=True).to(p, cross=False)";
    assert_eq!(
        features(&format!("{displacement}.flatten().divide_dt()")),
        [1.0, 10.0, 1.0, 10.0]
    );
    assert_eq!(
        features(&format!("{displacement}.divide_dt().flatten()")),
        [1.0, 10.0, 1.0, 10.0]
    );
}

#[test]
fn select_keeps_the_span_of_each_feature() {
    let shifted = "s.shift([1, 2, 4], cross=True)";
    assert_eq!(
        features(&format!("{shifted}.select([2, 0]).divide_dt()")),
        [14.0 / 4.0, 11.0]
    );
    assert_eq!(
        features(&format!("{shifted}.divide_dt().select([2, 0])")),
        [14.0 / 4.0, 11.0]
    );
}

#[test]
fn a_feature_after_a_concatenation_keeps_its_span() {
    assert_eq!(
        features(
            "concatenate([s.shift([1], cross=False), s.shift([2, 5], cross=True)])\
             .select([2, 1, 0]).divide_dt()"
        ),
        [3.0, 6.0, 11.0]
    );
}

#[test]
fn a_single_operand_is_paired_with_every_feature_of_the_other() {
    assert_eq!(
        features(
            "s.shift([1, 2], cross=True).subtract(s.shift([-1], cross=False), cross=False)\
             .divide_dt()"
        ),
        [1.0, 1.0]
    );
    assert_eq!(
        features(
            "s.shift([1, 2], cross=True).subtract(s.shift([-1, -4], cross=True), cross=True)\
             .divide_dt()"
        ),
        [1.0, 1.0, 1.0, 1.0]
    );
}

#[test]
fn stacked_shifts_add_up() {
    assert_eq!(
        features(
            "s.shift([1], cross=False).shift([2], cross=False)\
             .subtract(s.shift([-1], cross=False), cross=False).divide_dt()"
        ),
        [1.0]
    );
    assert_eq!(
        features("s.shift([1, 2], cross=True).shift([3], cross=False).divide_dt()"),
        [14.0 / 4.0, 3.0]
    );
}

#[test]
fn shifting_a_difference_keeps_its_span() {
    assert_eq!(
        features(
            "s.shift([-1], cross=False).subtract(s, cross=False)\
             .shift([-3], cross=False).divide_dt()"
        ),
        [-1.0]
    );
}

#[test]
fn a_scaled_difference_keeps_its_span() {
    let difference = "s.shift([1], cross=False).subtract(s.shift([-1], cross=False), cross=False)";
    assert_eq!(
        features(&format!("{difference}.multiply(2.0).divide_dt()")),
        [2.0]
    );
    assert_eq!(
        features(&format!(
            "{difference}.multiply(weight, cross=False).divide_dt()"
        )),
        [2.0]
    );
}

#[test]
fn a_finalized_operand_sits_at_the_unshifted_timestamp() {
    let finalized = "s.shift([-1], cross=False).finalize_shift(\"edge\")";
    assert_eq!(
        features(&format!(
            "{finalized}.shift([-3], cross=False).subtract({finalized}, cross=False).divide_dt()"
        )),
        [-1.0]
    );
}

#[test]
fn a_divided_difference_divides_again_by_the_same_span() {
    assert_eq!(
        features(
            "s.shift([-2], cross=False).subtract(s, cross=False)\
             .divide_dt().divide_dt()"
        ),
        [-0.5]
    );
}

#[test]
fn a_reduction_over_equal_spans_divides_by_that_span() {
    // |s(t-2) - s(t)| and |s(t-4) - s(t-2)|, each across 2 timestamps.
    let steps = "s.shift([-2, -4], cross=True).subtract(s.shift([0, -2], cross=True), cross=False)";
    assert_eq!(features(&format!("{steps}.sum().divide_dt()")), [-2.0]);
    assert_eq!(
        features(&format!(
            "{steps}.sum().multiply(weight, cross=False).divide_dt()"
        )),
        [-4.0]
    );
    assert_eq!(
        features(
            "concatenate([s.shift([-2], cross=False), u.shift([-2], cross=False)])\
             .max().divide_dt()"
        ),
        [12.0]
    );
}

#[test]
fn a_reduction_over_different_spans_is_an_error() {
    let shifted = "s.shift([1, 2], cross=True)";
    for reduction in ["sum()", "mean()", "min()", "max()"] {
        let message = compile_error(&format!("{shifted}.{reduction}.divide_dt()"));
        assert!(
            message.contains("Call divide_dt() before the reduction"),
            "{reduction}: {message}"
        );
    }
    let message = compile_error(
        "s.shift([1], cross=False).max(s.shift([2], cross=False), cross=False).divide_dt()",
    );
    assert!(
        message.contains("Call divide_dt() before the reduction"),
        "{message}"
    );
    assert_eq!(
        features(&format!("{shifted}.divide_dt().sum()")),
        [11.0 + 6.0]
    );
}

#[test]
fn a_bound_without_a_shift_leaves_the_span_alone() {
    assert_eq!(
        features("s.shift([-2], cross=False).max(0.0).divide_dt()"),
        [4.0]
    );
    assert_eq!(
        features("s.shift([-2], cross=False).max(u, cross=False).divide_dt()"),
        [15.0]
    );
}

#[test]
fn one_zero_span_among_several_is_an_error() {
    for expression in [
        "s.shift([0, 2], cross=True)",
        "s.shift([1, 2], cross=True).subtract(s.shift([1, -2], cross=True), cross=False)",
        "s.shift([2, 1], cross=True).shift([-2], cross=False)",
    ] {
        let message = compile_error(&format!("{expression}.divide_dt()"));
        assert!(
            message.contains("cannot divide by a time of zero"),
            "{message}"
        );
    }
}

#[test]
fn the_name_shows_the_span_that_is_divided_by() {
    let shift = |offset: i32| format!("s.shift([{offset}], cross=False)");
    let difference = format!("{}.subtract({}, cross=False)", shift(-1), shift(1));
    for (expression, shown) in [
        (shift(3), -3),
        (format!("{}.shift([-1], cross=False)", shift(3)), -2),
        (format!("{}.shift([0], cross=False)", shift(2)), -2),
        (difference.clone(), -2),
        (format!("{difference}.multiply(2.0)"), -2),
        (format!("{}.max(s, cross=False)", shift(-2)), 2),
        (
            format!("{}.min(s, cross=False).subtract(s, cross=False)", shift(-2)),
            -2,
        ),
        (
            // The difference runs from `b - a` to `a - b`.
            format!(
                "{difference}.subtract({}.subtract({}, cross=False), cross=False)",
                shift(1),
                shift(-1)
            ),
            -2,
        ),
        (
            // A finalized sample keeps its timestamp.
            format!(
                "{}.subtract({}.finalize_shift(\"edge\"), cross=False)",
                shift(3),
                shift(-1)
            ),
            4,
        ),
        (
            format!(
                "{}.finalize_shift(\"edge\").shift([2], cross=False)",
                shift(-1)
            ),
            -2,
        ),
    ] {
        assert_eq!(
            divisors(&expression),
            (vec![f64::from(shown).abs()], vec![format!("dt({shown})")]),
            "{expression}"
        );
    }
}

#[test]
fn a_reduction_with_an_unshifted_sample_runs_from_its_first_operand_to_its_second() {
    for reduction in ["max", "min", "mean"] {
        for (left, right, shown) in [
            ("s.shift([-2], cross=False)", "s", 2),
            (
                "s.shift([-2], cross=False)",
                "s.shift([-4], cross=False).finalize_shift(\"edge\")",
                -2,
            ),
        ] {
            let (sizes, names) = divisors(&format!("{left}.{reduction}({right}, cross=False)"));
            assert_eq!(
                names,
                [format!("dt({shown})")],
                "{left} {reduction} {right}"
            );
            assert!((sizes[0] - 2.0).abs() < 1e-12, "{sizes:?}");
        }
    }
}

#[test]
fn a_finalized_difference_sits_at_the_row() {
    let velocity = "s.shift([-1], cross=False).subtract(s.shift([1], cross=False), cross=False)\
                    .divide_dt().finalize_shift(\"edge\")";
    assert_eq!(
        divisors(&format!(
            "u.shift([3], cross=False).multiply({velocity}, cross=False)"
        ))
        .0,
        [3.0]
    );
}

#[test]
fn a_maximum_of_opposite_shifts_has_a_span_without_a_direction() {
    let maximum = "s.shift([1], cross=False).max(s.shift([-1], cross=False), cross=False)";
    let name = "max(s.0.t(+1), s.0.t(-1))";
    assert_eq!(divisors(maximum), (vec![1.0], vec![format!("dt({name})")]));
    assert_eq!(
        divisors("concatenate([s.shift([1], cross=False), s.shift([-1], cross=False)]).max()"),
        (vec![1.0], vec![format!("dt({name})")])
    );
    assert_eq!(
        names(&format!(
            "{maximum}.divide_dt().finalize_shift(\"edge\").define(\"rate\").shift([0], cross=False)"
        )),
        ["rate(s.0.t(+1), s.0.t(-1)).t(+0)"]
    );
}

#[test]
fn a_shift_after_a_reduction_moves_every_feature_behind_it() {
    // Samples 1 to either side of the row become the samples at 0 and 2, or
    // at 2 and 4.
    let maximum = "s.shift([1], cross=False).max(s.shift([-1], cross=False), cross=False)";
    for expression in [
        format!("{maximum}.shift([1], cross=False)"),
        format!("{maximum}.shift([3], cross=False)"),
        // The unshifted operand moves as well, to 1 beside 3.
        "s.shift([-2], cross=False).max(s, cross=False).shift([-1], cross=False)".to_string(),
        "s.shift([-3], cross=False).max(s.shift([-1], cross=False), cross=False)".to_string(),
    ] {
        let message = compile_error(&format!("{expression}.divide_dt()"));
        assert!(
            message.contains("Call divide_dt() before the reduction"),
            "{expression}: {message}"
        );
    }
}

#[test]
fn a_displacement_whose_ends_moved_apart_repeats_its_numerator() {
    let ends = "p.shift([1], cross=False).to(q.shift([0], cross=False), cross=False)";
    let displacement = "p.shift([0], cross=False).to(q.shift([-1], cross=False), cross=False)";
    let angle = format!("{displacement}.angle({ends}, cross=False)");
    let (sizes, shown) = divisors(&angle);
    assert_eq!(sizes, [2.0]);
    assert!(shown[0].starts_with("dt(angle("), "{shown:?}");
}

#[test]
fn an_operand_joins_every_feature_behind_a_reduction() {
    let maximum = "s.shift([1], cross=False).max(s.shift([-1], cross=False), cross=False)";
    // s(t+1) - s(t) and s(t-1) - s(t), each across 1 timestamp.
    assert_eq!(
        divisors(&format!("{maximum}.subtract(s, cross=False)")).0,
        [1.0]
    );
    // With `u` at the row, the steps cover 2 and 4 timestamps.
    let steps = "s.shift([-2, -4], cross=True).subtract(s.shift([0, -2], cross=True), cross=False)";
    assert_eq!(
        divisors(&format!("{steps}.multiply(u, cross=True)")).0,
        [2.0, 4.0]
    );
    for expression in [
        format!("{steps}.sum().multiply(u, cross=False)"),
        format!("{steps}.multiply(u, cross=True).sum()"),
        format!("{steps}.sum().subtract(s, cross=False)"),
    ] {
        let message = compile_error(&format!("{expression}.divide_dt()"));
        assert!(
            message.contains("cover different times"),
            "{expression}: {message}"
        );
    }
}

/// Names are read before compilation, which is where the cycle is refused.
#[test]
fn a_cache_that_refers_to_itself_still_has_names() {
    let cached = cached_scalar("loop", 1)
        .shift(&[-1], BroadcastMode::Cross)
        .expect("a shift")
        .divide_dt()
        .finalize_shift(FillMode::Edge)
        .cache("loop");
    assert_eq!(cached.names(Some(0), 4, 4).expect("names").len(), 1);
    assert!(cached.compile().is_err());
}
