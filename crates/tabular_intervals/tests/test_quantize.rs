mod common;

use columnar_store::{ColumnBuffer, ColumnWriter};
use ndarray::IxDyn;
use tabular_intervals::{Error, Float, Integer, IntervalTable};

use columnar_store::Column;

const INVALID_FACTORS: [f64; 5] = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0, -1.0];

fn make_float_table(
    start: Vec<f64>,
    stop: Vec<f64>,
    columns: Vec<(&str, Column)>,
) -> IntervalTable<Float> {
    let mut table = IntervalTable::<Float>::new(start, stop).unwrap();
    for (name, data) in columns {
        table = table.with_column(name, data).unwrap();
    }
    table
}

#[test]
fn quantize_dequantize_roundtrip() {
    let table = make_float_table(
        vec![0.0, 1.0, 2.0],
        vec![0.5, 1.5, 2.5],
        vec![("other", common::column_from_strings(&["a", "b", "c"]))],
    );

    let (quantized, factor) = table.quantize(None).unwrap();
    let dequantized = quantized.dequantize(factor).unwrap();

    assert_eq!(dequantized.start(), vec![0.0, 1.0, 2.0]);
    assert_eq!(dequantized.stop(), vec![0.5, 1.5, 2.5]);
    // Metadata preserved
    assert_eq!(
        common::read_cat_column(&dequantized, "other"),
        vec!["a", "b", "c"]
    );
}

#[test]
fn quantize_integer_valued_floats() {
    let table = make_float_table(vec![0.0, 10.0, 20.0], vec![5.0, 15.0, 25.0], vec![]);

    let (quantized, factor) = table.quantize(None).unwrap();
    assert!((factor - 1.0).abs() < 1e-10);
    assert_eq!(quantized.start(), vec![0, 10, 20]);
    assert_eq!(quantized.stop(), vec![5, 15, 25]);
}

#[test]
fn quantize_with_known_factor() {
    let table = make_float_table(vec![0.0, 1.0, 2.0], vec![0.5, 1.5, 2.5], vec![]);

    let (quantized, factor) = table.quantize(Some(0.5)).unwrap();
    assert!((factor - 0.5).abs() < 1e-10);
    assert_eq!(quantized.start(), vec![0, 2, 4]);
    assert_eq!(quantized.stop(), vec![1, 3, 5]);
}

#[test]
fn quantize_bad_factor_precision_loss() {
    let table = make_float_table(vec![0.0, 1.0, 2.0], vec![0.5, 1.5, 2.5], vec![]);

    let result = table.quantize(Some(0.3));
    assert!(matches!(result, Err(Error::PrecisionLoss { .. })));
}

#[test]
fn quantize_rejects_a_factor_that_is_not_positive_and_finite() {
    let table = make_float_table(vec![0.5], vec![1.0], vec![]);
    let empty = IntervalTable::<Float>::new(vec![], vec![]).unwrap();
    for factor in INVALID_FACTORS {
        for table in [&table, &empty] {
            let result = table.quantize(Some(factor));
            assert!(
                matches!(result, Err(Error::InvalidFactor(_))),
                "factor {factor}, {} rows",
                table.len()
            );
        }
    }
}

#[test]
fn dequantize_rejects_a_factor_that_is_not_positive_and_finite() {
    let table = IntervalTable::<Integer>::new(vec![3], vec![3]).unwrap();
    let empty = IntervalTable::<Integer>::new(vec![], vec![]).unwrap();
    for factor in INVALID_FACTORS {
        for table in [&table, &empty] {
            let result = table.dequantize(factor);
            assert!(
                matches!(result, Err(Error::InvalidFactor(_))),
                "factor {factor}, {} rows",
                table.len()
            );
        }
    }
}

#[test]
fn quantize_rejects_boundaries_outside_int64() {
    let two_pow_63 = 9_223_372_036_854_775_808.0;
    for (stop, factor) in [
        (1.0, Some(1e-30)),
        (1e300, Some(1e-300)),
        (1e300, None),
        (two_pow_63, None),
    ] {
        let table = make_float_table(vec![0.0], vec![stop], vec![]);
        let result = table.quantize(factor);
        assert!(
            matches!(result, Err(Error::QuantizedOutOfRange { .. })),
            "stop {stop}, factor {factor:?}"
        );
    }

    let table = make_float_table(vec![-two_pow_63], vec![0.0], vec![]);
    assert_eq!(table.quantize(None).unwrap().0.start(), vec![i64::MIN]);
}

#[test]
fn quantize_and_dequantize_keep_the_metadata_columns_of_an_empty_table() {
    let table = make_float_table(
        vec![0.0, 1.0],
        vec![0.5, 1.5],
        vec![("label", common::column_from_strings(&["a", "b"]))],
    );
    let label = columnar_store::ColumnKey::new("label");
    let empty = table.slice(0..0).unwrap();

    let (quantized, factor) = empty.quantize(None).unwrap();
    assert_eq!(factor, 1.0);
    assert!(quantized.is_empty());
    assert_eq!(
        quantized.dtype_for(&label).unwrap(),
        table.dtype_for(&label).unwrap()
    );

    let dequantized = quantized.dequantize(0.5).unwrap();
    assert!(dequantized.is_empty());
    let joined = IntervalTable::concatenate(&[&dequantized, &table]).unwrap();
    assert_eq!(common::read_cat_column(&joined, "label"), vec!["a", "b"]);
}

#[test]
fn quantize_gcd_auto_detection() {
    let table = make_float_table(
        vec![0.25, 0.75],
        vec![0.5, 1.0],
        vec![("other", common::column_from_strings(&["a", "b"]))],
    );

    let (quantized, factor) = table.quantize(None).unwrap();
    assert!((factor - 0.25).abs() < 1e-10);
    assert_eq!(quantized.start(), vec![1, 3]);
    assert_eq!(quantized.stop(), vec![2, 4]);
}

#[test]
fn quantize_without_a_common_step() {
    let sqrt = f64::sqrt;
    for (start, stop) in [
        (vec![sqrt(2.0)], vec![sqrt(3.0)]),
        (
            vec![sqrt(2.0), sqrt(5.0), sqrt(11.0)],
            vec![sqrt(3.0), sqrt(7.0), sqrt(13.0)],
        ),
    ] {
        let table = make_float_table(start, stop, vec![]);
        let result = table.quantize(None);
        assert!(
            matches!(result, Err(Error::NoCommonStep)),
            "{:?} to {:?}",
            table.start(),
            table.stop()
        );
    }
}

#[test]
fn quantize_infers_the_step_of_rounded_times() {
    let table = make_float_table(vec![1.53], vec![2.87], vec![]);
    let (quantized, factor) = table.quantize(None).unwrap();
    assert_eq!(factor, 0.01);
    assert_eq!(
        (quantized.start(), quantized.stop()),
        (vec![153], vec![287])
    );
}

/// A day in steps of a millisecond. The float resolution of the quotients
/// passes 1e-9 at 2^23 steps.
#[test]
fn quantize_accepts_exact_steps_far_from_zero() {
    let steps: Vec<i64> = (0..86_400_000).step_by(86_399).collect();
    let seconds: Vec<f64> = steps.iter().map(|&step| step as f64 / 1000.0).collect();
    let table = make_float_table(seconds.clone(), seconds, vec![]);
    for factor in [None, Some(0.001)] {
        let (quantized, used) = table.quantize(factor).unwrap();
        assert_eq!(used, 0.001);
        assert_eq!(quantized.start(), steps);
    }
}

#[test]
fn quantize_refuses_a_hundredth_of_a_step_far_from_zero() {
    let table = make_float_table(vec![0.001], vec![100_000.000_01], vec![]);
    let result = table.quantize(Some(0.001));
    assert!(matches!(result, Err(Error::PrecisionLoss { .. })));
}

#[test]
fn quantize_empty_table() {
    let table = IntervalTable::<Float>::new(vec![], vec![]).unwrap();
    let (quantized, factor) = table.quantize(None).unwrap();
    assert!((factor - 1.0).abs() < 1e-10);
    assert!(quantized.is_empty());
}

#[test]
fn quantize_infinity_error() {
    // Infinity in stop column (start <= stop still holds for inf)
    let table = make_float_table(vec![0.0, 1.0], vec![1.0, f64::INFINITY], vec![]);
    let result = table.quantize(None);
    assert!(matches!(result, Err(Error::NonFiniteValue)));
}

#[test]
fn constructor_rejects_nan_stop() {
    let result = IntervalTable::<Float>::new(vec![0.0], vec![f64::NAN]);
    assert!(matches!(result, Err(Error::NaNValue { row: 0 })));
}

#[test]
fn constructor_rejects_nan_start() {
    let result = IntervalTable::<Float>::new(vec![f64::NAN], vec![1.0]);
    assert!(matches!(result, Err(Error::NaNValue { row: 0 })));
}

#[test]
fn quantize_preserves_metadata() {
    let table = make_float_table(
        vec![0.0, 1.0],
        vec![0.5, 1.5],
        vec![
            ("label", common::column_from_strings(&["A", "B"])),
            ("score", {
                let v = vec![10.0, 20.0];
                let n = v.len();
                ColumnBuffer::from_vec(v).into_column(IxDyn(&[n])).unwrap()
            }),
        ],
    );

    let (quantized, _) = table.quantize(None).unwrap();
    assert_eq!(common::read_cat_column(&quantized, "label"), vec!["A", "B"]);

    let scores = quantized
        .column_values(&columnar_store::TypedKey::<columnar_store::F64>::new(
            "score",
        ))
        .unwrap();
    assert_eq!(scores, vec![10.0, 20.0]);
}

#[test]
fn dequantize_preserves_metadata() {
    let table = common::make_integer_table(
        vec![0, 2, 4],
        vec![1, 3, 5],
        vec![("tag", common::column_from_strings(&["x", "y", "z"]))],
    );

    let result = table.dequantize(0.5).unwrap();
    assert_eq!(result.start(), vec![0.0, 1.0, 2.0]);
    assert_eq!(result.stop(), vec![0.5, 1.5, 2.5]);
    assert_eq!(common::read_cat_column(&result, "tag"), vec!["x", "y", "z"]);
}

#[test]
fn dequantize_empty() {
    let table = IntervalTable::<Integer>::new(vec![], vec![]).unwrap();
    let result = table.dequantize(0.5).unwrap();
    assert!(result.is_empty());
}
