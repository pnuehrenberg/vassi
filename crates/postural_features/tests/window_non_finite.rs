//! Window aggregations over data with infinities and NaN.

use ndarray::Array1;
use postural_features::prelude::*;

/// Every aggregation over a series with infinities and NaN equals the
/// aggregation of each window alone, before, while and after the window
/// contains them.
#[test]
fn test_non_finite_values_leave_no_trace_in_later_windows() {
    const INF: f64 = f64::INFINITY;
    const NAN: f64 = f64::NAN;
    let aggregations = [
        Aggregation::Min,
        Aggregation::Max,
        Aggregation::Mean,
        Aggregation::Quantile(0.5),
        Aggregation::Quantile(0.25),
    ];
    let aggregator = WindowAggregator::new(
        5,
        aggregations.to_vec(),
        Some(vec![(0.0, 1.0), (0.0, 0.4), (0.6, 1.0)]),
    )
    .unwrap();

    for (first, second) in [
        (INF, 1.0),
        (-INF, 1.0),
        (INF, INF),
        (INF, -INF),
        (INF, NAN),
        (NAN, -INF),
        (NAN, NAN),
    ] {
        let mut series = Array1::from_shape_fn(24, |t| (t * 7 % 11) as f64);
        series[8] = first;
        series[10] = second;

        let dense = aggregator
            .aggregate_1d(&series.view(), None, MemoryLayout::C)
            .unwrap();
        for t in 0..series.len() {
            let alone = aggregator
                .aggregate_1d(&series.view(), Some(&[t]), MemoryLayout::C)
                .unwrap();
            for channel in 0..dense.ncols() {
                let (got, want) = (dense[[t, channel]], alone[[0, channel]]);
                assert!(
                    got == want || (got.is_nan() && want.is_nan()),
                    "{first} and {second}: t={t}, channel {channel}: {got} against {want}"
                );
                let clean = !(6..=12).contains(&t);
                assert!(!clean || got.is_finite(), "t={t}, channel {channel}: {got}");
            }
        }
    }
}

#[test]
fn test_mean_and_quantiles_of_a_window_with_an_infinity() {
    const INF: f64 = f64::INFINITY;
    // Mean, median and first quartile of the middle window.
    for (window, expected) in [
        ([1.0, 2.0, INF], [INF, 2.0, 1.5]),
        ([1.0, 2.0, -INF], [-INF, 1.0, -INF]),
        ([1.0, INF, INF], [INF, INF, INF]),
        ([INF, INF, INF], [INF, INF, INF]),
        ([-INF, -INF, -INF], [-INF, -INF, -INF]),
        ([-INF, 1.0, INF], [f64::NAN, 1.0, -INF]),
    ] {
        let aggregator = WindowAggregator::new(
            3,
            vec![
                Aggregation::Mean,
                Aggregation::Quantile(0.5),
                Aggregation::Quantile(0.25),
            ],
            None,
        )
        .unwrap();
        let series = Array1::from_vec(window.to_vec());
        let result = aggregator
            .aggregate_1d(&series.view(), None, MemoryLayout::C)
            .unwrap();
        for (channel, want) in expected.into_iter().enumerate() {
            let got = result[[1, channel]];
            assert!(
                got == want || (got.is_nan() && want.is_nan()),
                "{window:?}, channel {channel}: {got} against {want}"
            );
        }
    }
}
