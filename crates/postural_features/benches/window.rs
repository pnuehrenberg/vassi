//! Benchmarks for sliding window aggregation.
//!
//! For more stable measurements, run with fixed thread count:
//!   RAYON_NUM_THREADS=4 cargo bench --bench window

use criterion::{
    BenchmarkGroup, BenchmarkId, Criterion, black_box, criterion_group, criterion_main,
    measurement::WallTime,
};
use ndarray::Array3;
use postural_features::prelude::*;
use std::sync::Arc;
use std::time::Duration;

fn benchmark_group<'a>(c: &'a mut Criterion, name: &str) -> BenchmarkGroup<'a, WallTime> {
    let mut group = c.benchmark_group(name);
    group.warm_up_time(Duration::from_secs(3));
    group.measurement_time(Duration::from_secs(10));
    group.sample_size(200);
    group.noise_threshold(0.03);
    group
}

fn make_test_data(t_len: usize, n_points: usize) -> Array3<f64> {
    let mut data = Array3::<f64>::zeros((t_len, n_points, 2));
    for t in 0..t_len {
        for n in 0..n_points {
            data[[t, n, 0]] = (t + n) as f64;
            data[[t, n, 1]] = (t * 2 + n) as f64;
        }
    }
    data
}

/// Pre-compute first-pass kernel output for window benchmarks.
fn make_first_pass(t_len: usize, k: usize) -> Array3<f64> {
    let mut data = Array3::<f64>::zeros((t_len, k, 1));
    for t in 0..t_len {
        for feat in 0..k {
            data[[t, feat, 0]] = (t * k + feat) as f64 * 0.1;
        }
    }
    data
}

// ============================================================================
// Aggregation benchmarks (aggregate only, no kernel compute)
// ============================================================================

fn window_size_scaling(c: &mut Criterion) {
    let mut group = benchmark_group(c, "window/window_size");

    let t_len = 10000;
    let k = 50;
    let data = make_first_pass(t_len, k);

    for window_size in [11, 91, 201] {
        let wa = WindowAggregator::new(
            window_size,
            vec![Aggregation::Min, Aggregation::Max, Aggregation::Mean],
            None,
        )
        .unwrap();
        group.bench_with_input(
            BenchmarkId::new("min_max_mean", window_size),
            &data,
            |b, data| {
                b.iter(|| {
                    wa.aggregate(black_box(data), None, MemoryLayout::C)
                        .unwrap()
                });
            },
        );
    }

    group.finish();
}

fn feature_count_scaling(c: &mut Criterion) {
    let mut group = benchmark_group(c, "window/feature_count");

    let t_len = 10000;

    for k in [10, 50, 100, 200, 500, 1000] {
        let data = make_first_pass(t_len, k);
        let wa = WindowAggregator::new(
            91,
            vec![Aggregation::Min, Aggregation::Max, Aggregation::Mean],
            None,
        )
        .unwrap();
        group.bench_with_input(BenchmarkId::new("min_max_mean", k), &data, |b, data| {
            b.iter(|| {
                wa.aggregate(black_box(data), None, MemoryLayout::C)
                    .unwrap()
            });
        });
    }

    group.finish();
}

fn time_length_scaling(c: &mut Criterion) {
    let mut group = benchmark_group(c, "window/time_length");

    let k = 50;

    for t_len in [100, 1000, 10000] {
        let data = make_first_pass(t_len, k);
        let wa = WindowAggregator::new(
            91,
            vec![Aggregation::Min, Aggregation::Max, Aggregation::Mean],
            None,
        )
        .unwrap();
        group.bench_with_input(BenchmarkId::new("min_max_mean", t_len), &data, |b, data| {
            b.iter(|| {
                wa.aggregate(black_box(data), None, MemoryLayout::C)
                    .unwrap()
            });
        });
    }

    group.finish();
}

fn aggregation_type_scaling(c: &mut Criterion) {
    let mut group = benchmark_group(c, "window/aggregation_type");

    let t_len = 10000;
    let k = 50;
    let data = make_first_pass(t_len, k);

    // min/max/mean only
    let wa_basic = WindowAggregator::new(
        91,
        vec![Aggregation::Min, Aggregation::Max, Aggregation::Mean],
        None,
    )
    .unwrap();
    group.bench_with_input(BenchmarkId::new("min_max_mean", k), &data, |b, data| {
        b.iter(|| {
            wa_basic
                .aggregate(black_box(data), None, MemoryLayout::C)
                .unwrap()
        });
    });

    // min/max/mean + quantile
    let wa_mixed = WindowAggregator::new(
        91,
        vec![
            Aggregation::Min,
            Aggregation::Max,
            Aggregation::Mean,
            Aggregation::Quantile(0.5),
        ],
        None,
    )
    .unwrap();
    group.bench_with_input(
        BenchmarkId::new("min_max_mean_median", k),
        &data,
        |b, data| {
            b.iter(|| {
                wa_mixed
                    .aggregate(black_box(data), None, MemoryLayout::C)
                    .unwrap()
            });
        },
    );

    // Quantile-only
    let wa_quantile = WindowAggregator::new(
        91,
        vec![
            Aggregation::Quantile(0.25),
            Aggregation::Quantile(0.5),
            Aggregation::Quantile(0.75),
        ],
        None,
    )
    .unwrap();
    group.bench_with_input(BenchmarkId::new("quantiles_only", k), &data, |b, data| {
        b.iter(|| {
            wa_quantile
                .aggregate(black_box(data), None, MemoryLayout::C)
                .unwrap()
        });
    });

    group.finish();
}

// ============================================================================
// Sparse vs dense benchmarks
// ============================================================================

fn sparse_vs_dense(c: &mut Criterion) {
    let mut group = benchmark_group(c, "window/sparse_vs_dense");

    let t_len = 10000;
    let data = make_test_data(t_len, 33);
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    // Build a kernel for first-pass (10 features)
    let coords = ExprBuilder::<Point>::new("pose", 33);
    let n = 10;
    let p1 = coords.select(&(0..n).collect::<Vec<_>>()).unwrap();
    let p2 = coords.select(&(n..2 * n).collect::<Vec<_>>()).unwrap();
    let mag = p1.to(&p2, false).unwrap().magnitude();
    let kernel = mag.compile().unwrap();

    let wa = WindowAggregator::new(
        91,
        vec![Aggregation::Min, Aggregation::Max, Aggregation::Mean],
        None,
    )
    .unwrap();

    let kernel = Arc::new(kernel);
    let wa = Arc::new(wa);

    // Dense (all timesteps)
    group.bench_function("dense", |b| {
        b.iter(|| {
            black_box(
                WindowedKernel::new(Arc::clone(&kernel), Arc::clone(&wa))
                    .compute(black_box(&inputs), None, MemoryLayout::C)
                    .unwrap(),
            )
        });
    });

    // Sparse at various densities
    for (label, pct) in [("10pct", 0.10), ("50pct", 0.50), ("90pct", 0.90)] {
        let n_indices = (t_len as f64 * pct) as usize;
        let step = t_len / n_indices;
        let at: Vec<usize> = (0..n_indices).map(|i| i * step).collect();

        group.bench_function(BenchmarkId::new("sparse", label), |b| {
            b.iter(|| {
                black_box(
                    WindowedKernel::new(Arc::clone(&kernel), Arc::clone(&wa))
                        .compute(black_box(&inputs), Some(black_box(&at)), MemoryLayout::C)
                        .unwrap(),
                )
            });
        });
    }

    group.finish();
}

// ============================================================================
// End-to-end: kernel + window
// ============================================================================

fn end_to_end(c: &mut Criterion) {
    let mut group = benchmark_group(c, "window/end_to_end");

    let t_len = 10000;
    let data = make_test_data(t_len, 33);
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    let coords = ExprBuilder::<Point>::new("pose", 33);
    let p1 = coords.select(&[0, 1, 2, 3, 4]).unwrap();
    let p2 = coords.select(&[5, 6, 7, 8, 9]).unwrap();
    let mag = p1.to(&p2, false).unwrap().magnitude();
    let kernel = mag.compile().unwrap();

    // Kernel only
    group.bench_function("kernel_only", |b| {
        b.iter(|| kernel.compute(black_box(&inputs), None).unwrap());
    });

    // Kernel + window
    let wa = WindowAggregator::new(
        91,
        vec![Aggregation::Min, Aggregation::Max, Aggregation::Mean],
        None,
    )
    .unwrap();
    let kernel = Arc::new(kernel);
    let wa = Arc::new(wa);
    group.bench_function("kernel_plus_window", |b| {
        b.iter(|| {
            black_box(
                WindowedKernel::new(Arc::clone(&kernel), Arc::clone(&wa))
                    .compute(black_box(&inputs), None, MemoryLayout::C)
                    .unwrap(),
            )
        });
    });

    group.finish();
}

// ============================================================================
// Slices
// ============================================================================

fn slices_scaling(c: &mut Criterion) {
    let mut group = benchmark_group(c, "window/slices");

    let t_len = 10000;
    let k = 50;
    let data = make_first_pass(t_len, k);

    // No slices (full window)
    let wa_no_slices =
        WindowAggregator::new(91, vec![Aggregation::Min, Aggregation::Max], None).unwrap();
    group.bench_with_input(BenchmarkId::new("min_max", "1_slice"), &data, |b, data| {
        b.iter(|| {
            wa_no_slices
                .aggregate(black_box(data), None, MemoryLayout::C)
                .unwrap()
        });
    });

    // 2 slices
    let wa_2 = WindowAggregator::new(
        91,
        vec![Aggregation::Min, Aggregation::Max],
        Some(vec![(0.0, 0.5), (0.5, 1.0)]),
    )
    .unwrap();
    group.bench_with_input(BenchmarkId::new("min_max", "2_slices"), &data, |b, data| {
        b.iter(|| {
            wa_2.aggregate(black_box(data), None, MemoryLayout::C)
                .unwrap()
        });
    });

    // 4 slices
    let wa_4 = WindowAggregator::new(
        91,
        vec![Aggregation::Min, Aggregation::Max],
        Some(vec![(0.0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.0)]),
    )
    .unwrap();
    group.bench_with_input(BenchmarkId::new("min_max", "4_slices"), &data, |b, data| {
        b.iter(|| {
            wa_4.aggregate(black_box(data), None, MemoryLayout::C)
                .unwrap()
        });
    });

    group.finish();
}

// ============================================================================
// Layout comparison: C vs Fortran order
// ============================================================================

fn layout_comparison(c: &mut Criterion) {
    let mut group = benchmark_group(c, "window/layout");

    let t_len = 10000;

    for k in [50, 200, 1000] {
        let data = make_first_pass(t_len, k);
        let wa = WindowAggregator::new(
            91,
            vec![Aggregation::Min, Aggregation::Max, Aggregation::Mean],
            None,
        )
        .unwrap();

        group.bench_with_input(BenchmarkId::new("C", k), &data, |b, data| {
            b.iter(|| {
                wa.aggregate(black_box(data), None, MemoryLayout::C)
                    .unwrap()
            });
        });
        group.bench_with_input(BenchmarkId::new("F", k), &data, |b, data| {
            b.iter(|| {
                wa.aggregate(black_box(data), None, MemoryLayout::Fortran)
                    .unwrap()
            });
        });
    }

    group.finish();
}

// ============================================================================
// Realistic workload: quantiles + slices
// ============================================================================

fn realistic_quantile_slices(c: &mut Criterion) {
    let mut group = benchmark_group(c, "window/realistic");

    let t_len = 20000;
    let k = 150;
    let data = make_first_pass(t_len, k);

    let wa = WindowAggregator::new(
        91,
        vec![
            Aggregation::Quantile(0.1),
            Aggregation::Quantile(0.5),
            Aggregation::Quantile(1.0),
        ],
        Some(vec![
            (0.0, 1.0 / 3.0),
            (1.0 / 3.0, 2.0 / 3.0),
            (2.0 / 3.0, 1.0),
        ]),
    )
    .unwrap();

    group.bench_with_input(
        BenchmarkId::new("q3_s3", format!("T{t_len}_K{k}")),
        &data,
        |b, data| {
            b.iter(|| {
                wa.aggregate(black_box(data), None, MemoryLayout::C)
                    .unwrap()
            });
        },
    );

    let wa_basic = WindowAggregator::new(
        91,
        vec![Aggregation::Min, Aggregation::Max, Aggregation::Mean],
        Some(vec![
            (0.0, 1.0 / 3.0),
            (1.0 / 3.0, 2.0 / 3.0),
            (2.0 / 3.0, 1.0),
        ]),
    )
    .unwrap();

    group.bench_with_input(
        BenchmarkId::new("min_max_mean_s3", format!("T{t_len}_K{k}")),
        &data,
        |b, data| {
            b.iter(|| {
                wa_basic
                    .aggregate(black_box(data), None, MemoryLayout::C)
                    .unwrap()
            });
        },
    );

    group.finish();
}

criterion_group!(
    window_benches,
    window_size_scaling,
    feature_count_scaling,
    time_length_scaling,
    aggregation_type_scaling,
    sparse_vs_dense,
    end_to_end,
    slices_scaling,
    layout_comparison,
    realistic_quantile_slices,
);
criterion_main!(window_benches);
