//! Benchmarks for postural_features
//!
//! For more stable measurements, run with fixed thread count:
//!   RAYON_NUM_THREADS=4 cargo bench

#[path = "../tests/common/specialized.rs"]
mod specialized;

use criterion::{
    BenchmarkGroup, BenchmarkId, Criterion, black_box, criterion_group, criterion_main,
    measurement::WallTime,
};
use ndarray::Array3;
use postural_features::prelude::*;
use std::time::Duration;

/// Create a benchmark group with stable measurement configuration.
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

fn kernel_execution_benchmarks(c: &mut Criterion) {
    let mut group = benchmark_group(c, "kernel_execution");

    // Benchmark varying time lengths
    for t_len in [100, 1000, 10000].iter() {
        let data = make_test_data(*t_len, 33); // 33 points typical for pose
        let inputs = InputData::new().add("pose", data.view()).unwrap();

        // Simple magnitude computation
        let coords = ExprBuilder::<Point>::new("pose", 33);
        let p1 = coords.select(&[0, 1, 2, 3, 4]).unwrap();
        let p2 = coords.select(&[5, 6, 7, 8, 9]).unwrap();
        let vec = p1.to(&p2, false).unwrap();
        let mag = vec.magnitude();
        let kernel = mag.compile().unwrap();

        group.bench_with_input(
            BenchmarkId::new("magnitude_5feat", t_len),
            &inputs,
            |b, inputs| {
                b.iter(|| kernel.compute(black_box(inputs), None).unwrap());
            },
        );
    }

    // Benchmark varying feature counts (cross product)
    for n_feat in [3, 5, 10].iter() {
        let data = make_test_data(1000, 33);
        let inputs = InputData::new().add("pose", data.view()).unwrap();

        let coords = ExprBuilder::<Point>::new("pose", 33);
        let indices: Vec<usize> = (0..*n_feat).collect();
        let p = coords.select(&indices).unwrap();
        let vec = p.to(&p, true).unwrap(); // Cross product: n^2 features
        let mag = vec.magnitude();
        let kernel = mag.compile().unwrap();

        let expected_features = n_feat * n_feat;
        group.bench_with_input(
            BenchmarkId::new("cross_magnitude", expected_features),
            &inputs,
            |b, inputs| {
                b.iter(|| kernel.compute(black_box(inputs), None).unwrap());
            },
        );
    }

    group.finish();
}

fn compilation_benchmarks(c: &mut Criterion) {
    let mut group = benchmark_group(c, "compilation");

    // Simple expression
    group.bench_function("simple_magnitude", |b| {
        b.iter(|| {
            let coords = ExprBuilder::<Point>::new("pose", 33);
            let p1 = coords.select(&[0, 1, 2]).unwrap();
            let p2 = coords.select(&[3, 4, 5]).unwrap();
            let vec = p1.to(&p2, false).unwrap();
            let mag = vec.magnitude();
            black_box(mag.compile().unwrap())
        });
    });

    // Complex expression
    group.bench_function("velocity_pipeline", |b| {
        b.iter(|| {
            let coords = ExprBuilder::<Point>::new("pose", 33);
            let current = coords.select(&[0, 1, 2, 3, 4]).unwrap();
            let previous = current.shift(&[-1], BroadcastMode::ElementWise).unwrap();
            let velocity = current
                .to(&previous, false)
                .unwrap()
                .magnitude()
                .divide(1.0 / 30.0)
                .unwrap()
                .finalize_shift(FillMode::Edge);
            black_box(velocity.compile().unwrap())
        });
    });

    // Many features
    let wide = joined_distances(256);
    group.bench_function("joined_distances_256", |b| {
        b.iter(|| black_box(wide.compile().unwrap()));
    });

    group.finish();
}

fn index_mapper_benchmarks(c: &mut Criterion) {
    use postural_features::physical::IndexMapper;

    let mut group = benchmark_group(c, "index_mapper");

    // Identity mapper
    let identity = IndexMapper::identity();
    group.bench_function("identity_resolve", |b| {
        b.iter(|| {
            for k in 0..1000 {
                black_box(identity.resolve(k));
            }
        });
    });

    // Cross mapper (10x10)
    let cross = IndexMapper::cross(IndexMapper::identity(), IndexMapper::identity(), 10);
    group.bench_function("cross_10x10_resolve", |b| {
        b.iter(|| {
            for k in 0..100 {
                black_box(cross.resolve(k));
            }
        });
    });

    // Gather mapper
    let gather = IndexMapper::gather((0..100).collect());
    group.bench_function("gather_100_resolve", |b| {
        b.iter(|| {
            for k in 0..100 {
                black_box(gather.resolve(k));
            }
        });
    });

    group.finish();
}

fn parallel_scaling_benchmarks(c: &mut Criterion) {
    let mut group = benchmark_group(c, "parallel_scaling");

    // Large workload to see parallel benefits
    let data = make_test_data(10000, 33);
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    let coords = ExprBuilder::<Point>::new("pose", 33);
    let indices: Vec<usize> = (0..10).collect();
    let p = coords.select(&indices).unwrap();
    let vec = p.to(&p, true).unwrap(); // 100 features
    let mag = vec.magnitude();
    let kernel = mag.compile().unwrap();

    group.bench_function("parallel_10k_100feat", |b| {
        b.iter(|| kernel.compute(black_box(&inputs), None).unwrap());
    });

    group.finish();
}

fn simd_scaling_benchmarks(c: &mut Criterion) {
    let mut group = benchmark_group(c, "simd_scaling");

    let t_len = 10000;
    let data = make_test_data(t_len, 33);
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    // Test feature counts: 1-8 (basic scaling), 9, 12, 13, 16 (worst/best case SIMD)
    // 4, 8, 12, 16 = best case (perfect multiples of 4)
    // 1, 5, 9, 13 = worst case (1 extra feature requiring partial batch)
    let feature_counts = [1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 13, 16];

    for n_feat in feature_counts.iter() {
        let from_indices: Vec<usize> = (0..*n_feat).collect();
        let to_indices: Vec<usize> = (*n_feat..(2 * n_feat)).collect();

        // Build kernel
        let coords = ExprBuilder::<Point>::new("pose", 33);
        let p1 = coords.select(&from_indices).unwrap();
        let p2 = coords.select(&to_indices).unwrap();
        let vec = p1.to(&p2, false).unwrap();
        let mag = vec.magnitude();

        let kernel = mag.compile().unwrap();

        // JIT execution
        group.bench_with_input(BenchmarkId::new("jit", n_feat), &inputs, |b, inputs| {
            b.iter(|| kernel.compute(black_box(inputs), None).unwrap());
        });
    }

    group.finish();
}

fn time_scaling_benchmarks(c: &mut Criterion) {
    let mut group = benchmark_group(c, "time_scaling");

    // Test varying time lengths
    for t_len in [1000, 10000, 20000].iter() {
        let data = make_test_data(*t_len, 33);
        let inputs = InputData::new().add("pose", data.view()).unwrap();

        let from_indices: Vec<usize> = (0..5).collect();
        let to_indices: Vec<usize> = (5..10).collect();

        // Build kernel
        let coords = ExprBuilder::<Point>::new("pose", 33);
        let p1 = coords.select(&from_indices).unwrap();
        let p2 = coords.select(&to_indices).unwrap();
        let vec = p1.to(&p2, false).unwrap();
        let mag = vec.magnitude();
        let kernel = mag.compile().unwrap();

        group.bench_with_input(
            BenchmarkId::new("magnitude_5feat", t_len),
            &inputs,
            |b, inputs| {
                b.iter(|| kernel.compute(black_box(inputs), None).unwrap());
            },
        );
    }

    group.finish();
}

fn specialized_comparison_benchmarks(c: &mut Criterion) {
    let mut group = benchmark_group(c, "specialized_comparison");

    let data = make_test_data(10000, 33);
    let inputs = InputData::new().add("pose", data.view()).unwrap();
    let point_indices: Vec<usize> = (0..10).collect();

    // --- Speed ---
    // Specialized kernel
    group.bench_function("speed_specialized", |b| {
        b.iter(|| specialized::speed(black_box(&data), &point_indices));
    });

    // Builder kernel
    // previous.to(&current) = current - previous = P(t) - P(t-1)
    let coords = ExprBuilder::<Point>::new("pose", 33);
    let current = coords.select(&point_indices).unwrap();
    let previous = current.shift(&[-1], BroadcastMode::ElementWise).unwrap();
    let speed_expr = previous.to(&current, false).unwrap().magnitude();
    let speed_kernel = speed_expr.compile().unwrap();

    group.bench_function("speed_builder", |b| {
        b.iter(|| speed_kernel.compute(black_box(&inputs), None).unwrap());
    });

    // --- Velocity ---
    group.bench_function("velocity_specialized", |b| {
        b.iter(|| specialized::velocity(black_box(&data), &point_indices));
    });

    // Builder kernel returns same thing (displacement vectors)
    // previous.to(&current) = current - previous = P(t) - P(t-1)
    let coords = ExprBuilder::<Point>::new("pose", 33);
    let current = coords.select(&point_indices).unwrap();
    let previous = current.shift(&[-1], BroadcastMode::ElementWise).unwrap();
    let velocity_expr = previous.to(&current, false).unwrap();
    let velocity_kernel = velocity_expr.compile().unwrap();

    group.bench_function("velocity_builder", |b| {
        b.iter(|| velocity_kernel.compute(black_box(&inputs), None).unwrap());
    });

    // --- Distance ---
    let from_indices: Vec<usize> = (0..5).collect();
    let to_indices: Vec<usize> = (5..10).collect();

    group.bench_function("distance_specialized", |b| {
        b.iter(|| specialized::distance(black_box(&data), &from_indices, &to_indices));
    });

    let coords = ExprBuilder::<Point>::new("pose", 33);
    let p1 = coords.select(&from_indices).unwrap();
    let p2 = coords.select(&to_indices).unwrap();
    let distance_expr = p1.to(&p2, false).unwrap().magnitude();
    let distance_kernel = distance_expr.compile().unwrap();

    group.bench_function("distance_builder", |b| {
        b.iter(|| distance_kernel.compute(black_box(&inputs), None).unwrap());
    });

    // --- Posture Angle ---
    let seg1: Vec<(usize, usize)> = vec![(0, 1), (2, 3), (4, 5)];
    let seg2: Vec<(usize, usize)> = vec![(6, 7), (8, 9), (10, 11)];

    group.bench_function("posture_angle_specialized", |b| {
        b.iter(|| specialized::posture_angle(black_box(&data), &seg1, &seg2));
    });

    let coords = ExprBuilder::<Point>::new("pose", 33);
    let seg1_from = coords.select(&[0, 2, 4]).unwrap();
    let seg1_to = coords.select(&[1, 3, 5]).unwrap();
    let seg2_from = coords.select(&[6, 8, 10]).unwrap();
    let seg2_to = coords.select(&[7, 9, 11]).unwrap();
    let v1 = seg1_from.to(&seg1_to, false).unwrap();
    let v2 = seg2_from.to(&seg2_to, false).unwrap();
    let angle_expr = v1.angle(&v2, false).unwrap();
    let angle_kernel = angle_expr.compile().unwrap();

    group.bench_function("posture_angle_builder", |b| {
        b.iter(|| angle_kernel.compute(black_box(&inputs), None).unwrap());
    });

    // --- Orientation Change ---
    let axis_pairs: Vec<(usize, usize)> = vec![(0, 1), (2, 3), (4, 5)];

    group.bench_function("orientation_change_specialized", |b| {
        b.iter(|| specialized::orientation_change(black_box(&data), &axis_pairs));
    });

    let coords = ExprBuilder::<Point>::new("pose", 33);
    let axis_from = coords.select(&[0, 2, 4]).unwrap();
    let axis_to = coords.select(&[1, 3, 5]).unwrap();
    let axis_current = axis_from.to(&axis_to, false).unwrap();
    let axis_from_prev = axis_from.shift(&[-1], BroadcastMode::ElementWise).unwrap();
    let axis_to_prev = axis_to.shift(&[-1], BroadcastMode::ElementWise).unwrap();
    let axis_prev = axis_from_prev.to(&axis_to_prev, false).unwrap();
    let orient_change_expr = axis_prev.angle(&axis_current, false).unwrap();
    let orient_change_kernel = orient_change_expr.compile().unwrap();

    group.bench_function("orientation_change_builder", |b| {
        b.iter(|| {
            orient_change_kernel
                .compute(black_box(&inputs), None)
                .unwrap()
        });
    });

    // --- Target Angle ---
    let target_indices: Vec<usize> = vec![10, 11, 12, 13, 14];

    group.bench_function("target_angle_specialized", |b| {
        b.iter(|| specialized::target_angle(black_box(&data), 0, 1, 0, &target_indices));
    });

    let coords = ExprBuilder::<Point>::new("pose", 33);
    let axis_from = coords.select(&[0]).unwrap();
    let axis_to = coords.select(&[1]).unwrap();
    let body_axis = axis_from.to(&axis_to, false).unwrap();
    let focal = coords.select(&[0]).unwrap();
    let targets = coords.select(&target_indices).unwrap();
    let target_dir = focal.to(&targets, true).unwrap(); // cross to get all targets from single focal
    let target_angle_expr = body_axis.angle(&target_dir, true).unwrap();
    let target_angle_kernel = target_angle_expr.compile().unwrap();

    group.bench_function("target_angle_builder", |b| {
        b.iter(|| {
            target_angle_kernel
                .compute(black_box(&inputs), None)
                .unwrap()
        });
    });

    // --- Projected Velocity (body-axis pattern) ---
    let velocity_pts: Vec<usize> = (0..5).collect();

    group.bench_function("projected_velocity_specialized", |b| {
        b.iter(|| {
            specialized::projected_velocity(
                black_box(&data),
                &velocity_pts,
                &[0],             // single axis_from (head)
                &[1, 1, 1, 1, 1], // axis_to repeated (tailbase)
                false,
            )
        });
    });

    // Builder kernel for projected velocity
    // previous.to(&current) = current - previous = P(t) - P(t-1)
    let coords = ExprBuilder::<Point>::new("pose", 33);
    let pts = coords.select(&velocity_pts).unwrap();
    let pts_prev = pts.shift(&[-1], BroadcastMode::ElementWise).unwrap();
    let vel = pts_prev.to(&pts, false).unwrap();
    let axis_from = coords.select(&[0]).unwrap();
    let axis_to = coords.select(&[1]).unwrap();
    let body_axis = axis_from.to(&axis_to, false).unwrap();
    let proj_expr = vel.project(&body_axis, true).unwrap();
    let proj_kernel = proj_expr.compile().unwrap();

    group.bench_function("projected_velocity_builder", |b| {
        b.iter(|| proj_kernel.compute(black_box(&inputs), None).unwrap());
    });

    group.finish();
}

fn reduction_benchmarks(c: &mut Criterion) {
    let mut group = benchmark_group(c, "reductions");

    let t_len = 10000;
    let n_points = 50;
    let data = make_test_data(t_len, n_points);
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    // Test reduction operations at various cardinalities
    for n_feat in [10, 25, 50].iter() {
        let indices: Vec<usize> = (0..*n_feat).collect();
        let coords = ExprBuilder::<Point>::new("pose", n_points);
        let p1 = coords.select(&indices).unwrap();
        let p2 = coords.select(&indices).unwrap();
        let mag = p1.to(&p2, false).unwrap().magnitude();

        // reduce_min
        let reduce_min_expr = mag.reduce_min(true);
        let reduce_min_kernel = reduce_min_expr.compile().unwrap();
        group.bench_with_input(
            BenchmarkId::new("reduce_min", n_feat),
            &inputs,
            |b, inputs| {
                b.iter(|| reduce_min_kernel.compute(black_box(inputs), None).unwrap());
            },
        );

        // reduce_max
        let reduce_max_expr = mag.reduce_max(true);
        let reduce_max_kernel = reduce_max_expr.compile().unwrap();
        group.bench_with_input(
            BenchmarkId::new("reduce_max", n_feat),
            &inputs,
            |b, inputs| {
                b.iter(|| reduce_max_kernel.compute(black_box(inputs), None).unwrap());
            },
        );

        // reduce_sum
        let reduce_sum_expr = mag.reduce_sum();
        let reduce_sum_kernel = reduce_sum_expr.compile().unwrap();
        group.bench_with_input(
            BenchmarkId::new("reduce_sum", n_feat),
            &inputs,
            |b, inputs| {
                b.iter(|| reduce_sum_kernel.compute(black_box(inputs), None).unwrap());
            },
        );

        // reduce_mean
        let reduce_mean_expr = mag.reduce_mean();
        let reduce_mean_kernel = reduce_mean_expr.compile().unwrap();
        group.bench_with_input(
            BenchmarkId::new("reduce_mean", n_feat),
            &inputs,
            |b, inputs| {
                b.iter(|| reduce_mean_kernel.compute(black_box(inputs), None).unwrap());
            },
        );
    }

    group.finish();
}

/// `n` distances between two keypoints each, joined one by one.
fn joined_distances(n: usize) -> ExprBuilder<Scalar, Unshifted, Temporal> {
    let coords = ExprBuilder::<Point>::new("pose", 33);
    concatenate((0..n).map(|i| {
        let from = coords.select(&[i % 32]).unwrap();
        let to = coords.select(&[i % 32 + 1]).unwrap();
        from.to(&to, false).unwrap().magnitude()
    }))
}

fn concatenation_benchmarks(c: &mut Criterion) {
    let mut group = benchmark_group(c, "concatenation");

    let t_len = 10000;
    let data = make_test_data(t_len, 33);
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    // A wide kernel should not need more time for each feature than a narrow one.
    for n_exprs in [2, 5, 10, 64, 256] {
        let kernel = joined_distances(n_exprs).compile().unwrap();

        group.bench_with_input(
            BenchmarkId::new("concatenate", n_exprs),
            &inputs,
            |b, inputs| {
                b.iter(|| kernel.compute(black_box(inputs), None).unwrap());
            },
        );
    }

    group.finish();
}

fn flatten_benchmarks(c: &mut Criterion) {
    let mut group = benchmark_group(c, "flatten");

    let t_len = 10000;
    let data = make_test_data(t_len, 33);
    let inputs = InputData::new().add("pose", data.view()).unwrap();

    // Test flatten at various cardinalities
    for n_feat in [5, 10, 20].iter() {
        let indices: Vec<usize> = (0..*n_feat).collect();
        let coords = ExprBuilder::<Point>::new("pose", 33);

        // Flatten point expression
        let point_flatten = coords.select(&indices).unwrap().flatten();
        let point_flatten_kernel = point_flatten.compile().unwrap();
        group.bench_with_input(
            BenchmarkId::new("point_flatten", n_feat),
            &inputs,
            |b, inputs| {
                b.iter(|| {
                    point_flatten_kernel
                        .compute(black_box(inputs), None)
                        .unwrap()
                });
            },
        );

        // Flatten vector expression
        let p1 = coords.select(&indices).unwrap();
        let p2 = coords.select(&indices).unwrap();
        let vec_flatten = p1.to(&p2, false).unwrap().flatten();
        let vec_flatten_kernel = vec_flatten.compile().unwrap();
        group.bench_with_input(
            BenchmarkId::new("vector_flatten", n_feat),
            &inputs,
            |b, inputs| {
                b.iter(|| vec_flatten_kernel.compute(black_box(inputs), None).unwrap());
            },
        );
    }

    group.finish();
}

criterion_group!(
    benches,
    kernel_execution_benchmarks,
    compilation_benchmarks,
    index_mapper_benchmarks,
    parallel_scaling_benchmarks,
    simd_scaling_benchmarks,
    time_scaling_benchmarks,
    specialized_comparison_benchmarks,
    reduction_benchmarks,
    concatenation_benchmarks,
    flatten_benchmarks
);

criterion_main!(benches);
