use columnar_store::*;
use criterion::{Criterion, black_box, criterion_group, criterion_main};
use ndarray::IxDyn;
use std::sync::Arc;

fn col_f64(data: Vec<f64>) -> Column {
    let len = data.len();
    ColumnBuffer::from_vec(data)
        .into_column(IxDyn(&[len]))
        .expect("col_f64 bench helper")
}

// ---------------------------------------------------------------------------
// DataStore construction benchmark
// ---------------------------------------------------------------------------

fn bench_store_construction(c: &mut Criterion) {
    let n = 10_000usize;
    let schema = Arc::new(
        Schema::new()
            .column("x", DType::F64, ColumnShape::Scalar)
            .unwrap()
            .column("y", DType::F64, ColumnShape::Scalar)
            .unwrap()
            .column("z", DType::F64, ColumnShape::Scalar)
            .unwrap(),
    );

    let x: Vec<f64> = (0..n).map(|i| (i as f64 * 0.01).sin()).collect();
    let y: Vec<f64> = (0..n).map(|i| (i as f64 * 0.01).cos()).collect();
    let z: Vec<f64> = (0..n).map(|i| i as f64 * 0.5).collect();

    c.bench_function("store_construction/10k", |b| {
        b.iter(|| {
            let store = DataStore::new(Arc::clone(&schema))
                .with_column("x", col_f64(black_box(x.clone())))
                .unwrap()
                .with_column("y", col_f64(black_box(y.clone())))
                .unwrap()
                .with_column("z", col_f64(black_box(z.clone())))
                .unwrap();

            let new_store = Arc::new(store);
            let view = CollectionView::new(new_store);

            black_box(view)
        })
    });
}

criterion_group!(benches, bench_store_construction);
criterion_main!(benches);
