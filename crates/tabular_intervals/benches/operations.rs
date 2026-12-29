use std::sync::{Arc, LazyLock};

use columnar_store::{
    CategoricalColumnBuffer, CategoricalDtype, CollectionView, ColumnBuffer, ColumnKey,
    ColumnWriter, Scalar,
};
use criterion::{Criterion, criterion_group, criterion_main};
use ndarray::IxDyn;
use tabular_intervals::{
    Bounds, ColumnDefaults, Float, Integer, IntervalTable, MergeCondition, PriorityOrder,
};

/// Shared category dtype for "cat_0" .. "cat_9". Defined once, reused everywhere.
fn category_dtype() -> Arc<CategoricalDtype> {
    let labels: Vec<String> = (0..10).map(|i| format!("cat_{i}")).collect();
    Arc::new(CategoricalDtype::new(labels).unwrap())
}

/// Build a categorical column from pre-known category indices (0..9 mapped to "cat_0".."cat_9").
fn build_category_column(codes: &[u8], dtype: &Arc<CategoricalDtype>) -> columnar_store::Column {
    let n = codes.len();
    let mut buf = CategoricalColumnBuffer::new(&[n], Arc::clone(dtype), None).unwrap();
    buf.extend_from_slice(codes).unwrap();
    buf.into_column(IxDyn(&[n])).unwrap()
}

// ===================================================================
// Data generation
// ===================================================================

const NUM_GROUPS: usize = 10;
const ROWS_PER_GROUP: usize = 1000;

fn build_unsorted_table() -> IntervalTable<Integer> {
    let total = NUM_GROUPS * ROWS_PER_GROUP;
    let cat_dtype = category_dtype();
    let mut starts = Vec::with_capacity(total);
    let mut stops = Vec::with_capacity(total);
    let mut groups = Vec::with_capacity(total);
    let mut actors = Vec::with_capacity(total);
    let mut recipients = Vec::with_capacity(total);
    let mut cat_codes = Vec::with_capacity(total);
    let mut priorities = Vec::with_capacity(total);

    for g in 0..NUM_GROUPS {
        for r in 0..ROWS_PER_GROUP {
            let actor = (r % 10) as i64;
            let recipient = ((actor as usize + 1 + (r / 10) % 9) % 10) as i64;
            let priority = (r % 10) as i64 + 1;
            let start = (g * 100_000 + (r * 97) % 90_000) as i64;
            let stop = start + 200 + ((r * 31) % 800) as i64;

            groups.push(g as i64);
            actors.push(actor);
            recipients.push(recipient);
            cat_codes.push((r % 10) as u8);
            priorities.push(priority);
            starts.push(start);
            stops.push(stop);
        }
    }

    IntervalTable::<Integer>::new(starts, stops)
        .unwrap()
        .with_column("group", {
            let n = groups.len();
            ColumnBuffer::from_vec(groups)
                .into_column(IxDyn(&[n]))
                .unwrap()
        })
        .unwrap()
        .with_column("actor", {
            let n = actors.len();
            ColumnBuffer::from_vec(actors)
                .into_column(IxDyn(&[n]))
                .unwrap()
        })
        .unwrap()
        .with_column("recipient", {
            let n = recipients.len();
            ColumnBuffer::from_vec(recipients)
                .into_column(IxDyn(&[n]))
                .unwrap()
        })
        .unwrap()
        .with_column("category", build_category_column(&cat_codes, &cat_dtype))
        .unwrap()
        .with_column("priority", {
            let n = priorities.len();
            ColumnBuffer::from_vec(priorities)
                .into_column(IxDyn(&[n]))
                .unwrap()
        })
        .unwrap()
}

fn dyad_group_keys() -> Vec<ColumnKey> {
    vec![
        ColumnKey::new("group"),
        ColumnKey::new("actor"),
        ColumnKey::new("recipient"),
    ]
}

fn build_per_group_bounds() -> IntervalTable<Integer> {
    let mut starts = Vec::with_capacity(NUM_GROUPS);
    let mut stops = Vec::with_capacity(NUM_GROUPS);
    let mut groups = Vec::with_capacity(NUM_GROUPS);
    for g in 0..NUM_GROUPS {
        let base = (g * 100_000) as i64;
        starts.push(base + 22_500);
        stops.push(base + 67_500);
        groups.push(g as i64);
    }
    IntervalTable::<Integer>::new(starts, stops)
        .unwrap()
        .with_column("group", {
            let n = groups.len();
            ColumnBuffer::from_vec(groups)
                .into_column(IxDyn(&[n]))
                .unwrap()
        })
        .unwrap()
}

fn build_float_table() -> IntervalTable<Float> {
    let total = NUM_GROUPS * ROWS_PER_GROUP;
    let cat_dtype = category_dtype();
    let mut starts = Vec::with_capacity(total);
    let mut stops = Vec::with_capacity(total);
    let mut groups = Vec::with_capacity(total);
    let mut actors = Vec::with_capacity(total);
    let mut recipients = Vec::with_capacity(total);
    let mut cat_codes = Vec::with_capacity(total);
    let mut priorities = Vec::with_capacity(total);

    for g in 0..NUM_GROUPS {
        for r in 0..ROWS_PER_GROUP {
            let actor = (r % 10) as i64;
            let recipient = ((actor as usize + 1 + (r / 10) % 9) % 10) as i64;
            let priority = (r % 10) as i64 + 1;
            let start = (g * 100_000 + (r * 97) % 90_000) as f64 / 1000.0;
            let stop = start + (200 + ((r * 31) % 800)) as f64 / 1000.0;

            groups.push(g as i64);
            actors.push(actor);
            recipients.push(recipient);
            cat_codes.push((r % 10) as u8);
            priorities.push(priority);
            starts.push(start);
            stops.push(stop);
        }
    }

    IntervalTable::<Float>::new(starts, stops)
        .unwrap()
        .with_column("group", {
            let n = groups.len();
            ColumnBuffer::from_vec(groups)
                .into_column(IxDyn(&[n]))
                .unwrap()
        })
        .unwrap()
        .with_column("actor", {
            let n = actors.len();
            ColumnBuffer::from_vec(actors)
                .into_column(IxDyn(&[n]))
                .unwrap()
        })
        .unwrap()
        .with_column("recipient", {
            let n = recipients.len();
            ColumnBuffer::from_vec(recipients)
                .into_column(IxDyn(&[n]))
                .unwrap()
        })
        .unwrap()
        .with_column("category", build_category_column(&cat_codes, &cat_dtype))
        .unwrap()
        .with_column("priority", {
            let n = priorities.len();
            ColumnBuffer::from_vec(priorities)
                .into_column(IxDyn(&[n]))
                .unwrap()
        })
        .unwrap()
}

// ===================================================================
// Cached pre-built tables (Arc-backed, cheap to clone)
// ===================================================================

static UNSORTED: LazyLock<IntervalTable<Integer>> = LazyLock::new(build_unsorted_table);

static SORTED: LazyLock<IntervalTable<Integer>> =
    LazyLock::new(|| UNSORTED.sort(&dyad_group_keys()).unwrap());

static MERGED: LazyLock<IntervalTable<Integer>> = LazyLock::new(|| {
    SORTED
        .merge(
            &dyad_group_keys(),
            Some(MergeCondition::Equal(vec![ColumnKey::new("category")])),
        )
        .unwrap()
});

static FLOAT_TABLE: LazyLock<IntervalTable<Float>> = LazyLock::new(build_float_table);

static PER_GROUP_BOUNDS: LazyLock<IntervalTable<Integer>> = LazyLock::new(build_per_group_bounds);

// ===================================================================
// Benchmarks
// ===================================================================

fn bench_sort(c: &mut Criterion) {
    let table = UNSORTED.clone();
    let keys = dyad_group_keys();
    c.bench_function("sort", |b| {
        b.iter(|| table.sort(&keys).unwrap());
    });
}

fn bench_check_sorted(c: &mut Criterion) {
    let table = MERGED.clone();
    let keys = vec![
        ColumnKey::new("group"),
        ColumnKey::new("actor"),
        ColumnKey::new("recipient"),
        ColumnKey::new("category"),
    ];
    c.bench_function("check_sorted", |b| {
        b.iter(|| table.check_sorted(&keys).unwrap());
    });
}

fn bench_merge(c: &mut Criterion) {
    let table = SORTED.clone();
    let keys = dyad_group_keys();
    let condition = Some(MergeCondition::Equal(vec![ColumnKey::new("category")]));
    c.bench_function("merge", |b| {
        b.iter(|| table.merge(&keys, condition.clone()).unwrap());
    });
}

fn bench_clip_per_group(c: &mut Criterion) {
    let table = SORTED.clone();
    let bounds = PER_GROUP_BOUNDS.clone();
    let keys = vec![ColumnKey::new("group")];
    c.bench_function("clip_per_group", |b| {
        b.iter(|| table.clip(Bounds::PerGroup(bounds.clone()), &keys).unwrap());
    });
}

fn bench_densify(c: &mut Criterion) {
    let table = MERGED.clone();
    let keys = vec![
        ColumnKey::new("group"),
        ColumnKey::new("actor"),
        ColumnKey::new("recipient"),
        ColumnKey::new("category"),
    ];
    let defaults = ColumnDefaults::new().with_default("priority", Scalar::I64(0));
    c.bench_function("densify", |b| {
        b.iter(|| table.densify(&keys, None, &defaults).unwrap());
    });
}

fn bench_resolve(c: &mut Criterion) {
    let table = SORTED.clone();
    let keys = dyad_group_keys();
    let priority_col = ColumnKey::new("priority");
    c.bench_function("resolve", |b| {
        b.iter(|| {
            table
                .resolve(&priority_col, PriorityOrder::Higher, &keys, false)
                .unwrap()
        });
    });
}

fn bench_aggregate(c: &mut Criterion) {
    let table = MERGED.clone();
    let keys = vec![ColumnKey::new("group")];
    c.bench_function("aggregate", |b| {
        b.iter(|| table.aggregate(5000, &keys, None).unwrap());
    });
}

fn bench_quantize(c: &mut Criterion) {
    let table = FLOAT_TABLE.clone();
    c.bench_function("quantize", |b| {
        b.iter(|| table.quantize(None).unwrap());
    });
}

fn bench_dequantize(c: &mut Criterion) {
    let table = SORTED.clone();
    c.bench_function("dequantize", |b| {
        b.iter(|| table.dequantize(0.001).unwrap());
    });
}

// ===================================================================
// Infrastructure micro-benchmarks
// ===================================================================

fn bench_partition_by_dyad(c: &mut Criterion) {
    // partition_by with 3 group keys → ~900 groups
    let table = SORTED.clone();
    let keys = dyad_group_keys();
    c.bench_function("infra/partition_by_dyad", |b| {
        b.iter(|| table.view().partition_by(&keys).unwrap());
    });
}

fn bench_partition_by_group(c: &mut Criterion) {
    // partition_by with 1 group key → 10 groups
    let table = SORTED.clone();
    let keys = vec![ColumnKey::new("group")];
    c.bench_function("infra/partition_by_group", |b| {
        b.iter(|| table.view().partition_by(&keys).unwrap());
    });
}

fn bench_to_store(c: &mut Criterion) {
    // Materialize SORTED view (has Selector::Indices from sort)
    let table = SORTED.clone();
    c.bench_function("infra/to_store", |b| {
        b.iter(|| table.view().to_store().unwrap());
    });
}

fn bench_concatenate_views(c: &mut Criterion) {
    // Partition into dyad groups, then concatenate all sub-views back
    let table = SORTED.clone();
    let keys = dyad_group_keys();
    let partitions = table.view().partition_by(&keys).unwrap();
    let views: Vec<_> = partitions.iter().map(|(_, v)| v).collect();
    c.bench_function("infra/concatenate_views", |b| {
        b.iter(|| CollectionView::concatenate(&views).unwrap());
    });
}

fn bench_table_construction(c: &mut Criterion) {
    // IntervalTable::new + 5 chained with_column calls
    // Uses pre-defined CategoricalDtype (realistic: users define dtype once, reuse)
    let cat_dtype = category_dtype();
    c.bench_function("infra/table_construction", |b| {
        b.iter_batched(
            || {
                let total = NUM_GROUPS * ROWS_PER_GROUP;
                let mut starts = Vec::with_capacity(total);
                let mut stops = Vec::with_capacity(total);
                let mut groups = Vec::with_capacity(total);
                let mut actors = Vec::with_capacity(total);
                let mut recipients = Vec::with_capacity(total);
                let mut cat_codes = Vec::with_capacity(total);
                let mut priorities = Vec::with_capacity(total);
                for g in 0..NUM_GROUPS {
                    for r in 0..ROWS_PER_GROUP {
                        let actor = (r % 10) as i64;
                        let recipient = ((actor as usize + 1 + (r / 10) % 9) % 10) as i64;
                        starts.push((g * 100_000 + (r * 97) % 90_000) as i64);
                        stops.push(starts.last().unwrap() + 200 + ((r * 31) % 800) as i64);
                        groups.push(g as i64);
                        actors.push(actor);
                        recipients.push(recipient);
                        cat_codes.push((r % 10) as u8);
                        priorities.push((r % 10) as i64 + 1);
                    }
                }
                (
                    starts, stops, groups, actors, recipients, cat_codes, priorities,
                )
            },
            |(starts, stops, groups, actors, recipients, cat_codes, priorities)| {
                IntervalTable::<Integer>::new(starts, stops)
                    .unwrap()
                    .with_column("group", {
                        let n = groups.len();
                        ColumnBuffer::from_vec(groups)
                            .into_column(IxDyn(&[n]))
                            .unwrap()
                    })
                    .unwrap()
                    .with_column("actor", {
                        let n = actors.len();
                        ColumnBuffer::from_vec(actors)
                            .into_column(IxDyn(&[n]))
                            .unwrap()
                    })
                    .unwrap()
                    .with_column("recipient", {
                        let n = recipients.len();
                        ColumnBuffer::from_vec(recipients)
                            .into_column(IxDyn(&[n]))
                            .unwrap()
                    })
                    .unwrap()
                    .with_column("category", build_category_column(&cat_codes, &cat_dtype))
                    .unwrap()
                    .with_column("priority", {
                        let n = priorities.len();
                        ColumnBuffer::from_vec(priorities)
                            .into_column(IxDyn(&[n]))
                            .unwrap()
                    })
                    .unwrap()
            },
            criterion::BatchSize::SmallInput,
        );
    });
}

criterion_group!(
    benches,
    bench_sort,
    bench_check_sorted,
    bench_merge,
    bench_clip_per_group,
    bench_densify,
    bench_resolve,
    bench_aggregate,
    bench_quantize,
    bench_dequantize,
);

criterion_group!(
    infra_benches,
    bench_partition_by_dyad,
    bench_partition_by_group,
    bench_to_store,
    bench_concatenate_views,
    bench_table_construction,
);

criterion_main!(benches, infra_benches);
