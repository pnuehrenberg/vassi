mod common;

use std::collections::BTreeMap;

use columnar_store::{DiscreteDType, DiscreteScalar};
use containers::{
    Annotated, CategorySpec, Dataset, Describable, Dyad, Group, HasMetadata, Individual,
    InteractionScope, Proportion, Sampler, split_indices,
};
use rand::SeedableRng;
use rand::rngs::StdRng;
use tabular_intervals::{Integer, IntervalTable};

const NO_RNG: Option<&mut StdRng> = None;

fn sample_dataset() -> Dataset<Individual> {
    let mut trajectories = BTreeMap::new();

    let mut g1 = BTreeMap::new();
    g1.insert(DiscreteScalar::I64(1), common::make_trajectory(0, 9));
    g1.insert(DiscreteScalar::I64(2), common::make_trajectory(0, 9));
    g1.insert(DiscreteScalar::I64(3), common::make_trajectory(0, 9));
    trajectories.insert(DiscreteScalar::I64(100), g1);

    let mut g2 = BTreeMap::new();
    g2.insert(DiscreteScalar::I64(4), common::make_trajectory(0, 9));
    g2.insert(DiscreteScalar::I64(5), common::make_trajectory(0, 9));
    trajectories.insert(DiscreteScalar::I64(200), g2);

    Dataset::<Individual>::from_trajectories(trajectories, DiscreteDType::I64, DiscreteDType::I64)
        .expect("valid dataset")
}

fn sample_annotated_dataset() -> Dataset<Individual<Annotated>, Annotated> {
    let ds = sample_dataset();
    let config = common::sample_category_config();
    let obs = common::make_empty_observations_with_actor_group(config.dtype());
    ds.with_annotations(&obs, config).expect("annotation ok")
}

fn sample_annotated_group() -> Group<Individual<Annotated>, Annotated> {
    let config = common::sample_category_config();
    let mut trajs = BTreeMap::new();
    trajs.insert(DiscreteScalar::I64(1), common::make_trajectory(0, 9));
    trajs.insert(DiscreteScalar::I64(2), common::make_trajectory(0, 4));
    let group =
        Group::<Individual>::from_trajectories(trajs, DiscreteDType::I64).expect("valid group");
    let obs = common::make_empty_observations_with_actor(config.dtype());
    group.with_annotations(&obs, config).expect("annotation ok")
}

#[test]
fn a_sampler_draws_the_rows_of_a_single_element() {
    let individual = Individual::new(common::make_trajectory(3, 9));
    let sampler = Sampler::new(&individual, StdRng::seed_from_u64(0));
    let (features, _) = sampler
        .sample(
            &Proportion::Count(7),
            1,
            &common::TimestampExtractor,
            NO_RNG,
        )
        .expect("features");
    let timestamps: Vec<f64> = (3..=9).map(f64::from).collect();
    assert_eq!(features.column(0).to_vec(), timestamps);
}

// --- Describable integration ---

#[test]
fn dataset_describe_num_samples_matches_num_samples() {
    let ds = sample_dataset();
    let desc = ds.describe();
    assert_eq!(desc.num_samples(), ds.num_samples());
}

#[test]
fn annotated_dataset_describe_num_samples() {
    let ads = sample_annotated_dataset();
    let desc = ads.describe();
    assert_eq!(desc.num_samples(), ads.num_samples());
    for interval in desc.intervals() {
        assert!(interval.category_code.is_some());
    }
}

#[test]
fn annotated_group_describe_intervals_have_categories() {
    let ag = sample_annotated_group();
    let desc = ag.describe();
    assert_eq!(desc.num_samples(), ag.num_samples());
    for interval in desc.intervals() {
        assert!(interval.category_code.is_some());
    }
}

// --- Sampler integration ---

#[test]
fn sampler_on_dataset_subsample_and_split() {
    let ds = sample_dataset();
    let s = ds.sampler(Some(42));
    let (indices, _) = s
        .subsample_indices(&Proportion::Count(5), 0, NO_RNG)
        .unwrap();
    assert_eq!(indices.len(), 5);

    let group_sizes: Vec<usize> = ds.iter().map(|(_, g)| g.num_samples()).collect();
    let per_group = split_indices(&group_sizes, &indices);
    assert_eq!(per_group.len(), ds.len());
    let total_split: usize = per_group.iter().map(|v| v.len()).sum();
    assert_eq!(total_split, indices.len());
}

#[test]
fn sampler_exhaustive_sampling() {
    let ds = sample_dataset();
    let total = ds.num_samples();
    let mut s = ds.sampler(Some(42));

    let mut all_indices: Vec<usize> = Vec::new();
    while all_indices.len() < total {
        let remaining = total - all_indices.len();
        let batch_size = remaining.min(5);
        let (indices, new_s) = s
            .subsample_indices(&Proportion::Count(batch_size), 0, NO_RNG)
            .unwrap();
        all_indices.extend(&indices);
        s = new_s;
    }
    all_indices.sort();
    all_indices.dedup();
    assert_eq!(all_indices.len(), total);
    assert_eq!(all_indices, (0..total).collect::<Vec<_>>());
}

#[test]
fn sampler_immutability_branch() {
    let ds = sample_dataset();
    let s = ds.sampler(Some(42));

    let (a, _sa) = s
        .subsample_indices(&Proportion::Count(3), 0, NO_RNG)
        .unwrap();
    let (b, _sb) = s
        .subsample_indices(&Proportion::Count(3), 0, NO_RNG)
        .unwrap();
    assert_eq!(a, b);
}

#[test]
fn sampler_on_annotated_dataset() {
    let ads = sample_annotated_dataset();
    let s = ads.sampler(Some(42));
    let (indices, s) = s
        .subsample_indices(&Proportion::Count(10), 0, NO_RNG)
        .unwrap();
    assert_eq!(indices.len(), 10);
    assert_eq!(s.excluded().len(), 10);
}

// --- with_mandatory integration ---

#[test]
fn with_mandatory_end_to_end() {
    let ag = sample_annotated_group();
    let s = ag.sampler(Some(42));
    let (first_batch, _) = s
        .subsample_indices(&Proportion::Count(3), 0, NO_RNG)
        .unwrap();
    // Use first batch as mandatory on a fresh sampler
    let s2 = ag.sampler(Some(99));
    let s2 = s2.with_pinned(first_batch.clone()).unwrap();
    let (second_batch, _) = s2
        .subsample_indices(&Proportion::Count(5), 0, NO_RNG)
        .unwrap();
    for idx in &first_batch {
        assert!(second_batch.contains(idx));
    }
    assert_eq!(second_batch.len(), 5);
}

#[test]
fn with_mandatory_sample_by_categories() {
    let ag = sample_annotated_group();
    let s = ag.sampler(Some(42));
    let s = s.with_pinned(vec![0, 1]).unwrap();
    let mut sizes = BTreeMap::new();
    sizes.insert(
        containers::CategorySpec::Single("background".into()),
        Proportion::Count(5),
    );
    let (indices, _subset_cfg, _) = s
        .subsample_indices_by_categories(&sizes, 0, None, NO_RNG)
        .unwrap();
    assert!(indices.contains(&0));
    assert!(indices.contains(&1));
}

// --- where_ integration (dyad group) ---

#[test]
fn where_no_filters_returns_all() {
    let ag = common::sample_annotated_dyad_group();
    let s = ag.sampler(Some(42));
    let kp = columnar_store::ColumnKey::new("x");
    let (indices, dm) = s.where_(&kp, None, None, false, None).unwrap();
    assert_eq!(indices.len(), ag.num_samples());
    assert!(dm.is_none());
}

#[test]
fn where_then_subsample_indices_from_returns_sized() {
    let ag = common::sample_annotated_dyad_group();
    let s = ag.sampler(Some(42));
    let kp = columnar_store::ColumnKey::new("x");
    let (pool, _) = s.where_(&kp, None, None, false, None).expect("valid");
    let (indices, _) = s
        .subsample_indices_from(&pool, &Proportion::Count(10), 0, NO_RNG)
        .expect("subsample succeeds");
    assert_eq!(indices.len(), 10);
}

// --- Draws, exclusions and pinned rows ---

fn sample_group() -> Group<Individual> {
    let mut trajs = BTreeMap::new();
    trajs.insert(DiscreteScalar::I64(1), common::make_trajectory(0, 9));
    trajs.insert(DiscreteScalar::I64(2), common::make_trajectory(0, 4));
    Group::<Individual>::from_trajectories(trajs, DiscreteDType::I64).expect("non-empty group")
}

/// Annotated group with actual foreground observations (for category sampling tests).
fn sample_annotated_group_with_observations() -> Group<Individual<Annotated>, Annotated> {
    let config = common::sample_category_config();
    let mut trajs = BTreeMap::new();
    trajs.insert(DiscreteScalar::I64(1), common::make_trajectory(0, 9));
    trajs.insert(DiscreteScalar::I64(2), common::make_trajectory(0, 4));
    let group =
        Group::<Individual>::from_trajectories(trajs, DiscreteDType::I64).expect("valid group");
    let obs = IntervalTable::<Integer>::new(vec![2, 0], vec![4, 3])
        .unwrap()
        .with_column(
            "category",
            common::categorical_column_from_labels(config.dtype(), &["approach", "groom"]),
        )
        .unwrap()
        .with_column("actor", common::i64_column(vec![1, 2]))
        .unwrap();
    group.with_annotations(&obs, config).expect("annotation ok")
}

#[test]
fn new_empty_excluded() {
    let group = sample_group();
    let sampler = group.sampler(Some(42));
    assert!(sampler.excluded().is_empty());
}

#[test]
fn subsample_indices_returns_correct_count() {
    let group = sample_group();
    let sampler = group.sampler(Some(42));
    let (indices, _) = sampler
        .subsample_indices(&Proportion::Count(5), 0, NO_RNG)
        .expect("subsample_indices succeeds");
    assert_eq!(indices.len(), 5);
}

#[test]
fn subsample_indices_sorted() {
    let group = sample_group();
    let sampler = group.sampler(Some(42));
    let (indices, _) = sampler
        .subsample_indices(&Proportion::Count(8), 0, NO_RNG)
        .expect("subsample_indices succeeds");
    for w in indices.windows(2) {
        assert!(w[0] < w[1]);
    }
}

#[test]
fn subsample_indices_in_range() {
    let group = sample_group();
    let total = group.num_samples();
    let sampler = group.sampler(Some(42));
    let (indices, _) = sampler
        .subsample_indices(&Proportion::Count(8), 0, NO_RNG)
        .expect("subsample_indices succeeds");
    for &idx in &indices {
        assert!(idx < total);
    }
}

#[test]
fn subsample_indices_exclusion_grows() {
    let group = sample_group();
    let s = group.sampler(Some(42));
    let (indices1, s) = s
        .subsample_indices(&Proportion::Count(3), 0, NO_RNG)
        .expect("subsample_indices succeeds");
    assert_eq!(s.excluded().len(), 3);
    let (indices2, s) = s
        .subsample_indices(&Proportion::Count(3), 0, NO_RNG)
        .expect("subsample_indices succeeds");
    assert_eq!(s.excluded().len(), 6);
    for idx in &indices2 {
        assert!(!indices1.contains(idx));
    }
}

#[test]
fn subsample_indices_clamps_to_available() {
    let group = sample_group();
    let total = group.num_samples();
    let sampler = group.sampler(Some(42));
    let (indices, _) = sampler
        .subsample_indices(&Proportion::Count(999), 0, NO_RNG)
        .expect("subsample_indices succeeds");
    assert_eq!(indices.len(), total);
}

#[test]
fn reset_clears_exclusion() {
    let group = sample_group();
    let s = group.sampler(Some(42));
    let (_, s) = s
        .subsample_indices(&Proportion::Count(5), 0, NO_RNG)
        .expect("subsample_indices succeeds");
    assert_eq!(s.excluded().len(), 5);
    let s = s.reset();
    assert!(s.excluded().is_empty());
}

#[test]
fn subsample_indices_deterministic_with_owned_rng() {
    let group = sample_group();
    // Same seed → same result
    let s1 = group.sampler(Some(42));
    let s2 = group.sampler(Some(42));
    let (i1, _) = s1
        .subsample_indices(&Proportion::Count(5), 0, NO_RNG)
        .expect("subsample_indices succeeds");
    let (i2, _) = s2
        .subsample_indices(&Proportion::Count(5), 0, NO_RNG)
        .expect("subsample_indices succeeds");
    assert_eq!(i1, i2);

    // Different seed → different result
    let s3 = group.sampler(Some(999));
    let (i3, _) = s3
        .subsample_indices(&Proportion::Count(5), 0, NO_RNG)
        .expect("subsample_indices succeeds");
    assert_ne!(i1, i3);
}

#[test]
fn subsample_indices_rng_override() {
    let group = sample_group();
    let sampler = group.sampler(Some(42));
    let mut override_rng = StdRng::seed_from_u64(99);
    let (indices, _) = sampler
        .subsample_indices(&Proportion::Count(5), 0, Some(&mut override_rng))
        .expect("subsample_indices succeeds");
    assert_eq!(indices.len(), 5);
}

#[test]
fn subsample_indices_with_min_per_stratum() {
    let group = sample_group();
    let sampler = group.sampler(Some(42));
    let (indices, _) = sampler
        .subsample_indices(&Proportion::Count(5), 2, NO_RNG)
        .expect("subsample_indices succeeds");
    assert_eq!(indices.len(), 5);
}

#[test]
fn subsample_indices_fraction() {
    let group = sample_group();
    let sampler = group.sampler(Some(42));
    let (indices, _) = sampler
        .subsample_indices(&Proportion::Fraction(0.5), 0, NO_RNG)
        .expect("subsample_indices succeeds");
    assert!(!indices.is_empty());
}

#[test]
fn sampler_branching() {
    let group = sample_group();
    let sampler = group.sampler(Some(42));
    let (a, _) = sampler
        .subsample_indices(&Proportion::Count(3), 0, NO_RNG)
        .expect("subsample_indices succeeds");
    let (b, _) = sampler
        .subsample_indices(&Proportion::Count(3), 0, NO_RNG)
        .expect("subsample_indices succeeds");
    assert_eq!(a, b);
}

#[test]
fn subsample_indices_by_categories_basic() {
    let ag = sample_annotated_group_with_observations();
    let sampler = ag.sampler(Some(42));
    let mut sizes = BTreeMap::new();
    sizes.insert(
        CategorySpec::Single("approach".into()),
        Proportion::Count(2),
    );
    let (indices, _subset_cfg, s1) = sampler
        .subsample_indices_by_categories(&sizes, 0, Some("approach"), NO_RNG)
        .unwrap();
    assert_eq!(indices.len(), 2);
    assert_eq!(s1.excluded().len(), 2);
}

#[test]
fn subsample_indices_by_categories_unknown_category_errors() {
    let ag = sample_annotated_group_with_observations();
    let sampler = ag.sampler(Some(42));
    let mut sizes = BTreeMap::new();
    sizes.insert(
        CategorySpec::Single("nonexistent".into()),
        Proportion::Count(1),
    );
    let result = sampler.subsample_indices_by_categories(&sizes, 0, Some("approach"), NO_RNG);
    assert!(result.is_err());
}

#[test]
fn subsample_indices_from_basic() {
    let group = sample_group();
    let sampler = group.sampler(Some(42));
    let pool: Vec<usize> = (0..10).collect();
    let (indices, s1) = sampler
        .subsample_indices_from(&pool, &Proportion::Count(3), 0, NO_RNG)
        .unwrap();
    assert_eq!(indices.len(), 3);
    for &idx in &indices {
        assert!(pool.contains(&idx));
    }
    assert_eq!(s1.excluded().len(), 3);
}

#[test]
fn subsample_indices_from_respects_exclusion() {
    let group = sample_group();
    let s = group.sampler(Some(42));
    let pool: Vec<usize> = (0..15).collect();
    let (indices1, s) = s
        .subsample_indices_from(&pool, &Proportion::Count(5), 0, NO_RNG)
        .unwrap();
    let (indices2, _) = s
        .subsample_indices_from(&pool, &Proportion::Count(5), 0, NO_RNG)
        .unwrap();
    for idx in &indices2 {
        assert!(!indices1.contains(idx));
    }
}

#[test]
fn subsample_indices_from_out_of_range_ignored() {
    let group = sample_group();
    let total = group.num_samples();
    let sampler = group.sampler(Some(42));
    let pool: Vec<usize> = (0..total + 10).collect();
    let (indices, _) = sampler
        .subsample_indices_from(&pool, &Proportion::Count(5), 0, NO_RNG)
        .unwrap();
    for &idx in &indices {
        assert!(idx < total);
    }
}

#[test]
fn subsample_indices_from_includes_mandatory() {
    let group = sample_group(); // 15 total frames
    let s = group.sampler(Some(42));
    let s = s.with_pinned(vec![0, 5]).expect("valid");
    // Pool 8..15 — the pins (0, 5) fall OUTSIDE the pool.
    let pool: Vec<usize> = (8..15).collect();
    let (indices, _) = s
        .subsample_indices_from(&pool, &Proportion::Count(4), 0, NO_RNG)
        .expect("subsample succeeds");
    assert_eq!(indices.len(), 4);
    assert!(indices.contains(&0));
    assert!(indices.contains(&5));
    // Every non-pin index comes from the pool.
    for &idx in &indices {
        if idx != 0 && idx != 5 {
            assert!(pool.contains(&idx));
        }
    }
}

#[test]
fn subsample_indices_from_mandatory_goes_to_exclusion() {
    let group = sample_group();
    let s = group.sampler(Some(42));
    let s = s.with_pinned(vec![0, 5]).expect("valid");
    let pool: Vec<usize> = (8..15).collect();
    let (_, s) = s
        .subsample_indices_from(&pool, &Proportion::Count(4), 0, NO_RNG)
        .expect("subsample succeeds");
    assert!(s.excluded().contains(&0));
    assert!(s.excluded().contains(&5));
    assert!(s.pinned().is_empty()); // consumed
}

#[test]
fn subsample_indices_from_mandatory_exceeds_budget_clamps() {
    let group = sample_group(); // 15 total frames
    let s = group.sampler(Some(42));
    let s = s.with_pinned(vec![0, 1, 2, 3, 4]).expect("valid");
    // Pool outside the pins; request 3, but 5 pinned — all 5 returned.
    let pool: Vec<usize> = (8..15).collect();
    let (indices, _) = s
        .subsample_indices_from(&pool, &Proportion::Count(3), 0, NO_RNG)
        .expect("subsample succeeds");
    assert_eq!(indices.len(), 5);
    assert!(indices.contains(&0));
    assert!(indices.contains(&4));
}

#[test]
fn subsample_indices_from_empty_pool_with_mandatory_ok() {
    let group = sample_group(); // 15 total frames
    let s = group.sampler(Some(42));
    let s = s.with_pinned(vec![0, 5]).expect("valid");
    // Pool entirely out of range — no eligible rows, but pins are present.
    let pool: Vec<usize> = vec![9999, 10000];
    let (indices, _) = s
        .subsample_indices_from(&pool, &Proportion::Count(4), 0, NO_RNG)
        .expect("empty pool with pins must not raise");
    assert_eq!(indices, vec![0, 5]);
}

#[test]
fn subsample_indices_from_mandatory_inside_pool_no_double_count() {
    let group = sample_group(); // 15 total frames
    let s = group.sampler(Some(42));
    let s = s.with_pinned(vec![5]).expect("valid");
    // Pin 5 is INSIDE the pool — the combined-excluded eligibility filter must
    // keep 5 out of the stratified fill so it is not double-counted.
    let pool: Vec<usize> = (0..10).collect();
    let (indices, _) = s
        .subsample_indices_from(&pool, &Proportion::Count(4), 0, NO_RNG)
        .expect("subsample succeeds");
    assert_eq!(indices.len(), 4);
    assert!(indices.contains(&5));
    assert_eq!(indices.iter().filter(|&&i| i == 5).count(), 1);
    for &idx in &indices {
        assert!(pool.contains(&idx));
    }
}

#[test]
fn with_mandatory_stores_indices() {
    let group = sample_group();
    let s = group.sampler(Some(42));
    let s = s.with_pinned(vec![2, 5, 7]).expect("valid indices");
    assert_eq!(s.pinned(), &[2, 5, 7]);
}

#[test]
fn with_mandatory_sorts_and_deduplicates() {
    let group = sample_group();
    let s = group.sampler(Some(42));
    let s = s.with_pinned(vec![7, 2, 5, 2]).expect("valid indices");
    assert_eq!(s.pinned(), &[2, 5, 7]);
}

#[test]
fn with_mandatory_out_of_range_errors() {
    let group = sample_group();
    let s = group.sampler(Some(42));
    let result = s.with_pinned(vec![0, 999]);
    assert!(result.is_err());
}

#[test]
fn with_mandatory_already_excluded_errors() {
    let group = sample_group();
    let s = group.sampler(Some(42));
    let (_, s) = s
        .subsample_indices(&Proportion::Count(5), 0, NO_RNG)
        .expect("subsample succeeds");
    let excluded_idx = s.excluded()[0];
    let result = s.with_pinned(vec![excluded_idx]);
    assert!(result.is_err());
}

#[test]
fn with_mandatory_empty_is_valid() {
    let group = sample_group();
    let s = group.sampler(Some(42));
    let s = s.with_pinned(vec![]).expect("empty is valid");
    assert!(s.pinned().is_empty());
}

#[test]
fn reset_clears_mandatory() {
    let group = sample_group();
    let s = group.sampler(Some(42));
    let s = s.with_pinned(vec![2, 5]).expect("valid");
    let s = s.reset();
    assert!(s.pinned().is_empty());
    assert!(s.excluded().is_empty());
}

#[test]
fn subsample_indices_includes_mandatory() {
    let group = sample_group(); // 15 total frames
    let s = group.sampler(Some(42));
    let s = s.with_pinned(vec![0, 5, 10]).expect("valid");
    let (indices, _) = s
        .subsample_indices(&Proportion::Count(5), 0, NO_RNG)
        .expect("subsample succeeds");
    assert_eq!(indices.len(), 5);
    assert!(indices.contains(&0));
    assert!(indices.contains(&5));
    assert!(indices.contains(&10));
}

#[test]
fn subsample_indices_mandatory_consumes_budget() {
    let group = sample_group(); // 15 total frames
    let s = group.sampler(Some(42));
    let s = s.with_pinned(vec![0, 1, 2, 3, 4]).expect("valid");
    // Request 5, all consumed by mandatory
    let (indices, _) = s
        .subsample_indices(&Proportion::Count(5), 0, NO_RNG)
        .expect("subsample succeeds");
    assert_eq!(indices.len(), 5);
    assert_eq!(indices, vec![0, 1, 2, 3, 4]);
}

#[test]
fn subsample_indices_mandatory_exceeds_budget_clamps() {
    let group = sample_group(); // 15 total frames
    let s = group.sampler(Some(42));
    let s = s.with_pinned(vec![0, 1, 2, 3, 4, 5, 6]).expect("valid");
    // Request 3, but 7 mandatory — all 7 returned
    let (indices, _) = s
        .subsample_indices(&Proportion::Count(3), 0, NO_RNG)
        .expect("subsample succeeds");
    assert_eq!(indices.len(), 7);
}

#[test]
fn subsample_indices_mandatory_goes_to_exclusion() {
    let group = sample_group();
    let s = group.sampler(Some(42));
    let s = s.with_pinned(vec![0, 5]).expect("valid");
    let (_, s) = s
        .subsample_indices(&Proportion::Count(4), 0, NO_RNG)
        .expect("subsample succeeds");
    assert!(s.excluded().contains(&0));
    assert!(s.excluded().contains(&5));
    assert!(s.pinned().is_empty()); // consumed
}

#[test]
fn subsample_indices_by_categories_with_mandatory() {
    let ag = sample_annotated_group_with_observations();
    let s = ag.sampler(Some(42));
    // Get some valid indices first
    let (initial, _) = s
        .subsample_indices(&Proportion::Count(3), 0, NO_RNG)
        .expect("subsample succeeds");
    // Use those as mandatory on a fresh sampler
    let s = ag.sampler(Some(99));
    let s = s.with_pinned(initial.clone()).expect("valid");
    let mut sizes = BTreeMap::new();
    sizes.insert(
        CategorySpec::Single("background".into()),
        Proportion::Count(5),
    );
    let (indices, _subset_cfg, s2) = s
        .subsample_indices_by_categories(&sizes, 0, None, NO_RNG)
        .expect("subsample succeeds");
    // Mandatory indices are present
    for &idx in &initial {
        assert!(indices.contains(&idx));
    }
    // Mandatory consumed
    assert!(s2.pinned().is_empty());
}

/// One individual with 100 background samples, then 20 of approach.
fn background_then_approach() -> Group<Individual<Annotated>, Annotated> {
    let config = common::sample_category_config();
    let intervals = common::labeled_intervals(
        config.dtype(),
        &[(100, 119, "approach")],
        &[("actor", vec![1])],
    );
    let trajectories = BTreeMap::from([(DiscreteScalar::I64(1), common::make_trajectory(0, 119))]);
    Group::<Individual>::from_trajectories(trajectories, DiscreteDType::I64)
        .unwrap()
        .with_annotations(&intervals, config)
        .unwrap()
}

#[test]
fn pinned_rows_count_once_toward_the_size_of_their_category() {
    let group = background_then_approach();
    let count = |n| Proportion::Count(n);
    let fraction = |f| Proportion::Fraction(f);
    // Pinned background rows, the size asked for and the background rows drawn.
    for (n_pinned, size, expected) in [
        (0, fraction(1.0), 100),
        (0, count(80), 80),
        (30, fraction(1.0), 100),
        (30, fraction(0.5), 50),
        (60, count(80), 80),
        (60, count(500), 100),
        // Pins are never cut.
        (60, count(40), 60),
        (60, fraction(0.1), 60),
        (100, fraction(1.0), 100),
    ] {
        let sizes = BTreeMap::from([
            (CategorySpec::Single("approach".into()), count(5)),
            (CategorySpec::Single("background".into()), size),
        ]);
        let pinned: Vec<usize> = (0..n_pinned).collect();
        let (drawn, _, after) = group
            .sampler(Some(0))
            .with_pinned(pinned.clone())
            .unwrap()
            .subsample_indices_by_categories(&sizes, 1, None, NO_RNG)
            .unwrap();
        let background = drawn.partition_point(|&i| i < 100);
        assert_eq!(background, expected);
        assert_eq!(drawn[..n_pinned], pinned);
        assert_eq!(drawn.len() - background, 5);
        assert_eq!(after.excluded(), drawn);
    }
}

#[test]
fn a_pinned_row_counts_for_one_of_the_keys_with_its_category() {
    let group = background_then_approach();
    let both = CategorySpec::Multiple(vec!["approach".into(), "background".into()]);
    let sizes = BTreeMap::from([
        (both, Proportion::Count(50)),
        (
            CategorySpec::Single("background".into()),
            Proportion::Count(30),
        ),
    ]);
    let (drawn, _, _) = group
        .sampler(Some(0))
        .with_pinned((0..30).collect())
        .unwrap()
        .subsample_indices_by_categories(&sizes, 1, None, NO_RNG)
        .unwrap();
    // The pins fill the key of the single name. The other key draws all of its
    // rows.
    assert_eq!(drawn.len(), 80);
}

#[test]
fn a_size_is_taken_of_the_rows_that_are_not_excluded() {
    let group = background_then_approach();
    let sampler = group
        .sampler(Some(0))
        .with_excluded((0..20).collect())
        .unwrap()
        .with_pinned((20..50).collect())
        .unwrap();
    let spec = CategorySpec::Multiple(vec!["approach".into(), "background".into()]);
    for (size, expected) in [(1.0, 100), (0.5, 50)] {
        let sizes = BTreeMap::from([(spec.clone(), Proportion::Fraction(size))]);
        let (drawn, _, _) = sampler
            .subsample_indices_by_categories(&sizes, 1, None, NO_RNG)
            .unwrap();
        assert_eq!(drawn.len(), expected);
        assert!(drawn.iter().all(|&i| i >= 20));
    }
}

// --- where_ with exclusions and draws ---

#[test]
fn where_no_filters_returns_all_non_excluded() {
    let ag = common::sample_annotated_dyad_group();
    let s = ag.sampler(Some(42));
    let kp = columnar_store::ColumnKey::new("x");
    let (indices, dm) = s.where_(&kp, None, None, false, None).expect("valid");
    assert_eq!(indices.len(), ag.num_samples());
    assert!(dm.is_none());
}

#[test]
fn where_respects_exclusion() {
    let ag = common::sample_annotated_dyad_group();
    let s = ag.sampler(Some(42));
    let (_, s) = s
        .subsample_indices(&Proportion::Count(5), 0, NO_RNG)
        .expect("subsample succeeds");
    let kp = columnar_store::ColumnKey::new("x");
    let (indices, _) = s.where_(&kp, None, None, false, None).expect("valid");
    assert_eq!(indices.len(), ag.num_samples() - 5);
}

#[test]
fn where_then_subsample_indices_from_size_subsamples() {
    let ag = common::sample_annotated_dyad_group();
    let s = ag.sampler(Some(42));
    let kp = columnar_store::ColumnKey::new("x");
    let (pool, _) = s.where_(&kp, None, None, false, None).expect("valid");
    let (indices, _) = s
        .subsample_indices_from(&pool, &Proportion::Count(10), 0, NO_RNG)
        .expect("subsample succeeds");
    assert_eq!(indices.len(), 10);
}

#[test]
fn where_then_subsample_from_adds_picks_to_exclusion() {
    let ag = common::sample_annotated_dyad_group();
    let s = ag.sampler(Some(42));
    let kp = columnar_store::ColumnKey::new("x");
    let (pool, _) = s.where_(&kp, None, None, false, None).expect("valid");
    let (indices, after) = s
        .subsample_indices_from(&pool, &Proportion::Count(10), 0, NO_RNG)
        .expect("subsample succeeds");
    assert_eq!(indices.len(), 10);
    assert_eq!(after.excluded().len(), 10);
    let excluded: std::collections::BTreeSet<usize> = after.excluded().iter().copied().collect();
    let picked: std::collections::BTreeSet<usize> = indices.iter().copied().collect();
    assert_eq!(excluded, picked);
}

#[test]
fn indices_where_without_size_leaves_exclusion_unchanged() {
    // A pure filter must not exclude the matches.
    let ag = common::sample_annotated_dyad_group();
    let s = ag.sampler(Some(42));
    let kp = columnar_store::ColumnKey::new("x");
    let (_indices, _dm) = s.where_(&kp, None, None, false, None).expect("valid");
    assert!(s.excluded().is_empty());
}

#[test]
fn where_then_subsample_from_chained_does_not_repeat() {
    // Each draw takes more than half of the pool. Two draws would share rows if
    // the returned sampler did not exclude the first ones.
    let ag = common::sample_annotated_dyad_group();
    let s = ag.sampler(Some(42));
    let kp = columnar_store::ColumnKey::new("x");
    let (pool, _) = s.where_(&kp, None, None, false, None).expect("valid");
    let pool_len = pool.len();
    assert!(pool_len >= 4, "fixture must have >=4 eligible samples");
    let draw = pool_len / 2 + 1;

    let (first, s1) = s
        .subsample_indices_from(&pool, &Proportion::Count(draw), 0, NO_RNG)
        .expect("subsample succeeds");
    let (pool2, _) = s1.where_(&kp, None, None, false, None).expect("valid");
    let (second, _) = s1
        .subsample_indices_from(&pool2, &Proportion::Count(draw), 0, NO_RNG)
        .expect("subsample succeeds");

    let first_set: std::collections::BTreeSet<usize> = first.iter().copied().collect();
    let second_set: std::collections::BTreeSet<usize> = second.iter().copied().collect();
    assert!(
        first_set.is_disjoint(&second_set),
        "chained size draws must not repeat picks (first {first:?}, second {second:?})"
    );
}

#[test]
fn where_empty_result_returns_empty() {
    let ag = common::sample_annotated_dyad_group();
    let total = ag.num_samples();
    let s = ag.sampler(Some(42));
    let (_, s) = s
        .subsample_indices(&Proportion::Count(total), 0, NO_RNG)
        .expect("subsample succeeds");
    let kp = columnar_store::ColumnKey::new("x");
    let (indices, _) = s
        .where_(&kp, None, None, false, None)
        .expect("valid -- empty is ok");
    assert!(indices.is_empty());
}

#[test]
fn where_not_directed_at_recipient_filters_foreground() {
    let ag = common::sample_annotated_dyad_group();
    let s = ag.sampler(Some(42));
    let kp = columnar_store::ColumnKey::new("x");
    // All observations are background -> not_directed_at_recipient keeps all
    let (indices, _) = s.where_(&kp, None, None, true, None).expect("valid");
    assert_eq!(indices.len(), ag.num_samples());
}

#[test]
fn subsample_foreground_with_other_invalid_keypoint_errors() {
    let ag = common::sample_annotated_dyad_group();
    let s = ag.sampler(Some(42));
    let mut freq = BTreeMap::new();
    freq.insert(vec![0, 1], Proportion::Fraction(0.5));
    // "x" is a scalar column, not a valid keypoint column — DM computation fails
    let result = s.subsample_foreground_with_other(
        &columnar_store::ColumnKey::new("x"),
        &freq,
        0,
        None,
        NO_RNG,
    );
    assert!(result.is_err());
}

// --- RNG override on where_ then subsample_indices_from ---

#[test]
fn where_then_subsample_from_rng_override_deterministic() {
    let ag = common::sample_annotated_dyad_group();
    let s = ag.sampler(Some(42));
    let kp = columnar_store::ColumnKey::new("x");
    let (pool, _) = s.where_(&kp, None, None, false, None).expect("valid");

    let mut rng1 = StdRng::seed_from_u64(99);
    let (a, _) = s
        .subsample_indices_from(&pool, &Proportion::Count(10), 0, Some(&mut rng1))
        .expect("subsample succeeds");

    let mut rng2 = StdRng::seed_from_u64(99);
    let (b, _) = s
        .subsample_indices_from(&pool, &Proportion::Count(10), 0, Some(&mut rng2))
        .expect("subsample succeeds");

    assert_eq!(a, b, "same override seed must produce same indices");
}

#[test]
fn dataset_where_then_subsample_from_adds_picks_to_exclusion() {
    // Dataset-path analog of `where_then_subsample_from_adds_picks_to_exclusion`:
    // the dataset subsample site must merge picks into exclusions too.
    let ds = common::sample_annotated_dyad_dataset();
    let s = ds.sampler(Some(42));
    let kp = columnar_store::ColumnKey::new("x");
    let (pool, _) = s.where_(&kp, None, None, false, None).expect("valid");
    let (indices, after) = s
        .subsample_indices_from(&pool, &Proportion::Count(10), 0, NO_RNG)
        .expect("subsample succeeds");
    assert_eq!(indices.len(), 10);
    assert_eq!(after.excluded().len(), 10);
    let excluded: std::collections::BTreeSet<usize> = after.excluded().iter().copied().collect();
    let picked: std::collections::BTreeSet<usize> = indices.iter().copied().collect();
    assert_eq!(excluded, picked);
}

#[test]
fn subsample_foreground_with_other_empty_map_with_rng() {
    use containers::DistanceMatrix;
    use ndarray::Array3;
    use std::sync::Arc;

    let ag = common::sample_annotated_dyad_group();
    let s = ag.sampler(Some(42));
    let freq: BTreeMap<Vec<i32>, Proportion> = BTreeMap::new();
    let mut override_rng = StdRng::seed_from_u64(77);
    // Provide a pre-computed DM to avoid DM computation on the early-return path
    // (the fixture's "x" column is scalar, not a valid keypoint)
    let dummy_dm = Arc::new(DistanceMatrix {
        matrix: Array3::<f64>::zeros((0, 0, 0)),
        start: 0,
        stop: 0,
        individuals: BTreeMap::new(),
    });
    // Empty frequency map -> early return with empty indices
    let (indices, _dm, _) = s
        .subsample_foreground_with_other(
            &columnar_store::ColumnKey::new("x"),
            &freq,
            0,
            Some(&dummy_dm),
            Some(&mut override_rng),
        )
        .unwrap();
    assert!(indices.is_empty());
}

#[test]
fn subsample_foreground_with_other_empty_map_leaves_exclusion_unchanged() {
    use containers::DistanceMatrix;
    use ndarray::Array3;
    use std::sync::Arc;

    let ag = common::sample_annotated_dyad_group();
    let s = ag.sampler(Some(42));
    let freq: BTreeMap<Vec<i32>, Proportion> = BTreeMap::new();
    let dummy_dm = Arc::new(DistanceMatrix {
        matrix: Array3::<f64>::zeros((0, 0, 0)),
        start: 0,
        stop: 0,
        individuals: BTreeMap::new(),
    });
    let (_indices, _dm, after) = s
        .subsample_foreground_with_other(
            &columnar_store::ColumnKey::new("x"),
            &freq,
            0,
            Some(&dummy_dm),
            NO_RNG,
        )
        .unwrap();
    assert!(after.excluded().is_empty());
}

#[test]
fn subsample_foreground_with_other_adds_picks_to_exclusion() {
    // A draw of foreground rows needs the distances of a keypoint column.
    let ag = common::sample_annotated_dyad_group_with_keypoints();
    let s = ag.sampler(Some(42));
    let kp = columnar_store::ColumnKey::new("kp");
    let mut freq = BTreeMap::new();
    freq.insert(vec![0], Proportion::Count(2));
    let (indices, _dm, after) = s
        .subsample_foreground_with_other(&kp, &freq, 0, None, NO_RNG)
        .expect("valid");
    assert!(
        !indices.is_empty(),
        "fixture must yield a non-empty foreground draw"
    );
    let excluded: std::collections::BTreeSet<usize> = after.excluded().iter().copied().collect();
    let picked: std::collections::BTreeSet<usize> = indices.iter().copied().collect();
    assert_eq!(excluded, picked);
    assert!(after.pinned().is_empty());
}

#[test]
fn dataset_subsample_foreground_with_other_adds_picks_to_exclusion() {
    let ds = common::sample_annotated_dyad_dataset_with_keypoints();
    let s = ds.sampler(Some(42));
    let kp = columnar_store::ColumnKey::new("kp");
    let mut freq = BTreeMap::new();
    freq.insert(vec![0], Proportion::Count(2));
    let (indices, _dm, after) = s
        .subsample_foreground_with_other(&kp, &freq, 0, None, NO_RNG)
        .expect("valid");
    assert!(
        !indices.is_empty(),
        "fixture must yield a non-empty foreground draw"
    );
    let excluded: std::collections::BTreeSet<usize> = after.excluded().iter().copied().collect();
    let picked: std::collections::BTreeSet<usize> = indices.iter().copied().collect();
    assert_eq!(excluded, picked);
    assert!(after.pinned().is_empty());
}

#[test]
fn dataset_where_then_subsample_from_rng_override_deterministic() {
    let ds = common::sample_annotated_dyad_dataset();
    let s = ds.sampler(Some(42));
    let kp = columnar_store::ColumnKey::new("x");
    let (pool, _) = s.where_(&kp, None, None, false, None).expect("valid");

    let mut rng1 = StdRng::seed_from_u64(55);
    let (a, _) = s
        .subsample_indices_from(&pool, &Proportion::Count(10), 0, Some(&mut rng1))
        .expect("subsample succeeds");

    let mut rng2 = StdRng::seed_from_u64(55);
    let (b, _) = s
        .subsample_indices_from(&pool, &Proportion::Count(10), 0, Some(&mut rng2))
        .expect("subsample succeeds");

    assert!(!a.is_empty(), "subsample must produce indices");
    assert_eq!(a, b, "dataset-level override must be deterministic");
}

// --- where_ on Predicted containers ---

#[test]
fn where_predicted_group_no_filters_returns_all() {
    let pg = common::sample_annotated_predicted_dyad_group();
    let s = pg.sampler(Some(42));
    let kp = columnar_store::ColumnKey::new("x");
    let (indices, dm) = s.where_(&kp, None, None, false, None).unwrap();
    assert_eq!(indices.len(), pg.num_samples());
    assert!(dm.is_none());
}

#[test]
fn where_predicted_dataset_no_filters_returns_all() {
    let pd = common::sample_annotated_predicted_dyad_dataset();
    let s = pd.sampler(Some(42));
    let kp = columnar_store::ColumnKey::new("x");
    let (indices, dm) = s.where_(&kp, None, None, false, None).unwrap();
    assert_eq!(indices.len(), pd.num_samples());
    assert!(dm.is_none());
}

#[test]
fn where_then_subsample_from_advances_rng_on_none_path() {
    let ag = common::sample_annotated_dyad_group();
    let s = ag.sampler(Some(42));
    let kp = columnar_store::ColumnKey::new("x");

    // Pre-assertion: the fixture has enough eligible samples that
    // Proportion::Count(5) is strictly less than available. If this fails,
    // the test can't distinguish RNG advancement from exhaustion.
    let (all, _) = s.where_(&kp, None, None, false, None).unwrap();
    assert!(
        all.len() >= 10,
        "fixture must have >=10 eligible samples to distinguish RNG advancement \
         from exhaustion (got {})",
        all.len()
    );

    // First draw: advances the owned RNG, returns new sampler.
    let (pool, _) = s.where_(&kp, None, None, false, None).expect("valid");
    let (first, s1) = s
        .subsample_indices_from(&pool, &Proportion::Count(5), 0, NO_RNG)
        .expect("subsample succeeds");

    // Second draw on the returned sampler: must differ because RNG advanced.
    let (pool2, _) = s1.where_(&kp, None, None, false, None).expect("valid");
    let (second, _) = s1
        .subsample_indices_from(&pool2, &Proportion::Count(5), 0, NO_RNG)
        .expect("subsample succeeds");

    assert!(!first.is_empty());
    assert!(!second.is_empty());
    assert_ne!(
        first, second,
        "chained draws must produce different samples"
    );
}

#[test]
fn subsample_foreground_with_other_can_be_chained_with_an_empty_map() {
    // The "x" column is a scalar, and a size for a rank fails without keypoints.
    // The empty map returns before the distances are used. The Python tests draw
    // twice from a group with keypoints and compare the rows.
    use containers::DistanceMatrix;
    use ndarray::Array3;
    use std::sync::Arc;

    let ag = common::sample_annotated_dyad_group();
    let s = ag.sampler(Some(42));
    let kp = columnar_store::ColumnKey::new("x");
    let dummy_dm = Arc::new(DistanceMatrix {
        matrix: Array3::<f64>::zeros((0, 0, 0)),
        start: 0,
        stop: 0,
        individuals: BTreeMap::new(),
    });

    let freq: BTreeMap<Vec<i32>, Proportion> = BTreeMap::new();
    let (first, _dm1, s1) = s
        .subsample_foreground_with_other(&kp, &freq, 0, Some(&dummy_dm), NO_RNG)
        .unwrap();
    let (second, _dm2, _s2) = s1
        .subsample_foreground_with_other(&kp, &freq, 0, Some(&dummy_dm), NO_RNG)
        .unwrap();

    // Empty-map path: both draws return empty; assert structural shape.
    assert!(first.is_empty());
    assert!(second.is_empty());
}

// --- where_ pure-filter coverage (Group + Dataset) ---

#[test]
fn where_returns_all_matches_no_subsample_group() {
    let ag = common::sample_annotated_dyad_group();
    let s = ag.sampler(Some(42));
    let kp = columnar_store::ColumnKey::new("x");
    // Two-tuple return, all matches, no exclusion mutation.
    let (indices, dm) = s.where_(&kp, None, None, false, None).expect("valid");
    assert_eq!(indices.len(), ag.num_samples());
    assert!(dm.is_none());
    assert!(s.excluded().is_empty(), "where_ must not mutate excluded");
    assert!(s.pinned().is_empty(), "where_ must not mutate pinned");
}

#[test]
fn where_is_idempotent_no_rng_advance() {
    let ag = common::sample_annotated_dyad_group();
    let s = ag.sampler(Some(42));
    let kp = columnar_store::ColumnKey::new("x");
    let (a, _) = s.where_(&kp, None, None, false, None).expect("valid");
    let (b, _) = s.where_(&kp, None, None, false, None).expect("valid");
    assert_eq!(a, b, "where_ is a deterministic pure filter");
}

#[test]
fn where_returns_dm_when_neighbor_rank_set_group() {
    let ag = common::sample_annotated_dyad_group_with_keypoints();
    let s = ag.sampler(Some(42));
    let kp = columnar_store::ColumnKey::new("kp");
    let (_indices, dm) = s.where_(&kp, None, Some(&[0]), false, None).expect("valid");
    assert!(dm.is_some(), "neighbor_rank filter must compute a DM");
}

#[test]
fn where_dataset_returns_all_matches() {
    let ds = common::sample_annotated_dyad_dataset();
    let s = ds.sampler(Some(42));
    let kp = columnar_store::ColumnKey::new("x");
    let (indices, dm) = s.where_(&kp, None, None, false, None).expect("valid");
    assert_eq!(indices.len(), ds.num_samples());
    assert!(dm.is_none());
    assert!(s.excluded().is_empty());
}

// --- Draws per rank that a seed has to reproduce ---

fn golden_foreground_freq() -> BTreeMap<Vec<i32>, Proportion> {
    let mut freq = BTreeMap::new();
    freq.insert(vec![0], Proportion::Count(2));
    freq.insert(vec![1], Proportion::Count(2));
    freq
}

/// (seed, expected indices) for two draws from each of the ranks 0 and 1.
const FOREGROUND_GOLDEN: &[(u64, &[usize])] = &[
    (0, &[15, 16, 25, 56]),
    (1, &[13, 15, 25, 54]),
    (7, &[14, 16, 26, 55]),
    (42, &[15, 16, 23, 53]),
    (99, &[13, 15, 25, 54]),
    (12345, &[15, 16, 26, 53]),
];

#[test]
fn subsample_foreground_with_other_group_golden_parity() {
    let ag = common::sample_annotated_dyad_group_with_keypoints();
    let kp = columnar_store::ColumnKey::new("kp");
    for &(seed, expected) in FOREGROUND_GOLDEN {
        let freq = golden_foreground_freq();
        // owned-rng path
        let s = ag.sampler(Some(seed));
        let (indices, _dm, _) = s
            .subsample_foreground_with_other(&kp, &freq, 0, None, NO_RNG)
            .expect("valid");
        assert_eq!(
            indices, expected,
            "group owned-rng foreground draw diverged from golden (seed {seed})"
        );
        // override-rng path with the same seed
        let s = ag.sampler(Some(seed));
        let mut ov = StdRng::seed_from_u64(seed);
        let (indices2, _dm2, _) = s
            .subsample_foreground_with_other(&kp, &freq, 0, None, Some(&mut ov))
            .expect("valid");
        assert_eq!(
            indices2, expected,
            "group override-rng foreground draw diverged from golden (seed {seed})"
        );
    }
}

#[test]
fn subsample_foreground_with_other_dataset_golden_parity() {
    let ds = common::sample_annotated_dyad_dataset_with_keypoints();
    let kp = columnar_store::ColumnKey::new("kp");
    for &(seed, expected) in FOREGROUND_GOLDEN {
        let freq = golden_foreground_freq();
        let s = ds.sampler(Some(seed));
        let (indices, _dm, _) = s
            .subsample_foreground_with_other(&kp, &freq, 0, None, NO_RNG)
            .expect("valid");
        assert_eq!(
            indices, expected,
            "dataset owned-rng foreground draw diverged from golden (seed {seed})"
        );
        let s = ds.sampler(Some(seed));
        let mut ov = StdRng::seed_from_u64(seed);
        let (indices2, _dm2, _) = s
            .subsample_foreground_with_other(&kp, &freq, 0, None, Some(&mut ov))
            .expect("valid");
        assert_eq!(
            indices2, expected,
            "dataset override-rng foreground draw diverged from golden (seed {seed})"
        );
    }
}

// --- Draws from a pool with a sampler that has pinned indices ---

#[test]
fn subsample_indices_from_force_includes_pins_after_where() {
    // A pinned index outside the filtered pool still lands in
    // the result.
    let ag = common::sample_annotated_dyad_group();
    let s = ag.sampler(Some(42));
    let kp = columnar_store::ColumnKey::new("x");
    let (pool, _) = s.where_(&kp, None, None, false, None).expect("valid");
    assert!(pool.len() > 6, "fixture must have a sizeable pool");
    // Pin an index, then draw from a pool that excludes it.
    let pin = pool[pool.len() - 1];
    let restricted: Vec<usize> = pool[..4].to_vec();
    let s = s.with_pinned(vec![pin]).expect("valid");
    let (indices, _) = s
        .subsample_indices_from(&restricted, &Proportion::Count(3), 0, NO_RNG)
        .expect("valid");
    assert!(
        indices.contains(&pin),
        "the composed draw must force-include the pin"
    );
}

#[test]
fn intervals_of_another_dyad_are_clipped_to_the_timestamps_of_this_one() {
    // The pair (1, 3) starts later and stops earlier than the pair (1, 2).
    let trajectories = BTreeMap::from([
        (DiscreteScalar::I64(1), common::make_trajectory(0, 29)),
        (DiscreteScalar::I64(2), common::make_trajectory(0, 29)),
        (DiscreteScalar::I64(3), common::make_trajectory(10, 19)),
    ]);
    let config = common::sample_category_config();
    // Before, across and after the timestamps of the pair (1, 3).
    let intervals = [(0, 4, "groom"), (5, 24, "approach"), (25, 29, "groom")];
    let identity = [("actor", vec![1; 3]), ("recipient", vec![2; 3])];
    let group = Group::<Dyad>::from_trajectories(trajectories, DiscreteDType::I64)
        .unwrap()
        .with_annotations(
            &common::labeled_intervals(config.dtype(), &intervals, &identity),
            config,
        )
        .unwrap();
    let sampler = group.sampler(Some(0));
    let key = columnar_store::ColumnKey::new("x");
    // Samples 0 to 29 belong to the pair (1, 2), samples 30 to 39 to (1, 3).
    let across: Vec<usize> = (5..=24).chain(30..=39).collect();
    let outside: Vec<usize> = (0..=4).chain(25..=29).collect();
    for (name, expected) in [("approach", across), ("groom", outside)] {
        let (found, _) = sampler
            .where_(
                &key,
                Some(InteractionScope::AnyDyad(&[name])),
                None,
                false,
                None,
            )
            .unwrap();
        assert_eq!(found, expected, "{name}");
    }
}
