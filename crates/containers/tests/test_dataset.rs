mod common;

use std::collections::BTreeMap;

use columnar_store::{DiscreteDType, DiscreteScalar};
use containers::{Dataset, Dyad, HasMetadata, Individual, Proportion};
use rand::SeedableRng;
use rand::rngs::StdRng;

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
        .unwrap()
}

#[test]
fn dataset_send_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Dataset<Individual>>();
}

#[test]
fn split_and_k_fold_deterministic() {
    let ds = sample_dataset();

    let mut rng1 = StdRng::seed_from_u64(42);
    let mut rng2 = StdRng::seed_from_u64(42);

    let (a1, b1) = ds.split(&Proportion::Count(2), None, &mut rng1).unwrap();
    let (a2, b2) = ds.split(&Proportion::Count(2), None, &mut rng2).unwrap();

    assert_eq!(a1.actors(), a2.actors());
    assert_eq!(b1.actors(), b2.actors());
}

#[test]
fn k_fold_all_test_sets_cover_all_actors() {
    let ds = sample_dataset();
    let all_actors = ds.actors();
    let mut rng = StdRng::seed_from_u64(42);

    let folds = ds.k_fold(3, None, &mut rng).unwrap();
    let mut seen = std::collections::BTreeSet::new();
    for (_, test) in &folds {
        seen.extend(test.actors());
    }
    assert_eq!(seen, all_actors);
}

#[test]
fn k_fold_train_test_no_overlap() {
    let ds = sample_dataset();
    let mut rng = StdRng::seed_from_u64(42);
    let folds = ds.k_fold(3, None, &mut rng).unwrap();
    for (train, test) in &folds {
        assert!(train.actors().is_disjoint(&test.actors()));
    }
}

fn sample_dyad_dataset() -> Dataset<Dyad> {
    let mut trajectories = BTreeMap::new();

    let mut g1 = BTreeMap::new();
    g1.insert(DiscreteScalar::I64(1), common::make_trajectory(0, 9));
    g1.insert(DiscreteScalar::I64(2), common::make_trajectory(0, 9));
    trajectories.insert(DiscreteScalar::I64(100), g1);

    let mut g2 = BTreeMap::new();
    g2.insert(DiscreteScalar::I64(3), common::make_trajectory(0, 9));
    g2.insert(DiscreteScalar::I64(4), common::make_trajectory(0, 9));
    trajectories.insert(DiscreteScalar::I64(200), g2);

    Dataset::<Dyad>::from_trajectories(trajectories, DiscreteDType::I64, DiscreteDType::I64)
        .unwrap()
}

#[test]
fn dataset_dyad_groups_and_actors() {
    let ds = sample_dyad_dataset();
    assert_eq!(ds.len(), 2);
    for (_, group) in ds.iter() {
        assert_eq!(group.len(), 2); // 2 ordered dyads per group of 2
    }
    assert_eq!(ds.actors().len(), 4);
}

#[test]
fn dataset_dyad_split() {
    let ds = sample_dyad_dataset();
    let mut rng = StdRng::seed_from_u64(42);
    let (train, test) = ds.split(&Proportion::Count(2), None, &mut rng).unwrap();
    assert!(train.actors().is_disjoint(&test.actors()));
}

#[test]
fn individual_dataset_from_trajectories() {
    let mut trajectories = BTreeMap::new();

    let mut g1 = BTreeMap::new();
    g1.insert(DiscreteScalar::I64(1), common::make_trajectory(0, 4));
    g1.insert(DiscreteScalar::I64(2), common::make_trajectory(0, 9));
    trajectories.insert(DiscreteScalar::I64(100), g1);

    let mut g2 = BTreeMap::new();
    g2.insert(DiscreteScalar::I64(3), common::make_trajectory(0, 2));
    trajectories.insert(DiscreteScalar::I64(200), g2);

    let ds = Dataset::<Individual>::from_trajectories(
        trajectories,
        DiscreteDType::I64,
        DiscreteDType::I64,
    )
    .unwrap();
    assert_eq!(ds.len(), 2);
    assert_eq!(ds.num_samples(), 18);
}

#[test]
fn individual_dataset_from_trajectories_empty_errors() {
    let trajectories: BTreeMap<DiscreteScalar, BTreeMap<DiscreteScalar, _>> = BTreeMap::new();
    let result = Dataset::<Individual>::from_trajectories(
        trajectories,
        DiscreteDType::I64,
        DiscreteDType::I64,
    );
    assert!(result.is_err());
}
