mod common;

use std::collections::{BTreeMap, BTreeSet};

use columnar_store::{DiscreteDType, DiscreteScalar};
use containers::{Dyad, Element, Group, HasMetadata, Individual, SelectionMode};

#[test]
fn group_send_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Group<Individual>>();
}

#[test]
fn individual_group_round_trip() {
    let mut trajs = BTreeMap::new();
    trajs.insert(DiscreteScalar::I64(1), common::make_trajectory(0, 99));
    trajs.insert(DiscreteScalar::I64(2), common::make_trajectory(0, 49));

    let group = Group::<Individual>::from_trajectories(trajs, DiscreteDType::I64).unwrap();
    assert_eq!(group.len(), 2);
    assert_eq!(group.num_samples(), 150);

    let ind = group.get(&DiscreteScalar::I64(1)).unwrap();
    assert_eq!(ind.trajectory().start_timestamp(), 0);
    assert_eq!(ind.trajectory().end_timestamp(), 99);
}

#[test]
fn individual_group_from_trajectories() {
    let mut trajectories = BTreeMap::new();
    trajectories.insert(DiscreteScalar::I64(1), common::make_trajectory(0, 4));
    trajectories.insert(DiscreteScalar::I64(2), common::make_trajectory(0, 9));
    let group = Group::<Individual>::from_trajectories(trajectories, DiscreteDType::I64).unwrap();
    assert_eq!(group.len(), 2);
    assert_eq!(group.num_samples(), 15);
}

#[test]
fn individual_group_from_trajectories_empty_errors() {
    use containers::Id;
    let trajectories: BTreeMap<Id, _> = BTreeMap::new();
    let result = Group::<Individual>::from_trajectories(trajectories, DiscreteDType::I64);
    assert!(result.is_err());
}

#[test]
fn dyad_group_from_trajectories() {
    let mut trajectories = BTreeMap::new();
    trajectories.insert(DiscreteScalar::I64(1), common::make_trajectory(0, 9));
    trajectories.insert(DiscreteScalar::I64(2), common::make_trajectory(0, 9));
    trajectories.insert(DiscreteScalar::I64(3), common::make_trajectory(0, 9));
    let group = Group::<Dyad>::from_trajectories(trajectories, DiscreteDType::I64).unwrap();
    // 3 actors → 3*2 = 6 ordered pairs
    assert_eq!(group.len(), 6);
}

#[test]
fn dyad_group_from_trajectories_one_actor_errors() {
    let mut trajectories = BTreeMap::new();
    trajectories.insert(DiscreteScalar::I64(1), common::make_trajectory(0, 4));
    let result = Group::<Dyad>::from_trajectories(trajectories, DiscreteDType::I64);
    assert!(result.is_err());
}

#[test]
fn dyad_group_actors() {
    let mut trajectories = BTreeMap::new();
    trajectories.insert(DiscreteScalar::I64(1), common::make_trajectory(0, 9));
    trajectories.insert(DiscreteScalar::I64(2), common::make_trajectory(0, 9));
    let group = Group::<Dyad>::from_trajectories(trajectories, DiscreteDType::I64).unwrap();
    let actors = group.actors();
    assert_eq!(actors.len(), 2);
    assert!(actors.contains(&DiscreteScalar::I64(1)));
    assert!(actors.contains(&DiscreteScalar::I64(2)));
}

#[test]
fn dyad_group_partial_overlap() {
    let mut trajectories = BTreeMap::new();
    trajectories.insert(DiscreteScalar::I64(1), common::make_trajectory(0, 4));
    trajectories.insert(DiscreteScalar::I64(2), common::make_trajectory(3, 7));
    let group = Group::<Dyad>::from_trajectories(trajectories, DiscreteDType::I64).unwrap();
    assert_eq!(group.len(), 2);
    let dyad_12 = group
        .get(&(DiscreteScalar::I64(1), DiscreteScalar::I64(2)))
        .unwrap();
    assert_eq!(dyad_12.num_samples(), 2);
}

#[test]
fn dyad_group_select_actors() {
    let mut trajectories = BTreeMap::new();
    trajectories.insert(DiscreteScalar::I64(1), common::make_trajectory(0, 9));
    trajectories.insert(DiscreteScalar::I64(2), common::make_trajectory(0, 9));
    trajectories.insert(DiscreteScalar::I64(3), common::make_trajectory(0, 9));
    let group = Group::<Dyad>::from_trajectories(trajectories, DiscreteDType::I64).unwrap();
    let mut keep = BTreeSet::new();
    keep.insert(DiscreteScalar::I64(1));
    let selected = group.with_selection(&keep, SelectionMode::Select).unwrap();
    assert_eq!(selected.len(), 2);
}
