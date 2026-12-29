mod common;

use containers::{Describable, Dyad, Element, HasMetadata, Id, Individual};

#[test]
fn individual_send_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Individual>();
}

#[test]
fn dyad_send_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Dyad>();
}

#[test]
fn dyad_symmetric_construction() {
    let traj_a = common::make_trajectory(0, 9);
    let traj_b = common::make_trajectory(3, 12);

    let d_ab = Dyad::new(traj_a.clone(), traj_b.clone());
    let d_ba = Dyad::new(traj_b, traj_a);

    // Same overlap window, same num_samples
    assert_eq!(d_ab.num_samples(), d_ba.num_samples());
    assert_eq!(
        d_ab.trajectory().start_timestamp(),
        d_ba.trajectory().start_timestamp()
    );
}

#[test]
fn individual_num_samples() {
    let traj = common::make_trajectory(0, 4);
    let ind = Individual::new(traj);
    assert_eq!(ind.num_samples(), 5);
}

#[test]
fn individual_trajectory_access() {
    let traj = common::make_trajectory(10, 14);
    let ind = Individual::new(traj);
    assert_eq!(ind.trajectory().start_timestamp(), 10);
    assert_eq!(ind.trajectory().end_timestamp(), 14);
}

#[test]
fn individual_is_clone() {
    let traj = common::make_trajectory(0, 2);
    let ind = Individual::new(traj);
    let cloned = ind.clone();
    assert_eq!(cloned.num_samples(), 3);
}

#[test]
fn individual_element_actor_id() {
    let id = Id::I64(42);
    assert_eq!(<Individual as Element>::actor_id(&id), &Id::I64(42));
}

#[test]
fn dyad_overlapping() {
    let traj_a = common::make_trajectory(0, 9); // timestamps 0..=9
    let traj_b = common::make_trajectory(5, 14); // timestamps 5..=14
    let dyad = Dyad::new(traj_a, traj_b);
    // Common window: [5, 9], length 5
    assert_eq!(dyad.num_samples(), 5);
    assert_eq!(dyad.trajectory().start_timestamp(), 5);
    assert_eq!(dyad.trajectory_other().start_timestamp(), 5);
    assert_eq!(dyad.trajectory().end_timestamp(), 9);
    assert_eq!(dyad.trajectory_other().end_timestamp(), 9);
}

#[test]
fn dyad_identical_range() {
    let traj_a = common::make_trajectory(0, 4);
    let traj_b = common::make_trajectory(0, 4);
    let dyad = Dyad::new(traj_a, traj_b);
    assert_eq!(dyad.num_samples(), 5);
}

#[test]
fn dyad_no_overlap() {
    let traj_a = common::make_trajectory(0, 4); // 0..=4
    let traj_b = common::make_trajectory(10, 14); // 10..=14
    let dyad = Dyad::new(traj_a, traj_b);
    assert_eq!(dyad.num_samples(), 0);
    assert!(dyad.trajectory().is_empty());
    assert!(dyad.trajectory_other().is_empty());
}

#[test]
fn dyad_adjacent_no_overlap() {
    let traj_a = common::make_trajectory(0, 4); // 0..=4
    let traj_b = common::make_trajectory(5, 9); // 5..=9
    let dyad = Dyad::new(traj_a, traj_b);
    assert_eq!(dyad.num_samples(), 0);
}

#[test]
fn dyad_single_frame_overlap() {
    let traj_a = common::make_trajectory(0, 5);
    let traj_b = common::make_trajectory(5, 10);
    let dyad = Dyad::new(traj_a, traj_b);
    assert_eq!(dyad.num_samples(), 1);
    assert_eq!(dyad.trajectory().start_timestamp(), 5);
}

#[test]
fn dyad_element_actor_id() {
    let key = (Id::I64(1), Id::I64(2));
    assert_eq!(<Dyad as Element>::actor_id(&key), &Id::I64(1));
}

#[test]
fn dyad_empty_first_input() {
    let traj_a = common::make_trajectory(0, 4);
    let empty = traj_a.slice(0..0).expect("empty slice");
    let traj_b = common::make_trajectory(0, 4);
    let dyad = Dyad::new(empty, traj_b);
    assert_eq!(dyad.num_samples(), 0);
}

#[test]
fn dyad_empty_second_input() {
    let traj_a = common::make_trajectory(0, 4);
    let traj_b = common::make_trajectory(0, 4);
    let empty = traj_b.slice(0..0).expect("empty slice");
    let dyad = Dyad::new(traj_a, empty);
    assert_eq!(dyad.num_samples(), 0);
}

#[test]
fn individual_describe_single_interval() {
    let traj = common::make_trajectory(0, 9);
    let ind = Individual::new(traj);
    let desc = ind.describe();
    assert_eq!(desc.num_intervals(), 1);
    assert_eq!(desc.num_samples(), 10);
    let interval = &desc.intervals()[0];
    assert_eq!(interval.global_start, 0);
    assert_eq!(interval.len, 10);
    assert!(interval.category_code.is_none());
}

#[test]
fn dyad_describe_single_interval() {
    let traj_a = common::make_trajectory(0, 9);
    let traj_b = common::make_trajectory(0, 9);
    let dyad = Dyad::new(traj_a, traj_b);
    let desc = dyad.describe();
    assert_eq!(desc.num_intervals(), 1);
    assert_eq!(desc.num_samples(), 10);
}
