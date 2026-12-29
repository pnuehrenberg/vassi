mod common;

use std::collections::BTreeMap;
use std::sync::Arc;

use columnar_store::{CategoricalDtype, ColumnKey, DiscreteDType, DiscreteScalar};
use common::{make_kp_trajectory, selection};
use containers::{
    DistanceMatrix, Dyad, Error, Group, Id, Individual, KeypointSource, group_distance_matrix,
    nearest_neighbors, neighbor_rank, neighbor_rank_matrix,
};
use postural_features::logical::SourcePoints;
use trajectory::{Quantized, TrajectoryView};

// --- observations_from_codes integration ---

#[test]
fn observations_from_codes_round_trip() {
    let dtype = Arc::new(CategoricalDtype::new(vec!["a".into(), "b".into(), "c".into()]).unwrap());
    // 10 frames: a(3), b(4), c(3)
    let codes: Vec<u8> = vec![0, 0, 0, 1, 1, 1, 1, 2, 2, 2];
    let obs = common::observations_from_codes(&codes, dtype, None).expect("valid");
    assert_eq!(obs.len(), 3);
    assert_eq!(obs.total_duration(), 10);
}

// --- Group distance matrix integration ---

/// All keypoints of a column.
fn keypoints(column: &str) -> KeypointSource {
    ColumnKey::new(column).into()
}

#[test]
fn distance_matrix_and_neighbor_rank_end_to_end() {
    let mut trajs = BTreeMap::new();
    // 3 individuals at known positions
    trajs.insert(
        DiscreteScalar::I64(1),
        make_kp_trajectory(0, 4, vec![0.0, 0.0]),
    );
    trajs.insert(
        DiscreteScalar::I64(2),
        make_kp_trajectory(0, 4, vec![5.0, 0.0]),
    );
    trajs.insert(
        DiscreteScalar::I64(3),
        make_kp_trajectory(0, 4, vec![100.0, 0.0]),
    );

    let group = Group::<Dyad>::from_trajectories(trajs, DiscreteDType::I64).expect("valid group");
    let dm = group_distance_matrix(&group, &keypoints("kp"), None).expect("valid");

    // Ind1→Ind2 = 5.0, Ind1→Ind3 = 100.0
    // From Ind1's perspective, Ind2 (rank 0) is closer than Ind3 (rank 1)
    let rank = neighbor_rank(
        &dm,
        &DiscreteScalar::I64(1),
        &DiscreteScalar::I64(2),
        &DiscreteDType::I64,
        0,
        4,
    )
    .expect("valid");
    assert_eq!(rank[0], 0); // Ind2 is nearest

    let rank = neighbor_rank(
        &dm,
        &DiscreteScalar::I64(1),
        &DiscreteScalar::I64(3),
        &DiscreteDType::I64,
        0,
        4,
    )
    .expect("valid");
    assert_eq!(rank[0], 1); // Ind3 is farthest
}

#[test]
fn distance_matrix_send_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<DistanceMatrix>();
}

// --- Distance matrix and neighbor ranks ---

fn sample_dyad_group_with_keypoints() -> Group<Dyad> {
    let mut trajs = BTreeMap::new();
    trajs.insert(
        DiscreteScalar::I64(1),
        make_kp_trajectory(0, 4, vec![0.0, 0.0, 1.0, 0.0]),
    );
    trajs.insert(
        DiscreteScalar::I64(2),
        make_kp_trajectory(0, 4, vec![10.0, 0.0, 11.0, 0.0]),
    );
    trajs.insert(
        DiscreteScalar::I64(3),
        make_kp_trajectory(0, 4, vec![0.0, 10.0, 1.0, 10.0]),
    );
    Group::<Dyad>::from_trajectories(trajs, DiscreteDType::I64).expect("valid group")
}

#[test]
fn distance_matrix_shape() {
    let group = sample_dyad_group_with_keypoints();
    let dm = group_distance_matrix(&group, &keypoints("kp"), None).expect("valid");
    assert_eq!(dm.matrix.shape(), &[5, 3, 3]);
    assert_eq!(dm.individuals.len(), 3);
    assert_eq!(dm.start, 0);
    assert_eq!(dm.stop, 4);
}

#[test]
fn distance_matrix_diagonal_is_nan() {
    let group = sample_dyad_group_with_keypoints();
    let dm = group_distance_matrix(&group, &keypoints("kp"), None).expect("valid");
    for t in 0..5 {
        for i in 0..3 {
            assert!(dm.matrix[[t, i, i]].is_nan());
        }
    }
}

#[test]
fn distance_matrix_values_correct() {
    let group = sample_dyad_group_with_keypoints();
    let dm = group_distance_matrix(&group, &keypoints("kp"), None).expect("valid");

    let idx1 = dm.individuals[&DiscreteScalar::I64(1)];
    let idx2 = dm.individuals[&DiscreteScalar::I64(2)];
    let idx3 = dm.individuals[&DiscreteScalar::I64(3)];

    let d12 = dm.matrix[[0, idx1, idx2]];
    assert!((d12 - 9.0).abs() < 1e-10);

    let d13 = dm.matrix[[0, idx1, idx3]];
    assert!((d13 - 10.0).abs() < 1e-10);

    let d21 = dm.matrix[[0, idx2, idx1]];
    assert!((d12 - d21).abs() < 1e-10);
}

#[test]
fn distance_matrix_missing_column_errors() {
    let group = sample_dyad_group_with_keypoints();
    let result = group_distance_matrix(&group, &keypoints("nonexistent"), None);
    assert!(result.is_err());
}

#[test]
fn neighbor_rank_basic() {
    let group = sample_dyad_group_with_keypoints();
    let dm = group_distance_matrix(&group, &keypoints("kp"), None).expect("valid");

    // Rank of individual 2 relative to individual 1
    // Ind1→Ind2 distance = 9.0, Ind1→Ind3 distance = 10.0
    // Ind2 is the closest non-self neighbor → rank 0
    let rank = neighbor_rank(
        &dm,
        &DiscreteScalar::I64(1),
        &DiscreteScalar::I64(2),
        &DiscreteDType::I64,
        0,
        4,
    )
    .expect("valid");
    assert_eq!(rank.len(), 5);
    for i in 0..5 {
        assert_eq!(rank[i], 0); // Ind2 is nearest to Ind1
    }
}

#[test]
fn neighbor_rank_farther_neighbor() {
    let group = sample_dyad_group_with_keypoints();
    let dm = group_distance_matrix(&group, &keypoints("kp"), None).expect("valid");

    // Rank of individual 3 relative to individual 1
    // Ind1→Ind2 = 9.0, Ind1→Ind3 = 10.0
    // Ind3 is farther than Ind2 → rank 1
    let rank = neighbor_rank(
        &dm,
        &DiscreteScalar::I64(1),
        &DiscreteScalar::I64(3),
        &DiscreteDType::I64,
        0,
        4,
    )
    .expect("valid");
    for i in 0..5 {
        assert_eq!(rank[i], 1);
    }
}

#[test]
fn neighbor_rank_unknown_individual_errors() {
    let group = sample_dyad_group_with_keypoints();
    let dm = group_distance_matrix(&group, &keypoints("kp"), None).expect("valid");

    let result = neighbor_rank(
        &dm,
        &DiscreteScalar::I64(99),
        &DiscreteScalar::I64(1),
        &DiscreteDType::I64,
        0,
        4,
    );
    assert!(result.is_err());
}

#[test]
fn neighbor_rank_temporal_out_of_bounds_errors() {
    let group = sample_dyad_group_with_keypoints();
    let dm = group_distance_matrix(&group, &keypoints("kp"), None).expect("valid");

    let result = neighbor_rank(
        &dm,
        &DiscreteScalar::I64(1),
        &DiscreteScalar::I64(2),
        &DiscreteDType::I64,
        0,
        10,
    );
    assert!(result.is_err());
}

#[test]
fn neighbor_rank_sub_window() {
    let group = sample_dyad_group_with_keypoints();
    let dm = group_distance_matrix(&group, &keypoints("kp"), None).expect("valid");

    // Only frames 1..=3 (3 frames)
    let rank = neighbor_rank(
        &dm,
        &DiscreteScalar::I64(1),
        &DiscreteScalar::I64(2),
        &DiscreteDType::I64,
        1,
        3,
    )
    .expect("valid");
    assert_eq!(rank.len(), 3);
}

// --- Keypoints for each side ---

fn bits(dm: &DistanceMatrix) -> Vec<u64> {
    dm.matrix
        .iter()
        .map(|distance| distance.to_bits())
        .collect()
}

#[test]
fn an_entry_reaches_from_the_first_side_to_the_second() {
    let group = sample_dyad_group_with_keypoints();
    let (first, second) = (selection(2, &[0]), selection(2, &[1]));
    let dm = group_distance_matrix(&group, &first, Some(&second)).expect("valid");

    // The distance from 1 to 2 is from x = 0 to x = 11, and from 2 to 1 it is from
    // x = 10 to x = 1.
    let index = |id| dm.individuals[&Id::I64(id)];
    assert_eq!(dm.matrix[[0, index(1), index(2)]], 11.0);
    assert_eq!(dm.matrix[[0, index(2), index(1)]], 9.0);

    let reverse = group_distance_matrix(&group, &second, Some(&first)).expect("valid");
    let transposed = reverse.matrix.permuted_axes([0, 2, 1]);
    for ((t, i, j), &distance) in dm.matrix.indexed_iter() {
        assert_eq!(distance.is_nan(), i == j);
        assert!(i == j || distance == transposed[[t, i, j]]);
    }
}

#[test]
fn equal_sides_give_the_distances_of_one() {
    let group = sample_dyad_group_with_keypoints();
    let all = group_distance_matrix(&group, &keypoints("kp"), None).expect("valid");
    let every_index = selection(2, &[0, 1]);
    let equal = group_distance_matrix(&group, &every_index, Some(&keypoints("kp"))).expect("valid");
    assert_eq!(bits(&all), bits(&equal));
}

#[test]
fn a_selection_has_to_fit_the_column() {
    let group = sample_dyad_group_with_keypoints();
    let result = group_distance_matrix(&group, &keypoints("kp"), Some(&selection(3, &[0])));
    let message = result.err().expect("two keypoints").to_string();
    assert_eq!(
        message,
        "column 'kp' has 2 keypoints, but the Point has a cardinality of 3"
    );
}

#[test]
fn a_selection_without_keypoints_is_refused() {
    let nothing = SourcePoints {
        name: "kp".into(),
        cardinality: 2,
        indices: Some(vec![]),
    };
    let error = KeypointSource::try_from(nothing).expect_err("no keypoints");
    assert_eq!(
        error.to_string(),
        "the Point of column 'kp' has an empty selection"
    );
}

// --- Groups of individuals ---

/// Tracks of one keypoint. Those of 1 and 3 overlap with 2, and 4 is apart.
fn partly_overlapping_tracks() -> BTreeMap<Id, TrajectoryView<Quantized>> {
    [(1, 0, 9), (2, 6, 14), (3, 12, 20), (4, 30, 35)]
        .into_iter()
        .map(|(id, start, stop)| {
            let position = vec![(id * id) as f64, 1.0];
            (Id::I64(id), make_kp_trajectory(start, stop, position))
        })
        .collect()
}

#[test]
fn individuals_have_the_distances_of_their_dyads() {
    let tracks = partly_overlapping_tracks();
    let dyads = Group::<Dyad>::from_trajectories(tracks.clone(), DiscreteDType::I64).unwrap();
    let individuals = Group::<Individual>::from_trajectories(tracks, DiscreteDType::I64).unwrap();
    let expected = group_distance_matrix(&dyads, &keypoints("kp"), None).expect("valid");
    let dm = group_distance_matrix(&individuals, &keypoints("kp"), None).expect("valid");

    assert_eq!(bits(&dm), bits(&expected));
    assert_eq!(dm.individuals, expected.individuals);
    assert_eq!((dm.start, dm.stop), (expected.start, expected.stop));
    assert_eq!((dm.start, dm.stop), (6, 14));
    assert!(!dm.individuals.contains_key(&Id::I64(4)));
}

#[test]
fn a_distance_needs_two_individuals_at_one_timestamp() {
    for ids in [&[1][..], &[1, 3, 4]] {
        let mut tracks = partly_overlapping_tracks();
        tracks.retain(|id, _| ids.iter().any(|&kept| *id == Id::I64(kept)));
        let group = Group::<Individual>::from_trajectories(tracks, DiscreteDType::I64).unwrap();
        let result = group_distance_matrix(&group, &keypoints("kp"), None);
        assert!(matches!(result, Err(Error::NoSharedTimestamp)));
    }
}

#[test]
fn one_shared_timestamp_is_enough_for_a_distance() {
    let tracks = BTreeMap::from([
        (Id::I64(1), make_kp_trajectory(0, 4, vec![0.0, 0.0])),
        (Id::I64(2), make_kp_trajectory(4, 8, vec![3.0, 4.0])),
    ]);
    let dyads = Group::<Dyad>::from_trajectories(tracks.clone(), DiscreteDType::I64).unwrap();
    let individuals = Group::<Individual>::from_trajectories(tracks, DiscreteDType::I64).unwrap();
    for dm in [
        group_distance_matrix(&dyads, &keypoints("kp"), None),
        group_distance_matrix(&individuals, &keypoints("kp"), None),
    ] {
        let dm = dm.expect("both have a row at timestamp 4");
        assert_eq!((dm.start, dm.stop), (4, 4));
        assert_eq!(dm.matrix.shape(), &[1, 2, 2]);
        assert_eq!(dm.matrix[[0, 0, 1]], 5.0);
        assert_eq!(dm.matrix[[0, 1, 0]], 5.0);
    }
}

// --- Neighbor ranking accessors ---

/// Three individuals with one keypoint each, individual 3 untracked at every
/// timestamp. Distances: 1 to 2 is 5.0; every pair involving 3 is NaN.
fn group_with_an_untracked_individual() -> Group<Dyad> {
    let mut trajs = BTreeMap::new();
    trajs.insert(
        DiscreteScalar::I64(1),
        make_kp_trajectory(0, 4, vec![0.0, 0.0]),
    );
    trajs.insert(
        DiscreteScalar::I64(2),
        make_kp_trajectory(0, 4, vec![5.0, 0.0]),
    );
    trajs.insert(
        DiscreteScalar::I64(3),
        make_kp_trajectory(0, 4, vec![f64::NAN, f64::NAN]),
    );
    Group::<Dyad>::from_trajectories(trajs, DiscreteDType::I64).expect("valid group")
}

/// Four individuals with one keypoint each on a line, placed so that
/// individuals 2 and 3 are both 5.0 away from individual 1 and individual 4 is
/// 20.0 away from it.
fn group_with_equidistant_partners() -> Group<Dyad> {
    let mut trajs = BTreeMap::new();
    trajs.insert(
        DiscreteScalar::I64(1),
        make_kp_trajectory(0, 4, vec![0.0, 0.0]),
    );
    trajs.insert(
        DiscreteScalar::I64(2),
        make_kp_trajectory(0, 4, vec![5.0, 0.0]),
    );
    trajs.insert(
        DiscreteScalar::I64(3),
        make_kp_trajectory(0, 4, vec![-5.0, 0.0]),
    );
    trajs.insert(
        DiscreteScalar::I64(4),
        make_kp_trajectory(0, 4, vec![20.0, 0.0]),
    );
    Group::<Dyad>::from_trajectories(trajs, DiscreteDType::I64).expect("valid group")
}

#[test]
fn nearest_neighbors_orders_ascending_and_skips_the_actor() {
    let group = sample_dyad_group_with_keypoints();
    let dm = group_distance_matrix(&group, &keypoints("kp"), None).expect("valid");
    let (distances, partners) = nearest_neighbors(&dm, 2);

    assert_eq!(distances.shape(), &[5, 3, 2]);
    assert_eq!(partners.shape(), &[5, 3, 2]);

    // Individual 1 sits 9.0 from individual 2 and 10.0 from individual 3.
    let idx1 = dm.individuals[&DiscreteScalar::I64(1)];
    let idx2 = dm.individuals[&DiscreteScalar::I64(2)];
    let idx3 = dm.individuals[&DiscreteScalar::I64(3)];
    for t in 0..5 {
        assert!((distances[[t, idx1, 0]] - 9.0).abs() < 1e-10);
        assert!((distances[[t, idx1, 1]] - 10.0).abs() < 1e-10);
        assert_eq!(partners[[t, idx1, 0]], idx2 as i32);
        assert_eq!(partners[[t, idx1, 1]], idx3 as i32);
        // The actor never ranks among its neighbors.
        for slot in 0..2 {
            assert_ne!(partners[[t, idx1, slot]], idx1 as i32);
        }
    }
}

#[test]
fn nearest_neighbors_indices_match_the_distances_returned() {
    let group = sample_dyad_group_with_keypoints();
    let dm = group_distance_matrix(&group, &keypoints("kp"), None).expect("valid");
    let (distances, partners) = nearest_neighbors(&dm, 2);

    for t in 0..5 {
        for actor_idx in 0..3 {
            for slot in 0..2 {
                let partner_idx = partners[[t, actor_idx, slot]];
                assert!(partner_idx >= 0, "every slot is filled in this group");
                let from_matrix = dm.matrix[[t, actor_idx, partner_idx as usize]];
                assert!((distances[[t, actor_idx, slot]] - from_matrix).abs() < 1e-10);
            }
        }
    }
}

#[test]
fn nearest_neighbors_pads_beyond_the_available_partners() {
    let group = sample_dyad_group_with_keypoints();
    let dm = group_distance_matrix(&group, &keypoints("kp"), None).expect("valid");
    // Three individuals give two partners each, so the fourth slot is padding.
    let (distances, partners) = nearest_neighbors(&dm, 4);

    assert_eq!(distances.shape(), &[5, 3, 4]);
    for t in 0..5 {
        for actor_idx in 0..3 {
            for slot in 2..4 {
                assert!(distances[[t, actor_idx, slot]].is_nan());
                assert_eq!(partners[[t, actor_idx, slot]], -1);
            }
        }
    }
}

#[test]
fn nearest_neighbors_pads_an_unobserved_partner() {
    let group = group_with_an_untracked_individual();
    let dm = group_distance_matrix(&group, &keypoints("kp"), None).expect("valid");
    let (distances, partners) = nearest_neighbors(&dm, 2);

    let idx1 = dm.individuals[&DiscreteScalar::I64(1)];
    let idx2 = dm.individuals[&DiscreteScalar::I64(2)];
    for t in 0..5 {
        assert!((distances[[t, idx1, 0]] - 5.0).abs() < 1e-10);
        assert_eq!(partners[[t, idx1, 0]], idx2 as i32);
        assert!(distances[[t, idx1, 1]].is_nan());
        assert_eq!(partners[[t, idx1, 1]], -1);
    }
}

#[test]
fn nearest_neighbors_pads_every_slot_of_an_unobserved_actor() {
    let group = group_with_an_untracked_individual();
    let dm = group_distance_matrix(&group, &keypoints("kp"), None).expect("valid");
    let (distances, partners) = nearest_neighbors(&dm, 2);

    let idx3 = dm.individuals[&DiscreteScalar::I64(3)];
    for t in 0..5 {
        for slot in 0..2 {
            assert!(distances[[t, idx3, slot]].is_nan());
            assert_eq!(partners[[t, idx3, slot]], -1);
        }
    }
}

#[test]
fn nearest_neighbors_with_zero_slots_returns_an_empty_axis() {
    let group = sample_dyad_group_with_keypoints();
    let dm = group_distance_matrix(&group, &keypoints("kp"), None).expect("valid");
    let (distances, partners) = nearest_neighbors(&dm, 0);

    assert_eq!(distances.shape(), &[5, 3, 0]);
    assert_eq!(partners.shape(), &[5, 3, 0]);
}

#[test]
fn nearest_neighbors_gives_tied_partners_separate_slots() {
    let group = group_with_equidistant_partners();
    let dm = group_distance_matrix(&group, &keypoints("kp"), None).expect("valid");
    let (distances, partners) = nearest_neighbors(&dm, 2);

    let idx1 = dm.individuals[&DiscreteScalar::I64(1)];
    let idx2 = dm.individuals[&DiscreteScalar::I64(2)];
    let idx3 = dm.individuals[&DiscreteScalar::I64(3)];
    for t in 0..5 {
        assert!((distances[[t, idx1, 0]] - 5.0).abs() < 1e-10);
        assert!((distances[[t, idx1, 1]] - 5.0).abs() < 1e-10);
        // A tie breaks toward the lower matrix index.
        assert_eq!(partners[[t, idx1, 0]], idx2 as i32);
        assert_eq!(partners[[t, idx1, 1]], idx3 as i32);
    }
}

#[test]
fn neighbor_rank_matrix_marks_the_diagonal_and_unobserved_pairs() {
    let group = group_with_an_untracked_individual();
    let dm = group_distance_matrix(&group, &keypoints("kp"), None).expect("valid");
    let ranks = neighbor_rank_matrix(&dm);

    assert_eq!(ranks.shape(), &[5, 3, 3]);
    let idx1 = dm.individuals[&DiscreteScalar::I64(1)];
    let idx2 = dm.individuals[&DiscreteScalar::I64(2)];
    let idx3 = dm.individuals[&DiscreteScalar::I64(3)];
    for t in 0..5 {
        for i in 0..3 {
            assert_eq!(ranks[[t, i, i]], -1, "the diagonal is never ranked");
        }
        assert_eq!(ranks[[t, idx1, idx2]], 0);
        assert_eq!(ranks[[t, idx2, idx1]], 0);
        assert_eq!(ranks[[t, idx1, idx3]], -1);
        assert_eq!(ranks[[t, idx3, idx1]], -1);
        assert_eq!(ranks[[t, idx2, idx3]], -1);
        assert_eq!(ranks[[t, idx3, idx2]], -1);
    }
}

#[test]
fn neighbor_rank_matrix_shares_a_rank_between_tied_partners() {
    let group = group_with_equidistant_partners();
    let dm = group_distance_matrix(&group, &keypoints("kp"), None).expect("valid");
    let ranks = neighbor_rank_matrix(&dm);

    let idx1 = dm.individuals[&DiscreteScalar::I64(1)];
    let idx2 = dm.individuals[&DiscreteScalar::I64(2)];
    let idx3 = dm.individuals[&DiscreteScalar::I64(3)];
    let idx4 = dm.individuals[&DiscreteScalar::I64(4)];
    for t in 0..5 {
        assert_eq!(ranks[[t, idx1, idx2]], 0);
        assert_eq!(ranks[[t, idx1, idx3]], 0);
        // Rank counts the strictly closer partners, so the individual behind
        // the tie takes rank 2 and rank 1 goes unused.
        assert_eq!(ranks[[t, idx1, idx4]], 2);
    }
}

#[test]
fn neighbor_rank_matrix_agrees_with_neighbor_rank() {
    let groups = [
        sample_dyad_group_with_keypoints(),
        group_with_an_untracked_individual(),
        group_with_equidistant_partners(),
    ];
    for group in &groups {
        let dm = group_distance_matrix(group, &keypoints("kp"), None).expect("valid");
        let ranks = neighbor_rank_matrix(&dm);
        let ids: Vec<_> = dm.individuals.keys().cloned().collect();
        for actor in &ids {
            for recipient in &ids {
                if actor == recipient {
                    continue;
                }
                let pairwise =
                    neighbor_rank(&dm, actor, recipient, &DiscreteDType::I64, 0, 4).expect("valid");
                let actor_idx = dm.individuals[actor];
                let recipient_idx = dm.individuals[recipient];
                for t in 0..5 {
                    assert_eq!(
                        ranks[[t, actor_idx, recipient_idx]],
                        pairwise[t],
                        "rank matrix disagrees with the pairwise rank at t={t}"
                    );
                }
            }
        }
    }
}

/// Build a two-individual matrix whose diagonal carries a finite distance.
///
/// `group_distance_matrix` always leaves the diagonal NaN, so the NaN skip
/// alone would hide a missing self-exclusion. A hand-built matrix separates
/// the two rules: the self-cell here is 1.0, closer than the 5.0 between the
/// two individuals, so an accessor that forgets to skip the actor ranks it
/// first.
fn matrix_with_a_finite_diagonal() -> DistanceMatrix {
    let mut matrix = ndarray::Array3::<f64>::from_elem((1, 2, 2), 5.0);
    matrix[[0, 0, 0]] = 1.0;
    matrix[[0, 1, 1]] = 1.0;
    let individuals = BTreeMap::from([
        (DiscreteScalar::I64(1), 0usize),
        (DiscreteScalar::I64(2), 1usize),
    ]);
    DistanceMatrix {
        matrix,
        start: 0,
        stop: 0,
        individuals,
    }
}

#[test]
fn nearest_neighbors_skips_the_actor_on_a_finite_diagonal() {
    let dm = matrix_with_a_finite_diagonal();
    let (distances, partners) = nearest_neighbors(&dm, 2);

    // Slot 0 is the other individual at 5.0, never the 1.0 self-cell.
    assert_eq!(partners[[0, 0, 0]], 1);
    assert!((distances[[0, 0, 0]] - 5.0).abs() < 1e-10);
    assert_eq!(partners[[0, 0, 1]], -1);
    assert!(distances[[0, 0, 1]].is_nan());
}

#[test]
fn neighbor_rank_matrix_skips_the_actor_on_a_finite_diagonal() {
    let dm = matrix_with_a_finite_diagonal();
    let ranks = neighbor_rank_matrix(&dm);

    // The self-cell is never ranked, and it never displaces a partner.
    assert_eq!(ranks[[0, 0, 0]], -1);
    assert_eq!(ranks[[0, 0, 1]], 0);
    assert_eq!(ranks[[0, 1, 1]], -1);
    assert_eq!(ranks[[0, 1, 0]], 0);
}

#[test]
fn neighbor_rank_matrix_and_neighbor_rank_diverge_on_a_self_pair() {
    let dm = matrix_with_a_finite_diagonal();
    let ranks = neighbor_rank_matrix(&dm);
    let actor = DiscreteScalar::I64(1);

    // Asked for an actor against itself, `neighbor_rank` answers with the
    // rank of the self-cell, because it looks up that distance instead of
    // excluding the pair. The rank matrix reports -1 for every self-pair.
    let pairwise = neighbor_rank(&dm, &actor, &actor, &DiscreteDType::I64, 0, 0).expect("valid");
    assert_eq!(pairwise[0], 0);
    assert_eq!(ranks[[0, 0, 0]], -1);
}
