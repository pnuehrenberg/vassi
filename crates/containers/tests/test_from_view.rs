mod common;

use std::sync::Arc;

use columnar_store::CollectionView;
use containers::{Dataset, Dyad, Element, Error, Group, HasMetadata, Id, Individual};
use trajectory::{TimestampedView, Timestep};

#[test]
fn group_from_view_individual_two_actors() {
    let (store, schema) = common::multi_actor_store();
    let view = TimestampedView::new(CollectionView::new(store), schema).expect("view");
    let group = Group::<Individual>::from_view(&view).expect("from_view");

    assert_eq!(group.len(), 2);
    // Each actor has 3 rows (timestamps [0.0, 1.0, 2.0]) in the fixture —
    // confirms interpolate + try_quantize actually produced the trajectories
    // instead of silently dropping data.
    let a1 = group.get(&Id::I64(1)).expect("actor 1");
    assert_eq!(a1.num_samples(), 3);
    let a2 = group.get(&Id::I64(2)).expect("actor 2");
    assert_eq!(a2.num_samples(), 3);
}

#[test]
fn group_from_view_errors_missing_identity_key() {
    // Build a store with a Schema that intentionally omits identity_key.
    let schema = Arc::new(
        trajectory::Schema::new()
            .column(
                "timestamp",
                columnar_store::DType::F64,
                columnar_store::ColumnShape::Scalar,
            )
            .expect("schema")
            .column(
                "x",
                columnar_store::DType::F64,
                columnar_store::ColumnShape::Scalar,
            )
            .expect("schema")
            .timestamp_key("timestamp")
            .expect("schema"),
    );
    let store = Arc::new(
        columnar_store::DataStore::new(schema.store_schema().clone())
            .with_column("timestamp", common::f64_column(vec![0.0, 1.0]))
            .expect("col")
            .with_column("x", common::f64_column(vec![1.0, 2.0]))
            .expect("col"),
    );
    let view = TimestampedView::new(CollectionView::new(store), Arc::clone(&schema)).expect("view");
    let err = Group::<Individual>::from_view(&view).unwrap_err();
    assert!(matches!(err, Error::MissingSchemaKey { key: "identity" }));
}

#[test]
fn group_from_view_errors_multiple_groups() {
    // multi_group_store has group_key set with 2 unique group values
    let (store, schema) = common::multi_group_store();
    let view = TimestampedView::new(CollectionView::new(store), schema).expect("view");
    let err = Group::<Individual>::from_view(&view).unwrap_err();
    assert!(matches!(err, Error::MultipleGroups { .. }));
}

#[test]
fn group_from_view_dyad_two_actors() {
    let (store, schema) = common::multi_actor_store();
    let view = TimestampedView::new(CollectionView::new(store), schema).expect("view");
    let group = Group::<Dyad>::from_view(&view).expect("from_view");
    // 2 actors → 2 ordered dyads
    assert_eq!(group.len(), 2);
}

#[test]
fn dataset_from_view_individual_two_groups() {
    let (store, schema) = common::multi_group_store();
    let view = TimestampedView::new(CollectionView::new(store), schema).expect("view");
    let ds = Dataset::<Individual>::from_view(&view).expect("from_view");
    assert_eq!(ds.len(), 2);
    let g1 = ds.get(&Id::I64(1)).expect("group 1");
    assert_eq!(g1.len(), 2);
    let g2 = ds.get(&Id::I64(2)).expect("group 2");
    assert_eq!(g2.len(), 2);
}

#[test]
fn dataset_from_view_errors_missing_group_key() {
    // multi_actor_store has identity_key but no group_key
    let (store, schema) = common::multi_actor_store();
    let view = TimestampedView::new(CollectionView::new(store), schema).expect("view");
    let err = Dataset::<Individual>::from_view(&view).unwrap_err();
    assert!(matches!(err, Error::MissingSchemaKey { key: "group" }));
}

#[test]
fn dataset_from_view_dyad_two_groups() {
    let (store, schema) = common::multi_group_store();
    let view = TimestampedView::new(CollectionView::new(store), schema).expect("view");
    let ds = Dataset::<Dyad>::from_view(&view).expect("from_view");
    assert_eq!(ds.len(), 2);
    // 2 actors per group → 2 ordered dyads per group
    let g1 = ds.get(&Id::I64(1)).expect("group 1");
    assert_eq!(g1.len(), 2);
}

/// The identity check of `interpolate` counts the unique values of the rows that
/// the view selects. A partition shares the `Arc<DataStore>` of its parent and
/// differs by its selector alone, and interpolating a partition of one actor
/// succeeds.
#[test]
fn partition_interpolate_respects_selector() {
    use trajectory::{MaybeIncomplete, MaybeUnsorted, TrajectoryView};

    let (store, schema) = common::multi_actor_store_fractional_step();
    let view = TimestampedView::new(CollectionView::new(store), Arc::clone(&schema)).expect("view");
    let identity_key = schema.identity_key.as_ref().unwrap();
    let partitions = view
        .as_collection()
        .partition_by_sorted(std::slice::from_ref(identity_key))
        .expect("partition");
    assert_eq!(partitions.len(), 2, "fixture has 2 actors");

    let (_, first_partition) = partitions.into_iter().next().unwrap();
    let pview = TimestampedView::<MaybeUnsorted>::new(first_partition, Arc::clone(&schema))
        .expect("partition pview");
    assert_eq!(pview.len(), 3, "partition is 3 rows");
    assert_eq!(
        pview.raw_timestamps().to_vec().expect("scalar column"),
        vec![0.0, 0.5, 1.0]
    );

    let sorted = pview.sort().expect("sort");
    let traj = TrajectoryView::<MaybeIncomplete>::new(sorted);
    // Force interpolation to step 1 — exercises interpolate_impl directly.
    let interpolated = traj
        .interpolate(Some(trajectory::Timestep::Integer(1)))
        .expect("interpolate must succeed for single-actor partition view");
    assert_eq!(interpolated.len(), 2);
}

#[test]
fn group_from_view_individual_fractional_step_preserves_all_samples() {
    // multi_actor_store_fractional_step has both actors at raw `[0.0, 0.5,
    // 1.0]` with no explicit `timestep` in config. Per-actor inference
    // picks `Float(0.5)`, the smallest spacing. The common transform
    // `{offset: 0.0, scale: 2.0}` maps each actor's raw timestamps to
    // effective `[0, 1, 2]`.
    let (store, schema) = common::multi_actor_store_fractional_step();
    let view = TimestampedView::new(CollectionView::new(store), schema).expect("view");
    let group = Group::<Individual>::from_view(&view).expect("from_view");
    assert_eq!(group.len(), 2);
    let a1 = group.get(&Id::I64(1)).expect("actor 1");
    assert_eq!(a1.num_samples(), 3);
    let a2 = group.get(&Id::I64(2)).expect("actor 2");
    assert_eq!(a2.num_samples(), 3);
}

#[test]
fn dataset_from_view_errors_inconsistent_timestep_across_groups() {
    use common::track;
    let view = common::track_view(
        None,
        &[(1, 1, track(0.0, 0.4, 3)), (2, 2, track(0.0, 0.6, 3))],
    );
    let err = Dataset::<Individual>::from_view(&view).unwrap_err();
    assert!(matches!(err, Error::InconsistentTimestep));
}

#[test]
fn group_from_view_individual_no_timestep_in_config() {
    // Schema without an explicit `timestep` — exercises the auto-inference
    // path (whole-number timestamps infer `Timestep::Integer(1)`).
    let (store, schema) = common::multi_actor_store_no_timestep();
    let view = TimestampedView::new(CollectionView::new(store), schema).expect("view");
    let group = Group::<Individual>::from_view(&view).expect("from_view");
    assert_eq!(group.len(), 2);
    assert_eq!(group.get(&Id::I64(1)).expect("actor 1").num_samples(), 3);
    assert_eq!(group.get(&Id::I64(2)).expect("actor 2").num_samples(), 3);
}

#[test]
fn dataset_from_view_accepts_offset_actors_in_same_group() {
    // multi_group_store_offset_skew puts actor 1 at t=[0,1,2] and actor 2 at
    // t=[10,11,12] inside group 1 — same scale, different offsets. Both actors land
    // on a shared integer grid at the group's common timestep, actor 1 at
    // `[0, 1, 2]` and actor 2 at `[10, 11, 12]`.
    // `Dyad::new` can then align them on the fly via `slice_at`.
    let (store, schema) = common::multi_group_store_offset_skew();
    let view = TimestampedView::new(CollectionView::new(store), schema).expect("view");
    let ds = Dataset::<Individual>::from_view(&view).expect("from_view");
    assert_eq!(ds.len(), 2);

    // Group 1 should contain both actors (3 rows each) and preserve their
    // absolute offsets: actor 1 starts at 0, actor 2 at 10.
    let g1 = ds.get(&Id::I64(1)).expect("group 1");
    assert_eq!(g1.len(), 2);
    let a1 = g1.get(&Id::I64(1)).expect("group 1 actor 1");
    assert_eq!(a1.num_samples(), 3);
    assert_eq!(a1.trajectory().start_timestamp(), 0);
    assert_eq!(a1.trajectory().end_timestamp(), 2);
    let a2 = g1.get(&Id::I64(2)).expect("group 1 actor 2");
    assert_eq!(a2.num_samples(), 3);
    assert_eq!(a2.trajectory().start_timestamp(), 10);
    assert_eq!(a2.trajectory().end_timestamp(), 12);
}

#[test]
fn dataset_from_view_dyad_offset_actors_produce_empty_dyad_when_no_overlap() {
    // Same fixture as above, but built as a `Dataset<Dyad>`. Group 1's two
    // actors have raw timestamp ranges `[0, 2]` and `[10, 12]` — no overlap,
    // so `Dyad::new`'s `start = max(0, 10) > stop = min(2, 12)` branch
    // produces an empty dyad rather than panicking.
    let (store, schema) = common::multi_group_store_offset_skew();
    let view = TimestampedView::new(CollectionView::new(store), schema).expect("view");
    let ds = Dataset::<Dyad>::from_view(&view).expect("from_view");
    let g1 = ds.get(&Id::I64(1)).expect("group 1");
    // Two actors → 2 ordered dyad pairs — but because the raw time windows
    // don't overlap, both dyads have zero samples.
    assert_eq!(g1.len(), 2);
    for (_, dyad) in g1.iter() {
        assert_eq!(dyad.num_samples(), 0);
    }
}

#[test]
fn dataset_from_view_dyad_offset_overlap_aligns_correctly() {
    // Covers the positive case: two actors in the same group, offset in raw
    // time but overlapping on a shared integer grid. Actor 1 at `[0, 1, 2, 3,
    // 4]`, actor 2 at `[2, 3, 4, 5, 6]`. Overlap is `[2, 4]` — three samples.
    // `Dyad::new`'s `slice_at` must land exactly on those three rows for
    // both sides of the dyad, confirming on-the-fly alignment works.
    let (store, schema) = common::multi_group_store_offset_overlap();
    let view = TimestampedView::new(CollectionView::new(store), schema).expect("view");
    let ds = Dataset::<Dyad>::from_view(&view).expect("from_view");
    let g1 = ds.get(&Id::I64(1)).expect("group 1");
    assert_eq!(g1.len(), 2);
    for (_, dyad) in g1.iter() {
        // 3-row overlap = 3 aligned samples per side.
        assert_eq!(dyad.num_samples(), 3);
    }
}

/// Whether `error` is about an individual whose first timestamp has no grid position.
fn starts_between_timesteps(error: &Error, with_inferred: bool) -> bool {
    let Error::InIndividual { source, .. } = error else {
        return false;
    };
    matches!(**source, Error::OffsetsNotOnSharedGrid { inferred, .. } if inferred.is_some() == with_inferred)
}

#[test]
fn dataset_from_view_errors_offsets_not_on_shared_grid() {
    // Actor 1 at raw `[0.0, 0.5, 1.0]`, actor 2 at raw `[0.3, 0.8, 1.3]`.
    // Schema has `timestep=Float(0.5)` so both actors are complete.
    // The common transform `{offset:0.0, scale:2.0}` maps actor 1 to
    // `[0, 1, 2]` (integer) and actor 2 to `[0.6, 1.6, 2.6]` (non-integer).
    let (store, schema) = common::multi_actor_store_offsets_not_on_shared_grid();
    let view = TimestampedView::new(CollectionView::new(store), schema).expect("view");
    let err = Group::<Individual>::from_view(&view).unwrap_err();
    assert!(starts_between_timesteps(&err, false), "{err}");
}

/// First and last grid position per `(group, actor)`.
fn loaded_ranges(timestep: Option<Timestep>, tracks: &[(i64, i64, Vec<f64>)]) -> Vec<(i64, i64)> {
    let view = common::track_view(timestep, tracks);
    let dataset = Dataset::<Individual>::from_view(&view).expect("from_view");
    dataset
        .iter()
        .flat_map(|(_, group)| group.iter())
        .map(|(_, individual)| {
            let trajectory = individual.trajectory();
            (trajectory.start_timestamp(), trajectory.end_timestamp())
        })
        .collect()
}

#[test]
fn dataset_from_view_keeps_the_start_of_every_group() {
    use common::track;
    let ranges = loaded_ranges(
        None,
        &[
            (1, 1, track(3.0, 1.0, 10)),
            (1, 2, track(5.0, 1.0, 4)),
            (2, 1, track(20.0, 1.0, 3)),
            (3, 1, track(0.0, 1.0, 3)),
        ],
    );
    assert_eq!(ranges, [(3, 12), (5, 8), (20, 22), (0, 2)]);
}

#[test]
fn dataset_from_view_removes_the_fraction_a_group_shares() {
    use common::track;
    let ranges = loaded_ranges(
        None,
        &[
            (1, 1, track(1.3, 1.0, 3)),
            (1, 2, track(4.3, 1.0, 3)),
            (2, 1, track(0.3, 1.0, 3)),
        ],
    );
    assert_eq!(ranges, [(1, 3), (4, 6), (0, 2)]);
}

#[test]
fn dataset_from_view_counts_an_inferred_timestep() {
    use common::track;
    assert_eq!(loaded_ranges(None, &[(1, 1, track(3.0, 0.5, 4))]), [(6, 9)]);
    assert_eq!(
        loaded_ranges(
            None,
            &[
                (1, 1, track(10_000.0, 1.0 / 30.0, 300)),
                (1, 2, track(10_001.0, 1.0 / 30.0, 300)),
            ]
        ),
        [(300_000, 300_299), (300_030, 300_329)]
    );
}

#[test]
fn dataset_from_view_counts_a_repeating_timestep_far_from_zero() {
    use common::track;
    let timestep = 1.0 / 29.97;
    let ranges = loaded_ranges(
        Some(Timestep::Float(timestep)),
        &[
            (1, 1, track(300_000.0, timestep, 3_000)),
            (1, 2, track(300_100.0, timestep, 3_000)),
        ],
    );
    assert_eq!(ranges, [(8_991_000, 8_993_999), (8_993_997, 8_996_996)]);
}

#[test]
fn dataset_from_view_counts_a_declared_timestep() {
    use common::track;
    let halves = loaded_ranges(
        Some(Timestep::Float(0.5)),
        &[(1, 1, track(3.0, 0.5, 4)), (1, 2, vec![4.5])],
    );
    assert_eq!(halves, [(6, 9), (9, 9)]);
    let twos = loaded_ranges(
        Some(Timestep::Integer(2)),
        &[(1, 1, track(6.0, 2.0, 4)), (1, 2, vec![10.0])],
    );
    assert_eq!(twos, [(3, 6), (5, 5)]);
}

#[test]
fn dataset_from_view_fills_gaps_at_a_declared_timestep() {
    let view = common::track_view(Some(Timestep::Integer(2)), &[(1, 1, vec![6.0, 8.0, 14.0])]);
    let dataset = Dataset::<Individual>::from_view(&view).expect("from_view");
    let individual = dataset.get(&Id::I64(1)).and_then(|g| g.get(&Id::I64(1)));
    let trajectory = individual.expect("individual").trajectory();
    assert_eq!(trajectory.timestamps().to_vec(), [3.0, 4.0, 5.0, 6.0, 7.0]);
}

/// The timestep is twice the spacing in one case. The other has a single extra row.
#[test]
fn a_row_that_the_declared_timestep_leaves_out_names_the_individual() {
    for (times, unused) in [
        (vec![0.0, 0.04, 0.08, 0.12, 0.16], 0.04),
        (vec![0.0, 0.079, 0.08, 0.16], 0.079),
    ] {
        let view = common::track_view(
            Some(Timestep::Float(0.08)),
            &[(1, 1, vec![0.0, 0.08, 0.16]), (1, 2, times)],
        );
        let names_the_row = |error: &Error| {
            matches!(
                error,
                Error::DeclaredTimestepLeavesOutRow { individual, timestep: 0.08, timestamp }
                    if individual == "2" && *timestamp == unused
            )
        };
        let error = Group::<Individual>::from_view(&view).unwrap_err();
        assert!(names_the_row(&error), "{error}");
        let error = Dataset::<Dyad>::from_view(&view).unwrap_err();
        assert!(
            matches!(&error, Error::InGroup { group, source } if group == "1" && names_the_row(source)),
            "{error}"
        );
    }
}

#[test]
fn group_from_view_refuses_late_actors_without_a_shared_grid() {
    use common::track;
    let view = common::track_view(
        None,
        &[(1, 1, track(3.0, 1.0, 3)), (1, 2, track(4.3, 1.0, 3))],
    );
    let err = Group::<Individual>::from_view(&view).unwrap_err();
    assert!(starts_between_timesteps(&err, true), "{err}");
}

const RATES: [f64; 5] = [2.5, 12.5, 25.0, 30.0, 29.97];
const STARTS: [f64; 3] = [0.0, 300_000.0, 1.7e9];

/// Whole numbers from `first` to `last`, `step` apart.
fn every(step: usize, first: u32, last: u32) -> Vec<f64> {
    (first..=last).step_by(step).map(f64::from).collect()
}

/// Every timestamp of `tracks` has to be a row of its loaded individual, with
/// the recorded value.
fn assert_keeps_recorded_rows(tracks: &[(i64, i64, Vec<f64>)], context: &str) {
    let dataset =
        Dataset::<Individual>::from_view(&common::track_view(None, tracks)).expect(context);
    for (group, actor, timestamps) in tracks {
        let individual = dataset
            .get(&Id::I64(*group))
            .and_then(|group| group.get(&Id::I64(*actor)))
            .expect(context);
        let trajectory = individual.trajectory();
        let raw = trajectory.raw_timestamps().to_vec().expect("timestamps");
        let key = columnar_store::TypedKey::<columnar_store::F64>::new("x");
        let values = trajectory.column(&key).expect("x").to_vec().expect("x");
        let spacing = (raw[raw.len() - 1] - raw[0]) / (raw.len() - 1).max(1) as f64;
        for t in timestamps {
            let row = raw.partition_point(|filled| *filled < t - 0.4 * spacing);
            assert!((raw[row] - t).abs() <= 1e-3 * spacing, "{context}: {t}");
            assert!((values[row] - t).abs() <= 1e-3 * spacing, "{context}: {t}");
        }
    }
}

/// One track per entry of `offsets`, as actors of one group.
fn actors(offsets: &[Vec<f64>], rate: f64, start: f64) -> Vec<(i64, i64, Vec<f64>)> {
    (0..)
        .zip(offsets)
        .map(|(actor, offsets)| {
            let track = common::sampled(rate, start, offsets.iter().copied());
            (0, actor, track)
        })
        .collect()
}

/// The actors of one group as groups of one actor.
fn as_groups(actors: &[(i64, i64, Vec<f64>)]) -> Vec<(i64, i64, Vec<f64>)> {
    actors
        .iter()
        .map(|(_, actor, track)| (*actor, 0, track.clone()))
        .collect()
}

/// Load `offsets` at every rate and start as actors of one group and as groups
/// of one actor. Compare the first and last position of each, counted from the start.
fn assert_loads(offsets: &[Vec<f64>], expected: &[(i64, i64)]) {
    for rate in RATES {
        for start in STARTS {
            let context = format!("{rate} per second from {start}");
            let first = (start * rate).round() as i64;
            let one_group = actors(offsets, rate, start);
            let expected: Vec<_> = expected
                .iter()
                .map(|(a, b)| (first + a, first + b))
                .collect();
            for tracks in [as_groups(&one_group), one_group] {
                assert_eq!(loaded_ranges(None, &tracks), expected, "{context}");
                assert_keeps_recorded_rows(&tracks, &context);
            }
        }
    }
}

/// [`assert_loads`] with the tracks in both orders.
fn assert_loads_both_ways(offsets: [Vec<f64>; 2], expected: [(i64, i64); 2]) {
    let [a, b] = offsets;
    let [first, second] = expected;
    assert_loads(&[a.clone(), b.clone()], &[first, second]);
    assert_loads(&[b, a], &[second, first]);
}

fn group_error(offsets: &[Vec<f64>], rate: f64, start: f64) -> Error {
    let tracks = actors(offsets, rate, start);
    Group::<Individual>::from_view(&common::track_view(None, &tracks)).unwrap_err()
}

#[test]
fn a_track_with_gaps_takes_the_timestep_of_a_full_track() {
    let full = every(1, 0, 899);
    assert_loads_both_ways([full.clone(), every(2, 0, 898)], [(0, 899), (0, 898)]);
    assert_loads_both_ways([full.clone(), every(5, 0, 895)], [(0, 899), (0, 895)]);
    // At 12.5 per second, 25 steps are 2 s and 24 steps are 1.92 s.
    for gap in [2, 3, 5, 24, 25] {
        assert_loads_both_ways(
            [full.clone(), vec![0.0, f64::from(gap)]],
            [(0, 899), (0, i64::from(gap))],
        );
    }
}

#[test]
fn a_late_track_takes_the_timestep_of_a_full_track() {
    let full = every(1, 0, 899);
    assert_loads_both_ways([full.clone(), every(1, 450, 899)], [(0, 899), (450, 899)]);
    assert_loads_both_ways([full.clone(), vec![100.0, 101.0]], [(0, 899), (100, 101)]);
    // No timestep can be inferred from these rows alone at 1.7e9.
    assert_loads_both_ways([full, vec![100.0, 103.0, 800.0]], [(0, 899), (100, 800)]);
}

#[test]
fn a_single_row_takes_the_timestep_of_the_other_tracks() {
    assert_loads_both_ways([every(1, 0, 899), vec![100.0]], [(0, 899), (100, 100)]);
}

#[test]
fn whole_seconds_take_a_fractional_timestep() {
    use common::track;
    let fractional = track(0.0, 0.75, 9);
    let whole = vec![0.0, 3.0];
    for second_group in [0, 1] {
        assert_eq!(
            loaded_ranges(
                None,
                &[(0, 0, fractional.clone()), (second_group, 1, whole.clone())]
            ),
            [(0, 8), (0, 4)]
        );
        assert_eq!(
            loaded_ranges(
                None,
                &[(0, 0, whole.clone()), (second_group, 1, fractional.clone())]
            ),
            [(0, 4), (0, 8)]
        );
    }
}

#[test]
fn one_group_sets_the_timestep_of_another() {
    use common::track;
    let [a, b, c] = [track(0.0, 0.4, 6), track(0.0, 0.6, 4), track(0.0, 0.2, 3)];
    assert_eq!(
        loaded_ranges(
            None,
            &[(0, 0, a.clone()), (0, 1, b.clone()), (1, 0, c.clone())]
        ),
        [(0, 10), (0, 9), (0, 2)]
    );
    assert_eq!(
        loaded_ranges(None, &[(0, 0, c), (1, 0, b), (1, 1, a)]),
        [(0, 2), (0, 9), (0, 10)]
    );
}

#[test]
fn the_smaller_timestep_decides_between_equal_durations() {
    // Whole numbers infer 1, the others 2. Each grid holds the rows of both.
    let whole = vec![0.0, 2.0, 4.0];
    let halves = vec![0.5, 2.5, 4.5];
    for tracks in [[whole.clone(), halves.clone()], [halves, whole]] {
        let [a, b] = tracks;
        assert_eq!(
            loaded_ranges(None, &[(0, 0, a), (1, 0, b)]),
            [(0, 4), (0, 4)]
        );
    }
}

#[test]
fn whole_numbers_keep_their_tolerance_next_to_each_other() {
    let exact = common::track(0.0, 1.0, 6);
    // Within 1e-6 of whole numbers, and further than that from each other.
    let rounded = vec![8e-7, 1.0 - 5e-7, 2.0];
    assert_eq!(
        loaded_ranges(None, &[(0, 0, exact), (0, 1, rounded)]),
        [(0, 5), (0, 2)]
    );
}

#[test]
fn rows_out_of_order_are_sorted() {
    let view = common::track_view(None, &[(0, 0, vec![0.0, 2.0, 1.0])]);
    let group = Group::<Individual>::from_view(&view).expect("from_view");
    let trajectory = group.get(&Id::I64(0)).expect("actor").trajectory();
    let key = columnar_store::TypedKey::<columnar_store::F64>::new("x");
    assert_eq!(trajectory.timestamps().to_vec(), [0.0, 1.0, 2.0]);
    assert_eq!(
        trajectory.column(&key).expect("x").to_vec().expect("x"),
        [0.0, 1.0, 2.0]
    );
}

#[test]
fn rows_between_the_grid_positions_of_a_group_are_refused() {
    let full = every(1, 0, 899);
    let shifted: Vec<f64> = full.iter().map(|offset| offset + 0.5).collect();
    let refused = [
        [full.clone(), vec![100.5]],
        [full, shifted],
        [every(2, 0, 898), every(2, 1, 899)],
    ];
    for rate in RATES {
        for start in STARTS {
            for offsets in &refused {
                let err = group_error(offsets, rate, start);
                assert!(
                    starts_between_timesteps(&err, true),
                    "{rate} per second from {start}: {err}"
                );
            }
            let err = group_error(&[every(2, 0, 898), every(3, 0, 897)], rate, start);
            assert!(
                matches!(err, Error::InconsistentTimestep),
                "{rate} per second from {start}: {err}"
            );
        }
    }
}

#[test]
fn a_whole_multiple_of_another_timestep_loads_at_the_smaller_one() {
    use common::track;
    for coarse in [1.0, 1.5] {
        let steps = (coarse / 0.5) as i64;
        let expected = [(0, 4 * steps), (0, 2)];
        let tracks = |second_group| {
            [
                (0, 0, track(0.0, coarse, 5)),
                (second_group, 1, track(0.0, 0.5, 3)),
            ]
        };
        assert_eq!(loaded_ranges(None, &tracks(0)), expected);
        assert_eq!(loaded_ranges(None, &tracks(1)), expected);
        assert_keeps_recorded_rows(&tracks(0), "one group");
        assert_keeps_recorded_rows(&tracks(1), "two groups");
    }
}

#[test]
fn a_timestep_that_would_drop_rows_is_refused() {
    use common::track;
    let view = common::track_view(
        None,
        &[(0, 0, track(0.0, 0.4, 6)), (0, 1, track(0.0, 0.6, 4))],
    );
    let err = Group::<Individual>::from_view(&view).unwrap_err();
    assert!(matches!(err, Error::InconsistentTimestep));
}

#[test]
fn a_recorded_row_off_the_common_grid_is_refused() {
    use common::track;
    // The middle row lies within the tolerance of a timestep of 100, and half a
    // step of 1e-4 away from the grid.
    let coarse = vec![0.0, 100.000_05, 200.0];
    for second_group in [0, 1] {
        let view = common::track_view(
            None,
            &[
                (0, 0, coarse.clone()),
                (second_group, 1, track(0.0, 1e-4, 100)),
            ],
        );
        let err = Dataset::<Individual>::from_view(&view).unwrap_err();
        assert!(matches!(err, Error::InconsistentTimestep), "{err}");
    }
}

#[test]
fn a_tiny_common_timestep_is_refused_before_filling() {
    let view = common::track_view(
        None,
        &[
            (0, 0, vec![0.5, 0.500_001, 0.500_002]),
            (0, 1, vec![0.5, 100.5, 200.5]),
        ],
    );
    let Error::InIndividual { individual, source } =
        Group::<Individual>::from_view(&view).unwrap_err()
    else {
        panic!("the error names no individual");
    };
    assert_eq!(individual, "1");
    assert!(
        matches!(
            *source,
            Error::Trajectory(trajectory::Error::InferredTimestepTooSmall { .. })
        ),
        "{source}"
    );
}

#[test]
fn single_rows_alone_need_a_declared_timestep() {
    let tracks = [(0, 0, vec![0.0]), (1, 0, vec![0.5]), (1, 1, vec![1.0])];
    let err = Dataset::<Individual>::from_view(&common::track_view(None, &tracks)).unwrap_err();
    assert!(matches!(err, Error::SingleRowsWithoutTimestep), "{err}");
    assert_eq!(
        loaded_ranges(Some(Timestep::Float(0.5)), &tracks),
        [(0, 0), (1, 1), (2, 2)]
    );
}

#[test]
fn a_group_of_single_rows_takes_the_timestep_of_another_group() {
    let tracks = [
        (0, 0, common::track(0.0, 0.5, 3)),
        (1, 0, vec![0.0]),
        (1, 1, vec![1.0]),
    ];
    assert_eq!(loaded_ranges(None, &tracks), [(0, 2), (0, 0), (2, 2)]);
}

#[test]
fn a_view_without_rows_is_refused() {
    for timestep in [None, Some(Timestep::Integer(1))] {
        let view = common::track_view(timestep, &[]);
        let dataset = Dataset::<Individual>::from_view(&view).unwrap_err();
        let empty = "the view has no rows; at least one is needed";
        assert_eq!(dataset.to_string(), empty);
        let group = Group::<Individual>::from_view(&view).unwrap_err();
        assert_eq!(group.to_string(), empty);
    }
}

#[test]
fn a_complete_track_shares_the_rows_of_the_view() {
    for rate in [1.0, 25.0, 29.97] {
        let full = common::sampled(rate, 300_000.0, every(1, 0, 899));
        let late = common::sampled(rate, 300_000.0, every(1, 450, 899));
        let view = common::track_view(None, &[(0, 0, full), (0, 1, late)]);
        let group = Group::<Individual>::from_view(&view).expect("from_view");
        for (_, individual) in group.iter() {
            assert!(
                Arc::ptr_eq(
                    individual.trajectory().as_collection().store(),
                    view.as_collection().store()
                ),
                "{rate} per second"
            );
        }
    }
}
