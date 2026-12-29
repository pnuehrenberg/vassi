mod common;

use std::collections::BTreeMap;

use columnar_store::{DiscreteDType, DiscreteScalar};
use containers::{Annotated, Dataset, Group, HasAnnotations, HasMetadata, Individual, Proportion};
use rand::SeedableRng;
use rand::rngs::StdRng;
use tabular_intervals::{Integer, IntervalTable};

/// 2 groups (g100: actors 1,2,3; g200: actors 4,5), all 0..9 trajectories,
/// empty observations (all background).
fn sample_annotated_dataset() -> Dataset<Individual<Annotated>, Annotated> {
    let ds = common::individual_dataset(&[(100, &[1, 2, 3]), (200, &[4, 5])]);
    let config = common::sample_category_config();
    let obs = common::make_empty_observations_with_actor_group(config.dtype());
    ds.with_annotations(&obs, config).expect("annotation ok")
}

#[test]
fn annotated_dataset_send_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Dataset<Individual<Annotated>, Annotated>>();
}

#[test]
fn annotated_group_send_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Group<Individual<Annotated>, Annotated>>();
}

#[test]
fn a_dataset_without_intervals_has_background_labels() {
    let ad = sample_annotated_dataset();
    // 5 actors, each 10 frames = 50 total
    assert_eq!(ad.num_samples(), 50);
    assert_eq!(ad.actors().len(), 5);

    let config = common::sample_category_config();
    let bg_code = config.encode("background").expect("valid label");
    let y = ad.y();
    assert_eq!(y.len(), 50);
    for i in 0..y.len() {
        assert_eq!(
            y.code(i).expect("valid code"),
            bg_code,
            "frame {i} should be background"
        );
    }
}

#[test]
fn split_preserves_annotations() {
    let ad = sample_annotated_dataset();
    let mut rng = StdRng::seed_from_u64(42);
    let (a, b) = ad
        .split(&Proportion::Count(2), None, &mut rng)
        .expect("split ok");

    // Disjoint actors
    let a_actors = a.actors();
    let b_actors = b.actors();
    assert!(a_actors.is_disjoint(&b_actors));

    // y.len matches num_samples
    assert_eq!(a.y().len(), a.num_samples());
    assert_eq!(b.y().len(), b.num_samples());

    // Total preserved
    assert_eq!(a.num_samples() + b.num_samples(), ad.num_samples());
}

#[test]
fn k_fold_preserves_annotations() {
    let ad = sample_annotated_dataset();
    let mut rng = StdRng::seed_from_u64(42);
    let folds = ad.k_fold(3, None, &mut rng).expect("k_fold ok");
    assert_eq!(folds.len(), 3);

    for (train, test) in &folds {
        // Train/test actors disjoint
        let train_actors = train.actors();
        let test_actors = test.actors();
        assert!(train_actors.is_disjoint(&test_actors));

        // y.len matches num_samples
        assert_eq!(train.y().len(), train.num_samples());
        assert_eq!(test.y().len(), test.num_samples());
    }
}

#[test]
fn split_deterministic() {
    let ad = sample_annotated_dataset();

    let mut rng1 = StdRng::seed_from_u64(99);
    let mut rng2 = StdRng::seed_from_u64(99);

    let (a1, b1) = ad
        .split(&Proportion::Count(2), None, &mut rng1)
        .expect("split ok");
    let (a2, b2) = ad
        .split(&Proportion::Count(2), None, &mut rng2)
        .expect("split ok");

    assert_eq!(a1.actors(), a2.actors());
    assert_eq!(b1.actors(), b2.actors());
}

#[test]
fn zero_copy_y_across_hierarchy() {
    let ad = sample_annotated_dataset();
    let dataset_y = ad.y();

    // Concatenated group y should equal dataset y
    let mut offset = 0;
    for (_, group) in ad.iter() {
        let group_y = group.y();

        // Concatenated element y should equal group y
        let mut group_offset = 0;
        for (_, elem) in group.iter() {
            let elem_y = elem.y();
            for i in 0..elem_y.len() {
                assert_eq!(
                    group_y.code(group_offset + i).expect("valid code"),
                    elem_y.code(i).expect("valid code"),
                    "group/element mismatch at group_offset={}, elem_offset={}",
                    group_offset + i,
                    i
                );
                assert_eq!(
                    dataset_y
                        .code(offset + group_offset + i)
                        .expect("valid code"),
                    elem_y.code(i).expect("valid code"),
                    "dataset/element mismatch at dataset_offset={}",
                    offset + group_offset + i
                );
            }
            group_offset += elem_y.len();
        }
        assert_eq!(group_offset, group_y.len());
        offset += group_y.len();
    }
    assert_eq!(offset, dataset_y.len());
}

#[test]
fn with_annotations_on_dataset() {
    let mut trajectories = BTreeMap::new();

    let mut g1 = BTreeMap::new();
    g1.insert(DiscreteScalar::I64(1), common::make_trajectory(0, 9));
    g1.insert(DiscreteScalar::I64(2), common::make_trajectory(0, 9));
    trajectories.insert(DiscreteScalar::I64(100), g1);

    let ds = Dataset::<Individual>::from_trajectories(
        trajectories,
        DiscreteDType::I64,
        DiscreteDType::I64,
    )
    .expect("valid dataset");
    let config = common::sample_category_config();

    // Actor 1 in group 100 gets approach at [2,5]
    let cat_col = common::categorical_column_from_labels(config.dtype(), &["approach"]);
    let obs = IntervalTable::<Integer>::new(vec![2], vec![5])
        .expect("valid intervals")
        .with_column("category", cat_col)
        .expect("valid column")
        .with_column("actor", common::i64_column(vec![1]))
        .expect("valid column")
        .with_column("group", common::i64_column(vec![100]))
        .expect("valid column");

    let ad = ds
        .with_annotations(&obs, config.clone())
        .expect("annotation ok");

    let g100 = ad.get(&DiscreteScalar::I64(100)).expect("group 100 exists");
    let actor1 = g100.get(&DiscreteScalar::I64(1)).expect("actor 1 exists");
    let y1 = actor1.y();

    let approach_code = config.encode("approach").expect("valid label");
    let bg_code = config.encode("background").expect("valid label");

    // Frames 0,1 => background
    assert_eq!(y1.code(0).expect("valid"), bg_code);
    assert_eq!(y1.code(1).expect("valid"), bg_code);

    // Frames 2..=5 => approach
    for i in 2..=5 {
        assert_eq!(
            y1.code(i).expect("valid"),
            approach_code,
            "frame {i} should be approach"
        );
    }

    // Frames 6..=9 => background
    for i in 6..10 {
        assert_eq!(
            y1.code(i).expect("valid"),
            bg_code,
            "frame {i} should be background"
        );
    }

    // Actor 2 should be all background (no observations for it)
    let actor2 = g100.get(&DiscreteScalar::I64(2)).expect("actor 2 exists");
    let y2 = actor2.y();
    for i in 0..y2.len() {
        assert_eq!(
            y2.code(i).expect("valid"),
            bg_code,
            "actor 2 frame {i} should be background"
        );
    }
}

#[test]
fn annotated_group_with_categorical_ids() {
    use std::collections::BTreeSet;
    use std::sync::Arc;

    use columnar_store::{CategoricalDtype, ColumnBuffer};
    use containers::{Group, SelectionMode};
    use ndarray::IxDyn;

    let config = common::sample_category_config();

    // Build actor dtype: labels "alice", "bob" → codes 0, 1
    let actor_dtype =
        Arc::new(CategoricalDtype::new(vec!["alice".into(), "bob".into()]).expect("valid"));
    let alice = DiscreteScalar::Categorical(actor_dtype.encode("alice").unwrap());
    let bob = DiscreteScalar::Categorical(actor_dtype.encode("bob").unwrap());

    // Build group with Categorical keys via from_trajectories
    let mut trajs = BTreeMap::new();
    trajs.insert(alice.clone(), common::make_trajectory(0, 9));
    trajs.insert(bob.clone(), common::make_trajectory(0, 4));
    let group = Group::<Individual>::from_trajectories(
        trajs,
        DiscreteDType::Categorical(Arc::clone(&actor_dtype)),
    )
    .expect("valid group");

    // Build observation table with categorical "actor" column
    let actor_col = ColumnBuffer::from_vec(Vec::<u8>::new())
        .into_categorical_column(IxDyn(&[0]), Arc::clone(&actor_dtype))
        .expect("valid");
    let obs = IntervalTable::<Integer>::new(vec![], vec![])
        .expect("valid")
        .with_column(
            "category",
            common::categorical_column_from_labels(config.dtype(), &[]),
        )
        .expect("valid")
        .with_column("actor", actor_col)
        .expect("valid");

    // Annotate — exercises the Categorical branch in validate_partition_key_types,
    // Column::from_discrete_scalars with DiscreteDType::Categorical, and
    // partition_by_sorted returning DiscreteScalar::Categorical keys.
    let ag = group
        .with_annotations(&obs, config.clone())
        .expect("annotation ok");
    assert_eq!(ag.len(), 2);
    assert_eq!(ag.num_samples(), 15);

    // with_selection also works with Categorical keys
    let mut keep = BTreeSet::new();
    keep.insert(alice.clone());
    let selected = ag
        .with_selection(&keep, SelectionMode::Select)
        .expect("selection ok");
    assert_eq!(selected.len(), 1);
    assert_eq!(selected.num_samples(), 10);
}

#[test]
fn annotated_group_column_type_mismatch_errors() {
    use std::sync::Arc;

    use columnar_store::{CategoricalDtype, ColumnBuffer};
    use containers::{Error, Group};
    use ndarray::IxDyn;

    let config = common::sample_category_config();

    // Group with I64 keys
    let mut trajs = BTreeMap::new();
    trajs.insert(DiscreteScalar::I64(1), common::make_trajectory(0, 9));
    trajs.insert(DiscreteScalar::I64(2), common::make_trajectory(0, 4));
    let group =
        Group::<Individual>::from_trajectories(trajs, DiscreteDType::I64).expect("valid group");

    // Observation table with Categorical "actor" column (mismatched)
    let actor_dtype = Arc::new(CategoricalDtype::new(vec!["1".into(), "2".into()]).expect("valid"));
    let actor_col = ColumnBuffer::from_vec(Vec::<u8>::new())
        .into_categorical_column(IxDyn(&[0]), Arc::clone(&actor_dtype))
        .expect("valid");
    let obs = IntervalTable::<Integer>::new(vec![], vec![])
        .expect("valid")
        .with_column(
            "category",
            common::categorical_column_from_labels(config.dtype(), &[]),
        )
        .expect("valid")
        .with_column("actor", actor_col)
        .expect("valid");

    // Should fail with ColumnTypeMismatch — I64 keys but Categorical column
    let result = group.with_annotations(&obs, config);
    assert!(result.is_err());
    let err = result.unwrap_err();
    assert!(
        matches!(err, Error::ColumnTypeMismatch { .. }),
        "expected ColumnTypeMismatch, got {err}"
    );
}

mod observations_tests {
    use std::sync::Arc;

    use columnar_store::CategoricalDtype;
    use containers::Observations;
    use tabular_intervals::{Integer, IntervalTable};

    use crate::common;

    fn sample_cat_dtype() -> Arc<CategoricalDtype> {
        Arc::new(
            CategoricalDtype::new(vec!["approach".into(), "background".into(), "groom".into()])
                .expect("valid dtype"),
        )
    }

    fn sample_observations() -> Observations {
        let dtype = sample_cat_dtype();
        let table = IntervalTable::<Integer>::new(vec![0, 5, 8], vec![4, 7, 9])
            .expect("valid intervals")
            .with_column(
                "category",
                common::categorical_column_from_labels(
                    &dtype,
                    &["approach", "background", "groom"],
                ),
            )
            .expect("valid column");
        Observations::new(table, &["category"]).expect("valid observations")
    }

    #[test]
    fn new_valid() {
        let obs = sample_observations();
        assert_eq!(obs.len(), 3);
    }

    #[test]
    fn new_missing_column_errors() {
        let table = IntervalTable::<Integer>::new(vec![0], vec![4]).expect("valid intervals");
        let result = Observations::new(table, &["category"]);
        assert!(result.is_err());
    }

    #[test]
    fn len() {
        let obs = sample_observations();
        assert_eq!(obs.len(), 3);
    }

    #[test]
    fn table_access() {
        let obs = sample_observations();
        let starts = obs.table().start();
        assert_eq!(starts, vec![0, 5, 8]);
    }

    #[test]
    fn total_duration() {
        let obs = sample_observations();
        // (4-0+1) + (7-5+1) + (9-8+1) = 5 + 3 + 2 = 10
        assert_eq!(obs.total_duration(), 10);
    }

    #[test]
    fn empty_observations() {
        let dtype = sample_cat_dtype();
        let table = IntervalTable::<Integer>::new(vec![], vec![])
            .expect("valid intervals")
            .with_column(
                "category",
                common::categorical_column_from_labels(&dtype, &[]),
            )
            .expect("valid column");
        let obs = Observations::new(table, &["category"]).expect("valid observations");
        assert_eq!(obs.len(), 0);
        assert!(obs.is_empty());
        assert_eq!(obs.total_duration(), 0);
    }

    #[test]
    fn from_codes_basic() {
        let dtype = sample_cat_dtype();
        // approach=0, background=1, groom=2 (sorted order)
        // Codes: [0, 0, 0, 1, 1, 2, 2, 2, 2, 1]
        let codes: Vec<u8> = vec![0, 0, 0, 1, 1, 2, 2, 2, 2, 1];
        let obs = common::observations_from_codes(&codes, dtype, None).expect("valid");
        // 4 intervals: [0,2]=approach, [3,4]=background, [5,8]=groom, [9,9]=background
        assert_eq!(obs.len(), 4);
        assert_eq!(obs.total_duration(), 10);
        let starts = obs.table().start();
        let stops = obs.table().stop();
        assert_eq!(starts, vec![0, 3, 5, 9]);
        assert_eq!(stops, vec![2, 4, 8, 9]);
    }

    #[test]
    fn from_codes_single_run() {
        let dtype = sample_cat_dtype();
        let codes: Vec<u8> = vec![1, 1, 1, 1, 1];
        let obs = common::observations_from_codes(&codes, dtype, None).expect("valid");
        assert_eq!(obs.len(), 1);
        assert_eq!(obs.total_duration(), 5);
    }

    #[test]
    fn from_codes_empty() {
        let dtype = sample_cat_dtype();
        let obs = common::observations_from_codes(&[], dtype, None).expect("valid");
        assert!(obs.is_empty());
        assert_eq!(obs.total_duration(), 0);
    }

    #[test]
    fn from_codes_with_timestamps() {
        let dtype = sample_cat_dtype();
        let codes: Vec<u8> = vec![0, 0, 1, 1, 1];
        let timestamps: Vec<i64> = vec![10, 11, 12, 13, 14];
        let obs = common::observations_from_codes(&codes, dtype, Some(&timestamps)).expect("valid");
        assert_eq!(obs.len(), 2);
        let starts = obs.table().start();
        let stops = obs.table().stop();
        assert_eq!(starts, vec![10, 12]);
        assert_eq!(stops, vec![11, 14]);
    }

    #[test]
    fn from_codes_invalid_code_errors() {
        let dtype = sample_cat_dtype(); // 3 categories: codes 0,1,2
        let codes: Vec<u8> = vec![0, 1, 5]; // 5 is invalid
        let result = common::observations_from_codes(&codes, dtype, None);
        assert!(result.is_err());
    }

    #[test]
    fn from_codes_timestamp_length_mismatch_errors() {
        let dtype = sample_cat_dtype();
        let codes: Vec<u8> = vec![0, 1, 2];
        let timestamps: Vec<i64> = vec![10, 11]; // wrong length
        let result = common::observations_from_codes(&codes, dtype, Some(&timestamps));
        assert!(result.is_err());
    }
}

mod annotated_element_tests {
    use std::sync::Arc;

    use columnar_store::CategoricalDtype;
    use containers::{
        Annotated, Describable, Dyad, Element, HasAnnotations, HasMetadata, Id, Individual,
    };
    use tabular_intervals::{Integer, IntervalTable};

    use crate::common;

    fn sample_raw_observations() -> IntervalTable<Integer> {
        let config = common::sample_category_config();
        IntervalTable::<Integer>::new(vec![2, 7], vec![4, 8])
            .expect("valid intervals")
            .with_column(
                "category",
                common::categorical_column_from_labels(config.dtype(), &["approach", "groom"]),
            )
            .expect("valid column")
    }

    #[test]
    fn annotated_individual_via_with_annotations() {
        let traj = common::make_trajectory(0, 9);
        let ind = Individual::new(traj);
        let cfg = common::sample_category_config();
        let obs = sample_raw_observations();
        let annotated = ind.with_annotations(&obs, cfg).expect("annotation ok");
        assert_eq!(annotated.num_samples(), 10);
    }

    #[test]
    fn annotated_individual_observations_densified() {
        let traj = common::make_trajectory(0, 9);
        let ind = Individual::new(traj);
        let cfg = common::sample_category_config();
        let obs = sample_raw_observations();
        let annotated = ind.with_annotations(&obs, cfg).expect("annotation ok");
        assert_eq!(annotated.annotations().total_duration(), 10);
    }

    #[test]
    fn annotated_individual_y_correct_length() {
        let traj = common::make_trajectory(0, 9);
        let ind = Individual::new(traj);
        let cfg = common::sample_category_config();
        let obs = sample_raw_observations();
        let annotated = ind.with_annotations(&obs, cfg).expect("annotation ok");
        assert_eq!(annotated.y().len(), 10);
    }

    /// The category name of sample `index`, which has to be labeled.
    fn label_of(container: &impl HasAnnotations, index: usize) -> &str {
        let code = container.y().code(index).expect("a labeled sample");
        container
            .category_config()
            .decode(code)
            .expect("a category")
    }

    #[test]
    fn annotated_individual_y_correct_values() {
        let traj = common::make_trajectory(0, 9);
        let ind = Individual::new(traj);
        let cfg = common::sample_category_config();
        let obs = sample_raw_observations();
        let annotated = ind.with_annotations(&obs, cfg).expect("annotation ok");

        // frames 0,1 => background
        assert_eq!(label_of(&annotated, 0), "background");
        assert_eq!(label_of(&annotated, 1), "background");
        // frames 2,3,4 => approach
        assert_eq!(label_of(&annotated, 2), "approach");
        assert_eq!(label_of(&annotated, 3), "approach");
        assert_eq!(label_of(&annotated, 4), "approach");
        // frames 5,6 => background
        assert_eq!(label_of(&annotated, 5), "background");
        assert_eq!(label_of(&annotated, 6), "background");
        // frames 7,8 => groom
        assert_eq!(label_of(&annotated, 7), "groom");
        assert_eq!(label_of(&annotated, 8), "groom");
        // frame 9 => background
        assert_eq!(label_of(&annotated, 9), "background");
    }

    #[test]
    fn annotated_individual_y_zero_copy() {
        let traj = common::make_trajectory(0, 9);
        let ind = Individual::new(traj);
        let cfg = common::sample_category_config();
        let obs = sample_raw_observations();
        let annotated = ind.with_annotations(&obs, cfg).expect("annotation ok");

        let y1 = annotated.y();
        let y2 = annotated.y();
        assert_eq!(y1.len(), y2.len());
    }

    #[test]
    fn annotated_individual_implements_element() {
        let traj = common::make_trajectory(0, 9);
        let ind = Individual::new(traj);
        let cfg = common::sample_category_config();
        let obs = sample_raw_observations();
        let annotated = ind.with_annotations(&obs, cfg).expect("annotation ok");

        assert_eq!(annotated.trajectory().len(), 10);
        let id = Id::I64(42);
        assert_eq!(
            <Individual<Annotated> as Element>::actor_id(&id),
            &Id::I64(42)
        );
    }

    #[test]
    fn annotated_individual_mismatched_dtype_errors() {
        let traj = common::make_trajectory(0, 9);
        let ind = Individual::new(traj);
        let cfg = common::sample_category_config();

        // Build observations with a different CategoricalDtype
        let wrong_dtype =
            Arc::new(CategoricalDtype::new(vec!["x".into(), "y".into()]).expect("valid dtype"));
        let bad_obs = IntervalTable::<Integer>::new(vec![2], vec![4])
            .expect("valid intervals")
            .with_column(
                "category",
                common::categorical_column_from_labels(&wrong_dtype, &["x"]),
            )
            .expect("valid column");

        let result = ind.with_annotations(&bad_obs, cfg);
        assert!(result.is_err());
    }

    #[test]
    fn annotated_individual_override() {
        let traj = common::make_trajectory(0, 9);
        let ind = Individual::new(traj);
        let cfg = common::sample_category_config();

        // First annotation: approach at [2,4]
        let obs1 = sample_raw_observations();
        let annotated1 = ind
            .with_annotations(&obs1, cfg.clone())
            .expect("annotation ok");

        // Re-annotate: all groom at [0,9]
        let obs2 = IntervalTable::<Integer>::new(vec![0], vec![9])
            .expect("valid intervals")
            .with_column(
                "category",
                common::categorical_column_from_labels(cfg.dtype(), &["groom"]),
            )
            .expect("valid column");
        let annotated2 = annotated1
            .with_annotations(&obs2, cfg)
            .expect("re-annotation ok");

        for i in 0..10 {
            assert_eq!(label_of(&annotated2, i), "groom");
        }
    }

    #[test]
    fn annotated_individual_all_background() {
        let traj = common::make_trajectory(0, 9);
        let ind = Individual::new(traj);
        let cfg = common::sample_category_config();

        // Empty observations => all background
        let empty_obs = IntervalTable::<Integer>::new(vec![], vec![])
            .expect("valid intervals")
            .with_column(
                "category",
                common::categorical_column_from_labels(cfg.dtype(), &[]),
            )
            .expect("valid column");

        let annotated = ind
            .with_annotations(&empty_obs, cfg)
            .expect("annotation ok");

        let y = annotated.y();
        assert_eq!(y.len(), 10);
        for i in 0..10 {
            assert_eq!(label_of(&annotated, i), "background");
        }
    }

    // -----------------------------------------------------------------------
    // AnnotatedDyad tests
    // -----------------------------------------------------------------------

    #[test]
    fn annotated_dyad_via_with_annotations() {
        let traj_a = common::make_trajectory(0, 9);
        let traj_b = common::make_trajectory(0, 9);
        let dyad = Dyad::new(traj_a, traj_b);
        let cfg = common::sample_category_config();
        let obs = sample_raw_observations();
        let annotated = dyad.with_annotations(&obs, cfg).expect("annotation ok");
        assert_eq!(annotated.num_samples(), 10);
    }

    #[test]
    fn annotated_dyad_y() {
        let traj_a = common::make_trajectory(0, 9);
        let traj_b = common::make_trajectory(0, 9);
        let dyad = Dyad::new(traj_a, traj_b);
        let cfg = common::sample_category_config();
        let obs = sample_raw_observations();
        let annotated = dyad.with_annotations(&obs, cfg).expect("annotation ok");

        let y = annotated.y();
        assert_eq!(y.len(), 10);
        // background code = 1, approach code = 0
        assert_eq!(y.code(0).expect("valid"), 1); // background
        assert_eq!(y.code(2).expect("valid"), 0); // approach
    }

    #[test]
    fn annotated_dyad_trajectory_other() {
        let traj_a = common::make_trajectory(0, 9);
        let traj_b = common::make_trajectory(0, 9);
        let dyad = Dyad::new(traj_a, traj_b);
        let cfg = common::sample_category_config();
        let obs = sample_raw_observations();
        let annotated = dyad.with_annotations(&obs, cfg).expect("annotation ok");

        assert_eq!(annotated.trajectory_other().len(), 10);
    }

    #[test]
    fn annotated_dyad_implements_element() {
        let traj_a = common::make_trajectory(0, 9);
        let traj_b = common::make_trajectory(0, 9);
        let dyad = Dyad::new(traj_a, traj_b);
        let cfg = common::sample_category_config();
        let obs = sample_raw_observations();
        let annotated = dyad.with_annotations(&obs, cfg).expect("annotation ok");

        // actor_id returns first of pair
        let key = (Id::I64(1), Id::I64(2));
        assert_eq!(<Dyad<Annotated> as Element>::actor_id(&key), &Id::I64(1));
        assert_eq!(annotated.trajectory().len(), 10);
    }

    // -----------------------------------------------------------------------
    // Describable tests
    // -----------------------------------------------------------------------

    #[test]
    fn annotated_individual_describe_per_interval() {
        let individual = Individual::new(common::make_trajectory(0, 9));
        let config = common::sample_category_config();
        let obs = sample_raw_observations();
        let ai = individual.with_annotations(&obs, config.clone()).unwrap();
        let desc = ai.describe();
        assert_eq!(desc.num_samples(), 10);
        for interval in desc.intervals() {
            assert!(interval.category_code.is_some());
        }
    }

    #[test]
    fn annotated_individual_describe_all_background() {
        let individual = Individual::new(common::make_trajectory(0, 4));
        let config = common::sample_category_config();
        let obs = IntervalTable::<Integer>::new(vec![], vec![])
            .unwrap()
            .with_column(
                "category",
                common::categorical_column_from_labels(config.dtype(), &[]),
            )
            .unwrap();
        let ai = individual.with_annotations(&obs, config.clone()).unwrap();
        let desc = ai.describe();
        assert_eq!(desc.num_samples(), 5);
        assert_eq!(desc.num_intervals(), 1);
        let bg_code = config.encode("background").unwrap();
        assert_eq!(desc.intervals()[0].category_code, Some(bg_code));
    }

    #[test]
    fn annotated_dyad_partial_overlap() {
        let traj_a = common::make_trajectory(0, 9); // 0..=9
        let traj_b = common::make_trajectory(3, 12); // 3..=12
        let dyad = Dyad::new(traj_a, traj_b);
        // overlap = [3..9], 7 frames
        assert_eq!(dyad.num_samples(), 7);

        let cfg = common::sample_category_config();
        // Observations relative to overlap window: [3-5]=approach, [6-8]=groom
        let obs = IntervalTable::<Integer>::new(vec![3, 6], vec![5, 8])
            .expect("valid intervals")
            .with_column(
                "category",
                common::categorical_column_from_labels(cfg.dtype(), &["approach", "groom"]),
            )
            .expect("valid column");

        let annotated = dyad.with_annotations(&obs, cfg).expect("annotation ok");
        assert_eq!(annotated.num_samples(), 7);
        assert_eq!(annotated.y().len(), 7);
    }
}

mod annotated_group_tests {
    use std::collections::{BTreeMap, BTreeSet};

    use columnar_store::{ColumnKey, DiscreteDType, DiscreteScalar};
    use containers::{
        Annotated, Describable, Group, HasAnnotations, HasMetadata, Id, Individual, SelectionMode,
    };
    use tabular_intervals::{Integer, IntervalTable};

    use crate::common;

    fn sample_annotated_group() -> Group<Individual<Annotated>, Annotated> {
        let config = common::sample_category_config();
        let mut trajs = BTreeMap::new();
        trajs.insert(DiscreteScalar::I64(1), common::make_trajectory(0, 9));
        trajs.insert(DiscreteScalar::I64(2), common::make_trajectory(0, 4));
        let group =
            Group::<Individual>::from_trajectories(trajs, DiscreteDType::I64).expect("valid group");

        let obs = IntervalTable::<Integer>::new(vec![], vec![])
            .expect("valid intervals")
            .with_column(
                "category",
                common::categorical_column_from_labels(config.dtype(), &[]),
            )
            .expect("valid column")
            .with_column("actor", common::i64_column(vec![]))
            .expect("valid column");

        group.with_annotations(&obs, config).expect("annotation ok")
    }

    #[test]
    fn annotated_group_len() {
        let ag = sample_annotated_group();
        assert_eq!(ag.len(), 2);
    }

    #[test]
    fn annotated_group_num_samples() {
        let ag = sample_annotated_group();
        assert_eq!(ag.num_samples(), 15);
    }

    #[test]
    fn annotated_group_actors() {
        let ag = sample_annotated_group();
        assert_eq!(ag.actors().len(), 2);
    }

    #[test]
    fn annotated_group_get() {
        let ag = sample_annotated_group();
        assert!(ag.get(&Id::I64(1)).is_some());
        assert!(ag.get(&Id::I64(99)).is_none());
    }

    #[test]
    fn annotated_group_y_length() {
        let ag = sample_annotated_group();
        let y = ag.y();
        assert_eq!(y.len(), 15);
    }

    #[test]
    fn annotated_group_y_is_concatenated_element_y() {
        let ag = sample_annotated_group();
        let group_y = ag.y();
        let mut offset = 0;
        for (_, elem) in ag.iter() {
            let elem_y = elem.y();
            for i in 0..elem_y.len() {
                assert_eq!(
                    group_y.code(offset + i).expect("valid code"),
                    elem_y.code(i).expect("valid code")
                );
            }
            offset += elem_y.len();
        }
        assert_eq!(offset, group_y.len());
    }

    #[test]
    fn annotated_group_category_config() {
        let ag = sample_annotated_group();
        assert_eq!(ag.category_config().categories().len(), 3);
    }

    #[test]
    fn group_with_annotations_individual() {
        let config = common::sample_category_config();
        let mut trajs = BTreeMap::new();
        trajs.insert(DiscreteScalar::I64(1), common::make_trajectory(0, 9));
        trajs.insert(DiscreteScalar::I64(2), common::make_trajectory(0, 4));
        let group =
            Group::<Individual>::from_trajectories(trajs, DiscreteDType::I64).expect("valid group");

        let obs = IntervalTable::<Integer>::new(vec![2, 0], vec![4, 3])
            .expect("valid intervals")
            .with_column(
                "category",
                common::categorical_column_from_labels(config.dtype(), &["approach", "groom"]),
            )
            .expect("valid column")
            .with_column("actor", common::i64_column(vec![1, 2]))
            .expect("valid column");

        let ag = group
            .with_annotations(&obs, config.clone())
            .expect("annotation ok");
        assert_eq!(ag.len(), 2);
        assert_eq!(ag.num_samples(), 15);

        let elem1 = ag.get(&Id::I64(1)).expect("actor 1 exists");
        let y1 = elem1.y();
        let approach = config.encode("approach").expect("valid label");
        assert_eq!(y1.code(2).expect("valid code"), approach);
    }

    #[test]
    fn group_with_annotations_actor_missing_gets_background() {
        let config = common::sample_category_config();
        let mut trajs = BTreeMap::new();
        trajs.insert(DiscreteScalar::I64(1), common::make_trajectory(0, 4));
        trajs.insert(DiscreteScalar::I64(2), common::make_trajectory(0, 4));
        let group =
            Group::<Individual>::from_trajectories(trajs, DiscreteDType::I64).expect("valid group");

        let obs = IntervalTable::<Integer>::new(vec![1], vec![3])
            .expect("valid intervals")
            .with_column(
                "category",
                common::categorical_column_from_labels(config.dtype(), &["approach"]),
            )
            .expect("valid column")
            .with_column("actor", common::i64_column(vec![1]))
            .expect("valid column");

        let ag = group
            .with_annotations(&obs, config.clone())
            .expect("annotation ok");
        let bg = config.encode("background").expect("valid label");
        let elem2 = ag.get(&Id::I64(2)).expect("actor 2 exists");
        let y2 = elem2.y();
        assert!((0..y2.len()).all(|i| y2.code(i).expect("valid code") == bg));
    }

    #[test]
    fn annotated_group_select_actors() {
        let ag = sample_annotated_group();
        let mut keep = BTreeSet::new();
        keep.insert(Id::I64(1));
        let selected = ag
            .with_selection(&keep, SelectionMode::Select)
            .expect("select ok");
        assert_eq!(selected.len(), 1);
        assert!(selected.get(&Id::I64(1)).is_some());
        assert!(selected.get(&Id::I64(2)).is_none());
        let y = selected.y();
        assert_eq!(y.len(), selected.num_samples());
    }

    /// with_selection(Select) on a group must preserve y codes.
    #[test]
    fn annotated_group_select_preserves_y_codes() {
        let config = common::sample_category_config();
        let approach_code = config.encode("approach").unwrap();
        let groom_code = config.encode("groom").unwrap();

        // 3 actors with non-overlapping timestamps
        let mut trajs = BTreeMap::new();
        trajs.insert(DiscreteScalar::I64(1), common::make_trajectory(0, 4));
        trajs.insert(DiscreteScalar::I64(2), common::make_trajectory(5, 9));
        trajs.insert(DiscreteScalar::I64(3), common::make_trajectory(10, 14));
        let group =
            Group::<Individual>::from_trajectories(trajs, DiscreteDType::I64).expect("valid group");

        // Actor 1 → approach, actors 2,3 → groom
        let obs = IntervalTable::<Integer>::new(vec![0, 5, 10], vec![4, 9, 14])
            .unwrap()
            .with_column(
                "category",
                common::categorical_column_from_labels(
                    config.dtype(),
                    &["approach", "groom", "groom"],
                ),
            )
            .unwrap()
            .with_column("actor", common::i64_column(vec![1, 2, 3]))
            .unwrap();

        let ag = group.with_annotations(&obs, config).unwrap();

        // Select actor 3 only — should be all "groom"
        let mut keep = BTreeSet::new();
        keep.insert(Id::I64(3));
        let selected = ag
            .with_selection(&keep, SelectionMode::Select)
            .expect("select ok");
        assert_eq!(selected.num_samples(), 5);

        let y = selected.y();
        for i in 0..5 {
            assert_eq!(
                y.code(i).unwrap(),
                groom_code,
                "sample {i} should be 'groom' (code {groom_code}), got {}",
                y.code(i).unwrap()
            );
        }

        // Select actor 2 only (middle) — should be all "groom"
        let mut keep_mid = BTreeSet::new();
        keep_mid.insert(Id::I64(2));
        let mid = ag
            .with_selection(&keep_mid, SelectionMode::Select)
            .expect("select ok");
        let y_mid = mid.y();
        for i in 0..5 {
            assert_eq!(y_mid.code(i).unwrap(), groom_code);
        }

        // Select actors 1 and 3 (non-contiguous) — approach then groom
        let mut keep_nc = BTreeSet::new();
        keep_nc.insert(Id::I64(1));
        keep_nc.insert(Id::I64(3));
        let nc = ag
            .with_selection(&keep_nc, SelectionMode::Select)
            .expect("select ok");
        assert_eq!(nc.num_samples(), 10);
        let y_nc = nc.y();
        for i in 0..5 {
            assert_eq!(
                y_nc.code(i).unwrap(),
                approach_code,
                "first 5 should be 'approach'"
            );
        }
        for i in 5..10 {
            assert_eq!(
                y_nc.code(i).unwrap(),
                groom_code,
                "last 5 should be 'groom'"
            );
        }
    }

    #[test]
    fn annotated_group_exclude_actors() {
        let ag = sample_annotated_group();
        let mut remove = BTreeSet::new();
        remove.insert(Id::I64(2));
        let excluded = ag
            .with_selection(&remove, SelectionMode::Discard)
            .expect("exclude ok");
        assert_eq!(excluded.len(), 1);
        assert!(excluded.get(&Id::I64(1)).is_some());
        let y = excluded.y();
        assert_eq!(y.len(), excluded.num_samples());
    }

    #[test]
    fn annotated_group_select_empty_errors() {
        let ag = sample_annotated_group();
        let keep = BTreeSet::new();
        let result = ag.with_selection(&keep, SelectionMode::Select);
        assert!(result.is_err());
    }

    #[test]
    fn annotated_group_exclude_all_errors() {
        let ag = sample_annotated_group();
        let mut remove = BTreeSet::new();
        remove.insert(Id::I64(1));
        remove.insert(Id::I64(2));
        let result = ag.with_selection(&remove, SelectionMode::Discard);
        assert!(result.is_err());
    }

    #[test]
    fn annotated_group_describe_concatenates() {
        let ag = sample_annotated_group();
        let desc = ag.describe();
        assert_eq!(desc.num_samples(), ag.num_samples());
        for interval in desc.intervals() {
            assert!(interval.category_code.is_some());
        }
        for w in desc.intervals().windows(2) {
            assert_eq!(w[1].global_start, w[0].global_start + w[0].len);
        }
    }

    #[test]
    fn group_observations_have_actor_column() {
        let config = common::sample_category_config();
        let mut trajs = BTreeMap::new();
        trajs.insert(DiscreteScalar::I64(1), common::make_trajectory(0, 4));
        trajs.insert(DiscreteScalar::I64(2), common::make_trajectory(0, 4));
        let group =
            Group::<Individual>::from_trajectories(trajs, DiscreteDType::I64).expect("valid group");

        let obs_table = IntervalTable::<Integer>::new(vec![1], vec![3])
            .expect("valid intervals")
            .with_column(
                "category",
                common::categorical_column_from_labels(config.dtype(), &["approach"]),
            )
            .expect("valid column")
            .with_column("actor", common::i64_column(vec![1]))
            .expect("valid column");

        let ag = group
            .with_annotations(&obs_table, config)
            .expect("annotation ok");
        let group_obs = ag.annotations();
        let actor_key = ColumnKey::new("actor");
        assert!(
            group_obs
                .table()
                .view()
                .schema()
                .dtype_for(&actor_key)
                .is_ok(),
            "group observations should have actor column"
        );
    }

    #[test]
    fn group_observations_preserved_after_select_actors() {
        let config = common::sample_category_config();
        let mut trajs = BTreeMap::new();
        trajs.insert(DiscreteScalar::I64(1), common::make_trajectory(0, 4));
        trajs.insert(DiscreteScalar::I64(2), common::make_trajectory(0, 4));
        let group =
            Group::<Individual>::from_trajectories(trajs, DiscreteDType::I64).expect("valid group");

        let obs_table = IntervalTable::<Integer>::new(vec![1, 0], vec![3, 2])
            .expect("valid intervals")
            .with_column(
                "category",
                common::categorical_column_from_labels(config.dtype(), &["approach", "groom"]),
            )
            .expect("valid column")
            .with_column("actor", common::i64_column(vec![1, 2]))
            .expect("valid column");

        let ag = group
            .with_annotations(&obs_table, config)
            .expect("annotation ok");
        let mut keep = BTreeSet::new();
        keep.insert(Id::I64(1));
        let selected = ag
            .with_selection(&keep, SelectionMode::Select)
            .expect("select ok");
        let actor_key = ColumnKey::new("actor");
        assert!(
            selected
                .annotations()
                .table()
                .view()
                .schema()
                .dtype_for(&actor_key)
                .is_ok()
        );
    }

    fn annotated_group_with_observations() -> Group<Individual<Annotated>, Annotated> {
        let config = common::sample_category_config();
        let mut trajs = BTreeMap::new();
        trajs.insert(DiscreteScalar::I64(1), common::make_trajectory(0, 4));
        trajs.insert(DiscreteScalar::I64(2), common::make_trajectory(0, 4));
        let group =
            Group::<Individual>::from_trajectories(trajs, DiscreteDType::I64).expect("valid group");

        let obs = IntervalTable::<Integer>::new(vec![1, 0], vec![3, 2])
            .expect("valid intervals")
            .with_column(
                "category",
                common::categorical_column_from_labels(config.dtype(), &["approach", "groom"]),
            )
            .expect("valid column")
            .with_column("actor", common::i64_column(vec![1, 2]))
            .expect("valid column");

        group.with_annotations(&obs, config).expect("annotation ok")
    }

    #[test]
    fn with_selection_select_filters_observations() {
        let ag = annotated_group_with_observations();
        let mut keep = BTreeSet::new();
        keep.insert(Id::I64(1));
        let selected = ag
            .with_selection(&keep, SelectionMode::Select)
            .expect("select ok");

        let obs = selected.annotations();
        let actor_key = ColumnKey::new("actor");
        let view = obs.table().view();
        let n = view.len();
        assert!(n > 0, "observations should not be empty after select");
        for i in 0..n {
            let val = view
                .row(i)
                .expect("valid index")
                .get(&actor_key)
                .expect("actor column");
            assert_eq!(val.to_string(), "1", "only actor 1 should survive select");
        }
    }

    #[test]
    fn with_selection_discard_filters_observations() {
        let ag = annotated_group_with_observations();
        let mut discard = BTreeSet::new();
        discard.insert(Id::I64(1));
        let remaining = ag
            .with_selection(&discard, SelectionMode::Discard)
            .expect("discard ok");

        let obs = remaining.annotations();
        let actor_key = ColumnKey::new("actor");
        let view = obs.table().view();
        let n = view.len();
        assert!(n > 0, "observations should not be empty after discard");
        for i in 0..n {
            let val = view
                .row(i)
                .expect("valid index")
                .get(&actor_key)
                .expect("actor column");
            assert_eq!(
                val.to_string(),
                "2",
                "only actor 2 should survive discard of actor 1"
            );
        }
    }

    #[test]
    fn annotated_group_override() {
        let config = common::sample_category_config();
        let mut trajs = BTreeMap::new();
        trajs.insert(DiscreteScalar::I64(1), common::make_trajectory(0, 4));
        let group =
            Group::<Individual>::from_trajectories(trajs, DiscreteDType::I64).expect("valid group");

        let obs1 = IntervalTable::<Integer>::new(vec![0], vec![4])
            .expect("valid intervals")
            .with_column(
                "category",
                common::categorical_column_from_labels(config.dtype(), &["approach"]),
            )
            .expect("valid column")
            .with_column("actor", common::i64_column(vec![1]))
            .expect("valid column");
        let ag = group
            .with_annotations(&obs1, config.clone())
            .expect("annotation ok");

        let obs2 = IntervalTable::<Integer>::new(vec![0], vec![4])
            .expect("valid intervals")
            .with_column(
                "category",
                common::categorical_column_from_labels(config.dtype(), &["groom"]),
            )
            .expect("valid column")
            .with_column("actor", common::i64_column(vec![1]))
            .expect("valid column");
        let ag2 = ag
            .with_annotations(&obs2, config.clone())
            .expect("re-annotation ok");
        let y = ag2.y();
        let groom = config.encode("groom").expect("valid label");
        assert!((0..y.len()).all(|i| y.code(i).expect("valid code") == groom));
    }

    // -----------------------------------------------------------------------
    // New annotations for a view of a store
    // -----------------------------------------------------------------------

    /// Re-annotating an element extracted from an annotated group should work.
    /// The element's metadata is a slice (Selector::Range) of the group's
    /// store, which has 15 rows. The new y column has 10 rows.
    #[test]
    fn reannotate_element_from_annotated_group() {
        let ag = sample_annotated_group();
        // ag has 2 individuals: Id::I64(1) → 10 samples, Id::I64(2) → 5 samples
        // Group store has 15 rows.
        let elem = ag.get(&Id::I64(1)).expect("actor 1 exists");
        assert_eq!(elem.num_samples(), 10);

        // Re-annotate the extracted element with fresh (empty) observations.
        // Element-level annotation needs only a "category" column (no "actor").
        let config = common::sample_category_config();
        let obs = IntervalTable::<Integer>::new(vec![], vec![])
            .expect("valid intervals")
            .with_column(
                "category",
                common::categorical_column_from_labels(config.dtype(), &[]),
            )
            .expect("valid column");
        let reannotated = elem
            .with_annotations(&obs, config)
            .expect("re-annotation should succeed");

        assert_eq!(reannotated.num_samples(), 10);
        let y = reannotated.y();
        assert_eq!(y.len(), 10);
    }

    /// Re-annotating an annotated group after `with_selection` should work.
    /// The selected group's metadata is a view (Selector::Range) into the
    /// original group's store (15 rows with a "y" column).
    #[test]
    fn annotate_group_after_selection() {
        let config = common::sample_category_config();
        let mut trajs = BTreeMap::new();
        trajs.insert(DiscreteScalar::I64(1), common::make_trajectory(0, 4));
        trajs.insert(DiscreteScalar::I64(2), common::make_trajectory(0, 4));
        trajs.insert(DiscreteScalar::I64(3), common::make_trajectory(0, 4));
        let group =
            Group::<Individual>::from_trajectories(trajs, DiscreteDType::I64).expect("valid group");
        // 3 actors × 5 samples = 15 total

        // Annotate the full group first
        let obs = common::make_empty_observations_with_actor(config.dtype());
        let annotated = group
            .with_annotations(&obs, config.clone())
            .expect("annotation ok");
        assert_eq!(annotated.num_samples(), 15);

        // Select 2 of the 3 actors → 10 samples
        let mut keep = BTreeSet::new();
        keep.insert(Id::I64(1));
        keep.insert(Id::I64(2));
        let selected = annotated
            .with_selection(&keep, SelectionMode::Select)
            .expect("select ok");
        assert_eq!(selected.num_samples(), 10);

        // Re-annotate the selected group
        let obs2 = common::make_empty_observations_with_actor(config.dtype());
        let reannotated = selected
            .with_annotations(&obs2, config)
            .expect("re-annotation should succeed");

        assert_eq!(reannotated.num_samples(), 10);
    }
}

mod annotated_dataset_tests {
    use std::collections::{BTreeMap, BTreeSet};

    use columnar_store::{ColumnKey, DiscreteDType, DiscreteScalar};
    use containers::{
        Annotated, Dataset, Describable, HasAnnotations, HasMetadata, Individual, Proportion,
        SelectionMode, SelectionSet,
    };
    use tabular_intervals::{Integer, IntervalTable};

    use crate::common;

    /// Build a Dataset<Individual> with:
    /// - Group 100: actor 1 (10 frames: 0..=9), actor 2 (10 frames: 0..=9)
    /// - Group 200: actor 3 (10 frames: 0..=9)
    ///
    /// Total: 30 samples, 3 actors
    fn sample_individual_dataset() -> Dataset<Individual> {
        common::individual_dataset(&[(100, &[1, 2]), (200, &[3])])
    }

    /// Empty observations (all background) for the sample dataset.
    fn empty_obs_for_dataset() -> IntervalTable<Integer> {
        let config = common::sample_category_config();
        IntervalTable::<Integer>::new(vec![], vec![])
            .expect("valid intervals")
            .with_column(
                "category",
                common::categorical_column_from_labels(config.dtype(), &[]),
            )
            .expect("valid column")
            .with_column("actor", common::i64_column(vec![]))
            .expect("valid column")
            .with_column("group", common::i64_column(vec![]))
            .expect("valid column")
    }

    fn sample_annotated_dataset() -> Dataset<Individual<Annotated>, Annotated> {
        let ds = sample_individual_dataset();
        let config = common::sample_category_config();
        let obs = empty_obs_for_dataset();
        ds.with_annotations(&obs, config).expect("annotation ok")
    }

    #[test]
    fn annotated_dataset_describe_concatenates() {
        let ads = sample_annotated_dataset();
        let desc = ads.describe();
        assert_eq!(desc.num_samples(), ads.num_samples());
        for interval in desc.intervals() {
            assert!(interval.category_code.is_some());
        }
    }

    #[test]
    fn dataset_len() {
        let ad = sample_annotated_dataset();
        assert_eq!(ad.len(), 2);
    }

    #[test]
    fn dataset_num_samples() {
        let ad = sample_annotated_dataset();
        // g1: actors 1,2 each 10 frames = 20; g2: actor 3, 10 frames = 10
        assert_eq!(ad.num_samples(), 30);
    }

    #[test]
    fn dataset_actors() {
        let ad = sample_annotated_dataset();
        assert_eq!(ad.actors().len(), 3);
    }

    #[test]
    fn dataset_y_length() {
        let ad = sample_annotated_dataset();
        assert_eq!(ad.y().len(), 30);
    }

    #[test]
    fn dataset_y_is_concatenated_group_y() {
        let ad = sample_annotated_dataset();
        let dataset_y = ad.y();
        let mut offset = 0;
        for (_, group) in ad.iter() {
            let group_y = group.y();
            for i in 0..group_y.len() {
                assert_eq!(
                    dataset_y.code(offset + i).expect("valid code"),
                    group_y.code(i).expect("valid code"),
                    "mismatch at dataset offset {}, group offset {}",
                    offset + i,
                    i
                );
            }
            offset += group_y.len();
        }
        assert_eq!(offset, dataset_y.len());
    }

    #[test]
    fn dataset_get() {
        let ad = sample_annotated_dataset();
        assert!(ad.get(&DiscreteScalar::I64(100)).is_some());
        assert!(ad.get(&DiscreteScalar::I64(999)).is_none());
    }

    #[test]
    fn dataset_with_annotations_individual() {
        let ds = sample_individual_dataset();
        let config = common::sample_category_config();

        // Actor 1 in group 100 gets approach at [2,4]
        // Actor 2 in group 100 gets groom at [0,3]
        // Actor 3 in group 200 gets approach at [5,9]
        let obs = IntervalTable::<Integer>::new(vec![2, 0, 5], vec![4, 3, 9])
            .expect("valid intervals")
            .with_column(
                "category",
                common::categorical_column_from_labels(
                    config.dtype(),
                    &["approach", "groom", "approach"],
                ),
            )
            .expect("valid column")
            .with_column("actor", common::i64_column(vec![1, 2, 3]))
            .expect("valid column")
            .with_column("group", common::i64_column(vec![100, 100, 200]))
            .expect("valid column");

        let ad = ds
            .with_annotations(&obs, config.clone())
            .expect("annotation ok");
        assert_eq!(ad.len(), 2);
        assert_eq!(ad.num_samples(), 30);
        assert_eq!(ad.actors().len(), 3);

        // Verify actor 1 in group 100: approach at frames 2..=4
        let g100 = ad.get(&DiscreteScalar::I64(100)).expect("group 100 exists");
        let actor1 = g100.get(&DiscreteScalar::I64(1)).expect("actor 1 exists");
        let y1 = actor1.y();
        let approach_code = config.encode("approach").expect("valid label");
        assert_eq!(y1.code(2).expect("valid"), approach_code);
        assert_eq!(y1.code(3).expect("valid"), approach_code);
        assert_eq!(y1.code(4).expect("valid"), approach_code);

        // Verify actor 3 in group 200: approach at frames 5..=9
        let g200 = ad.get(&DiscreteScalar::I64(200)).expect("group 200 exists");
        let actor3 = g200.get(&DiscreteScalar::I64(3)).expect("actor 3 exists");
        let y3 = actor3.y();
        for i in 5..10 {
            assert_eq!(y3.code(i).expect("valid"), approach_code);
        }
    }

    #[test]
    fn dataset_exclude_specific() {
        let ad = sample_annotated_dataset();
        // Exclude actor 1 from group 100
        let mut pairs = BTreeSet::new();
        pairs.insert((DiscreteScalar::I64(100), DiscreteScalar::I64(1)));
        let excluded = ad
            .with_selection(&SelectionSet::Specific(pairs), SelectionMode::Discard)
            .expect("exclude ok");
        assert_eq!(excluded.actors().len(), 2);
        let g100 = excluded
            .get(&DiscreteScalar::I64(100))
            .expect("group 100 still exists");
        assert!(g100.get(&DiscreteScalar::I64(1)).is_none());
        assert!(g100.get(&DiscreteScalar::I64(2)).is_some());
    }

    #[test]
    fn dataset_exclude_all_from_group_removes_group() {
        let ad = sample_annotated_dataset();
        // Exclude actor 3 (only actor in group 200)
        let mut actors = BTreeSet::new();
        actors.insert(DiscreteScalar::I64(3));
        let excluded = ad
            .with_selection(&SelectionSet::Actors(actors), SelectionMode::Discard)
            .expect("exclude ok");
        assert_eq!(excluded.len(), 1);
        assert!(excluded.get(&DiscreteScalar::I64(200)).is_none());
    }

    #[test]
    fn dataset_override() {
        let ds = sample_individual_dataset();
        let config = common::sample_category_config();

        // First: annotate all as background
        let empty_obs = empty_obs_for_dataset();
        let ad = ds
            .with_annotations(&empty_obs, config.clone())
            .expect("annotation ok");

        // Verify all background
        let bg_code = config.encode("background").expect("valid");
        let y = ad.y();
        for i in 0..y.len() {
            assert_eq!(y.code(i).expect("valid"), bg_code);
        }

        // Override: actor 1 in group 100 gets groom at [0,9]
        let obs2 = IntervalTable::<Integer>::new(vec![0], vec![9])
            .expect("valid intervals")
            .with_column(
                "category",
                common::categorical_column_from_labels(config.dtype(), &["groom"]),
            )
            .expect("valid column")
            .with_column("actor", common::i64_column(vec![1]))
            .expect("valid column")
            .with_column("group", common::i64_column(vec![100]))
            .expect("valid column");

        let ad2 = ad
            .with_annotations(&obs2, config.clone())
            .expect("re-annotation ok");

        // Verify actor 1 in group 100 is now all groom
        let g100 = ad2.get(&DiscreteScalar::I64(100)).expect("group 100");
        let actor1 = g100.get(&DiscreteScalar::I64(1)).expect("actor 1");
        let y1 = actor1.y();
        let groom_code = config.encode("groom").expect("valid");
        for i in 0..y1.len() {
            assert_eq!(y1.code(i).expect("valid"), groom_code);
        }

        // Verify other actors are still background
        let actor2 = g100.get(&DiscreteScalar::I64(2)).expect("actor 2");
        let y2 = actor2.y();
        for i in 0..y2.len() {
            assert_eq!(y2.code(i).expect("valid"), bg_code);
        }
    }

    // -----------------------------------------------------------------------
    // split / k_fold tests
    // -----------------------------------------------------------------------

    #[test]
    fn dataset_split() {
        use rand::SeedableRng;
        use rand::rngs::StdRng;

        let ad = sample_annotated_dataset();
        let mut rng = StdRng::seed_from_u64(42);
        let (a, b) = ad
            .split(&Proportion::Count(1), None, &mut rng)
            .expect("split ok");

        let a_actors = a.actors();
        let b_actors = b.actors();
        assert!(a_actors.is_disjoint(&b_actors));
        assert_eq!(a.y().len(), a.num_samples());
        assert_eq!(b.y().len(), b.num_samples());
    }

    #[test]
    fn dataset_split_preserves_samples() {
        use rand::SeedableRng;
        use rand::rngs::StdRng;

        let ad = sample_annotated_dataset();
        let mut rng = StdRng::seed_from_u64(42);
        let (a, b) = ad
            .split(&Proportion::Count(1), None, &mut rng)
            .expect("split ok");
        assert_eq!(a.num_samples() + b.num_samples(), ad.num_samples());
    }

    #[test]
    fn dataset_k_fold() {
        use rand::SeedableRng;
        use rand::rngs::StdRng;

        let ad = sample_annotated_dataset();
        let mut rng = StdRng::seed_from_u64(42);
        let folds = ad.k_fold(3, None, &mut rng).expect("k_fold ok");
        assert_eq!(folds.len(), 3);

        for (train, test) in &folds {
            let train_actors = train.actors();
            let test_actors = test.actors();
            assert!(train_actors.is_disjoint(&test_actors));
            assert_eq!(train.y().len(), train.num_samples());
            assert_eq!(test.y().len(), test.num_samples());
        }
    }

    #[test]
    fn dataset_k_fold_covers_all_actors() {
        use rand::SeedableRng;
        use rand::rngs::StdRng;

        let ad = sample_annotated_dataset();
        let all_actors = ad.actors();
        let mut rng = StdRng::seed_from_u64(42);
        let folds = ad.k_fold(3, None, &mut rng).expect("k_fold ok");

        let mut test_union = BTreeSet::new();
        for (_, test) in &folds {
            test_union.extend(test.actors());
        }
        assert_eq!(test_union, all_actors);
    }

    // -----------------------------------------------------------------------
    // dataset observations tests
    // -----------------------------------------------------------------------

    #[test]
    fn dataset_observations_exposed() {
        let ads = sample_annotated_dataset();
        let obs = ads.annotations();
        assert_eq!(obs.total_duration(), ads.num_samples());
    }

    #[test]
    fn dataset_observations_have_group_and_actor_columns() {
        let ads = sample_annotated_dataset();
        let obs = ads.annotations();
        let group_key = ColumnKey::new("group");
        let actor_key = ColumnKey::new("actor");
        assert!(obs.table().view().schema().dtype_for(&group_key).is_ok());
        assert!(obs.table().view().schema().dtype_for(&actor_key).is_ok());
    }

    // -----------------------------------------------------------------------
    // Observation integrity tests
    // -----------------------------------------------------------------------

    fn annotated_dataset_with_observations() -> Dataset<Individual<Annotated>, Annotated> {
        let ds = sample_individual_dataset();
        let config = common::sample_category_config();

        let obs = IntervalTable::<Integer>::new(vec![2, 0, 5], vec![4, 3, 9])
            .expect("valid intervals")
            .with_column(
                "category",
                common::categorical_column_from_labels(
                    config.dtype(),
                    &["approach", "groom", "approach"],
                ),
            )
            .expect("valid column")
            .with_column("actor", common::i64_column(vec![1, 2, 3]))
            .expect("valid column")
            .with_column("group", common::i64_column(vec![100, 100, 200]))
            .expect("valid column");

        ds.with_annotations(&obs, config).expect("annotation ok")
    }

    /// Helper: collect (group, actor) string pairs from dataset observations.
    fn obs_group_actor_pairs(
        ad: &Dataset<Individual<Annotated>, Annotated>,
    ) -> Vec<(String, String)> {
        let view = ad.annotations().table().view();
        let group_key = ColumnKey::new("group");
        let actor_key = ColumnKey::new("actor");
        (0..view.len())
            .map(|i| {
                let inst = view.row(i).expect("valid index");
                let g = inst.get(&group_key).expect("group column").to_string();
                let a = inst.get(&actor_key).expect("actor column").to_string();
                (g, a)
            })
            .collect()
    }

    #[test]
    fn with_selection_discard_specific_filters_dataset_observations() {
        let ad = annotated_dataset_with_observations();
        // Discard actor 1 from group 100
        let mut pairs = BTreeSet::new();
        pairs.insert((DiscreteScalar::I64(100), DiscreteScalar::I64(1)));
        let excluded = ad
            .with_selection(&SelectionSet::Specific(pairs), SelectionMode::Discard)
            .expect("exclude ok");

        let ga = obs_group_actor_pairs(&excluded);
        assert!(!ga.is_empty(), "observations should not be empty");
        for (g, a) in &ga {
            assert!(
                !(g == "100" && a == "1"),
                "excluded pair (100, 1) must not appear in observations"
            );
        }
    }

    #[test]
    fn with_selection_discard_actors_filters_dataset_observations() {
        let ad = annotated_dataset_with_observations();
        // Discard actor 2 (bare actor ID — appears only in group 100)
        let mut actors = BTreeSet::new();
        actors.insert(DiscreteScalar::I64(2));
        let excluded = ad
            .with_selection(&SelectionSet::Actors(actors), SelectionMode::Discard)
            .expect("exclude ok");

        let ga = obs_group_actor_pairs(&excluded);
        assert!(!ga.is_empty(), "observations should not be empty");
        for (_, a) in &ga {
            assert_ne!(
                a, "2",
                "actor 2 must not appear in observations after discard"
            );
        }
    }

    #[test]
    fn with_selection_select_specific() {
        let ad = annotated_dataset_with_observations();
        // Select only actor 1 in group 100 and actor 3 in group 200
        let mut pairs = BTreeSet::new();
        pairs.insert((DiscreteScalar::I64(100), DiscreteScalar::I64(1)));
        pairs.insert((DiscreteScalar::I64(200), DiscreteScalar::I64(3)));
        let selected = ad
            .with_selection(&SelectionSet::Specific(pairs), SelectionMode::Select)
            .expect("select ok");

        // Verify groups: group 100 should have only actor 1, group 200 actor 3
        let g100 = selected
            .get(&DiscreteScalar::I64(100))
            .expect("group 100 exists");
        assert!(g100.get(&DiscreteScalar::I64(1)).is_some());
        assert!(g100.get(&DiscreteScalar::I64(2)).is_none());
        let g200 = selected
            .get(&DiscreteScalar::I64(200))
            .expect("group 200 exists");
        assert!(g200.get(&DiscreteScalar::I64(3)).is_some());

        // Verify observations contain only the selected pairs
        let ga = obs_group_actor_pairs(&selected);
        assert!(!ga.is_empty(), "observations should not be empty");
        for (g, a) in &ga {
            let valid = (g == "100" && a == "1") || (g == "200" && a == "3");
            assert!(valid, "unexpected pair ({g}, {a}) in observations");
        }
    }

    #[test]
    fn split_filters_dataset_observations() {
        use rand::SeedableRng;
        use rand::rngs::StdRng;

        let ad = annotated_dataset_with_observations();
        let mut rng = StdRng::seed_from_u64(42);
        let (half_a, half_b) = ad
            .split(&Proportion::Count(1), None, &mut rng)
            .expect("split ok");

        // Collect surviving (group, actor) pairs for each half
        let actors_a = half_a.actors();
        let actors_b = half_b.actors();

        // Verify observations in half_a contain only actors from half_a
        let ga_a = obs_group_actor_pairs(&half_a);
        for (g, a) in &ga_a {
            let pair = (
                g.parse::<i64>().map(DiscreteScalar::I64).expect("valid id"),
                a.parse::<i64>().map(DiscreteScalar::I64).expect("valid id"),
            );
            assert!(
                actors_a.contains(&pair),
                "half_a observations contain ({g}, {a}) which is not in half_a actors"
            );
        }

        // Verify observations in half_b contain only actors from half_b
        let ga_b = obs_group_actor_pairs(&half_b);
        for (g, a) in &ga_b {
            let pair = (
                g.parse::<i64>().map(DiscreteScalar::I64).expect("valid id"),
                a.parse::<i64>().map(DiscreteScalar::I64).expect("valid id"),
            );
            assert!(
                actors_b.contains(&pair),
                "half_b observations contain ({g}, {a}) which is not in half_b actors"
            );
        }
    }

    // -----------------------------------------------------------------------
    // New annotations for a view of a store
    // -----------------------------------------------------------------------

    /// Re-annotating a dataset k_fold train set should work.  The train
    /// set from k_fold on an annotated dataset has metadata that is a view
    /// into the parent dataset's store (20 rows with "y").
    #[test]
    fn annotate_dataset_fold() {
        use rand::SeedableRng;
        use rand::rngs::StdRng;

        // Build a dataset: 2 groups × 2 actors × 5 samples = 20
        let mut trajectories = BTreeMap::new();

        let mut g1 = BTreeMap::new();
        g1.insert(DiscreteScalar::I64(1), common::make_trajectory(0, 4));
        g1.insert(DiscreteScalar::I64(2), common::make_trajectory(0, 4));
        trajectories.insert(DiscreteScalar::I64(100), g1);

        let mut g2 = BTreeMap::new();
        g2.insert(DiscreteScalar::I64(3), common::make_trajectory(0, 4));
        g2.insert(DiscreteScalar::I64(4), common::make_trajectory(0, 4));
        trajectories.insert(DiscreteScalar::I64(200), g2);

        let dataset = Dataset::<Individual>::from_trajectories(
            trajectories,
            DiscreteDType::I64,
            DiscreteDType::I64,
        )
        .expect("valid dataset");
        assert_eq!(dataset.num_samples(), 20);

        // Annotate first, then k_fold
        let config = common::sample_category_config();
        let obs = common::make_empty_observations_with_actor_group(config.dtype());
        let annotated_ds = dataset
            .with_annotations(&obs, config.clone())
            .expect("annotation ok");

        let mut rng = StdRng::seed_from_u64(42);
        let folds = annotated_ds.k_fold(2, None, &mut rng).expect("k_fold ok");
        let (train, _test) = &folds[0];

        // Re-annotate the train set
        let obs2 = common::make_empty_observations_with_actor_group(config.dtype());
        let reannotated = train
            .with_annotations(&obs2, config)
            .expect("re-annotation should succeed");

        assert_eq!(reannotated.num_samples(), train.num_samples());
    }

    /// with_selection(Select) must preserve y codes.
    ///
    /// When a dataset has 1 actor per group and the groups share a metadata
    /// store (common after with_annotations), selecting a subset of groups
    /// must produce correct y codes, not codes from the first N rows of the
    /// shared store.
    #[test]
    fn dataset_select_preserves_y_codes() {
        let config = common::sample_category_config();
        let approach_code = config.encode("approach").unwrap();
        let groom_code = config.encode("groom").unwrap();

        // 4 groups, 1 actor each, non-overlapping timestamp ranges
        let mut trajectories = BTreeMap::new();
        for i in 0..4i64 {
            let mut actors = BTreeMap::new();
            actors.insert(
                DiscreteScalar::I64(i),
                common::make_trajectory(i * 5, i * 5 + 4),
            );
            trajectories.insert(DiscreteScalar::I64(i), actors);
        }
        let ds = Dataset::<Individual>::from_trajectories(
            trajectories,
            DiscreteDType::I64,
            DiscreteDType::I64,
        )
        .expect("valid dataset");
        assert_eq!(ds.num_samples(), 20);

        // Annotate: actor 0 → "approach", actors 1-3 → "groom"
        let obs = IntervalTable::<Integer>::new(vec![0, 5, 10, 15], vec![4, 9, 14, 19])
            .unwrap()
            .with_column(
                "category",
                common::categorical_column_from_labels(
                    config.dtype(),
                    &["approach", "groom", "groom", "groom"],
                ),
            )
            .unwrap()
            .with_column("group", common::i64_column(vec![0, 1, 2, 3]))
            .unwrap()
            .with_column("actor", common::i64_column(vec![0, 1, 2, 3]))
            .unwrap();

        let annotated = ds.with_annotations(&obs, config).unwrap();
        assert_eq!(annotated.num_samples(), 20);

        // Full dataset y codes: [approach×5, groom×15]
        let full_y = annotated.y();
        assert_eq!(full_y.code(0).unwrap(), approach_code);
        assert_eq!(full_y.code(5).unwrap(), groom_code);

        // Select groups 2,3 only — should be all "groom"
        let mut select_set = BTreeSet::new();
        select_set.insert((DiscreteScalar::I64(2), DiscreteScalar::I64(2)));
        select_set.insert((DiscreteScalar::I64(3), DiscreteScalar::I64(3)));
        let selected = annotated
            .with_selection(&SelectionSet::Specific(select_set), SelectionMode::Select)
            .unwrap();
        assert_eq!(selected.num_samples(), 10);

        let sel_y = selected.y();
        for i in 0..10 {
            assert_eq!(
                sel_y.code(i).unwrap(),
                groom_code,
                "sample {i} should be 'groom' (code {groom_code}), got {}",
                sel_y.code(i).unwrap()
            );
        }

        // Non-contiguous: select groups 0 and 3 (skip 1,2) — approach then groom
        let mut nc_set = BTreeSet::new();
        nc_set.insert((DiscreteScalar::I64(0), DiscreteScalar::I64(0)));
        nc_set.insert((DiscreteScalar::I64(3), DiscreteScalar::I64(3)));
        let nc = annotated
            .with_selection(&SelectionSet::Specific(nc_set), SelectionMode::Select)
            .unwrap();
        assert_eq!(nc.num_samples(), 10);
        let nc_y = nc.y();
        for i in 0..5 {
            assert_eq!(
                nc_y.code(i).unwrap(),
                approach_code,
                "first 5 should be 'approach'"
            );
        }
        for i in 5..10 {
            assert_eq!(
                nc_y.code(i).unwrap(),
                groom_code,
                "last 5 should be 'groom'"
            );
        }

        // Middle: select group 1 only — should be all "groom"
        let mut mid_set = BTreeSet::new();
        mid_set.insert((DiscreteScalar::I64(1), DiscreteScalar::I64(1)));
        let mid = annotated
            .with_selection(&SelectionSet::Specific(mid_set), SelectionMode::Select)
            .unwrap();
        assert_eq!(mid.num_samples(), 5);
        let mid_y = mid.y();
        for i in 0..5 {
            assert_eq!(mid_y.code(i).unwrap(), groom_code);
        }
    }
}
