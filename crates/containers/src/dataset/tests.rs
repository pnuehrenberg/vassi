use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use columnar_store::{DiscreteDType, DiscreteScalar};
use rand::SeedableRng;
use rand::rngs::StdRng;

use crate::Id;
use crate::annotation::{Annotated, HasAnnotations, categorical_column_from_labels, i64_column};
use crate::category_config::CategoryConfig;
use crate::element::{HasMetadata, HasMetadataExt, Individual, make_trajectory};
use crate::group::Group;
use crate::prediction::{HasPredictions, Predicted};
use crate::sample_description::Describable;
use crate::split::{Proportion, SelectionMode, SelectionSet};
use ndarray::Array2;
use tabular_intervals::{Integer, IntervalTable};

use super::Dataset;

fn sample_dataset() -> Dataset<Individual> {
    let mut groups = BTreeMap::new();

    let mut g1 = BTreeMap::new();
    g1.insert(
        DiscreteScalar::I64(1),
        Individual::new(make_trajectory(0, 4)),
    );
    g1.insert(
        DiscreteScalar::I64(2),
        Individual::new(make_trajectory(0, 9)),
    );

    let mut g2 = BTreeMap::new();
    g2.insert(
        DiscreteScalar::I64(3),
        Individual::new(make_trajectory(0, 2)),
    );

    groups.insert(
        DiscreteScalar::I64(100),
        Group::from_elements(g1, DiscreteDType::I64).unwrap(),
    );
    groups.insert(
        DiscreteScalar::I64(200),
        Group::from_elements(g2, DiscreteDType::I64).unwrap(),
    );

    Dataset::from_groups(groups, DiscreteDType::I64).unwrap()
}

#[test]
fn dataset_from_groups() {
    let ds = sample_dataset();
    assert_eq!(ds.len(), 2);
}

#[test]
fn dataset_from_groups_empty_errors() {
    let groups: BTreeMap<Id, Group<Individual>> = BTreeMap::new();
    let result = Dataset::from_groups(groups, DiscreteDType::I64);
    assert!(result.is_err());
}

#[test]
fn dataset_num_samples() {
    let ds = sample_dataset();
    // group 100: 5 + 10 = 15, group 200: 3. Total = 18
    assert_eq!(ds.num_samples(), 18);
}

#[test]
fn dataset_get() {
    let ds = sample_dataset();
    assert!(ds.get(&DiscreteScalar::I64(100)).is_some());
    assert!(ds.get(&DiscreteScalar::I64(999)).is_none());
}

#[test]
fn dataset_iter_sorted() {
    let ds = sample_dataset();
    let keys: Vec<_> = ds.iter().map(|(k, _)| k.clone()).collect();
    assert_eq!(
        keys,
        vec![DiscreteScalar::I64(100), DiscreteScalar::I64(200)]
    );
}

#[test]
fn dataset_actors() {
    let ds = sample_dataset();
    let actors = ds.actors();
    // (100, 1), (100, 2), (200, 3)
    assert_eq!(actors.len(), 3);
    assert!(actors.contains(&(DiscreteScalar::I64(100), DiscreteScalar::I64(1))));
    assert!(actors.contains(&(DiscreteScalar::I64(200), DiscreteScalar::I64(3))));
}

#[test]
fn dataset_individuals_individual_container_equals_actors() {
    let ds = sample_dataset();
    let actors = ds.actors();
    let individuals = ds.individuals();
    assert_eq!(individuals, actors);
}

fn sample_dyad_dataset() -> Dataset<crate::element::Dyad> {
    use crate::element::Dyad;
    use crate::group::Group;
    let mut groups = BTreeMap::new();

    // Group 100: two actors (1, 2), both appear as actor and recipient.
    let mut trajs1 = BTreeMap::new();
    trajs1.insert(
        DiscreteScalar::I64(1),
        crate::element::make_trajectory(0, 4),
    );
    trajs1.insert(
        DiscreteScalar::I64(2),
        crate::element::make_trajectory(0, 4),
    );
    groups.insert(
        DiscreteScalar::I64(100),
        Group::<Dyad>::from_trajectories(trajs1, DiscreteDType::I64).unwrap(),
    );

    // Group 200: single dyad where actor=3, recipient=4 (4 is recipient-only).
    let mut elements2 = BTreeMap::new();
    elements2.insert(
        (DiscreteScalar::I64(3), DiscreteScalar::I64(4)),
        Dyad::new(
            crate::element::make_trajectory(0, 4),
            crate::element::make_trajectory(0, 4),
        ),
    );
    groups.insert(
        DiscreteScalar::I64(200),
        Group::from_elements(elements2, DiscreteDType::I64).unwrap(),
    );

    Dataset::from_groups(groups, DiscreteDType::I64).unwrap()
}

#[test]
fn dataset_individuals_dyad_includes_recipients() {
    let ds = sample_dyad_dataset();
    let actors = ds.actors();
    let individuals = ds.individuals();

    // actors: (100,1), (100,2), (200,3)
    // individuals: (100,1), (100,2), (200,3), (200,4)  — 4 is recipient-only
    assert_eq!(actors.len(), 3);
    assert_eq!(individuals.len(), 4);

    assert!(individuals.contains(&(DiscreteScalar::I64(200), DiscreteScalar::I64(3))));
    assert!(individuals.contains(&(DiscreteScalar::I64(200), DiscreteScalar::I64(4))));
    assert!(!actors.contains(&(DiscreteScalar::I64(200), DiscreteScalar::I64(4))));
}

#[test]
fn dataset_exclude_actors() {
    let ds = sample_dataset();
    let mut actors = BTreeSet::new();
    actors.insert(DiscreteScalar::I64(1));
    let excluded = ds
        .with_selection(&SelectionSet::Actors(actors), SelectionMode::Discard)
        .unwrap();
    // Group 100 loses actor 1, keeps actor 2. Group 200 unchanged.
    assert_eq!(excluded.len(), 2);
    assert_eq!(excluded.actors().len(), 2);
}

#[test]
fn dataset_exclude_all_from_group_removes_group() {
    let ds = sample_dataset();
    let mut actors = BTreeSet::new();
    actors.insert(DiscreteScalar::I64(3)); // only actor in group 200
    let excluded = ds
        .with_selection(&SelectionSet::Actors(actors), SelectionMode::Discard)
        .unwrap();
    assert_eq!(excluded.len(), 1); // group 200 removed
    assert!(excluded.get(&DiscreteScalar::I64(200)).is_none());
}

#[test]
fn dataset_exclude_all_errors() {
    let ds = sample_dataset();
    let mut actors = BTreeSet::new();
    actors.insert(DiscreteScalar::I64(1));
    actors.insert(DiscreteScalar::I64(2));
    actors.insert(DiscreteScalar::I64(3));
    let result = ds.with_selection(&SelectionSet::Actors(actors), SelectionMode::Discard);
    assert!(result.is_err());
}

#[test]
fn dataset_exclude_specific() {
    let ds = sample_dataset();
    let mut pairs = BTreeSet::new();
    pairs.insert((DiscreteScalar::I64(100), DiscreteScalar::I64(1)));
    let excluded = ds
        .with_selection(&SelectionSet::Specific(pairs), SelectionMode::Discard)
        .unwrap();
    assert_eq!(excluded.actors().len(), 2);
}

#[test]
fn dataset_mixed_selection_resolves_both() {
    let ds = sample_dataset();
    // Mixed: bare actor 1 (present in group 100) + specific (200, 3)
    let sel = SelectionSet::Mixed {
        actors: BTreeSet::from([DiscreteScalar::I64(1)]),
        specific: BTreeSet::from([(DiscreteScalar::I64(200), DiscreteScalar::I64(3))]),
    };
    let selected = ds.with_selection(&sel, SelectionMode::Select).unwrap();
    // Actor 1 from group 100, actor 3 from group 200 = 2 actors across 2 groups
    assert_eq!(selected.actors().len(), 2);
    assert_eq!(selected.len(), 2);
}

/// Dataset where actor ID 1 exists in both group 100 and group 200.
fn dataset_with_shared_actor() -> Dataset<Individual> {
    let mut groups = BTreeMap::new();

    let mut g1 = BTreeMap::new();
    g1.insert(
        DiscreteScalar::I64(1),
        Individual::new(make_trajectory(0, 4)),
    );
    g1.insert(
        DiscreteScalar::I64(2),
        Individual::new(make_trajectory(0, 9)),
    );

    let mut g2 = BTreeMap::new();
    g2.insert(
        DiscreteScalar::I64(1),
        Individual::new(make_trajectory(0, 2)),
    );

    groups.insert(
        DiscreteScalar::I64(100),
        Group::from_elements(g1, DiscreteDType::I64).unwrap(),
    );
    groups.insert(
        DiscreteScalar::I64(200),
        Group::from_elements(g2, DiscreteDType::I64).unwrap(),
    );

    Dataset::from_groups(groups, DiscreteDType::I64).unwrap()
}

#[test]
fn dataset_mixed_bare_actor_matches_multiple_groups() {
    let ds = dataset_with_shared_actor();
    // Bare actor 1 appears in group 100 and group 200.
    let sel = SelectionSet::Mixed {
        actors: BTreeSet::from([DiscreteScalar::I64(1)]),
        specific: BTreeSet::new(),
    };
    let selected = ds.with_selection(&sel, SelectionMode::Select).unwrap();
    // (100, 1) and (200, 1) -> 2 actors across 2 groups
    assert_eq!(selected.actors().len(), 2);
    assert_eq!(selected.len(), 2);
}

#[test]
fn dataset_mixed_deduplicates_overlap() {
    let ds = sample_dataset();
    // Actor 1 is specified both as bare and as specific (100, 1).
    let sel = SelectionSet::Mixed {
        actors: BTreeSet::from([DiscreteScalar::I64(1)]),
        specific: BTreeSet::from([(DiscreteScalar::I64(100), DiscreteScalar::I64(1))]),
    };
    let selected = ds.with_selection(&sel, SelectionMode::Select).unwrap();
    // Only (100, 1) -- no duplicate.
    assert_eq!(selected.actors().len(), 1);
    assert_eq!(selected.len(), 1);
}

#[test]
fn dataset_mixed_specific_not_found_errors() {
    let ds = sample_dataset();
    let sel = SelectionSet::Mixed {
        actors: BTreeSet::from([DiscreteScalar::I64(1)]),
        specific: BTreeSet::from([(DiscreteScalar::I64(999), DiscreteScalar::I64(42))]),
    };
    let result = ds.with_selection(&sel, SelectionMode::Select);
    assert!(matches!(
        result,
        Err(crate::error::Error::ActorNotFound { .. })
    ));
}

#[test]
fn dataset_mixed_empty_actors_behaves_as_specific() {
    let ds = sample_dataset();
    let sel = SelectionSet::Mixed {
        actors: BTreeSet::new(),
        specific: BTreeSet::from([(DiscreteScalar::I64(100), DiscreteScalar::I64(2))]),
    };
    let selected = ds.with_selection(&sel, SelectionMode::Select).unwrap();
    assert_eq!(selected.actors().len(), 1);
    assert!(
        selected
            .actors()
            .contains(&(DiscreteScalar::I64(100), DiscreteScalar::I64(2)))
    );
}

#[test]
fn dataset_mixed_empty_specific_behaves_as_actors() {
    let ds = sample_dataset();
    let sel = SelectionSet::Mixed {
        actors: BTreeSet::from([DiscreteScalar::I64(3)]),
        specific: BTreeSet::new(),
    };
    let selected = ds.with_selection(&sel, SelectionMode::Select).unwrap();
    assert_eq!(selected.actors().len(), 1);
    assert!(
        selected
            .actors()
            .contains(&(DiscreteScalar::I64(200), DiscreteScalar::I64(3)))
    );
}

#[test]
fn dataset_split_count() {
    let ds = sample_dataset();
    let mut rng = StdRng::seed_from_u64(42);
    let (a, b) = ds.split(&Proportion::Count(1), None, &mut rng).unwrap();
    let a_actors = a.actors();
    let b_actors = b.actors();
    assert_eq!(a_actors.len(), 1);
    assert_eq!(b_actors.len(), 2);
    assert!(a_actors.is_disjoint(&b_actors));
}

#[test]
fn dataset_split_fraction() {
    let ds = sample_dataset();
    let mut rng = StdRng::seed_from_u64(42);
    let (a, b) = ds
        .split(&Proportion::Fraction(0.5), None, &mut rng)
        .unwrap();
    let total = a.actors().len() + b.actors().len();
    assert_eq!(total, 3);
}

#[test]
fn dataset_split_preserves_samples() {
    let ds = sample_dataset();
    let mut rng = StdRng::seed_from_u64(42);
    let (a, b) = ds.split(&Proportion::Count(1), None, &mut rng).unwrap();
    assert_eq!(a.num_samples() + b.num_samples(), ds.num_samples());
}

#[test]
fn dataset_split_invalid_errors() {
    let ds = sample_dataset();
    let mut rng = StdRng::seed_from_u64(42);
    assert!(ds.split(&Proportion::Count(0), None, &mut rng).is_err());
    assert!(ds.split(&Proportion::Count(3), None, &mut rng).is_err());
}

#[test]
fn dataset_k_fold() {
    let ds = sample_dataset();
    let mut rng = StdRng::seed_from_u64(42);
    let folds = ds.k_fold(3, None, &mut rng).unwrap();
    assert_eq!(folds.len(), 3);
    for (train, test) in &folds {
        let train_actors = train.actors();
        let test_actors = test.actors();
        assert!(train_actors.is_disjoint(&test_actors));
    }
}

#[test]
fn dataset_k_fold_k_too_large_errors() {
    let ds = sample_dataset();
    let mut rng = StdRng::seed_from_u64(42);
    let error = ds.k_fold(4, None, &mut rng).unwrap_err();
    assert!(matches!(
        error,
        crate::Error::InvalidFoldCount { k: 4, actors: 3 }
    ));
    assert_eq!(ds.k_fold(3, None, &mut rng).unwrap().len(), 3);
}

#[test]
fn dataset_k_fold_k_one_errors() {
    let ds = sample_dataset();
    let mut rng = StdRng::seed_from_u64(42);
    assert!(ds.k_fold(1, None, &mut rng).is_err());
}

#[test]
fn dataset_metadata_empty() {
    let ds = sample_dataset();
    assert!(ds.metadata().is_empty());
}

#[test]
fn dataset_exclude_preserves_empty_metadata() {
    let ds = sample_dataset();
    let mut actors = BTreeSet::new();
    actors.insert(DiscreteScalar::I64(1));
    let excluded = ds
        .with_selection(&SelectionSet::Actors(actors), SelectionMode::Discard)
        .unwrap();
    assert!(excluded.metadata().is_empty());
}

#[test]
fn dataset_split_preserves_empty_metadata() {
    let ds = sample_dataset();
    let mut rng = StdRng::seed_from_u64(42);
    let (a, b) = ds.split(&Proportion::Count(1), None, &mut rng).unwrap();
    assert!(a.metadata().is_empty());
    assert!(b.metadata().is_empty());
}

#[test]
fn dataset_describe_concatenates_groups() {
    let ds = sample_dataset();
    let desc = ds.describe();
    assert_eq!(desc.num_samples(), ds.num_samples());
    let total_elements: usize = ds.iter().map(|(_, g)| g.len()).sum();
    assert_eq!(desc.num_intervals(), total_elements);
}

fn sample_predicted_dataset() -> Dataset<Individual<Annotated, Predicted>, Annotated, Predicted> {
    let config = Arc::new(
        CategoryConfig::new(
            vec!["approach".into(), "background".into(), "groom".into()],
            "background",
        )
        .unwrap(),
    );

    // Group 100: actors 1 (5 samples) and 2 (10 samples)
    // Group 200: actor 3 (3 samples)
    let mut group_trajs = BTreeMap::new();
    let mut g1 = BTreeMap::new();
    g1.insert(DiscreteScalar::I64(1), make_trajectory(0, 4));
    g1.insert(DiscreteScalar::I64(2), make_trajectory(0, 9));
    group_trajs.insert(DiscreteScalar::I64(100), g1);
    let mut g2 = BTreeMap::new();
    g2.insert(DiscreteScalar::I64(3), make_trajectory(0, 2));
    group_trajs.insert(DiscreteScalar::I64(200), g2);

    let ds = Dataset::<Individual>::from_trajectories(
        group_trajs,
        DiscreteDType::I64,
        DiscreteDType::I64,
    )
    .unwrap();

    let obs = IntervalTable::<Integer>::new(vec![], vec![])
        .unwrap()
        .with_column(
            "category",
            categorical_column_from_labels(config.dtype(), &[]),
        )
        .unwrap()
        .with_column("actor", i64_column(vec![]))
        .unwrap()
        .with_column("group", i64_column(vec![]))
        .unwrap();
    let annotated = ds.with_annotations(&obs, config).unwrap();

    let total = annotated.num_samples(); // 5 + 10 + 3 = 18
    let pred_config = Arc::new(
        CategoryConfig::new(
            vec!["approach".into(), "background".into(), "groom".into()],
            "background",
        )
        .unwrap(),
    );
    let y_proba = Array2::from_shape_fn((total, 3), |(_, j)| if j == 1 { 0.8 } else { 0.1 });
    let predicted = annotated
        .with_predictions(y_proba.into_shared(), pred_config)
        .unwrap();
    predicted.discretize(None).unwrap()
}

#[test]
fn dataset_predictions_fills_group_and_element_caches() {
    let ds = sample_predicted_dataset();
    assert!(ds.prediction_cache.get().is_none());
    for (_, group) in ds.iter() {
        assert!(group.prediction_cache.get().is_none());
        for (_, elem) in group.iter() {
            assert!(elem.prediction_cache.get().is_none());
        }
    }

    let _predictions = ds.predictions().unwrap();

    assert!(
        ds.prediction_cache.get().is_some(),
        "dataset prediction_cache was not filled by predictions()"
    );
    for (_, group) in ds.iter() {
        assert!(
            group.prediction_cache.get().is_some(),
            "group prediction_cache was not filled by dataset.predictions()"
        );
        for (_, elem) in group.iter() {
            assert!(
                elem.prediction_cache.get().is_some(),
                "element prediction_cache was not filled by dataset.predictions()"
            );
        }
    }
}

#[test]
fn dataset_with_selection_annotated_predicted_warms_both_caches() {
    let ds = sample_predicted_dataset();

    let _annotations = ds.annotations();
    let _predictions = ds.predictions().unwrap();
    assert!(ds.annotation_cache.get().is_some());
    assert!(ds.prediction_cache.get().is_some());

    // Select a subset of actors (keep actor 1 from group 100, drop 2 and 3).
    let mut actors = BTreeSet::new();
    actors.insert(DiscreteScalar::I64(1));
    actors.insert(DiscreteScalar::I64(3));
    let selected = ds
        .with_selection(&SelectionSet::Actors(actors), SelectionMode::Select)
        .unwrap();

    assert!(
        selected.annotation_cache.get().is_some(),
        "dataset annotation_cache should be warm after with_selection"
    );
    assert!(
        selected.prediction_cache.get().is_some(),
        "dataset prediction_cache should be warm after with_selection"
    );

    for (_, group) in selected.iter() {
        assert!(
            group.annotation_cache.get().is_some(),
            "group annotation_cache should be warm after with_selection"
        );
        assert!(
            group.prediction_cache.get().is_some(),
            "group prediction_cache should be warm after with_selection"
        );
        for (_, elem) in group.iter() {
            assert!(
                elem.annotation_cache.get().is_some(),
                "element annotation_cache should be warm after with_selection"
            );
            assert!(
                elem.prediction_cache.get().is_some(),
                "element prediction_cache should be warm after with_selection"
            );
        }
    }
}

#[test]
fn dataset_keyed_elements() {
    use crate::Id;
    use crate::element::{ElementIterable, Individual, make_trajectory};
    use columnar_store::DiscreteDType;

    let mut g1_trajs = std::collections::BTreeMap::new();
    g1_trajs.insert(Id::I64(1), make_trajectory(0, 4));
    let mut g2_trajs = std::collections::BTreeMap::new();
    g2_trajs.insert(Id::I64(2), make_trajectory(0, 9));

    let mut trajs = std::collections::BTreeMap::new();
    trajs.insert(Id::I64(100), g1_trajs);
    trajs.insert(Id::I64(200), g2_trajs);

    let dataset = crate::dataset::Dataset::<Individual>::from_trajectories(
        trajs,
        DiscreteDType::I64,
        DiscreteDType::I64,
    )
    .unwrap();

    let keyed: Vec<_> = dataset.keyed_elements();
    assert_eq!(keyed.len(), 2);
    let (gid0, key0, elem0) = &keyed[0];
    assert_eq!(*gid0, Some(&Id::I64(100)));
    assert_eq!(*key0, &Id::I64(1));
    assert_eq!(elem0.num_samples(), 5);

    let (gid1, key1, elem1) = &keyed[1];
    assert_eq!(*gid1, Some(&Id::I64(200)));
    assert_eq!(*key1, &Id::I64(2));
    assert_eq!(elem1.num_samples(), 10);
}
