use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use columnar_store::{DiscreteDType, DiscreteScalar};

use crate::Id;
use crate::annotation::{Annotated, categorical_column_from_labels, i64_column};
use crate::category_config::CategoryConfig;
use crate::element::{Dyad, HasMetadata, Individual, make_trajectory};
use crate::error::Error;
use crate::prediction::Predicted;
use crate::sample_description::Describable;
use crate::split::SelectionMode;

use super::Group;

use ndarray::Array2;
use tabular_intervals::{Integer, IntervalTable};

fn sample_individual_group() -> Group<Individual> {
    let mut elements = BTreeMap::new();
    elements.insert(
        DiscreteScalar::I64(1),
        Individual::new(make_trajectory(0, 4)),
    );
    elements.insert(
        DiscreteScalar::I64(2),
        Individual::new(make_trajectory(0, 9)),
    );
    elements.insert(
        DiscreteScalar::I64(3),
        Individual::new(make_trajectory(0, 2)),
    );
    Group::from_elements(elements, DiscreteDType::I64).unwrap()
}

#[test]
fn group_from_elements() {
    let group = sample_individual_group();
    assert_eq!(group.len(), 3);
}

#[test]
fn group_from_elements_empty_errors() {
    let elements: BTreeMap<Id, Individual> = BTreeMap::new();
    let result = Group::from_elements(elements, DiscreteDType::I64);
    assert!(result.is_err());
}

#[test]
fn group_len_and_is_empty() {
    let group = sample_individual_group();
    assert_eq!(group.len(), 3);
    assert!(!group.is_empty());
}

#[test]
fn group_get() {
    let group = sample_individual_group();
    assert!(group.get(&DiscreteScalar::I64(1)).is_some());
    assert!(group.get(&DiscreteScalar::I64(99)).is_none());
}

#[test]
fn group_iter_sorted_by_key() {
    let group = sample_individual_group();
    let keys: Vec<_> = group.iter().map(|(k, _)| k.clone()).collect();
    assert_eq!(
        keys,
        vec![
            DiscreteScalar::I64(1),
            DiscreteScalar::I64(2),
            DiscreteScalar::I64(3)
        ]
    );
}

#[test]
fn group_select_actors() {
    let group = sample_individual_group();
    let mut keep = BTreeSet::new();
    keep.insert(DiscreteScalar::I64(1));
    keep.insert(DiscreteScalar::I64(3));
    let selected = group.with_selection(&keep, SelectionMode::Select).unwrap();
    assert_eq!(selected.len(), 2);
    assert!(selected.get(&DiscreteScalar::I64(1)).is_some());
    assert!(selected.get(&DiscreteScalar::I64(2)).is_none());
    assert!(selected.get(&DiscreteScalar::I64(3)).is_some());
}

#[test]
fn group_select_actors_empty_errors() {
    let group = sample_individual_group();
    let keep = BTreeSet::new(); // keep nothing
    let result = group.with_selection(&keep, SelectionMode::Select);
    assert!(result.is_err());
}

#[test]
fn group_exclude_actors() {
    let group = sample_individual_group();
    let mut remove = BTreeSet::new();
    remove.insert(DiscreteScalar::I64(2));
    let excluded = group
        .with_selection(&remove, SelectionMode::Discard)
        .unwrap();
    assert_eq!(excluded.len(), 2);
    assert!(excluded.get(&DiscreteScalar::I64(2)).is_none());
}

#[test]
fn group_exclude_all_errors() {
    let group = sample_individual_group();
    let mut remove = BTreeSet::new();
    remove.insert(DiscreteScalar::I64(1));
    remove.insert(DiscreteScalar::I64(2));
    remove.insert(DiscreteScalar::I64(3));
    let result = group.with_selection(&remove, SelectionMode::Discard);
    assert!(result.is_err());
}

#[test]
fn a_selection_by_recipients_reads_both_ids_of_a_dyad() {
    let tracks = (1..=3).map(|id| (DiscreteScalar::I64(id), make_trajectory(0, 4)));
    let dyads = Group::<Dyad>::from_trajectories(tracks.collect(), DiscreteDType::I64).unwrap();
    let ids = |ids: &[i64]| ids.iter().copied().map(DiscreteScalar::I64).collect();
    let given: BTreeSet<Id> = ids(&[1, 2]);
    let pairs = |mode| -> Vec<(Id, Id)> {
        let selected = dyads.with_selection(&given, mode).unwrap();
        selected.iter().map(|(key, _)| key.clone()).collect()
    };
    let expected = [(1, 2), (2, 1)].map(|(a, r)| (DiscreteScalar::I64(a), DiscreteScalar::I64(r)));
    assert_eq!(pairs(SelectionMode::SelectDyads), expected);

    let emptied = dyads.with_selection(&given, SelectionMode::DiscardDyads);
    assert!(matches!(emptied, Err(Error::EmptySelection { .. })));
    for mode in [SelectionMode::SelectDyads, SelectionMode::DiscardDyads] {
        let refused = sample_individual_group().with_selection(&given, mode);
        assert!(matches!(refused, Err(Error::SelectionNotDyadic)));
    }
}

#[test]
fn group_metadata_empty() {
    use crate::element::HasMetadataExt;
    let group = sample_individual_group();
    assert!(group.metadata().is_empty());
}

#[test]
fn group_metadata_from_trajectories_empty() {
    use crate::element::HasMetadataExt;
    let mut trajectories = BTreeMap::new();
    trajectories.insert(DiscreteScalar::I64(1), make_trajectory(0, 4));
    let group = Group::<Individual>::from_trajectories(trajectories, DiscreteDType::I64).unwrap();
    assert!(group.metadata().is_empty());
}

#[test]
fn group_select_actors_preserves_empty_metadata() {
    use crate::element::HasMetadataExt;
    let group = sample_individual_group();
    let mut keep = BTreeSet::new();
    keep.insert(DiscreteScalar::I64(1));
    let selected = group.with_selection(&keep, SelectionMode::Select).unwrap();
    assert!(selected.metadata().is_empty());
}

#[test]
fn group_exclude_actors_preserves_empty_metadata() {
    use crate::element::HasMetadataExt;
    let group = sample_individual_group();
    let mut remove = BTreeSet::new();
    remove.insert(DiscreteScalar::I64(2));
    let excluded = group
        .with_selection(&remove, SelectionMode::Discard)
        .unwrap();
    assert!(excluded.metadata().is_empty());
}

#[test]
fn group_describe_one_interval_per_element() {
    let group = sample_individual_group();
    let desc = group.describe();
    assert_eq!(desc.num_intervals(), group.len());
    assert_eq!(desc.num_samples(), group.num_samples());
    for w in desc.intervals().windows(2) {
        assert_eq!(w[1].global_start, w[0].global_start + w[0].len);
    }
}

fn sample_predicted_individual_group()
-> Group<Individual<Annotated, Predicted>, Annotated, Predicted> {
    let config = Arc::new(
        CategoryConfig::new(
            vec!["approach".into(), "background".into(), "groom".into()],
            "background",
        )
        .unwrap(),
    );
    let mut trajs = BTreeMap::new();
    trajs.insert(DiscreteScalar::I64(1), make_trajectory(0, 4)); // 5 samples
    trajs.insert(DiscreteScalar::I64(2), make_trajectory(0, 9)); // 10 samples
    let group = Group::<Individual>::from_trajectories(trajs, DiscreteDType::I64).unwrap();

    let obs = IntervalTable::<Integer>::new(vec![], vec![])
        .unwrap()
        .with_column(
            "category",
            categorical_column_from_labels(config.dtype(), &[]),
        )
        .unwrap()
        .with_column("actor", i64_column(vec![]))
        .unwrap();
    let annotated = group.with_annotations(&obs, config).unwrap();

    let pred_config = Arc::new(
        CategoryConfig::new(
            vec!["approach".into(), "background".into(), "groom".into()],
            "background",
        )
        .unwrap(),
    );
    let y_proba = Array2::from_shape_fn((15, 3), |(_, j)| if j == 1 { 0.8 } else { 0.1 });
    let predicted = annotated
        .with_predictions(y_proba.into_shared(), pred_config)
        .unwrap();
    predicted.discretize(None).unwrap()
}

fn sample_predicted_dyad_group() -> Group<Dyad<Annotated, Predicted>, Annotated, Predicted> {
    let config = Arc::new(
        CategoryConfig::new(
            vec!["approach".into(), "background".into(), "groom".into()],
            "background",
        )
        .unwrap(),
    );
    let mut trajs = BTreeMap::new();
    trajs.insert(DiscreteScalar::I64(1), make_trajectory(0, 9));
    trajs.insert(DiscreteScalar::I64(2), make_trajectory(0, 9));
    let group = Group::<Dyad>::from_trajectories(trajs, DiscreteDType::I64).unwrap();

    let obs = IntervalTable::<Integer>::new(vec![], vec![])
        .unwrap()
        .with_column(
            "category",
            categorical_column_from_labels(config.dtype(), &[]),
        )
        .unwrap()
        .with_column("actor", i64_column(vec![]))
        .unwrap()
        .with_column("recipient", i64_column(vec![]))
        .unwrap();
    let annotated = group.with_annotations(&obs, config).unwrap();

    let total = annotated.num_samples();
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
fn group_predictions_fills_element_caches() {
    use crate::prediction::HasPredictions;
    let group = sample_predicted_individual_group();
    for (_, elem) in group.iter() {
        assert!(elem.prediction_cache.get().is_none());
    }
    let _predictions = group.predictions().unwrap();
    for (_, elem) in group.iter() {
        assert!(
            elem.prediction_cache.get().is_some(),
            "element prediction_cache was not filled by group.predictions()"
        );
    }
}

#[test]
fn group_predictions_fills_element_caches_dyad() {
    use crate::prediction::HasPredictions;
    let group = sample_predicted_dyad_group();
    for (_, elem) in group.iter() {
        assert!(elem.prediction_cache.get().is_none());
    }
    let _predictions = group.predictions().unwrap();
    for (_, elem) in group.iter() {
        assert!(
            elem.prediction_cache.get().is_some(),
            "dyad element prediction_cache was not filled by group.predictions()"
        );
    }
}

/// Fill every confusion slot on a scored group.
fn warm_confusion_matrices(group: &Group<Individual<Annotated, Predicted>, Annotated, Predicted>) {
    let _ = group.confusion_timestamps(&[]).unwrap();
    let _ = group.confusion_annotations(&[]).unwrap();
    let _ = group.confusion_predictions(&[]).unwrap();
}

fn assert_confusion_slots_are_empty(cache: &crate::scoring::ConfusionCache, label: &str) {
    assert!(
        cache.timestamps().get().is_none(),
        "{label} kept a stale timestamp matrix"
    );
    assert!(
        cache.intervals(true).get().is_none(),
        "{label} kept a stale annotation matrix"
    );
    assert!(
        cache.intervals(false).get().is_none(),
        "{label} kept a stale prediction matrix"
    );
}

#[test]
fn discretize_invalidates_prediction_caches() {
    use crate::prediction::HasPredictions;
    let group = sample_predicted_individual_group();
    let _predictions = group.predictions().unwrap();
    assert!(group.prediction_cache.get().is_some());
    warm_confusion_matrices(&group);
    assert!(group.confusion_cache.timestamps().get().is_some());

    let rediscretized = group.discretize(None).unwrap();
    assert!(
        rediscretized.prediction_cache.get().is_none(),
        "group prediction_cache should be empty after discretize()"
    );
    assert_confusion_slots_are_empty(&rediscretized.confusion_cache, "the discretized group");
    for (_, elem) in rediscretized.iter() {
        assert!(
            elem.prediction_cache.get().is_none(),
            "element prediction_cache should be empty after discretize()"
        );
        assert_confusion_slots_are_empty(&elem.confusion_cache, "a discretized element");
    }
}

#[test]
fn smooth_invalidates_prediction_caches() {
    use crate::prediction::HasPredictions;
    use postural_features::window::Aggregation;

    let group = sample_predicted_individual_group();
    let _predictions = group.predictions().unwrap();
    assert!(group.prediction_cache.get().is_some());
    warm_confusion_matrices(&group);
    assert!(group.confusion_cache.timestamps().get().is_some());

    let smoothed = group.smooth(3, Aggregation::Mean).unwrap();
    assert!(
        smoothed.prediction_cache.get().is_none(),
        "group prediction_cache should be empty after smooth()"
    );
    assert_confusion_slots_are_empty(&smoothed.confusion_cache, "the smoothed group");
    for (_, elem) in smoothed.iter() {
        assert!(
            elem.prediction_cache.get().is_none(),
            "element prediction_cache should be empty after smooth()"
        );
        assert_confusion_slots_are_empty(&elem.confusion_cache, "a smoothed element");
    }
}

#[test]
fn with_selection_annotated_predicted_warms_both_caches() {
    use crate::annotation::HasAnnotations;
    use crate::prediction::HasPredictions;
    let group = sample_predicted_individual_group();

    let _annotations = group.annotations();
    let _predictions = group.predictions().unwrap();
    assert!(group.annotation_cache.get().is_some());
    assert!(group.prediction_cache.get().is_some());

    let mut keep = BTreeSet::new();
    keep.insert(DiscreteScalar::I64(1));
    let selected = group.with_selection(&keep, SelectionMode::Select).unwrap();

    assert!(
        selected.annotation_cache.get().is_some(),
        "annotation_cache should be warm after with_selection on Annotated+Predicted group"
    );
    assert!(
        selected.prediction_cache.get().is_some(),
        "prediction_cache should be warm after with_selection on Annotated+Predicted group"
    );

    for (_, elem) in selected.iter() {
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

#[test]
fn with_selection_raw_predicted_warms_prediction_cache() {
    use crate::prediction::HasPredictions;
    let mut trajs = BTreeMap::new();
    trajs.insert(DiscreteScalar::I64(1), make_trajectory(0, 4)); // 5 samples
    trajs.insert(DiscreteScalar::I64(2), make_trajectory(0, 9)); // 10 samples
    trajs.insert(DiscreteScalar::I64(3), make_trajectory(0, 2)); // 3 samples
    let raw_group = Group::<Individual>::from_trajectories(trajs, DiscreteDType::I64).unwrap();

    let pred_config = Arc::new(
        CategoryConfig::new(
            vec!["approach".into(), "background".into(), "groom".into()],
            "background",
        )
        .unwrap(),
    );
    let total = raw_group.num_samples(); // 18
    let y_proba = Array2::from_shape_fn((total, 3), |(_, j)| if j == 1 { 0.8 } else { 0.1 });
    let predicted = raw_group
        .with_predictions(y_proba.into_shared(), pred_config)
        .unwrap();
    let group = predicted.discretize(None).unwrap();

    let _predictions = group.predictions().unwrap();
    assert!(group.prediction_cache.get().is_some());

    let mut keep = BTreeSet::new();
    keep.insert(DiscreteScalar::I64(1));
    keep.insert(DiscreteScalar::I64(3));
    let selected = group.with_selection(&keep, SelectionMode::Select).unwrap();

    assert!(
        selected.prediction_cache.get().is_some(),
        "prediction_cache should be warm after with_selection on Raw+Predicted group"
    );
    for (_, elem) in selected.iter() {
        assert!(
            elem.prediction_cache.get().is_some(),
            "element prediction_cache should be warm after with_selection on Raw+Predicted group"
        );
    }

    let _unit: () = selected.annotation_cache;
}

#[test]
fn group_individuals_individual_container_equals_actors() {
    let group = sample_individual_group();
    let actors = group.actors();
    let individuals = group.individuals();
    assert_eq!(individuals, actors);
}

fn sample_dyad_group() -> Group<crate::element::Dyad> {
    let mut trajectories = BTreeMap::new();
    trajectories.insert(DiscreteScalar::I64(1), make_trajectory(0, 4));
    trajectories.insert(DiscreteScalar::I64(2), make_trajectory(0, 4));
    trajectories.insert(DiscreteScalar::I64(3), make_trajectory(0, 4));
    Group::<crate::element::Dyad>::from_trajectories(trajectories, DiscreteDType::I64).unwrap()
}

#[test]
fn group_individuals_dyad_equals_union_of_actors_and_recipients() {
    let group = sample_dyad_group();
    let actors = group.actors();
    let individuals = group.individuals();
    // With 3 actors, all appear as both actor and recipient, so
    // individuals == actors.
    assert_eq!(individuals, actors);
    assert_eq!(individuals.len(), 3);
}

#[test]
fn group_individuals_dyad_with_recipient_only_individual() {
    // Manually build a dyad group where actor 99 appears only as a recipient.
    // Key (1, 99): actor=1, recipient=99.
    let mut elements = BTreeMap::new();
    elements.insert(
        (DiscreteScalar::I64(1), DiscreteScalar::I64(99)),
        Dyad::new(make_trajectory(0, 4), make_trajectory(0, 4)),
    );
    let group = Group::from_elements(elements, DiscreteDType::I64).unwrap();

    let actors = group.actors();
    let individuals = group.individuals();

    assert_eq!(actors.len(), 1);
    assert!(actors.contains(&DiscreteScalar::I64(1)));
    assert!(!actors.contains(&DiscreteScalar::I64(99)));

    assert_eq!(individuals.len(), 2);
    assert!(individuals.contains(&DiscreteScalar::I64(1)));
    assert!(individuals.contains(&DiscreteScalar::I64(99)));

    assert!(actors.len() < individuals.len());
}

#[test]
fn group_keyed_elements() {
    use crate::Id;
    use crate::element::{ElementIterable, Individual, make_trajectory};
    use columnar_store::DiscreteDType;

    let mut trajs = std::collections::BTreeMap::new();
    trajs.insert(Id::I64(1), make_trajectory(0, 4));
    trajs.insert(Id::I64(2), make_trajectory(0, 9));
    let group =
        crate::group::Group::<Individual>::from_trajectories(trajs, DiscreteDType::I64).unwrap();

    let keyed: Vec<_> = group.keyed_elements();
    assert_eq!(keyed.len(), 2);
    let (gid0, key0, elem0) = &keyed[0];
    assert!(gid0.is_none());
    assert_eq!(*key0, &Id::I64(1));
    assert_eq!(elem0.num_samples(), 5);

    let (gid1, key1, elem1) = &keyed[1];
    assert!(gid1.is_none());
    assert_eq!(*key1, &Id::I64(2));
    assert_eq!(elem1.num_samples(), 10);
}
