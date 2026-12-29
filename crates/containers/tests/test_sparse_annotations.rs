//! Annotating with unlabeled gaps, on every kind of element and container.

mod common;

use std::collections::BTreeMap;
use std::sync::Arc;

use columnar_store::DiscreteDType;
use common::codes;
use containers::*;
use ndarray::Array2;
use rand::SeedableRng;
use rand::rngs::StdRng;
use tabular_intervals::{Integer, IntervalTable};

const APPROACH: u8 = 0;
const BACKGROUND: u8 = 1;
const GROOM: u8 = 2;

/// Actors 1 and 2 of group 100 share the timestamps 0 to 9. Actor 3 shares
/// none with them.
fn trajectories() -> BTreeMap<Id, trajectory::TrajectoryView<trajectory::Quantized>> {
    BTreeMap::from([
        (Id::I64(1), common::make_trajectory(0, 9)),
        (Id::I64(2), common::make_trajectory(0, 9)),
        (Id::I64(3), common::make_trajectory(40, 45)),
    ])
}

/// `intervals` of the element that `identity` names.
fn table_of_one(
    config: &CategoryConfig,
    intervals: &[(i64, i64, &str)],
    identity: &[(&str, i64)],
) -> IntervalTable<Integer> {
    let identity: Vec<_> = identity
        .iter()
        .map(|&(name, id)| (name, vec![id; intervals.len()]))
        .collect();
    common::labeled_intervals(config.dtype(), intervals, &identity)
}

/// Explicit background next to unlabeled time, and intervals that are out of
/// range or belong to others.
fn intervals(config: &CategoryConfig, identity: &[(&str, i64)]) -> IntervalTable<Integer> {
    let intervals = [
        (-3, -1, "groom"),
        (2, 3, "approach"),
        (4, 5, "background"),
        (8, 12, "groom"),
    ];
    table_of_one(config, &intervals, identity)
}

/// The ten samples an annotated actor or pair shows under each kind of gap.
fn expected(gaps: Gaps) -> Vec<Option<u8>> {
    let gap = match gaps {
        Gaps::Background => Some(BACKGROUND),
        Gaps::Unlabeled => None,
    };
    let (approach, background, groom) = (Some(APPROACH), Some(BACKGROUND), Some(GROOM));
    vec![
        gap, gap, approach, approach, background, background, gap, gap, groom, groom,
    ]
}

/// The rows [`common::rows`] gives for `intervals` of the element that
/// `identity` names.
fn rows_of_one(intervals: &[(i64, i64, u8)], identity: &[(&str, i64)]) -> Vec<String> {
    let identity: String = identity
        .iter()
        .map(|(name, id)| format!(" {name} {id}"))
        .collect();
    intervals
        .iter()
        .map(|(start, stop, code)| format!("[{start}, {stop}]{identity} category {code}"))
        .collect()
}

/// Run `$body` for an element, a group and a dataset of both element types.
/// `$identity` holds the identity columns of its annotations.
macro_rules! for_each_container {
    (|$container:ident, $identity:ident| $body:block) => {{
        let id = DiscreteDType::I64;
        let individuals = Group::<Individual>::from_trajectories(trajectories(), id.clone());
        let dyads = Group::<Dyad>::from_trajectories(trajectories(), id.clone());
        let of_group = || BTreeMap::from([(Id::I64(100), trajectories())]);
        {
            let $container = Individual::new(common::make_trajectory(0, 9));
            let $identity: [(&str, i64); 0] = [];
            $body
        }
        {
            let one = common::make_trajectory(0, 9);
            let $container = Dyad::new(one.clone(), one);
            let $identity: [(&str, i64); 0] = [];
            $body
        }
        {
            let $container = individuals.unwrap();
            let $identity = [("actor", 1)];
            $body
        }
        {
            let $container = dyads.unwrap();
            let $identity = [("actor", 1), ("recipient", 2)];
            $body
        }
        {
            let $container =
                Dataset::<Individual>::from_trajectories(of_group(), id.clone(), id.clone())
                    .unwrap();
            let $identity = [("group", 100), ("actor", 1)];
            $body
        }
        {
            let $container =
                Dataset::<Dyad>::from_trajectories(of_group(), id.clone(), id.clone()).unwrap();
            let $identity = [("group", 100), ("actor", 1), ("recipient", 2)];
            $body
        }
    }};
}

#[test]
fn gaps_are_background_or_unlabeled() {
    let config = common::sample_category_config();
    for_each_container!(|container, identity| {
        let table = intervals(&config, &identity);
        for gaps in [Gaps::Background, Gaps::Unlabeled] {
            let annotated = container
                .with_annotations_and_gaps(&table, config.clone(), gaps)
                .unwrap();
            let labels = codes(annotated.y());
            // The annotated actor or pair sorts first in its container.
            assert_eq!(labels[..10], expected(gaps));
            let rest = match gaps {
                Gaps::Background => Some(BACKGROUND),
                Gaps::Unlabeled => None,
            };
            assert!(labels[10..].iter().all(|&code| code == rest));
            assert_eq!(annotated.y().is_sparse(), gaps == Gaps::Unlabeled);
            assert_eq!(annotated.category_config(), &config);
        }

        let default = container.with_annotations(&table, config.clone()).unwrap();
        assert_eq!(codes(default.y())[..10], expected(Gaps::Background));
        assert!(!default.y().is_sparse());

        let sparse = container
            .with_annotations_and_gaps(&table, config.clone(), Gaps::Unlabeled)
            .unwrap();
        assert_eq!(
            common::rows(sparse.annotations()),
            rows_of_one(
                &[(2, 3, APPROACH), (4, 5, BACKGROUND), (8, 9, GROOM)],
                &identity
            )
        );
    });
}

#[test]
fn a_new_annotation_replaces_every_earlier_one() {
    let config = common::sample_category_config();
    // The same names in another order, and one name more.
    let names = ["groom", "background", "approach", "chase"].map(String::from);
    let other = Arc::new(CategoryConfig::new(names.to_vec(), "background").unwrap());
    for_each_container!(|container, identity| {
        let annotate = |config: &Arc<CategoryConfig>, gaps| {
            container
                .with_annotations_and_gaps(&intervals(config, &identity), config.clone(), gaps)
                .unwrap()
        };
        for (first, first_gaps) in [
            (&config, Gaps::Background),
            (&config, Gaps::Unlabeled),
            (&other, Gaps::Background),
            (&other, Gaps::Unlabeled),
        ] {
            let earlier = annotate(first, first_gaps);
            // Read the caches, which must not reach the next container.
            let _ = earlier.annotations();
            for (second, gaps) in [
                (&config, Gaps::Background),
                (&config, Gaps::Unlabeled),
                (&other, Gaps::Unlabeled),
            ] {
                let table = intervals(second, &identity);
                let again = earlier
                    .with_annotations_and_gaps(&table, second.clone(), gaps)
                    .unwrap();
                let direct = annotate(second, gaps);
                assert_eq!(codes(again.y()), codes(direct.y()));
                assert_eq!(again.y().is_sparse(), direct.y().is_sparse());
                assert_eq!(again.category_config(), second);
                assert_eq!(
                    common::rows(again.annotations()),
                    common::rows(direct.annotations())
                );
            }
        }
    });
}

#[test]
fn annotating_keeps_the_predictions() {
    let config = common::sample_category_config();
    for_each_container!(|container, identity| {
        let n = container.num_samples();
        let proba = Array2::from_shape_fn(
            (n, 3),
            |(row, column)| {
                if row % 3 == column { 0.8 } else { 0.1 }
            },
        );
        let predicted = container
            .with_predictions(proba.clone().into_shared(), config.clone())
            .unwrap()
            .discretize(None)
            .unwrap();
        let table = intervals(&config, &identity);
        let sparse = predicted
            .with_annotations_and_gaps(&table, config.clone(), Gaps::Unlabeled)
            .unwrap();
        let dense = sparse.with_annotations(&table, config.clone()).unwrap();
        for annotated in [&sparse, &dense] {
            assert_eq!(annotated.y_proba().to_array(), proba.clone().into_dyn());
            let predicted = annotated.y_pred().unwrap().codes_to_vec().unwrap();
            assert_eq!(predicted, (0..n).map(|i| (i % 3) as u8).collect::<Vec<_>>());
        }
        assert_eq!(codes(sparse.y())[..10], expected(Gaps::Unlabeled));
        assert_eq!(codes(dense.y())[..10], expected(Gaps::Background));
    });
}

#[test]
fn unlabeled_time_leaves_room_for_255_categories() {
    let config_of = |n: usize| {
        let names: Vec<String> = (0..n).map(|i| format!("category {i}")).collect();
        Arc::new(CategoryConfig::new(names, "category 0").unwrap())
    };
    for_each_container!(|container, identity| {
        let config = config_of(255);
        let table = table_of_one(&config, &[(1, 2, "category 254")], &identity);
        let sparse = container
            .with_annotations_and_gaps(&table, config, Gaps::Unlabeled)
            .unwrap();
        assert_eq!(codes(sparse.y())[..4], [None, Some(254), Some(254), None]);
        assert_eq!(
            common::rows(sparse.annotations()),
            rows_of_one(&[(1, 2, 254)], &identity)
        );

        let config = config_of(256);
        let table = table_of_one(&config, &[(1, 2, "category 255")], &identity);
        let refused = container
            .with_annotations_and_gaps(&table, config.clone(), Gaps::Unlabeled)
            .unwrap_err();
        assert!(matches!(
            refused,
            Error::TooManyCategoriesForUnlabeled { count: 256 }
        ));
        let message = refused.to_string();
        assert!(message.contains("at most 255 categories"), "{message}");
        let dense = container.with_annotations(&table, config).unwrap();
        assert_eq!(
            codes(dense.y())[..4],
            [Some(0), Some(255), Some(255), Some(0)]
        );
    });
}

#[test]
fn a_selection_can_be_annotated_with_the_table_of_all() {
    let config = common::sample_category_config();
    let id = DiscreteDType::I64;
    let groups = BTreeMap::from([
        (Id::I64(100), trajectories()),
        (Id::I64(200), trajectories()),
    ]);
    let dataset = Dataset::<Dyad>::from_trajectories(groups, id.clone(), id).unwrap();
    let of_all = |group| intervals(&config, &[("group", group), ("actor", 1), ("recipient", 2)]);
    let earlier = dataset
        .with_annotations(&of_all(100), config.clone())
        .unwrap();
    let chosen = SelectionSet::Specific([(Id::I64(200), Id::I64(1))].into());
    let selected = earlier
        .with_selection(&chosen, SelectionMode::Select)
        .unwrap();
    for (group, shown) in [(200, expected(Gaps::Unlabeled)), (100, vec![None; 10])] {
        let sparse = selected
            .with_annotations_and_gaps(&of_all(group), config.clone(), Gaps::Unlabeled)
            .unwrap();
        assert_eq!(codes(sparse.y()), shown);
    }
}

#[test]
fn an_element_without_timestamps_has_no_labels() {
    let config = common::sample_category_config();
    let apart = Dyad::new(
        common::make_trajectory(0, 9),
        common::make_trajectory(40, 45),
    );
    let sparse = apart
        .with_annotations_and_gaps(&intervals(&config, &[]), config, Gaps::Unlabeled)
        .unwrap();
    assert!(sparse.y().is_empty());
    assert!(sparse.y().is_sparse());
    assert!(sparse.annotations().is_empty());
    assert_eq!(sparse.describe().num_intervals(), 0);
}

#[test]
fn a_category_can_have_the_name_unlabeled() {
    let names = ["unlabeled", "background"].map(String::from);
    let config = Arc::new(CategoryConfig::new(names.to_vec(), "background").unwrap());
    for_each_container!(|container, identity| {
        let table = table_of_one(&config, &[(1, 2, "unlabeled")], &identity);
        let sparse = container
            .with_annotations_and_gaps(&table, config.clone(), Gaps::Unlabeled)
            .unwrap();
        assert_eq!(codes(sparse.y())[..4], [None, Some(0), Some(0), None]);
        assert_eq!(sparse.category_config().decode(0).unwrap(), "unlabeled");
        assert_eq!(
            common::rows(sparse.annotations()),
            rows_of_one(&[(1, 2, 0)], &identity)
        );
        let counts = sparse.describe().samples_per_category().unwrap();
        assert_eq!(counts, BTreeMap::from([(0, 2)]));
    });
}

/// Compare a sparse dataset with one that shows the category "undefined" in
/// place of unlabeled time.
macro_rules! assert_unlabeled_time_does_not_count {
    ($element:ident) => {{
        let config_of = |names: &[&str]| {
            let names = names.iter().map(|name| name.to_string()).collect();
            Arc::new(CategoryConfig::new(names, "background").unwrap())
        };
        let labeled = config_of(&["approach", "background", "groom"]);
        let defined = config_of(&["approach", "background", "groom", "undefined"]);
        // The same categories, and another order with a category of its own.
        let predicted = [
            labeled.clone(),
            config_of(&["groom", "background", "chase"]),
        ];
        let id = DiscreteDType::I64;
        let mut without_samples = 0;
        for seed in 0..12 {
            let mut rng = StdRng::seed_from_u64(seed);
            let groups = common::random_groups(&mut rng);
            let dataset =
                Dataset::<$element>::from_trajectories(groups, id.clone(), id.clone()).unwrap();

            // One interval per sample, of the labeled samples and of all.
            let elements = common::random_codes(&mut rng, &dataset, 4);
            without_samples += elements.iter().filter(|(_, _, c)| c.is_empty()).count();
            let sparse = dataset
                .with_annotations_and_gaps(
                    &common::table_of_codes(&labeled, &elements),
                    labeled.clone(),
                    Gaps::Unlabeled,
                )
                .unwrap();
            let dense = dataset
                .with_annotations(
                    &common::table_of_codes(&defined, &elements),
                    defined.clone(),
                )
                .unwrap();

            let shown = common::random_runs(&mut rng, dataset.num_samples(), 3);
            let proba = Array2::from_shape_fn((shown.len(), 3), |(row, column)| {
                if shown[row] as usize == column {
                    0.8
                } else {
                    0.1
                }
            })
            .into_shared();
            let config = &predicted[seed as usize % 2];
            macro_rules! predict {
                ($dataset:expr) => {
                    $dataset
                        .with_predictions(proba.clone(), config.clone())
                        .unwrap()
                        .discretize(None)
                        .unwrap()
                };
            }
            let (sparse, dense) = (predict!(sparse), predict!(dense));
            for ignored in [&[][..], &["groom"], &["approach", "background", "groom"]] {
                let ignored: Vec<String> = ignored.iter().map(|name| name.to_string()).collect();
                let with_undefined = [&ignored[..], &["undefined".to_string()]].concat();
                macro_rules! assert_equal_matrices {
                    ($a:expr, $b:expr) => {
                        // The second read comes from the cache.
                        for _ in 0..2 {
                            assert_eq!(
                                $a.confusion_timestamps(&ignored).unwrap(),
                                $b.confusion_timestamps(&with_undefined).unwrap()
                            );
                            assert_eq!(
                                $a.confusion_annotations(&ignored).unwrap(),
                                $b.confusion_annotations(&with_undefined).unwrap()
                            );
                            assert_eq!(
                                $a.confusion_predictions(&ignored).unwrap(),
                                $b.confusion_predictions(&with_undefined).unwrap()
                            );
                        }
                    };
                }
                assert_equal_matrices!(sparse, dense);
                for ((_, a), (_, b)) in sparse.iter().zip(dense.iter()) {
                    assert_equal_matrices!(a, b);
                }
                for (a, b) in sparse.elements().into_iter().zip(dense.elements()) {
                    assert_equal_matrices!(a, b);
                }
            }
        }
        assert!(without_samples > 0);
    }};
}

#[test]
fn unlabeled_time_does_not_count_for_individuals() {
    assert_unlabeled_time_does_not_count!(Individual);
}

#[test]
fn unlabeled_time_does_not_count_for_dyads() {
    assert_unlabeled_time_does_not_count!(Dyad);
}
