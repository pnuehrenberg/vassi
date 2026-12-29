//! Dyads whose trajectories share no timestamps, inside groups and datasets.
//!
//! Such a dyad has no samples. Every test compares a container that holds some
//! with the same container without them.

mod common;

use std::collections::{BTreeMap, BTreeSet};

use columnar_store::{DiscreteDType, I64, TypedKey};
use containers::*;
use ndarray::{Array2, ArrayView2};
use rand::SeedableRng;
use rand::rngs::StdRng;
use tabular_intervals::{Integer, IntervalTable};

type Annotations = IntervalTable<Integer>;
type Trajectories = BTreeMap<Id, trajectory::TrajectoryView<trajectory::Quantized>>;

/// An actor id with its first and last timestamp.
type Track = (i64, i64, i64);

const NO_RNG: Option<&mut StdRng> = None;

/// Tracked together: every pair of these shares timestamps.
const TOGETHER: [Track; 3] = [(2, 3, 12), (4, 3, 12), (6, 5, 15)];

/// Actors that share no timestamp with anyone, named by where their pairs sort.
const ALONE: [(&str, &[Track]); 5] = [
    ("first", &[(1, 40, 45)]),
    ("middle", &[(3, 40, 45)]),
    ("last", &[(7, 40, 45)]),
    ("two in a row", &[(3, 40, 45), (5, 50, 55)]),
    (
        "everywhere",
        &[(1, 40, 45), (3, 50, 55), (5, 0, 2), (7, 60, 65)],
    ),
];

fn trajectories(actors: &[Track]) -> Trajectories {
    actors
        .iter()
        .map(|&(id, start, stop)| {
            let position = vec![(id * id) as f64, 0.0];
            (
                Id::I64(id),
                common::make_kp_trajectory(start, stop, position),
            )
        })
        .collect()
}

fn with_alone(alone: &[Track]) -> Trajectories {
    trajectories(&[&TOGETHER, alone].concat())
}

fn group(actors: Trajectories) -> Group<Dyad> {
    Group::<Dyad>::from_trajectories(actors, DiscreteDType::I64).expect("group")
}

fn dataset(groups: Vec<(i64, Trajectories)>) -> Dataset<Dyad> {
    let groups = groups
        .into_iter()
        .map(|(id, actors)| (Id::I64(id), actors))
        .collect();
    Dataset::<Dyad>::from_trajectories(groups, DiscreteDType::I64, DiscreteDType::I64)
        .expect("dataset")
}

/// Intervals for every ordered pair of actors 1 to 7, in the given groups.
///
/// Both ends of a pair's timestamps stay background, so neighboring pairs meet
/// in the same category. The interval at 0 names a timestamp an empty
/// trajectory view reports as its start.
fn labels(groups: Option<&[i64]>) -> Annotations {
    let mut intervals = vec![];
    let (mut group_ids, mut actors, mut recipients) = (vec![], vec![], vec![]);
    for &group in groups.unwrap_or(&[0]) {
        for actor in 1..=7 {
            for recipient in (1..=7).filter(|&r| r != actor) {
                let shift = (actor + recipient) % 3;
                for interval in [
                    (0, 0, "groom"),
                    (5 + shift, 6 + shift, "approach"),
                    (9 + shift, 9 + shift, "groom"),
                    (41, 52, "approach"),
                ] {
                    intervals.push(interval);
                    group_ids.push(group);
                    actors.push(actor);
                    recipients.push(recipient);
                }
            }
        }
    }
    let mut identity = vec![("actor", actors), ("recipient", recipients)];
    if groups.is_some() {
        identity.push(("group", group_ids));
    }
    let config = common::sample_category_config();
    common::labeled_intervals(config.dtype(), &intervals, &identity)
}

/// One probability row per sample, set by the sample's timestamp and pair.
fn probabilities<A: AnnotationState, P: PredictionState>(
    container: &impl ElementIterable<Dyad<A, P>>,
) -> Array2<f64> {
    let mut rows = Vec::new();
    for (_, (actor, recipient), dyad) in container.keyed_elements() {
        let (Id::I64(actor), Id::I64(recipient)) = (actor, recipient) else {
            unreachable!("integer ids");
        };
        for timestamp in dyad.trajectory().timestamps().iter() {
            let peak = (timestamp as i64 / 3 + actor + recipient / 2) % 3;
            rows.extend((0..3).map(|category| {
                let distance = (category - peak).abs() as f64;
                0.6 - 0.2 * distance + 0.01 * (timestamp + *actor as f64)
            }));
        }
    }
    Array2::from_shape_vec((rows.len() / 3, 3), rows).expect("three columns")
}

fn codes(n: usize, code_at: impl Fn(usize) -> Option<u8>) -> Vec<u8> {
    (0..n).map(|i| code_at(i).expect("row")).collect()
}

fn intervals(description: &SampleDescription) -> Vec<(usize, usize, Option<u8>)> {
    description
        .intervals()
        .iter()
        .map(|interval| (interval.global_start, interval.len, interval.category_code))
        .collect()
}

/// A container with empty dyads and the same container without them.
struct Case<C> {
    name: &'static str,
    with: C,
    without: C,
}

impl<C> Case<C> {
    fn map<D>(self, step: impl Fn(&C) -> D) -> Case<D> {
        Case {
            name: self.name,
            with: step(&self.with),
            without: step(&self.without),
        }
    }
}

fn groups() -> impl Iterator<Item = Case<Group<Dyad>>> {
    ALONE.into_iter().map(|(name, alone)| Case {
        name,
        with: group(with_alone(alone)),
        without: group(trajectories(&TOGETHER)),
    })
}

/// Group 2 holds empty dyads only.
fn datasets() -> impl Iterator<Item = Case<Dataset<Dyad>>> {
    ALONE.into_iter().map(|(name, alone)| Case {
        name,
        with: dataset(vec![
            (1, with_alone(alone)),
            (2, trajectories(&[(1, 40, 45), (3, 50, 55)])),
            (3, with_alone(alone)),
        ]),
        without: dataset(vec![
            (1, trajectories(&TOGETHER)),
            (3, trajectories(&TOGETHER)),
        ]),
    })
}

fn annotated_groups() -> impl Iterator<Item = Case<Group<Dyad<Annotated>, Annotated>>> {
    let labels = labels(None);
    groups().map(move |case| {
        case.map(|raw| {
            raw.with_annotations(&labels, common::sample_category_config())
                .expect("annotate")
        })
    })
}

fn annotated_datasets() -> impl Iterator<Item = Case<Dataset<Dyad<Annotated>, Annotated>>> {
    let labels = labels(Some(&[1, 2, 3]));
    datasets().map(move |case| {
        case.map(|raw| {
            raw.with_annotations(&labels, common::sample_category_config())
                .expect("annotate")
        })
    })
}

fn predicted_groups()
-> impl Iterator<Item = Case<Group<Dyad<Annotated, Predicted>, Annotated, Predicted>>> {
    annotated_groups().map(|case| {
        case.map(|annotated| {
            annotated
                .with_predictions(
                    probabilities(annotated).into_shared(),
                    common::sample_category_config(),
                )
                .expect("predict")
        })
    })
}

fn predicted_datasets()
-> impl Iterator<Item = Case<Dataset<Dyad<Annotated, Predicted>, Annotated, Predicted>>> {
    annotated_datasets().map(|case| {
        case.map(|annotated| {
            annotated
                .with_predictions(
                    probabilities(annotated).into_shared(),
                    common::sample_category_config(),
                )
                .expect("predict")
        })
    })
}

/// Assert that an expression over a container reads the same with and without
/// the empty dyads, for groups and for datasets.
macro_rules! assert_unaffected {
    ($groups:expr, $datasets:expr, |$container:ident| $value:expr) => {
        for case in $groups {
            let name = case.name;
            let case = case.map(|$container| $value);
            assert_eq!(case.with, case.without, "group, {name}");
        }
        for case in $datasets {
            let name = case.name;
            let case = case.map(|$container| $value);
            assert_eq!(case.with, case.without, "dataset, {name}");
        }
    };
}

#[test]
fn describe_lists_no_empty_interval() {
    assert_unaffected!(groups(), datasets(), |c| intervals(&c.describe()));
    assert_unaffected!(annotated_groups(), annotated_datasets(), |c| intervals(
        &c.describe()
    ));
}

#[test]
fn labels_and_annotations_are_unaffected() {
    assert_unaffected!(annotated_groups(), annotated_datasets(), |c| codes(
        c.num_samples(),
        |i| c.y().code(i)
    ));
    assert_unaffected!(annotated_groups(), annotated_datasets(), |c| common::rows(
        c.annotations()
    ));
}

#[test]
fn predictions_are_unaffected() {
    assert_unaffected!(predicted_groups(), predicted_datasets(), |c| {
        let discretized = c.discretize(None).expect("discretize");
        (
            codes(c.num_samples(), |i| {
                discretized.y_pred().expect("discretized").code(i)
            }),
            common::rows(discretized.predictions().expect("predictions")),
        )
    });
}

#[test]
fn resolved_predictions_are_unaffected() {
    for max_gap in [None, Some(1)] {
        assert_unaffected!(predicted_groups(), predicted_datasets(), |c| {
            let resolved = c
                .discretize(None)
                .expect("discretize")
                .resolve_overlapping_predictions(
                    PredictionPriority::MeanProbability,
                    max_gap,
                    false,
                )
                .expect("resolve");
            common::rows(resolved.predictions().expect("predictions"))
        });
    }
}

#[test]
fn cleaned_predictions_are_unaffected() {
    let limit = TimestampLimit::Shared(3);
    for min_duration in [None, Some(&limit)] {
        assert_unaffected!(predicted_groups(), predicted_datasets(), |c| {
            let cleaned = c
                .discretize(None)
                .expect("discretize")
                .clean_predictions(
                    Some(&limit),
                    min_duration,
                    Some(PredictionPriority::Duration),
                )
                .expect("clean");
            common::rows(cleaned.predictions().expect("predictions"))
        });
    }
}

#[test]
fn smoothed_probabilities_are_unaffected() {
    assert_unaffected!(predicted_groups(), predicted_datasets(), |c| {
        let smoothed = c.smooth(3, Aggregation::Mean).expect("smooth");
        smoothed.y_proba().to_array().into_owned()
    });
}

#[test]
fn a_smoothing_function_sees_no_empty_column() {
    assert_unaffected!(predicted_groups(), predicted_datasets(), |c| {
        let mut lengths = Vec::new();
        let smoothed = c
            .smooth_with(|_, _, input, mut output| {
                lengths.push(input.len());
                output.assign(&input);
                Ok(())
            })
            .expect("smooth");
        (lengths, smoothed.y_proba().to_array().into_owned())
    });
}

#[test]
fn scores_and_confusion_matrices_are_unaffected() {
    for ignore in [vec![], vec!["background".to_string()]] {
        assert_unaffected!(predicted_groups(), predicted_datasets(), |c| {
            let c = c.discretize(None).expect("discretize");
            (
                c.f1_score_timestamps(0.0, &ignore).expect("scores"),
                c.f1_score_annotations(0.0, &ignore).expect("scores"),
                c.f1_score_predictions(0.0, &ignore).expect("scores"),
                c.confusion_timestamps(&ignore).expect("counts"),
                c.confusion_annotations(&ignore).expect("counts"),
                c.confusion_predictions(&ignore).expect("counts"),
            )
        });
    }
}

#[test]
fn a_matrix_with_ignored_categories_sums_its_elements() {
    let ignore = &["groom".to_string()];
    macro_rules! assert_sums {
        ($cases:expr, $matrix:ident) => {
            for case in $cases {
                let container = case.with.discretize(None).expect("discretize");
                let mut sum = [0; 9];
                for element in container.elements() {
                    let counts = element.$matrix(ignore).expect("counts");
                    for (cell, count) in sum.iter_mut().zip(counts.counts()) {
                        *cell += count;
                    }
                }
                let whole = container.$matrix(ignore).expect("counts");
                assert!(sum.iter().any(|&count| count > 0));
                assert_eq!(whole.counts(), sum, "{}", case.name);
            }
        };
    }
    assert_sums!(predicted_groups(), confusion_timestamps);
    assert_sums!(predicted_groups(), confusion_annotations);
    assert_sums!(predicted_groups(), confusion_predictions);
    assert_sums!(predicted_datasets(), confusion_timestamps);
    assert_sums!(predicted_datasets(), confusion_annotations);
    assert_sums!(predicted_datasets(), confusion_predictions);
}

#[test]
fn decorated_tables_are_unaffected() {
    assert_unaffected!(predicted_groups(), predicted_datasets(), |c| {
        let c = c.discretize(None).expect("discretize");
        (
            common::rows(c.annotations_with_predicted_category().expect("table")),
            common::rows(c.predictions_with_true_category().expect("table")),
        )
    });
}

#[test]
fn draws_are_unaffected() {
    assert_unaffected!(annotated_groups(), annotated_datasets(), |c| {
        let sampler = c.sampler(Some(7));
        let (all, _) = sampler
            .subsample_indices(&Proportion::Count(c.num_samples()), 1, NO_RNG)
            .expect("every index");
        let sizes = BTreeMap::from([
            (
                CategorySpec::Single("groom".into()),
                Proportion::Count(1000),
            ),
            (
                CategorySpec::Single("background".into()),
                Proportion::Count(4),
            ),
        ]);
        let (_, y, _, _) = sampler
            .sample_by_categories(
                &sizes,
                0,
                &common::OnesExtractor { n_features: 1 },
                None,
                NO_RNG,
            )
            .expect("sample");
        (all, y)
    });
    // Every raw element contributes the floor.
    assert_unaffected!(groups(), datasets(), |c| {
        let (drawn, _) = c
            .sampler(Some(7))
            .subsample_indices(&Proportion::Count(12), 1, NO_RNG)
            .expect("draw");
        drawn
    });
}

#[test]
fn filtered_indices_are_unaffected() {
    let keypoints = columnar_store::ColumnKey::new("kp");
    assert_unaffected!(annotated_groups(), annotated_datasets(), |c| {
        let sampler = c.sampler(Some(7));
        [
            (Some(InteractionScope::AnyDyad(&["groom"])), None),
            (Some(InteractionScope::ThisDyad(&["groom"])), None),
            (None, Some(&[0][..])),
        ]
        .map(|(category, ranks)| {
            let (indices, _) = sampler
                .where_(&keypoints, category, ranks, false, None)
                .expect("where_");
            indices
        })
    });
}

#[test]
fn a_distance_matrix_needs_a_shared_timestamp() {
    let keypoints = columnar_store::ColumnKey::new("kp");
    let alone = group(trajectories(&[(1, 3, 8), (2, 10, 12)]));
    assert!(matches!(
        group_distance_matrix(&alone, &keypoints.into(), None),
        Err(Error::NoSharedTimestamp)
    ));
}

#[test]
fn a_dataset_maps_the_groups_that_have_a_distance_matrix() {
    let keypoints = columnar_store::ColumnKey::new("kp");
    for case in annotated_datasets() {
        let name = case.name;
        let case = case.map(|dataset| {
            let (drawn, matrices, _) = dataset
                .sampler(Some(7))
                .subsample_foreground_with_other(&keypoints, &BTreeMap::new(), 0, None, NO_RNG)
                .expect("matrices");
            assert!(drawn.is_empty());
            matrices.keys().cloned().collect::<Vec<_>>()
        });
        assert_eq!(case.with, [Id::I64(1), Id::I64(3)], "{name}");
        assert_eq!(case.with, case.without, "{name}");
    }
}

/// Returns `proba_row` for every sample and, as scikit-learn does, refuses an
/// input without rows.
#[derive(Clone)]
struct NeedsRows(common::FixedModel);

impl Model for NeedsRows {
    fn with_random_state(&self, seed: u32) -> Result<Self> {
        self.0.with_random_state(seed).map(Self)
    }
    fn fit(&self, x: ArrayView2<f64>, y: &[u8], weights: Option<&[f64]>) -> Result<Self> {
        self.0.fit(x, y, weights).map(Self)
    }
    fn predict_proba(&self, x: ArrayView2<f64>) -> Result<Array2<f64>> {
        if x.nrows() == 0 {
            return Err(Error::NoSharedTimestamp);
        }
        self.0.predict_proba(x)
    }
    fn is_fitted(&self) -> bool {
        self.0.is_fitted()
    }
}

fn needs_rows() -> NeedsRows {
    NeedsRows(common::FixedModel {
        proba_row: vec![0.2, 0.7, 0.1],
        fitted: true,
    })
}

#[test]
fn a_model_sees_no_empty_element() {
    let extractor = common::OnesExtractor { n_features: 2 };
    assert_unaffected!(annotated_groups(), annotated_datasets(), |c| {
        let predicted = c
            .predict(&needs_rows(), &extractor, common::sample_category_config())
            .expect("predict");
        predicted.y_proba().to_array().into_owned()
    });
    for case in annotated_datasets() {
        let name = case.name;
        let case = case.map(|dataset| {
            let predicted = dataset
                .k_fold_predict(
                    2,
                    None,
                    None,
                    &needs_rows(),
                    &extractor,
                    &common::FullSampler,
                    SampleWeighting::Unweighted,
                    &mut StdRng::seed_from_u64(1),
                )
                .expect("k_fold_predict");
            predicted.y_proba().to_array().into_owned()
        });
        assert_eq!(case.with, case.without, "{name}");
    }
}

/// The rows of a dataset table that belong to one side of a split.
fn rows_of(all: &Observations, side: &BTreeSet<(Id, Id)>) -> Vec<String> {
    let actor = all.table().column(&TypedKey::<I64>::new("actor"));
    let group = all.table().column(&TypedKey::<I64>::new("group"));
    let (actor, group) = (actor.expect("actor"), group.expect("group"));
    common::rows(all)
        .into_iter()
        .enumerate()
        .filter(|(i, _)| {
            let key = (
                Id::I64(*group.get(*i).expect("row")),
                Id::I64(*actor.get(*i).expect("row")),
            );
            side.contains(&key)
        })
        .map(|(_, row)| row)
        .collect()
}

#[test]
fn folds_keep_the_rows_of_their_actors() {
    for case in predicted_datasets() {
        let name = case.name;
        let whole = case.with.discretize(None).expect("discretize");
        // The first pass splits cold, the second with every table cached.
        for _ in 0..2 {
            let folds = whole
                .k_fold(3, None, &mut StdRng::seed_from_u64(3))
                .expect("k_fold");
            assert_eq!(folds.len(), 3);
            for side in folds.iter().flat_map(|(train, test)| [train, test]) {
                let actors = side.actors();
                assert_eq!(side.y().len(), side.num_samples(), "{name}");
                assert_eq!(
                    common::rows(side.annotations()),
                    rows_of(whole.annotations(), &actors),
                    "{name}"
                );
                assert_eq!(
                    common::rows(side.predictions().expect("predictions")),
                    rows_of(whole.predictions().expect("predictions"), &actors),
                    "{name}"
                );
                assert_eq!(
                    common::rows(side.predictions_with_true_category().expect("table")),
                    rows_of(
                        whole.predictions_with_true_category().expect("table"),
                        &actors
                    ),
                    "{name}"
                );
            }
        }
    }
}

/// Assert that a container of empty dyads only reports nothing, at every step.
macro_rules! assert_reports_nothing {
    ($raw:expr, $labels:expr, $actors:expr) => {
        let config = common::sample_category_config();
        let raw = $raw;
        assert_eq!(raw.num_samples(), 0);
        assert_eq!(raw.describe().num_intervals(), 0);
        let annotated = raw
            .with_annotations(&$labels, config.clone())
            .expect("annotate");
        assert_eq!(annotated.y().len(), 0);
        assert!(annotated.annotations().is_empty());
        assert!(matches!(
            annotated
                .sampler(Some(1))
                .subsample_indices(&Proportion::Count(1), 0, NO_RNG),
            Err(Error::NoRowsLeft { rows: 0 })
        ));

        let extractor = common::OnesExtractor { n_features: 2 };
        let modeled = annotated
            .predict(&needs_rows(), &extractor, config.clone())
            .expect("predict");
        assert_eq!(modeled.y_proba().to_array().shape(), [0, 3]);

        let predicted = annotated
            .with_predictions(Array2::zeros((0, 3)).into_shared(), config)
            .expect("predictions")
            .smooth(3, Aggregation::Mean)
            .expect("smooth")
            .discretize(None)
            .expect("discretize")
            .resolve_overlapping_predictions(PredictionPriority::Duration, Some(1), false)
            .expect("resolve");
        assert!(predicted.predictions().expect("predictions").is_empty());
        for scores in [
            predicted.f1_score_timestamps(0.5, &[]),
            predicted.f1_score_annotations(0.5, &[]),
            predicted.f1_score_predictions(0.5, &[]),
        ] {
            assert_eq!(scores.expect("scores"), [0.5; 3]);
        }
        for table in [
            predicted.annotations_with_predicted_category(),
            predicted.predictions_with_true_category(),
        ] {
            assert!(table.expect("table").is_empty());
        }

        let selected = predicted
            .with_selection(&$actors, SelectionMode::Select)
            .expect("select");
        assert_eq!(selected.y().len(), 0);
        assert!(selected.annotations().is_empty());
        assert!(selected.predictions().expect("predictions").is_empty());
    };
}

#[test]
fn a_container_of_empty_dyads_reports_nothing() {
    let alone = || trajectories(&[(1, 3, 8), (2, 10, 12), (3, 20, 25)]);
    assert_reports_nothing!(
        group(alone()),
        labels(None),
        BTreeSet::from([Id::I64(1), Id::I64(3)])
    );
    assert_reports_nothing!(
        dataset(vec![(1, alone()), (2, alone())]),
        labels(Some(&[1, 2])),
        SelectionSet::Specific(BTreeSet::from([(Id::I64(2), Id::I64(3))]))
    );
}

#[test]
fn a_standalone_empty_dyad_reports_nothing() {
    let dyad = Dyad::new(
        common::make_trajectory(3, 8),
        common::make_trajectory(10, 12),
    );
    let config = common::sample_category_config();
    let labels = Annotations::new(vec![0, 4], vec![0, 11])
        .expect("table")
        .with_column(
            "category",
            common::categorical_column_from_labels(config.dtype(), &["groom", "approach"]),
        )
        .expect("category");

    assert_eq!(dyad.describe().num_intervals(), 0);
    let annotated = dyad
        .with_annotations(&labels, config.clone())
        .expect("annotate");
    assert_eq!(annotated.y().len(), 0);
    assert!(annotated.annotations().is_empty());

    let predicted = annotated
        .with_predictions(Array2::zeros((0, 3)).into_shared(), config)
        .expect("predictions")
        .smooth_with(|_, _, _, _| panic!("no column to smooth"))
        .expect("smooth")
        .discretize(None)
        .expect("discretize");
    assert_eq!(predicted.y_proba().to_array().shape(), [0, 3]);
    assert!(predicted.predictions().expect("predictions").is_empty());
}
