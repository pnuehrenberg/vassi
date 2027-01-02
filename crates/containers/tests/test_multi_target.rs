//! Several targets over the elements of one dataset.

mod common;

use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use columnar_store::{CategoricalDtype, DiscreteDType};
use common::codes;
use containers::*;
use ndarray::{ArcArray2, Array1, Array2, ArrayView2, ArrayViewMut2, Axis, s};
use rand::rngs::StdRng;
use rand::{Rng, RngCore, SeedableRng};
use tabular_intervals::{Integer, IntervalTable};

type Table = IntervalTable<Integer>;

const GAPS: [Gaps; 2] = [Gaps::Background, Gaps::Unlabeled];

fn config_of(names: &[&str], background: &str) -> Arc<CategoryConfig> {
    let names = names.iter().map(|name| name.to_string()).collect();
    Arc::new(CategoryConfig::new(names, background).unwrap())
}

/// Two targets with a background and one behavior each.
fn wing_and_chase() -> ByTarget<Arc<CategoryConfig>> {
    ["wing", "chase"]
        .map(|name| (name.to_string(), config_of(&["none", name], "none")))
        .into()
}

/// Three targets. Names of categories repeat, with other codes.
fn configs() -> ByTarget<Arc<CategoryConfig>> {
    vec![
        ("wing".into(), config_of(&["none", "wing"], "none")),
        (
            "chase".into(),
            config_of(&["chase", "none", "wing"], "none"),
        ),
        ("aggression".into(), config_of(&["none", "chase"], "none")),
    ]
}

macro_rules! random_dataset {
    ($element:ident, $rng:expr) => {
        Dataset::<$element>::from_trajectories(
            common::random_groups($rng),
            DiscreteDType::I64,
            DiscreteDType::I64,
        )
        .unwrap()
    };
}

/// Random intervals of every category for every element, with gaps in between.
fn random_table<E: Element>(
    rng: &mut StdRng,
    dataset: &Dataset<E>,
    config: &CategoryConfig,
) -> Table
where
    Dataset<E>: ElementIterable<E>,
{
    let gap = config.categories().len() as u8;
    common::table_of_codes(config, &common::random_codes(rng, dataset, gap + 1))
}

/// A random table for each of `configs`.
fn random_tables<E: Element>(
    rng: &mut StdRng,
    dataset: &Dataset<E>,
    configs: &ByTarget<Arc<CategoryConfig>>,
) -> BTreeMap<String, Table>
where
    Dataset<E>: ElementIterable<E>,
{
    configs
        .iter()
        .map(|(name, config)| (name.clone(), random_table(rng, dataset, config)))
        .collect()
}

/// Assert that two annotated datasets have the same labels and tables, from the
/// dataset down to each element.
macro_rules! assert_same_annotations {
    ($a:expr, $b:expr) => {{
        let (a, b) = (&*$a, &*$b);
        assert_eq!(codes(a.y()), codes(b.y()));
        assert_eq!(a.y().is_sparse(), b.y().is_sparse());
        assert_eq!(a.category_config(), b.category_config());
        assert_eq!(common::rows(a.annotations()), common::rows(b.annotations()));
        assert_eq!(
            a.describe().samples_per_category().unwrap(),
            b.describe().samples_per_category().unwrap()
        );
        assert_eq!(a.elements().len(), b.elements().len());
        for (a, b) in a.keyed_elements().into_iter().zip(b.keyed_elements()) {
            assert_eq!((a.0, a.1), (b.0, b.1));
            assert_eq!(codes(a.2.y()), codes(b.2.y()));
            assert_eq!(
                common::rows(a.2.annotations()),
                common::rows(b.2.annotations())
            );
        }
    }};
}

/// Run `$body` for datasets of both element types, each kind of gap and several
/// random draws.
macro_rules! for_each_dataset {
    (|$rng:ident, $dataset:ident, $gaps:ident| $body:block) => {
        for seed in 0..6 {
            for $gaps in GAPS {
                {
                    let mut $rng = StdRng::seed_from_u64(seed);
                    let $dataset = random_dataset!(Individual, &mut $rng);
                    $body
                }
                {
                    let mut $rng = StdRng::seed_from_u64(seed);
                    let $dataset = random_dataset!(Dyad, &mut $rng);
                    $body
                }
            }
        }
    };
}

#[test]
fn a_target_equals_the_dataset_of_its_table() {
    for_each_dataset!(|rng, dataset, gaps| {
        let configs = configs();
        let tables = random_tables(&mut rng, &dataset, &configs);
        let annotated = dataset
            .with_target_annotations(tables.clone(), configs.clone(), gaps)
            .unwrap();
        assert_eq!(annotated.names(), ["wing", "chase", "aggression"]);
        assert_eq!(annotated.category_configs(), configs);
        for (name, config) in configs {
            let alone = dataset
                .with_annotations_and_gaps(&tables[&name], config, gaps)
                .unwrap();
            assert_same_annotations!(annotated.target(&name).unwrap(), &alone);
        }
    });
}

#[test]
fn labels_have_one_column_per_target() {
    for_each_dataset!(|rng, dataset, gaps| {
        let configs = configs();
        let tables = random_tables(&mut rng, &dataset, &configs);
        let annotated = dataset
            .with_target_annotations(tables, configs, gaps)
            .unwrap();
        let labeled = annotated.labeled().unwrap();
        assert_eq!(labeled.dim(), (dataset.num_samples(), 3));
        let shown = annotated.y().unwrap();
        for (column, (_, target)) in annotated.iter().enumerate() {
            let expected = codes(target.y());
            let mask: Vec<bool> = expected.iter().map(Option::is_some).collect();
            assert_eq!(labeled.column(column).to_vec(), mask);
            match (&shown, gaps) {
                (TargetCodes::Dense(y), Gaps::Background) => {
                    let y = y.column(column).mapv(Some).to_vec();
                    assert_eq!(y, expected);
                }
                (TargetCodes::Sparse(y), Gaps::Unlabeled) => {
                    let y = y.column(column).mapv(|y| (!y.is_nan()).then_some(y as u8));
                    assert_eq!(y.to_vec(), expected);
                }
                _ => panic!("the gaps decide the type of the labels"),
            }
        }
    });
}

#[test]
fn one_sparse_target_makes_all_labels_floats() {
    let mut rng = StdRng::seed_from_u64(0);
    let dataset = random_dataset!(Individual, &mut rng);
    let config = config_of(&["none", "wing"], "none");
    let table = random_table(&mut rng, &dataset, &config);
    let [dense, sparse] = GAPS.map(|gaps| {
        dataset
            .with_annotations_and_gaps(&table, config.clone(), gaps)
            .unwrap()
    });
    let mixed = MultiTarget::new(vec![
        ("dense".into(), Arc::new(dense)),
        ("sparse".into(), Arc::new(sparse)),
    ])
    .unwrap();
    let TargetCodes::Sparse(y) = mixed.y().unwrap() else {
        panic!("a sparse target needs floats");
    };
    assert!(y.column(0).iter().all(|code| !code.is_nan()));
    assert!(y.column(1).iter().any(|code| code.is_nan()));
    assert!(mixed.labeled().unwrap().column(0).iter().all(|&l| l));
}

#[test]
fn a_target_keeps_its_caches() {
    let mut rng = StdRng::seed_from_u64(0);
    let dataset = random_dataset!(Dyad, &mut rng);
    let configs = configs();
    let tables = random_tables(&mut rng, &dataset, &configs);
    let annotated = dataset
        .with_target_annotations(tables, configs, Gaps::Background)
        .unwrap();
    let read = || annotated.target("chase").unwrap().annotations();
    assert!(std::ptr::eq(read(), read()));
}

#[test]
fn one_target_gives_one_column() {
    let mut rng = StdRng::seed_from_u64(0);
    let dataset = random_dataset!(Dyad, &mut rng);
    let configs = configs()[..1].to_vec();
    let tables = random_tables(&mut rng, &dataset, &configs);
    let annotated = dataset
        .with_target_annotations(tables, configs, Gaps::Background)
        .unwrap();
    let TargetCodes::Dense(y) = annotated.y().unwrap() else {
        panic!("every sample has a label");
    };
    assert_eq!(y.dim(), (dataset.num_samples(), 1));
}

#[test]
fn every_target_reads_the_same_trajectories() {
    let mut rng = StdRng::seed_from_u64(0);
    let dataset = random_dataset!(Dyad, &mut rng);
    let configs = configs();
    let tables = random_tables(&mut rng, &dataset, &configs);
    let annotated = dataset
        .with_target_annotations(tables, configs, Gaps::Unlabeled)
        .unwrap();
    let everyone = SelectionSet::Actors((0..4).map(Id::I64).collect());
    let selected = annotated
        .with_selection(&everyone, SelectionMode::Select)
        .unwrap();
    for targets in [&annotated, &selected] {
        for (_, target) in targets.iter() {
            for (raw, element) in dataset.elements().into_iter().zip(target.elements()) {
                for (raw, shown) in [
                    (raw.trajectory(), element.trajectory()),
                    (raw.trajectory_other(), element.trajectory_other()),
                ] {
                    assert!(Arc::ptr_eq(
                        raw.as_collection().store(),
                        shown.as_collection().store()
                    ));
                }
            }
        }
    }
}

/// A random selection of actors that keeps some element.
fn random_selection<E: Element>(rng: &mut StdRng, dataset: &Dataset<E>) -> SelectionSet {
    let mut kept: BTreeSet<(Id, Id)> = dataset
        .actors()
        .into_iter()
        .filter(|_| rng.gen_bool(0.5))
        .collect();
    kept.extend(dataset.actors().into_iter().take(1));
    SelectionSet::Specific(kept)
}

#[test]
fn a_selection_applies_to_every_target() {
    for_each_dataset!(|rng, dataset, gaps| {
        let configs = configs();
        let tables = random_tables(&mut rng, &dataset, &configs);
        let annotated = dataset
            .with_target_annotations(tables.clone(), configs.clone(), gaps)
            .unwrap();
        let actors = random_selection(&mut rng, &dataset);
        for mode in [SelectionMode::Select, SelectionMode::Discard] {
            let selected = annotated.with_selection(&actors, mode).unwrap();
            // The tables still list the actors left out.
            let of_selection = dataset
                .with_selection(&actors, mode)
                .unwrap()
                .with_target_annotations(tables.clone(), configs.clone(), gaps)
                .unwrap();
            for (name, config) in &configs {
                let alone = dataset
                    .with_annotations_and_gaps(&tables[name], config.clone(), gaps)
                    .unwrap()
                    .with_selection(&actors, mode)
                    .unwrap();
                assert_same_annotations!(selected.target(name).unwrap(), &alone);
                assert_same_annotations!(of_selection.target(name).unwrap(), &alone);
            }
        }
    });
}

#[test]
fn an_invalid_selection_fails_as_for_one_target() {
    let mut rng = StdRng::seed_from_u64(0);
    let dataset = random_dataset!(Individual, &mut rng);
    let configs = configs();
    let tables = random_tables(&mut rng, &dataset, &configs);
    let annotated = dataset
        .with_target_annotations(tables, configs, Gaps::Background)
        .unwrap();
    let unknown = SelectionSet::Specific([(Id::I64(0), Id::I64(9))].into());
    assert!(matches!(
        annotated.with_selection(&unknown, SelectionMode::Select),
        Err(Error::ActorNotFound { .. })
    ));
    let everyone = SelectionSet::Actors((0..4).map(Id::I64).collect());
    assert!(matches!(
        annotated.with_selection(&everyone, SelectionMode::Discard),
        Err(Error::EmptySelection { .. })
    ));
}

#[test]
fn an_annotated_dataset_can_be_annotated_for_several_targets() {
    for_each_dataset!(|rng, dataset, gaps| {
        let earlier = config_of(&["a", "b", "c", "d"], "b");
        let table = random_table(&mut rng, &dataset, &earlier);
        let configs = configs();
        let tables = random_tables(&mut rng, &dataset, &configs);
        let direct = dataset
            .with_target_annotations(tables.clone(), configs.clone(), gaps)
            .unwrap();
        for earlier_gaps in GAPS {
            let annotated = dataset
                .with_annotations_and_gaps(&table, earlier.clone(), earlier_gaps)
                .unwrap();
            let again = annotated
                .with_target_annotations(tables.clone(), configs.clone(), gaps)
                .unwrap();
            for ((_, again), (_, direct)) in again.iter().zip(direct.iter()) {
                assert_same_annotations!(again, direct);
            }
        }
    });
}

#[test]
fn the_names_of_the_tables_must_be_the_targets() {
    let mut rng = StdRng::seed_from_u64(0);
    let dataset = random_dataset!(Individual, &mut rng);
    let configs = configs();
    let tables = random_tables(&mut rng, &dataset, &configs);
    let annotate = |tables: &BTreeMap<String, Table>, configs: &ByTarget<Arc<CategoryConfig>>| {
        dataset
            .with_target_annotations(tables.clone(), configs.clone(), Gaps::Background)
            .unwrap_err()
    };

    let error = annotate(&BTreeMap::new(), &vec![]);
    assert!(matches!(error, Error::NoTargets));

    let mut others = tables.clone();
    let table = others.remove("chase").unwrap();
    others.insert("approach".into(), table);
    let error = annotate(&others, &configs);
    let Error::TargetMismatch {
        argument,
        missing,
        unknown,
        targets,
    } = &error
    else {
        panic!("{error:?}");
    };
    assert_eq!(*argument, "observations");
    assert_eq!(missing, &["chase"]);
    assert_eq!(unknown, &["approach"]);
    assert_eq!(targets, &["wing", "chase", "aggression"]);
    let message = error.to_string();
    assert!(message.contains("leaves out [\"chase\"]"), "{message}");
    assert!(message.contains("names [\"approach\"]"), "{message}");
    assert!(message.contains("The targets are [\"wing\", "), "{message}");

    let mut more = tables.clone();
    more.insert("approach".into(), tables["wing"].clone());
    let error = annotate(&more, &configs);
    assert!(
        matches!(&error, Error::TargetMismatch { missing, unknown, .. }
            if missing.is_empty() && unknown == &["approach"]),
        "{error:?}"
    );

    // The names of the configurations are checked before those of the tables.
    let error = annotate(&tables, &vec![]);
    assert!(matches!(error, Error::NoTargets), "{error:?}");
    let twice = [&configs[..], &configs[..1]].concat();
    let error = annotate(&tables, &twice);
    assert!(
        matches!(error, Error::DuplicateTarget { ref target } if target == "wing"),
        "{error:?}"
    );

    // The second table has the categories of the first target.
    let mut swapped = tables.clone();
    swapped.insert("chase".into(), tables["wing"].clone());
    let error = annotate(&swapped, &configs);
    let Error::InTarget { target, source } = &error else {
        panic!("{error:?}");
    };
    assert_eq!(target, "chase");
    assert!(matches!(**source, Error::CategoriesMismatch { .. }));
    assert!(
        error
            .to_string()
            .contains("target \"chase\": column 'category'")
    );
}

#[test]
fn an_unknown_target_is_an_error() {
    let mut rng = StdRng::seed_from_u64(0);
    let dataset = random_dataset!(Individual, &mut rng);
    let configs = configs();
    let tables = random_tables(&mut rng, &dataset, &configs);
    let annotated = dataset
        .with_target_annotations(tables, configs, Gaps::Background)
        .unwrap();
    let error = annotated.target("none").unwrap_err();
    assert!(matches!(error, Error::UnknownTarget { .. }));
    let message = error.to_string();
    assert!(message.contains("\"none\""), "{message}");
    assert!(message.contains("\"aggression\""), "{message}");
}

#[test]
fn targets_have_the_same_elements_and_different_names() {
    let mut rng = StdRng::seed_from_u64(0);
    let dataset = random_dataset!(Dyad, &mut rng);
    let config = config_of(&["none", "wing"], "none");
    let table = random_table(&mut rng, &dataset, &config);
    let annotated = Arc::new(dataset.with_annotations(&table, config.clone()).unwrap());
    let first = SelectionSet::Actors([Id::I64(0)].into());
    let selected = annotated
        .with_selection(&first, SelectionMode::Select)
        .unwrap();
    let error = MultiTarget::new(vec![
        ("a".into(), Arc::clone(&annotated)),
        ("b".into(), Arc::new(selected)),
    ])
    .unwrap_err();
    assert!(matches!(error, Error::TargetElementsDiffer { ref target } if target == "b"));

    // The same ids over other numbers of samples.
    let shorter = random_dataset!(Dyad, &mut rng);
    let shorter = shorter.with_annotations(&table, config).unwrap();
    let error = MultiTarget::new(vec![
        ("a".into(), Arc::clone(&annotated)),
        ("b".into(), Arc::new(shorter)),
    ])
    .unwrap_err();
    assert!(matches!(error, Error::TargetElementsDiffer { ref target } if target == "b"));

    let twice = [
        ("a".into(), Arc::clone(&annotated)),
        ("a".into(), annotated),
    ];
    let error = MultiTarget::new(twice.to_vec()).unwrap_err();
    assert!(matches!(error, Error::DuplicateTarget { ref target } if target == "a"));
}

/// Two actors with ten timestamps from `start` in one group, without annotated
/// intervals.
fn two_actors(
    group: Id,
    group_dtype: DiscreteDType,
    start: i64,
) -> Arc<Dataset<Individual<Annotated>, Annotated>> {
    let tracks = (0..2).map(|id| (Id::I64(id), common::make_trajectory(start, start + 9)));
    let groups = match &group_dtype {
        DiscreteDType::I64 => common::i64_column(vec![]),
        DiscreteDType::Categorical(names) => common::categorical_column_from_labels(names, &[]),
    };
    let config = config_of(&["none", "wing"], "none");
    let table = common::labeled_intervals(config.dtype(), &[], &[("actor", vec![])])
        .with_column("group", groups)
        .unwrap();
    let dataset = Dataset::<Individual>::from_trajectories(
        BTreeMap::from([(group, tracks.collect())]),
        group_dtype,
        DiscreteDType::I64,
    )
    .unwrap();
    Arc::new(dataset.with_annotations(&table, config).unwrap())
}

#[test]
fn targets_differ_by_group_type_of_id_and_time() {
    let integer = |group, start| two_actors(Id::I64(group), DiscreteDType::I64, start);
    // The code of the group is the same for every name.
    let named = |name: &str| {
        let names = CategoricalDtype::new(vec![name.into()]).unwrap();
        two_actors(
            Id::Categorical(0),
            DiscreteDType::Categorical(Arc::new(names)),
            0,
        )
    };
    let pair = |a, b| MultiTarget::new(vec![("a".into(), a), ("b".into(), b)]);
    pair(integer(0, 0), integer(0, 0)).unwrap();
    pair(named("cage"), named("cage")).unwrap();
    for (a, b) in [
        (integer(0, 0), integer(1, 0)),
        (integer(0, 0), integer(0, 5)),
        (named("cage"), named("arena")),
    ] {
        let error = pair(a, b).unwrap_err();
        assert!(matches!(error, Error::TargetElementsDiffer { ref target } if target == "b"));
    }
}

#[test]
fn map_targets_refuses_other_timestamps() {
    let config = config_of(&["none", "wing"], "none");
    let [early, late] = [0, 5].map(|start| {
        let dataset = two_actors(Id::I64(0), DiscreteDType::I64, start);
        let uniform = ArcArray2::from_elem((20, 2), 0.5);
        Arc::new(dataset.with_predictions(uniform, config.clone()).unwrap())
    });
    let targets = MultiTarget::new(vec![("a".into(), early)]).unwrap();
    let error = targets
        .map_targets(|_, _| Ok(Arc::clone(&late)))
        .unwrap_err();
    assert!(matches!(error, Error::TargetElementsDiffer { ref target } if target == "a"));
}

/// Random probabilities for each of `configs`.
fn random_probabilities(
    rng: &mut StdRng,
    n_samples: usize,
    configs: &ByTarget<Arc<CategoryConfig>>,
) -> BTreeMap<String, ArcArray2<f64>> {
    configs
        .iter()
        .map(|(name, config)| {
            // Runs of one category give intervals of several timestamps.
            let n_categories = config.categories().len();
            let runs = common::random_runs(rng, n_samples, n_categories as u8);
            let proba = Array2::from_shape_fn((n_samples, n_categories), |(row, column)| {
                rng.gen_range(0.0..0.5) + f64::from(u8::from(runs[row] as usize == column)) * 0.4
            });
            (name.clone(), proba.into_shared())
        })
        .collect()
}

/// The configurations of the predictions, which have an order of their own.
fn prediction_configs() -> BTreeMap<String, Arc<CategoryConfig>> {
    BTreeMap::from([
        ("wing".into(), config_of(&["wing", "none"], "none")),
        (
            "chase".into(),
            config_of(&["wing", "chase", "none"], "none"),
        ),
        ("aggression".into(), config_of(&["none", "chase"], "none")),
    ])
}

/// Annotate and predict three targets of `$dataset`. The second value holds the
/// dataset of each target alone, from the same table and probabilities.
macro_rules! predicted {
    ($rng:expr, $dataset:expr, $gaps:expr) => {{
        let configs = configs();
        let tables = random_tables($rng, &$dataset, &configs);
        let prediction_configs = prediction_configs();
        let in_order = prediction_configs.clone().into_iter().collect();
        let y_proba = random_probabilities($rng, $dataset.num_samples(), &in_order);
        let predicted = $dataset
            .with_target_annotations(tables.clone(), configs.clone(), $gaps)
            .unwrap()
            .with_predictions(y_proba.clone(), prediction_configs.clone())
            .unwrap();
        let alone: Vec<_> = configs
            .into_iter()
            .map(|(name, config)| {
                let alone = $dataset
                    .with_annotations_and_gaps(&tables[&name], config, $gaps)
                    .unwrap()
                    .with_predictions(y_proba[&name].clone(), prediction_configs[&name].clone())
                    .unwrap();
                (name, alone)
            })
            .collect();
        (predicted, alone)
    }};
}

/// Assert that two discretized datasets have the same predictions and scores.
macro_rules! assert_same_predictions {
    ($a:expr, $b:expr) => {{
        let (a, b) = (&*$a, &*$b);
        assert_eq!(
            a.prediction_category_config(),
            b.prediction_category_config()
        );
        assert_eq!(a.y_proba().to_array(), b.y_proba().to_array());
        assert_eq!(
            a.y_pred().unwrap().codes_to_vec().unwrap(),
            b.y_pred().unwrap().codes_to_vec().unwrap()
        );
        assert_eq!(
            common::rows(a.predictions().unwrap()),
            common::rows(b.predictions().unwrap())
        );
        assert_eq!(
            common::rows(a.predictions_with_true_category().unwrap()),
            common::rows(b.predictions_with_true_category().unwrap())
        );
    }};
}

/// Assert that the scores and matrices of `$predicted` are those of each
/// dataset in `$alone`, with nothing ignored and with one category ignored in
/// some targets.
macro_rules! assert_same_scores {
    ($predicted:expr, $alone:expr) => {{
        let (predicted, alone) = (&$predicted, &$alone);
        let ignored = BTreeMap::from([
            ("chase".to_string(), vec!["wing".to_string()]),
            ("aggression".to_string(), vec!["none".to_string()]),
        ]);
        for ignore in [BTreeMap::new(), ignored] {
            macro_rules! by_target {
                (|$one:ident, $ignored:ident| $score:expr) => {
                    alone
                        .iter()
                        .map(|(name, $one)| {
                            let $ignored = ignore.get(name).cloned().unwrap_or_default();
                            (name.clone(), $score.unwrap())
                        })
                        .collect::<Vec<_>>()
                };
            }
            assert_eq!(
                predicted.confusion_timestamps(&ignore).unwrap(),
                by_target!(|one, ignored| one.confusion_timestamps(&ignored))
            );
            assert_eq!(
                predicted.confusion_annotations(&ignore).unwrap(),
                by_target!(|one, ignored| one.confusion_annotations(&ignored))
            );
            assert_eq!(
                predicted.confusion_predictions(&ignore).unwrap(),
                by_target!(|one, ignored| one.confusion_predictions(&ignored))
            );
            for zero_division in [0.0, 1.0] {
                assert_eq!(
                    predicted
                        .f1_score_timestamps(zero_division, &ignore)
                        .unwrap(),
                    by_target!(|one, ignored| one.f1_score_timestamps(zero_division, &ignored))
                );
                assert_eq!(
                    predicted
                        .f1_score_annotations(zero_division, &ignore)
                        .unwrap(),
                    by_target!(|one, ignored| one.f1_score_annotations(zero_division, &ignored))
                );
                assert_eq!(
                    predicted
                        .f1_score_predictions(zero_division, &ignore)
                        .unwrap(),
                    by_target!(|one, ignored| one.f1_score_predictions(zero_division, &ignored))
                );
            }
        }
    }};
}

fn thresholds() -> BTreeMap<String, BTreeMap<String, f64>> {
    BTreeMap::from([
        (
            "chase".into(),
            BTreeMap::from([("none".into(), 0.6), ("wing".into(), 0.5)]),
        ),
        ("wing".into(), BTreeMap::from([("none".into(), 0.7)])),
    ])
}

#[test]
fn predictions_and_scores_of_a_target_are_those_of_its_dataset() {
    for_each_dataset!(|rng, dataset, gaps| {
        let (predicted, alone) = predicted!(&mut rng, dataset, gaps);
        assert_eq!(predicted.names(), ["wing", "chase", "aggression"]);
        for thresholds in [BTreeMap::new(), thresholds()] {
            let discretized = predicted.discretize(&thresholds).unwrap();
            let alone: Vec<_> = alone
                .iter()
                .map(|(name, one)| (name.clone(), one.discretize(thresholds.get(name)).unwrap()))
                .collect();
            for (name, one) in &alone {
                assert_same_annotations!(discretized.target(name).unwrap(), one);
                assert_same_predictions!(discretized.target(name).unwrap(), one);
            }
            assert_same_scores!(discretized, alone);
        }
    });
}

#[test]
fn a_background_threshold_predicts_foreground_above_its_complement() {
    let mut rng = StdRng::seed_from_u64(0);
    let dataset = random_dataset!(Individual, &mut rng);
    let configs = configs()[..1].to_vec();
    let tables = random_tables(&mut rng, &dataset, &configs);
    let wing: Vec<f64> = (0..dataset.num_samples()).map(|_| rng.r#gen()).collect();
    let y_proba = Array2::from_shape_fn((wing.len(), 2), |(row, column)| {
        if column == 1 {
            wing[row]
        } else {
            1.0 - wing[row]
        }
    });
    let (threshold, background) = (0.25, BTreeMap::from([("none".to_string(), 0.75)]));
    let discretized = dataset
        .with_target_annotations(tables, configs.clone(), Gaps::Background)
        .unwrap()
        .with_predictions(
            BTreeMap::from([("wing".into(), y_proba.into_shared())]),
            configs.into_iter().collect(),
        )
        .unwrap()
        .discretize(&BTreeMap::from([("wing".into(), background)]))
        .unwrap();
    let y_pred = discretized
        .first()
        .y_pred()
        .unwrap()
        .codes_to_vec()
        .unwrap();
    let expected: Vec<u8> = wing.iter().map(|&p| u8::from(p > threshold)).collect();
    assert_eq!(y_pred, expected);
}

#[test]
fn predictions_of_some_targets_can_be_cleaned() {
    for_each_dataset!(|rng, dataset, gaps| {
        let (predicted, alone) = predicted!(&mut rng, dataset, gaps);
        let limit = |value| TimestampLimit::Shared(value);
        let predicted = predicted.discretize(&BTreeMap::new()).unwrap();
        let cleaned = predicted
            .map_targets(|name, one| {
                if name == "wing" {
                    return Ok(Arc::clone(one));
                }
                one.clean(&limit(2), &limit(3)).map(Arc::new)
            })
            .unwrap();
        // A target returned as it is keeps its caches.
        assert!(Arc::ptr_eq(
            cleaned.target("wing").unwrap(),
            predicted.target("wing").unwrap()
        ));
        let alone: Vec<_> = alone
            .iter()
            .map(|(name, one)| {
                let one = one.discretize(None).unwrap();
                if name == "wing" {
                    return (name.clone(), one);
                }
                (name.clone(), one.clean(&limit(2), &limit(3)).unwrap())
            })
            .collect();
        for (name, one) in &alone {
            assert_same_predictions!(cleaned.target(name).unwrap(), one);
        }
        assert_same_scores!(cleaned, alone);
    });
}

/// `clean_predictions` with the arguments that both element types have.
trait Clean: Sized {
    fn clean(&self, max_gap: &TimestampLimit, min_duration: &TimestampLimit) -> Result<Self>;
}

impl Clean for Dataset<Individual<Annotated, Predicted>, Annotated, Predicted> {
    fn clean(&self, max_gap: &TimestampLimit, min_duration: &TimestampLimit) -> Result<Self> {
        self.clean_predictions(Some(max_gap), Some(min_duration))
    }
}

impl Clean for Dataset<Dyad<Annotated, Predicted>, Annotated, Predicted> {
    fn clean(&self, max_gap: &TimestampLimit, min_duration: &TimestampLimit) -> Result<Self> {
        self.clean_predictions(Some(max_gap), Some(min_duration), None)
    }
}

#[test]
fn overlaps_can_be_resolved_in_some_targets() {
    for seed in 0..6 {
        let mut rng = StdRng::seed_from_u64(seed);
        let dataset = random_dataset!(Dyad, &mut rng);
        let (predicted, alone) = predicted!(&mut rng, dataset, Gaps::Unlabeled);
        let resolve = |one: &Dataset<Dyad<Annotated, Predicted>, Annotated, Predicted>| {
            one.resolve_overlapping_predictions(PredictionPriority::MeanProbability, None, false)
        };
        let resolved = predicted
            .discretize(&BTreeMap::new())
            .unwrap()
            .map_targets(|name, one| match name {
                "chase" => resolve(one).map(Arc::new),
                _ => Ok(Arc::clone(one)),
            })
            .unwrap();
        let alone: Vec<_> = alone
            .iter()
            .map(|(name, one)| {
                let one = one.discretize(None).unwrap();
                let one = if name == "chase" {
                    resolve(&one).unwrap()
                } else {
                    one
                };
                (name.clone(), one)
            })
            .collect();
        for (name, one) in &alone {
            assert_same_predictions!(resolved.target(name).unwrap(), one);
        }
        assert_same_scores!(resolved, alone);
    }
}

#[test]
fn map_targets_refuses_other_elements_and_names_the_target_that_fails() {
    for_each_dataset!(|rng, dataset, gaps| {
        let (predicted, _) = predicted!(&mut rng, dataset, gaps);
        let first = SelectionSet::Actors([Id::I64(0)].into());
        let error = predicted
            .map_targets(|name, one| match name {
                "chase" => Ok(Arc::new(one.with_selection(&first, SelectionMode::Select)?)),
                _ => Ok(Arc::clone(one)),
            })
            .unwrap_err();
        assert!(
            matches!(error, Error::TargetElementsDiffer { ref target } if target == "chase"),
            "{error:?}"
        );

        // The targets agree with each other and differ from the ones before.
        let error = predicted
            .map_targets(|_, one| Ok(Arc::new(one.with_selection(&first, SelectionMode::Select)?)))
            .unwrap_err();
        assert!(
            matches!(error, Error::TargetElementsDiffer { ref target } if target == "wing"),
            "{error:?}"
        );
        assert!(
            error
                .to_string()
                .contains("than the other targets: select actors")
        );

        let error = predicted
            .map_targets(|_, _| Err(Error::NoSharedTimestamp))
            .unwrap_err();
        let Error::InTarget { target, source } = error else {
            panic!("{error:?}");
        };
        assert_eq!(target, "wing");
        assert!(matches!(*source, Error::NoSharedTimestamp));
    });
}

#[test]
fn targets_can_be_selected_annotated_predicted_and_scored_per_group() {
    for_each_dataset!(|rng, dataset, gaps| {
        let actors = random_selection(&mut rng, &dataset);
        let configs = configs();
        // The tables list every actor of the dataset.
        let tables = random_tables(&mut rng, &dataset, &configs);
        let subset = dataset
            .with_selection(&actors, SelectionMode::Select)
            .unwrap();
        let y_proba = random_probabilities(&mut rng, subset.num_samples(), &configs);
        let as_map: BTreeMap<_, _> = configs.iter().cloned().collect();
        let predicted = subset
            .with_target_annotations(tables.clone(), configs.clone(), gaps)
            .unwrap()
            .with_predictions(y_proba.clone(), as_map)
            .unwrap()
            .discretize(&thresholds())
            .unwrap();
        for (group, _) in subset.iter() {
            let of_group: BTreeSet<_> = subset
                .actors()
                .into_iter()
                .filter(|(id, _)| id == group)
                .collect();
            let of_group = SelectionSet::Specific(of_group);
            let selected = predicted
                .with_selection(&of_group, SelectionMode::Select)
                .unwrap();
            let alone: Vec<_> = configs
                .iter()
                .map(|(name, config)| {
                    let one = subset
                        .with_annotations_and_gaps(&tables[name], config.clone(), gaps)
                        .unwrap()
                        .with_predictions(y_proba[name].clone(), config.clone())
                        .unwrap()
                        .discretize(thresholds().get(name))
                        .unwrap()
                        .with_selection(&of_group, SelectionMode::Select)
                        .unwrap();
                    (name.clone(), one)
                })
                .collect();
            for (name, one) in &alone {
                assert_same_annotations!(selected.target(name).unwrap(), one);
                assert_same_predictions!(selected.target(name).unwrap(), one);
            }
            assert_same_scores!(selected, alone);
        }
    });
}

#[test]
fn predictions_can_be_replaced() {
    let mut rng = StdRng::seed_from_u64(0);
    let dataset = random_dataset!(Dyad, &mut rng);
    let (predicted, _) = predicted!(&mut rng, dataset, Gaps::Background);
    let configs = prediction_configs();
    let in_order = configs.clone().into_iter().collect();
    let other = random_probabilities(&mut rng, dataset.num_samples(), &in_order);
    let replaced = predicted
        .discretize(&BTreeMap::new())
        .unwrap()
        .with_predictions(other.clone(), configs)
        .unwrap();
    for (name, one) in replaced.iter() {
        assert_eq!(one.y_proba().to_array(), other[name].clone().into_dyn());
        assert!(one.y_pred().is_none());
    }
}

#[test]
fn errors_in_predictions_and_scores_name_the_target() {
    let mut rng = StdRng::seed_from_u64(0);
    let dataset = random_dataset!(Individual, &mut rng);
    let (predicted, _) = predicted!(&mut rng, dataset, Gaps::Background);
    let configs = prediction_configs();
    let in_order = configs.clone().into_iter().collect();
    let y_proba = random_probabilities(&mut rng, dataset.num_samples(), &in_order);

    let mut fewer = y_proba.clone();
    fewer.remove("chase");
    let error = predicted
        .with_predictions(fewer, configs.clone())
        .unwrap_err();
    assert!(
        matches!(&error, Error::TargetMismatch { argument: "y_proba", missing, .. } if missing == &["chase"])
    );
    let mut fewer = configs.clone();
    fewer.remove("wing");
    let error = predicted
        .with_predictions(y_proba.clone(), fewer)
        .unwrap_err();
    assert!(
        matches!(&error, Error::TargetMismatch { argument: "category_config", missing, .. } if missing == &["wing"])
    );
    let mut swapped = y_proba.clone();
    swapped.insert("chase".into(), y_proba["wing"].clone());
    let error = predicted.with_predictions(swapped, configs).unwrap_err();
    let Error::InTarget { target, source } = error else {
        panic!("{error:?}");
    };
    assert_eq!(target, "chase");
    assert!(matches!(*source, Error::PredictionShapeMismatch { .. }));

    // A target left out of the thresholds or of `ignore` is no error, a name
    // that is no target is one.
    let unknown = BTreeMap::from([("approach".to_string(), BTreeMap::new())]);
    let error = predicted.discretize(&unknown).unwrap_err();
    assert!(
        matches!(&error, Error::TargetMismatch { argument: "thresholds", missing, unknown, .. }
            if missing.is_empty() && unknown == &["approach"])
    );
    let discretized = predicted.discretize(&BTreeMap::new()).unwrap();
    let ignore = BTreeMap::from([("approach".to_string(), vec![])]);
    let error = discretized.confusion_timestamps(&ignore).unwrap_err();
    assert!(matches!(
        &error,
        Error::TargetMismatch {
            argument: "ignore",
            ..
        }
    ));

    // A category of another target.
    let of_other = BTreeMap::from([("wing".to_string(), vec!["chase".to_string()])]);
    let error = discretized
        .f1_score_annotations(0.0, &of_other)
        .unwrap_err();
    assert!(matches!(&error, Error::InTarget { target, .. } if target == "wing"));
    let error = predicted
        .f1_score_timestamps(0.0, &BTreeMap::new())
        .unwrap_err();
    assert!(matches!(&error, Error::InTarget { target, .. } if target == "wing"));
}

/// Twelve actors with ten timestamps in two groups. `code(target, actor, t)` is
/// the category code, with `target` an index into `configs`. A code past the
/// last category leaves a gap.
fn twelve_actors(
    configs: &ByTarget<Arc<CategoryConfig>>,
    gaps: Gaps,
    code: impl Fn(usize, usize, usize) -> u8,
) -> MultiTarget<Dataset<Individual<Annotated>, Annotated>> {
    let dataset =
        common::individual_dataset(&[(0, &[0, 1, 2, 3, 4, 5]), (1, &[6, 7, 8, 9, 10, 11])]);
    let tables = configs.iter().enumerate().map(|(target, (name, config))| {
        let elements: Vec<common::CodedElement<'_, _>> = dataset
            .keyed_elements()
            .into_iter()
            .enumerate()
            .map(|(i, (group, actor, element))| {
                let codes = (0..10).map(|t| code(target, i, t)).collect();
                (vec![group.unwrap(), actor], element, codes)
            })
            .collect();
        (name.clone(), common::table_of_codes(config, &elements))
    });
    dataset
        .with_target_annotations(tables.collect(), configs.clone(), gaps)
        .unwrap()
}

/// The categories of a target that some sample has.
fn shown<D: HasAnnotations>(dataset: &D) -> BTreeSet<u8> {
    dataset.y().codes().flatten().collect()
}

/// Two targets with a foreground category each, which few actors show.
fn rare_categories() -> MultiTarget<Dataset<Individual<Annotated>, Annotated>> {
    let configs = vec![
        ("wing".to_string(), config_of(&["none", "wing"], "none")),
        ("chase".to_string(), config_of(&["chase", "none"], "none")),
    ];
    let actors = [[0, 5, 9, 11], [1, 5, 7, 2]];
    twelve_actors(&configs, Gaps::Background, |target, actor, t| {
        let foreground = t < 3 && actors[target].contains(&actor);
        u8::from(foreground != (target == 1))
    })
}

/// A grouping of twelve actors into six blocks.
fn pairs_of_actors(annotated: &Dataset<Individual<Annotated>, Annotated>) -> UnitGrouping {
    let blocks = annotated.actors().into_iter().enumerate();
    let block_of = blocks.map(|(i, unit)| (unit, i % 6)).collect();
    UnitGrouping::new("Actor", block_of, (0..6).map(|i| i.to_string()).collect())
}

#[test]
fn folds_of_one_target_are_those_of_its_dataset() {
    let annotated = rare_categories();
    let names = ["wing".to_string()];
    for name in annotated.names() {
        let alone = annotated.target(name).unwrap();
        let one = MultiTarget::new(vec![(name.to_string(), Arc::clone(alone))]).unwrap();
        let grouping = pairs_of_actors(alone);
        let some = BTreeMap::from([(name.to_string(), names.to_vec())]);
        for seed in 0..20 {
            for grouping in [None, Some(&grouping)] {
                for categories in [None, (name == "wing").then_some(&some)] {
                    let required = categories.map(|_| &names[..]);
                    let mut rngs = [0; 2].map(|_| StdRng::seed_from_u64(seed));
                    let [a, b] = &mut rngs;
                    let folds = one.k_fold(3, categories, grouping, a);
                    let expected = alone.k_fold_validated(3, required, grouping, b);
                    match (folds, expected) {
                        (Ok(folds), Ok(expected)) => {
                            for (fold, (train, test)) in folds.iter().zip(&expected) {
                                assert_eq!(fold.0.first().actors(), train.actors());
                                assert_eq!(fold.1.first().actors(), test.actors());
                            }
                        }
                        (Err(a), Err(b)) => {
                            let of_target = format!(" of target {name:?}");
                            assert_eq!(a.to_string().replace(&of_target, ""), b.to_string());
                        }
                        (a, b) => panic!("{} {}", a.is_ok(), b.is_ok()),
                    }
                    let size = Proportion::Fraction(0.4);
                    let (x, y) = one.split(&size, categories, grouping, a).unwrap();
                    let (train, test) =
                        alone.split_validated(&size, required, grouping, b).unwrap();
                    assert_eq!(x.first().actors(), train.actors());
                    assert_eq!(y.first().actors(), test.actors());
                    // Both drew the same number of random values.
                    assert_eq!(a.r#gen::<u64>(), b.r#gen::<u64>());
                }
            }
        }
    }
}

/// Fails unless `parts` have the actors of `annotated`, and each of them the
/// categories and the same actors in every target.
macro_rules! assert_parts_cover {
    ($annotated:expr, $parts:expr) => {{
        let parts = $parts;
        let mut actors: Vec<_> = parts.iter().flat_map(|p| p.first().actors()).collect();
        actors.sort();
        let everyone: Vec<_> = $annotated.first().actors().into_iter().collect();
        assert_eq!(actors, everyone);
        for part in &parts {
            assert_eq!(part.names(), $annotated.names());
            for (name, target) in part.iter() {
                let n_categories = target.category_config().categories().len() as u8;
                assert_eq!(shown(&**target), (0..n_categories).collect(), "{name}");
                assert_eq!(target.actors(), part.first().actors());
            }
        }
    }};
}

#[test]
fn every_part_holds_every_category_of_every_target() {
    let annotated = rare_categories();
    let grouping = pairs_of_actors(annotated.first());
    for seed in 0..50 {
        for grouping in [None, Some(&grouping)] {
            let mut rng = StdRng::seed_from_u64(seed);
            let folds = annotated.k_fold(2, None, grouping, &mut rng).unwrap();
            assert!(folds.iter().all(|(train, test)| {
                train.first().actors().is_disjoint(&test.first().actors())
            }));
            let tests: Vec<_> = folds.into_iter().map(|(_, test)| test).collect();
            assert_parts_cover!(annotated, tests);
            let size = Proportion::Count(6);
            let (a, b) = annotated.split(&size, None, grouping, &mut rng).unwrap();
            assert_eq!(a.first().actors().len(), 6);
            assert_parts_cover!(annotated, [a, b]);
            if let Some(grouping) = grouping {
                assert_blocks_stay_together(&annotated, grouping, seed);
            }
        }
    }
}

/// Fails if a fold has one actor of a pair only.
fn assert_blocks_stay_together(
    annotated: &MultiTarget<Dataset<Individual<Annotated>, Annotated>>,
    grouping: &UnitGrouping,
    seed: u64,
) {
    let everyone: Vec<_> = annotated.first().actors().into_iter().collect();
    let mut rng = StdRng::seed_from_u64(seed);
    for (_, test) in annotated.k_fold(2, None, Some(grouping), &mut rng).unwrap() {
        let actors = test.first().actors();
        for i in 0..6 {
            assert_eq!(
                actors.contains(&everyone[i]),
                actors.contains(&everyone[i + 6])
            );
        }
    }
}

#[test]
fn folds_of_dyads_hold_every_category_of_every_target() {
    let mut rng = StdRng::seed_from_u64(1);
    let mut folded = 0;
    for _ in 0..20 {
        let dataset = random_dataset!(Dyad, &mut rng);
        let configs = configs();
        let tables = random_tables(&mut rng, &dataset, &configs);
        let annotated = dataset
            .with_target_annotations(tables, configs, Gaps::Background)
            .unwrap();
        // The random labels of few dyads do not always allow two folds.
        if let Ok(folds) = annotated.k_fold(2, None, None, &mut rng) {
            let tests: Vec<_> = folds.into_iter().map(|(_, test)| test).collect();
            assert_parts_cover!(annotated, tests);
            folded += 1;
        }
    }
    assert!(folded > 5, "{folded}");
}

#[test]
fn a_search_that_gives_up_names_the_target() {
    // The actors that show each of ten targets. Four folds exist, and the
    // search does not find them for every seed.
    let actors = [
        vec![0, 6, 7, 9],
        vec![2, 3, 4, 7, 10],
        vec![0, 1, 5, 7, 8],
        vec![0, 2, 3, 5, 6],
        vec![4, 5, 6, 9, 11],
        vec![2, 4, 7, 10, 11],
        vec![2, 3, 5, 7, 10],
        vec![0, 6, 7, 8, 9],
        vec![2, 3, 4, 5, 11],
        vec![3, 5, 6, 7, 8],
    ];
    let configs: ByTarget<_> = (0..actors.len())
        .map(|i| (format!("t{i}"), config_of(&["no", "yes"], "no")))
        .collect();
    let annotated = twelve_actors(&configs, Gaps::Background, |target, actor, t| {
        u8::from(t == 0 && actors[target].contains(&actor))
    });
    let (mut found, mut gave_up) = (0, 0);
    for seed in 0..50 {
        match annotated.k_fold(4, None, None, &mut StdRng::seed_from_u64(seed)) {
            Ok(_) => found += 1,
            Err(Error::NoCoverageFound {
                category, carriers, ..
            }) => {
                assert_eq!((category.as_str(), carriers), ("'yes' of target \"t0\"", 4));
                gave_up += 1;
            }
            Err(error) => panic!("{error}"),
        }
    }
    assert!(found > 0 && gave_up > 0, "{found} {gave_up}");
}

/// Fails unless too few actors carry a category of a target, given as `target/category`.
fn assert_too_few_carriers<T>(result: Result<T>, category: &str, carriers: usize) {
    let error = result.err().expect("too few carriers");
    let (target, category) = category.split_once('/').expect("a target and a category");
    let expected =
        format!("category '{category}' of target {target:?} occurs only for {carriers} actor");
    assert!(error.to_string().starts_with(&expected), "{error}");
}

#[test]
fn a_target_left_out_of_the_categories_requires_nothing() {
    let annotated = rare_categories();
    let of = |categories: &[(&str, &[&str])]| -> BTreeMap<String, Vec<String>> {
        let owned = |names: &[&str]| names.iter().map(|name| name.to_string()).collect();
        let entries = categories.iter();
        entries
            .map(|(name, names)| (name.to_string(), owned(names)))
            .collect()
    };
    let k_fold = |k, categories: &BTreeMap<_, _>| {
        annotated.k_fold(k, Some(categories), None, &mut StdRng::seed_from_u64(0))
    };
    // Four actors show each foreground category.
    let folds = annotated.k_fold(5, None, None, &mut StdRng::seed_from_u64(0));
    assert_too_few_carriers(folds, "wing/wing", 4);
    let folds = k_fold(5, &of(&[("chase", &["chase"])]));
    assert_too_few_carriers(folds, "chase/chase", 4);
    for categories in [
        of(&[]),
        of(&[("wing", &["none"])]),
        of(&[("wing", &["none"]), ("chase", &["none"])]),
    ] {
        assert_eq!(k_fold(5, &categories).unwrap().len(), 5);
    }
    let folds = k_fold(4, &of(&[("chase", &["chase"])])).unwrap();
    for (train, test) in &folds {
        for part in [train, test] {
            assert!(shown(&**part.target("chase").unwrap()).contains(&0));
        }
    }

    // One actor alone shows "chase".
    let configs = annotated.category_configs();
    let lone = twelve_actors(
        &configs,
        Gaps::Background,
        |target, actor, t| match target {
            0 => u8::from(t < 3),
            _ => u8::from(t > 2 || actor != 4),
        },
    );
    let split = |categories: Option<&BTreeMap<_, _>>| {
        let rng = &mut StdRng::seed_from_u64(0);
        lone.split(&Proportion::Fraction(0.5), categories, None, rng)
    };
    assert_too_few_carriers(split(None), "chase/chase", 1);
    let (a, b) = split(Some(&of(&[("wing", &["wing"]), ("chase", &["none"])]))).unwrap();
    assert_eq!(a.first().actors().len(), 6);
    assert_eq!(b.first().actors().len(), 6);

    let error = k_fold(3, &of(&[("approach", &[])])).unwrap_err();
    assert!(matches!(
        error,
        Error::TargetMismatch {
            argument: "categories",
            ..
        }
    ));
    let error = k_fold(3, &of(&[("chase", &["wing"])])).unwrap_err();
    assert!(
        matches!(&error, Error::InTarget { target, source }
            if target == "chase" && matches!(**source, Error::InvalidCategory { .. })),
        "{error:?}"
    );
}

#[test]
fn unlabeled_time_never_covers_a_category_of_the_next_target() {
    let configs = wing_and_chase();
    // Everyone has unlabeled time in both targets. One actor alone shows the
    // first category of the second.
    let annotated = twelve_actors(&configs, Gaps::Unlabeled, |target, actor, t| match t {
        0..3 => 2,
        3 if target == 0 || actor == 4 => 0,
        _ => 1,
    });
    let folds = annotated.k_fold(2, None, None, &mut StdRng::seed_from_u64(0));
    assert_too_few_carriers(folds, "chase/none", 1);
}

#[test]
fn folds_cover_at_most_256_categories_in_all_targets() {
    let many = |n: usize| {
        let names: Vec<String> = (0..n).map(|i| format!("c{i}")).collect();
        Arc::new(CategoryConfig::new(names, "c0").unwrap())
    };
    let last = BTreeMap::from([("b".to_string(), vec!["c127".to_string()])]);
    for (n_first, fits) in [(128, true), (129, false)] {
        let configs = vec![
            ("a".to_string(), many(n_first)),
            ("b".to_string(), many(128)),
        ];
        // Three actors show the last category of the second target.
        let annotated = twelve_actors(&configs, Gaps::Background, |target, actor, t| {
            if target == 1 && actor < 3 && t == 0 {
                127
            } else {
                0
            }
        });
        let folds = annotated.k_fold(3, Some(&last), None, &mut StdRng::seed_from_u64(0));
        if !fits {
            let error = folds.unwrap_err();
            assert!(
                matches!(error, Error::TooManyCategoriesInFolds { count: 257 }),
                "{error:?}"
            );
            continue;
        }
        for (_, test) in folds.unwrap() {
            assert!(shown(&**test.target("b").unwrap()).contains(&127));
        }
    }
}

type Sizes = BTreeMap<CategorySpec, Proportion>;

fn sizes_of(sizes: &[(&str, Proportion)]) -> Sizes {
    let entries = sizes.iter().cloned();
    entries
        .map(|(name, size)| (CategorySpec::Single(name.into()), size))
        .collect()
}

fn by_target<T: Clone>(values: &[(&str, T)]) -> BTreeMap<String, T> {
    let entries = values.iter().cloned();
    entries
        .map(|(name, value)| (name.to_string(), value))
        .collect()
}

/// The labels of `sample` for one target.
fn column(sample: &TargetSample, target: usize) -> Vec<Option<u8>> {
    match &sample.y {
        TargetCodes::Dense(y) => y.column(target).mapv(Some).to_vec(),
        TargetCodes::Sparse(y) => {
            let y = y.column(target).mapv(|y| (!y.is_nan()).then_some(y as u8));
            y.to_vec()
        }
    }
}

/// Every timestamp of a dataset, in the order of its samples.
macro_rules! timestamps {
    ($dataset:expr) => {
        $dataset
            .elements()
            .into_iter()
            .flat_map(|e| e.trajectory().timestamps().iter().collect::<Vec<_>>())
            .collect::<Vec<f64>>()
    };
}

#[test]
fn rows_of_one_target_are_those_of_a_sampler() {
    for_each_dataset!(|rng, dataset, gaps| {
        let config = config_of(&["chase", "none", "wing"], "none");
        let table = random_table(&mut rng, &dataset, &config);
        let alone = Arc::new(
            dataset
                .with_annotations_and_gaps(&table, config.clone(), gaps)
                .unwrap(),
        );
        let one = MultiTarget::new(vec![("a".into(), Arc::clone(&alone))]).unwrap();
        let sizes = BTreeMap::from([
            (
                CategorySpec::Single("none".into()),
                Proportion::Fraction(0.3),
            ),
            (
                CategorySpec::Multiple(vec!["chase".into(), "wing".into()]),
                Proportion::Count(9),
            ),
        ]);
        let labels = codes(alone.y());
        let labeled = (0..labels.len()).filter(|&i| labels[i].is_some());
        for pinned in [vec![], labeled.step_by(7).collect()] {
            let mut rngs = [0; 2].map(|_| StdRng::seed_from_u64(3));
            let [a, b] = &mut rngs;
            let sample = one
                .sample_by_categories(
                    &by_target(&[("a", sizes.clone())]),
                    &common::TimestampExtractor,
                    pinned.clone(),
                    1,
                    a,
                )
                .unwrap();
            let (x, y, subset, _) = alone
                .sampler(Some(0))
                .with_pinned(pinned)
                .unwrap()
                .sample_by_categories(&sizes, 1, &common::TimestampExtractor, None, Some(&mut *b))
                .unwrap();
            assert_eq!(sample.x, x);
            assert_eq!(
                sample.category_configs,
                [("a".to_string(), Arc::new(subset))]
            );
            assert_eq!(column(&sample, 0), y.mapv(Some).to_vec());
            assert_eq!(a.r#gen::<u64>(), b.r#gen::<u64>());
        }
    });
}

#[test]
fn drawn_rows_bring_the_labels_of_every_target() {
    for_each_dataset!(|rng, dataset, gaps| {
        let configs = configs();
        let tables = random_tables(&mut rng, &dataset, &configs);
        let annotated = dataset
            .with_target_annotations(tables, configs.clone(), gaps)
            .unwrap();
        let timestamps = timestamps!(dataset);
        let labels: Vec<_> = annotated.iter().map(|(_, one)| codes(one.y())).collect();
        let everything = |config: &CategoryConfig| -> Sizes {
            let names = config.categories().iter();
            names
                .map(|name| {
                    (
                        CategorySpec::Single(name.clone()),
                        Proportion::Fraction(1.0),
                    )
                })
                .collect()
        };
        // Every labeled row of the categories listed, for any set of targets.
        for listed in [
            vec![0],
            vec![1],
            vec![2],
            vec![0, 1],
            vec![2, 1],
            vec![0, 1, 2],
        ] {
            let sizes = listed
                .iter()
                .map(|&i: &usize| (configs[i].0.clone(), everything(&configs[i].1)))
                .collect();
            let expected: Vec<usize> = (0..timestamps.len())
                .filter(|&row| listed.iter().any(|&i| labels[i][row].is_some()))
                .collect();
            let sample = annotated
                .sample_by_categories(&sizes, &common::TimestampExtractor, vec![], 1, &mut rng)
                .unwrap();
            assert_eq!(sample.category_configs, configs);
            let of_rows: Vec<f64> = expected.iter().map(|&row| timestamps[row]).collect();
            assert_eq!(sample.x.column(0).to_vec(), of_rows);
            for (target, labels) in labels.iter().enumerate() {
                let of_rows: Vec<_> = expected.iter().map(|&row| labels[row]).collect();
                assert_eq!(column(&sample, target), of_rows);
            }
            let sparse = matches!(sample.y, TargetCodes::Sparse(_));
            assert_eq!(sparse, gaps == Gaps::Unlabeled);
        }
    });
}

/// Rows drawn from `annotated`, as positions in the dataset.
fn rows_drawn(
    annotated: &MultiTarget<Dataset<Individual<Annotated>, Annotated>>,
    sizes: &BTreeMap<String, Sizes>,
    pinned: Vec<usize>,
) -> Result<Vec<usize>> {
    let mut rng = StdRng::seed_from_u64(0);
    annotated.subsample_by_categories(sizes, pinned, 1, &mut rng)
}

#[test]
fn a_row_with_two_behaviors_counts_for_both() {
    let configs = wing_and_chase();
    // Wing at the timestamps 0 to 4, chase at 0 to 7.
    let annotated = twelve_actors(&configs, Gaps::Unlabeled, |target, _, t| {
        u8::from(t < if target == 0 { 5 } else { 8 })
    });
    let count = |wing, chase| {
        let sizes = by_target(&[
            ("wing", sizes_of(&[("wing", wing)])),
            ("chase", sizes_of(&[("chase", chase)])),
        ]);
        rows_drawn(&annotated, &sizes, vec![]).unwrap().len()
    };
    let (rows, all) = (Proportion::Count, Proportion::Fraction(1.0));
    // All rows with wing show chase too.
    assert_eq!(count(rows(20), rows(20)), 20);
    assert_eq!(count(rows(20), rows(15)), 20);
    assert_eq!(count(rows(20), rows(50)), 50);
    assert_eq!(count(all.clone(), rows(20)), 60);
    assert_eq!(count(rows(1), all), 96);

    // A target drawn later can add rows with a category drawn before.
    let sizes = by_target(&[
        ("wing", sizes_of(&[("wing", rows(20))])),
        ("chase", sizes_of(&[("chase", Proportion::Fraction(1.0))])),
    ]);
    let drawn = rows_drawn(&annotated, &sizes, vec![]).unwrap();
    assert_eq!(drawn.iter().filter(|&row| row % 10 < 5).count(), 60);
    // The other order needs no more rows with chase than those with wing.
    let other_order: Vec<_> = ["chase", "wing"]
        .map(|name| {
            (
                name.to_string(),
                Arc::clone(annotated.target(name).unwrap()),
            )
        })
        .into();
    let other_order = MultiTarget::new(other_order).unwrap();
    let sizes = by_target(&[
        ("wing", sizes_of(&[("wing", rows(20))])),
        ("chase", sizes_of(&[("chase", rows(20))])),
    ]);
    assert_eq!(rows_drawn(&annotated, &sizes, vec![]).unwrap().len(), 20);
    assert!(rows_drawn(&other_order, &sizes, vec![]).unwrap().len() > 20);
}

#[test]
fn pinned_rows_come_back_and_count_toward_the_sizes() {
    let configs = wing_and_chase();
    // Wing at the timestamps 0 to 4, chase at 5 to 7, nothing known at 8 and 9.
    let annotated = twelve_actors(&configs, Gaps::Unlabeled, |target, _, t| {
        match (target, t) {
            (0, 0..5) | (1, 5..8) => 1,
            _ => 2,
        }
    });
    let sizes = by_target(&[
        ("wing", sizes_of(&[("wing", Proportion::Count(12))])),
        ("chase", sizes_of(&[("chase", Proportion::Count(6))])),
    ]);
    let pinned = vec![9, 118, 0, 11, 5, 9];
    let drawn = rows_drawn(&annotated, &sizes, pinned.clone()).unwrap();
    assert!(drawn.is_sorted());
    assert!(pinned.iter().all(|row| drawn.contains(row)));
    let with = |timestamps: std::ops::Range<usize>| {
        drawn
            .iter()
            .filter(|&row| timestamps.contains(&(row % 10)))
            .count()
    };
    assert_eq!((with(0..5), with(5..8), with(8..10)), (12, 6, 2));

    // Without sizes, the pinned rows alone.
    let drawn = rows_drawn(&annotated, &BTreeMap::new(), pinned).unwrap();
    assert_eq!(drawn, [0, 5, 9, 11, 118]);
    let sample = annotated
        .sample_by_categories(
            &BTreeMap::new(),
            &common::TimestampExtractor,
            vec![5, 9],
            1,
            &mut StdRng::seed_from_u64(0),
        )
        .unwrap();
    assert_eq!(sample.x.column(0).to_vec(), [5.0, 9.0]);
    assert_eq!(column(&sample, 0), [None, None]);
    assert_eq!(column(&sample, 1), [Some(1), None]);

    for sizes in [&sizes, &BTreeMap::new()] {
        let error = rows_drawn(&annotated, sizes, vec![3, 120, 130, 125]).unwrap_err();
        assert!(matches!(
            error,
            Error::IndexOutOfRange {
                index: 120,
                total: 120
            }
        ));
    }
}

#[test]
fn errors_in_the_sizes_name_the_target() {
    let annotated = rare_categories();
    let draw = |target: &str, category: &str, size| {
        let sizes = by_target(&[(target, sizes_of(&[(category, size)]))]);
        rows_drawn(&annotated, &sizes, vec![]).unwrap_err()
    };
    let error = draw("approach", "none", Proportion::Count(1));
    assert!(matches!(
        error,
        Error::TargetMismatch {
            argument: "category_sizes",
            ..
        }
    ));
    let error = draw("chase", "wing", Proportion::Count(1));
    assert!(matches!(&error, Error::InTarget { target, source }
            if target == "chase" && matches!(**source, Error::InvalidCategory { .. })));
    // 12 of the 120 rows show "wing".
    for (size, message) in [
        (
            Proportion::Count(0),
            "samples of 'wing' cannot be drawn with the size 0. 12 samples are available",
        ),
        (
            Proportion::Fraction(0.01),
            "samples of 'wing' cannot be drawn with the size 0.01. 12 samples are available",
        ),
        (
            Proportion::Fraction(1.5),
            "the fraction 1.5 of the samples of 'wing' is above 1",
        ),
    ] {
        let expected = format!("target \"wing\": {message}");
        assert_eq!(draw("wing", "wing", size.clone()).to_string(), expected);
        // Pinned rows do not hide a size that gives no row.
        let sizes = by_target(&[("wing", sizes_of(&[("wing", size)]))]);
        let error = rows_drawn(&annotated, &sizes, (0..120).collect()).unwrap_err();
        assert_eq!(error.to_string(), expected);
    }
}

#[test]
fn a_category_without_rows_draws_nothing() {
    let annotated = twelve_actors(&wing_and_chase(), Gaps::Background, |target, _, t| {
        u8::from(target == 0 && t < 5)
    });
    let sizes = by_target(&[("chase", sizes_of(&[("chase", Proportion::Count(5))]))]);
    assert!(rows_drawn(&annotated, &sizes, vec![]).unwrap().is_empty());
}

/// Has sources for some groups only.
struct LacksGroup;

impl<E: Element> Extractor<E> for LacksGroup {
    fn num_features(&self) -> usize {
        3
    }

    fn extract(&self, _: &E, _: &[usize], _: &mut ArrayViewMut2<'_, f64>) {
        panic!("extracted without sources")
    }

    fn validate_keyed(&self, keyed: &[KeyedElement<'_, E>]) -> Result<()> {
        match keyed
            .iter()
            .find(|(group, _, _)| *group != Some(&Id::I64(0)))
        {
            Some(_) => Err(Error::NotFitted),
            None => Ok(()),
        }
    }
}

#[test]
fn a_draw_checks_the_extractor_against_every_group() {
    let annotated = rare_categories();
    let sizes = by_target(&[("wing", sizes_of(&[("wing", Proportion::Count(1))]))]);
    let rng = &mut StdRng::seed_from_u64(0);
    let drawn = annotated.sample_by_categories(&sizes, &LacksGroup, vec![], 1, rng);
    assert!(matches!(drawn, Err(Error::NotFitted)));

    let ones = common::OnesExtractor { n_features: 3 };
    let drawn = annotated
        .sample_by_categories(&sizes, &ones, vec![0, 1], 1, rng)
        .unwrap();
    assert!(drawn.x.is_standard_layout());
    assert_eq!(drawn.x, Array2::<f64>::ones((drawn.x.nrows(), 3)));
}

/// Weights the distance to the mean of each category. Everything `fit` receives
/// changes the probabilities.
#[derive(Clone)]
struct NearestMean {
    seed: u32,
    means: Option<Vec<Array1<f64>>>,
}

fn nearest_mean() -> NearestMean {
    NearestMean {
        seed: 0,
        means: None,
    }
}

impl Model for NearestMean {
    fn with_random_state(&self, seed: u32) -> Result<Self> {
        Ok(Self { seed, means: None })
    }

    fn fit(&self, x: ArrayView2<f64>, y: &[u8], sample_weight: Option<&[f64]>) -> Result<Self> {
        let n_categories = usize::from(*y.iter().max().unwrap()) + 1;
        let mut sums = vec![Array1::zeros(x.ncols()); n_categories];
        for (i, (row, &code)) in x.rows().into_iter().zip(y).enumerate() {
            let weight = sample_weight.map_or(0.7, |weights| weights[i]);
            sums[usize::from(code)].scaled_add(weight, &row);
        }
        let n = y.len() as f64;
        Ok(Self {
            seed: self.seed,
            means: Some(sums.into_iter().map(|sum| sum / n).collect()),
        })
    }

    fn predict_proba(&self, x: ArrayView2<f64>) -> Result<Array2<f64>> {
        let means = self.means.as_ref().ok_or(Error::NotFitted)?;
        let offset = 1.0 + f64::from(self.seed % 1000);
        let mut proba = Array2::from_shape_fn((x.nrows(), means.len()), |(row, code)| {
            offset + (&x.row(row) - &means[code]).mapv(f64::abs).sum()
        });
        for mut row in proba.rows_mut() {
            let sum = row.sum();
            row /= sum;
        }
        Ok(proba)
    }

    fn is_fitted(&self) -> bool {
        self.means.is_some()
    }
}

/// One [`NearestMean`] per target, fitted on the rows labeled for it.
struct PerTarget {
    fitted: Vec<NearestMean>,
    supports_unlabeled: bool,
    fits: Cell<usize>,
}

fn per_target() -> PerTarget {
    PerTarget {
        fitted: Vec::new(),
        supports_unlabeled: true,
        fits: Cell::new(0),
    }
}

impl MultiTargetModel for PerTarget {
    fn fit(
        &self,
        x: ArrayView2<'_, f64>,
        y: ArrayView2<'_, f32>,
        sample_weight: Option<ArrayView2<'_, f64>>,
        random_state: u32,
    ) -> Result<Self> {
        self.fits.set(self.fits.get() + 1);
        let fit = |target: usize| {
            let rows: Vec<usize> = (0..y.nrows())
                .filter(|&i| !y[[i, target]].is_nan())
                .collect();
            let labels: Vec<u8> = rows.iter().map(|&i| y[[i, target]] as u8).collect();
            let weights = sample_weight.map(|weights| {
                for i in 0..y.nrows() {
                    assert_eq!(weights[[i, target]] == 0.0, y[[i, target]].is_nan());
                }
                rows.iter()
                    .map(|&i| weights[[i, target]])
                    .collect::<Vec<_>>()
            });
            nearest_mean().with_random_state(random_state)?.fit(
                x.select(Axis(0), &rows).view(),
                &labels,
                weights.as_deref(),
            )
        };
        Ok(Self {
            fitted: (0..y.ncols()).map(fit).collect::<Result<_>>()?,
            ..per_target()
        })
    }

    fn predict_proba(&self, x: ArrayView2<'_, f64>) -> Result<Vec<Array2<f64>>> {
        self.fitted.iter().map(|one| one.predict_proba(x)).collect()
    }

    fn is_fitted(&self) -> bool {
        !self.fitted.is_empty()
    }

    fn supports_unlabeled(&self) -> bool {
        self.supports_unlabeled
    }
}

/// Draws half of the rows of every category, then lets `F` change the sample.
struct DrawHalf<F>(F);

fn half_of(config: &CategoryConfig) -> Sizes {
    let names = config.categories().iter();
    names
        .map(|name| {
            (
                CategorySpec::Single(name.clone()),
                Proportion::Fraction(0.5),
            )
        })
        .collect()
}

type Individuals = Dataset<Individual<Annotated>, Annotated>;

fn half_of_rows(train: &MultiTarget<Individuals>, random_state: u32) -> Result<TargetSample> {
    let configs = train.category_configs().into_iter();
    let sizes = configs
        .map(|(name, config)| (name, half_of(&config)))
        .collect();
    let mut rng = StdRng::seed_from_u64(u64::from(random_state));
    train.sample_by_categories(&sizes, &common::TimestampExtractor, vec![], 1, &mut rng)
}

impl<F: Fn(TargetSample) -> TargetSample> MultiTargetSamplingFunction<Individuals> for DrawHalf<F> {
    fn sample(&self, train: &MultiTarget<Individuals>, random_state: u32) -> Result<TargetSample> {
        half_of_rows(train, random_state).map(&self.0)
    }
}

struct DrawHalfOfOneTarget;

impl SamplingFunction<Individuals, Individual<Annotated>> for DrawHalfOfOneTarget {
    fn sample(
        &self,
        train: &Individuals,
        _extractor: &dyn Extractor<Individual<Annotated>>,
        random_state: u32,
    ) -> Result<(Array2<f64>, Vec<u8>, Arc<CategoryConfig>)> {
        let mut rng = StdRng::seed_from_u64(u64::from(random_state));
        let sizes = half_of(train.category_config());
        let (x, y, _, _) = train.sampler(Some(0)).sample_by_categories(
            &sizes,
            1,
            &common::TimestampExtractor,
            None,
            Some(&mut rng),
        )?;
        Ok((x, y.to_vec(), Arc::clone(train.category_config())))
    }
}

#[test]
fn cross_prediction_of_one_target_is_that_of_its_dataset() {
    let annotated = rare_categories();
    for name in annotated.names() {
        let alone = annotated.target(name).unwrap();
        let one = MultiTarget::new(vec![(name.to_string(), Arc::clone(alone))]).unwrap();
        let grouping = pairs_of_actors(alone);
        let background = vec!["none".to_string()];
        let some = BTreeMap::from([(name.to_string(), background.clone())]);
        for (seed, k, categories, grouping) in [
            (0, 2, None, None),
            (1, 2, None, None),
            (2, 2, None, Some(&grouping)),
            // Four actors in three blocks show the foreground category.
            (3, 5, Some(&some), None),
            (4, 5, Some(&some), Some(&grouping)),
        ] {
            let required = categories.map(|_| &background[..]);
            for weighting in [SampleWeighting::Unweighted, SampleWeighting::Balanced] {
                let extractor = &common::TimestampExtractor;
                let draw = DrawHalf(|sample| sample);
                let cross_predict = |categories, rng: &mut StdRng| {
                    let model = per_target();
                    one.k_fold_predict(
                        k, categories, grouping, &model, extractor, &draw, weighting, rng,
                    )
                };
                let mut rngs = [0; 2].map(|_| StdRng::seed_from_u64(seed));
                let [a, b] = &mut rngs;
                if categories.is_some() {
                    assert!(matches!(
                        cross_predict(None, &mut a.clone()),
                        Err(Error::InsufficientCategoryCoverage { .. })
                    ));
                }
                let predicted = cross_predict(categories, a).unwrap();
                let expected = alone
                    .k_fold_predict(
                        k,
                        required,
                        grouping,
                        &nearest_mean(),
                        extractor,
                        &DrawHalfOfOneTarget,
                        weighting,
                        b,
                    )
                    .unwrap();
                let predicted = predicted.first();
                assert_eq!(
                    predicted.y_proba().to_array(),
                    expected.y_proba().to_array()
                );
                assert_eq!(
                    predicted.prediction_category_config(),
                    expected.prediction_category_config()
                );
                assert_eq!(a.r#gen::<u64>(), b.r#gen::<u64>());
            }
        }
    }
}

fn actors_of(dataset: &Individuals) -> SelectionSet {
    SelectionSet::Specific(dataset.actors().into_iter().collect())
}

#[test]
fn a_fold_of_one_target_has_the_model_that_fit_trains() {
    let annotated = rare_categories();
    let extractor = &common::TimestampExtractor;
    for name in annotated.names() {
        let alone = annotated.target(name).unwrap();
        for weighting in [
            SampleWeighting::Unweighted,
            SampleWeighting::Balanced,
            SampleWeighting::Custom(&common::DoubleTheCode),
        ] {
            let (model, draw) = (nearest_mean(), DrawHalfOfOneTarget);
            let mut rng = StdRng::seed_from_u64(5);
            let predicted = alone
                .k_fold_predict(
                    3,
                    None,
                    None,
                    &model,
                    extractor,
                    &draw,
                    weighting,
                    &mut rng.clone(),
                )
                .unwrap();
            for (train, test) in alone.k_fold_validated(3, None, None, &mut rng).unwrap() {
                let (fitted, config) = train
                    .fit(&model, extractor, &draw, weighting, &mut rng)
                    .unwrap();
                assert_eq!(&config, alone.category_config());
                let by_fit = test.predict(&fitted, extractor, config).unwrap();
                let of_fold = predicted
                    .with_selection(&actors_of(&test), SelectionMode::Select)
                    .unwrap();
                assert_eq!(by_fit.y_proba().to_array(), of_fold.y_proba().to_array());
            }
            assert!(!model.is_fitted());
        }
    }
}

#[test]
fn cross_prediction_is_a_loop_over_the_folds() {
    let dense = rare_categories();
    let configs = dense.category_configs();
    // Every third timestamp is unlabeled in one target or the other.
    let sparse = twelve_actors(&configs, Gaps::Unlabeled, |target, actor, t| {
        if (actor + t) % 3 == target {
            return 2;
        }
        u8::from((actor + t) % 4 == 0)
    });
    for annotated in [dense, sparse] {
        let extractor = &common::TimestampExtractor;
        let draw = DrawHalf(|sample| sample);
        // Four actors of the dense labels show each foreground category.
        let none_required = BTreeMap::new();
        for (k, categories, balanced) in [
            (3, None, true),
            (3, None, false),
            (5, Some(&none_required), true),
            (5, Some(&none_required), false),
        ] {
            let weighting = if balanced {
                SampleWeighting::Balanced
            } else {
                SampleWeighting::Unweighted
            };
            let mut rng = StdRng::seed_from_u64(5);
            let predicted = annotated
                .k_fold_predict(
                    k,
                    categories,
                    None,
                    &per_target(),
                    extractor,
                    &draw,
                    weighting,
                    &mut rng,
                )
                .unwrap();
            assert_eq!(predicted.names(), annotated.names());

            let mut rng = StdRng::seed_from_u64(5);
            for (train, test) in annotated.k_fold(k, categories, None, &mut rng).unwrap() {
                let (trained, trained_configs) = train
                    .fit(&per_target(), extractor, &draw, weighting, &mut rng.clone())
                    .unwrap();
                let (model_seed, sample_seed) = (rng.next_u32(), rng.next_u32());
                let sample = half_of_rows(&train, sample_seed).unwrap();
                let y = match &sample.y {
                    TargetCodes::Dense(y) => y.mapv(f32::from),
                    TargetCodes::Sparse(y) => y.clone(),
                };
                // The balanced weights of a target sum to its labeled rows.
                let mut weights = Array2::zeros(y.dim());
                for (target, labels) in y.columns().into_iter().enumerate() {
                    let count = |code: f32| labels.iter().filter(|&&y| y == code).count() as f64;
                    let labeled = count(0.0) + count(1.0);
                    for (row, &code) in labels.iter().enumerate().filter(|(_, y)| !y.is_nan()) {
                        weights[[row, target]] = labeled / (2.0 * count(code));
                    }
                    assert!((weights.column(target).sum() - labeled).abs() < 1e-9);
                }
                let weights = balanced.then(|| weights.view());
                let fitted = per_target()
                    .fit(sample.x.view(), y.view(), weights, model_seed)
                    .unwrap();
                let configs = sample.category_configs;
                assert_eq!(trained_configs, configs);
                let expected = test.predict(&fitted, extractor, configs).unwrap();
                let by_fit = test.predict(&trained, extractor, trained_configs).unwrap();
                let of_fold = predicted
                    .with_selection(&actors_of(test.first()), SelectionMode::Select)
                    .unwrap();
                for predictions in [of_fold, by_fit] {
                    for ((name, got), (_, expected)) in predictions.iter().zip(expected.iter()) {
                        assert_eq!(
                            got.y_proba().to_array(),
                            expected.y_proba().to_array(),
                            "{name}"
                        );
                    }
                }
            }
        }
    }
}

/// The error of a cross-prediction whose draw is changed by `change`.
fn refused(
    annotated: &MultiTarget<Individuals>,
    model: &PerTarget,
    weighting: SampleWeighting<'_>,
    change: impl Fn(TargetSample) -> TargetSample,
) -> Error {
    let mut rng = StdRng::seed_from_u64(0);
    let error = annotated
        .k_fold_predict(
            2,
            None,
            None,
            model,
            &common::TimestampExtractor,
            &DrawHalf(change),
            weighting,
            &mut rng,
        )
        .unwrap_err();
    assert_eq!(model.fits.get(), 0, "refused before any fit: {error}");
    match error {
        Error::InFold { fold, source } => {
            assert_eq!(fold, 1);
            *source
        }
        error => error,
    }
}

#[test]
fn drawn_labels_have_to_fit_the_targets() {
    let annotated = rare_categories();
    let with_labels = |change: &dyn Fn(Array2<f32>) -> Array2<f32>| {
        refused(
            &annotated,
            &per_target(),
            SampleWeighting::Balanced,
            |sample| {
                let TargetCodes::Dense(y) = &sample.y else {
                    panic!("dense labels")
                };
                let y = TargetCodes::Sparse(change(y.mapv(f32::from)));
                TargetSample { y, ..sample }
            },
        )
    };
    let error = with_labels(&|y| y.slice(s![1.., ..]).to_owned());
    assert!(
        matches!(error, Error::LabelShapeMismatch { expected: (n, 2), got: (m, 2) } if n == m + 1)
    );
    let error = with_labels(&|y| y.slice(s![.., ..1]).to_owned());
    assert!(matches!(
        error,
        Error::LabelShapeMismatch { got: (_, 1), .. }
    ));

    let in_chase = |error: Error| match error {
        Error::InTarget { target, source } if target == "chase" => *source,
        error => panic!("{error:?}"),
    };
    let set = |label: f32| {
        in_chase(with_labels(&|mut y| {
            y[[3, 1]] = label;
            y
        }))
    };
    for label in [0.5, -1.0, 256.0, f32::INFINITY] {
        assert!(matches!(set(label), Error::InvalidLabel { label: got } if got == label));
    }
    assert!(matches!(
        set(2.0),
        Error::CategoryCodeOutOfRange { code: 2, .. }
    ));
    let without = |code: f32| {
        in_chase(with_labels(&|mut y| {
            let replace = |y: f32| if y == code { f32::NAN } else { y };
            y.column_mut(1).mapv_inplace(replace);
            y
        }))
    };
    for (code, name) in [(0.0, "chase"), (1.0, "none")] {
        let message = without(code).to_string();
        assert!(
            message.starts_with(&format!("sampling_fn did not draw samples of '{name}'. ")),
            "{message}"
        );
    }
}

type ChangeConfigs = dyn Fn(&mut ByTarget<Arc<CategoryConfig>>);

#[test]
fn drawn_configurations_have_to_be_those_of_the_targets_in_order() {
    let annotated = rare_categories();
    let with_configs = |change: &ChangeConfigs| {
        refused(
            &annotated,
            &per_target(),
            SampleWeighting::Balanced,
            |mut sample| {
                change(&mut sample.category_configs);
                sample
            },
        )
    };
    let changes: [&ChangeConfigs; 3] = [
        &|configs| configs.reverse(),
        &|configs| {
            configs.pop();
        },
        &|configs| configs[1].0 = "approach".into(),
    ];
    for change in changes {
        let error = with_configs(change);
        assert!(
            matches!(&error, Error::SampledTargetsDiffer { expected, .. }
                if expected == &["wing", "chase"]),
            "{error:?}"
        );
    }
}

#[test]
fn a_classifier_for_dense_labels_takes_neither_weights_nor_gaps() {
    let model = || PerTarget {
        supports_unlabeled: false,
        ..per_target()
    };
    let dense = rare_categories();
    let error = refused(&dense, &model(), SampleWeighting::Balanced, |_| {
        panic!("refused before the first draw")
    });
    assert!(matches!(error, Error::LabelWeightsUnsupported));
    let gap = |mut sample: TargetSample| {
        if let TargetCodes::Dense(y) = &sample.y {
            let mut y = y.mapv(f32::from);
            y[[0, 1]] = f32::NAN;
            sample.y = TargetCodes::Sparse(y);
        }
        sample
    };
    let error = refused(&dense, &model(), SampleWeighting::Unweighted, gap);
    assert!(matches!(error, Error::UnlabeledUnsupported));
    let mut rng = StdRng::seed_from_u64(0);
    let extractor = &common::TimestampExtractor;
    let draw = DrawHalf(|sample| sample);
    let weighting = SampleWeighting::Unweighted;
    let predicted = dense.k_fold_predict(
        2,
        None,
        None,
        &model(),
        extractor,
        &draw,
        weighting,
        &mut rng,
    );
    assert!(predicted.is_ok());
}

#[test]
fn matrices_of_a_classifier_have_to_fit_the_targets() {
    let annotated = rare_categories();
    let configs = annotated.category_configs();
    let extractor = &common::TimestampExtractor;
    let predict = |model: &PerTarget, configs: &ByTarget<Arc<CategoryConfig>>| {
        annotated.predict(model, extractor, configs.clone())
    };
    assert!(matches!(
        predict(&per_target(), &configs),
        Err(Error::NotFitted)
    ));

    let labels = |n_targets| Array2::from_shape_fn((4, n_targets), |(row, _)| (row % 2) as f32);
    let x = Array2::from_shape_fn((4, 1), |(row, _)| row as f64);
    let fitted = |n_targets| {
        let y = labels(n_targets);
        per_target().fit(x.view(), y.view(), None, 0).unwrap()
    };
    assert!(predict(&fitted(2), &configs).is_ok());
    let error = predict(&fitted(1), &configs).unwrap_err();
    assert!(matches!(
        error,
        Error::PredictionCountMismatch {
            targets: 2,
            matrices: 1
        }
    ));

    let mut wider = configs.clone();
    wider[1].1 = config_of(&["approach", "chase", "none"], "none");
    let error = predict(&fitted(2), &wider).unwrap_err();
    assert!(
        matches!(&error, Error::InTarget { target, source }
            if target == "chase"
                && matches!(**source, Error::PredictionShapeMismatch { expected_cols: 3, .. })),
        "{error:?}"
    );
    let error = predict(&fitted(2), &configs[..1].to_vec()).unwrap_err();
    assert!(matches!(
        error,
        Error::TargetMismatch {
            argument: "category_config",
            ..
        }
    ));
    let reversed = configs.iter().rev().cloned().collect();
    let error = predict(&fitted(2), &reversed).unwrap_err();
    assert!(
        matches!(&error, Error::TargetOrderDiffers { expected, got }
            if expected == &["wing", "chase"] && got == &["chase", "wing"]),
        "{error:?}"
    );
}

/// Draws half of the rows of every category, with the categories of "chase" in
/// the other order from the second draw on or from the first.
struct ReorderChase {
    from_draw: usize,
    draws: Cell<usize>,
}

impl MultiTargetSamplingFunction<Individuals> for ReorderChase {
    fn sample(&self, train: &MultiTarget<Individuals>, random_state: u32) -> Result<TargetSample> {
        let mut sample = half_of_rows(train, random_state)?;
        self.draws.set(self.draws.get() + 1);
        if self.draws.get() >= self.from_draw {
            sample.category_configs[1].1 = config_of(&["none", "chase"], "none");
            let TargetCodes::Dense(y) = &mut sample.y else {
                panic!("dense labels")
            };
            y.column_mut(1).mapv_inplace(|code| 1 - code);
        }
        Ok(sample)
    }
}

#[test]
fn a_draw_can_have_the_categories_in_another_order() {
    let annotated = rare_categories();
    let predict = |from_draw| {
        let draw = ReorderChase {
            from_draw,
            draws: Cell::new(0),
        };
        let extractor = &common::TimestampExtractor;
        let weighting = SampleWeighting::Balanced;
        let rng = &mut StdRng::seed_from_u64(0);
        annotated.k_fold_predict(
            2,
            None,
            None,
            &per_target(),
            extractor,
            &draw,
            weighting,
            rng,
        )
    };
    let (as_annotated, reordered) = (predict(usize::MAX).unwrap(), predict(1).unwrap());
    let chase = |of: &MultiTarget<_>| Arc::clone(of.target("chase").unwrap());
    let (expected, chase) = (chase(&as_annotated), chase(&reordered));
    assert_eq!(
        chase.prediction_category_config().categories(),
        ["none", "chase"]
    );
    assert_eq!(chase.category_config().categories(), ["chase", "none"]);
    let columns = |proba: ndarray::ArrayD<f64>| {
        [0, 1].map(|i| {
            proba
                .index_axis(Axis(1), i)
                .iter()
                .copied()
                .collect::<Vec<_>>()
        })
    };
    let [a, b] = columns(expected.y_proba().to_array().to_owned().into_dyn());
    assert_eq!(
        columns(chase.y_proba().to_array().to_owned().into_dyn()),
        [b, a]
    );

    assert_eq!(
        predict(2).unwrap_err().to_string(),
        format!(
            "fold 2: target \"chase\": {}",
            Error::InconsistentFoldCategories
        )
    );
}

/// One weight too few for the target with a category "chase".
struct ShortForChase;

impl WeightingFunction for ShortForChase {
    fn weigh(&self, labels: &[u8], config: &Arc<CategoryConfig>) -> Result<Vec<f64>> {
        let short = config.categories().contains(&"chase".to_string());
        Ok(vec![1.0; labels.len() - usize::from(short)])
    }
}

#[test]
fn a_weight_too_few_names_its_target() {
    let annotated = rare_categories();
    let weighting = SampleWeighting::Custom(&ShortForChase);
    let error = refused(&annotated, &per_target(), weighting, |sample| sample);
    assert!(
        matches!(&error, Error::InTarget { target, source }
            if target == "chase" && matches!(**source, Error::WeightCountMismatch { .. })),
        "{error}"
    );
}
