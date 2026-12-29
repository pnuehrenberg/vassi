//! Sparse containers against the same containers with an "undefined" category
//! in place of the unlabeled samples.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use columnar_store::{DiscreteDType, I64, TypedKey};
use ndarray::Array2;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use tabular_intervals::{Integer, IntervalTable};

use super::{Annotated, Gaps, HasAnnotations, categorical_column_from_labels, i64_column};
use crate::Id;
use crate::category_config::CategoryConfig;
use crate::dataset::Dataset;
use crate::element::{
    Container, Dyad, Element, ElementIterable, HasMetadata, make_keypoint_trajectory,
};
use crate::error::Error;
use crate::extractor::MockExtractor;
use crate::observations::Observations;
use crate::prediction::{HasPredictions, Predicted};
use crate::sample_description::{Describable, SampleDescription};
use crate::sampler::{CategorySpec, InteractionScope};
use crate::split::{Proportion, SelectionMode, SelectionSet, UnitGrouping};

type AnnotatedDyads = Dataset<Dyad<Annotated>, Annotated>;

const CATEGORIES: [&str; 3] = ["approach", "background", "groom"];
const BACKGROUND: u8 = 1;
const UNDEFINED: u8 = 3;
const SAMPLES_PER_DYAD: usize = 30;
/// Two groups of three actors.
const N_DYADS: usize = 12;
const NO_RNG: Option<&mut StdRng> = None;

fn config(categories: &[&str]) -> Arc<CategoryConfig> {
    let categories = categories.iter().map(|name| name.to_string()).collect();
    Arc::new(CategoryConfig::new(categories, "background").unwrap())
}

fn dyads() -> Dataset<Dyad> {
    let group = || -> BTreeMap<Id, _> {
        (0..3)
            .map(|actor| (Id::I64(actor), make_keypoint_trajectory(5, 34, 1)))
            .collect()
    };
    let groups = (0..2).map(|id| (Id::I64(id), group())).collect();
    Dataset::<Dyad>::from_trajectories(groups, DiscreteDType::I64, DiscreteDType::I64).unwrap()
}

/// One code per sample of [`dyads`], in runs of one to six samples.
fn random_codes(seed: u64) -> Vec<u8> {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut codes = Vec::new();
    while codes.len() < N_DYADS * SAMPLES_PER_DYAD {
        let code = rng.gen_range(0..=UNDEFINED);
        codes.extend(std::iter::repeat_n(code, rng.gen_range(1..=6)));
    }
    codes.truncate(N_DYADS * SAMPLES_PER_DYAD);
    codes
}

/// One interval per sample with one of the first `categories.len()` codes.
fn table(codes: &[u8], categories: &[&str]) -> IntervalTable<Integer> {
    let mut timestamps = Vec::new();
    let mut labels = Vec::new();
    let mut identity = [Vec::new(), Vec::new(), Vec::new()];
    let lookups = dyads().element_lookups();
    for (sample, &code) in codes.iter().enumerate() {
        let Some(label) = categories.get(code as usize) else {
            continue;
        };
        timestamps.push((sample % SAMPLES_PER_DYAD) as i64 + 5);
        labels.push(*label);
        for (column, id) in identity.iter_mut().zip(&lookups[sample / SAMPLES_PER_DYAD]) {
            let Id::I64(id) = id else {
                panic!("the ids are integers")
            };
            column.push(*id);
        }
    }
    let [group, actor, recipient] = identity;
    let dtype = config(categories).dtype().clone();
    IntervalTable::<Integer>::new(timestamps.clone(), timestamps)
        .unwrap()
        .with_column("category", categorical_column_from_labels(&dtype, &labels))
        .unwrap()
        .with_column("group", i64_column(group))
        .unwrap()
        .with_column("actor", i64_column(actor))
        .unwrap()
        .with_column("recipient", i64_column(recipient))
        .unwrap()
}

/// The dataset whose samples of code [`UNDEFINED`] show a category of that
/// name.
fn defined(codes: &[u8]) -> AnnotatedDyads {
    let categories = [&CATEGORIES[..], &["undefined"]].concat();
    dyads()
        .with_annotations(&table(codes, &categories), config(&categories))
        .unwrap()
}

/// The dataset whose samples of code [`UNDEFINED`] are unlabeled.
fn sparse(codes: &[u8]) -> AnnotatedDyads {
    dyads()
        .with_annotations_and_gaps(
            &table(codes, &CATEGORIES),
            config(&CATEGORIES),
            Gaps::Unlabeled,
        )
        .unwrap()
}

fn code_of(code: u8) -> Option<u8> {
    (code != UNDEFINED).then_some(code)
}

/// The rows of a table that show one of [`CATEGORIES`].
fn rows(observations: &Observations, identity: &[&str]) -> Vec<(Vec<i64>, u8)> {
    let table = observations.table();
    let (starts, stops) = (table.start(), table.stop());
    observations
        .category_codes()
        .into_iter()
        .enumerate()
        .filter(|&(_, code)| code != UNDEFINED)
        .map(|(row, code)| {
            let mut values = vec![starts[row], stops[row]];
            for name in identity {
                let column = table.column(&TypedKey::<I64>::new(*name)).unwrap();
                values.push(*column.get(row).unwrap());
            }
            (values, code)
        })
        .collect()
}

#[test]
fn unlabeled_samples_have_no_code_at_any_level() {
    let codes = random_codes(0);
    let dataset = sparse(&codes);
    let expected: Vec<Option<u8>> = codes.iter().copied().map(code_of).collect();
    let read = |labels: super::Labels<'_>| -> Vec<Option<u8>> {
        assert!(labels.is_sparse());
        labels.codes().collect()
    };

    assert_eq!(read(dataset.y()), expected);
    let of_groups: Vec<_> = dataset.iter().flat_map(|(_, g)| read(g.y())).collect();
    assert_eq!(of_groups, expected);
    let of_elements: Vec<_> = dataset
        .elements()
        .iter()
        .flat_map(|dyad| read(dyad.y()))
        .collect();
    assert_eq!(of_elements, expected);

    assert!(!defined(&codes).y().is_sparse());
}

#[test]
fn unlabeled_runs_have_no_category_at_any_level() {
    let codes = random_codes(1);
    let (sparse, defined) = (sparse(&codes), defined(&codes));
    let runs = |description: SampleDescription| -> Vec<_> {
        description
            .intervals()
            .iter()
            .map(|run| {
                let code = run.category_code.and_then(code_of);
                (run.global_start, run.len, code)
            })
            .collect()
    };
    assert_eq!(runs(sparse.describe()), runs(defined.describe()));
    for ((_, a), (_, b)) in sparse.iter().zip(defined.iter()) {
        assert_eq!(runs(a.describe()), runs(b.describe()));
        for ((_, a), (_, b)) in a.iter().zip(b.iter()) {
            assert_eq!(runs(a.describe()), runs(b.describe()));
        }
    }

    let mut counts = defined.describe().samples_per_category().unwrap();
    assert!(counts.remove(&UNDEFINED).is_some());
    assert_eq!(sparse.describe().samples_per_category().unwrap(), counts);

    let mut rows = BTreeMap::new();
    for code in sparse.annotations().category_codes() {
        *rows.entry(code).or_default() += 1;
    }
    assert_eq!(sparse.describe().intervals_per_category().unwrap(), rows);
}

#[test]
fn annotations_have_no_row_for_unlabeled_time() {
    let codes = random_codes(2);
    let identity = ["group", "actor", "recipient"];
    let expected = rows(defined(&codes).annotations(), &identity);

    let dataset = sparse(&codes);
    assert_eq!(rows(dataset.annotations(), &identity), expected);
    assert_eq!(dataset.annotations().len(), expected.len());

    // Without a table to read from the dataset, every level builds its own.
    let dataset = sparse(&codes);
    let of_elements: usize = dataset
        .elements()
        .iter()
        .map(|dyad| dyad.annotations().len())
        .sum();
    assert_eq!(of_elements, expected.len());
    let dataset = sparse(&codes);
    let of_groups: usize = dataset.iter().map(|(_, g)| g.annotations().len()).sum();
    assert_eq!(of_groups, expected.len());
}

#[test]
fn elements_can_be_unlabeled_throughout() {
    let mut codes = vec![UNDEFINED; N_DYADS * SAMPLES_PER_DYAD];
    let dataset = sparse(&codes);
    assert!(dataset.annotations().is_empty());
    assert!(dataset.elements()[0].annotations().is_empty());
    assert!(
        dataset
            .describe()
            .samples_per_category()
            .unwrap()
            .is_empty()
    );

    codes[SAMPLES_PER_DYAD..2 * SAMPLES_PER_DYAD].fill(2);
    let dataset = sparse(&codes);
    let _ = dataset.annotations();
    let lengths: Vec<usize> = dataset
        .elements()
        .iter()
        .map(|dyad| dyad.annotations().len())
        .collect();
    assert_eq!(lengths[..3], [0, 1, 0]);
}

#[test]
fn a_selection_stays_sparse() {
    let mut codes = random_codes(3);
    // The dyads of actor 0 in group 0 have a label for every sample.
    codes[..2 * SAMPLES_PER_DYAD].fill(BACKGROUND);
    let dataset = sparse(&codes);
    let cached = sparse(&codes);
    let _ = cached.annotations();
    let actor = |group, actor| (Id::I64(group), Id::I64(actor));
    for dataset in [&dataset, &cached] {
        for chosen in [vec![actor(0, 0)], vec![actor(0, 1), actor(1, 2)]] {
            let chosen = SelectionSet::Specific(BTreeSet::from_iter(chosen));
            let selected = dataset
                .with_selection(&chosen, SelectionMode::Select)
                .unwrap();
            assert!(selected.y().is_sparse());
            let expected = defined(&codes)
                .with_selection(&chosen, SelectionMode::Select)
                .unwrap();
            let identity = ["group", "actor", "recipient"];
            assert_eq!(
                rows(selected.annotations(), &identity),
                rows(expected.annotations(), &identity)
            );
            let (labels, expected) = (selected.y(), expected.y());
            let expected = expected.codes().map(|code| code.and_then(code_of));
            assert!(labels.codes().eq(expected));
        }
    }
}

#[test]
fn a_prediction_over_unlabeled_time_gets_no_category() {
    let mut codes = vec![BACKGROUND; N_DYADS * SAMPLES_PER_DYAD];
    codes[..10].fill(UNDEFINED);
    let mut proba = Array2::from_elem((codes.len(), CATEGORIES.len()), 0.1);
    proba.column_mut(1).fill(0.8);
    proba.slice_mut(ndarray::s![..5, 0]).fill(0.9);
    let proba = proba.into_shared();
    let build = || {
        sparse(&codes)
            .with_predictions(proba.clone(), config(&CATEGORIES))
            .unwrap()
            .discretize(None)
            .unwrap()
    };
    let dataset = build();
    let unassigned = rows(dataset.predictions().unwrap(), &["actor"])[0].clone();
    assert_eq!(unassigned, (vec![5, 9, 0], 0));
    let table = dataset.predictions_with_true_category().unwrap();
    assert!(!rows(table, &["actor"]).contains(&unassigned));
    assert_eq!(table.len(), dataset.predictions().unwrap().len() - 1);
    // `dataset` counts what the table assigned, the other one its own intervals.
    assert_eq!(
        dataset.confusion_predictions(&[]).unwrap(),
        build().confusion_predictions(&[]).unwrap()
    );
}

type PredictedDyads = Dataset<Dyad<Annotated, Predicted>, Annotated, Predicted>;

/// `dataset` with a random category predicted in runs of one to four samples.
fn predicted(dataset: AnnotatedDyads, seed: u64) -> PredictedDyads {
    let n = dataset.num_samples();
    let mut rng = StdRng::seed_from_u64(seed);
    let mut codes = Vec::new();
    while codes.len() < n {
        let code = rng.gen_range(0..CATEGORIES.len());
        codes.extend(std::iter::repeat_n(code, rng.gen_range(1..=4)));
    }
    let proba = Array2::from_shape_fn((n, CATEGORIES.len()), |(row, category)| {
        if codes[row] == category { 0.8 } else { 0.1 }
    });
    dataset
        .with_predictions(proba.into_shared(), config(&CATEGORIES))
        .unwrap()
        .discretize(None)
        .unwrap()
}

/// The start, stop and category of every predicted interval of `dyad` with
/// labeled overlap, and the category most of that overlap shows.
fn assigned_predictions(dyad: &Dyad<Annotated, Predicted>) -> Vec<(i64, i64, u8, u8)> {
    let predictions = dyad.predictions().unwrap();
    let (starts, stops) = (predictions.table().start(), predictions.table().stop());
    let first = dyad.trajectory().start_timestamp();
    let y = dyad.y();
    let mut assigned = Vec::new();
    for (row, code) in predictions.category_codes().into_iter().enumerate() {
        let mut overlap = [0; CATEGORIES.len()];
        for timestamp in starts[row]..=stops[row] {
            if let Some(shown) = y.code((timestamp - first) as usize) {
                overlap[shown as usize] += 1;
            }
        }
        let most = *overlap.iter().max().unwrap();
        if most > 0 {
            let shown = overlap.iter().position(|&n| n == most).unwrap() as u8;
            assigned.push((starts[row], stops[row], code, shown));
        }
    }
    assigned
}

fn true_categories(table: &Observations) -> Vec<(i64, i64, u8, u8)> {
    let codes = table.category_codes().into_iter();
    let shown = table.codes("true_category").unwrap();
    let bounds = table.table().start().into_iter().zip(table.table().stop());
    bounds
        .zip(codes.zip(shown))
        .map(|((start, stop), (code, shown))| (start, stop, code, shown))
        .collect()
}

#[test]
fn only_predictions_with_labeled_overlap_have_a_true_category() {
    let mut left_out = 0;
    for seed in 0..10 {
        let codes = random_codes(seed);
        let build = || predicted(sparse(&codes), 200 + seed);
        let reference = build();
        let of_dyads: Vec<_> = reference
            .elements()
            .into_iter()
            .map(assigned_predictions)
            .collect();

        // Each level reads its own table, then the one the dataset hands down.
        let (cold, warm) = (build(), build());
        let table = warm.predictions_with_true_category().unwrap();
        assert_eq!(true_categories(table), of_dyads.concat());
        left_out += warm.predictions().unwrap().len() - table.len();
        for dataset in [&cold, &warm] {
            let mut expected = of_dyads.iter();
            for (dyad, expected) in dataset.elements().into_iter().zip(&of_dyads) {
                let table = dyad.predictions_with_true_category().unwrap();
                assert_eq!(&true_categories(table), expected);
            }
            for (_, group) in dataset.iter() {
                let expected: Vec<_> = expected.by_ref().take(group.iter().count()).collect();
                let table = group.predictions_with_true_category().unwrap();
                let expected: Vec<_> = expected.into_iter().flatten().copied().collect();
                assert_eq!(true_categories(table), expected);
            }
        }
    }
    assert!(left_out > 0);
}

#[test]
fn a_matrix_does_not_depend_on_the_tables_built_before() {
    let chosen = SelectionSet::Specific(BTreeSet::from([
        (Id::I64(0), Id::I64(1)),
        (Id::I64(1), Id::I64(2)),
    ]));
    for seed in 0..10 {
        let codes = random_codes(seed);
        let build = || predicted(sparse(&codes), 200 + seed);
        let (streamed, counted) = (build(), build());
        let _ = counted.predictions_with_true_category().unwrap();
        let _ = counted.annotations_with_predicted_category().unwrap();
        let select = |dataset: &PredictedDyads| {
            dataset
                .with_selection(&chosen, SelectionMode::Select)
                .unwrap()
        };
        for ignored in [vec![], vec!["groom".to_string()]] {
            macro_rules! assert_equal_matrices {
                ($a:expr, $b:expr) => {
                    assert_eq!(
                        $a.confusion_annotations(&ignored).unwrap(),
                        $b.confusion_annotations(&ignored).unwrap()
                    );
                    assert_eq!(
                        $a.confusion_predictions(&ignored).unwrap(),
                        $b.confusion_predictions(&ignored).unwrap()
                    );
                };
            }
            assert_equal_matrices!(streamed, counted);
            assert_equal_matrices!(select(&streamed), select(&counted));
            for ((_, a), (_, b)) in streamed.iter().zip(counted.iter()) {
                assert_equal_matrices!(a, b);
                for ((_, a), (_, b)) in a.iter().zip(b.iter()) {
                    assert_equal_matrices!(a, b);
                }
            }
        }
    }
}

#[test]
fn no_actor_is_a_carrier_of_unlabeled_time() {
    let size = Proportion::Fraction(0.5);
    let (mut covered, mut refused) = (0, 0);
    for seed in 0..20 {
        // One category or none per dyad, which leaves actors without some.
        let mut rng = StdRng::seed_from_u64(seed);
        let codes: Vec<u8> = (0..N_DYADS)
            .flat_map(|_| [rng.gen_range(0..=UNDEFINED); SAMPLES_PER_DYAD])
            .collect();
        let (sparse, defined) = (sparse(&codes), defined(&codes));
        for required in CATEGORIES {
            let required = [required.to_string()];
            let split = |dataset: &AnnotatedDyads| {
                let mut rng = StdRng::seed_from_u64(seed);
                dataset
                    .split_validated(&size, Some(&required), None, &mut rng)
                    .map(|(a, b)| (a.actors(), b.actors()))
                    .map_err(|error| error.to_string())
            };
            let parts = split(&sparse);
            assert_eq!(parts, split(&defined));
            match parts {
                Ok(_) => covered += 1,
                Err(_) => refused += 1,
            }
        }
    }
    assert!(covered > 0 && refused > 0);
}

#[test]
fn background_time_of_a_recipient_is_labeled() {
    let codes = random_codes(5);
    let dataset = sparse(&codes);
    let key = columnar_store::ColumnKey::new("x");
    let with_code = |wanted: &[u8]| -> Vec<usize> {
        (0..codes.len())
            .filter(|&i| wanted.contains(&codes[i]))
            .collect()
    };
    let sampler = dataset.sampler(Some(0));
    let (found, _) = sampler.where_(&key, None, None, true, None).unwrap();
    assert_eq!(found, with_code(&[BACKGROUND]));
    let foreground = InteractionScope::ThisDyad(&["approach", "groom"]);
    let (found, _) = sampler
        .where_(&key, Some(foreground), None, false, None)
        .unwrap();
    assert_eq!(found, with_code(&[0, 2]));

    let anyone = InteractionScope::AnyDyad(&["approach"]);
    let (found, _) = sampler
        .where_(&key, Some(anyone.clone()), None, true, None)
        .unwrap();
    let defined = self::defined(&codes);
    let (all, _) = defined
        .sampler(Some(0))
        .where_(&key, Some(anyone), None, true, None)
        .unwrap();
    assert!(!found.is_empty());
    assert_eq!(found, all);
}

#[test]
fn a_draw_by_category_has_labels_only() {
    let codes = random_codes(6);
    let dataset = sparse(&codes);
    let sizes: BTreeMap<_, _> = CATEGORIES
        .iter()
        .map(|name| {
            let spec = CategorySpec::Single(name.to_string());
            (spec, Proportion::Count(codes.len()))
        })
        .collect();
    let sampler = dataset.sampler(Some(0));
    let (drawn, _, _) = sampler
        .subsample_indices_by_categories(&sizes, 1, None, NO_RNG)
        .unwrap();
    let labeled: Vec<usize> = (0..codes.len())
        .filter(|&i| codes[i] != UNDEFINED)
        .collect();
    assert_eq!(drawn, labeled);

    let extractor = MockExtractor { n_features: 2 };
    let unlabeled = codes.iter().position(|&code| code == UNDEFINED).unwrap();
    let drawn = sampler
        .with_pinned(vec![unlabeled])
        .unwrap()
        .sample_by_categories(&sizes, 1, &extractor, None, NO_RNG);
    let error = drawn.err().unwrap();
    assert!(matches!(error, Error::UnlabeledSample { index } if index == unlabeled));
    assert_eq!(
        error.to_string(),
        format!(
            "the pinned index {unlabeled} is unlabeled and has no category to return as its \
             label: pin labeled indices only"
        )
    );

    // Only the indices are drawn, and these need no label.
    let (drawn, _, _) = sampler
        .with_pinned(vec![unlabeled])
        .unwrap()
        .subsample_indices_by_categories(&sizes, 1, None, NO_RNG)
        .unwrap();
    let mut expected = labeled;
    expected.push(unlabeled);
    expected.sort();
    assert_eq!(drawn, expected);
}

/// One block per actor id, over both groups.
fn blocks() -> UnitGrouping {
    let block_of = (0..2)
        .flat_map(|group| (0..3).map(move |actor| (group, actor)))
        .map(|(group, actor)| ((Id::I64(group), Id::I64(actor)), actor as usize))
        .collect();
    let labels = ["first", "second", "third"].map(String::from);
    UnitGrouping::new("Actor", block_of, labels.to_vec())
}

#[test]
fn folds_and_splits_follow_the_labeled_time() {
    let blocks = blocks();
    let labeled = CATEGORIES.map(String::from);
    let shows_every_category = |part: &AnnotatedDyads| {
        let shown: BTreeSet<u8> = part.y().codes().flatten().collect();
        shown.len() == CATEGORIES.len()
    };
    let size = Proportion::Fraction(0.5);
    for seed in 0..5 {
        let codes = random_codes(seed);
        let (sparse, defined) = (sparse(&codes), defined(&codes));
        let rng = || StdRng::seed_from_u64(seed);
        for grouping in [None, Some(&blocks)] {
            let mut parts = sparse
                .k_fold_validated(3, None, grouping, &mut rng())
                .unwrap();
            let mut expected = defined
                .k_fold_validated(3, Some(&labeled), grouping, &mut rng())
                .unwrap();
            parts.push(
                sparse
                    .split_validated(&size, None, grouping, &mut rng())
                    .unwrap(),
            );
            expected.push(
                defined
                    .split_validated(&size, Some(&labeled), grouping, &mut rng())
                    .unwrap(),
            );
            for (a, b) in &parts {
                assert!(shows_every_category(a) && shows_every_category(b));
            }
            // Without required categories the labels have no part in the draw.
            parts.extend(sparse.k_fold(3, grouping, &mut rng()).unwrap());
            expected.extend(defined.k_fold(3, grouping, &mut rng()).unwrap());
            parts.push(sparse.split(&size, grouping, &mut rng()).unwrap());
            expected.push(defined.split(&size, grouping, &mut rng()).unwrap());

            for ((a, b), (expected_a, expected_b)) in parts.iter().zip(&expected) {
                assert_eq!(a.actors(), expected_a.actors());
                assert_eq!(b.actors(), expected_b.actors());
                assert!(a.y().is_sparse() && b.y().is_sparse());
            }
        }
    }
}

#[test]
fn unlabeled_time_covers_no_required_category() {
    // Actor 0 of group 0 shows every category. No other actor has a label.
    let mut codes = vec![UNDEFINED; N_DYADS * SAMPLES_PER_DYAD];
    for (i, code) in codes[..SAMPLES_PER_DYAD].iter_mut().enumerate() {
        *code = (i % CATEGORIES.len()) as u8;
    }
    let dataset = sparse(&codes);
    let blocks = blocks();
    let size = Proportion::Fraction(0.5);
    for grouping in [None, Some(&blocks)] {
        let mut rng = StdRng::seed_from_u64(0);
        let folds = dataset.k_fold_validated(3, None, grouping, &mut rng).err();
        let split = dataset
            .split_validated(&size, None, grouping, &mut rng)
            .err();
        for error in [folds, split] {
            assert!(matches!(
                error,
                Some(Error::InsufficientCategoryCoverage { .. })
            ));
        }
    }
}

#[test]
fn a_draw_next_to_others_is_labeled_background() {
    let codes = random_codes(7);
    let dataset = sparse(&codes);
    // The other dyad of the same actor follows or precedes within its pair.
    let shows_foreground = |sample: usize| {
        let (dyad, offset) = (sample / SAMPLES_PER_DYAD, sample % SAMPLES_PER_DYAD);
        let other = codes[(dyad ^ 1) * SAMPLES_PER_DYAD + offset];
        other != BACKGROUND && other != UNDEFINED
    };
    let expected: Vec<usize> = (0..codes.len())
        .filter(|&i| codes[i] == BACKGROUND && shows_foreground(i))
        .collect();
    assert!(!expected.is_empty());

    // Every individual is at the same place, which gives each partner rank 0.
    let key = columnar_store::ColumnKey::new("keypoints");
    let all = BTreeMap::from([(vec![0], Proportion::Fraction(1.0))]);
    let some = BTreeMap::from([(vec![0], Proportion::Count(10))]);
    let sampler = dataset.sampler(Some(0));
    let (drawn, _, _) = sampler
        .subsample_foreground_with_other(&key, &all, 1, None, NO_RNG)
        .unwrap();
    assert_eq!(drawn, expected);
    let (drawn, _, _) = sampler
        .subsample_foreground_with_other(&key, &some, 0, None, NO_RNG)
        .unwrap();
    assert_eq!(drawn.len(), 10);
    assert!(drawn.iter().all(|i| expected.contains(i)));

    let (_, group) = dataset.iter().next().unwrap();
    let (drawn, _, _) = group
        .sampler(Some(0))
        .subsample_foreground_with_other(&key, &all, 1, None, NO_RNG)
        .unwrap();
    let of_group = expected
        .iter()
        .copied()
        .filter(|&i| i < group.num_samples());
    assert_eq!(drawn, of_group.collect::<Vec<_>>());
}
