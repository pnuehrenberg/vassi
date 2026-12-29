mod common;

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use columnar_store::{CategoricalDtype, DiscreteDType, TypedKey};
use containers::{
    Annotated, CategoryConfig, ConfusionCounts, Dataset, Dyad, Group, HasAnnotations,
    HasPredictions, Id, Individual, Observations, Predicted, SelectionMode, SelectionSet,
};
use ndarray::Array2;
use tabular_intervals::{Integer, IntervalTable};

use common::{MarginalReference, assert_confusion_matches_reference};

// Category codes in `common::sample_category_config` order.
const APPROACH: usize = 0;
const BACKGROUND: usize = 1;
const GROOM: usize = 2;

/// Samples per element in every fixture below.
const ELEMENT_LENGTH: usize = 20;

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

/// One element's annotated intervals and the prediction laid over them.
///
/// Every fixture below repeats one scenario across its elements, so a
/// container's matrix is its element's matrix times the element count.
struct Scenario {
    annotation_starts: &'static [i64],
    annotation_stops: &'static [i64],
    annotation_labels: &'static [&'static str],
    /// Predicted category code at one sample index within an element.
    predicted_at: fn(usize) -> usize,
}

fn mutual_prediction_at(sample: usize) -> usize {
    match sample {
        0..=4 => GROOM,
        10..=14 => APPROACH,
        _ => BACKGROUND,
    }
}

fn asymmetric_prediction_at(sample: usize) -> usize {
    if (10..=14).contains(&sample) {
        APPROACH
    } else {
        BACKGROUND
    }
}

/// Approach and groom annotated, and the two swapped in the prediction, so both
/// categories are missed and over-predicted in equal measure. That is the case
/// the per-category marginals cannot tell apart from either category being lost
/// to background.
const MUTUAL: Scenario = Scenario {
    annotation_starts: &[0, 10],
    annotation_stops: &[4, 14],
    annotation_labels: &["approach", "groom"],
    predicted_at: mutual_prediction_at,
};

/// Approach lost to background and groom predicted as approach, with no
/// confusion in the reverse direction. No resolution's matrix equals its own
/// transpose here, so this fixture is what pins the row and column contract.
const ASYMMETRIC: Scenario = Scenario {
    annotation_starts: &[0, 10],
    annotation_stops: &[3, 14],
    annotation_labels: &["approach", "groom"],
    predicted_at: asymmetric_prediction_at,
};

/// One background prediction over groom, approach and background.
///
/// Groom covers most of it. Of the other two, background covers six timestamps
/// and approach two.
const MOSTLY_GROOM: Scenario = Scenario {
    annotation_starts: &[0, 12],
    annotation_stops: &[11, 13],
    annotation_labels: &["groom", "approach"],
    predicted_at: |_| BACKGROUND,
};

/// `MOSTLY_GROOM` with four timestamps each for approach and background.
const MOSTLY_GROOM_THEN_TIED: Scenario = Scenario {
    annotation_stops: &[11, 15],
    ..MOSTLY_GROOM
};

fn names(labels: &[&str]) -> Vec<String> {
    labels.iter().map(ToString::to_string).collect()
}

/// Probability rows whose argmax follows the scenario, for `n_elements`
/// elements laid end to end over `n_categories` prediction categories.
fn scenario_proba(scenario: &Scenario, n_elements: usize, n_categories: usize) -> Array2<f64> {
    Array2::from_shape_fn(
        (n_elements * ELEMENT_LENGTH, n_categories),
        |(row, category)| {
            let predicted = (scenario.predicted_at)(row % ELEMENT_LENGTH);
            if category == predicted { 0.8 } else { 0.1 }
        },
    )
}

fn prediction_category_config() -> Arc<CategoryConfig> {
    Arc::new(
        CategoryConfig::new(
            vec!["approach".into(), "background".into(), "groom".into()],
            "background",
        )
        .expect("valid config"),
    )
}

/// Build the annotation table for `n_elements` elements, repeating the
/// scenario's intervals under each element's identity columns.
fn repeated_annotations(
    scenario: &Scenario,
    dtype: &Arc<CategoricalDtype>,
    identities: &[(&str, Vec<i64>)],
    n_elements: usize,
) -> IntervalTable<Integer> {
    let mut starts = Vec::new();
    let mut stops = Vec::new();
    let mut labels = Vec::new();
    for _ in 0..n_elements {
        starts.extend_from_slice(scenario.annotation_starts);
        stops.extend_from_slice(scenario.annotation_stops);
        labels.extend_from_slice(scenario.annotation_labels);
    }
    let mut table = IntervalTable::<Integer>::new(starts, stops)
        .expect("valid intervals")
        .with_column(
            "category",
            common::categorical_column_from_labels(dtype, &labels),
        )
        .expect("category column");
    for (name, values) in identities {
        table = table
            .with_column(name, common::i64_column(values.clone()))
            .expect("identity column");
    }
    table
}

fn individual(scenario: &Scenario) -> Individual<Annotated, Predicted> {
    let config = common::sample_category_config();
    let observations = repeated_annotations(scenario, config.dtype(), &[], 1);
    Individual::new(common::make_trajectory(0, ELEMENT_LENGTH as i64 - 1))
        .with_annotations(&observations, config)
        .expect("annotate")
        .with_predictions(
            scenario_proba(scenario, 1, 3).into_shared(),
            prediction_category_config(),
        )
        .expect("predict")
        .discretize(None)
        .expect("discretize")
}

fn group_of_individuals(
    scenario: &Scenario,
) -> Group<Individual<Annotated, Predicted>, Annotated, Predicted> {
    let mut trajectories = BTreeMap::new();
    for actor in [1, 2] {
        trajectories.insert(
            Id::I64(actor),
            common::make_trajectory(0, ELEMENT_LENGTH as i64 - 1),
        );
    }
    let group = Group::<Individual>::from_trajectories(trajectories, DiscreteDType::I64)
        .expect("build group");
    let config = common::sample_category_config();
    let observations =
        repeated_annotations(scenario, config.dtype(), &[("actor", vec![1, 1, 2, 2])], 2);
    group
        .with_annotations(&observations, config)
        .expect("annotate")
        .with_predictions(
            scenario_proba(scenario, 2, 3).into_shared(),
            prediction_category_config(),
        )
        .expect("predict")
        .discretize(None)
        .expect("discretize")
}

fn group_of_dyads(scenario: &Scenario) -> Group<Dyad<Annotated, Predicted>, Annotated, Predicted> {
    let mut trajectories = BTreeMap::new();
    for actor in [1, 2] {
        trajectories.insert(
            Id::I64(actor),
            common::make_trajectory(0, ELEMENT_LENGTH as i64 - 1),
        );
    }
    let group =
        Group::<Dyad>::from_trajectories(trajectories, DiscreteDType::I64).expect("build group");
    let config = common::sample_category_config();
    // Two ordered pairs, (1, 2) then (2, 1).
    let observations = repeated_annotations(
        scenario,
        config.dtype(),
        &[("actor", vec![1, 1, 2, 2]), ("recipient", vec![2, 2, 1, 1])],
        2,
    );
    group
        .with_annotations(&observations, config)
        .expect("annotate")
        .with_predictions(
            scenario_proba(scenario, 2, 3).into_shared(),
            prediction_category_config(),
        )
        .expect("predict")
        .discretize(None)
        .expect("discretize")
}

fn dataset(scenario: &Scenario) -> Dataset<Individual<Annotated, Predicted>, Annotated, Predicted> {
    let mut groups = BTreeMap::new();
    for (group_id, actor) in [(100, 1), (200, 2)] {
        let mut trajectories = BTreeMap::new();
        trajectories.insert(
            Id::I64(actor),
            common::make_trajectory(0, ELEMENT_LENGTH as i64 - 1),
        );
        groups.insert(Id::I64(group_id), trajectories);
    }
    let built =
        Dataset::<Individual>::from_trajectories(groups, DiscreteDType::I64, DiscreteDType::I64)
            .expect("build dataset");
    let config = common::sample_category_config();
    let observations = repeated_annotations(
        scenario,
        config.dtype(),
        &[
            ("actor", vec![1, 1, 2, 2]),
            ("group", vec![100, 100, 200, 200]),
        ],
        2,
    );
    built
        .with_annotations(&observations, config)
        .expect("annotate")
        .with_predictions(
            scenario_proba(scenario, 2, 3).into_shared(),
            prediction_category_config(),
        )
        .expect("predict")
        .discretize(None)
        .expect("discretize")
}

/// An individual whose prediction configuration omits a category the annotation
/// configuration lists, so `anno_to_pred` stops being the identity.
///
/// Annotated approach over [0, 3] and groom over [10, 14], predicted approach
/// over [10, 14] and background elsewhere. Groom has no prediction column, so
/// the matrices count it as background while the assignment column names it.
///
/// The narrowed configuration also lists its two shared categories in the
/// opposite order, so the annotation and prediction encodings disagree on every
/// code. A column decoded against the wrong one of the two reads wrong.
fn individual_with_a_narrower_prediction_config() -> Individual<Annotated, Predicted> {
    let config = common::sample_category_config();
    let observations = repeated_annotations(&ASYMMETRIC, config.dtype(), &[], 1);
    let narrowed = Arc::new(
        CategoryConfig::new(vec!["background".into(), "approach".into()], "background")
            .expect("valid config"),
    );
    // Codes in the narrowed configuration: background 0, approach 1.
    let y_proba = Array2::from_shape_fn((ELEMENT_LENGTH, 2), |(sample, category)| {
        let predicted = usize::from((10..=14).contains(&sample));
        if category == predicted { 0.8 } else { 0.1 }
    });
    Individual::new(common::make_trajectory(0, ELEMENT_LENGTH as i64 - 1))
        .with_annotations(&observations, config)
        .expect("annotate")
        .with_predictions(y_proba.into_shared(), narrowed)
        .expect("predict")
        .discretize(None)
        .expect("discretize")
}

// ---------------------------------------------------------------------------
// The derivation: matrix marginals against the reference implementation
// ---------------------------------------------------------------------------

/// Drive `ConfusionCounts` and the reference oracle from one pair stream and
/// require exact integer agreement on all three marginals and on the scores.
fn assert_derivation_matches_reference(n_categories: usize, pairs: &[(u8, u8)]) {
    let mut counts = ConfusionCounts::new(n_categories);
    counts.update_from_iter(pairs.iter().copied());
    let mut reference = MarginalReference::new(n_categories);
    reference.update_from_iter(pairs.iter().copied());

    assert_eq!(counts.true_positives(), reference.tp, "pairs: {pairs:?}");
    assert_eq!(counts.false_positives(), reference.fp, "pairs: {pairs:?}");
    assert_eq!(counts.false_negatives(), reference.fn_, "pairs: {pairs:?}");
    assert_eq!(counts.into_f1(0.0), reference.f1(0.0), "pairs: {pairs:?}");
}

#[test]
fn matrix_derivation_matches_the_marginal_reference() {
    // Every category absent.
    assert_derivation_matches_reference(3, &[]);
    // One category, every pair correct.
    assert_derivation_matches_reference(1, &[(0, 0), (0, 0), (0, 0)]);
    // Every pair wrong in the same direction.
    assert_derivation_matches_reference(2, &[(0, 1), (0, 1), (0, 1)]);
    // Mixed, with one category never referenced and never assigned.
    assert_derivation_matches_reference(3, &[(0, 0), (0, 1), (1, 1), (1, 0)]);
    // Mutual confusion: the marginals alone cannot tell this apart from both
    // categories being lost to a third.
    assert_derivation_matches_reference(3, &[(0, 2), (2, 0), (1, 1), (1, 1)]);
    // A category confused with two different others.
    assert_derivation_matches_reference(
        4,
        &[(0, 1), (0, 2), (0, 3), (0, 0), (1, 1), (2, 2), (3, 0)],
    );
}

// ---------------------------------------------------------------------------
// The matrix agrees with the F1 the same container reports
// ---------------------------------------------------------------------------

macro_rules! assert_all_resolutions_agree {
    ($container:expr) => {
        assert_all_resolutions_agree!($container, &[])
    };
    ($container:expr, $ignore:expr) => {{
        let container = $container;
        let ignore: &[String] = $ignore;
        assert_confusion_matches_reference(
            &container
                .confusion_timestamps(ignore)
                .expect("timestamp matrix"),
            &container
                .f1_score_timestamps(0.0, ignore)
                .expect("timestamp scores"),
            0.0,
        );
        assert_confusion_matches_reference(
            &container
                .confusion_annotations(ignore)
                .expect("annotation matrix"),
            &container
                .f1_score_annotations(0.0, ignore)
                .expect("annotation scores"),
            0.0,
        );
        assert_confusion_matches_reference(
            &container
                .confusion_predictions(ignore)
                .expect("prediction matrix"),
            &container
                .f1_score_predictions(0.0, ignore)
                .expect("prediction scores"),
            0.0,
        );
    }};
}

#[test]
fn individual_matrices_agree_with_its_f1_scores() {
    assert_all_resolutions_agree!(individual(&MUTUAL));
}

#[test]
fn group_of_individuals_matrices_agree_with_its_f1_scores() {
    assert_all_resolutions_agree!(group_of_individuals(&MUTUAL));
}

#[test]
fn group_of_dyads_matrices_agree_with_its_f1_scores() {
    assert_all_resolutions_agree!(group_of_dyads(&MUTUAL));
}

#[test]
fn dataset_matrices_agree_with_its_f1_scores() {
    assert_all_resolutions_agree!(dataset(&MUTUAL));
}

#[test]
fn every_element_of_a_container_agrees_with_its_own_f1_scores() {
    use containers::ElementIterable;
    for element in group_of_individuals(&MUTUAL).elements() {
        assert_all_resolutions_agree!(element);
    }
}

// ---------------------------------------------------------------------------
// The off-diagonal cells the marginals cannot express
// ---------------------------------------------------------------------------

#[test]
fn annotation_matrix_names_the_category_a_missed_interval_was_assigned() {
    let individual = individual(&MUTUAL);
    let counts = individual.confusion_annotations(&[]).expect("matrix");

    // Approach was annotated once and assigned groom; groom was annotated once
    // and assigned approach.
    assert_eq!(counts.count(APPROACH, GROOM), Some(1));
    assert_eq!(counts.count(GROOM, APPROACH), Some(1));
    assert_eq!(counts.count(APPROACH, BACKGROUND), Some(0));
    assert_eq!(counts.count(GROOM, BACKGROUND), Some(0));
    assert_eq!(counts.count(BACKGROUND, BACKGROUND), Some(2));

    // The marginals report the same totals whichever category absorbed the
    // interval, which is what the matrix adds.
    assert_eq!(counts.true_positives(), vec![0, 2, 0]);
    assert_eq!(counts.false_positives(), vec![1, 0, 1]);
    assert_eq!(counts.false_negatives(), vec![1, 0, 1]);
}

#[test]
fn prediction_matrix_names_the_annotation_a_spurious_interval_covered() {
    let individual = individual(&MUTUAL);
    let counts = individual.confusion_predictions(&[]).expect("matrix");

    // A predicted groom interval covered an annotated approach, and the other
    // way around.
    assert_eq!(counts.count(GROOM, APPROACH), Some(1));
    assert_eq!(counts.count(APPROACH, GROOM), Some(1));
    assert_eq!(counts.count(BACKGROUND, BACKGROUND), Some(2));
}

#[test]
fn container_matrices_sum_their_elements() {
    let group = group_of_individuals(&MUTUAL);
    let counts = group.confusion_annotations(&[]).expect("matrix");
    // Two elements, each contributing one approach-assigned-groom interval, one
    // groom-assigned-approach interval and two background intervals.
    assert_eq!(counts.count(APPROACH, GROOM), Some(2));
    assert_eq!(counts.count(GROOM, APPROACH), Some(2));
    assert_eq!(counts.count(BACKGROUND, BACKGROUND), Some(4));
}

// ---------------------------------------------------------------------------
// Row and column orientation
// ---------------------------------------------------------------------------
//
// Every cell below comes from the `ASYMMETRIC` scenario, whose three matrices
// each differ from their own transpose. A symmetric fixture cannot tell the row
// contract from the column contract, so these are the assertions that pin it.
//
// Codes are approach 0, background 1, groom 2. Annotated: approach over [0, 3],
// groom over [10, 14], background elsewhere. Predicted: approach over [10, 14],
// background elsewhere.

/// Per-element cells for `ASYMMETRIC`, row-major over three categories.
///
/// Timestamps: four approach timestamps predicted background, eleven background
/// on both sides, five groom timestamps predicted approach.
const ASYMMETRIC_TIMESTAMPS: [usize; 9] = [0, 4, 0, 0, 11, 0, 5, 0, 0];
/// Annotations: the approach interval assigned background, two background
/// intervals assigned background, the groom interval assigned approach.
const ASYMMETRIC_ANNOTATIONS: [usize; 9] = [0, 1, 0, 0, 2, 0, 1, 0, 0];
/// Predictions: the approach interval assigned groom, two background intervals
/// assigned background.
const ASYMMETRIC_PREDICTIONS: [usize; 9] = [0, 0, 1, 0, 2, 0, 0, 0, 0];

fn scaled(cells: [usize; 9], elements: usize) -> Vec<usize> {
    cells.iter().map(|count| count * elements).collect()
}

/// Compare the timestamp, annotation and prediction matrices of a container
/// that repeats one element with that element's cells.
macro_rules! assert_matrices {
    ($container:expr, $elements:expr, $ignore:expr, $cells:expr) => {{
        let container = $container;
        let ignore: &[String] = $ignore;
        let [timestamps, annotations, predictions]: [[usize; 9]; 3] = $cells;
        assert_eq!(
            container
                .confusion_timestamps(ignore)
                .expect("matrix")
                .counts(),
            scaled(timestamps, $elements),
            "timestamp matrix is transposed or miscounted"
        );
        assert_eq!(
            container
                .confusion_annotations(ignore)
                .expect("matrix")
                .counts(),
            scaled(annotations, $elements),
            "annotation matrix is transposed or miscounted"
        );
        assert_eq!(
            container
                .confusion_predictions(ignore)
                .expect("matrix")
                .counts(),
            scaled(predictions, $elements),
            "prediction matrix is transposed or miscounted"
        );
    }};
}

const ASYMMETRIC_CELLS: [[usize; 9]; 3] = [
    ASYMMETRIC_TIMESTAMPS,
    ASYMMETRIC_ANNOTATIONS,
    ASYMMETRIC_PREDICTIONS,
];

/// [`ASYMMETRIC_CELLS`] with groom ignored. The predicted approach interval
/// lies on groom alone.
const ASYMMETRIC_CELLS_WITHOUT_GROOM: [[usize; 9]; 3] = [
    [0, 4, 0, 0, 11, 0, 0, 0, 0],
    [0, 1, 0, 0, 2, 0, 0, 0, 0],
    [0, 0, 0, 0, 2, 0, 0, 0, 0],
];

macro_rules! assert_orientation {
    ($container:expr, $elements:expr) => {
        assert_matrices!($container, $elements, &[], ASYMMETRIC_CELLS)
    };
}

#[test]
fn an_individual_places_every_count_on_the_documented_axis() {
    assert_orientation!(individual(&ASYMMETRIC), 1);
}

#[test]
fn a_group_of_individuals_places_every_count_on_the_documented_axis() {
    assert_orientation!(group_of_individuals(&ASYMMETRIC), 2);
}

#[test]
fn a_group_of_dyads_places_every_count_on_the_documented_axis() {
    assert_orientation!(group_of_dyads(&ASYMMETRIC), 2);
}

#[test]
fn a_dataset_places_every_count_on_the_documented_axis() {
    assert_orientation!(dataset(&ASYMMETRIC), 2);
}

#[test]
fn the_asymmetric_matrices_agree_with_their_f1_scores() {
    assert_all_resolutions_agree!(individual(&ASYMMETRIC));
    assert_all_resolutions_agree!(group_of_individuals(&ASYMMETRIC));
    assert_all_resolutions_agree!(group_of_dyads(&ASYMMETRIC));
    assert_all_resolutions_agree!(dataset(&ASYMMETRIC));
}

#[test]
fn no_asymmetric_matrix_equals_its_own_transpose() {
    // Guards the fixture itself: a symmetric matrix would let a transposed
    // implementation pass every assertion above.
    for cells in [
        ASYMMETRIC_TIMESTAMPS,
        ASYMMETRIC_ANNOTATIONS,
        ASYMMETRIC_PREDICTIONS,
    ] {
        let transposed: Vec<usize> = (0..3)
            .flat_map(|row| (0..3).map(move |column| (row, column)))
            .map(|(row, column)| cells[column * 3 + row])
            .collect();
        assert_ne!(cells.to_vec(), transposed);
    }
}

// ---------------------------------------------------------------------------
// Annotation and prediction code spaces
// ---------------------------------------------------------------------------

#[test]
fn an_annotated_category_the_prediction_config_omits_counts_as_background() {
    let individual = individual_with_a_narrower_prediction_config();
    // Codes in the narrowed prediction configuration: background 0, approach 1.
    let counts = individual.confusion_predictions(&[]).expect("matrix");
    assert_eq!(counts.n_categories(), 2);
    // The predicted approach interval covers the annotated groom, which the
    // prediction configuration does not list, so it lands in the background
    // column.
    assert_eq!(counts.counts(), &[2, 0, 1, 0]);
    assert_eq!(counts.count(1, 0), Some(1));
}

#[test]
fn the_true_category_column_names_a_category_the_prediction_config_omits() {
    let individual = individual_with_a_narrower_prediction_config();
    let decorated = individual
        .predictions_with_true_category()
        .expect("decorated predictions");
    // The matrix counted this interval as background; the column names groom.
    assert_eq!(
        labels_of(decorated, "true_category"),
        vec!["background", "groom", "background"]
    );
}

#[test]
fn the_predicted_category_column_uses_the_prediction_config() {
    let individual = individual_with_a_narrower_prediction_config();
    let decorated = individual
        .annotations_with_predicted_category()
        .expect("decorated annotations");
    assert_eq!(
        labels_of(decorated, "category"),
        vec!["approach", "background", "groom", "background"]
    );
    // Groom has no column in the narrowed prediction configuration, so no row
    // of the added column can name it. Decoding these codes against the
    // annotation configuration instead would read "approach" three times.
    assert_eq!(
        labels_of(decorated, "predicted_category"),
        vec!["background", "background", "approach", "background"]
    );
}

#[test]
fn a_narrowed_prediction_config_still_agrees_with_its_f1_scores() {
    assert_all_resolutions_agree!(individual_with_a_narrower_prediction_config());
}

#[test]
fn timestamp_matrix_matches_a_hand_computed_tally() {
    let individual = individual(&MUTUAL);
    let counts = individual.confusion_timestamps(&[]).expect("matrix");

    // Timestamps 0 to 4 are annotated approach and predicted groom, 10 to 14
    // are annotated groom and predicted approach, and the remaining ten are
    // background on both sides.
    assert_eq!(counts.n_categories(), 3);
    assert_eq!(counts.count(APPROACH, GROOM), Some(5));
    assert_eq!(counts.count(GROOM, APPROACH), Some(5));
    assert_eq!(counts.count(BACKGROUND, BACKGROUND), Some(10));
    assert_eq!(counts.counts().iter().sum::<usize>(), ELEMENT_LENGTH);
    // Every other cell is empty.
    assert_eq!(counts.counts(), &[0, 0, 5, 0, 10, 0, 5, 0, 0]);
}

// ---------------------------------------------------------------------------
// The per-interval assignment columns
// ---------------------------------------------------------------------------

fn labels_of(observations: &Observations, column: &str) -> Vec<String> {
    let key = TypedKey::<CategoricalDtype>::new(column);
    let slice = observations.table().column(&key).expect("column present");
    (0..slice.len())
        .map(|row| slice.get(row).expect("decodable code").to_string())
        .collect()
}

fn labels_of_category(observations: &Observations) -> Vec<String> {
    labels_of(observations, "category")
}

#[test]
fn annotation_assignment_column_aligns_row_for_row_with_the_annotation_table() {
    let individual = individual(&MUTUAL);
    let decorated = individual
        .annotations_with_predicted_category()
        .expect("decorated annotations");

    assert_eq!(decorated.len(), individual.annotations().len());
    assert_eq!(
        decorated.table().start(),
        individual.annotations().table().start()
    );
    assert_eq!(
        decorated.table().stop(),
        individual.annotations().table().stop()
    );
    assert_eq!(
        labels_of_category(decorated),
        labels_of_category(individual.annotations())
    );
    assert_eq!(
        labels_of_category(decorated),
        vec!["approach", "background", "groom", "background"]
    );
    assert_eq!(
        labels_of(decorated, "predicted_category"),
        vec!["groom", "background", "approach", "background"]
    );
}

#[test]
fn prediction_assignment_column_aligns_row_for_row_with_the_prediction_table() {
    let individual = individual(&MUTUAL);
    let decorated = individual
        .predictions_with_true_category()
        .expect("decorated predictions");
    let predictions = individual.predictions().expect("predictions");

    assert_eq!(decorated.len(), predictions.len());
    assert_eq!(decorated.table().start(), predictions.table().start());
    assert_eq!(decorated.table().stop(), predictions.table().stop());
    assert_eq!(
        labels_of_category(decorated),
        vec!["groom", "background", "approach", "background"]
    );
    assert_eq!(
        labels_of(decorated, "true_category"),
        vec!["approach", "background", "groom", "background"]
    );
}

#[test]
fn assignment_columns_keep_the_columns_the_undecorated_table_carries() {
    let group = group_of_individuals(&MUTUAL);
    let decorated = group
        .annotations_with_predicted_category()
        .expect("decorated annotations");
    let key = columnar_store::ColumnKey::new("actor");
    assert!(decorated.table().dtype_for(&key).is_ok());
}

#[test]
fn assignment_tables_are_computed_once_and_cached() {
    let individual = individual(&MUTUAL);

    let first = individual
        .annotations_with_predicted_category()
        .expect("decorated annotations");
    let second = individual
        .annotations_with_predicted_category()
        .expect("decorated annotations");
    assert!(
        std::ptr::eq(first, second),
        "a second call rebuilt the annotation assignment table"
    );

    let first = individual
        .predictions_with_true_category()
        .expect("decorated predictions");
    let second = individual
        .predictions_with_true_category()
        .expect("decorated predictions");
    assert!(
        std::ptr::eq(first, second),
        "a second call rebuilt the prediction assignment table"
    );
}

#[test]
fn the_assignment_column_tallies_to_the_matrix() {
    let group = group_of_individuals(&MUTUAL);
    let decorated = group
        .annotations_with_predicted_category()
        .expect("decorated annotations");
    let annotation_codes = decorated.category_codes();
    let assigned = decorated
        .table()
        .column(&TypedKey::<CategoricalDtype>::new("predicted_category"))
        .expect("assignment column");

    let mut tallied = ConfusionCounts::new(3);
    tallied.update_from_iter(
        annotation_codes
            .iter()
            .enumerate()
            .map(|(row, &code)| (code, assigned.code(row).expect("code in range"))),
    );

    let scored = group.confusion_annotations(&[]).expect("matrix");
    assert_eq!(tallied.counts(), scored.counts());
}

/// A k-fold run builds every fold through `Dataset::with_selection`, so a fold
/// scores the actors it kept and none of the ones the split held back.
#[test]
fn a_fold_selection_scores_the_actors_it_kept() {
    let dataset = dataset(&ASYMMETRIC);
    // Two groups of one actor each, laid out so a fold of one is half the whole.
    assert_eq!(
        dataset.confusion_annotations(&[]).expect("matrix").counts(),
        scaled(ASYMMETRIC_ANNOTATIONS, 2)
    );
    assert_eq!(
        dataset.confusion_timestamps(&[]).expect("matrix").counts(),
        scaled(ASYMMETRIC_TIMESTAMPS, 2)
    );

    let fold = dataset
        .with_selection(
            &SelectionSet::Actors(BTreeSet::from([Id::I64(1)])),
            SelectionMode::Select,
        )
        .expect("fold selection");

    assert_orientation!(fold, 1);
}

#[test]
fn a_container_without_predictions_reports_the_missing_discretization() {
    let config = common::sample_category_config();
    let observations = repeated_annotations(&MUTUAL, config.dtype(), &[], 1);
    let undiscretized = Individual::new(common::make_trajectory(0, ELEMENT_LENGTH as i64 - 1))
        .with_annotations(&observations, config)
        .expect("annotate")
        .with_predictions(
            scenario_proba(&MUTUAL, 1, 3).into_shared(),
            prediction_category_config(),
        )
        .expect("predict");

    for message in [
        undiscretized
            .confusion_annotations(&[])
            .unwrap_err()
            .to_string(),
        undiscretized
            .annotations_with_predicted_category()
            .unwrap_err()
            .to_string(),
        undiscretized
            .predictions_with_true_category()
            .unwrap_err()
            .to_string(),
    ] {
        assert!(message.contains("discretize"), "{message}");
    }
}

// ---------------------------------------------------------------------------
// Ignored categories
// ---------------------------------------------------------------------------
//
// Cells are row-major over approach, background and groom, in the order
// timestamps, annotations, predictions.

const NO_COUNTS: [usize; 9] = [0; 9];

fn assert_ignoring(scenario: &Scenario, ignored: &[&str], cells: [[usize; 9]; 3]) {
    let ignore = &names(ignored);
    assert_matrices!(individual(scenario), 1, ignore, cells);
    assert_matrices!(group_of_individuals(scenario), 2, ignore, cells);
    assert_matrices!(group_of_dyads(scenario), 2, ignore, cells);
    assert_matrices!(dataset(scenario), 2, ignore, cells);
    assert_all_resolutions_agree!(individual(scenario), ignore);
    assert_all_resolutions_agree!(group_of_individuals(scenario), ignore);
    assert_all_resolutions_agree!(group_of_dyads(scenario), ignore);
    assert_all_resolutions_agree!(dataset(scenario), ignore);
}

#[test]
fn an_ignored_interval_at_the_start_is_not_counted() {
    // The first predicted background interval also covers annotated background.
    assert_ignoring(
        &ASYMMETRIC,
        &["approach"],
        [
            [0, 0, 0, 0, 11, 0, 5, 0, 0],
            [0, 0, 0, 0, 2, 0, 1, 0, 0],
            [0, 0, 1, 0, 2, 0, 0, 0, 0],
        ],
    );
}

#[test]
fn an_ignored_interval_in_the_middle_is_not_counted() {
    assert_ignoring(&ASYMMETRIC, &["groom"], ASYMMETRIC_CELLS_WITHOUT_GROOM);
}

#[test]
fn an_ignored_background_is_not_counted_in_the_middle_or_at_the_end() {
    // The first predicted background interval covers six timestamps of
    // background and four of approach, the last one background alone.
    assert_ignoring(
        &ASYMMETRIC,
        &["background"],
        [
            [0, 4, 0, 0, 0, 0, 5, 0, 0],
            [0, 1, 0, 0, 0, 0, 1, 0, 0],
            [0, 0, 1, 1, 0, 0, 0, 0, 0],
        ],
    );
}

#[test]
fn the_counted_timestamps_decide_the_match_of_a_mostly_ignored_prediction() {
    assert_ignoring(
        &MOSTLY_GROOM,
        &["groom"],
        [
            [0, 2, 0, 0, 6, 0, 0, 0, 0],
            [0, 1, 0, 0, 1, 0, 0, 0, 0],
            [0, 0, 0, 0, 1, 0, 0, 0, 0],
        ],
    );
}

#[test]
fn a_tie_between_the_counted_categories_goes_to_the_lowest_code() {
    assert_ignoring(
        &MOSTLY_GROOM_THEN_TIED,
        &["groom"],
        [
            [0, 4, 0, 0, 4, 0, 0, 0, 0],
            [0, 1, 0, 0, 1, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0, 0, 0],
        ],
    );
}

#[test]
fn two_ignored_categories_are_both_left_out() {
    assert_ignoring(
        &ASYMMETRIC,
        &["background", "approach"],
        [
            [0, 0, 0, 0, 0, 0, 5, 0, 0],
            [0, 0, 0, 0, 0, 0, 1, 0, 0],
            [0, 0, 1, 0, 0, 0, 0, 0, 0],
        ],
    );
}

#[test]
fn ignoring_every_category_counts_nothing() {
    assert_ignoring(
        &ASYMMETRIC,
        &["approach", "background", "groom"],
        [NO_COUNTS; 3],
    );
}

#[test]
fn a_prediction_of_an_ignored_category_is_still_counted() {
    // Groom is predicted over annotated approach.
    assert_ignoring(
        &MUTUAL,
        &["groom"],
        [
            [0, 0, 5, 0, 10, 0, 0, 0, 0],
            [0, 0, 1, 0, 2, 0, 0, 0, 0],
            [0, 0, 0, 0, 2, 0, 1, 0, 0],
        ],
    );
}

#[test]
fn an_ignored_category_without_counts_scores_zero_division() {
    let individual = individual(&ASYMMETRIC);
    let ignore = &names(&["groom"]);
    assert_eq!(
        individual
            .f1_score_annotations(0.5, ignore)
            .expect("scores"),
        [0.0, 0.8, 0.5]
    );
}

#[test]
fn an_ignored_category_the_prediction_config_omits_is_not_counted_as_background() {
    let individual = individual_with_a_narrower_prediction_config();
    let ignore = &names(&["groom"]);
    // Codes in the narrowed prediction configuration: background 0, approach 1.
    for (matrix, cells) in [
        (individual.confusion_timestamps(ignore), [11, 0, 4, 0]),
        (individual.confusion_annotations(ignore), [2, 0, 1, 0]),
        (individual.confusion_predictions(ignore), [2, 0, 0, 0]),
    ] {
        assert_eq!(matrix.expect("matrix").counts(), cells);
    }
}

#[test]
fn a_cached_matrix_or_table_does_not_leak_between_ignored_sets() {
    let group = group_of_individuals(&ASYMMETRIC);
    let ignore = &names(&["groom"]);
    assert_matrices!(&group, 2, ignore, ASYMMETRIC_CELLS_WITHOUT_GROOM);
    assert_matrices!(&group, 2, &[], ASYMMETRIC_CELLS);
    assert_matrices!(&group, 2, ignore, ASYMMETRIC_CELLS_WITHOUT_GROOM);

    let _ = group.annotations_with_predicted_category().expect("table");
    let _ = group.predictions_with_true_category().expect("table");
    assert_matrices!(&group, 2, ignore, ASYMMETRIC_CELLS_WITHOUT_GROOM);
}

#[test]
fn an_unknown_ignored_name_is_an_error_that_names_it() {
    let individual = individual_with_a_narrower_prediction_config();
    let ignore = &names(&["groom", "missing"]);
    for error in [
        individual.confusion_timestamps(ignore).unwrap_err(),
        individual.confusion_annotations(ignore).unwrap_err(),
        individual.confusion_predictions(ignore).unwrap_err(),
    ] {
        assert!(
            matches!(&error, containers::Error::InvalidCategory { argument: "ignore", label, .. } if label == "missing"),
            "{error}"
        );
    }
}
