use std::sync::OnceLock;

use crate::annotation::Labels;
use crate::category_config::{CategoryConfig, encode_category};
use crate::error::Result;
use crate::model::validate_codes_in_range;
use columnar_store::{CategoricalDtype, ColumnSlice};

/// Confusion matrix over category codes. Row `r` and column `a` count the pairs
/// with reference code `r` and assigned code `a`.
///
/// The `update` methods panic on a code that is not below `n_categories`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConfusionCounts {
    n_categories: usize,
    counts: Vec<usize>,
}

impl ConfusionCounts {
    pub fn new(n_categories: usize) -> Self {
        Self {
            n_categories,
            counts: vec![0; n_categories * n_categories],
        }
    }

    /// Count pairs of `(reference, assigned)` codes.
    pub fn update_from_iter<I>(&mut self, pairs: I)
    where
        I: IntoIterator<Item = (u8, u8)>,
    {
        for (reference, assigned) in pairs {
            *self.cell_mut(reference as usize, assigned as usize) += 1;
        }
    }

    pub fn update_from_codes(&mut self, y_true: &[u8], y_pred: &[u8]) {
        debug_assert_eq!(y_true.len(), y_pred.len());
        self.update_from_iter(y_true.iter().copied().zip(y_pred.iter().copied()));
    }

    fn cell_mut(&mut self, reference: usize, assigned: usize) -> &mut usize {
        let index = self
            .index_of(reference, assigned)
            .expect("every accumulated code must be below n_categories");
        &mut self.counts[index]
    }

    fn index_of(&self, reference: usize, assigned: usize) -> Option<usize> {
        let n = self.n_categories;
        (reference < n && assigned < n).then_some(reference * n + assigned)
    }

    fn cell(&self, reference: usize, assigned: usize) -> usize {
        debug_assert!(reference < self.n_categories && assigned < self.n_categories);
        self.counts[reference * self.n_categories + assigned]
    }

    pub fn n_categories(&self) -> usize {
        self.n_categories
    }

    /// The cells in row-major order.
    pub fn counts(&self) -> &[usize] {
        &self.counts
    }

    /// One cell, `None` for a code that is not below `n_categories`.
    pub fn count(&self, reference: usize, assigned: usize) -> Option<usize> {
        self.index_of(reference, assigned).map(|i| self.counts[i])
    }

    fn row_sum(&self, reference: usize) -> usize {
        let n = self.n_categories;
        self.counts[reference * n..(reference + 1) * n].iter().sum()
    }

    fn column_sum(&self, assigned: usize) -> usize {
        (0..self.n_categories)
            .map(|reference| self.cell(reference, assigned))
            .sum()
    }

    /// `(true positives, false positives, false negatives)` of one category.
    fn marginals(&self, category: usize) -> (usize, usize, usize) {
        let true_positives = self.cell(category, category);
        (
            true_positives,
            self.column_sum(category) - true_positives,
            self.row_sum(category) - true_positives,
        )
    }

    /// By category: the diagonal.
    pub fn true_positives(&self) -> Vec<usize> {
        (0..self.n_categories)
            .map(|c| self.marginals(c).0)
            .collect()
    }

    /// By category: its column without the diagonal.
    pub fn false_positives(&self) -> Vec<usize> {
        (0..self.n_categories)
            .map(|c| self.marginals(c).1)
            .collect()
    }

    /// By category: its row without the diagonal.
    pub fn false_negatives(&self) -> Vec<usize> {
        (0..self.n_categories)
            .map(|c| self.marginals(c).2)
            .collect()
    }

    /// F1 score of each category. A category that is neither a reference nor
    /// assigned scores `zero_division`, as in scikit-learn.
    pub fn f1(&self, zero_division: f64) -> Vec<f64> {
        (0..self.n_categories)
            .map(|c| {
                let (true_positives, false_positives, false_negatives) = self.marginals(c);
                let denominator = 2 * true_positives + false_positives + false_negatives;
                if denominator == 0 {
                    zero_division
                } else {
                    (2 * true_positives) as f64 / denominator as f64
                }
            })
            .collect()
    }

    /// [`f1`](Self::f1) of a matrix that is no longer needed.
    pub fn into_f1(self, zero_division: f64) -> Vec<f64> {
        self.f1(zero_division)
    }
}

/// The confusion matrices of one container, filled on first use.
#[derive(Debug, Default)]
pub struct ConfusionCache {
    timestamps: OnceLock<ConfusionCounts>,
    annotations: OnceLock<ConfusionCounts>,
    predictions: OnceLock<ConfusionCounts>,
}

impl ConfusionCache {
    pub(crate) fn timestamps(&self) -> &OnceLock<ConfusionCounts> {
        &self.timestamps
    }

    /// The matrix over annotated intervals, or over predicted ones without
    /// `on_annotations`.
    pub(crate) fn intervals(&self, on_annotations: bool) -> &OnceLock<ConfusionCounts> {
        if on_annotations {
            &self.annotations
        } else {
            &self.predictions
        }
    }
}

/// F1 score of each category from two lists of codes, as [`ConfusionCounts::f1`].
pub fn f1_score(
    y_true: &[u8],
    y_pred: &[u8],
    n_categories: usize,
    zero_division: f64,
) -> Result<Vec<f64>> {
    validate_codes_in_range(y_true, n_categories, "y_true")?;
    validate_codes_in_range(y_pred, n_categories, "y_pred")?;
    let mut counts = ConfusionCounts::new(n_categories);
    counts.update_from_codes(y_true, y_pred);
    Ok(counts.into_f1(zero_division))
}

/// The prediction code of each annotation code. A category that the prediction
/// config lacks gets its background.
pub fn build_anno_to_pred_lookup(
    anno_config: &CategoryConfig,
    pred_config: &CategoryConfig,
) -> Vec<u8> {
    let pred_bg = pred_config
        .background_code()
        .expect("CategoryConfig::new guarantees background");
    (0..anno_config.dtype().len())
        .map(|anno_code| {
            let label = anno_config
                .dtype()
                .decode(anno_code as u8)
                .expect("code in range");
            pred_config.encode(label).unwrap_or(pred_bg)
        })
        .collect()
}

/// The annotated categories a score leaves out, one flag per annotation code.
pub(crate) struct IgnoredCategories([bool; 256]);

impl IgnoredCategories {
    /// Encode `labels` against the annotation configuration, `None` for an
    /// empty list.
    ///
    /// Fails on a label the configuration does not list.
    pub(crate) fn new(labels: &[String], anno_config: &CategoryConfig) -> Result<Option<Self>> {
        if labels.is_empty() {
            return Ok(None);
        }
        let mut flags = [false; 256];
        for label in labels {
            flags[encode_category(anno_config.dtype(), "ignore", label)? as usize] = true;
        }
        Ok(Some(Self(flags)))
    }

    /// Whether a score counts what is annotated with this code.
    pub(crate) fn is_counted(&self, annotation_code: u8) -> bool {
        !self.0[annotation_code as usize]
    }
}

/// The source category that overlaps each target interval for the most
/// timestamps. A tie goes to the lowest code.
///
/// A target without overlap gets code 0, whatever category that is.
/// [`interval_assignments`] gives it none.
pub(crate) fn match_intervals(
    target_starts: &[i64],
    target_stops: &[i64],
    source_starts: &[i64],
    source_stops: &[i64],
    source_codes: &[u8],
    n_categories: usize,
) -> Vec<u8> {
    debug_assert_eq!(source_starts.len(), source_stops.len());
    debug_assert_eq!(source_starts.len(), source_codes.len());
    debug_assert_eq!(target_starts.len(), target_stops.len());
    debug_assert!(
        target_starts.windows(2).all(|w| w[0] <= w[1]),
        "targets must be sorted"
    );
    debug_assert!(
        source_starts.windows(2).all(|w| w[0] <= w[1]),
        "sources must be sorted"
    );

    let mut matched = Vec::with_capacity(target_starts.len());
    let mut cumulative = vec![0i64; n_categories];
    let mut j_start = 0;

    for i in 0..target_starts.len() {
        cumulative.fill(0);
        while j_start < source_stops.len() && source_stops[j_start] < target_starts[i] {
            j_start += 1;
        }
        for j in j_start..source_codes.len() {
            if source_starts[j] > target_stops[i] {
                break;
            }
            let overlap =
                (target_stops[i].min(source_stops[j]) - target_starts[i].max(source_starts[j]) + 1)
                    .max(0);
            if overlap > 0 {
                cumulative[source_codes[j] as usize] += overlap;
            }
        }
        let best = cumulative
            .iter()
            .enumerate()
            .fold((0usize, i64::MIN), |(best_idx, best_val), (idx, val)| {
                let val = *val;
                if val > best_val {
                    (idx, val)
                } else {
                    (best_idx, best_val)
                }
            })
            .0 as u8;
        matched.push(best);
    }
    matched
}

// Tells the tests a cache hit from a second tally.
#[cfg(test)]
thread_local! {
    static TIMESTAMP_TALLIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn timestamp_tallies() -> usize {
    TIMESTAMP_TALLIES.with(std::cell::Cell::get)
}

#[cfg(test)]
pub(crate) fn reset_timestamp_tallies() {
    TIMESTAMP_TALLIES.with(|tallies| tallies.set(0));
}

/// Confusion matrix over the labeled timestamps whose annotation code `is_counted`
/// accepts, in prediction codes.
pub(crate) fn timestamp_confusion(
    y_anno: &Labels<'_>,
    y_pred: &ColumnSlice<'_, CategoricalDtype>,
    anno_config: &CategoryConfig,
    pred_config: &CategoryConfig,
    is_counted: impl Fn(u8) -> bool,
) -> ConfusionCounts {
    #[cfg(test)]
    TIMESTAMP_TALLIES.with(|tallies| tallies.set(tallies.get() + 1));

    let anno_to_pred = build_anno_to_pred_lookup(anno_config, pred_config);
    let mut counts = ConfusionCounts::new(pred_config.dtype().len());
    counts.update_from_iter(y_anno.codes().enumerate().filter_map(|(i, annotated)| {
        let annotated = annotated?;
        is_counted(annotated).then(|| {
            let pred = y_pred.code(i).expect("valid index");
            (anno_to_pred[annotated as usize], pred)
        })
    }));
    counts
}

/// A set of interval boundaries and per-interval category codes.
pub(crate) struct IntervalSet<'a> {
    pub starts: &'a [i64],
    pub stops: &'a [i64],
    pub codes: &'a [u8],
    pub n_categories: usize,
}

impl IntervalSet<'_> {
    fn filter(&self, keep: impl Fn(u8) -> bool) -> OwnedIntervalSet {
        let mut kept = OwnedIntervalSet {
            starts: Vec::new(),
            stops: Vec::new(),
            codes: Vec::new(),
            n_categories: self.n_categories,
        };
        for ((&start, &stop), &code) in self.starts.iter().zip(self.stops).zip(self.codes) {
            if keep(code) {
                kept.starts.push(start);
                kept.stops.push(stop);
                kept.codes.push(code);
            }
        }
        kept
    }

    /// Whether any interval shares a timestamp with `[start, stop]`, both ends
    /// included. The intervals must be sorted and disjoint.
    fn overlaps(&self, start: i64, stop: i64) -> bool {
        let first = self.stops.partition_point(|&other| other < start);
        self.starts.get(first).is_some_and(|&other| other <= stop)
    }
}

/// The owning form of [`IntervalSet`].
pub(crate) struct OwnedIntervalSet {
    starts: Vec<i64>,
    stops: Vec<i64>,
    codes: Vec<u8>,
    n_categories: usize,
}

impl OwnedIntervalSet {
    fn as_set(&self) -> IntervalSet<'_> {
        IntervalSet {
            starts: &self.starts,
            stops: &self.stops,
            codes: &self.codes,
            n_categories: self.n_categories,
        }
    }
}

/// Count the assignments between the annotated and predicted intervals of one
/// element. Each set has to be sorted and disjoint.
pub(crate) fn accumulate_interval_confusion(
    counts: &mut ConfusionCounts,
    anno: &IntervalSet<'_>,
    pred: &IntervalSet<'_>,
    anno_to_pred: &[u8],
    on_annotations: bool,
) {
    let assigned = interval_assignments(anno, pred, on_annotations);
    let reference = if on_annotations {
        anno.codes
    } else {
        pred.codes
    };
    let pairs = reference.iter().copied().zip(assigned);
    accumulate_assignment_confusion(
        counts,
        pairs.filter_map(|(reference, assigned)| Some((reference, assigned?))),
        anno_to_pred,
        on_annotations,
    );
}

/// [`accumulate_interval_confusion`] over the annotated intervals `ignored`
/// leaves counted.
pub(crate) fn accumulate_counted_interval_confusion(
    counts: &mut ConfusionCounts,
    anno: &IntervalSet<'_>,
    pred: &IntervalSet<'_>,
    ignored: &IgnoredCategories,
    anno_to_pred: &[u8],
    on_annotations: bool,
) {
    let anno = anno.filter(|code| ignored.is_counted(code));
    accumulate_interval_confusion(counts, &anno.as_set(), pred, anno_to_pred, on_annotations);
}

/// Count `pairs` of the category of an interval and the category assigned to it.
///
/// With `on_annotations` the first of a pair is an annotation code, without it
/// the second. `anno_to_pred` turns it into a prediction code.
pub(crate) fn accumulate_assignment_confusion(
    counts: &mut ConfusionCounts,
    pairs: impl Iterator<Item = (u8, u8)>,
    anno_to_pred: &[u8],
    on_annotations: bool,
) {
    let mapped = |code: u8| anno_to_pred[code as usize];
    if on_annotations {
        counts.update_from_iter(pairs.map(|(reference, assigned)| (mapped(reference), assigned)));
    } else {
        counts.update_from_iter(pairs.map(|(reference, assigned)| (reference, mapped(assigned))));
    }
}

/// The prediction code assigned to each annotated interval, or the annotation code
/// assigned to each predicted one without `on_annotations`.
///
/// A prediction over nothing but unlabeled time or ignored categories has no
/// assignment.
pub(crate) fn interval_assignments(
    anno: &IntervalSet<'_>,
    pred: &IntervalSet<'_>,
    on_annotations: bool,
) -> Vec<Option<u8>> {
    let (targets, sources) = if on_annotations {
        (anno, pred)
    } else {
        (pred, anno)
    };
    let matched = match_intervals(
        targets.starts,
        targets.stops,
        sources.starts,
        sources.stops,
        sources.codes,
        sources.n_categories,
    );
    let bounds = targets.starts.iter().zip(targets.stops);
    matched
        .into_iter()
        .zip(bounds)
        .map(|(code, (&start, &stop))| sources.overlaps(start, stop).then_some(code))
        .collect()
}

#[cfg(test)]
pub(crate) fn interval_confusion(
    anno: &IntervalSet<'_>,
    pred: &IntervalSet<'_>,
    anno_to_pred: &[u8],
    on_annotations: bool,
) -> ConfusionCounts {
    let mut counts = ConfusionCounts::new(pred.n_categories);
    accumulate_interval_confusion(&mut counts, anno, pred, anno_to_pred, on_annotations);
    counts
}

// The expected values are those of `sklearn.metrics.f1_score` with `average=None`.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::CategoryConfig;

    #[test]
    fn f1_perfect_prediction() {
        let scores = f1_score(&[0, 1, 2, 0, 1], &[0, 1, 2, 0, 1], 3, 0.0).unwrap();
        assert_eq!(scores, vec![1.0, 1.0, 1.0]);
    }

    #[test]
    fn f1_all_wrong() {
        let scores = f1_score(&[0, 0, 0], &[1, 1, 1], 2, 0.0).unwrap();
        assert_eq!(scores[0], 0.0);
        assert_eq!(scores[1], 0.0);
    }

    #[test]
    fn f1_absent_category_gets_zero() {
        let scores = f1_score(&[0, 0, 1, 1], &[0, 1, 1, 0], 3, 0.0).unwrap();
        assert_eq!(scores[2], 0.0);
    }

    #[test]
    fn f1_absent_category_takes_the_given_zero_division() {
        let scores = f1_score(&[0, 0, 1, 1], &[0, 1, 1, 0], 3, 1.0).unwrap();
        assert_eq!(scores[2], 1.0);
    }

    #[test]
    fn f1_partial_correctness() {
        // Category 0: tp=1 (idx 0), fn=1 (idx 1), fp=1 (idx 2) → F1 = 2/4 = 0.5
        // Category 1: tp=1 (idx 3), fn=1 (idx 2), fp=1 (idx 1) → F1 = 2/4 = 0.5
        let scores = f1_score(&[0, 0, 1, 1], &[0, 1, 0, 1], 2, 0.0).unwrap();
        assert!((scores[0] - 0.5).abs() < 1e-10);
        assert!((scores[1] - 0.5).abs() < 1e-10);
    }

    #[test]
    fn f1_single_sample() {
        let scores = f1_score(&[0], &[0], 2, 0.0).unwrap();
        assert_eq!(scores[0], 1.0);
        assert_eq!(scores[1], 0.0);
    }

    #[test]
    fn f1_all_same_class() {
        let scores = f1_score(&[0, 0, 0], &[0, 0, 0], 3, 0.0).unwrap();
        assert_eq!(scores[0], 1.0);
        assert_eq!(scores[1], 0.0);
        assert_eq!(scores[2], 0.0);
    }

    #[test]
    fn f1_out_of_range_true_code_is_an_error_not_a_panic() {
        let err = f1_score(&[0, 1, 255], &[0, 1, 2], 12, 0.0).unwrap_err();
        match err {
            crate::error::Error::CategoryCodeOutOfRange {
                argument,
                code,
                n_categories,
            } => {
                assert_eq!(argument, "y_true");
                assert_eq!(code, 255);
                assert_eq!(n_categories, 12);
            }
            _ => panic!("expected CategoryCodeOutOfRange, got {err:?}"),
        }
        assert!(
            err.to_string().contains("255") && err.to_string().contains("[0, 12)"),
            "{err}"
        );
    }

    #[test]
    fn f1_out_of_range_predicted_code_names_that_argument() {
        let err = f1_score(&[0, 1, 2], &[0, 1, 255], 12, 0.0).unwrap_err();
        match err {
            crate::error::Error::CategoryCodeOutOfRange { argument, code, .. } => {
                assert_eq!(argument, "y_pred");
                assert_eq!(code, 255);
            }
            _ => panic!("expected CategoryCodeOutOfRange, got {err:?}"),
        }
    }

    #[test]
    fn f1_highest_in_range_code_is_accepted() {
        let scores = f1_score(&[0, 2], &[0, 2], 3, 0.0).unwrap();
        assert_eq!(scores, vec![1.0, 0.0, 1.0]);
    }

    #[test]
    fn anno_to_pred_lookup_maps_unknown_to_background() {
        let anno = CategoryConfig::new(
            vec!["a".into(), "b".into(), "bg".into(), "undefined".into()],
            "bg",
        )
        .unwrap();
        let pred = CategoryConfig::new(vec!["a".into(), "b".into(), "bg".into()], "bg").unwrap();
        let lookup = build_anno_to_pred_lookup(&anno, &pred);
        let pred_bg = pred.background_code().unwrap();
        assert_eq!(
            lookup[anno.encode("a").unwrap() as usize],
            pred.encode("a").unwrap()
        );
        assert_eq!(
            lookup[anno.encode("b").unwrap() as usize],
            pred.encode("b").unwrap()
        );
        assert_eq!(
            lookup[anno.encode("bg").unwrap() as usize],
            pred.encode("bg").unwrap()
        );
        assert_eq!(lookup[anno.encode("undefined").unwrap() as usize], pred_bg);
    }

    #[test]
    fn anno_to_pred_lookup_same_config() {
        let config = CategoryConfig::new(vec!["a".into(), "b".into()], "b").unwrap();
        let lookup = build_anno_to_pred_lookup(&config, &config);
        assert_eq!(lookup, vec![0, 1]);
    }

    #[test]
    fn match_intervals_perfect_alignment() {
        let starts = vec![0, 5, 10];
        let stops = vec![4, 9, 14];
        let codes = vec![0, 1, 2];
        let matched = match_intervals(&starts, &stops, &starts, &stops, &codes, 3);
        assert_eq!(matched, vec![0, 1, 2]);
    }

    #[test]
    fn match_intervals_overlap_majority() {
        // Target [0, 10] overlaps source [0,6]=cat0 and [7,10]=cat1
        // Category 0 shares 7 timestamps, category 1 only 4.
        let matched = match_intervals(&[0], &[10], &[0, 7], &[6, 10], &[0, 1], 2);
        assert_eq!(matched, vec![0]);
    }

    #[test]
    fn match_intervals_two_way_tie_goes_to_the_lowest_code() {
        // Target [0, 9] is covered five timestamps by code 1 and five by code 2.
        let matched = match_intervals(&[0], &[9], &[0, 5], &[4, 9], &[1, 2], 3);
        assert_eq!(matched, vec![1]);
    }

    #[test]
    fn match_intervals_tie_among_three_codes_goes_to_the_lowest() {
        // Target [0, 11] is covered four timestamps each by codes 1, 2 and 3.
        let matched = match_intervals(&[0], &[11], &[0, 4, 8], &[3, 7, 11], &[1, 2, 3], 4);
        assert_eq!(matched, vec![1]);
    }

    #[test]
    fn match_intervals_tie_involving_code_zero_keeps_code_zero() {
        // Target [0, 9] is covered five timestamps by code 0 and five by code 2.
        let matched = match_intervals(&[0], &[9], &[0, 5], &[4, 9], &[0, 2], 3);
        assert_eq!(matched, vec![0]);
    }

    #[test]
    fn match_intervals_strict_majority_outranks_the_lower_code() {
        // Code 2 covers six timestamps against code 0's four, so the tally is
        // decided before the tie-break applies. Distinguishes "the lowest code
        // wins a tie" from "the lowest code always wins".
        let matched = match_intervals(&[0], &[9], &[0, 4], &[3, 9], &[0, 2], 3);
        assert_eq!(matched, vec![2]);
    }

    #[test]
    fn match_intervals_no_overlap() {
        // Every tally stays at zero, so the tie-break decides and code 0 wins.
        let matched = match_intervals(&[100], &[200], &[0], &[10], &[1], 2);
        assert_eq!(matched, vec![0]);
    }

    #[test]
    fn match_intervals_empty_target() {
        let matched = match_intervals(&[], &[], &[0], &[10], &[1], 2);
        assert_eq!(matched, Vec::<u8>::new());
    }

    #[test]
    fn match_intervals_empty_source() {
        // No source to tally, so the all-zero tie-break decides and code 0 wins.
        let matched = match_intervals(&[0], &[10], &[], &[], &[], 2);
        assert_eq!(matched, vec![0]);
    }

    #[test]
    fn confusion_counts_accumulates_from_code_slices() {
        let mut counts = ConfusionCounts::new(3);
        // y_true = [0, 0, 1, 1, 2], y_pred = [0, 1, 1, 2, 2]
        // tp: 0 -> 1, 1 -> 1, 2 -> 1
        // fp: 1 -> 1 (from true 0), 2 -> 1 (from true 1)
        // fn: 0 -> 1 (true 0 pred 1), 1 -> 1 (true 1 pred 2)
        counts.update_from_codes(&[0, 0, 1, 1, 2], &[0, 1, 1, 2, 2]);
        assert_eq!(counts.true_positives(), vec![1, 1, 1]);
        assert_eq!(counts.false_positives(), vec![0, 1, 1]);
        assert_eq!(counts.false_negatives(), vec![1, 1, 0]);
    }

    #[test]
    fn confusion_counts_lays_the_matrix_out_row_by_reference_code() {
        let mut counts = ConfusionCounts::new(3);
        counts.update_from_codes(&[0, 0, 1, 1, 2], &[0, 1, 1, 2, 2]);
        assert_eq!(counts.n_categories(), 3);
        // Row 0: one pair stayed at 0, one was assigned 1.
        // Row 1: one pair stayed at 1, one was assigned 2.
        // Row 2: one pair stayed at 2.
        assert_eq!(counts.counts(), &[1, 1, 0, 0, 1, 1, 0, 0, 1]);
        assert_eq!(counts.count(0, 1), Some(1));
        assert_eq!(counts.count(1, 0), Some(0));
    }

    #[test]
    fn confusion_counts_report_no_cell_for_a_code_out_of_range() {
        // The row-major offset of such a column lies in a later row.
        let mut counts = ConfusionCounts::new(3);
        counts.update_from_codes(&[0, 1], &[1, 1]);
        assert_eq!(counts.count(0, 3), None);
        assert_eq!(counts.count(3, 0), None);
        assert_eq!(counts.count(0, 1), Some(1));
    }

    #[test]
    fn confusion_counts_into_f1_matches_f1_score() {
        let mut counts = ConfusionCounts::new(3);
        counts.update_from_codes(&[0, 0, 1, 1, 2], &[0, 1, 1, 2, 2]);
        let from_counts = counts.into_f1(0.0);
        let direct = f1_score(&[0, 0, 1, 1, 2], &[0, 1, 1, 2, 2], 3, 0.0).unwrap();
        assert_eq!(from_counts, direct);
    }

    #[test]
    fn confusion_counts_accumulates_across_multiple_updates() {
        let mut a = ConfusionCounts::new(2);
        a.update_from_codes(&[0, 0, 1], &[0, 1, 1]);
        a.update_from_codes(&[1, 0], &[0, 0]);
        let a_f1 = a.into_f1(0.0);

        let b = {
            let mut b = ConfusionCounts::new(2);
            b.update_from_codes(&[0, 0, 1, 1, 0], &[0, 1, 1, 0, 0]);
            b.into_f1(0.0)
        };
        assert_eq!(a_f1, b);
    }

    #[test]
    fn accumulate_interval_confusion_matches_interval_confusion() {
        use crate::CategoryConfig;
        let cfg = CategoryConfig::new(vec!["a".into(), "b".into(), "bg".into()], "bg").unwrap();
        let lookup = build_anno_to_pred_lookup(&cfg, &cfg);
        let anno = IntervalSet {
            starts: &[0, 5, 10],
            stops: &[4, 9, 14],
            codes: &[0, 1, 0],
            n_categories: 3,
        };
        let pred = IntervalSet {
            starts: &[0, 5, 10],
            stops: &[4, 9, 14],
            codes: &[0, 1, 1],
            n_categories: 3,
        };

        let direct_anno = interval_confusion(&anno, &pred, &lookup, true).into_f1(0.0);
        let mut counts_anno = ConfusionCounts::new(3);
        accumulate_interval_confusion(&mut counts_anno, &anno, &pred, &lookup, true);
        assert_eq!(counts_anno.into_f1(0.0), direct_anno);

        let direct_pred = interval_confusion(&anno, &pred, &lookup, false).into_f1(0.0);
        let mut counts_pred = ConfusionCounts::new(3);
        accumulate_interval_confusion(&mut counts_pred, &anno, &pred, &lookup, false);
        assert_eq!(counts_pred.into_f1(0.0), direct_pred);
    }

    #[test]
    fn accumulate_interval_confusion_streams_across_two_sets() {
        use crate::CategoryConfig;
        let cfg = CategoryConfig::new(vec!["a".into(), "b".into(), "bg".into()], "bg").unwrap();
        let lookup = build_anno_to_pred_lookup(&cfg, &cfg);

        let anno_e1 = IntervalSet {
            starts: &[0, 5],
            stops: &[4, 9],
            codes: &[0, 1],
            n_categories: 3,
        };
        let pred_e1 = IntervalSet {
            starts: &[0, 5],
            stops: &[4, 9],
            codes: &[0, 1],
            n_categories: 3,
        };
        // Element 2 intervals live in a disjoint range so concatenation is sorted.
        let anno_e2 = IntervalSet {
            starts: &[20, 25],
            stops: &[24, 29],
            codes: &[1, 0],
            n_categories: 3,
        };
        let pred_e2 = IntervalSet {
            starts: &[20, 25],
            stops: &[24, 29],
            codes: &[1, 1],
            n_categories: 3,
        };

        let mut counts = ConfusionCounts::new(3);
        accumulate_interval_confusion(&mut counts, &anno_e1, &pred_e1, &lookup, true);
        accumulate_interval_confusion(&mut counts, &anno_e2, &pred_e2, &lookup, true);
        let per_element = counts.into_f1(0.0);

        let anno_concat = IntervalSet {
            starts: &[0, 5, 20, 25],
            stops: &[4, 9, 24, 29],
            codes: &[0, 1, 1, 0],
            n_categories: 3,
        };
        let pred_concat = IntervalSet {
            starts: &[0, 5, 20, 25],
            stops: &[4, 9, 24, 29],
            codes: &[0, 1, 1, 1],
            n_categories: 3,
        };
        let concat = interval_confusion(&anno_concat, &pred_concat, &lookup, true).into_f1(0.0);

        assert_eq!(per_element, concat);
    }
}
