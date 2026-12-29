//! Cleaning of predicted labels: short gaps are filled, short intervals dropped.

use std::collections::BTreeMap;

use columnar_store::{CategoricalDtype, CollectionView, ColumnSlice};

use crate::annotation::AnnotationState;
use crate::category_config::{CategoryConfig, encode_category};
use crate::dataset::Dataset;
use crate::element::{Container, Dyad, HasMetadataExt, Individual};
use crate::error::{Error, Result};
use crate::group::Group;
use crate::sample_description::SampleDescription;

use super::postprocessing::{PredictedElement, metadata_with_codes, rebuild_predicted};
use super::{HasPredictions, Predicted, PredictionPriority};

/// A number of timestamps, one for every foreground category or one per
/// category. A category missing from the map has no limit.
#[derive(Clone, Debug)]
pub enum TimestampLimit {
    Shared(i64),
    PerCategory(BTreeMap<String, i64>),
}

/// The category code of one interval and its length in timestamps.
type Interval = (u8, usize);

/// A limit as one length per category code, zero where none applies.
fn encode_limit(
    argument: &'static str,
    limit: &TimestampLimit,
    category_config: &CategoryConfig,
) -> Result<Vec<usize>> {
    let length = |value: i64| {
        usize::try_from(value).map_err(|_| Error::NegativeArgument {
            argument: argument.to_string(),
            value: value.to_string(),
        })
    };
    let mut lengths = vec![0; category_config.dtype().len()];
    match limit {
        TimestampLimit::Shared(value) => {
            let shared = length(*value)?;
            for code in category_config.foreground_codes()? {
                lengths[code as usize] = shared;
            }
        }
        TimestampLimit::PerCategory(values) => {
            for (label, &value) in values {
                let code = encode_category(category_config.dtype(), argument, label)?;
                if category_config.is_background(code)? {
                    return Err(Error::BackgroundTimestampLimit {
                        argument,
                        label: label.clone(),
                    });
                }
                lengths[code as usize] = length(value)?;
            }
        }
    }
    Ok(lengths)
}

/// Give each background interval of one element the category on both of its
/// sides, where the two agree and the interval is at most that category's
/// `max_gap` long.
fn fill_gaps(intervals: &[Interval], background: u8, max_gap: &[usize]) -> Vec<Interval> {
    let mut filled = intervals.to_vec();
    for (i, window) in intervals.windows(3).enumerate() {
        if let &[(before, _), (code, length), (after, _)] = window
            && code == background
            && before == after
            && length <= max_gap[before as usize]
        {
            filled[i + 1].0 = before;
        }
    }
    filled
}

/// Turn each interval of one element that is shorter than its category's
/// `min_duration` into background.
fn drop_short(intervals: &[Interval], background: u8, min_duration: &[usize]) -> Vec<Interval> {
    intervals
        .iter()
        .map(|&(code, length)| {
            let short = length < min_duration[code as usize];
            (if short { background } else { code }, length)
        })
        .collect()
}

/// The intervals of one element's label column, in order.
fn intervals_of(y_pred: &ColumnSlice<'_, CategoricalDtype>) -> Vec<Interval> {
    SampleDescription::from_categorical_column(y_pred, None)
        .intervals()
        .iter()
        .map(|interval| {
            let code = interval.category_code.expect("from categorical column");
            (code, interval.len)
        })
        .collect()
}

/// Relabel the intervals of every element and return the metadata with the
/// updated `y_pred`.
fn relabel_container<C>(
    container: &C,
    relabel: impl Fn(&[Interval]) -> Vec<Interval>,
) -> Result<CollectionView>
where
    C: Container + HasPredictions + HasMetadataExt,
    C::Elem: HasPredictions,
{
    let mut codes = container.buffer::<u8>(&[])?;
    for elem in container.elements() {
        let y_pred = elem.y_pred().ok_or(Error::NotDiscretized)?;
        for (code, length) in relabel(&intervals_of(&y_pred)) {
            for _ in 0..length {
                codes.push(code)?;
            }
        }
    }
    let dtype = container.prediction_category_config().dtype();
    metadata_with_codes(container, "y_pred", codes, dtype)
}

/// Fill the gaps of a container or element, resolve its overlaps, then drop
/// its short intervals.
///
/// `resolve` receives the filled container. The dropped lengths are measured
/// on the intervals it returns.
pub(crate) fn clean_container<C>(
    container: &C,
    max_gap: Option<&TimestampLimit>,
    min_duration: Option<&TimestampLimit>,
    resolve: impl FnOnce(C) -> Result<C>,
) -> Result<C>
where
    C: Clone
        + HasPredictions
        + HasMetadataExt
        + Container<
            Rebuilt<<C as Container>::Elem, <C as Container>::Ann, <C as Container>::Pred> = C,
        >,
    C::Elem: PredictedElement,
{
    if container.y_pred().is_none() {
        return Err(Error::NotDiscretized);
    }
    let category_config = container.prediction_category_config();
    let background = category_config.background_code()?;
    let max_gap = max_gap
        .map(|limit| encode_limit("max_gap", limit, category_config))
        .transpose()?;
    let min_duration = min_duration
        .map(|limit| encode_limit("min_duration", limit, category_config))
        .transpose()?;

    let mut cleaned = container.clone();
    if let Some(max_gap) = max_gap {
        let metadata = relabel_container(&cleaned, |intervals| {
            fill_gaps(intervals, background, &max_gap)
        })?;
        cleaned = rebuild_predicted(&cleaned, metadata)?;
    }
    cleaned = resolve(cleaned)?;
    if let Some(min_duration) = min_duration {
        let metadata = relabel_container(&cleaned, |intervals| {
            drop_short(intervals, background, &min_duration)
        })?;
        cleaned = rebuild_predicted(&cleaned, metadata)?;
    }
    Ok(cleaned)
}

/// Implement `clean_predictions` on types whose elements never overlap.
macro_rules! impl_clean_predictions {
    ($ty:ty) => {
        impl<A: AnnotationState> $ty {
            /// Fill short gaps between predicted intervals of one category,
            /// then turn short intervals into background.
            pub fn clean_predictions(
                &self,
                max_gap: Option<&TimestampLimit>,
                min_duration: Option<&TimestampLimit>,
            ) -> Result<Self> {
                clean_container(self, max_gap, min_duration, Ok)
            }
        }
    };
}
impl_clean_predictions!(Individual<A, Predicted>);
impl_clean_predictions!(Dyad<A, Predicted>);
impl_clean_predictions!(Group<Individual<A, Predicted>, A, Predicted>);
impl_clean_predictions!(Dataset<Individual<A, Predicted>, A, Predicted>);

/// Implement `clean_predictions` on containers of dyads, where the predictions
/// of one actor can overlap.
macro_rules! impl_clean_dyad_predictions {
    ($ty:ty) => {
        impl<A: AnnotationState> $ty {
            /// Fill short gaps between predicted intervals of one category,
            /// resolve overlaps under `priority`, then turn short intervals
            /// into background. Without a priority, overlaps stay.
            pub fn clean_predictions(
                &self,
                max_gap: Option<&TimestampLimit>,
                min_duration: Option<&TimestampLimit>,
                priority: Option<PredictionPriority>,
            ) -> Result<Self> {
                clean_container(self, max_gap, min_duration, |filled| match priority {
                    Some(priority) => filled.resolve_overlapping_predictions(priority, None, false),
                    None => Ok(filled),
                })
            }
        }
    };
}
impl_clean_dyad_predictions!(Group<Dyad<A, Predicted>, A, Predicted>);
impl_clean_dyad_predictions!(Dataset<Dyad<A, Predicted>, A, Predicted>);

#[cfg(test)]
mod tests {
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    use super::*;

    const BACKGROUND: u8 = 1;

    fn config() -> CategoryConfig {
        CategoryConfig::new(
            vec!["approach".into(), "background".into(), "groom".into()],
            "background",
        )
        .expect("valid config")
    }

    fn per_category(limits: &[(&str, i64)]) -> TimestampLimit {
        TimestampLimit::PerCategory(
            limits
                .iter()
                .map(|&(label, value)| (label.to_string(), value))
                .collect(),
        )
    }

    #[test]
    fn a_shared_limit_leaves_the_background_out() {
        let encoded = encode_limit("max_gap", &TimestampLimit::Shared(3), &config());
        assert_eq!(encoded.expect("valid limit"), [3, 0, 3]);
    }

    #[test]
    fn a_missing_category_has_no_limit() {
        let encoded = encode_limit("max_gap", &per_category(&[("groom", 2)]), &config());
        assert_eq!(encoded.expect("valid limit"), [0, 0, 2]);
    }

    #[test]
    fn an_invalid_limit_names_its_argument() {
        for (limit, message) in [
            (
                TimestampLimit::Shared(-1),
                "max_gap must not be negative, got -1",
            ),
            (
                per_category(&[("approach", 1), ("groom", -4)]),
                "max_gap must not be negative, got -4",
            ),
            (
                per_category(&[("typo", 1)]),
                "max_gap: 'typo' is no category; \
                 the categories are 'approach', 'background', 'groom'",
            ),
            (
                per_category(&[("background", 1)]),
                "max_gap has the background 'background', but applies to the other categories \
                 only. Leave 'background' out",
            ),
        ] {
            let error = encode_limit("max_gap", &limit, &config()).expect_err("invalid limit");
            assert_eq!(error.to_string(), message);
        }
    }

    #[test]
    fn a_gap_is_filled_up_to_the_limit_of_its_category() {
        let intervals = [
            (0, 1),
            (1, 2),
            (0, 1),
            (1, 3),
            (0, 1),
            (2, 1),
            (1, 2),
            (2, 1),
        ];
        assert_eq!(
            fill_gaps(&intervals, BACKGROUND, &[2, 0, 1]),
            [
                (0, 1),
                (0, 2),
                (0, 1),
                (1, 3),
                (0, 1),
                (2, 1),
                (1, 2),
                (2, 1)
            ]
        );
    }

    #[test]
    fn only_background_between_two_intervals_of_one_category_is_a_gap() {
        let intervals = [(1, 1), (0, 1), (2, 1), (0, 1), (1, 1), (2, 1), (1, 1)];
        assert_eq!(fill_gaps(&intervals, BACKGROUND, &[9, 0, 9]), intervals);
        assert_eq!(fill_gaps(&[], BACKGROUND, &[9, 0, 9]), []);
    }

    #[test]
    fn an_interval_is_dropped_below_the_limit_of_its_category() {
        let intervals = [(0, 2), (1, 1), (0, 3), (2, 2), (1, 1)];
        assert_eq!(
            drop_short(&intervals, BACKGROUND, &[3, 0, 2]),
            [(1, 2), (1, 1), (0, 3), (2, 2), (1, 1)]
        );
    }

    fn encode(codes: &[u8]) -> Vec<Interval> {
        codes
            .chunk_by(|a, b| a == b)
            .map(|run| (run[0], run.len()))
            .collect()
    }

    fn decode(intervals: &[Interval]) -> Vec<u8> {
        intervals
            .iter()
            .flat_map(|&(code, length)| std::iter::repeat_n(code, length))
            .collect()
    }

    /// The samples around `at` that carry the same code, without interruption.
    fn stretch_around(codes: &[u8], at: usize) -> (usize, usize) {
        let mut first = at;
        while first > 0 && codes[first - 1] == codes[at] {
            first -= 1;
        }
        let mut last = at;
        while last + 1 < codes.len() && codes[last + 1] == codes[at] {
            last += 1;
        }
        (first, last)
    }

    #[test]
    fn random_labels_match_a_search_around_every_sample() {
        let mut rng = StdRng::seed_from_u64(11);
        let (mut num_filled, mut num_dropped) = (0, 0);
        for _ in 0..500 {
            let mut codes = Vec::new();
            for _ in 0..rng.gen_range(0..25) {
                let code = rng.gen_range(0..3);
                codes.extend(vec![code; rng.gen_range(1..5)]);
            }
            let limits = [rng.gen_range(0..6), 0, rng.gen_range(0..6)];

            let filled: Vec<u8> = (0..codes.len())
                .map(|at| {
                    let (first, last) = stretch_around(&codes, at);
                    if codes[at] != BACKGROUND || first == 0 || last + 1 == codes.len() {
                        return codes[at];
                    }
                    let (before, after) = (codes[first - 1], codes[last + 1]);
                    let fits = last - first < limits[before as usize];
                    if before == after && fits {
                        before
                    } else {
                        BACKGROUND
                    }
                })
                .collect();
            let dropped: Vec<u8> = (0..codes.len())
                .map(|at| {
                    let (first, last) = stretch_around(&codes, at);
                    let long = last - first + 1 >= limits[codes[at] as usize];
                    if long { codes[at] } else { BACKGROUND }
                })
                .collect();

            let intervals = encode(&codes);
            assert_eq!(decode(&fill_gaps(&intervals, BACKGROUND, &limits)), filled);
            assert_eq!(
                decode(&drop_short(&intervals, BACKGROUND, &limits)),
                dropped
            );
            num_filled += usize::from(filled != codes);
            num_dropped += usize::from(dropped != codes);
        }
        assert!(num_filled > 50 && num_dropped > 50);
    }
}
