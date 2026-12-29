use std::borrow::Cow;
use std::sync::Arc;

use columnar_store::{CategoricalDtype, ColumnBuffer, ColumnSlice, F64};
use ndarray::{ArcArray2, IxDyn};

use crate::annotation::{Annotated, AnnotationState, HasAnnotations};
use crate::category_config::CategoryConfig;
use crate::element::{CacheKind, Container, Dyad, Element, HasMetadataExt, Individual};
use crate::error::{Error, Result};
use crate::observations::Observations;
use crate::prediction::{
    HasPredictions, Predicted, Unpredicted, predict_and_rebuild, proba_from_caller,
    y_pred_from_metadata, y_proba_from_metadata,
};
use crate::sample_description::SampleDescription;
use crate::scoring::{
    ConfusionCounts, IgnoredCategories, IntervalSet, build_anno_to_pred_lookup, timestamp_confusion,
};

use super::Group;

impl<A: AnnotationState> Group<Individual<A, Unpredicted>, A, Unpredicted> {
    /// Take a probability matrix of shape `(num_samples, n_categories)` as the
    /// predictions. Earlier predictions are replaced.
    pub fn with_predictions(
        &self,
        y_proba: ArcArray2<f64>,
        category_config: Arc<CategoryConfig>,
    ) -> Result<Group<Individual<A, Predicted>, A, Predicted>> {
        use crate::element::HasMetadata;
        let buf = proba_from_caller(y_proba, self.num_samples(), &category_config)?;
        self.with_predictions_from_buffer(buf, category_config)
    }

    pub(crate) fn with_predictions_from_buffer(
        &self,
        proba_buf: ColumnBuffer<f64>,
        category_config: Arc<CategoryConfig>,
    ) -> Result<Group<Individual<A, Predicted>, A, Predicted>> {
        let pred = category_config.clone();
        predict_and_rebuild(self, proba_buf, category_config, |elem, metadata| {
            elem.with_state(metadata, elem.annotation_config.clone(), pred.clone())
        })
    }
}

impl<A: AnnotationState> Group<Dyad<A, Unpredicted>, A, Unpredicted> {
    /// Take a probability matrix of shape `(num_samples, n_categories)` as the
    /// predictions. Earlier predictions are replaced.
    pub fn with_predictions(
        &self,
        y_proba: ArcArray2<f64>,
        category_config: Arc<CategoryConfig>,
    ) -> Result<Group<Dyad<A, Predicted>, A, Predicted>> {
        use crate::element::HasMetadata;
        let buf = proba_from_caller(y_proba, self.num_samples(), &category_config)?;
        self.with_predictions_from_buffer(buf, category_config)
    }

    pub(crate) fn with_predictions_from_buffer(
        &self,
        proba_buf: ColumnBuffer<f64>,
        category_config: Arc<CategoryConfig>,
    ) -> Result<Group<Dyad<A, Predicted>, A, Predicted>> {
        let pred = category_config.clone();
        predict_and_rebuild(self, proba_buf, category_config, |elem, metadata| {
            elem.with_state(metadata, elem.annotation_config.clone(), pred.clone())
        })
    }
}

impl<A: AnnotationState> Group<Individual<A, Predicted>, A, Predicted> {
    /// Take a probability matrix of shape `(num_samples, n_categories)` as the
    /// predictions. Earlier predictions are replaced.
    pub fn with_predictions(
        &self,
        y_proba: ArcArray2<f64>,
        category_config: Arc<CategoryConfig>,
    ) -> Result<Group<Individual<A, Predicted>, A, Predicted>> {
        use crate::element::HasMetadata;
        let buf = proba_from_caller(y_proba, self.num_samples(), &category_config)?;
        self.with_predictions_from_buffer(buf, category_config)
    }

    pub(crate) fn with_predictions_from_buffer(
        &self,
        proba_buf: ColumnBuffer<f64>,
        category_config: Arc<CategoryConfig>,
    ) -> Result<Group<Individual<A, Predicted>, A, Predicted>> {
        let pred = category_config.clone();
        predict_and_rebuild(self, proba_buf, category_config, |elem, metadata| {
            elem.with_state(metadata, elem.annotation_config.clone(), pred.clone())
        })
    }
}

impl<A: AnnotationState> Group<Dyad<A, Predicted>, A, Predicted> {
    /// Take a probability matrix of shape `(num_samples, n_categories)` as the
    /// predictions. Earlier predictions are replaced.
    pub fn with_predictions(
        &self,
        y_proba: ArcArray2<f64>,
        category_config: Arc<CategoryConfig>,
    ) -> Result<Group<Dyad<A, Predicted>, A, Predicted>> {
        use crate::element::HasMetadata;
        let buf = proba_from_caller(y_proba, self.num_samples(), &category_config)?;
        self.with_predictions_from_buffer(buf, category_config)
    }

    pub(crate) fn with_predictions_from_buffer(
        &self,
        proba_buf: ColumnBuffer<f64>,
        category_config: Arc<CategoryConfig>,
    ) -> Result<Group<Dyad<A, Predicted>, A, Predicted>> {
        let pred = category_config.clone();
        predict_and_rebuild(self, proba_buf, category_config, |elem, metadata| {
            elem.with_state(metadata, elem.annotation_config.clone(), pred.clone())
        })
    }
}

impl<E: Element, A: AnnotationState> HasPredictions for Group<E, A, Predicted> {
    fn y_proba(&self) -> ColumnSlice<'_, F64> {
        y_proba_from_metadata(self.metadata())
    }

    fn y_pred(&self) -> Option<ColumnSlice<'_, CategoricalDtype>> {
        y_pred_from_metadata(self.metadata())
    }

    fn prediction_category_config(&self) -> &Arc<CategoryConfig> {
        &self.prediction_config
    }

    fn prediction_cache(&self) -> &<Predicted as crate::prediction::PredictionState>::Cache {
        &self.prediction_cache
    }

    fn prediction_assignment_cache(
        &self,
    ) -> &<Predicted as crate::prediction::PredictionState>::Cache {
        &self.prediction_assignment_cache
    }
}

macro_rules! impl_group_predict {
    ($elem:ident, $pred_state:ty) => {
        impl<A: AnnotationState> Group<$elem<A, $pred_state>, A, $pred_state> {
            pub fn predict(
                &self,
                model: &impl crate::model::Model,
                extractor: &impl crate::extractor::Extractor<$elem<A, $pred_state>>,
                category_config: Arc<CategoryConfig>,
            ) -> Result<Group<$elem<A, Predicted>, A, Predicted>> {
                let buf = crate::prediction::extract_and_predict(
                    self,
                    model,
                    extractor as &dyn crate::extractor::Extractor<$elem<A, $pred_state>>,
                    category_config.dtype().len(),
                )?;
                self.with_predictions_from_buffer(buf, category_config)
            }
        }
    };
}
impl_group_predict!(Individual, Unpredicted);
impl_group_predict!(Individual, Predicted);
impl_group_predict!(Dyad, Unpredicted);
impl_group_predict!(Dyad, Predicted);

/// Confusion matrix over timestamps. Only the one without ignored categories is
/// cached.
pub(crate) fn confusion_timestamps_container<'a, C: HasAnnotations + HasPredictions>(
    container: &'a C,
    ignore: &[String],
) -> Result<Cow<'a, ConfusionCounts>> {
    if let Some(ignored) = IgnoredCategories::new(ignore, container.category_config())? {
        let counts = tally_timestamps(container, |code| ignored.is_counted(code))?;
        return Ok(Cow::Owned(counts));
    }
    let slot = container.confusion_cache().timestamps();
    if let Some(cached) = slot.get() {
        return Ok(Cow::Borrowed(cached));
    }
    let _ = slot.set(tally_timestamps(container, |_| true)?);
    Ok(Cow::Borrowed(slot.get().expect("just set")))
}

fn tally_timestamps<C: HasAnnotations + HasPredictions>(
    container: &C,
    is_counted: impl Fn(u8) -> bool,
) -> Result<ConfusionCounts> {
    let y_pred = container.y_pred().ok_or(Error::NotDiscretized)?;
    Ok(timestamp_confusion(
        &container.y(),
        &y_pred,
        container.category_config(),
        container.prediction_category_config(),
        is_counted,
    ))
}

pub(crate) fn f1_score_timestamps_container<C: HasAnnotations + HasPredictions>(
    container: &C,
    zero_division: f64,
    ignore: &[String],
) -> Result<Vec<f64>> {
    Ok(confusion_timestamps_container(container, ignore)?.f1(zero_division))
}

/// Implement the scoring methods on one annotated and predicted type.
macro_rules! impl_scoring_methods {
    ($ty:ty) => {
        impl $ty {
            /// Per-category F1 scores at sample (timestamp) level.
            ///
            /// Timestamps annotated with a category `ignore` names are not counted.
            pub fn f1_score_timestamps(
                &self,
                zero_division: f64,
                ignore: &[String],
            ) -> $crate::Result<Vec<f64>> {
                $crate::group::f1_score_timestamps_container(self, zero_division, ignore)
            }
            /// Per-category F1 scores at annotation interval level.
            ///
            /// Annotated intervals of a category `ignore` names are not counted.
            pub fn f1_score_annotations(
                &self,
                zero_division: f64,
                ignore: &[String],
            ) -> $crate::Result<Vec<f64>> {
                $crate::group::f1_score_intervals_container(self, true, zero_division, ignore)
            }
            /// Per-category F1 scores at prediction interval level.
            ///
            /// Overlap with the categories `ignore` names is not counted. A
            /// predicted interval with no other overlap is not counted.
            pub fn f1_score_predictions(
                &self,
                zero_division: f64,
                ignore: &[String],
            ) -> $crate::Result<Vec<f64>> {
                $crate::group::f1_score_intervals_container(self, false, zero_division, ignore)
            }
            /// Per-timestamp confusion matrix.
            ///
            /// Timestamps annotated with a category `ignore` names are not counted.
            pub fn confusion_timestamps(
                &self,
                ignore: &[String],
            ) -> $crate::Result<$crate::ConfusionCounts> {
                Ok($crate::group::confusion_timestamps_container(self, ignore)?.into_owned())
            }
            /// Confusion matrix over annotation intervals.
            ///
            /// Annotated intervals of a category `ignore` names are not counted.
            pub fn confusion_annotations(
                &self,
                ignore: &[String],
            ) -> $crate::Result<$crate::ConfusionCounts> {
                Ok($crate::group::confusion_intervals_container(self, true, ignore)?.into_owned())
            }
            /// Confusion matrix over prediction intervals.
            ///
            /// Overlap with the categories `ignore` names is not counted. A
            /// predicted interval with no other overlap is not counted.
            pub fn confusion_predictions(
                &self,
                ignore: &[String],
            ) -> $crate::Result<$crate::ConfusionCounts> {
                Ok($crate::group::confusion_intervals_container(self, false, ignore)?.into_owned())
            }
            /// Annotation intervals with the prediction each was assigned.
            pub fn annotations_with_predicted_category(
                &self,
            ) -> $crate::Result<&$crate::observations::Observations> {
                $crate::group::annotations_with_predicted_category_container(self)
            }
            /// Prediction intervals with the annotation each was assigned.
            pub fn predictions_with_true_category(
                &self,
            ) -> $crate::Result<&$crate::observations::Observations> {
                $crate::group::predictions_with_true_category_container(self)
            }
        }
    };
}
pub(crate) use impl_scoring_methods;

impl_scoring_methods!(Group<Individual<Annotated, Predicted>, Annotated, Predicted>);
impl_scoring_methods!(Group<Dyad<Annotated, Predicted>, Annotated, Predicted>);

/// Visit the annotated and the predicted intervals of each element.
///
/// The intervals of one element are sorted, as `match_intervals` needs them.
/// Unlabeled time is no annotated interval. No observation table is built.
fn for_each_element_interval_set<C>(
    container: &C,
    mut visit: impl FnMut(&IntervalSet<'_>, &IntervalSet<'_>),
) -> Result<()>
where
    C::Elem: HasPredictions + HasAnnotations,
    C: Container + HasAnnotations + HasPredictions,
{
    #[cfg(test)]
    INTERVAL_WALKS.with(|walks| walks.set(walks.get() + 1));

    let anno_n_categories = container.category_config().dtype().len();
    let pred_n_categories = container.prediction_category_config().dtype().len();

    for elem in container.elements() {
        let y_pred = elem.y_pred().ok_or(Error::NotDiscretized)?;
        let y_anno = elem.y();
        let ts = elem.trajectory().timestamps();
        let timestamp_at = |i: usize| ts.get(i).expect("in bounds").round() as i64;

        let (pred_starts, pred_stops, pred_codes) =
            SampleDescription::from_categorical_column(&y_pred, None)
                .labeled_interval_bounds(timestamp_at);
        let (anno_starts, anno_stops, anno_codes) =
            y_anno.describe(None).labeled_interval_bounds(timestamp_at);

        let anno = IntervalSet {
            starts: &anno_starts,
            stops: &anno_stops,
            codes: &anno_codes,
            n_categories: anno_n_categories,
        };
        let pred = IntervalSet {
            starts: &pred_starts,
            stops: &pred_stops,
            codes: &pred_codes,
            n_categories: pred_n_categories,
        };
        visit(&anno, &pred);
    }
    Ok(())
}

/// Confusion matrix over annotated or predicted intervals. Only the one without
/// ignored categories is cached.
pub(crate) fn confusion_intervals_container<'a, C>(
    container: &'a C,
    on_annotations: bool,
    ignore: &[String],
) -> Result<Cow<'a, ConfusionCounts>>
where
    C::Elem: HasPredictions + HasAnnotations,
    C: Container + HasAnnotations + HasPredictions,
{
    if let Some(ignored) = IgnoredCategories::new(ignore, container.category_config())? {
        let counts = build_interval_confusion(container, on_annotations, Some(&ignored))?;
        return Ok(Cow::Owned(counts));
    }
    let slot = container.confusion_cache().intervals(on_annotations);
    if let Some(cached) = slot.get() {
        return Ok(Cow::Borrowed(cached));
    }
    let counts = build_interval_confusion(container, on_annotations, None)?;
    let _ = slot.set(counts);
    Ok(Cow::Borrowed(slot.get().expect("just set")))
}

/// Count the assignments of one matching direction. Those without ignored
/// categories are read from the table of assignments if it exists already.
fn build_interval_confusion<C>(
    container: &C,
    on_annotations: bool,
    ignored: Option<&IgnoredCategories>,
) -> Result<ConfusionCounts>
where
    C::Elem: HasPredictions + HasAnnotations,
    C: Container + HasAnnotations + HasPredictions,
{
    let anno_to_pred = build_anno_to_pred_lookup(
        container.category_config(),
        container.prediction_category_config(),
    );
    let mut counts = ConfusionCounts::new(container.prediction_category_config().dtype().len());

    let (decorated, assignment_column) = if on_annotations {
        (
            container.annotation_assignment_cache().get(),
            "predicted_category",
        )
    } else {
        (
            container.prediction_assignment_cache().get(),
            "true_category",
        )
    };
    if ignored.is_none()
        && let Some(table) = decorated
    {
        let assigned = table.codes(assignment_column)?;
        crate::scoring::accumulate_assignment_confusion(
            &mut counts,
            table.category_codes().into_iter().zip(assigned),
            &anno_to_pred,
            on_annotations,
        );
        return Ok(counts);
    }

    for_each_element_interval_set(container, |anno, pred| match ignored {
        Some(ignored) => crate::scoring::accumulate_counted_interval_confusion(
            &mut counts,
            anno,
            pred,
            ignored,
            &anno_to_pred,
            on_annotations,
        ),
        None => crate::scoring::accumulate_interval_confusion(
            &mut counts,
            anno,
            pred,
            &anno_to_pred,
            on_annotations,
        ),
    })?;
    Ok(counts)
}

pub(crate) fn f1_score_intervals_container<C>(
    container: &C,
    on_annotations: bool,
    zero_division: f64,
    ignore: &[String],
) -> Result<Vec<f64>>
where
    C::Elem: HasPredictions + HasAnnotations,
    C: Container + HasAnnotations + HasPredictions,
{
    Ok(confusion_intervals_container(container, on_annotations, ignore)?.f1(zero_division))
}

// Tells the tests a cache hit from a rebuild.
#[cfg(test)]
thread_local! {
    static INTERVAL_WALKS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
fn interval_walks() -> usize {
    INTERVAL_WALKS.with(std::cell::Cell::get)
}

#[cfg(test)]
fn reset_interval_walks() {
    INTERVAL_WALKS.with(|walks| walks.set(0));
}

/// The assignment of every interval, in the row order of `annotations()` or
/// `predictions()`. `None` stands for an interval without one.
fn interval_assignments_container<C>(container: &C, on_annotations: bool) -> Result<Vec<Option<u8>>>
where
    C::Elem: HasPredictions + HasAnnotations,
    C: Container + HasAnnotations + HasPredictions,
{
    let mut assigned = Vec::new();
    for_each_element_interval_set(container, |anno, pred| {
        assigned.extend(crate::scoring::interval_assignments(
            anno,
            pred,
            on_annotations,
        ));
    })?;
    Ok(assigned)
}

/// The table of annotated intervals with the prediction assigned to each one in
/// the column `predicted_category`. Cached here and in every child.
pub(crate) fn annotations_with_predicted_category_container<C>(
    container: &C,
) -> Result<&Observations>
where
    C::Elem: HasPredictions + HasAnnotations,
    C: Container + HasAnnotations + HasPredictions,
{
    if let Some(cached) = container.annotation_assignment_cache().get() {
        return Ok(cached);
    }
    let assigned = interval_assignments_container(container, true)?;
    let dtype = Arc::clone(container.prediction_category_config().dtype());
    let table = decorate(
        container.annotations(),
        "predicted_category",
        assigned,
        dtype,
    )?;
    let _ = container.annotation_assignment_cache().set(table);
    let cached = container
        .annotation_assignment_cache()
        .get()
        .expect("just set");
    crate::observations::distribute_to_items(container, cached, |item, item_obs| {
        item.distribute_observations(item_obs, CacheKind::AnnotationAssignment)
    });
    Ok(cached)
}

/// The table of predicted intervals with the annotation assigned to each one in
/// the column `true_category`. Predicted intervals without labeled overlap have
/// no row. Cached here and in every child.
pub(crate) fn predictions_with_true_category_container<C>(container: &C) -> Result<&Observations>
where
    C::Elem: HasPredictions + HasAnnotations,
    C: Container + HasAnnotations + HasPredictions,
{
    if let Some(cached) = container.prediction_assignment_cache().get() {
        return Ok(cached);
    }
    let assigned = interval_assignments_container(container, false)?;
    let dtype = Arc::clone(container.category_config().dtype());
    let table = decorate(container.predictions()?, "true_category", assigned, dtype)?;
    let _ = container.prediction_assignment_cache().set(table);
    let cached = container
        .prediction_assignment_cache()
        .get()
        .expect("just set");
    crate::observations::distribute_to_items(container, cached, |item, item_obs| {
        item.distribute_observations(item_obs, CacheKind::PredictionAssignment)
    });
    Ok(cached)
}

/// Copy the rows of an observation table that have an assignment, and append the
/// assignments as one categorical column.
fn decorate(
    observations: &Observations,
    column: &str,
    assigned: Vec<Option<u8>>,
    dtype: Arc<CategoricalDtype>,
) -> Result<Observations> {
    let codes: Vec<u8> = assigned.iter().copied().flatten().collect();
    let n = codes.len();
    let table = if n == assigned.len() {
        observations.table().clone()
    } else {
        let rows: Vec<usize> = (0..assigned.len())
            .filter(|&row| assigned[row].is_some())
            .collect();
        observations.table().select_indices(&rows)?
    };
    let codes = ColumnBuffer::from_vec(codes).into_categorical_column(IxDyn(&[n]), dtype)?;
    Ok(Observations::from_table_unchecked(
        table.with_column(column, codes)?,
    ))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use columnar_store::{DiscreteDType, DiscreteScalar};
    use ndarray::Array2;
    use tabular_intervals::{Integer, IntervalTable};

    use rand::SeedableRng;
    use rand::rngs::StdRng;

    use super::*;
    use crate::annotation::{categorical_column_from_labels, i64_column};
    use crate::dataset::Dataset;
    use crate::element::{ElementIterable, make_trajectory};

    /// A ten-sample individual with one annotated interval and a discretized
    /// prediction.
    fn scored_individual() -> Individual<Annotated, Predicted> {
        let config = Arc::new(
            CategoryConfig::new(vec!["approach".into(), "background".into()], "background")
                .expect("valid config"),
        );
        let observations = IntervalTable::<Integer>::new(vec![2], vec![4])
            .expect("valid intervals")
            .with_column(
                "category",
                categorical_column_from_labels(config.dtype(), &["approach"]),
            )
            .expect("category column");
        let y_proba = Array2::from_shape_fn((10, 2), |(sample, category)| {
            let predicted = usize::from(!(2..=6).contains(&sample));
            if category == predicted { 0.8 } else { 0.2 }
        });
        Individual::new(make_trajectory(0, 9))
            .with_annotations(&observations, Arc::clone(&config))
            .expect("annotate")
            .with_predictions(y_proba.into_shared(), config)
            .expect("predict")
            .discretize(None)
            .expect("discretize")
    }

    /// The annotation configuration of the narrowed-prediction fixtures:
    /// three categories, of which the prediction side lists two.
    fn wide_annotation_config() -> Arc<CategoryConfig> {
        Arc::new(
            CategoryConfig::new(
                vec!["approach".into(), "background".into(), "groom".into()],
                "background",
            )
            .expect("valid config"),
        )
    }

    /// A prediction configuration that omits a category the annotation
    /// configuration lists and orders the rest the other way, so `anno_to_pred`
    /// maps every annotation code onto a different prediction code.
    fn narrow_prediction_config() -> Arc<CategoryConfig> {
        Arc::new(
            CategoryConfig::new(vec!["background".into(), "approach".into()], "background")
                .expect("valid config"),
        )
    }

    /// Probabilities over the narrowed configuration for `n_elements`
    /// sixteen-sample elements laid end to end.
    ///
    /// The argmax predicts approach over [2, 8] and [12, 13] of every element
    /// but the fourth, which predicts approach over [0, 5]. That fourth span
    /// gives the prediction side of the tally a reference order that differs
    /// from its reverse.
    fn narrow_prediction_proba(n_elements: usize) -> Array2<f64> {
        // Codes in the narrowed configuration: background 0, approach 1.
        Array2::from_shape_fn((16 * n_elements, 2), |(row, category)| {
            let (element, sample) = (row / 16, row % 16);
            let predicted = if element == 3 {
                usize::from(sample <= 5)
            } else {
                usize::from((2..=8).contains(&sample) || (12..=13).contains(&sample))
            };
            if category == predicted { 0.8 } else { 0.2 }
        })
    }

    /// A sixteen-sample individual scored against a narrowed prediction
    /// configuration.
    ///
    /// Annotated approach over [2, 6] and groom over [9, 11]. Both interval
    /// matrices differ from their transpose, so mapping the wrong side of the
    /// pair, or swapping the rows for the columns, changes the counts.
    fn scored_individual_with_a_narrower_prediction_config() -> Individual<Annotated, Predicted> {
        let config = wide_annotation_config();
        let observations = IntervalTable::<Integer>::new(vec![2, 9], vec![6, 11])
            .expect("valid intervals")
            .with_column(
                "category",
                categorical_column_from_labels(config.dtype(), &["approach", "groom"]),
            )
            .expect("category column");
        Individual::new(make_trajectory(0, 15))
            .with_annotations(&observations, config)
            .expect("annotate")
            .with_predictions(
                narrow_prediction_proba(1).into_shared(),
                narrow_prediction_config(),
            )
            .expect("predict")
            .discretize(None)
            .expect("discretize")
    }

    /// Four sixteen-sample individuals scored against the same narrowed
    /// prediction configuration, each annotated differently.
    ///
    /// Actor 1 is annotated approach over [2, 6] and groom over [9, 11]; actor
    /// 2 approach over [2, 6]; actor 3 groom over [0, 3]; actor 4 approach over
    /// [8, 12] under a prediction covering a different span. The four elements
    /// contribute different matrices, and the prediction direction differs from
    /// its reverse, so reordering the rows that tally pairs changes the counts.
    /// The annotation reference reads the same backwards here, and
    /// `tests/test_confusion.rs` pins that direction's row order over a
    /// different fixture.
    fn scored_group_with_a_narrower_prediction_config()
    -> Group<Individual<Annotated, Predicted>, Annotated, Predicted> {
        let mut trajectories = BTreeMap::new();
        for actor in [1, 2, 3, 4] {
            trajectories.insert(DiscreteScalar::I64(actor), make_trajectory(0, 15));
        }
        let group = Group::<Individual>::from_trajectories(trajectories, DiscreteDType::I64)
            .expect("non-empty group");
        let config = wide_annotation_config();
        let observations =
            IntervalTable::<Integer>::new(vec![2, 9, 2, 0, 8], vec![6, 11, 6, 3, 12])
                .expect("valid intervals")
                .with_column(
                    "category",
                    categorical_column_from_labels(
                        config.dtype(),
                        &["approach", "groom", "approach", "groom", "approach"],
                    ),
                )
                .expect("category column")
                .with_column("actor", i64_column(vec![1, 1, 2, 3, 4]))
                .expect("actor column");
        group
            .with_annotations(&observations, config)
            .expect("annotate")
            .with_predictions(
                narrow_prediction_proba(4).into_shared(),
                narrow_prediction_config(),
            )
            .expect("predict")
            .discretize(None)
            .expect("discretize")
    }

    /// Require every observation slot on `container` to be empty.
    ///
    /// Scoring streams the per-element `y` and `y_pred` columns, so a score
    /// request must leave the interval tables unbuilt however large the
    /// container is.
    fn assert_no_observation_table_was_built<C: HasAnnotations + HasPredictions>(container: &C) {
        assert!(
            container.annotation_cache().get().is_none(),
            "a score request built the annotation table"
        );
        assert!(
            container.prediction_cache().get().is_none(),
            "a score request built the prediction table"
        );
        assert!(
            container.annotation_assignment_cache().get().is_none(),
            "a score request built the decorated annotation table"
        );
        assert!(
            container.prediction_assignment_cache().get().is_none(),
            "a score request built the decorated prediction table"
        );
    }

    #[test]
    fn a_score_request_materializes_no_observation_table() {
        let group = scored_group_with_a_narrower_prediction_config();
        assert_no_observation_table_was_built(&group);

        let _ = group
            .f1_score_timestamps(0.0, &[])
            .expect("timestamp scores");
        let _ = group
            .f1_score_annotations(0.0, &[])
            .expect("annotation scores");
        let _ = group
            .f1_score_predictions(0.0, &[])
            .expect("prediction scores");
        let _ = group.confusion_timestamps(&[]).expect("timestamp matrix");
        let _ = group.confusion_annotations(&[]).expect("annotation matrix");
        let _ = group.confusion_predictions(&[]).expect("prediction matrix");

        assert_no_observation_table_was_built(&group);
        for element in group.elements() {
            assert_no_observation_table_was_built(element);
        }
    }

    #[test]
    fn the_annotation_assignment_table_is_built_once() {
        let individual = scored_individual();
        reset_interval_walks();

        let first = individual
            .annotations_with_predicted_category()
            .expect("decorated annotations");
        assert_eq!(interval_walks(), 1);

        let second = individual
            .annotations_with_predicted_category()
            .expect("decorated annotations");
        assert_eq!(
            interval_walks(),
            1,
            "the second call ran the interval matcher again"
        );
        assert!(std::ptr::eq(first, second));
    }

    #[test]
    fn the_prediction_assignment_table_is_built_once() {
        let individual = scored_individual();
        reset_interval_walks();

        let first = individual
            .predictions_with_true_category()
            .expect("decorated predictions");
        assert_eq!(interval_walks(), 1);

        let second = individual
            .predictions_with_true_category()
            .expect("decorated predictions");
        assert_eq!(
            interval_walks(),
            1,
            "the second call ran the interval matcher again"
        );
        assert!(std::ptr::eq(first, second));
    }

    #[test]
    fn the_two_assignment_tables_are_cached_apart() {
        let individual = scored_individual();
        reset_interval_walks();

        let _ = individual
            .annotations_with_predicted_category()
            .expect("decorated annotations");
        let _ = individual
            .predictions_with_true_category()
            .expect("decorated predictions");
        assert_eq!(
            interval_walks(),
            2,
            "one side of the assignment served the other from its cache"
        );
    }

    /// The interval matrix tallied straight off the matcher, with no cache and
    /// no decorated assignment table in between.
    fn confusion_from_the_matcher<C>(container: &C, on_annotations: bool) -> ConfusionCounts
    where
        C::Elem: HasPredictions + HasAnnotations,
        C: Container + HasAnnotations + HasPredictions,
    {
        let anno_to_pred = build_anno_to_pred_lookup(
            container.category_config(),
            container.prediction_category_config(),
        );
        let mut counts = ConfusionCounts::new(container.prediction_category_config().dtype().len());
        for_each_element_interval_set(container, |anno, pred| {
            crate::scoring::accumulate_interval_confusion(
                &mut counts,
                anno,
                pred,
                &anno_to_pred,
                on_annotations,
            );
        })
        .expect("discretized");
        counts
    }

    #[test]
    fn a_matrix_read_off_a_cached_table_equals_the_streamed_one() {
        for on_annotations in [true, false] {
            let container = scored_group_with_a_narrower_prediction_config();
            // Build the decorated table first, so the matrix takes the reuse path.
            if on_annotations {
                let _ = container
                    .annotations_with_predicted_category()
                    .expect("decorated annotations");
            } else {
                let _ = container
                    .predictions_with_true_category()
                    .expect("decorated predictions");
            }
            reset_interval_walks();

            let reused =
                confusion_intervals_container(&container, on_annotations, &[]).expect("matrix");
            assert_eq!(
                interval_walks(),
                0,
                "the matrix streamed the elements although the table was built"
            );
            assert_eq!(
                *reused,
                confusion_from_the_matcher(&container, on_annotations),
                "on_annotations = {on_annotations}"
            );
        }
    }

    #[test]
    fn a_repeated_score_does_not_stream_again() {
        let group = scored_group_with_a_narrower_prediction_config();
        reset_interval_walks();

        let first = group.f1_score_annotations(0.0, &[]).expect("scores");
        assert_eq!(interval_walks(), 1);

        let second = group.f1_score_annotations(0.0, &[]).expect("scores");
        let matrix = group.confusion_annotations(&[]).expect("matrix");
        assert_eq!(first, second);
        assert_eq!(matrix.f1(0.0), first);
        assert_eq!(
            interval_walks(),
            1,
            "a second score walked the elements again"
        );
    }

    #[test]
    fn each_resolution_is_cached_apart() {
        let group = scored_group_with_a_narrower_prediction_config();
        reset_interval_walks();

        let _ = group.confusion_timestamps(&[]).expect("timestamp matrix");
        let _ = group.confusion_annotations(&[]).expect("annotation matrix");
        let _ = group.confusion_predictions(&[]).expect("prediction matrix");
        assert_eq!(
            interval_walks(),
            2,
            "one resolution served another from its cache"
        );

        let _ = group
            .f1_score_timestamps(0.0, &[])
            .expect("timestamp scores");
        let _ = group
            .f1_score_annotations(0.0, &[])
            .expect("annotation scores");
        let _ = group
            .f1_score_predictions(0.0, &[])
            .expect("prediction scores");
        assert_eq!(interval_walks(), 2);
    }

    #[test]
    fn a_repeated_timestamp_matrix_is_tallied_once() {
        let group = scored_group_with_a_narrower_prediction_config();
        crate::scoring::reset_timestamp_tallies();

        let first = group.confusion_timestamps(&[]).expect("timestamp matrix");
        assert_eq!(crate::scoring::timestamp_tallies(), 1);

        let second = group.confusion_timestamps(&[]).expect("timestamp matrix");
        let scores = group
            .f1_score_timestamps(0.0, &[])
            .expect("timestamp scores");
        assert_eq!(first, second);
        assert_eq!(scores, first.f1(0.0));
        assert_eq!(
            crate::scoring::timestamp_tallies(),
            1,
            "a second read tallied every sample again"
        );
    }

    #[test]
    fn a_selection_scores_the_rows_it_kept() {
        let parent = scored_group_with_a_narrower_prediction_config();
        let timestamps = parent.confusion_timestamps(&[]).expect("timestamp matrix");
        let annotations = parent
            .confusion_annotations(&[])
            .expect("annotation matrix");
        let predictions = parent
            .confusion_predictions(&[])
            .expect("prediction matrix");
        assert_eq!(timestamps.counts(), &[26, 23, 5, 10]);
        assert_eq!(annotations.counts(), &[7, 3, 1, 2]);
        assert_eq!(predictions.counts(), &[9, 1, 5, 2]);

        let child = parent
            .with_selection(
                &std::collections::BTreeSet::from([crate::Id::I64(1)]),
                crate::split::SelectionMode::Select,
            )
            .expect("selection");

        // A matrix counts the rows one container covers, so a selection must
        // tally the elements it kept. The three below are actor 1 alone, equal
        // to the individual fixture built from the same annotations.
        let timestamps = child.confusion_timestamps(&[]).expect("timestamp matrix");
        let annotations = child.confusion_annotations(&[]).expect("annotation matrix");
        let predictions = child.confusion_predictions(&[]).expect("prediction matrix");
        assert_eq!(timestamps.counts(), &[7, 4, 0, 5]);
        assert_eq!(annotations.counts(), &[3, 1, 0, 1]);
        assert_eq!(predictions.counts(), &[3, 0, 1, 1]);
    }

    #[test]
    fn a_table_built_after_a_matrix_still_runs_the_matcher_once() {
        let group = scored_group_with_a_narrower_prediction_config();
        reset_interval_walks();

        let _ = group.confusion_annotations(&[]).expect("matrix");
        assert_eq!(interval_walks(), 1);

        let _ = group
            .annotations_with_predicted_category()
            .expect("decorated annotations");
        assert_eq!(
            interval_walks(),
            2,
            "the decorated table needs a second walk"
        );

        let _ = group.confusion_annotations(&[]).expect("matrix");
        let _ = group.f1_score_annotations(0.0, &[]).expect("scores");
        assert_eq!(interval_walks(), 2, "a cached matrix was rebuilt");
    }

    #[test]
    fn a_narrowed_prediction_config_maps_the_annotation_side_of_each_matrix() {
        let individual = scored_individual_with_a_narrower_prediction_config();

        // Annotation codes are approach 0, background 1, groom 2; prediction
        // codes are background 0, approach 1. Annotated approach counts in the
        // approach row of the annotation matrix, and annotated groom, which the
        // prediction configuration omits, counts as background.
        let annotations = individual.confusion_annotations(&[]).expect("matrix");
        assert_eq!(annotations.counts(), &[3, 1, 0, 1]);

        // Mirrored: the predicted approach over [12, 13] covers annotated
        // background, the single count below the diagonal. The predicted
        // background over [9, 11] covers the annotated groom, which the
        // prediction configuration omits, so that pair counts on the diagonal.
        let predictions = individual.confusion_predictions(&[]).expect("matrix");
        assert_eq!(predictions.counts(), &[3, 0, 1, 1]);
    }

    #[test]
    fn a_group_matrix_sums_the_elements_it_pairs_row_for_row() {
        let group = scored_group_with_a_narrower_prediction_config();

        // Actor 1 contributes the individual fixture's matrices. Actor 2,
        // annotated approach alone, adds two background pairs and one approach
        // pair. Actor 3, annotated groom alone, adds one background pair and
        // one background interval assigned approach, because its groom maps to
        // background. Actor 4, whose prediction covers a different span, adds
        // one pair to every cell except the approach diagonal.
        let annotations = group.confusion_annotations(&[]).expect("matrix");
        assert_eq!(annotations.counts(), &[7, 3, 1, 2]);

        let predictions = group.confusion_predictions(&[]).expect("matrix");
        assert_eq!(predictions.counts(), &[9, 1, 5, 2]);
    }

    #[test]
    fn an_element_reports_its_own_matrix_after_a_container_read() {
        let group = scored_group_with_a_narrower_prediction_config();
        let whole_annotations = group.confusion_annotations(&[]).expect("annotation matrix");
        let whole_predictions = group.confusion_predictions(&[]).expect("prediction matrix");

        let never_asked = scored_group_with_a_narrower_prediction_config();
        let mut annotations = vec![0; whole_annotations.counts().len()];
        let mut predictions = vec![0; whole_predictions.counts().len()];
        for (element, twin) in group.elements().iter().zip(never_asked.elements()) {
            // A count matrix covers the rows of one container, so a group-level
            // read must leave every element counting its own. The twin element
            // was never read through its container, so it tallies from its own
            // rows.
            let element_annotations = element
                .confusion_annotations(&[])
                .expect("annotation matrix");
            let element_predictions = element
                .confusion_predictions(&[])
                .expect("prediction matrix");
            assert_eq!(
                element_annotations,
                twin.confusion_annotations(&[]).expect("annotation matrix"),
            );
            assert_eq!(
                element_predictions,
                twin.confusion_predictions(&[]).expect("prediction matrix"),
            );
            for (cell, count) in annotations.iter_mut().zip(element_annotations.counts()) {
                *cell += count;
            }
            for (cell, count) in predictions.iter_mut().zip(element_predictions.counts()) {
                *cell += count;
            }
        }

        // The four elements partition the group's rows, so their matrices add
        // up to the one the group reports.
        assert_eq!(annotations, whole_annotations.counts());
        assert_eq!(predictions, whole_predictions.counts());
    }

    /// Four sixteen-sample individuals over two groups, scored against the same
    /// narrowed prediction configuration.
    ///
    /// Group 100 covers actors 1 and 2, group 200 the same two actor ids. In
    /// `elements()` order the four are annotated approach over [2, 6] plus
    /// groom over [9, 11], approach over [2, 6], groom over [0, 3], and
    /// approach over [8, 12]. Their probabilities come from
    /// `narrow_prediction_proba`, whose fourth element predicts another span.
    fn scored_dataset_with_a_narrower_prediction_config()
    -> Dataset<Individual<Annotated, Predicted>, Annotated, Predicted> {
        let mut groups = BTreeMap::new();
        for group in [100, 200] {
            let mut trajectories = BTreeMap::new();
            for actor in [1, 2] {
                trajectories.insert(DiscreteScalar::I64(actor), make_trajectory(0, 15));
            }
            groups.insert(DiscreteScalar::I64(group), trajectories);
        }
        let dataset = Dataset::<Individual>::from_trajectories(
            groups,
            DiscreteDType::I64,
            DiscreteDType::I64,
        )
        .expect("non-empty dataset");
        let config = wide_annotation_config();
        let observations =
            IntervalTable::<Integer>::new(vec![2, 9, 2, 0, 8], vec![6, 11, 6, 3, 12])
                .expect("valid intervals")
                .with_column(
                    "category",
                    categorical_column_from_labels(
                        config.dtype(),
                        &["approach", "groom", "approach", "groom", "approach"],
                    ),
                )
                .expect("category column")
                .with_column("actor", i64_column(vec![1, 1, 2, 1, 2]))
                .expect("actor column")
                .with_column("group", i64_column(vec![100, 100, 100, 200, 200]))
                .expect("group column");
        dataset
            .with_annotations(&observations, config)
            .expect("annotate")
            .with_predictions(
                narrow_prediction_proba(4).into_shared(),
                narrow_prediction_config(),
            )
            .expect("predict")
            .discretize(None)
            .expect("discretize")
    }

    /// One decorated table's rows: the interval bounds, the category each row
    /// describes, and the code the matcher assigned it.
    ///
    /// Leaves the identity columns out, so a container-level table compares
    /// against the table one of its elements builds alone.
    fn decorated_rows(
        table: &Observations,
        assignment_column: &str,
    ) -> (Vec<i64>, Vec<i64>, Vec<u8>, Vec<u8>) {
        (
            table.table().start(),
            table.table().stop(),
            table.category_codes(),
            table
                .codes(assignment_column)
                .expect("the decorated table names its assignment column"),
        )
    }

    /// Require both decorated slots on `container` to be full.
    fn assert_decorated_tables_are_warm<C: HasAnnotations + HasPredictions>(container: &C) {
        assert!(
            container.annotation_assignment_cache().get().is_some(),
            "the decorated annotation table was not inherited"
        );
        assert!(
            container.prediction_assignment_cache().get().is_some(),
            "the decorated prediction table was not inherited"
        );
    }

    /// Require both decorated slots on `container` to be empty.
    fn assert_decorated_tables_are_cold<C: HasAnnotations + HasPredictions>(container: &C) {
        assert!(
            container.annotation_assignment_cache().get().is_none(),
            "the decorated annotation table was built without being asked for"
        );
        assert!(
            container.prediction_assignment_cache().get().is_none(),
            "the decorated prediction table was built without being asked for"
        );
    }

    /// Require both decorated tables on `container` to equal the tables `twin`
    /// builds from the same rows.
    ///
    /// Reading either table on `twin` builds it there, so pass a container that
    /// was never asked for one.
    fn assert_decorated_tables_agree<C>(container: &C, twin: &C)
    where
        C::Elem: HasPredictions + HasAnnotations,
        C: Container + HasAnnotations + HasPredictions,
    {
        for (column, read) in [
            (
                "predicted_category",
                annotations_with_predicted_category_container as fn(&C) -> Result<&Observations>,
            ),
            ("true_category", predictions_with_true_category_container),
        ] {
            assert_eq!(
                decorated_rows(read(container).expect("decorated table"), column),
                decorated_rows(read(twin).expect("decorated table"), column),
                "the inherited {column} table differs from the one these rows build",
            );
        }
    }

    /// Add two matrices cell for cell.
    fn cellwise_sum(left: &ConfusionCounts, right: &ConfusionCounts) -> Vec<usize> {
        left.counts()
            .iter()
            .zip(right.counts())
            .map(|(left, right)| left + right)
            .collect()
    }

    #[test]
    fn a_decorated_table_reaches_every_element() {
        let group = scored_group_with_a_narrower_prediction_config();
        for element in group.elements() {
            assert_decorated_tables_are_cold(element);
        }

        let _ = group
            .annotations_with_predicted_category()
            .expect("decorated annotations");
        let _ = group
            .predictions_with_true_category()
            .expect("decorated predictions");

        let never_asked = scored_group_with_a_narrower_prediction_config();
        for (element, twin) in group.elements().iter().zip(never_asked.elements()) {
            assert_decorated_tables_are_warm(*element);
            assert_decorated_tables_agree(*element, twin);
        }
    }

    #[test]
    fn a_decorated_table_reaches_every_group_and_element() {
        let dataset = scored_dataset_with_a_narrower_prediction_config();
        let _ = dataset
            .annotations_with_predicted_category()
            .expect("decorated annotations");
        let _ = dataset
            .predictions_with_true_category()
            .expect("decorated predictions");

        let never_asked = scored_dataset_with_a_narrower_prediction_config();
        for ((_, group), (_, twin_group)) in dataset.iter().zip(never_asked.iter()) {
            // Elements first, so the twin element builds its own table instead
            // of receiving one from the twin group.
            for ((_, element), (_, twin)) in group.iter().zip(twin_group.iter()) {
                assert_decorated_tables_are_warm(element);
                assert_decorated_tables_agree(element, twin);
            }
            assert_decorated_tables_are_warm(group);
            assert_decorated_tables_agree(group, twin_group);
        }
    }

    /// The two actors every group selection below keeps.
    fn kept_actors() -> std::collections::BTreeSet<crate::Id> {
        std::collections::BTreeSet::from([crate::Id::I64(1), crate::Id::I64(3)])
    }

    #[test]
    fn a_group_selection_inherits_the_decorated_tables() {
        let parent = scored_group_with_a_narrower_prediction_config();
        let _ = parent
            .annotations_with_predicted_category()
            .expect("decorated annotations");
        let _ = parent
            .predictions_with_true_category()
            .expect("decorated predictions");
        let never_asked = scored_group_with_a_narrower_prediction_config();

        let child = parent
            .with_selection(&kept_actors(), crate::split::SelectionMode::Select)
            .expect("selection");
        let twin = never_asked
            .with_selection(&kept_actors(), crate::split::SelectionMode::Select)
            .expect("selection");

        // Elements first, so the twin element builds its own table instead of
        // receiving one from the twin group.
        for (element, twin_element) in child.elements().iter().zip(twin.elements()) {
            assert_decorated_tables_are_warm(*element);
            assert_decorated_tables_agree(*element, twin_element);
        }
        assert_decorated_tables_are_warm(&child);
        assert_decorated_tables_agree(&child, &twin);
    }

    #[test]
    fn a_group_selection_inherits_no_decorated_table_its_parent_never_built() {
        let parent = scored_group_with_a_narrower_prediction_config();
        // The plain tables are warm and the decorated ones are not, so a
        // selection that sources the decorated slots from the wrong cache
        // fills them here.
        let _ = parent.annotations();
        let _ = parent.predictions().expect("predictions");

        let child = parent
            .with_selection(&kept_actors(), crate::split::SelectionMode::Select)
            .expect("selection");

        assert!(child.annotation_cache().get().is_some());
        assert!(child.prediction_cache().get().is_some());
        assert_decorated_tables_are_cold(&parent);
        assert_decorated_tables_are_cold(&child);
        for element in child.elements() {
            assert_decorated_tables_are_cold(element);
        }
    }

    #[test]
    fn a_fold_inherits_the_decorated_tables() {
        let parent = scored_dataset_with_a_narrower_prediction_config();
        let _ = parent
            .annotations_with_predicted_category()
            .expect("decorated annotations");
        let _ = parent
            .predictions_with_true_category()
            .expect("decorated predictions");

        let never_asked = scored_dataset_with_a_narrower_prediction_config();
        let folds = parent
            .k_fold(2, None, &mut StdRng::seed_from_u64(7))
            .expect("folds");
        let twin_folds = never_asked
            .k_fold(2, None, &mut StdRng::seed_from_u64(7))
            .expect("folds");
        assert_eq!(folds.len(), 2);

        for ((train, test), (twin_train, twin_test)) in folds.iter().zip(&twin_folds) {
            for (fold, twin_fold) in [(train, twin_train), (test, twin_test)] {
                assert_decorated_tables_are_warm(fold);
                for ((_, group), (_, twin_group)) in fold.iter().zip(twin_fold.iter()) {
                    for ((_, element), (_, twin)) in group.iter().zip(twin_group.iter()) {
                        assert_decorated_tables_are_warm(element);
                        assert_decorated_tables_agree(element, twin);
                    }
                    assert_decorated_tables_are_warm(group);
                    assert_decorated_tables_agree(group, twin_group);
                }
                assert_decorated_tables_agree(fold, twin_fold);
            }
        }
    }

    #[test]
    fn a_fold_does_not_run_the_interval_matcher() {
        let parent = scored_dataset_with_a_narrower_prediction_config();
        let _ = parent
            .annotations_with_predicted_category()
            .expect("decorated annotations");
        let _ = parent
            .predictions_with_true_category()
            .expect("decorated predictions");
        reset_interval_walks();

        let folds = parent
            .k_fold(2, None, &mut StdRng::seed_from_u64(7))
            .expect("folds");
        for (train, test) in &folds {
            for fold in [train, test] {
                let _ = fold
                    .annotations_with_predicted_category()
                    .expect("decorated annotations");
                let _ = fold
                    .predictions_with_true_category()
                    .expect("decorated predictions");
                let _ = fold.confusion_annotations(&[]).expect("annotation matrix");
                let _ = fold.confusion_predictions(&[]).expect("prediction matrix");
            }
        }
        assert_eq!(
            interval_walks(),
            0,
            "a fold matched intervals its parent had already matched"
        );
    }

    #[test]
    fn a_fold_inherits_no_decorated_table_its_parent_never_built() {
        let parent = scored_dataset_with_a_narrower_prediction_config();
        // The plain tables are warm and the decorated ones are not, so a fold
        // that sources the decorated slots from the wrong cache fills them
        // here.
        let _ = parent.annotations();
        let _ = parent.predictions().expect("predictions");

        let folds = parent
            .k_fold(2, None, &mut StdRng::seed_from_u64(7))
            .expect("folds");

        assert_decorated_tables_are_cold(&parent);
        for (train, test) in &folds {
            for fold in [train, test] {
                assert!(fold.annotation_cache().get().is_some());
                assert!(fold.prediction_cache().get().is_some());
                assert_decorated_tables_are_cold(fold);
                for (_, group) in fold.iter() {
                    assert_decorated_tables_are_cold(group);
                    for (_, element) in group.iter() {
                        assert_decorated_tables_are_cold(element);
                    }
                }
            }
        }
    }

    #[test]
    fn a_fold_counts_the_intervals_it_kept() {
        let parent = scored_dataset_with_a_narrower_prediction_config();
        let _ = parent
            .annotations_with_predicted_category()
            .expect("decorated annotations");
        let _ = parent
            .predictions_with_true_category()
            .expect("decorated predictions");
        let whole_annotations = parent
            .confusion_annotations(&[])
            .expect("annotation matrix");
        let whole_predictions = parent
            .confusion_predictions(&[])
            .expect("prediction matrix");

        let never_asked = scored_dataset_with_a_narrower_prediction_config();
        let folds = parent
            .k_fold(2, None, &mut StdRng::seed_from_u64(7))
            .expect("folds");
        let twin_folds = never_asked
            .k_fold(2, None, &mut StdRng::seed_from_u64(7))
            .expect("folds");

        for ((train, test), (twin_train, twin_test)) in folds.iter().zip(&twin_folds) {
            for (fold, twin_fold) in [(train, twin_train), (test, twin_test)] {
                // The twin fold never built a decorated table, so its
                // matrices stream the elements through the matcher.
                assert_eq!(
                    fold.confusion_annotations(&[]).expect("annotation matrix"),
                    twin_fold
                        .confusion_annotations(&[])
                        .expect("annotation matrix"),
                );
                assert_eq!(
                    fold.confusion_predictions(&[]).expect("prediction matrix"),
                    twin_fold
                        .confusion_predictions(&[])
                        .expect("prediction matrix"),
                );
            }
            // The two halves partition the four actors, so their matrices add
            // up to the one the whole dataset reports.
            assert_eq!(
                cellwise_sum(
                    &train.confusion_annotations(&[]).expect("annotation matrix"),
                    &test.confusion_annotations(&[]).expect("annotation matrix"),
                ),
                whole_annotations.counts(),
            );
            assert_eq!(
                cellwise_sum(
                    &train.confusion_predictions(&[]).expect("prediction matrix"),
                    &test.confusion_predictions(&[]).expect("prediction matrix"),
                ),
                whole_predictions.counts(),
            );
        }
    }
}
