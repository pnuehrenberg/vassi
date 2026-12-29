use std::collections::BTreeMap;
use std::sync::Arc;

use crate::annotation::annotate::metadata_with_dense_categories;
use crate::annotation::{AnnotationState, Gaps, LabelEncoding};
use crate::dataset::Dataset;
use crate::element::{Container, Dyad, HasMetadataExt};
use crate::error::{Error, Result};
use crate::group::Group;
use crate::prediction::postprocessing::{rebuild_predicted, upsert_column};
use crate::sample_timestamps::SampleTimestamps;
use crate::segments::{RowSegments, aggregate_segment_probabilities};
use columnar_store::{
    CategoricalDtype, CollectionView, ColumnBuffer, ColumnKey, ColumnShape, ColumnSlice,
    ColumnWriter, DType, DataStore, DiscreteScalar, F64, I64, TypedKey,
};
use ndarray::IxDyn;
use tabular_intervals::{Integer, IntervalTable};

use super::{HasPredictions, Predicted, PredictionPriority, PriorityLevel, materialize_priority};

fn strip_internal_columns(table: IntervalTable<Integer>) -> Result<IntervalTable<Integer>> {
    let internal = ["_priority", "bout_id"];
    let keep: Vec<&str> = table
        .view()
        .schema()
        .keys
        .iter()
        .map(|k| k.as_str())
        .filter(|k| !internal.contains(k))
        .collect();
    if keep.len() == table.view().schema().keys.len() {
        Ok(table)
    } else {
        Ok(table.select_metadata_columns(&keep)?)
    }
}

/// One bout's identity: the channel it belongs to, and the `bout_id`
/// `aggregate` gave it within that channel.
type BoutKey = (Vec<DiscreteScalar>, i64);

/// The spans a bout still owns after the arbitration, ascending.
type OwnedSpans = Vec<(i64, i64)>;

/// The predictions that a resolution starts from.
pub(crate) struct PredictionStream<'a, 'p> {
    pub predictions: crate::observations::Observations,
    pub segments: RowSegments,
    pub y_proba: &'a ColumnSlice<'p, F64>,
    pub background_code: u8,
}

/// Add the mean and the maximum probability of each bout, over the samples of its
/// intervals. The gaps within a bout do not count.
fn with_bout_probabilities(
    bouts: IntervalTable<Integer>,
    tagged: &IntervalTable<Integer>,
    segments: &RowSegments,
    row_to_bout: &[usize],
) -> Result<IntervalTable<Integer>> {
    let interval_means = tagged.column_values(&TypedKey::<F64>::new("mean_probability"))?;
    let interval_maxes = tagged.column_values(&TypedKey::<F64>::new("max_probability"))?;
    debug_assert!(
        {
            let starts = tagged.start();
            let stops = tagged.stop();
            (0..row_to_bout.len()).all(|row| {
                segments
                    .row(row)
                    .iter()
                    .map(|s| s.num_samples)
                    .sum::<usize>()
                    == (stops[row] - starts[row] + 1) as usize
            })
        },
        "an interval covers one sample per timestamp"
    );
    let n = bouts.len();
    let mut sums = vec![0.0f64; n];
    let mut covered = vec![0usize; n];
    let mut maxes = vec![f64::NEG_INFINITY; n];
    for (row, &bout) in row_to_bout.iter().enumerate() {
        let samples: usize = segments.row(row).iter().map(|s| s.num_samples).sum();
        sums[bout] += interval_means[row] * samples as f64;
        covered[bout] += samples;
        maxes[bout] = maxes[bout].max(interval_maxes[row]);
    }
    debug_assert!(
        covered.iter().all(|&samples| samples > 0),
        "every bout was built from at least one interval"
    );
    let means: Vec<f64> = sums
        .iter()
        .zip(&covered)
        .map(|(sum, &samples)| sum / samples as f64)
        .collect();
    Ok(bouts
        .with_column(
            "mean_probability",
            ColumnBuffer::from_vec(means).into_column(IxDyn(&[n]))?,
        )?
        .with_column(
            "max_probability",
            ColumnBuffer::from_vec(maxes).into_column(IxDyn(&[n]))?,
        )?)
}

fn channel_key_rows(view: &CollectionView, keys: &[ColumnKey]) -> Result<Vec<Vec<DiscreteScalar>>> {
    let n = view.len();
    let mut rows: Vec<Vec<DiscreteScalar>> = vec![Vec::with_capacity(keys.len()); n];
    for key in keys {
        match view.schema().dtype_for(key)? {
            DType::I64 => {
                let col = view.column(&TypedKey::<I64>::new(key.as_str()))?;
                for (i, row) in rows.iter_mut().enumerate() {
                    row.push(DiscreteScalar::I64(*col.get(i).expect("in bounds")));
                }
            }
            DType::Categorical(_) => {
                let col = view.column(&TypedKey::<CategoricalDtype>::new(key.as_str()))?;
                for (i, row) in rows.iter_mut().enumerate() {
                    row.push(DiscreteScalar::Categorical(col.code(i).expect("in bounds")));
                }
            }
            float @ DType::F64 => {
                return Err(Error::ColumnTypeMismatch {
                    column: key.as_str().to_string(),
                    expected: "int64 or categorical",
                    got: float.name(),
                });
            }
        }
    }
    Ok(rows)
}

/// The foreground intervals that are left when the overlaps of every actor are
/// resolved. A channel is one dyad.
fn resolve_overlapping_container<C>(
    container: &C,
    priority: &PredictionPriority,
    max_bout_gap: Option<i64>,
    drop_partial: bool,
) -> Result<crate::observations::Observations>
where
    C: Container + HasPredictions,
{
    let predictions = container.predictions()?.clone();
    let background_code = container
        .prediction_category_config()
        .background_code()
        .expect("CategoryConfig::new guarantees background");

    let y_pred = container
        .y_pred()
        .ok_or(crate::error::Error::NotDiscretized)?;
    let y_proba = container.y_proba();
    let segments =
        crate::segments::segments_from_predictions(&y_pred, &SampleTimestamps::of(container));

    let channel_keys = container.identity_keys();
    let actor_keys: Vec<ColumnKey> = channel_keys
        .iter()
        .filter(|k| k.as_str() != "recipient")
        .cloned()
        .collect();
    debug_assert!(
        actor_keys.len() < channel_keys.len(),
        "the actor keys drop the recipient from the channel keys"
    );

    resolve_predictions(
        PredictionStream {
            predictions,
            segments,
            y_proba: &y_proba,
            background_code,
        },
        priority,
        max_bout_gap,
        drop_partial,
        &channel_keys,
        &actor_keys,
    )
}

pub(crate) fn resolve_predictions(
    stream: PredictionStream<'_, '_>,
    priority: &PredictionPriority,
    max_bout_gap: Option<i64>,
    drop_partial: bool,
    channel_keys: &[ColumnKey],
    actor_keys: &[ColumnKey],
) -> Result<crate::observations::Observations> {
    use tabular_intervals::PriorityOrder;

    let PredictionStream {
        predictions,
        segments,
        y_proba,
        background_code,
    } = stream;

    if segments.num_rows() != predictions.len() {
        return Err(Error::LengthMismatch {
            expected: predictions.len(),
            got: segments.num_rows(),
        });
    }
    debug_assert!(
        {
            let table = predictions.table();
            let starts = table.start();
            let stops = table.stop();
            (0..table.len()).all(|i| {
                let segment = &segments.row(i)[0];
                segment.start == starts[i] && segment.stop == stops[i]
            })
        },
        "each row's segment spans exactly that row"
    );
    debug_assert!(
        actor_keys.len() < channel_keys.len(),
        "the actor keys drop the recipient from the channel keys"
    );

    if let Some(value) = max_bout_gap.filter(|&gap| gap < 0) {
        return Err(Error::NegativeArgument {
            argument: "max_bout_gap".to_string(),
            value: value.to_string(),
        });
    }

    let mask: Vec<bool> = predictions
        .category_codes()
        .iter()
        .map(|&c| c != background_code)
        .collect();
    let foreground = predictions.into_table().select_mask(&mask)?;
    let foreground_segments = segments.select_rows(&mask);

    let (table, table_segments) = match max_bout_gap {
        Some(max_gap) if !foreground.is_empty() => {
            let (bouts, tagged) = foreground.aggregate(max_gap, channel_keys, None)?;
            #[cfg(debug_assertions)]
            {
                assert!(
                    bouts_are_disjoint_per_channel(&bouts, channel_keys)?,
                    "a channel's bouts never overlap and cannot compete"
                );
            }

            let bout_id = TypedKey::<I64>::new("bout_id");
            let bout_keys = channel_key_rows(bouts.view(), channel_keys)?;
            let bout_ids = bouts.column_values(&bout_id)?;
            let mut bout_of: BTreeMap<BoutKey, usize> = BTreeMap::new();
            for b in 0..bouts.len() {
                bout_of.insert((bout_keys[b].clone(), bout_ids[b]), b);
            }

            let tagged_keys = channel_key_rows(tagged.view(), channel_keys)?;
            let tagged_ids = tagged.column_values(&bout_id)?;
            let row_to_bout: Vec<usize> = (0..tagged.len())
                .map(|i| {
                    *bout_of
                        .get(&(tagged_keys[i].clone(), tagged_ids[i]))
                        .expect("every foreground row belongs to an emitted bout")
                })
                .collect();
            let bout_segments = foreground_segments.regroup(&row_to_bout, bouts.len());
            let bouts =
                with_bout_probabilities(bouts, &tagged, &foreground_segments, &row_to_bout)?;

            // Resolve the bouts of each actor against each other.
            let (bouts, priority_key) = materialize_priority(
                bouts,
                priority,
                y_proba,
                &bout_segments,
                PriorityLevel::Bout,
            )?;
            let survivors =
                bouts.resolve(&priority_key, PriorityOrder::Higher, actor_keys, false)?;

            let survivor_keys = channel_key_rows(survivors.view(), channel_keys)?;
            let survivor_ids = survivors.column_values(&bout_id)?;
            let survivor_starts = survivors.start();
            let survivor_stops = survivors.stop();
            let mut spans: BTreeMap<BoutKey, OwnedSpans> = BTreeMap::new();
            for r in 0..survivors.len() {
                spans
                    .entry((survivor_keys[r].clone(), survivor_ids[r]))
                    .or_default()
                    .push((survivor_starts[r], survivor_stops[r]));
            }
            for owned in spans.values_mut() {
                owned.sort_unstable();
            }

            // Cut each interval to what its bout keeps.
            let tagged_starts = tagged.start();
            let tagged_stops = tagged.stop();
            let no_spans: OwnedSpans = Vec::new();
            let mut pieces: Vec<(usize, i64, i64)> = Vec::new();
            for i in 0..tagged.len() {
                let owned = spans
                    .get(&(tagged_keys[i].clone(), tagged_ids[i]))
                    .unwrap_or(&no_spans);
                let (start, stop) = (tagged_starts[i], tagged_stops[i]);
                if drop_partial {
                    if owned.iter().any(|&(a, b)| a <= start && stop <= b) {
                        pieces.push((i, start, stop));
                    }
                } else {
                    for &(a, b) in owned {
                        let (low, high) = (start.max(a), stop.min(b));
                        if low <= high {
                            pieces.push((i, low, high));
                        }
                    }
                }
            }

            let source_rows: Vec<usize> = pieces.iter().map(|&(i, _, _)| i).collect();
            let new_starts: Vec<i64> = pieces.iter().map(|&(_, s, _)| s).collect();
            let new_stops: Vec<i64> = pieces.iter().map(|&(_, _, e)| e).collect();
            let m = pieces.len();

            // The columns of `tagged` describe the uncut intervals.
            let clipped_segments = foreground_segments.clipped(&pieces);
            let (means, maxes) = aggregate_segment_probabilities(y_proba, &clipped_segments)?;

            let gathered = tagged.select_indices(&source_rows)?;
            let mut store: Arc<DataStore> = gathered.view().to_store()?;
            for (key, values, dtype) in [
                (
                    "start",
                    ColumnBuffer::from_vec(new_starts).into_column(IxDyn(&[m]))?,
                    DType::I64,
                ),
                (
                    "stop",
                    ColumnBuffer::from_vec(new_stops).into_column(IxDyn(&[m]))?,
                    DType::I64,
                ),
                (
                    "mean_probability",
                    ColumnBuffer::from_vec(means).into_column(IxDyn(&[m]))?,
                    DType::F64,
                ),
                (
                    "max_probability",
                    ColumnBuffer::from_vec(maxes).into_column(IxDyn(&[m]))?,
                    DType::F64,
                ),
            ] {
                store = Arc::new(upsert_column(
                    &store,
                    key,
                    values,
                    dtype,
                    ColumnShape::Scalar,
                )?);
            }
            let clipped = IntervalTable::<Integer>::from_view(CollectionView::new(store))?;

            (clipped, clipped_segments)
        }
        _ => (foreground, foreground_segments),
    };

    // Resolve the intervals of each actor against each other.
    let (table, priority_key) = materialize_priority(
        table,
        priority,
        y_proba,
        &table_segments,
        PriorityLevel::Interval,
    )?;
    let resolved = table.resolve(
        &priority_key,
        PriorityOrder::Higher,
        actor_keys,
        drop_partial,
    )?;
    let resolved = strip_internal_columns(resolved)?;

    Ok(crate::observations::Observations::from_table_unchecked(
        resolved,
    ))
}

/// Whether no two bouts of one channel share a timestamp.
#[cfg(debug_assertions)]
fn bouts_are_disjoint_per_channel(
    bouts: &IntervalTable<Integer>,
    channel_keys: &[ColumnKey],
) -> Result<bool> {
    let keys = channel_key_rows(bouts.view(), channel_keys)?;
    let starts = bouts.start();
    let stops = bouts.stop();
    let mut by_channel: BTreeMap<Vec<DiscreteScalar>, OwnedSpans> = BTreeMap::new();
    for i in 0..bouts.len() {
        by_channel
            .entry(keys[i].clone())
            .or_default()
            .push((starts[i], stops[i]));
    }
    Ok(by_channel.values_mut().all(|spans| {
        spans.sort_unstable();
        spans.windows(2).all(|w| w[0].1 < w[1].0)
    }))
}

/// The metadata of `container` with predicted labels that do not overlap.
fn resolve_container<C>(
    container: &C,
    priority: &PredictionPriority,
    max_bout_gap: Option<i64>,
    drop_partial: bool,
) -> Result<CollectionView>
where
    C: Container + HasPredictions + HasMetadataExt,
{
    let resolved_obs =
        resolve_overlapping_container(container, priority, max_bout_gap, drop_partial)?;

    let identity_keys = container.identity_keys();
    let mut keep_cols: Vec<&str> = vec!["category"];
    for key in &identity_keys {
        keep_cols.push(key.as_str());
    }
    let resolved_table = resolved_obs
        .into_table()
        .select_metadata_columns(&keep_cols)?;

    metadata_with_dense_categories(
        container,
        &resolved_table,
        &LabelEncoding::new(container.prediction_category_config(), Gaps::Background)?,
        "y_pred",
    )
}

/// Implement `resolve_overlapping_predictions` on one container of dyads.
macro_rules! impl_resolve_overlapping_predictions {
    ($ty:ty) => {
        impl<A: AnnotationState> $ty {
            /// Reduce the overlapping predictions of each actor to one stream.
            pub fn resolve_overlapping_predictions(
                &self,
                priority: PredictionPriority,
                max_bout_gap: Option<i64>,
                drop_partial: bool,
            ) -> Result<Self> {
                rebuild_predicted(
                    self,
                    resolve_container(self, &priority, max_bout_gap, drop_partial)?,
                )
            }
        }
    };
}
impl_resolve_overlapping_predictions!(Group<Dyad<A, Predicted>, A, Predicted>);
impl_resolve_overlapping_predictions!(Dataset<Dyad<A, Predicted>, A, Predicted>);

#[cfg(test)]
mod tests {
    use super::*;
    use columnar_store::{ColumnBuffer, ColumnWriter};
    use ndarray::IxDyn;
    use std::sync::Arc;

    fn make_table_with_columns(cols: &[&str]) -> IntervalTable<Integer> {
        let mut table = IntervalTable::<Integer>::new(vec![0, 5], vec![4, 9]).unwrap();
        for &name in cols {
            let col = ColumnBuffer::from_vec(vec![1.0f64, 2.0])
                .into_column(IxDyn(&[2]))
                .unwrap();
            table = table.with_column(name, col).unwrap();
        }
        table
    }

    #[test]
    fn strip_internal_columns_removes_priority_and_bout_id() {
        let table = make_table_with_columns(&["category", "_priority", "bout_id"]);
        let stripped = strip_internal_columns(table).unwrap();
        let keys: Vec<_> = stripped
            .view()
            .schema()
            .keys
            .iter()
            .map(|k| k.to_string())
            .collect();
        assert!(keys.contains(&"category".to_string()));
        assert!(!keys.contains(&"_priority".to_string()));
        assert!(!keys.contains(&"bout_id".to_string()));
    }

    #[test]
    fn strip_internal_columns_noop_when_absent() {
        let table = make_table_with_columns(&["category", "mean_probability"]);
        let original_len = table.view().schema().keys.len();
        let stripped = strip_internal_columns(table).unwrap();
        let keys: Vec<_> = stripped
            .view()
            .schema()
            .keys
            .iter()
            .map(|k| k.to_string())
            .collect();
        assert_eq!(keys.len(), original_len);
        assert!(keys.contains(&"category".to_string()));
        assert!(keys.contains(&"mean_probability".to_string()));
    }

    #[test]
    fn strip_internal_columns_only_priority() {
        let table = make_table_with_columns(&["category", "_priority"]);
        let stripped = strip_internal_columns(table).unwrap();
        let keys: Vec<_> = stripped
            .view()
            .schema()
            .keys
            .iter()
            .map(|k| k.to_string())
            .collect();
        assert!(!keys.contains(&"_priority".to_string()));
    }

    #[test]
    fn strip_internal_columns_only_bout_id() {
        let table = make_table_with_columns(&["category", "bout_id"]);
        let stripped = strip_internal_columns(table).unwrap();
        let keys: Vec<_> = stripped
            .view()
            .schema()
            .keys
            .iter()
            .map(|k| k.to_string())
            .collect();
        assert!(!keys.contains(&"bout_id".to_string()));
    }

    use crate::category_config::CategoryConfig;
    use crate::prediction::PriorityInput;
    use crate::segments::Segment;
    use columnar_store::{DataStore, Schema};
    use std::cell::RefCell;
    use std::rc::Rc;

    /// One predicted interval in a fixture: its span, category, channel and the
    /// probability the model assigned to that category over its covered
    /// timestamps.
    ///
    /// A single probability applies to every covered timestamp; otherwise the
    /// slice gives one probability per timestamp, in span order.
    struct FixtureRow {
        start: i64,
        stop: i64,
        category: &'static str,
        actor: i64,
        recipient: i64,
        probabilities: &'static [f64],
    }

    impl FixtureRow {
        /// The probability at each covered timestamp, broadcasting a
        /// single-element slice across the span.
        fn per_timestamp(&self) -> Vec<f64> {
            let num_samples = (self.stop - self.start + 1) as usize;
            match self.probabilities {
                [single] => vec![*single; num_samples],
                many => {
                    assert_eq!(
                        many.len(),
                        num_samples,
                        "a per-timestamp probability slice covers the whole span"
                    );
                    many.to_vec()
                }
            }
        }
    }

    /// Categories used by every geometry fixture: code 0 "approach",
    /// code 1 "background", code 2 "chase".
    fn fixture_config() -> Arc<CategoryConfig> {
        Arc::new(
            CategoryConfig::new(
                vec!["approach".into(), "background".into(), "chase".into()],
                "background",
            )
            .unwrap(),
        )
    }

    /// Build a prediction table, its one-segment-per-row map, and a backing
    /// probability matrix in which each row occupies its own consecutive block
    /// of samples.
    ///
    /// The table carries the `mean_probability` and `max_probability` columns
    /// a real prediction table carries, filled through the same aggregation
    /// `build_prediction_table` uses.
    ///
    fn fixture(
        rows: &[FixtureRow],
    ) -> (
        crate::observations::Observations,
        RowSegments,
        CollectionView,
    ) {
        let config = fixture_config();
        let dtype = Arc::clone(config.dtype());
        let n_categories = dtype.len();

        let mut starts = Vec::new();
        let mut stops = Vec::new();
        let mut codes = Vec::new();
        let mut actors = Vec::new();
        let mut recipients = Vec::new();
        let mut segments = Vec::new();
        let mut proba: Vec<f64> = Vec::new();
        let mut sample_start = 0usize;

        for row in rows {
            let code = dtype.encode(row.category).unwrap();
            let num_samples = (row.stop - row.start + 1) as usize;
            starts.push(row.start);
            stops.push(row.stop);
            codes.push(code);
            actors.push(row.actor);
            recipients.push(row.recipient);
            segments.push(vec![Segment {
                start: row.start,
                stop: row.stop,
                sample_start,
                num_samples,
                category_code: code,
            }]);
            for probability in row.per_timestamp() {
                let filler = (1.0 - probability) / (n_categories - 1) as f64;
                for j in 0..n_categories {
                    proba.push(if j == code as usize {
                        probability
                    } else {
                        filler
                    });
                }
            }
            sample_start += num_samples;
        }

        let n = rows.len();
        let table = IntervalTable::<Integer>::new(starts, stops)
            .unwrap()
            .with_column(
                "category",
                ColumnBuffer::from_vec(codes)
                    .into_categorical_column(IxDyn(&[n]), dtype)
                    .unwrap(),
            )
            .unwrap()
            .with_column(
                "actor",
                ColumnBuffer::from_vec(actors)
                    .into_column(IxDyn(&[n]))
                    .unwrap(),
            )
            .unwrap()
            .with_column(
                "recipient",
                ColumnBuffer::from_vec(recipients)
                    .into_column(IxDyn(&[n]))
                    .unwrap(),
            )
            .unwrap();

        let schema = Arc::new(
            Schema::new()
                .column(
                    "y_proba",
                    DType::F64,
                    ColumnShape::Fixed(vec![n_categories]),
                )
                .unwrap(),
        );
        let total = sample_start;
        let store = Arc::new(
            DataStore::new(schema)
                .with_column(
                    "y_proba",
                    ColumnBuffer::from_vec(proba)
                        .into_column(IxDyn(&[total, n_categories]))
                        .unwrap(),
                )
                .unwrap(),
        );
        let view = CollectionView::new(store);

        let segments = RowSegments::from_rows(segments);
        let (means, maxes) = {
            let y_proba = view.column(&TypedKey::<F64>::new("y_proba")).unwrap();
            crate::segments::aggregate_segment_probabilities(&y_proba, &segments).unwrap()
        };
        let table = table
            .with_column(
                "mean_probability",
                ColumnBuffer::from_vec(means)
                    .into_column(IxDyn(&[n]))
                    .unwrap(),
            )
            .unwrap()
            .with_column(
                "max_probability",
                ColumnBuffer::from_vec(maxes)
                    .into_column(IxDyn(&[n]))
                    .unwrap(),
            )
            .unwrap();

        (
            crate::observations::Observations::from_table_unchecked(table),
            segments,
            view,
        )
    }

    fn channel_keys() -> Vec<ColumnKey> {
        vec![ColumnKey::new("actor"), ColumnKey::new("recipient")]
    }

    fn actor_keys() -> Vec<ColumnKey> {
        vec![ColumnKey::new("actor")]
    }

    /// One surviving row of a resolved fixture: its span, its channel, and the
    /// probability aggregates the resolution left stored on it.
    #[derive(Clone, Debug, PartialEq)]
    struct ResolvedRow {
        start: i64,
        stop: i64,
        actor: i64,
        recipient: i64,
        mean_probability: f64,
        max_probability: f64,
    }

    /// Resolve one prepared stream and return its surviving rows, ascending by
    /// span and channel.
    fn resolve_stream(
        predictions: crate::observations::Observations,
        segments: RowSegments,
        y_proba: &ColumnSlice<'_, F64>,
        priority: &PredictionPriority,
        max_bout_gap: Option<i64>,
        drop_partial: bool,
    ) -> Vec<ResolvedRow> {
        let resolved = resolve_predictions(
            PredictionStream {
                predictions,
                segments,
                y_proba,
                background_code: fixture_config().background_code().unwrap(),
            },
            priority,
            max_bout_gap,
            drop_partial,
            &channel_keys(),
            &actor_keys(),
        )
        .unwrap();
        let table = resolved.into_table();
        let starts = table.start();
        let stops = table.stop();
        let column = |name: &str| table.column_values(&TypedKey::<F64>::new(name)).unwrap();
        let actors = table.column_values(&TypedKey::<I64>::new("actor")).unwrap();
        let recipients = table
            .column_values(&TypedKey::<I64>::new("recipient"))
            .unwrap();
        let means = column("mean_probability");
        let maxes = column("max_probability");
        let mut out: Vec<ResolvedRow> = (0..starts.len())
            .map(|i| ResolvedRow {
                start: starts[i],
                stop: stops[i],
                actor: actors[i],
                recipient: recipients[i],
                mean_probability: means[i],
                max_probability: maxes[i],
            })
            .collect();
        out.sort_by_key(|row| (row.start, row.stop, row.actor, row.recipient));
        out
    }

    /// Resolve a fixture and return its surviving rows.
    fn resolve_fixture_rows(
        rows: &[FixtureRow],
        priority: &PredictionPriority,
        max_bout_gap: Option<i64>,
        drop_partial: bool,
    ) -> Vec<ResolvedRow> {
        let (predictions, segments, view) = fixture(rows);
        let y_proba = view.column(&TypedKey::<F64>::new("y_proba")).unwrap();
        resolve_stream(
            predictions,
            segments,
            &y_proba,
            priority,
            max_bout_gap,
            drop_partial,
        )
    }

    /// The `(start, stop, recipient)` of each of a resolution's rows.
    fn spans(rows: &[ResolvedRow]) -> Vec<(i64, i64, i64)> {
        rows.iter()
            .map(|row| (row.start, row.stop, row.recipient))
            .collect()
    }

    /// Resolve a fixture and return `(start, stop, recipient)` per surviving row.
    fn resolve_fixture(
        rows: &[FixtureRow],
        priority: &PredictionPriority,
        max_bout_gap: Option<i64>,
        drop_partial: bool,
    ) -> Vec<(i64, i64, i64)> {
        spans(&resolve_fixture_rows(
            rows,
            priority,
            max_bout_gap,
            drop_partial,
        ))
    }

    /// Resolve a fixture and return one actor's `(start, stop, recipient)` rows.
    fn resolve_actor(
        rows: &[FixtureRow],
        actor: i64,
        max_bout_gap: Option<i64>,
    ) -> Vec<(i64, i64, i64)> {
        let resolved: Vec<ResolvedRow> = resolve_fixture_rows(
            rows,
            &PredictionPriority::MeanProbability,
            max_bout_gap,
            false,
        )
        .into_iter()
        .filter(|row| row.actor == actor)
        .collect();
        spans(&resolved)
    }

    // A bout wholly inside a winner is eliminated, and every interval of
    // it disappears.
    #[test]
    fn contained_bout_is_eliminated_whole() {
        let rows = [
            FixtureRow {
                start: 0,
                stop: 100,
                category: "approach",
                actor: 1,
                recipient: 2,
                probabilities: &[0.9],
            },
            FixtureRow {
                start: 50,
                stop: 60,
                category: "chase",
                actor: 1,
                recipient: 3,
                probabilities: &[0.5],
            },
        ];
        let resolved = resolve_fixture(&rows, &PredictionPriority::MeanProbability, Some(0), false);
        assert_eq!(resolved, vec![(0, 100, 2)]);
    }

    // A loser sitting in a stretch the winner's bout only spans because the
    // gap was tolerated. This is the one geometry the bout phase adds:
    // the intruder overlaps neither of the two intervals that were merged, so
    // interval-against-interval arbitration leaves it alone at either setting.
    #[test]
    fn a_loser_inside_a_tolerated_gap_is_eliminated() {
        let rows = [
            FixtureRow {
                start: 0,
                stop: 20,
                category: "approach",
                actor: 1,
                recipient: 2,
                probabilities: &[0.9],
            },
            FixtureRow {
                start: 40,
                stop: 60,
                category: "approach",
                actor: 1,
                recipient: 2,
                probabilities: &[0.9],
            },
            FixtureRow {
                start: 25,
                stop: 35,
                category: "chase",
                actor: 1,
                recipient: 3,
                probabilities: &[0.5],
            },
        ];
        // The gap between the two recipient-2 rows is 40 - 20 - 1 = 19.
        assert_eq!(
            resolve_fixture(&rows, &PredictionPriority::MeanProbability, Some(19), false),
            vec![(0, 20, 2), (40, 60, 2)],
            "a gap of 19 merges the two rows into the bout [0, 60], which contains the intruder"
        );
        assert_eq!(
            resolve_fixture(&rows, &PredictionPriority::MeanProbability, Some(3), false),
            vec![(0, 20, 2), (25, 35, 3), (40, 60, 2)],
            "a gap of 3 leaves two bouts, so the intruder has none to sit inside"
        );
    }

    // A bout that merely overlaps a winner is trimmed at the boundary; the
    // straddling interval keeps the part its bout owns, asserted on exact
    // bounds; an interval fully inside the surviving span is untouched.
    #[test]
    fn overlapping_bout_is_trimmed_and_its_intervals_clipped() {
        let rows = [
            FixtureRow {
                start: 0,
                stop: 50,
                category: "approach",
                actor: 1,
                recipient: 2,
                probabilities: &[0.9],
            },
            FixtureRow {
                start: 40,
                stop: 60,
                category: "chase",
                actor: 1,
                recipient: 3,
                probabilities: &[0.5],
            },
            FixtureRow {
                start: 70,
                stop: 90,
                category: "chase",
                actor: 1,
                recipient: 3,
                probabilities: &[0.5],
            },
        ];
        // gap between the two chase rows is 70 - 60 - 1 = 9, so they form one
        // bout [40, 90] at max_gap = 9.
        let resolved = resolve_fixture(&rows, &PredictionPriority::MeanProbability, Some(9), false);
        assert_eq!(resolved, vec![(0, 50, 2), (51, 60, 3), (70, 90, 3)]);
    }

    // The same fixture under drop_partial, where the straddling interval is
    // dropped and the interior one is untouched.
    #[test]
    fn drop_partial_discards_the_clipped_interval_and_keeps_the_interior_one() {
        let rows = [
            FixtureRow {
                start: 0,
                stop: 50,
                category: "approach",
                actor: 1,
                recipient: 2,
                probabilities: &[0.9],
            },
            FixtureRow {
                start: 40,
                stop: 60,
                category: "chase",
                actor: 1,
                recipient: 3,
                probabilities: &[0.5],
            },
            FixtureRow {
                start: 70,
                stop: 90,
                category: "chase",
                actor: 1,
                recipient: 3,
                probabilities: &[0.5],
            },
        ];
        let resolved = resolve_fixture(&rows, &PredictionPriority::MeanProbability, Some(9), true);
        assert_eq!(resolved, vec![(0, 50, 2), (70, 90, 3)]);
    }

    /// A chase interval whose confidence collapses partway through: 0.95 over the
    /// eleven timestamps [40, 50] and 0.1 over the ten timestamps [51, 60].
    const COLLAPSING_CHASE: [f64; 21] = [
        0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.1, 0.1, 0.1, 0.1, 0.1,
        0.1, 0.1, 0.1, 0.1, 0.1,
    ];

    /// A confident approach bout against a chase bout that loses its
    /// confidence partway through, arranged so the chase's first interval is
    /// clipped at a boundary its probabilities do not straddle evenly.
    ///
    /// The two chase rows form the bout [40, 90] (gap 70 - 60 - 1 = 9),
    /// whose mean over its 42 covered timestamps is 0.323 against the approach
    /// bout's 0.9, so it loses [40, 50] and its first interval is clipped to
    /// [51, 60].
    fn collapsing_confidence_rows() -> [FixtureRow; 3] {
        [
            FixtureRow {
                start: 0,
                stop: 50,
                category: "approach",
                actor: 1,
                recipient: 2,
                probabilities: &[0.9],
            },
            FixtureRow {
                start: 40,
                stop: 60,
                category: "chase",
                actor: 1,
                recipient: 3,
                probabilities: &COLLAPSING_CHASE,
            },
            FixtureRow {
                start: 70,
                stop: 90,
                category: "chase",
                actor: 1,
                recipient: 3,
                probabilities: &[0.1],
            },
        ]
    }

    // Only a row whose probability varies over its span can tell the aggregates
    // of the samples it keeps from those of the uncut interval.
    #[test]
    fn a_clipped_row_carries_the_aggregates_of_the_span_it_keeps() {
        let rows = collapsing_confidence_rows();
        let resolved =
            resolve_fixture_rows(&rows, &PredictionPriority::MeanProbability, Some(9), false);
        assert_eq!(spans(&resolved), vec![(0, 50, 2), (51, 60, 3), (70, 90, 3)]);

        let clipped = &resolved[1];
        assert!(
            (clipped.mean_probability - 0.1).abs() < 1e-12,
            "[51, 60] averages 0.1; the source interval's [40, 60] averages 0.545, got {}",
            clipped.mean_probability
        );
        assert!(
            (clipped.max_probability - 0.1).abs() < 1e-12,
            "0.95 sits in [40, 50], the stretch the bout lost, got {}",
            clipped.max_probability
        );
        assert!(
            (resolved[0].mean_probability - 0.9).abs() < 1e-12,
            "an unclipped row keeps what it had, got {}",
            resolved[0].mean_probability
        );
    }

    #[test]
    fn a_clipped_row_stores_what_a_walk_over_its_segments_gives() {
        let observed = Rc::new(RefCell::new(Vec::new()));
        let recorded = Rc::clone(&observed);
        let by_stored_mean = PredictionPriority::Custom(Box::new(move |input| {
            let stored_means = input
                .table
                .column_values(&TypedKey::<F64>::new("mean_probability"))?;
            if input.level == PriorityLevel::Interval {
                let stored_maxes = input
                    .table
                    .column_values(&TypedKey::<F64>::new("max_probability"))?;
                let walked = aggregate_segment_probabilities(input.y_proba, input.segments)?;
                recorded
                    .borrow_mut()
                    .push(((stored_means.clone(), stored_maxes), walked));
            }
            Ok(stored_means)
        }));

        let rows = collapsing_confidence_rows();
        let by_rule = resolve_fixture_rows(&rows, &by_stored_mean, Some(9), false);
        let by_builtin =
            resolve_fixture_rows(&rows, &PredictionPriority::MeanProbability, Some(9), false);
        assert_eq!(
            by_rule, by_builtin,
            "the built-in reads the column the rule reads"
        );

        let recordings = observed.borrow();
        assert_eq!(recordings.len(), 1, "the interval pass scores once");
        let ((stored_means, stored_maxes), (walked_means, walked_maxes)) = &recordings[0];
        assert_eq!(stored_means, walked_means);
        assert_eq!(stored_maxes, walked_maxes);
        assert!(
            walked_means.iter().any(|&mean| (mean - 0.1).abs() < 1e-12),
            "a clipped row is among them, got {walked_means:?}"
        );
    }

    // A bout losing two interior stretches survives as three spans. An
    // interval inside a hole disappears, one straddling a hole yields two rows
    // without drop_partial and none with it.
    #[test]
    fn bout_surviving_as_several_spans() {
        let rows = [
            FixtureRow {
                start: 0,
                stop: 10,
                category: "approach",
                actor: 1,
                recipient: 2,
                probabilities: &[0.5],
            },
            FixtureRow {
                start: 20,
                stop: 24,
                category: "approach",
                actor: 1,
                recipient: 2,
                probabilities: &[0.5],
            },
            FixtureRow {
                start: 30,
                stop: 60,
                category: "approach",
                actor: 1,
                recipient: 2,
                probabilities: &[0.5],
            },
            FixtureRow {
                start: 18,
                stop: 26,
                category: "chase",
                actor: 1,
                recipient: 3,
                probabilities: &[0.9],
            },
            FixtureRow {
                start: 40,
                stop: 50,
                category: "chase",
                actor: 1,
                recipient: 3,
                probabilities: &[0.9],
            },
        ];
        // At max_gap = 9 the three recipient-2 rows form one bout [0, 60]
        // (gaps 9 and 5) and the two recipient-3 rows form two bouts
        // (gap 40 - 26 - 1 = 13). Recipient 3 wins [18, 26] and [40, 50], so
        // recipient 2 survives as [0, 17], [27, 39] and [51, 60].
        let keep = resolve_fixture(&rows, &PredictionPriority::MeanProbability, Some(9), false);
        assert_eq!(
            keep,
            vec![
                (0, 10, 2),
                (18, 26, 3),
                (30, 39, 2),
                (40, 50, 3),
                (51, 60, 2)
            ]
        );

        let drop = resolve_fixture(&rows, &PredictionPriority::MeanProbability, Some(9), true);
        assert_eq!(drop, vec![(0, 10, 2), (18, 26, 3), (40, 50, 3)]);
    }

    #[test]
    fn max_gap_counts_uncovered_timestamps() {
        let touching = [
            FixtureRow {
                start: 0,
                stop: 5,
                category: "approach",
                actor: 1,
                recipient: 2,
                probabilities: &[0.5],
            },
            FixtureRow {
                start: 6,
                stop: 10,
                category: "approach",
                actor: 1,
                recipient: 2,
                probabilities: &[0.5],
            },
        ];
        let separated = [
            FixtureRow {
                start: 0,
                stop: 5,
                category: "approach",
                actor: 1,
                recipient: 2,
                probabilities: &[0.5],
            },
            FixtureRow {
                start: 7,
                stop: 10,
                category: "approach",
                actor: 1,
                recipient: 2,
                probabilities: &[0.5],
            },
        ];

        let bouts = |rows: &[FixtureRow], max_gap: i64| {
            let (predictions, _segments, _view) = fixture(rows);
            let (bouts, _tagged) = predictions
                .into_table()
                .aggregate(max_gap, &channel_keys(), None)
                .unwrap();
            bouts.len()
        };

        assert_eq!(bouts(&touching, 0), 1, "touching intervals merge at zero");
        assert_eq!(
            bouts(&separated, 0),
            2,
            "one uncovered timestamp splits at zero"
        );
        assert_eq!(
            bouts(&separated, 1),
            1,
            "one uncovered timestamp merges at one"
        );
    }

    // The bout priority is the timestamp-weighted mean over the covered
    // samples, which picks the opposite winner from a mean of the per-interval
    // means.
    #[test]
    fn bout_priority_weights_by_covered_timestamps() {
        let rows = [
            FixtureRow {
                start: 0,
                stop: 11,
                category: "approach",
                actor: 1,
                recipient: 2,
                probabilities: &[0.6],
            },
            FixtureRow {
                start: 0,
                stop: 0,
                category: "chase",
                actor: 1,
                recipient: 3,
                probabilities: &[1.0],
            },
            FixtureRow {
                start: 2,
                stop: 11,
                category: "chase",
                actor: 1,
                recipient: 3,
                probabilities: &[0.5],
            },
        ];
        // Recipient 3's bout at max_gap = 1 is [0, 11]: gap 2 - 0 - 1 = 1.
        // Mean of its per-interval means: (1.0 + 0.5) / 2 = 0.75, which would
        // beat recipient 2's 0.6. Over the 11 covered timestamps the mean is
        // (1.0 + 10 * 0.5) / 11 = 0.545, which loses.
        let resolved = resolve_fixture(&rows, &PredictionPriority::MeanProbability, Some(1), false);
        assert_eq!(resolved, vec![(0, 11, 2)]);
    }

    /// One actor with a two-interval bout toward recipient 2 that spans a
    /// tolerated gap, and a short confident bout toward recipient 3
    /// overlapping it.
    ///
    /// At `max_gap = 10` the recipient-2 rows merge (gap 20 - 9 - 1 = 10) into
    /// a bout spanning 30 timestamps and covering 20, so the two weights a
    /// mean could use are far apart.
    fn tolerated_gap_rows() -> [FixtureRow; 3] {
        [
            FixtureRow {
                start: 0,
                stop: 9,
                category: "approach",
                actor: 1,
                recipient: 2,
                probabilities: &[0.8],
            },
            FixtureRow {
                start: 20,
                stop: 29,
                category: "approach",
                actor: 1,
                recipient: 2,
                probabilities: &[0.4],
            },
            FixtureRow {
                start: 5,
                stop: 14,
                category: "chase",
                actor: 1,
                recipient: 3,
                probabilities: &[0.95],
            },
        ]
    }

    #[test]
    fn bout_probability_columns_reconstruct_the_per_sample_aggregation() {
        let observed = Rc::new(RefCell::new(Vec::new()));
        let recorded = Rc::clone(&observed);
        let probe = PredictionPriority::Custom(Box::new(move |input| {
            if input.level == PriorityLevel::Bout {
                let stored = (
                    input
                        .table
                        .column_values(&TypedKey::<F64>::new("mean_probability"))?,
                    input
                        .table
                        .column_values(&TypedKey::<F64>::new("max_probability"))?,
                );
                let walked = aggregate_segment_probabilities(input.y_proba, input.segments)?;
                recorded.borrow_mut().push((stored, walked));
            }
            Ok(vec![1.0; input.table.len()])
        }));
        let _ = resolve_fixture(&tolerated_gap_rows(), &probe, Some(10), false);

        let recordings = observed.borrow();
        assert_eq!(recordings.len(), 1, "the bout pass scores once");
        let ((stored_means, stored_maxes), (walked_means, walked_maxes)) = &recordings[0];
        assert_eq!(stored_maxes, walked_maxes, "a max of maxes is exact");
        for (stored, walked) in stored_means.iter().zip(walked_means) {
            assert!(
                (stored - walked).abs() <= 16.0 * f64::EPSILON * walked.abs(),
                "{stored} and {walked} are further apart than 16 ulp"
            );
        }
        assert!(
            (stored_means[0] - 0.6).abs() < 1e-12,
            "each interval weighs by its own 10 covered timestamps, giving 0.6; \
             the bout's own 30-timestamp span would give 0.4, got {}",
            stored_means[0]
        );
    }

    #[test]
    fn a_custom_rule_ranks_bouts_by_their_probability_columns() {
        let rows = tolerated_gap_rows();
        let by_max = PredictionPriority::Custom(Box::new(|input| {
            Ok(input
                .table
                .column_values(&TypedKey::<F64>::new("max_probability"))?)
        }));
        assert_eq!(
            resolve_fixture(&rows, &by_max, Some(10), false),
            vec![(0, 4, 2), (5, 14, 3), (20, 29, 2)],
            "0.95 beats 0.8, so the short confident bout takes [5, 14]"
        );
        assert_eq!(
            resolve_fixture(&rows, &PredictionPriority::Duration, Some(10), false),
            vec![(0, 9, 2), (20, 29, 2)],
            "30 timestamps beat 10, so the long bout swallows the short one"
        );
    }

    // With a gap set, clipping leaves the pieces of one actor disjoint, and no
    // priority of the intervals can change the result.
    #[test]
    fn no_interval_priority_moves_a_resolved_row() {
        type Adversary = fn(&PriorityInput<'_, '_>) -> Result<Vec<f64>>;
        let stored_means = |input: &PriorityInput<'_, '_>| {
            Ok(input
                .table
                .column_values(&TypedKey::<F64>::new("mean_probability"))?)
        };
        let adversaries: [(&str, Adversary); 4] = [
            ("a constant", |input| Ok(vec![1.0; input.table.len()])),
            ("the row index", |input| {
                Ok((0..input.table.len()).map(|i| i as f64).collect())
            }),
            ("the reversed row index", |input| {
                Ok((0..input.table.len()).map(|i| -(i as f64)).collect())
            }),
            ("the negated stored mean", |input| {
                Ok(input
                    .table
                    .column_values(&TypedKey::<F64>::new("mean_probability"))?
                    .into_iter()
                    .map(|mean| -mean)
                    .collect())
            }),
        ];

        for (rows, max_gap) in [
            (collapsing_confidence_rows(), 9),
            (tolerated_gap_rows(), 10),
        ] {
            for drop_partial in [false, true] {
                let baseline = resolve_fixture_rows(
                    &rows,
                    &PredictionPriority::MeanProbability,
                    Some(max_gap),
                    drop_partial,
                );
                for (scored_by, adversary) in adversaries {
                    // The bout arm scores as the built-in does, so only the
                    // interval arm differs between the two resolutions.
                    let hostile =
                        PredictionPriority::Custom(Box::new(move |input| match input.level {
                            PriorityLevel::Bout => stored_means(input),
                            PriorityLevel::Interval => adversary(input),
                        }));
                    assert_eq!(
                        resolve_fixture_rows(&rows, &hostile, Some(max_gap), drop_partial),
                        baseline,
                        "ranking intervals by {scored_by} moved a row \
                         (max_gap {max_gap}, drop_partial {drop_partial})"
                    );
                }
            }
        }
    }

    // Bout ids restart at zero per channel, so a join on bout_id alone
    // would attach one actor's intervals to another's bout. An actor's
    // resolved stream must not depend on any other actor's rows.
    #[test]
    fn one_actor_does_not_change_another() {
        // Actor 1's channel (1,3) yields two bouts, so ids 0 and 1 both
        // exist under actor 1, while actor 2's two channels each yield one
        // bout with id 0. A join on bout_id alone would match actor 2's
        // rows against actor 1's first bout and clip them into its spans,
        // leaving actor 2 holding two overlapping intervals.
        let actor_one_alone = [
            FixtureRow {
                start: 0,
                stop: 100,
                category: "approach",
                actor: 1,
                recipient: 2,
                probabilities: &[0.9],
            },
            FixtureRow {
                start: 10,
                stop: 20,
                category: "chase",
                actor: 1,
                recipient: 3,
                probabilities: &[0.5],
            },
            FixtureRow {
                start: 60,
                stop: 70,
                category: "chase",
                actor: 1,
                recipient: 3,
                probabilities: &[0.5],
            },
        ];
        let actor_two_alone = [
            FixtureRow {
                start: 0,
                stop: 30,
                category: "approach",
                actor: 2,
                recipient: 1,
                probabilities: &[0.9],
            },
            FixtureRow {
                start: 20,
                stop: 40,
                category: "chase",
                actor: 2,
                recipient: 3,
                probabilities: &[0.5],
            },
        ];
        let both = [
            FixtureRow {
                start: 0,
                stop: 100,
                category: "approach",
                actor: 1,
                recipient: 2,
                probabilities: &[0.9],
            },
            FixtureRow {
                start: 10,
                stop: 20,
                category: "chase",
                actor: 1,
                recipient: 3,
                probabilities: &[0.5],
            },
            FixtureRow {
                start: 60,
                stop: 70,
                category: "chase",
                actor: 1,
                recipient: 3,
                probabilities: &[0.5],
            },
            FixtureRow {
                start: 0,
                stop: 30,
                category: "approach",
                actor: 2,
                recipient: 1,
                probabilities: &[0.9],
            },
            FixtureRow {
                start: 20,
                stop: 40,
                category: "chase",
                actor: 2,
                recipient: 3,
                probabilities: &[0.5],
            },
        ];

        assert_eq!(
            resolve_actor(&actor_one_alone, 1, Some(0)),
            resolve_actor(&both, 1, Some(0)),
            "actor 1's stream must not move when actor 2's rows are present"
        );
        assert_eq!(
            resolve_actor(&actor_two_alone, 2, Some(0)),
            resolve_actor(&both, 2, Some(0)),
            "actor 2's stream must not move when actor 1's rows are present"
        );
        // Actor 2 on its own: (2,1) wins [0, 30] and (2,3) survives on [31, 40].
        // Under a bout_id-only join actor 2 would instead keep [0, 30] and
        // [20, 40], which overlap.
        assert_eq!(
            resolve_actor(&both, 2, Some(0)),
            vec![(0, 30, 1), (31, 40, 3)]
        );
    }

    // A tie gives the shared stretch to the channel whose identity sorts later.
    // The docstrings promise it.
    #[test]
    fn a_priority_tie_goes_to_the_later_channel_key() {
        // Two bouts of one actor, each spanning 10 timestamps, overlapping
        // on [5, 9]. Under "duration" they tie at 10.
        let rows = [
            FixtureRow {
                start: 0,
                stop: 9,
                category: "approach",
                actor: 1,
                recipient: 2,
                probabilities: &[0.5],
            },
            FixtureRow {
                start: 5,
                stop: 14,
                category: "chase",
                actor: 1,
                recipient: 3,
                probabilities: &[0.5],
            },
        ];
        // (1, 2) sorts before (1, 3), so (1, 3) takes the contested stretch and
        // (1, 2) is trimmed to [0, 4].
        assert_eq!(
            resolve_fixture(&rows, &PredictionPriority::Duration, Some(0), false),
            vec![(0, 4, 2), (5, 14, 3)]
        );

        // The order of the rows does not matter.
        let reversed = [
            FixtureRow {
                start: 5,
                stop: 14,
                category: "chase",
                actor: 1,
                recipient: 3,
                probabilities: &[0.5],
            },
            FixtureRow {
                start: 0,
                stop: 9,
                category: "approach",
                actor: 1,
                recipient: 2,
                probabilities: &[0.5],
            },
        ];
        assert_eq!(
            resolve_fixture(&reversed, &PredictionPriority::Duration, Some(0), false),
            vec![(0, 4, 2), (5, 14, 3)]
        );
    }

    #[test]
    fn bouts_form_per_channel() {
        let rows = [
            FixtureRow {
                start: 0,
                stop: 39,
                category: "approach",
                actor: 1,
                recipient: 2,
                probabilities: &[0.5],
            },
            FixtureRow {
                start: 10,
                stop: 14,
                category: "chase",
                actor: 1,
                recipient: 3,
                probabilities: &[0.9],
            },
            FixtureRow {
                start: 20,
                stop: 24,
                category: "chase",
                actor: 1,
                recipient: 3,
                probabilities: &[0.9],
            },
        ];

        let (predictions, _segments, _view) = fixture(&rows);
        let table = predictions.into_table();
        let (per_channel, _) = table.aggregate(0, &channel_keys(), None).unwrap();
        let (per_actor, _) = table.aggregate(0, &actor_keys(), None).unwrap();
        assert_eq!(
            per_channel.len(),
            3,
            "two channels, one of them broken by a gap"
        );
        assert_eq!(
            per_actor.len(),
            1,
            "the actor axis collapses all three intervals into one bout"
        );

        let resolved = resolve_fixture(&rows, &PredictionPriority::MeanProbability, Some(0), false);
        assert_eq!(
            resolved,
            vec![
                (0, 9, 2),
                (10, 14, 3),
                (15, 19, 2),
                (20, 24, 3),
                (25, 39, 2)
            ]
        );
    }

    // "duration" and "mean_probability" pick opposite winners.
    #[test]
    fn bout_arbitration_uses_the_callers_priority() {
        let rows = [
            FixtureRow {
                start: 0,
                stop: 99,
                category: "approach",
                actor: 1,
                recipient: 2,
                probabilities: &[0.3],
            },
            FixtureRow {
                start: 50,
                stop: 59,
                category: "chase",
                actor: 1,
                recipient: 3,
                probabilities: &[0.95],
            },
        ];
        let by_duration = resolve_fixture(&rows, &PredictionPriority::Duration, Some(0), false);
        let by_probability =
            resolve_fixture(&rows, &PredictionPriority::MeanProbability, Some(0), false);

        assert_eq!(by_duration, vec![(0, 99, 2)]);
        assert_eq!(by_probability, vec![(0, 49, 2), (50, 59, 3), (60, 99, 2)]);
    }

    #[test]
    fn no_gap_reduces_to_the_interval_phase() {
        let rows = [
            FixtureRow {
                start: 0,
                stop: 50,
                category: "approach",
                actor: 1,
                recipient: 2,
                probabilities: &[0.9],
            },
            FixtureRow {
                start: 40,
                stop: 90,
                category: "chase",
                actor: 1,
                recipient: 3,
                probabilities: &[0.5],
            },
        ];
        assert_eq!(
            resolve_fixture(&rows, &PredictionPriority::MeanProbability, None, false),
            vec![(0, 50, 2), (51, 90, 3)]
        );
        assert_eq!(
            resolve_fixture(&rows, &PredictionPriority::MeanProbability, None, true),
            vec![(0, 50, 2)]
        );
    }

    #[test]
    fn an_all_background_stream_resolves_to_nothing() {
        let rows = [FixtureRow {
            start: 0,
            stop: 9,
            category: "background",
            actor: 1,
            recipient: 2,
            probabilities: &[0.9],
        }];
        assert!(
            resolve_fixture(&rows, &PredictionPriority::MeanProbability, Some(0), false).is_empty()
        );
    }

    #[test]
    fn a_misaligned_segment_map_is_a_length_mismatch() {
        let rows = [
            FixtureRow {
                start: 0,
                stop: 9,
                category: "approach",
                actor: 1,
                recipient: 2,
                probabilities: &[0.9],
            },
            FixtureRow {
                start: 20,
                stop: 29,
                category: "chase",
                actor: 1,
                recipient: 3,
                probabilities: &[0.5],
            },
        ];
        let (predictions, segments, view) = fixture(&rows);
        let y_proba = view.column(&TypedKey::<F64>::new("y_proba")).unwrap();
        let truncated = segments.select_rows(&[true, false]);
        let err = resolve_predictions(
            PredictionStream {
                predictions,
                segments: truncated,
                y_proba: &y_proba,
                background_code: fixture_config().background_code().unwrap(),
            },
            &PredictionPriority::MeanProbability,
            None,
            false,
            &channel_keys(),
            &actor_keys(),
        )
        .unwrap_err();
        assert!(
            matches!(
                err,
                crate::error::Error::LengthMismatch {
                    expected: 2,
                    got: 1
                }
            ),
            "expected a length mismatch, got: {err:?}"
        );
    }

    #[test]
    fn resolve_predictions_threads_drop_partial() {
        let rows = [
            FixtureRow {
                start: 0,
                stop: 6,
                category: "approach",
                actor: 1,
                recipient: 2,
                probabilities: &[0.8],
            },
            FixtureRow {
                start: 3,
                stop: 9,
                category: "chase",
                actor: 1,
                recipient: 3,
                probabilities: &[0.9],
            },
        ];
        let keep = resolve_fixture(&rows, &PredictionPriority::MeanProbability, None, false);
        let drop = resolve_fixture(&rows, &PredictionPriority::MeanProbability, None, true);
        assert_eq!(keep, vec![(0, 2, 2), (3, 9, 3)]);
        assert_eq!(drop, vec![(3, 9, 3)]);
    }
}
