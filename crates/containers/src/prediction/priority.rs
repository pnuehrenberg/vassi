//! Priorities of predicted bouts and intervals that overlap.

use columnar_store::{ColumnBuffer, ColumnKey, ColumnSlice, ColumnWriter, F64, TypedKey};
use ndarray::IxDyn;
use tabular_intervals::{Integer, IntervalTable};

use crate::error::{Error, Result};
use crate::segments::RowSegments;

/// What the rows that a priority rule scores are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PriorityLevel {
    /// A row is one bout.
    Bout,
    /// A row is one interval, cut to its bout if bouts were resolved before.
    Interval,
}

/// The rows a priority rule scores, and the probability data behind them.
/// `segments` has one row per row of `table`.
pub struct PriorityInput<'a, 'p> {
    pub table: &'a IntervalTable<Integer>,
    pub y_proba: &'a ColumnSlice<'p, F64>,
    pub segments: &'a RowSegments,
    pub level: PriorityLevel,
}

/// A rule that gives one value per row of the table.
pub type PriorityScorer = Box<dyn Fn(&PriorityInput<'_, '_>) -> Result<Vec<f64>>>;

/// Priority strategy for resolving overlapping predictions.
pub enum PredictionPriority {
    /// Mean of the predicted category's probability over the covered samples.
    MeanProbability,
    /// Max of the predicted category's probability over the covered samples.
    MaxProbability,
    /// `stop - start + 1`.
    Duration,
    Custom(PriorityScorer),
}

/// The columns with the mean and the maximum probability of each row.
fn probability_aggregates(table: &IntervalTable<Integer>) -> Result<(Vec<f64>, Vec<f64>)> {
    Ok((
        table.column_values(&TypedKey::<F64>::new("mean_probability"))?,
        table.column_values(&TypedKey::<F64>::new("max_probability"))?,
    ))
}

/// Add a `_priority` column to the table and return its key. A custom rule is not
/// called for an empty table.
pub(crate) fn materialize_priority(
    table: IntervalTable<Integer>,
    priority: &PredictionPriority,
    y_proba: &ColumnSlice<'_, F64>,
    segments: &RowSegments,
    level: PriorityLevel,
) -> Result<(IntervalTable<Integer>, ColumnKey)> {
    debug_assert_eq!(
        segments.num_rows(),
        table.len(),
        "the segment map describes the table being scored"
    );
    let n = table.len();
    let values: Vec<f64> = if n == 0 {
        Vec::new()
    } else {
        match priority {
            PredictionPriority::MeanProbability => probability_aggregates(&table)?.0,
            PredictionPriority::MaxProbability => probability_aggregates(&table)?.1,
            PredictionPriority::Duration => {
                let starts = table.start();
                let stops = table.stop();
                starts
                    .iter()
                    .zip(&stops)
                    .map(|(&s, &e)| (e - s + 1) as f64)
                    .collect()
            }
            PredictionPriority::Custom(scorer) => {
                let scored = scorer(&PriorityInput {
                    table: &table,
                    y_proba,
                    segments,
                    level,
                })?;
                if scored.len() != n {
                    return Err(Error::PriorityCount {
                        rows: n,
                        got: scored.len(),
                    });
                }
                if let Some(row) = scored.iter().position(|value| value.is_nan()) {
                    return Err(Error::NanPriority { row });
                }
                scored
            }
        }
    };
    let col = ColumnBuffer::from_vec(values).into_column(IxDyn(&[n]))?;
    Ok((
        table.with_column("_priority", col)?,
        ColumnKey::new("_priority"),
    ))
}
