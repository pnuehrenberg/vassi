//! Segments: the runs of same-category predictions behind each row of a table.

use columnar_store::{CategoricalDtype, ColumnSlice, F64};

use crate::error::Result;
use crate::sample_description::SampleDescription;
use crate::sample_timestamps::SampleTimestamps;

/// One run of same-category predictions: its span in timestamps, the rows of
/// the probability matrix behind it, and the category predicted over it.
#[derive(Clone, Debug, PartialEq)]
pub struct Segment {
    pub start: i64,
    pub stop: i64,
    pub sample_start: usize,
    pub num_samples: usize,
    pub category_code: u8,
}

/// The segments behind each row of a table, in row order.
///
/// Every row has at least one segment. `build_prediction_table` reads the
/// element of a row from the first one, and [`aggregate_segment_probabilities`]
/// divides by the number of samples of a row.
#[derive(Clone, Debug)]
pub struct RowSegments {
    offsets: Vec<usize>,
    segments: Vec<Segment>,
}

impl RowSegments {
    pub(crate) fn from_rows(rows: Vec<Vec<Segment>>) -> Self {
        debug_assert!(
            rows.iter().all(|row| !row.is_empty()),
            "every row carries at least one segment"
        );
        let mut offsets = Vec::with_capacity(rows.len() + 1);
        let mut segments = Vec::new();
        offsets.push(0);
        for row in rows {
            segments.extend(row);
            offsets.push(segments.len());
        }
        Self { offsets, segments }
    }

    pub(crate) fn one_per_row(
        description: &SampleDescription,
        starts: &[i64],
        stops: &[i64],
    ) -> Self {
        debug_assert_eq!(description.num_intervals(), starts.len());
        debug_assert_eq!(description.num_intervals(), stops.len());
        let n = description.num_intervals();
        let mut segments = Vec::with_capacity(n);
        for (i, interval) in description.intervals().iter().enumerate() {
            segments.push(Segment {
                start: starts[i],
                stop: stops[i],
                sample_start: interval.global_start,
                num_samples: interval.len,
                category_code: interval
                    .category_code
                    .expect("built from a categorical column, which always sets the code"),
            });
        }
        Self {
            offsets: (0..=n).collect(),
            segments,
        }
    }

    pub fn num_rows(&self) -> usize {
        self.offsets.len() - 1
    }

    pub fn row(&self, index: usize) -> &[Segment] {
        &self.segments[self.offsets[index]..self.offsets[index + 1]]
    }

    pub(crate) fn select_rows(&self, mask: &[bool]) -> Self {
        debug_assert_eq!(mask.len(), self.num_rows());
        Self::from_rows(
            (0..self.num_rows())
                .filter(|&i| mask[i])
                .map(|i| self.row(i).to_vec())
                .collect(),
        )
    }

    /// Join the rows with the same entry in `row_to_group`. Each of the
    /// `num_groups` groups needs at least one row.
    pub(crate) fn regroup(&self, row_to_group: &[usize], num_groups: usize) -> Self {
        debug_assert_eq!(row_to_group.len(), self.num_rows());
        let mut grouped: Vec<Vec<Segment>> = vec![Vec::new(); num_groups];
        for (row, &group) in row_to_group.iter().enumerate() {
            grouped[group].extend_from_slice(self.row(row));
        }
        Self::from_rows(grouped)
    }

    /// Cut the segments to pieces of `(source row, new start, new stop)`. A
    /// quantized trajectory has one sample per timestamp.
    pub(crate) fn clipped(&self, pieces: &[(usize, i64, i64)]) -> Self {
        Self::from_rows(
            pieces
                .iter()
                .map(|&(source, start, stop)| {
                    let row = self.row(source);
                    debug_assert_eq!(row.len(), 1, "clipping narrows one-segment-per-row maps");
                    let segment = &row[0];
                    debug_assert_eq!(
                        segment.num_samples,
                        (segment.stop - segment.start + 1) as usize,
                        "one sample per timestamp"
                    );
                    debug_assert!(segment.start <= start && stop <= segment.stop);
                    vec![Segment {
                        start,
                        stop,
                        sample_start: segment.sample_start + (start - segment.start) as usize,
                        num_samples: (stop - start + 1) as usize,
                        category_code: segment.category_code,
                    }]
                })
                .collect(),
        )
    }
}

/// Mean and maximum over the samples of each row, of the probability of the
/// category predicted there.
pub(crate) fn aggregate_segment_probabilities(
    y_proba: &ColumnSlice<'_, F64>,
    segments: &RowSegments,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let n = segments.num_rows();
    let mut means = Vec::with_capacity(n);
    let mut maxes = Vec::with_capacity(n);
    for i in 0..n {
        let mut sum = 0.0f64;
        let mut max_value = f64::NEG_INFINITY;
        let mut covered = 0usize;
        for segment in segments.row(i) {
            let code = segment.category_code as usize;
            let slice = y_proba
                .slice_rows(segment.sample_start..segment.sample_start + segment.num_samples)?;
            for k in 0..slice.len() {
                let p = slice.get_row(k).expect("in bounds")[code];
                sum += p;
                if p > max_value {
                    max_value = p;
                }
            }
            covered += segment.num_samples;
        }
        debug_assert!(
            covered > 0,
            "every row carries at least one segment, so the mean has a divisor"
        );
        means.push(sum / covered as f64);
        maxes.push(max_value);
    }
    Ok((means, maxes))
}

/// The runs of equal predictions, broken at every element.
pub(crate) fn segments_from_predictions(
    y_pred: &ColumnSlice<'_, CategoricalDtype>,
    timestamps: &SampleTimestamps<'_>,
) -> RowSegments {
    let description =
        SampleDescription::from_categorical_column(y_pred, Some(timestamps.offsets()));
    let (starts, stops, _) = description.labeled_interval_bounds(|i| timestamps.timestamp_at(i));
    RowSegments::one_per_row(&description, &starts, &stops)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn segments_from_predictions_breaks_at_element_boundaries() {
        use columnar_store::{
            CategoricalDtype, CollectionView, ColumnBuffer, ColumnShape, DType, DataStore, Schema,
            TypedKey,
        };
        use ndarray::IxDyn;
        use std::sync::Arc;

        // Two elements of 3 samples each, all of one category.
        let dtype = Arc::new(CategoricalDtype::new(vec!["a".into()]).unwrap());
        let col = ColumnBuffer::from_vec(vec![0u8; 6])
            .into_categorical_column(IxDyn(&[6]), Arc::clone(&dtype))
            .unwrap();
        let schema = Arc::new(
            Schema::new()
                .column("y_pred", DType::Categorical(dtype), ColumnShape::Scalar)
                .unwrap(),
        );
        let store = Arc::new(DataStore::new(schema).with_column("y_pred", col).unwrap());
        let view = CollectionView::new(store);
        let y_pred = view
            .column(&TypedKey::<CategoricalDtype>::new("y_pred"))
            .unwrap();

        let first = crate::element::make_trajectory(0, 2);
        let second = crate::element::make_trajectory(10, 12);
        let timestamps = SampleTimestamps::new(vec![first.timestamps(), second.timestamps()]);

        let segments = segments_from_predictions(&y_pred, &timestamps);

        assert_eq!(segments.num_rows(), 2);
        assert_eq!(segments.row(0)[0].start, 0);
        assert_eq!(segments.row(0)[0].stop, 2);
        assert_eq!(segments.row(0)[0].sample_start, 0);
        assert_eq!(segments.row(0)[0].num_samples, 3);
        assert_eq!(segments.row(1)[0].start, 10);
        assert_eq!(segments.row(1)[0].stop, 12);
        assert_eq!(segments.row(1)[0].sample_start, 3);
        assert_eq!(segments.row(1)[0].num_samples, 3);
    }

    #[test]
    fn select_rows_keeps_alignment_with_a_filtered_table() {
        let segments = RowSegments::from_rows(vec![
            vec![Segment {
                start: 0,
                stop: 1,
                sample_start: 0,
                num_samples: 2,
                category_code: 0,
            }],
            vec![Segment {
                start: 2,
                stop: 3,
                sample_start: 2,
                num_samples: 2,
                category_code: 1,
            }],
            vec![Segment {
                start: 4,
                stop: 5,
                sample_start: 4,
                num_samples: 2,
                category_code: 2,
            }],
        ]);

        let kept = segments.select_rows(&[true, false, true]);

        assert_eq!(kept.num_rows(), 2);
        assert_eq!(kept.row(0)[0].category_code, 0);
        assert_eq!(kept.row(1)[0].category_code, 2);
    }
}
