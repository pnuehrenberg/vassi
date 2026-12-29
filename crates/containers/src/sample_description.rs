use std::collections::BTreeMap;

use columnar_store::{CategoricalDtype, ColumnSlice};

use crate::element::HasMetadata;
use crate::error::{Error, Result};
use crate::split_indices::cumulative_offsets;

/// One run of samples of the same category within an element.
#[derive(Clone, Debug)]
pub struct IntervalInfo {
    /// First sample, counted over the whole container.
    pub global_start: usize,
    pub len: usize,
    /// `None` for unlabeled samples and for unannotated containers.
    pub category_code: Option<u8>,
}

/// The intervals of a container, in the order of its samples and without a gap
/// between them.
#[derive(Clone, Debug)]
pub struct SampleDescription {
    intervals: Vec<IntervalInfo>,
    /// Whether an interval without a category holds unlabeled samples of an
    /// annotated container.
    sparse: bool,
}

impl SampleDescription {
    pub fn new(intervals: Vec<IntervalInfo>) -> Self {
        debug_assert!(
            intervals
                .windows(2)
                .all(|w| w[1].global_start == w[0].global_start + w[0].len),
            "intervals must be contiguous and gap-free"
        );
        Self {
            intervals,
            sparse: false,
        }
    }

    /// Replace every category code by what `code_of` returns for it. `None` marks
    /// the samples of the interval as unlabeled.
    pub(crate) fn with_codes(mut self, code_of: impl Fn(u8) -> Option<u8>) -> Self {
        for interval in &mut self.intervals {
            interval.category_code = interval.category_code.and_then(&code_of);
        }
        self.sparse = true;
        self
    }

    /// One interval per element that has samples, without a category.
    pub(crate) fn from_element_sizes(sizes: &[usize]) -> Self {
        let intervals = cumulative_offsets(sizes)
            .iter()
            .zip(sizes)
            .filter(|&(_, &len)| len > 0)
            .map(|(&global_start, &len)| IntervalInfo {
                global_start,
                len,
                category_code: None,
            })
            .collect();
        Self::new(intervals)
    }

    /// Run-length encode a categorical column, breaking at every element.
    pub(crate) fn from_element_categories(
        col: &ColumnSlice<'_, CategoricalDtype>,
        sizes: &[usize],
    ) -> Self {
        Self::from_categorical_column(col, Some(&cumulative_offsets(sizes)))
    }

    pub fn intervals(&self) -> &[IntervalInfo] {
        &self.intervals
    }

    pub fn num_samples(&self) -> usize {
        self.intervals.iter().map(|interval| interval.len).sum()
    }

    pub fn num_intervals(&self) -> usize {
        self.intervals.len()
    }

    /// The intervals that have a category, with its code.
    pub(crate) fn labeled_intervals(&self) -> impl Iterator<Item = (u8, &IntervalInfo)> {
        self.intervals
            .iter()
            .filter_map(|interval| interval.category_code.map(|code| (code, interval)))
    }

    /// Group intervals by category code. Unlabeled intervals are left out.
    ///
    /// Returns Err for an unannotated container that has intervals.
    pub fn intervals_by_category(&self) -> Result<BTreeMap<u8, Vec<(usize, &IntervalInfo)>>> {
        let mut map: BTreeMap<u8, Vec<(usize, &IntervalInfo)>> = BTreeMap::new();
        for (i, interval) in self.intervals.iter().enumerate() {
            match interval.category_code {
                Some(code) => map.entry(code).or_default().push((i, interval)),
                None if self.sparse => {}
                None => return Err(Error::UnannotatedContainer),
            }
        }
        Ok(map)
    }

    /// Number of samples per category code. Unlabeled samples are not counted.
    ///
    /// Returns Err for an unannotated container that has intervals.
    pub fn samples_per_category(&self) -> Result<BTreeMap<u8, usize>> {
        Ok(self
            .intervals_by_category()?
            .into_iter()
            .map(|(code, intervals)| {
                (
                    code,
                    intervals.iter().map(|(_, interval)| interval.len).sum(),
                )
            })
            .collect())
    }

    /// Number of intervals per category code. Unlabeled intervals are not counted.
    ///
    /// Returns Err for an unannotated container that has intervals.
    pub fn intervals_per_category(&self) -> Result<BTreeMap<u8, usize>> {
        Ok(self
            .intervals_by_category()?
            .into_iter()
            .map(|(code, intervals)| (code, intervals.len()))
            .collect())
    }

    /// The timestamps of the first and last sample and the category code of each
    /// interval that has a category, as `(starts, stops, codes)`.
    /// `timestamp_at` maps a global sample index.
    pub(crate) fn labeled_interval_bounds(
        &self,
        timestamp_at: impl Fn(usize) -> i64,
    ) -> (Vec<i64>, Vec<i64>, Vec<u8>) {
        let n = self.num_intervals();
        let mut starts = Vec::with_capacity(n);
        let mut stops = Vec::with_capacity(n);
        let mut codes = Vec::with_capacity(n);
        for (code, interval) in self.labeled_intervals() {
            starts.push(timestamp_at(interval.global_start));
            stops.push(timestamp_at(interval.global_start + interval.len - 1));
            codes.push(code);
        }
        (starts, stops, codes)
    }

    /// The interval that holds the sample `index`, `None` beyond the last sample.
    pub fn interval_for_index(&self, index: usize) -> Option<usize> {
        if self.intervals.is_empty() {
            return None;
        }
        let interval_idx = self
            .intervals
            .partition_point(|interval| interval.global_start + interval.len <= index);
        if interval_idx < self.intervals.len() && index >= self.intervals[interval_idx].global_start
        {
            Some(interval_idx)
        } else {
            None
        }
    }

    /// The runs of equal codes in a column, also broken at the sorted sample
    /// indices `boundaries`. A repeated boundary, or one at either end of the
    /// column, adds no interval.
    pub fn from_categorical_column(
        col: &ColumnSlice<'_, CategoricalDtype>,
        boundaries: Option<&[usize]>,
    ) -> Self {
        let bounds = boundaries.unwrap_or(&[]);
        debug_assert!(bounds.is_sorted(), "boundaries must be sorted");

        if col.is_empty() {
            return Self::new(vec![]);
        }

        let mut bound_idx = 0;
        let mut intervals = Vec::new();
        let mut start = 0;
        let mut prev = col.code(0).expect("valid");

        for i in 1..col.len() {
            let c = col.code(i).expect("valid");
            let mut at_boundary = false;
            while bound_idx < bounds.len() && bounds[bound_idx] <= i {
                at_boundary = bounds[bound_idx] == i;
                bound_idx += 1;
            }
            if c != prev || at_boundary {
                intervals.push(IntervalInfo {
                    global_start: start,
                    len: i - start,
                    category_code: Some(prev),
                });
                start = i;
                prev = c;
            }
        }
        intervals.push(IntervalInfo {
            global_start: start,
            len: col.len() - start,
            category_code: Some(prev),
        });

        Self::new(intervals)
    }
}

pub trait Describable: HasMetadata {
    fn describe(&self) -> SampleDescription;

    /// A [`Sampler`](crate::sampler::Sampler) over this container. Without a
    /// `seed` every sampler draws other rows.
    fn sampler(&self, seed: Option<u64>) -> crate::sampler::Sampler<'_, Self, rand::rngs::StdRng>
    where
        Self: Sized,
    {
        use rand::SeedableRng;
        let rng = match seed {
            Some(s) => rand::rngs::StdRng::seed_from_u64(s),
            None => rand::rngs::StdRng::from_entropy(),
        };
        crate::sampler::Sampler::new(self, rng)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use columnar_store::{
        CollectionView, ColumnBuffer, ColumnShape, DType, DataStore, Schema, TypedKey,
    };
    use ndarray::IxDyn;
    use std::sync::Arc;

    fn cat_view(col_name: &str, codes: &[u8], labels: &[&str]) -> (Arc<DataStore>, CollectionView) {
        let dtype = Arc::new(
            CategoricalDtype::new(labels.iter().map(|s| s.to_string()).collect()).unwrap(),
        );
        let n = codes.len();
        let col = ColumnBuffer::from_vec(codes.to_vec())
            .into_categorical_column(IxDyn(&[n]), Arc::clone(&dtype))
            .unwrap();
        let schema = Arc::new(
            Schema::new()
                .column(col_name, DType::Categorical(dtype), ColumnShape::Scalar)
                .unwrap(),
        );
        let store = Arc::new(DataStore::new(schema).with_column(col_name, col).unwrap());
        let view = CollectionView::new(Arc::clone(&store));
        (store, view)
    }

    #[test]
    fn from_categorical_column_basic() {
        let (_store, view) = cat_view("y", &[0, 0, 1, 1, 1, 2], &["a", "b", "c"]);
        let key = TypedKey::<CategoricalDtype>::new("y");
        let col = view.column(&key).unwrap();
        let desc = SampleDescription::from_categorical_column(&col, None);
        assert_eq!(desc.num_intervals(), 3);
        assert_eq!(desc.num_samples(), 6);
        let intervals = desc.intervals();
        assert_eq!(intervals[0].global_start, 0);
        assert_eq!(intervals[0].len, 2);
        assert_eq!(intervals[0].category_code, Some(0));
        assert_eq!(intervals[1].global_start, 2);
        assert_eq!(intervals[1].len, 3);
        assert_eq!(intervals[1].category_code, Some(1));
        assert_eq!(intervals[2].global_start, 5);
        assert_eq!(intervals[2].len, 1);
        assert_eq!(intervals[2].category_code, Some(2));
    }

    #[test]
    fn from_categorical_column_with_boundaries() {
        let (_store, view) = cat_view("y", &[0, 0, 0, 0], &["a"]);
        let key = TypedKey::<CategoricalDtype>::new("y");
        let col = view.column(&key).unwrap();
        let desc = SampleDescription::from_categorical_column(&col, Some(&[2]));
        assert_eq!(desc.num_intervals(), 2);
        let intervals = desc.intervals();
        assert_eq!(intervals[0].global_start, 0);
        assert_eq!(intervals[0].len, 2);
        assert_eq!(intervals[0].category_code, Some(0));
        assert_eq!(intervals[1].global_start, 2);
        assert_eq!(intervals[1].len, 2);
        assert_eq!(intervals[1].category_code, Some(0));
    }

    /// `(global_start, len, category_code)` per interval of `codes`, broken at
    /// `boundaries`.
    fn intervals_with_boundaries(codes: &[u8], boundaries: &[usize]) -> Vec<(usize, usize, u8)> {
        let (_store, view) = cat_view("y", codes, &["a", "b"]);
        let key = TypedKey::<CategoricalDtype>::new("y");
        let col = view.column(&key).unwrap();
        SampleDescription::from_categorical_column(&col, Some(boundaries))
            .intervals()
            .iter()
            .map(|interval| {
                (
                    interval.global_start,
                    interval.len,
                    interval.category_code.unwrap(),
                )
            })
            .collect()
    }

    #[test]
    fn a_repeated_boundary_breaks_once_and_keeps_the_later_ones() {
        assert_eq!(
            intervals_with_boundaries(&[0; 6], &[2, 2, 2, 4]),
            [(0, 2, 0), (2, 2, 0), (4, 2, 0)]
        );
        assert_eq!(
            intervals_with_boundaries(&[0, 0, 1, 1, 1], &[2, 2, 4]),
            [(0, 2, 0), (2, 2, 1), (4, 1, 1)]
        );
    }

    #[test]
    fn a_boundary_at_either_end_adds_no_interval() {
        assert_eq!(
            intervals_with_boundaries(&[0; 4], &[0, 0, 2, 4, 4]),
            [(0, 2, 0), (2, 2, 0)]
        );
        assert_eq!(intervals_with_boundaries(&[], &[0, 0]), []);
    }

    #[test]
    fn from_categorical_column_empty() {
        let (_store, view) = cat_view("y", &[], &["a"]);
        let key = TypedKey::<CategoricalDtype>::new("y");
        let col = view.column(&key).unwrap();
        let desc = SampleDescription::from_categorical_column(&col, None);
        assert_eq!(desc.num_intervals(), 0);
        assert_eq!(desc.num_samples(), 0);
    }

    #[test]
    fn from_categorical_column_single_element() {
        let (_store, view) = cat_view("y", &[1], &["a", "b"]);
        let key = TypedKey::<CategoricalDtype>::new("y");
        let col = view.column(&key).unwrap();
        let desc = SampleDescription::from_categorical_column(&col, None);
        assert_eq!(desc.num_intervals(), 1);
        assert_eq!(desc.intervals()[0].len, 1);
        assert_eq!(desc.intervals()[0].category_code, Some(1));
    }

    #[test]
    fn empty_description() {
        let desc = SampleDescription::new(vec![]);
        assert_eq!(desc.num_samples(), 0);
        assert_eq!(desc.num_intervals(), 0);
    }

    #[test]
    fn num_samples_sums_interval_lengths() {
        let desc = SampleDescription::new(vec![
            IntervalInfo {
                global_start: 0,
                len: 5,
                category_code: None,
            },
            IntervalInfo {
                global_start: 5,
                len: 10,
                category_code: None,
            },
        ]);
        assert_eq!(desc.num_samples(), 15);
        assert_eq!(desc.num_intervals(), 2);
    }

    #[test]
    fn intervals_by_category_groups_correctly() {
        let desc = SampleDescription::new(vec![
            IntervalInfo {
                global_start: 0,
                len: 5,
                category_code: Some(0),
            },
            IntervalInfo {
                global_start: 5,
                len: 3,
                category_code: Some(1),
            },
            IntervalInfo {
                global_start: 8,
                len: 2,
                category_code: Some(0),
            },
        ]);
        let groups = desc.intervals_by_category().unwrap();
        assert_eq!(groups.len(), 2);
        assert_eq!(groups[&0].len(), 2);
        assert_eq!(groups[&1].len(), 1);
        let intervals = desc.intervals_per_category().unwrap();
        assert_eq!(intervals, BTreeMap::from([(0, 2), (1, 1)]));
        let samples = desc.samples_per_category().unwrap();
        assert_eq!(samples, BTreeMap::from([(0, 7), (1, 3)]));
    }

    #[test]
    fn intervals_by_category_errors_on_none() {
        let desc = SampleDescription::new(vec![IntervalInfo {
            global_start: 0,
            len: 5,
            category_code: None,
        }]);
        assert!(desc.intervals_by_category().is_err());
        assert!(desc.intervals_per_category().is_err());
    }

    #[test]
    fn interval_for_index_finds_correct_interval() {
        let desc = SampleDescription::new(vec![
            IntervalInfo {
                global_start: 0,
                len: 5,
                category_code: None,
            },
            IntervalInfo {
                global_start: 5,
                len: 3,
                category_code: None,
            },
            IntervalInfo {
                global_start: 8,
                len: 2,
                category_code: None,
            },
        ]);
        assert_eq!(desc.interval_for_index(0), Some(0));
        assert_eq!(desc.interval_for_index(4), Some(0));
        assert_eq!(desc.interval_for_index(5), Some(1));
        assert_eq!(desc.interval_for_index(7), Some(1));
        assert_eq!(desc.interval_for_index(9), Some(2));
        assert_eq!(desc.interval_for_index(10), None);
    }

    #[test]
    fn interval_for_index_empty() {
        let desc = SampleDescription::new(vec![]);
        assert_eq!(desc.interval_for_index(0), None);
    }

    #[test]
    fn contiguity_debug_assert() {
        let _desc = SampleDescription::new(vec![
            IntervalInfo {
                global_start: 0,
                len: 5,
                category_code: None,
            },
            IntervalInfo {
                global_start: 5,
                len: 5,
                category_code: None,
            },
        ]);
    }
}
