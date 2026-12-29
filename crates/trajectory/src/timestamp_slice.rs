use columnar_store::{ColumnSlice, ColumnSliceIter, F64};

use crate::error::{Error, Result};
use crate::types::TimestampTransform;
use crate::utils;

// ---------------------------------------------------------------------------
// TimestampSlice
// ---------------------------------------------------------------------------

/// A slice of timestamps, optionally with a lazy transform.
///
/// This allows timestamp transformations to be applied lazily during iteration,
/// avoiding upfront allocation when the transform is active.
#[derive(Clone)]
pub enum TimestampSlice<'a> {
    /// Raw timestamps with no transform (zero-copy access).
    Raw(ColumnSlice<'a, F64>),
    /// Timestamps with a lazy transform applied during access.
    Transformed {
        raw: ColumnSlice<'a, F64>,
        transform: TimestampTransform,
    },
}

impl<'a> TimestampSlice<'a> {
    /// Create a new raw TimestampSlice (no transform).
    pub fn new(slice: ColumnSlice<'a, F64>) -> Self {
        TimestampSlice::Raw(slice)
    }

    /// Create a new TimestampSlice with a transform.
    pub fn with_transform(slice: ColumnSlice<'a, F64>, transform: TimestampTransform) -> Self {
        TimestampSlice::Transformed {
            raw: slice,
            transform,
        }
    }

    /// Number of timestamps in this slice.
    pub fn len(&self) -> usize {
        match self {
            TimestampSlice::Raw(slice) => slice.len(),
            TimestampSlice::Transformed { raw, .. } => raw.len(),
        }
    }

    /// Check if the slice is empty.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Get a single timestamp by index (applies transform if present).
    pub fn get(&self, index: usize) -> Option<f64> {
        match self {
            TimestampSlice::Raw(slice) => slice.get(index).copied(),
            TimestampSlice::Transformed { raw, transform } => {
                raw.get(index).map(|&t| transform.apply(t))
            }
        }
    }

    /// Iterator over timestamps (applies transform if present).
    pub fn iter(&self) -> TimestampSliceIter<'a> {
        match self {
            TimestampSlice::Raw(slice) => TimestampSliceIter::Raw(
                slice
                    .iter()
                    .expect("invariant: timestamp column is always scalar (1-D)"),
            ),
            TimestampSlice::Transformed { raw, transform } => TimestampSliceIter::Transformed {
                inner: raw
                    .iter()
                    .expect("invariant: timestamp column is always scalar (1-D)"),
                transform: *transform,
            },
        }
    }

    /// Materialize timestamps into a Vec (applies transform if present).
    pub fn to_vec(&self) -> Vec<f64> {
        match self {
            TimestampSlice::Raw(slice) => slice
                .to_vec()
                .expect("invariant: timestamp column is always scalar (1-D)"),
            TimestampSlice::Transformed { raw, transform } => raw
                .iter()
                .expect("invariant: timestamp column is always scalar (1-D)")
                .map(|t| transform.apply(t))
                .collect(),
        }
    }

    /// Iterator over consecutive pairs (applies transform if present).
    /// Returns `None` if len < 2.
    pub fn pairs(&self) -> Option<TimestampSlicePairs<'a>> {
        if self.len() < 2 {
            return None;
        }
        Some(match self {
            TimestampSlice::Raw(slice) => TimestampSlicePairs::Raw(
                slice
                    .pairs()
                    .expect("invariant: timestamp column is always scalar (1-D)"),
            ),
            TimestampSlice::Transformed { raw, transform } => TimestampSlicePairs::Transformed {
                inner: raw
                    .pairs()
                    .expect("invariant: timestamp column is always scalar (1-D)"),
                transform: *transform,
            },
        })
    }

    /// Size of the raw timestamp farthest from zero, in units of the timestamps.
    fn magnitude(&self) -> f64 {
        let raw = self.raw_slice();
        let magnitude = [raw.get(0), raw.get(raw.len().saturating_sub(1))]
            .into_iter()
            .flatten()
            .fold(0.0, |largest: f64, t| largest.max(t.abs()));
        let scale = self.transform().map_or(1.0, |transform| transform.scale);
        magnitude * scale
    }

    /// [`utils::float_rounding`] of the timestamps.
    pub(crate) fn float_rounding(&self) -> f64 {
        utils::float_rounding(self.magnitude())
    }

    /// [`utils::grid_tolerance`] of the timestamps in units of `timestep`.
    pub(crate) fn grid_tolerance(&self, timestep: f64) -> f64 {
        utils::grid_tolerance(self.magnitude() / timestep)
    }

    /// The first and the last timestamp.
    fn ends(&self) -> impl Iterator<Item = f64> {
        let last = self.len().saturating_sub(1);
        [self.get(0), self.get(last)].into_iter().flatten()
    }

    /// Returns [`Error::TimestampNotFinite`] for NaN and infinity, which ascending
    /// timestamps have at their ends.
    pub(crate) fn check_finite(&self) -> Result<()> {
        match self.ends().find(|t| !t.is_finite()) {
            Some(timestamp) => Err(Error::TimestampNotFinite { timestamp }),
            None => Ok(()),
        }
    }

    /// Returns [`Error::TimestampNotWhole`] where the first or the last timestamp is not a
    /// whole number.
    pub(crate) fn check_whole_ends(&self) -> Result<()> {
        let tolerance = self.grid_tolerance(1.0);
        match self.ends().find(|&t| !utils::is_whole(t, tolerance)) {
            Some(timestamp) => Err(Error::TimestampNotWhole { timestamp }),
            None => Ok(()),
        }
    }

    /// The first timestamp that, in row `i`, does not lie at `origin + i * timestep`.
    fn first_off_grid(&self, origin: f64, timestep: f64) -> Option<f64> {
        let tolerance = self.grid_tolerance(timestep);
        let is_on_grid =
            |(i, t): (usize, f64)| ((t - origin) / timestep - i as f64).abs() <= tolerance;
        self.iter()
            .enumerate()
            .find(|&row| !is_on_grid(row))
            .map(|(_, t)| t)
    }

    /// Whether every timestamp is a whole number of timesteps away from `origin`.
    ///
    /// Positions may be missing, and timestamps may share one. The tolerance is the
    /// [`utils::grid_tolerance`] at the timestamp farthest from zero.
    pub fn is_on_spaced_grid(&self, origin: f64, timestep: f64) -> bool {
        self.is_on_spaced_grid_within(utils::GRID_TOLERANCE, origin, timestep)
    }

    /// [`is_on_spaced_grid`](Self::is_on_spaced_grid) for another `tolerance`.
    pub(crate) fn is_on_spaced_grid_within(
        &self,
        tolerance: f64,
        origin: f64,
        timestep: f64,
    ) -> bool {
        let tolerance = utils::widened_tolerance(tolerance, self.magnitude() / timestep);
        self.iter()
            .all(|t| utils::is_whole((t - origin) / timestep, tolerance))
    }

    /// The first timestamp that breaks the order of consecutive integers.
    pub(crate) fn first_off_integers(&self) -> Option<f64> {
        self.first_off_grid(self.get(0)?.round(), 1.0)
    }

    /// Whether the timestamps are spaced by `timestep` from the first one on.
    pub(crate) fn is_uniform_grid(&self, timestep: f64) -> bool {
        self.get(0)
            .is_none_or(|first| self.first_off_grid(first, timestep).is_none())
    }

    /// The first row, with its timestamp, that an interpolation to the grid spaced by
    /// `timestep` from the first timestamp on does not use.
    ///
    /// Each grid position takes its value from the row on it, or else from the rows
    /// before and after it. A row between two positions is left out where its neighbors
    /// lie on or between the same positions. Of rows that share a timestamp, the last
    /// one counts.
    pub(crate) fn first_row_left_out(&self, timestep: f64) -> Option<(usize, f64)> {
        let first = self.get(0)?;
        let tolerance = self.grid_tolerance(timestep);
        let position_of = |t: f64| (t - first) / timestep;
        let mut before = 0.0;
        self.pairs()?.enumerate().find_map(|(row, (t, next))| {
            if t == next {
                return None;
            }
            let position = position_of(t);
            let is_left_out = !utils::is_whole(position, tolerance)
                && before >= position.floor() - tolerance
                && position_of(next) <= position.ceil() + tolerance;
            before = position;
            is_left_out.then_some((row, t))
        })
    }

    /// Get the transform if one is applied.
    pub fn transform(&self) -> Option<TimestampTransform> {
        match self {
            TimestampSlice::Raw(_) => None,
            TimestampSlice::Transformed { transform, .. } => Some(*transform),
        }
    }

    /// Get the raw underlying ColumnSlice.
    pub fn raw_slice(&self) -> &ColumnSlice<'a, F64> {
        match self {
            TimestampSlice::Raw(slice) => slice,
            TimestampSlice::Transformed { raw, .. } => raw,
        }
    }

    /// Binary search using a predicate, returning the partition point.
    /// Note: Applies the transform before calling the predicate.
    pub fn partition_point<F>(&self, mut pred: F) -> Option<usize>
    where
        F: FnMut(&f64) -> bool,
    {
        let len = self.len();
        let mut lo = 0;
        let mut hi = len;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let val = self.get(mid)?;
            if pred(&val) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        Some(lo)
    }
}

/// Iterator over timestamps in a `TimestampSlice`.
pub enum TimestampSliceIter<'a> {
    Raw(ColumnSliceIter<'a, f64>),
    Transformed {
        inner: ColumnSliceIter<'a, f64>,
        transform: TimestampTransform,
    },
}

impl Iterator for TimestampSliceIter<'_> {
    type Item = f64;

    fn next(&mut self) -> Option<Self::Item> {
        match self {
            TimestampSliceIter::Raw(iter) => iter.next(),
            TimestampSliceIter::Transformed { inner, transform } => {
                inner.next().map(|t| transform.apply(t))
            }
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        match self {
            TimestampSliceIter::Raw(iter) => iter.size_hint(),
            TimestampSliceIter::Transformed { inner, .. } => inner.size_hint(),
        }
    }
}

impl ExactSizeIterator for TimestampSliceIter<'_> {}

/// Iterator over consecutive pairs in a `TimestampSlice`.
pub enum TimestampSlicePairs<'a> {
    Raw(columnar_store::column_slice::ColumnSlicePairs<'a, f64>),
    Transformed {
        inner: columnar_store::column_slice::ColumnSlicePairs<'a, f64>,
        transform: TimestampTransform,
    },
}

impl Iterator for TimestampSlicePairs<'_> {
    type Item = (f64, f64);

    fn next(&mut self) -> Option<Self::Item> {
        match self {
            TimestampSlicePairs::Raw(iter) => iter.next(),
            TimestampSlicePairs::Transformed { inner, transform } => inner
                .next()
                .map(|(a, b)| (transform.apply(a), transform.apply(b))),
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        match self {
            TimestampSlicePairs::Raw(iter) => iter.size_hint(),
            TimestampSlicePairs::Transformed { inner, .. } => inner.size_hint(),
        }
    }
}

impl ExactSizeIterator for TimestampSlicePairs<'_> {}
