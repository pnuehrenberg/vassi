use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

use crate::error::{Error, Result};

/// Describes a row selection over a DataStore.
/// Pure metadata -- no column data is stored.
///
/// Construct via the validated public constructors: `Selector::all()`,
/// `Selector::range()`, `Selector::indices()`, `Selector::ranges()`.
#[derive(Clone, Debug)]
pub struct Selector {
    pub(crate) repr: SelectorRepr,
}

/// Internal representation of a row selection.
#[derive(Clone, Debug)]
pub(crate) enum SelectorRepr {
    /// All rows [0, store_len).
    All,
    /// Contiguous range.
    Range(Range<usize>),
    /// Arbitrary row indices.
    /// Arc-shared so selectors can be cheaply cloned across threads.
    Indices(Arc<[usize]>),
    /// Multiple ranges in ascending order without overlap. [`normalize`] turns
    /// any other sequence of ranges into `Indices`.
    Ranges(Arc<[Range<usize>]>),
}

/// Concrete iterator over selector indices. Avoids `Box<dyn Iterator>` allocation.
pub enum SelectorIndices<'a> {
    All(std::ops::Range<usize>),
    Range(std::ops::Range<usize>),
    Indices(std::iter::Copied<std::slice::Iter<'a, usize>>),
    Ranges(RangesIter<'a>),
}

/// Iterator that yields indices from a sequence of ranges.
pub struct RangesIter<'a> {
    ranges: &'a [Range<usize>],
    range_idx: usize,
    current: std::ops::Range<usize>,
}

impl<'a> RangesIter<'a> {
    fn new(ranges: &'a [Range<usize>]) -> Self {
        let current = ranges.first().cloned().unwrap_or(0..0);
        Self {
            ranges,
            range_idx: 0,
            current,
        }
    }
}

impl Iterator for RangesIter<'_> {
    type Item = usize;

    fn next(&mut self) -> Option<usize> {
        loop {
            if let Some(val) = self.current.next() {
                return Some(val);
            }
            self.range_idx += 1;
            if self.range_idx >= self.ranges.len() {
                return None;
            }
            self.current = self.ranges[self.range_idx].clone();
        }
    }
}

impl Iterator for SelectorIndices<'_> {
    type Item = usize;

    fn next(&mut self) -> Option<usize> {
        match self {
            SelectorIndices::All(r) => r.next(),
            SelectorIndices::Range(r) => r.next(),
            SelectorIndices::Indices(iter) => iter.next(),
            SelectorIndices::Ranges(iter) => iter.next(),
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        match self {
            SelectorIndices::All(r) => r.size_hint(),
            SelectorIndices::Range(r) => r.size_hint(),
            SelectorIndices::Indices(iter) => iter.size_hint(),
            SelectorIndices::Ranges(iter) => {
                let future: usize = if iter.range_idx + 1 < iter.ranges.len() {
                    iter.ranges[iter.range_idx + 1..]
                        .iter()
                        .map(|r| r.len())
                        .sum()
                } else {
                    0
                };
                let n = iter.current.len() + future;
                (n, Some(n))
            }
        }
    }
}

impl ExactSizeIterator for SelectorIndices<'_> {}

/// Precompute cumulative logical offsets for a sequence of ranges.
/// cumulative[i] = sum of lengths of ranges[0..i].
fn cumulative_lengths(ranges: &[Range<usize>]) -> Vec<usize> {
    let mut cum = Vec::with_capacity(ranges.len());
    let mut total = 0;
    for r in ranges {
        cum.push(total);
        total += r.len();
    }
    cum
}

/// Map a physical (store-absolute) index to a logical position within
/// a sequence of sorted, non-overlapping ranges.
fn physical_to_logical(
    ranges: &[Range<usize>],
    cumulative: &[usize],
    physical: usize,
) -> Option<usize> {
    let idx = ranges.partition_point(|r| r.start <= physical);
    if idx == 0 {
        return None;
    }
    let range = &ranges[idx - 1];
    if physical >= range.end {
        return None;
    }
    Some(cumulative[idx - 1] + (physical - range.start))
}

/// Map a local index to an absolute index within a sequence of ranges.
fn absolute_index_in_ranges(ranges: &[Range<usize>], local: usize) -> Option<usize> {
    let mut cumulative = 0;
    for r in ranges {
        let range_len = r.len();
        if local < cumulative + range_len {
            return Some(r.start + (local - cumulative));
        }
        cumulative += range_len;
    }
    None
}

/// Flatten a sequence of ranges into individual indices.
pub(crate) fn flatten_ranges(ranges: &[Range<usize>]) -> Vec<usize> {
    ranges.iter().flat_map(|r| r.clone()).collect()
}

/// Slice a sequence of ranges by a virtual range [start..end).
/// Returns the sub-ranges expressed in absolute coordinates.
fn slice_ranges(ranges: &[Range<usize>], start: usize, end: usize) -> Vec<Range<usize>> {
    let mut result = Vec::new();
    let mut cumulative = 0;

    for r in ranges {
        let range_len = r.len();
        let range_end_cumulative = cumulative + range_len;

        if range_end_cumulative > start && cumulative < end {
            let start_in_range = start.saturating_sub(cumulative);
            let end_in_range = (end - cumulative).min(range_len);
            result.push((r.start + start_in_range)..(r.start + end_in_range));
        }

        cumulative = range_end_cumulative;
        if cumulative >= end {
            break;
        }
    }

    result
}

/// Check that `range` does not run backwards or past `store_len`.
pub(crate) fn check_range(range: &Range<usize>, store_len: usize) -> Result<()> {
    if range.start > range.end {
        return Err(Error::ReversedRange {
            start: range.start,
            stop: range.end,
        });
    }
    if range.end > store_len {
        return Err(Error::StopOutOfBounds {
            stop: range.end,
            len: store_len,
        });
    }
    Ok(())
}

/// Check that `range` lies within `outer`. Both count the rows of a store.
fn check_inside(range: &Range<usize>, outer: &Range<usize>) -> Result<()> {
    if range.start < outer.start {
        Err(Error::RowNotInView { row: range.start })
    } else if range.end > outer.end {
        Err(Error::RowNotInView {
            row: range.start.max(outer.end),
        })
    } else {
        Ok(())
    }
}

/// Check that every index is below `store_len`.
pub(crate) fn check_indices(indices: &[usize], store_len: usize) -> Result<()> {
    match indices.iter().find(|&&index| index >= store_len) {
        Some(&index) => Err(Error::IndexOutOfBounds {
            index,
            len: store_len,
        }),
        None => Ok(()),
    }
}

/// Simplify a selector to the cheapest equivalent representation.
pub(crate) fn normalize(selector: Selector, store_len: usize) -> Selector {
    match selector.repr {
        SelectorRepr::All => Selector {
            repr: SelectorRepr::All,
        },

        SelectorRepr::Range(ref r) => {
            if store_len > 0 && r.start == 0 && r.end == store_len {
                Selector {
                    repr: SelectorRepr::All,
                }
            } else {
                selector
            }
        }

        SelectorRepr::Ranges(ref ranges)
            if ranges.windows(2).any(|pair| pair[0].end > pair[1].start) =>
        {
            let indices = flatten_ranges(ranges).into();
            normalize(
                Selector {
                    repr: SelectorRepr::Indices(indices),
                },
                store_len,
            )
        }

        SelectorRepr::Ranges(ref ranges) => {
            let merged = merge_adjacent_ranges(ranges);
            if merged.len() == 1 {
                let r = merged.into_iter().next().expect("len is 1");
                if store_len > 0 && r.start == 0 && r.end == store_len {
                    Selector {
                        repr: SelectorRepr::All,
                    }
                } else {
                    Selector {
                        repr: SelectorRepr::Range(r),
                    }
                }
            } else if merged.len() == ranges.len() {
                // No merging happened, return original to avoid re-allocating
                selector
            } else {
                Selector {
                    repr: SelectorRepr::Ranges(merged.into()),
                }
            }
        }

        SelectorRepr::Indices(ref indices) => {
            if indices.is_empty() {
                return selector;
            }
            let first = indices[0];
            let last = indices[indices.len() - 1];
            let len = indices.len();
            // O(1) heuristic: necessary but not sufficient.
            // Guard `last < first` to avoid unsigned underflow on unsorted indices.
            if last < first || last - first + 1 != len {
                return selector;
            }
            // O(n) verification: check each pair
            for i in 1..len {
                if indices[i] != indices[i - 1] + 1 {
                    return selector;
                }
            }
            // Contiguous sorted indices → Range
            let range = first..(last + 1);
            if store_len > 0 && first == 0 && last + 1 == store_len {
                Selector {
                    repr: SelectorRepr::All,
                }
            } else {
                Selector {
                    repr: SelectorRepr::Range(range),
                }
            }
        }
    }
}

/// Merge adjacent ranges in a sorted, non-overlapping sequence.
pub(crate) fn merge_adjacent_ranges(ranges: &[Range<usize>]) -> Vec<Range<usize>> {
    if ranges.is_empty() {
        return vec![];
    }
    let mut merged = vec![ranges[0].clone()];
    for r in &ranges[1..] {
        let last = merged.last_mut().expect("merged is non-empty");
        if r.start == last.end {
            last.end = r.end;
        } else {
            merged.push(r.clone());
        }
    }
    merged
}

impl Selector {
    // --- Public constructors ---

    /// Select all rows. Infallible.
    pub fn all() -> Self {
        Selector {
            repr: SelectorRepr::All,
        }
    }

    /// Select a contiguous range of rows.
    ///
    /// Returns `Error::ReversedRange` if `range.start > range.end` and
    /// `Error::StopOutOfBounds` if `range.end > store_len`.
    pub fn range(range: Range<usize>, store_len: usize) -> Result<Self> {
        Self::checked(SelectorRepr::Range(range), store_len)
    }

    /// Select rows by arbitrary indices.
    ///
    /// Returns `Error::IndexOutOfBounds` if any index `>= store_len`.
    pub fn indices(idx: impl Into<Arc<[usize]>>, store_len: usize) -> Result<Self> {
        Self::checked(SelectorRepr::Indices(idx.into()), store_len)
    }

    /// Select rows by multiple ranges, in the given order. Ranges may overlap.
    ///
    /// Returns the errors of [`Selector::range`] for any of the ranges.
    pub fn ranges(ranges: impl Into<Arc<[Range<usize>]>>, store_len: usize) -> Result<Self> {
        Self::checked(SelectorRepr::Ranges(ranges.into()), store_len)
    }

    fn checked(repr: SelectorRepr, store_len: usize) -> Result<Self> {
        let selector = Selector { repr };
        selector.validate(store_len)?;
        Ok(normalize(selector, store_len))
    }

    // --- Accessors ---

    /// True if this selector selects all rows.
    pub fn is_all(&self) -> bool {
        matches!(self.repr, SelectorRepr::All)
    }

    /// If this selector is a contiguous range, return a reference to it.
    pub fn as_range(&self) -> Option<&Range<usize>> {
        match &self.repr {
            SelectorRepr::Range(r) => Some(r),
            _ => None,
        }
    }

    /// If this selector is an index array, return a reference to it.
    pub fn as_indices(&self) -> Option<&Arc<[usize]>> {
        match &self.repr {
            SelectorRepr::Indices(idx) => Some(idx),
            _ => None,
        }
    }

    /// If this selector is a ranges array, return a reference to it.
    pub fn as_ranges(&self) -> Option<&Arc<[Range<usize>]>> {
        match &self.repr {
            SelectorRepr::Ranges(ranges) => Some(ranges),
            _ => None,
        }
    }

    /// True if this selector can be represented as ranges without
    /// materializing individual indices.
    pub(crate) fn is_range_like(&self) -> bool {
        !matches!(self.repr, SelectorRepr::Indices(_))
    }

    /// Return the ranges this selector represents.
    ///
    /// Requires `is_range_like()` — panics on `Indices`.
    /// `len` is needed to expand `All` into `0..len`.
    pub(crate) fn to_ranges(&self, len: usize) -> Vec<Range<usize>> {
        match &self.repr {
            SelectorRepr::All => {
                let range: Range<usize> = 0..len;
                vec![range]
            }
            SelectorRepr::Range(r) => vec![r.clone()],
            SelectorRepr::Ranges(ranges) => ranges.to_vec(),
            SelectorRepr::Indices(_) => {
                panic!("to_ranges called on Indices selector")
            }
        }
    }

    // --- Query ---

    /// Number of selected rows.
    pub fn len(&self, store_len: usize) -> usize {
        match &self.repr {
            SelectorRepr::All => store_len,
            SelectorRepr::Range(r) => r.len(),
            SelectorRepr::Indices(idx) => idx.len(),
            SelectorRepr::Ranges(ranges) => ranges.iter().map(|r| r.len()).sum(),
        }
    }

    pub fn is_empty(&self, store_len: usize) -> bool {
        self.len(store_len) == 0
    }

    /// Compose two selectors: apply `inner` within `self`.
    ///
    /// Returns `Error::IndexOutOfBounds` or `Error::StopOutOfBounds` if `inner`
    /// exceeds the virtual length of `self`.
    ///
    /// For example, if `self = Range(2..8)` and `inner = Range(1..3)`,
    /// the result is `Range(3..5)`.
    pub fn compose(&self, inner: &Selector, store_len: usize) -> Result<Selector> {
        inner.validate(self.len(store_len))?;
        let result = match (&self.repr, &inner.repr) {
            (SelectorRepr::All, _) => inner.clone(),
            (_, SelectorRepr::All) => self.clone(),

            // Range + Range
            (SelectorRepr::Range(outer), SelectorRepr::Range(inner)) => {
                let start = outer.start + inner.start;
                let end = outer.start + inner.end;
                Selector {
                    repr: SelectorRepr::Range(start..end),
                }
            }

            // Range + Indices
            (SelectorRepr::Range(outer), SelectorRepr::Indices(inner_idx)) => {
                let indices: Vec<usize> = inner_idx.iter().map(|&i| outer.start + i).collect();
                Selector {
                    repr: SelectorRepr::Indices(indices.into()),
                }
            }

            // Indices + Range
            (SelectorRepr::Indices(outer_idx), SelectorRepr::Range(inner)) => {
                let indices: Vec<usize> = outer_idx[inner.clone()].to_vec();
                Selector {
                    repr: SelectorRepr::Indices(indices.into()),
                }
            }

            // Indices + Indices
            (SelectorRepr::Indices(outer_idx), SelectorRepr::Indices(inner_idx)) => {
                let indices: Vec<usize> = inner_idx.iter().map(|&i| outer_idx[i]).collect();
                Selector {
                    repr: SelectorRepr::Indices(indices.into()),
                }
            }

            // Range + Ranges: offset each inner range by outer.start
            (SelectorRepr::Range(outer), SelectorRepr::Ranges(inner)) => {
                let ranges: Vec<Range<usize>> = inner
                    .iter()
                    .map(|r| (outer.start + r.start)..(outer.start + r.end))
                    .collect();
                Selector {
                    repr: SelectorRepr::Ranges(ranges.into()),
                }
            }

            // Ranges + Range: slice through virtual flat space
            (SelectorRepr::Ranges(outer), SelectorRepr::Range(inner)) => {
                let result = slice_ranges(outer, inner.start, inner.end);
                Selector {
                    repr: SelectorRepr::Ranges(result.into()),
                }
            }

            // Ranges + Indices: map each inner index through virtual space
            (SelectorRepr::Ranges(outer), SelectorRepr::Indices(inner_idx)) => {
                let indices: Vec<usize> = inner_idx
                    .iter()
                    .map(|&i| {
                        absolute_index_in_ranges(outer, i)
                            .expect("inner index within bounds of outer Ranges")
                    })
                    .collect();
                Selector {
                    repr: SelectorRepr::Indices(indices.into()),
                }
            }

            // Indices + Ranges: flatten inner to local indices, map through outer
            (SelectorRepr::Indices(outer_idx), SelectorRepr::Ranges(inner)) => {
                let indices: Vec<usize> = flatten_ranges(inner)
                    .into_iter()
                    .map(|i| outer_idx[i])
                    .collect();
                Selector {
                    repr: SelectorRepr::Indices(indices.into()),
                }
            }

            // Ranges + Ranges: slice outer by each inner range
            (SelectorRepr::Ranges(outer), SelectorRepr::Ranges(inner)) => {
                let ranges: Vec<Range<usize>> = inner
                    .iter()
                    .flat_map(|r| slice_ranges(outer, r.start, r.end))
                    .collect();
                Selector {
                    repr: SelectorRepr::Ranges(ranges.into()),
                }
            }
        };
        Ok(normalize(result, store_len))
    }

    /// Narrow this selector by applying a range within it.
    ///
    /// Returns `Error::StopOutOfBounds` if `range` exceeds the virtual
    /// length of this selector.
    pub fn slice(&self, range: Range<usize>, store_len: usize) -> Result<Selector> {
        self.compose(
            &Selector {
                repr: SelectorRepr::Range(range),
            },
            store_len,
        )
    }

    /// Iterate the absolute indices this selector represents.
    pub fn iter_indices(&self, store_len: usize) -> SelectorIndices<'_> {
        match &self.repr {
            SelectorRepr::All => SelectorIndices::All(0..store_len),
            SelectorRepr::Range(r) => SelectorIndices::Range(r.clone()),
            SelectorRepr::Indices(idx) => SelectorIndices::Indices(idx.iter().copied()),
            SelectorRepr::Ranges(ranges) => SelectorIndices::Ranges(RangesIter::new(ranges)),
        }
    }

    /// Validate that this selector is in-bounds for the given store length and
    /// that none of its ranges is reversed.
    pub fn validate(&self, store_len: usize) -> Result<()> {
        match &self.repr {
            SelectorRepr::All => Ok(()),
            SelectorRepr::Range(range) => check_range(range, store_len),
            SelectorRepr::Indices(indices) => check_indices(indices, store_len),
            SelectorRepr::Ranges(ranges) => ranges
                .iter()
                .try_for_each(|range| check_range(range, store_len)),
        }
    }

    /// Map a local index (within this selection) to an absolute store index.
    pub fn absolute_index(&self, local: usize, store_len: usize) -> Option<usize> {
        match &self.repr {
            SelectorRepr::All => {
                if local < store_len {
                    Some(local)
                } else {
                    None
                }
            }
            SelectorRepr::Range(r) => {
                if local < r.len() {
                    Some(r.start + local)
                } else {
                    None
                }
            }
            SelectorRepr::Indices(idx) => idx.get(local).copied(),
            SelectorRepr::Ranges(ranges) => absolute_index_in_ranges(ranges, local),
        }
    }

    /// Compute the inverse of composition: map `child`'s physical indices
    /// back to logical positions in `self`'s view space.
    ///
    /// The result `R` satisfies: `self.compose(&R, store_len) ≈ child`.
    ///
    /// Returns `Error::RowNotInView` if any child physical index is not selected
    /// by `self`.
    pub fn inverse_map(&self, child: &Selector, store_len: usize) -> Result<Selector> {
        match &self.repr {
            SelectorRepr::All => {
                child.validate(store_len)?;
                Ok(child.clone())
            }
            SelectorRepr::Range(parent_range) => {
                let parent_len = parent_range.len();
                match &child.repr {
                    SelectorRepr::All => {
                        check_inside(&(0..store_len), parent_range)?;
                        Ok(Selector::all())
                    }
                    SelectorRepr::Range(child_range) => {
                        check_inside(child_range, parent_range)?;
                        let result = (child_range.start - parent_range.start)
                            ..(child_range.end - parent_range.start);
                        Ok(normalize(
                            Selector {
                                repr: SelectorRepr::Range(result),
                            },
                            parent_len,
                        ))
                    }
                    SelectorRepr::Ranges(child_ranges) => {
                        for r in child_ranges.iter() {
                            check_inside(r, parent_range)?;
                        }
                        let shifted: Vec<Range<usize>> = child_ranges
                            .iter()
                            .map(|r| (r.start - parent_range.start)..(r.end - parent_range.start))
                            .collect();
                        Ok(normalize(
                            Selector {
                                repr: SelectorRepr::Ranges(shifted.into()),
                            },
                            parent_len,
                        ))
                    }
                    SelectorRepr::Indices(child_indices) => {
                        let mut logical = Vec::with_capacity(child_indices.len());
                        for &p in child_indices.iter() {
                            if p < parent_range.start || p >= parent_range.end {
                                return Err(Error::RowNotInView { row: p });
                            }
                            logical.push(p - parent_range.start);
                        }
                        Ok(normalize(
                            Selector {
                                repr: SelectorRepr::Indices(logical.into()),
                            },
                            parent_len,
                        ))
                    }
                }
            }
            SelectorRepr::Ranges(parent_ranges) => {
                let parent_len: usize = parent_ranges.iter().map(|r| r.len()).sum();
                let cumulative = cumulative_lengths(parent_ranges);
                let mut logical = Vec::new();
                for p in child.iter_indices(store_len) {
                    match physical_to_logical(parent_ranges, &cumulative, p) {
                        Some(l) => logical.push(l),
                        None => {
                            return Err(Error::RowNotInView { row: p });
                        }
                    }
                }
                Ok(normalize(
                    Selector {
                        repr: SelectorRepr::Indices(logical.into()),
                    },
                    parent_len,
                ))
            }
            SelectorRepr::Indices(parent_indices) => {
                let parent_len = parent_indices.len();
                let lookup: HashMap<usize, usize> = parent_indices
                    .iter()
                    .enumerate()
                    .map(|(logical, &physical)| (physical, logical))
                    .collect();
                let mut logical = Vec::new();
                for p in child.iter_indices(store_len) {
                    match lookup.get(&p) {
                        Some(&l) => logical.push(l),
                        None => {
                            return Err(Error::RowNotInView { row: p });
                        }
                    }
                }
                Ok(normalize(
                    Selector {
                        repr: SelectorRepr::Indices(logical.into()),
                    },
                    parent_len,
                ))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // --- Constructor tests ---

    #[test]
    fn constructor_all() {
        let sel = Selector::all();
        assert!(sel.is_all());
    }

    #[test]
    fn constructor_range_valid() {
        let sel = Selector::range(2..5, 10).expect("valid range");
        assert_eq!(sel.as_range(), Some(&(2..5)));
    }

    #[test]
    fn constructor_range_at_boundary() {
        let sel = Selector::range(0..10, 10).expect("boundary range");
        assert!(sel.is_all()); // normalizes to All
    }

    #[test]
    fn constructor_range_oob() {
        let err = Selector::range(0..11, 10).unwrap_err();
        assert_eq!(err, Error::StopOutOfBounds { stop: 11, len: 10 });
    }

    #[test]
    fn constructor_range_empty() {
        let sel = Selector::range(0..0, 10).expect("empty range");
        assert_eq!(sel.as_range(), Some(&(0..0)));
    }

    #[test]
    fn constructor_range_zero_store() {
        let sel = Selector::range(0..0, 0).expect("empty range on empty store");
        assert_eq!(sel.as_range(), Some(&(0..0)));
    }

    #[test]
    fn constructor_indices_valid() {
        let sel = Selector::indices(vec![0, 3, 7], 10).expect("valid indices");
        assert_eq!(sel.as_indices().map(|i| &**i), Some([0, 3, 7].as_slice()));
    }

    #[test]
    fn constructor_indices_oob() {
        let err = Selector::indices(vec![0, 10], 10).unwrap_err();
        assert_eq!(err, Error::IndexOutOfBounds { index: 10, len: 10 });
    }

    #[test]
    fn constructor_indices_empty() {
        let sel = Selector::indices(Vec::<usize>::new(), 10).expect("empty indices");
        assert!(sel.as_indices().expect("expected Indices").is_empty());
    }

    #[test]
    fn constructor_indices_zero_store_empty() {
        let sel = Selector::indices(Vec::<usize>::new(), 0).expect("empty indices on empty store");
        assert!(sel.as_indices().expect("expected Indices").is_empty());
    }

    #[test]
    fn constructor_indices_zero_store_nonempty() {
        let err = Selector::indices(vec![0], 0).unwrap_err();
        assert_eq!(err, Error::IndexOutOfBounds { index: 0, len: 0 });
    }

    #[test]
    fn constructor_ranges_valid() {
        let sel = Selector::ranges(vec![0..3, 5..8], 10).expect("valid ranges");
        let ranges = sel.as_ranges().expect("expected Ranges");
        assert_eq!(ranges.len(), 2);
        assert_eq!(ranges[0], 0..3);
        assert_eq!(ranges[1], 5..8);
    }

    #[test]
    fn constructor_ranges_oob() {
        let err = Selector::ranges(vec![0..3, 8..11], 10).unwrap_err();
        assert_eq!(err, Error::StopOutOfBounds { stop: 11, len: 10 });
    }

    #[test]
    fn constructor_ranges_empty() {
        let sel = Selector::ranges(Vec::<Range<usize>>::new(), 10).expect("empty ranges");
        assert!(sel.as_ranges().expect("expected Ranges").is_empty());
    }

    // --- Accessor tests ---

    #[test]
    fn accessor_is_all() {
        assert!(Selector::all().is_all());
        assert!(!Selector::range(2..5, 10).expect("valid").is_all());
    }

    #[test]
    fn accessor_as_range_returns_none_for_all() {
        assert!(Selector::all().as_range().is_none());
    }

    #[test]
    fn accessor_as_indices_returns_none_for_range() {
        let sel = Selector::range(2..5, 10).expect("valid");
        assert!(sel.as_indices().is_none());
    }

    // --- Normalize tests ---

    #[test]
    fn normalize_range_full_coverage_becomes_all() {
        let sel = normalize(
            Selector {
                repr: SelectorRepr::Range(0..10),
            },
            10,
        );
        assert!(matches!(sel.repr, SelectorRepr::All));
    }

    #[test]
    fn normalize_range_partial_stays_range() {
        let sel = normalize(
            Selector {
                repr: SelectorRepr::Range(2..8),
            },
            10,
        );
        match sel.repr {
            SelectorRepr::Range(r) => assert_eq!(r, 2..8),
            other => panic!("expected Range, got {other:?}"),
        }
    }

    #[test]
    fn normalize_single_ranges_becomes_range() {
        let ranges: Vec<std::ops::Range<usize>> = std::iter::once(3..7).collect();
        let sel = normalize(
            Selector {
                repr: SelectorRepr::Ranges(ranges.into()),
            },
            10,
        );
        match sel.repr {
            SelectorRepr::Range(r) => assert_eq!(r, 3..7),
            other => panic!("expected Range, got {other:?}"),
        }
    }

    #[test]
    fn normalize_single_ranges_full_coverage_becomes_all() {
        let ranges: Vec<std::ops::Range<usize>> = std::iter::once(0..10).collect();
        let sel = normalize(
            Selector {
                repr: SelectorRepr::Ranges(ranges.into()),
            },
            10,
        );
        assert!(matches!(sel.repr, SelectorRepr::All));
    }

    #[test]
    fn normalize_adjacent_ranges_merge() {
        let sel = normalize(
            Selector {
                repr: SelectorRepr::Ranges(vec![0..3, 3..5, 5..8].into()),
            },
            10,
        );
        match sel.repr {
            SelectorRepr::Range(r) => assert_eq!(r, 0..8),
            other => panic!("expected Range, got {other:?}"),
        }
    }

    #[test]
    fn normalize_adjacent_ranges_partial_merge() {
        let sel = normalize(
            Selector {
                repr: SelectorRepr::Ranges(vec![0..3, 3..5, 8..10].into()),
            },
            10,
        );
        match sel.repr {
            SelectorRepr::Ranges(ranges) => {
                assert_eq!(ranges.len(), 2);
                assert_eq!(ranges[0], 0..5);
                assert_eq!(ranges[1], 8..10);
            }
            other => panic!("expected Ranges, got {other:?}"),
        }
    }

    #[test]
    fn normalize_adjacent_ranges_full_merge_becomes_all() {
        let sel = normalize(
            Selector {
                repr: SelectorRepr::Ranges(vec![0..3, 3..7, 7..10].into()),
            },
            10,
        );
        assert!(matches!(sel.repr, SelectorRepr::All));
    }

    #[test]
    fn normalize_non_adjacent_ranges_stay() {
        let sel = normalize(
            Selector {
                repr: SelectorRepr::Ranges(vec![0..3, 5..8].into()),
            },
            10,
        );
        match sel.repr {
            SelectorRepr::Ranges(ranges) => {
                assert_eq!(ranges.len(), 2);
                assert_eq!(ranges[0], 0..3);
                assert_eq!(ranges[1], 5..8);
            }
            other => panic!("expected Ranges, got {other:?}"),
        }
    }

    #[test]
    fn normalize_empty_ranges_stays() {
        let sel = normalize(
            Selector {
                repr: SelectorRepr::Ranges(vec![].into()),
            },
            10,
        );
        match sel.repr {
            SelectorRepr::Ranges(r) => assert!(r.is_empty()),
            other => panic!("expected empty Ranges, got {other:?}"),
        }
    }

    #[test]
    fn normalize_contiguous_indices_becomes_range() {
        let sel = normalize(
            Selector {
                repr: SelectorRepr::Indices(vec![3, 4, 5, 6].into()),
            },
            10,
        );
        match sel.repr {
            SelectorRepr::Range(r) => assert_eq!(r, 3..7),
            other => panic!("expected Range, got {other:?}"),
        }
    }

    #[test]
    fn normalize_contiguous_indices_full_coverage_becomes_all() {
        let sel = normalize(
            Selector {
                repr: SelectorRepr::Indices(vec![0, 1, 2, 3, 4].into()),
            },
            5,
        );
        assert!(matches!(sel.repr, SelectorRepr::All));
    }

    #[test]
    fn normalize_non_contiguous_indices_stay() {
        let sel = normalize(
            Selector {
                repr: SelectorRepr::Indices(vec![0, 2, 4].into()),
            },
            10,
        );
        match sel.repr {
            SelectorRepr::Indices(idx) => assert_eq!(&*idx, &[0, 2, 4]),
            other => panic!("expected Indices, got {other:?}"),
        }
    }

    #[test]
    fn normalize_unsorted_indices_stay() {
        let sel = normalize(
            Selector {
                repr: SelectorRepr::Indices(vec![3, 1, 2].into()),
            },
            10,
        );
        match sel.repr {
            SelectorRepr::Indices(idx) => assert_eq!(&*idx, &[3, 1, 2]),
            other => panic!("expected Indices, got {other:?}"),
        }
    }

    #[test]
    fn normalize_duplicate_indices_stay() {
        let sel = normalize(
            Selector {
                repr: SelectorRepr::Indices(vec![1, 1, 2, 2].into()),
            },
            10,
        );
        match sel.repr {
            SelectorRepr::Indices(idx) => assert_eq!(&*idx, &[1, 1, 2, 2]),
            other => panic!("expected Indices, got {other:?}"),
        }
    }

    #[test]
    fn normalize_empty_indices_stay() {
        let sel = normalize(
            Selector {
                repr: SelectorRepr::Indices(vec![].into()),
            },
            10,
        );
        match sel.repr {
            SelectorRepr::Indices(idx) => assert!(idx.is_empty()),
            other => panic!("expected empty Indices, got {other:?}"),
        }
    }

    #[test]
    fn normalize_empty_range_stays() {
        let sel = normalize(
            Selector {
                repr: SelectorRepr::Range(0..0),
            },
            10,
        );
        match sel.repr {
            SelectorRepr::Range(r) => assert_eq!(r, 0..0),
            other => panic!("expected Range(0..0), got {other:?}"),
        }
    }

    #[test]
    fn normalize_empty_store_range_stays() {
        let sel = normalize(
            Selector {
                repr: SelectorRepr::Range(0..0),
            },
            0,
        );
        match sel.repr {
            SelectorRepr::Range(r) => assert_eq!(r, 0..0),
            other => panic!("expected Range(0..0), got {other:?}"),
        }
    }

    #[test]
    fn normalize_all_stays_all() {
        let sel = normalize(
            Selector {
                repr: SelectorRepr::All,
            },
            10,
        );
        assert!(matches!(sel.repr, SelectorRepr::All));
    }

    #[test]
    fn normalize_heuristic_rejects_false_positive() {
        // [0, 3, 2]: len=3, but last < first so guard catches it
        let sel = normalize(
            Selector {
                repr: SelectorRepr::Indices(vec![0, 3, 2].into()),
            },
            10,
        );
        match sel.repr {
            SelectorRepr::Indices(idx) => assert_eq!(&*idx, &[0, 3, 2]),
            other => panic!("expected Indices, got {other:?}"),
        }
    }

    // --- Compose validation tests ---

    #[test]
    fn compose_rejects_inner_range_exceeding_outer() {
        let outer = Selector {
            repr: SelectorRepr::Range(2..8),
        }; // virtual len 6
        let inner = Selector {
            repr: SelectorRepr::Range(0..7),
        }; // 7 > 6
        let err = outer.compose(&inner, 100).unwrap_err();
        assert_eq!(err, Error::StopOutOfBounds { stop: 7, len: 6 });
    }

    #[test]
    fn compose_rejects_inner_indices_exceeding_outer() {
        let outer = Selector {
            repr: SelectorRepr::Range(2..8),
        }; // virtual len 6
        let inner = Selector {
            repr: SelectorRepr::Indices(vec![0, 6].into()),
        }; // 6 >= 6
        let err = outer.compose(&inner, 100).unwrap_err();
        assert_eq!(err, Error::IndexOutOfBounds { index: 6, len: 6 });
    }

    #[test]
    fn compose_rejects_inner_ranges_exceeding_outer() {
        let outer = Selector {
            repr: SelectorRepr::Indices(vec![10, 20, 30].into()),
        }; // virtual len 3
        let inner = Selector {
            repr: SelectorRepr::Ranges(vec![0..2, 2..4].into()),
        }; // end 4 > 3
        let err = outer.compose(&inner, 100).unwrap_err();
        assert_eq!(err, Error::StopOutOfBounds { stop: 4, len: 3 });
    }

    #[test]
    fn compose_accepts_inner_at_boundary() {
        let outer = Selector {
            repr: SelectorRepr::Range(2..8),
        }; // virtual len 6
        let inner = Selector {
            repr: SelectorRepr::Range(0..6),
        }; // exactly at boundary
        let result = outer.compose(&inner, 100).expect("should succeed");
        assert_eq!(result.as_range(), Some(&(2..8)));
    }

    #[test]
    fn normalize_single_index_becomes_range() {
        let sel = normalize(
            Selector {
                repr: SelectorRepr::Indices(vec![5].into()),
            },
            10,
        );
        match sel.repr {
            SelectorRepr::Range(r) => assert_eq!(r, 5..6),
            other => panic!("expected Range, got {other:?}"),
        }
    }

    #[test]
    fn inverse_map_all_parent_range_child() {
        let parent = Selector::all();
        let child = Selector::range(20..50, 100).expect("valid");
        let result = parent.inverse_map(&child, 100).expect("should succeed");
        assert_eq!(result.as_range(), Some(&(20..50)));
    }

    #[test]
    fn inverse_map_all_parent_all_child() {
        let parent = Selector::all();
        let child = Selector::all();
        let result = parent.inverse_map(&child, 100).expect("should succeed");
        assert!(result.is_all());
    }

    #[test]
    fn inverse_map_range_parent_range_child() {
        // Parent Range(100..200), child Range(120..150) → Range(20..50)
        let parent = Selector {
            repr: SelectorRepr::Range(100..200),
        };
        let child = Selector {
            repr: SelectorRepr::Range(120..150),
        };
        let result = parent.inverse_map(&child, 500).expect("should succeed");
        assert_eq!(result.as_range(), Some(&(20..50)));
    }

    #[test]
    fn inverse_map_range_parent_indices_child() {
        let parent = Selector {
            repr: SelectorRepr::Range(100..200),
        };
        let child = Selector {
            repr: SelectorRepr::Indices(vec![105, 110, 150].into()),
        };
        let result = parent.inverse_map(&child, 500).expect("should succeed");
        let idx = result.as_indices().expect("expected Indices");
        assert_eq!(&**idx, &[5, 10, 50]);
    }

    #[test]
    fn inverse_map_range_parent_ranges_child() {
        let parent = Selector {
            repr: SelectorRepr::Range(100..200),
        };
        let child = Selector {
            repr: SelectorRepr::Ranges(vec![110..130, 170..190].into()),
        };
        let result = parent.inverse_map(&child, 500).expect("should succeed");
        let ranges = result.as_ranges().expect("expected Ranges");
        assert_eq!(ranges.len(), 2);
        assert_eq!(ranges[0], 10..30);
        assert_eq!(ranges[1], 70..90);
    }

    #[test]
    fn inverse_map_range_parent_child_below_start() {
        let parent = Selector {
            repr: SelectorRepr::Range(100..200),
        };
        let child = Selector {
            repr: SelectorRepr::Range(80..120),
        };
        let err = parent.inverse_map(&child, 500).unwrap_err();
        assert!(matches!(err, Error::RowNotInView { .. }));
    }

    #[test]
    fn inverse_map_range_parent_child_above_end() {
        let parent = Selector {
            repr: SelectorRepr::Range(100..200),
        };
        let child = Selector {
            repr: SelectorRepr::Range(190..210),
        };
        let err = parent.inverse_map(&child, 500).unwrap_err();
        assert!(matches!(err, Error::RowNotInView { .. }));
    }

    #[test]
    fn inverse_map_range_parent_all_child_errors() {
        // Parent Range(100..200), child All over store of 500 → error
        let parent = Selector {
            repr: SelectorRepr::Range(100..200),
        };
        let child = Selector::all();
        let err = parent.inverse_map(&child, 500).unwrap_err();
        assert!(matches!(err, Error::RowNotInView { .. }));
    }

    #[test]
    fn inverse_map_ranges_parent_range_child() {
        // Parent Ranges([0..50, 100..150]), child Range(110..130) → Range(60..80)
        let parent = Selector {
            repr: SelectorRepr::Ranges(vec![0..50, 100..150].into()),
        };
        let child = Selector {
            repr: SelectorRepr::Range(110..130),
        };
        let result = parent.inverse_map(&child, 500).expect("should succeed");
        assert_eq!(result.as_range(), Some(&(60..80)));
    }

    #[test]
    fn inverse_map_ranges_parent_ranges_child() {
        // Parent Ranges([0..50, 100..150]), child Ranges([20..30, 110..120])
        // Logical indices: [20,21,...,29, 60,61,...,69]
        // normalize only collapses single contiguous runs → stays Indices
        let parent = Selector {
            repr: SelectorRepr::Ranges(vec![0..50, 100..150].into()),
        };
        let child = Selector {
            repr: SelectorRepr::Ranges(vec![20..30, 110..120].into()),
        };
        let result = parent.inverse_map(&child, 500).expect("should succeed");
        let idx = result.as_indices().expect("expected Indices");
        let expected: Vec<usize> = (20..30).chain(60..70).collect();
        assert_eq!(&**idx, &expected[..]);
    }

    #[test]
    fn inverse_map_ranges_parent_indices_child() {
        let parent = Selector {
            repr: SelectorRepr::Ranges(vec![0..50, 100..150].into()),
        };
        let child = Selector {
            repr: SelectorRepr::Indices(vec![25, 110].into()),
        };
        let result = parent.inverse_map(&child, 500).expect("should succeed");
        let idx = result.as_indices().expect("expected Indices");
        assert_eq!(&**idx, &[25, 60]);
    }

    #[test]
    fn inverse_map_ranges_parent_gap_error() {
        // Index 75 falls in the gap between ranges
        let parent = Selector {
            repr: SelectorRepr::Ranges(vec![0..50, 100..150].into()),
        };
        let child = Selector {
            repr: SelectorRepr::Indices(vec![75].into()),
        };
        let err = parent.inverse_map(&child, 500).unwrap_err();
        assert!(matches!(err, Error::RowNotInView { .. }));
    }

    #[test]
    fn inverse_map_indices_parent_subset_child() {
        // Parent Indices([10, 20, 30, 40]), child Indices([20, 40]) → Indices([1, 3])
        let parent = Selector {
            repr: SelectorRepr::Indices(vec![10, 20, 30, 40].into()),
        };
        let child = Selector {
            repr: SelectorRepr::Indices(vec![20, 40].into()),
        };
        let result = parent.inverse_map(&child, 500).expect("should succeed");
        let idx = result.as_indices().expect("expected Indices");
        assert_eq!(&**idx, &[1, 3]);
    }

    #[test]
    fn inverse_map_indices_parent_range_child() {
        // Parent Indices([10, 20, 30, 40]), child Range(10..31)
        // child selects 10,11,...,30 — 10 → logical 0, 11 → not in parent → error
        let parent = Selector {
            repr: SelectorRepr::Indices(vec![10, 20, 30, 40].into()),
        };
        let child = Selector {
            repr: SelectorRepr::Range(10..31),
        };
        let err = parent.inverse_map(&child, 500).unwrap_err();
        assert!(matches!(err, Error::RowNotInView { .. }));
    }

    #[test]
    fn inverse_map_indices_parent_contiguous_child() {
        // Parent Indices([10, 20, 30, 40]), child Indices([10, 20, 30, 40])
        // → Indices([0, 1, 2, 3]) → normalizes to All (parent_len=4)
        let parent = Selector {
            repr: SelectorRepr::Indices(vec![10, 20, 30, 40].into()),
        };
        let child = Selector {
            repr: SelectorRepr::Indices(vec![10, 20, 30, 40].into()),
        };
        let result = parent.inverse_map(&child, 500).expect("should succeed");
        assert!(result.is_all());
    }

    #[test]
    fn inverse_map_indices_parent_missing_child_error() {
        let parent = Selector {
            repr: SelectorRepr::Indices(vec![10, 20, 30, 40].into()),
        };
        let child = Selector {
            repr: SelectorRepr::Indices(vec![15].into()),
        };
        let err = parent.inverse_map(&child, 500).unwrap_err();
        assert!(matches!(err, Error::RowNotInView { .. }));
    }

    // --- is_range_like / to_ranges tests ---

    #[test]
    fn is_range_like_all() {
        assert!(Selector::all().is_range_like());
    }

    #[test]
    fn is_range_like_range() {
        let sel = Selector::range(2..5, 10).expect("valid");
        assert!(sel.is_range_like());
    }

    #[test]
    fn is_range_like_ranges() {
        let sel = Selector::ranges(vec![0..3, 5..8], 10).expect("valid");
        assert!(sel.is_range_like());
    }

    #[test]
    fn is_range_like_indices_false() {
        let sel = Selector::indices(vec![0, 3, 7], 10).expect("valid");
        assert!(!sel.is_range_like());
    }

    #[test]
    fn to_ranges_all() {
        let sel = Selector::all();
        assert_eq!(sel.to_ranges(10), vec![0..10]);
    }

    #[test]
    fn to_ranges_range() {
        let sel = Selector::range(3..7, 10).expect("valid");
        assert_eq!(sel.to_ranges(10), vec![3..7]);
    }

    #[test]
    fn to_ranges_ranges() {
        let sel = Selector::ranges(vec![0..3, 5..8], 10).expect("valid");
        assert_eq!(sel.to_ranges(10), vec![0..3, 5..8]);
    }

    #[test]
    fn compose_ranges_ranges_preserves_ranges() {
        // Outer: Ranges([100..150, 200..250]) — 100 logical positions
        // Inner: Ranges([10..20, 60..70])
        //   10..20 maps within first outer range → 110..120
        //   60..70 maps within second outer range → 210..220
        // Result should be Ranges([110..120, 210..220]), not Indices.
        let outer = Selector {
            repr: SelectorRepr::Ranges(vec![100..150, 200..250].into()),
        };
        let inner = Selector {
            repr: SelectorRepr::Ranges(vec![10..20, 60..70].into()),
        };
        let result = outer.compose(&inner, 500).expect("should succeed");
        let ranges = result.as_ranges().expect("expected Ranges, not Indices");
        assert_eq!(ranges.len(), 2);
        assert_eq!(ranges[0], 110..120);
        assert_eq!(ranges[1], 210..220);
    }

    #[test]
    fn compose_ranges_ranges_inner_spans_gap() {
        // Inner range spans a gap between outer ranges — gets split.
        // Outer: Ranges([0..10, 20..30]) — 20 logical positions
        // Inner: Ranges([5..15]) — logical 5..14
        //   5..9 maps within first range → 5..10
        //   10..14 maps within second range → 20..25
        // Result: Ranges([5..10, 20..25])
        let outer = Selector {
            repr: SelectorRepr::Ranges(vec![0..10, 20..30].into()),
        };
        let inner_ranges: Vec<std::ops::Range<usize>> = std::iter::once(5..15).collect();
        let inner = Selector {
            repr: SelectorRepr::Ranges(inner_ranges.into()),
        };
        let result = outer.compose(&inner, 500).expect("should succeed");
        let ranges = result.as_ranges().expect("expected Ranges");
        assert_eq!(ranges.len(), 2);
        assert_eq!(ranges[0], 5..10);
        assert_eq!(ranges[1], 20..25);
    }
}
