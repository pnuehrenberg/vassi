use columnar_store::{ColumnKey, DiscreteScalar};

use crate::error::Result;
use crate::ops::helpers::{build_table_with_replaced_intervals, extract_group_keys};
use crate::table::IntervalTable;
use crate::types::{IntervalBound, MergeCondition};

/// Build the deduplicated list of effective group columns from group_by + condition.
fn effective_group_cols(
    group_by: &[ColumnKey],
    condition: &Option<MergeCondition>,
) -> Vec<ColumnKey> {
    let mut cols: Vec<ColumnKey> = group_by.to_vec();
    if let Some(MergeCondition::Equal(cond_cols)) = condition {
        for col in cond_cols {
            if !cols.contains(col) {
                cols.push(col.clone());
            }
        }
    }
    cols
}

/// A finalized merged segment.
struct Segment<V> {
    start: V,
    stop: V,
    first_row: usize,
}

/// Perform the geometric merge: single-pass scan over sorted data.
fn geometric_merge<S: IntervalBound>(
    starts: &[S::Value],
    stops: &[S::Value],
    group_keys: &[Vec<DiscreteScalar>],
) -> Vec<Segment<S::Value>> {
    let n = starts.len();
    if n == 0 {
        return Vec::new();
    }

    let mut segments: Vec<Segment<S::Value>> = Vec::new();

    // State for the current segment
    let mut seg_start = starts[0];
    let mut cum_max_stop = stops[0];
    let mut seg_first_row: usize = 0;
    let mut current_group_key = &group_keys[0];

    for i in 1..n {
        let is_new_group = group_keys[i] != *current_group_key;
        let is_gap = !is_new_group && S::is_gap(starts[i], cum_max_stop);
        let is_new_segment = is_new_group || is_gap;

        if is_new_segment {
            // Finalize current segment
            segments.push(Segment {
                start: seg_start,
                stop: cum_max_stop,
                first_row: seg_first_row,
            });

            // Start new segment
            seg_start = starts[i];
            cum_max_stop = stops[i];
            seg_first_row = i;
            current_group_key = &group_keys[i];
        } else {
            // Continue current segment: track cumulative max stop
            if stops[i] > cum_max_stop {
                cum_max_stop = stops[i];
            }
        }
    }

    // Finalize last segment
    segments.push(Segment {
        start: seg_start,
        stop: cum_max_stop,
        first_row: seg_first_row,
    });

    segments
}

/// Build the output IntervalTable from merged segments.
fn build_output<S: IntervalBound>(
    sorted_view: &columnar_store::CollectionView,
    segments: &[Segment<S::Value>],
) -> Result<IntervalTable<S>> {
    let indices: Vec<usize> = segments.iter().map(|seg| seg.first_row).collect();
    let starts: Vec<S::Value> = segments.iter().map(|seg| seg.start).collect();
    let stops: Vec<S::Value> = segments.iter().map(|seg| seg.stop).collect();

    build_table_with_replaced_intervals::<S>(sorted_view, &indices, starts, stops)
}

/// Implementation of the merge operation.
pub(crate) fn merge_impl<S: IntervalBound>(
    table: &IntervalTable<S>,
    group_by: &[ColumnKey],
    condition: Option<MergeCondition>,
) -> Result<IntervalTable<S>> {
    // Build effective group columns and validate they exist before empty check
    let merge_group_cols = effective_group_cols(group_by, &condition);
    crate::ops::helpers::validate_group_columns(table.view(), &merge_group_cols)?;

    // Empty -> return as-is (after validation)
    if table.is_empty() {
        return Ok(IntervalTable::from_view_unchecked(table.view().clone()));
    }

    // Sort by merge_group_cols ++ [start]
    let sorted = if merge_group_cols.is_empty() {
        crate::ops::sort::sort_by_start_impl(table)?
    } else {
        crate::ops::sort::sort_grouped_impl(table, &merge_group_cols)?
    };

    let view = sorted.view();
    let starts = S::start(view)?;
    let stops = S::stop(view)?;
    let group_keys = extract_group_keys(view, &merge_group_cols)?;

    let segments = geometric_merge::<S>(&starts, &stops, &group_keys);

    build_output::<S>(view, &segments)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn effective_group_cols_none() {
        let cols = effective_group_cols(&[ColumnKey::new("g")], &None);
        assert_eq!(cols, vec![ColumnKey::new("g")]);
    }

    #[test]
    fn effective_group_cols_equal_extends() {
        let cols = effective_group_cols(
            &[ColumnKey::new("g")],
            &Some(MergeCondition::Equal(vec![ColumnKey::new("id")])),
        );
        assert_eq!(cols, vec![ColumnKey::new("g"), ColumnKey::new("id")]);
    }

    #[test]
    fn effective_group_cols_deduplicates() {
        let cols = effective_group_cols(
            &[ColumnKey::new("g")],
            &Some(MergeCondition::Equal(vec![ColumnKey::new("g")])),
        );
        assert_eq!(cols, vec![ColumnKey::new("g")]);
    }

    #[test]
    fn geometric_merge_empty() {
        let segments = geometric_merge::<crate::types::Integer>(&[], &[], &[]);
        assert!(segments.is_empty());
    }

    #[test]
    fn geometric_merge_single() {
        let group_keys = vec![vec![]];
        let segments = geometric_merge::<crate::types::Integer>(&[0], &[5], &group_keys);
        assert_eq!(segments.len(), 1);
        assert_eq!(segments[0].start, 0);
        assert_eq!(segments[0].stop, 5);
    }

    #[test]
    fn geometric_merge_adjacent_integer() {
        let group_keys = vec![vec![], vec![]];
        let segments = geometric_merge::<crate::types::Integer>(&[0, 6], &[5, 10], &group_keys);
        // 6 == 5 + 1, so adjacent -> merge
        assert_eq!(segments.len(), 1);
        assert_eq!(segments[0].start, 0);
        assert_eq!(segments[0].stop, 10);
    }

    #[test]
    fn geometric_merge_gap_integer() {
        let group_keys = vec![vec![], vec![]];
        let segments = geometric_merge::<crate::types::Integer>(&[0, 7], &[5, 10], &group_keys);
        // 7 > 5 + 1, so gap -> two segments
        assert_eq!(segments.len(), 2);
    }

    #[test]
    fn geometric_merge_group_boundary() {
        let gk = |v: i64| vec![DiscreteScalar::I64(v)];
        let group_keys = vec![gk(1), gk(1), gk(2)];
        let segments =
            geometric_merge::<crate::types::Integer>(&[0, 6, 0], &[5, 10, 3], &group_keys);
        // First two same group, adjacent -> merge. Third is new group.
        assert_eq!(segments.len(), 2);
        assert_eq!(segments[0].start, 0);
        assert_eq!(segments[0].stop, 10);
        assert_eq!(segments[1].start, 0);
        assert_eq!(segments[1].stop, 3);
    }
}
