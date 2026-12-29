use std::cmp::Ordering;
use std::collections::HashMap;

use rayon::prelude::*;

use columnar_store::{
    ColumnBuffer, ColumnKey, ColumnWriter, DType, DiscreteScalar, F64, I64, TypedKey,
};
use ndarray::IxDyn;

use crate::error::{Error, Result};
use crate::ops::helpers::{
    build_table_with_replaced_intervals, copy_columns_filtered, validate_group_columns,
    validate_scalar_columns,
};
use crate::ops::merge::merge_impl;
use crate::table::{IntervalTable, START_KEY, STOP_KEY};
use crate::types::{Integer, IntervalBound, MergeCondition, PriorityOrder};

/// Compute unique sorted boundary points from interval start/stop arrays.
///
/// Boundaries are the cut points that subdivide the timeline.
/// Each interval contributes `start[i]` and `stop[i] + 1` (exclusive end).
pub(crate) fn compute_boundaries(starts: &[i64], stops: &[i64]) -> Vec<i64> {
    let mut boundaries = Vec::with_capacity(2 * starts.len());
    for i in 0..starts.len() {
        boundaries.push(starts[i]);
        boundaries.push(stops[i] + 1);
    }
    boundaries.sort_unstable();
    boundaries.dedup();
    boundaries
}

/// Map each interval to its segment range in the boundaries array.
///
/// Returns `(seg_start, seg_stop)` pairs where the interval covers
/// segments `seg_start..seg_stop` (half-open range).
/// Uses binary search (`partition_point`) for O(N log B) mapping.
pub(crate) fn map_segments(
    starts: &[i64],
    stops: &[i64],
    boundaries: &[i64],
) -> Vec<(usize, usize)> {
    let mut segments = Vec::with_capacity(starts.len());
    for i in 0..starts.len() {
        let seg_start = boundaries.partition_point(|&b| b < starts[i]);
        let seg_stop = boundaries.partition_point(|&b| b < stops[i] + 1);
        segments.push((seg_start, seg_stop));
    }
    segments
}

/// Priority values extracted from a numeric column.
enum Priority {
    I64(Vec<i64>),
    F64(Vec<f64>),
}

impl Priority {
    /// Compare priority at row `a` vs row `b`, returning Ordering.
    /// For PriorityOrder::Lower, the ordering is reversed.
    fn cmp_at(&self, a: usize, b: usize, order: PriorityOrder) -> Ordering {
        let raw = match self {
            Priority::I64(v) => v[a].cmp(&v[b]),
            Priority::F64(v) => v[a].partial_cmp(&v[b]).unwrap_or(Ordering::Equal),
        };
        match order {
            PriorityOrder::Higher => raw,
            PriorityOrder::Lower => raw.reverse(),
        }
    }
}

/// Extract priority values from an I64 or F64 column. NaN has no rank and is an
/// error.
fn extract_priority(
    view: &columnar_store::CollectionView,
    priority_col: &ColumnKey,
) -> Result<Priority> {
    let name = priority_col.as_str();
    match view.schema().dtype_for(priority_col)? {
        DType::I64 => Ok(Priority::I64(
            view.column_values(&TypedKey::<I64>::new(name))?,
        )),
        DType::F64 => {
            let values = view.column_values(&TypedKey::<F64>::new(name))?;
            match values.iter().position(|value| value.is_nan()) {
                Some(row) => Err(Error::NaNPriority {
                    column: priority_col.clone(),
                    row,
                }),
                None => Ok(Priority::F64(values)),
            }
        }
        DType::Categorical(_) => Err(Error::InvalidPriorityColumn(priority_col.clone())),
    }
}

/// Explode intervals into segments and select winner per (segment, group).
///
/// For each `(seg_idx, group_key)` pair, keeps the row with the best priority
/// (highest for `Higher`, lowest for `Lower`). Ties break by last row wins.
///
/// Returns `(seg_idx, group_key, winner_row_idx)` tuples, unsorted.
fn select_winners(
    segment_ranges: &[(usize, usize)],
    group_keys: &[Vec<DiscreteScalar>],
    priority: &Priority,
    priority_order: PriorityOrder,
) -> Vec<(usize, Vec<DiscreteScalar>, usize)> {
    // Key: (seg_idx, group_key), Value: winner_row_idx
    let mut winners: HashMap<(usize, &Vec<DiscreteScalar>), usize> = HashMap::new();

    for (i, &(seg_start, seg_stop)) in segment_ranges.iter().enumerate() {
        let gk = &group_keys[i];
        for seg_idx in seg_start..seg_stop {
            let key = (seg_idx, gk);
            winners
                .entry(key)
                .and_modify(|best_i| {
                    let cmp = priority.cmp_at(i, *best_i, priority_order);
                    if cmp == Ordering::Greater || (cmp == Ordering::Equal && i > *best_i) {
                        *best_i = i;
                    }
                })
                .or_insert(i);
        }
    }

    winners
        .into_iter()
        .map(|((seg_idx, gk), winner)| (seg_idx, gk.clone(), winner))
        .collect()
}

/// Resolve overlapping intervals for a single group (no group_by partitioning).
///
/// Assumes the input table contains data from exactly one group, and at least
/// one row.
/// Used internally by `resolve_impl` for per-group processing.
pub(crate) fn resolve_single_group(
    table: &IntervalTable<Integer>,
    priority_col: &ColumnKey,
    priority_order: PriorityOrder,
    drop_partial: bool,
) -> Result<IntervalTable<Integer>> {
    let priority = extract_priority(table.view(), priority_col)?;
    let starts = Integer::start(table.view())?;
    let stops = Integer::stop(table.view())?;

    // Single group — all rows have the same (empty) group key
    let n = starts.len();
    let group_keys: Vec<Vec<DiscreteScalar>> = vec![vec![]; n];

    let boundaries = compute_boundaries(&starts, &stops);
    let segment_ranges = map_segments(&starts, &stops, &boundaries);

    let mut winners = select_winners(&segment_ranges, &group_keys, &priority, priority_order);
    winners.sort_by(|a, b| a.1.cmp(&b.1).then(a.0.cmp(&b.0)));

    let winner_rows: Vec<usize> = winners.iter().map(|w| w.2).collect();
    let new_starts: Vec<i64> = winners.iter().map(|w| boundaries[w.0]).collect();
    let new_stops: Vec<i64> = winners.iter().map(|w| boundaries[w.0 + 1] - 1).collect();

    let winners_table = build_table_with_replaced_intervals::<Integer>(
        table.view(),
        &winner_rows,
        new_starts,
        new_stops,
    )?;

    // F64 proxy handling
    let schema = winners_table.view().schema().clone();
    let f64_cols: Vec<ColumnKey> = schema
        .keys
        .iter()
        .filter(|k| {
            k.as_str() != START_KEY
                && k.as_str() != STOP_KEY
                && schema.dtype_for(k).ok() == Some(&DType::F64)
        })
        .cloned()
        .collect();

    let has_f64 = !f64_cols.is_empty();
    let mut cols_to_match: Vec<ColumnKey> = Vec::new();
    for key in &schema.keys {
        if key.as_str() == START_KEY || key.as_str() == STOP_KEY {
            continue;
        }
        if f64_cols.contains(key) {
            cols_to_match.push(ColumnKey::new(format!(
                "{}{}",
                F64_PROXY_PREFIX,
                key.as_str()
            )));
        } else {
            cols_to_match.push(key.clone());
        }
    }

    let merge_table = if has_f64 {
        add_f64_proxy_columns(&winners_table, &f64_cols)?
    } else {
        winners_table
    };

    if drop_partial {
        resolve_drop_partial(
            table,
            &merge_table,
            &winner_rows,
            &starts,
            &stops,
            &[], // no group_by within a single group
            Some(MergeCondition::Equal(cols_to_match)),
        )
    } else {
        let merged = merge_impl(
            &merge_table,
            &[], // no group_by within a single group
            Some(MergeCondition::Equal(cols_to_match)),
        )?;
        if has_f64 {
            strip_proxy_columns(&merged)
        } else {
            Ok(merged)
        }
    }
}

/// Main resolve implementation.
///
/// Resolves overlapping intervals by selecting a winner per segment
/// based on priority. Adjacent winner segments with identical metadata
/// are merged back together.
pub(crate) fn resolve_impl(
    table: &IntervalTable<Integer>,
    priority_col: &ColumnKey,
    priority_order: PriorityOrder,
    group_by: &[ColumnKey],
    drop_partial: bool,
) -> Result<IntervalTable<Integer>> {
    // Validate upfront — fail fast on bad columns, even for empty tables
    extract_priority(table.view(), priority_col)?;
    validate_group_columns(table.view(), group_by)?;
    validate_scalar_columns(table.view())?;

    if table.is_empty() {
        return Ok(IntervalTable::from_view_unchecked(table.view().clone()));
    }

    if group_by.is_empty() {
        return resolve_single_group(table, priority_col, priority_order, drop_partial);
    }

    // Partition by group_by columns (zero-copy sub-tables)
    let partitions = table.partition_by(group_by)?;

    // Each partition processes independently — par_iter collects all Results,
    // then we check errors sequentially (errors are rare since validation is upfront)
    let results: Vec<Result<IntervalTable<Integer>>> = partitions
        .par_iter()
        .map(|(_gk, sub_table)| {
            resolve_single_group(sub_table, priority_col, priority_order, drop_partial)
        })
        .collect();

    let tables = results.into_iter().collect::<Result<Vec<_>>>()?;
    if tables.len() == 1 {
        return Ok(tables.into_iter().next().expect("checked non-empty"));
    }

    // Concatenate all group results
    let table_refs: Vec<&IntervalTable<Integer>> = tables.iter().collect();
    IntervalTable::concatenate(&table_refs)
}

/// Prefix for proxy i64 columns created from F64 columns.
const F64_PROXY_PREFIX: &str = "_f64bits_";

/// Column name for tracking original row indices in the drop_partial path.
const ORIG_IDX_KEY: &str = "_orig_idx";

/// Add i64 bit-pattern proxy columns for each F64 column.
///
/// The merge operation only supports discrete column types (I64, Categorical).
/// This adds proxy columns named `_f64bits_<original>` with the bit-pattern of
/// each f64 value, allowing merge equality conditions to distinguish different
/// float values.
fn add_f64_proxy_columns(
    table: &IntervalTable<Integer>,
    f64_cols: &[ColumnKey],
) -> Result<IntervalTable<Integer>> {
    let mut result = table.clone();
    for key in f64_cols {
        let f64_vals: Vec<f64> = result.column_values(&TypedKey::<F64>::new(key.as_str()))?;
        let bits: Vec<i64> = f64_vals.iter().map(|v| v.to_bits() as i64).collect();
        let proxy_name = format!("{}{}", F64_PROXY_PREFIX, key.as_str());
        let n = bits.len();
        result = result.with_column(
            &proxy_name,
            ColumnBuffer::from_vec(bits).into_column(IxDyn(&[n]))?,
        )?;
    }
    Ok(result)
}

/// Remove proxy columns and return a clean table.
///
/// Rebuilds the table without `_f64bits_*` proxy columns by constructing
/// a new IntervalTable with only the original columns.
fn strip_proxy_columns(merged: &IntervalTable<Integer>) -> Result<IntervalTable<Integer>> {
    let starts = Integer::start(merged.view())?;
    let stops = Integer::stop(merged.view())?;
    let base = IntervalTable::<Integer>::new(starts, stops)?;
    copy_columns_filtered(merged.view(), base, |k| {
        k == START_KEY || k == STOP_KEY || k.starts_with(F64_PROXY_PREFIX)
    })
}

/// drop_partial path: track original indices through merge, filter to intact.
///
/// Adds an `_orig_idx` column to the winners table so that segments from
/// different original rows never merge together. After merging, only rows
/// whose boundaries exactly match the original interval are kept.
fn resolve_drop_partial(
    original: &IntervalTable<Integer>,
    winners_table: &IntervalTable<Integer>,
    winner_rows: &[usize],
    original_starts: &[i64],
    original_stops: &[i64],
    group_by: &[ColumnKey],
    condition: Option<MergeCondition>,
) -> Result<IntervalTable<Integer>> {
    // 1. Add _orig_idx column to winners table
    let orig_idx_col: Vec<i64> = winner_rows.iter().map(|&i| i as i64).collect();
    let winners_with_idx = winners_table.clone().with_column(ORIG_IDX_KEY, {
        let n = orig_idx_col.len();
        ColumnBuffer::from_vec(orig_idx_col).into_column(IxDyn(&[n]))?
    })?;

    // 2. Merge with _orig_idx in condition (prevents cross-original merging)
    let orig_idx_key = ColumnKey::new(ORIG_IDX_KEY);
    let condition_with_idx = match condition {
        Some(MergeCondition::Equal(mut cols)) => {
            if !cols.contains(&orig_idx_key) {
                cols.push(orig_idx_key);
            }
            Some(MergeCondition::Equal(cols))
        }
        None => Some(MergeCondition::Equal(vec![orig_idx_key])),
    };
    let merged = merge_impl(&winners_with_idx, group_by, condition_with_idx)?;

    // 3. Extract merged start/stop and _orig_idx
    let merged_starts = Integer::start(merged.view())?;
    let merged_stops = Integer::stop(merged.view())?;
    let merged_orig_idx: Vec<i64> = merged.column_values(&TypedKey::<I64>::new(ORIG_IDX_KEY))?;

    // 4. Filter: keep only rows where boundaries match originals
    let kept: Vec<(i64, i64, usize)> = (0..merged.len())
        .filter_map(|i| {
            let orig_row = merged_orig_idx[i] as usize;
            if merged_starts[i] == original_starts[orig_row]
                && merged_stops[i] == original_stops[orig_row]
            {
                Some((merged_starts[i], merged_stops[i], orig_row))
            } else {
                None
            }
        })
        .collect();

    let mut keep_starts = Vec::with_capacity(kept.len());
    let mut keep_stops = Vec::with_capacity(kept.len());
    let mut keep_orig_rows = Vec::with_capacity(kept.len());
    for (s, e, r) in kept {
        keep_starts.push(s);
        keep_stops.push(e);
        keep_orig_rows.push(r);
    }

    // 5. Rebuild from original view (naturally excludes _orig_idx)
    build_table_with_replaced_intervals::<Integer>(
        original.view(),
        &keep_orig_rows,
        keep_starts,
        keep_stops,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use columnar_store::{DiscreteScalar, F64, I64, TypedKey};

    use crate::table::IntervalTable;
    use crate::testing::column_from_strings;
    use crate::types::{Integer, PriorityOrder};

    // --- compute_boundaries ---

    #[test]
    fn boundaries_single_interval() {
        // [1, 5] → boundaries: [1, 6]
        assert_eq!(compute_boundaries(&[1], &[5]), vec![1, 6]);
    }

    #[test]
    fn boundaries_overlapping() {
        // [1, 5] and [3, 4] → {1, 6} ∪ {3, 5} = {1, 3, 5, 6}
        assert_eq!(compute_boundaries(&[1, 3], &[5, 4]), vec![1, 3, 5, 6]);
    }

    #[test]
    fn boundaries_adjacent() {
        // [0, 4] and [5, 9] → {0, 5} ∪ {5, 10} = {0, 5, 10}
        assert_eq!(compute_boundaries(&[0, 5], &[4, 9]), vec![0, 5, 10]);
    }

    #[test]
    fn boundaries_duplicates_deduped() {
        // [0, 10] and [5, 10] → {0, 5, 11} (stop+1=11 appears once)
        assert_eq!(compute_boundaries(&[0, 5], &[10, 10]), vec![0, 5, 11]);
    }

    // --- map_segments ---

    #[test]
    fn segments_single_interval() {
        let boundaries = vec![1, 6];
        assert_eq!(map_segments(&[1], &[5], &boundaries), vec![(0, 1)]);
    }

    #[test]
    fn segments_overlapping() {
        let boundaries = vec![1, 3, 5, 6];
        assert_eq!(
            map_segments(&[1, 3], &[5, 4], &boundaries),
            vec![(0, 3), (1, 2)]
        );
    }

    #[test]
    fn segments_three_intervals() {
        let boundaries = compute_boundaries(&[0, 5, 10], &[10, 8, 15]);
        assert_eq!(boundaries, vec![0, 5, 9, 10, 11, 16]);

        let segs = map_segments(&[0, 5, 10], &[10, 8, 15], &boundaries);
        assert_eq!(segs, vec![(0, 4), (1, 2), (3, 5)]);
    }

    // --- select_winners ---

    #[test]
    fn winners_single_interval() {
        let segments = vec![(0, 1)];
        let group_keys = vec![vec![]];
        let priority = Priority::I64(vec![1]);
        let result = select_winners(&segments, &group_keys, &priority, PriorityOrder::Higher);
        assert_eq!(result.len(), 1);
        assert_eq!(result[0], (0, vec![], 0));
    }

    #[test]
    fn winners_higher_priority_wins() {
        let segments = vec![(0, 3), (1, 2)];
        let group_keys = vec![vec![], vec![]];
        let priority = Priority::I64(vec![1, 2]);
        let mut result = select_winners(&segments, &group_keys, &priority, PriorityOrder::Higher);
        result.sort_by_key(|&(seg, _, _)| seg);
        assert_eq!(result.len(), 3);
        assert_eq!(result[0], (0, vec![], 0));
        assert_eq!(result[1], (1, vec![], 1));
        assert_eq!(result[2], (2, vec![], 0));
    }

    #[test]
    fn winners_lower_priority_wins() {
        let segments = vec![(0, 3), (1, 2)];
        let group_keys = vec![vec![], vec![]];
        let priority = Priority::I64(vec![1, 2]);
        let mut result = select_winners(&segments, &group_keys, &priority, PriorityOrder::Lower);
        result.sort_by_key(|&(seg, _, _)| seg);
        assert_eq!(result[1], (1, vec![], 0)); // row 0 wins (lower priority)
    }

    #[test]
    fn winners_tie_breaks_by_last_row() {
        let segments = vec![(0, 1), (0, 1)];
        let group_keys = vec![vec![], vec![]];
        let priority = Priority::I64(vec![5, 5]);
        let result = select_winners(&segments, &group_keys, &priority, PriorityOrder::Higher);
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].2, 1); // row 1 wins tie
    }

    #[test]
    fn winners_grouped() {
        let gk = |v: i64| vec![DiscreteScalar::I64(v)];
        let segments = vec![(0, 1), (0, 1)];
        let group_keys = vec![gk(1), gk(2)];
        let priority = Priority::I64(vec![1, 2]);
        let mut result = select_winners(&segments, &group_keys, &priority, PriorityOrder::Higher);
        result.sort_by_key(|(_, gk, _)| gk.clone());
        assert_eq!(result.len(), 2);
        assert_eq!(result[0].2, 0); // group 1
        assert_eq!(result[1].2, 1); // group 2
    }

    #[test]
    fn winners_f64_priority() {
        let segments = vec![(0, 1), (0, 1)];
        let group_keys = vec![vec![], vec![]];
        let priority = Priority::F64(vec![1.5, 2.5]);
        let result = select_winners(&segments, &group_keys, &priority, PriorityOrder::Higher);
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].2, 1); // row 1 (p=2.5) wins
    }

    // --- resolve_single_group ---

    #[test]
    fn resolve_single_group_basic() {
        // [1, 5] p=1, [3, 4] p=2 → [1, 2] p=1, [3, 4] p=2, [5, 5] p=1
        let table = IntervalTable::<Integer>::new(vec![1, 3], vec![5, 4])
            .unwrap()
            .with_column("probability", {
                let v = vec![1i64, 2];
                let n = v.len();
                ColumnBuffer::from_vec(v).into_column(IxDyn(&[n])).unwrap()
            })
            .unwrap();

        let result = resolve_single_group(
            &table,
            &ColumnKey::new("probability"),
            PriorityOrder::Higher,
            false,
        )
        .unwrap();

        let mut rows: Vec<(i64, i64, i64)> = result
            .start()
            .into_iter()
            .zip(result.stop())
            .zip(
                result
                    .column_values(&TypedKey::<I64>::new("probability"))
                    .unwrap(),
            )
            .map(|((s, e), p)| (s, e, p))
            .collect();
        rows.sort();
        assert_eq!(rows, vec![(1, 2, 1), (3, 4, 2), (5, 5, 1)]);
    }

    #[test]
    fn resolve_single_group_f64_metadata() {
        // F64 metadata column preserved through single-group resolve
        let table = IntervalTable::<Integer>::new(vec![0, 2], vec![5, 4])
            .unwrap()
            .with_column("p", {
                let v = vec![1i64, 2];
                let n = v.len();
                ColumnBuffer::from_vec(v).into_column(IxDyn(&[n])).unwrap()
            })
            .unwrap()
            .with_column("weight", {
                let v = vec![1.5f64, 2.5];
                let n = v.len();
                ColumnBuffer::from_vec(v).into_column(IxDyn(&[n])).unwrap()
            })
            .unwrap();

        let result =
            resolve_single_group(&table, &ColumnKey::new("p"), PriorityOrder::Higher, false)
                .unwrap();

        // [0,1] p=1 w=1.5, [2,4] p=2 w=2.5, [5,5] p=1 w=1.5
        assert_eq!(result.len(), 3);
        let weights: Vec<f64> = result
            .column_values(&TypedKey::<F64>::new("weight"))
            .unwrap();
        let mut rows: Vec<(i64, f64)> = result.start().into_iter().zip(weights).collect();
        rows.sort_by_key(|r| r.0);
        assert_eq!(rows, vec![(0, 1.5), (2, 2.5), (5, 1.5)]);
    }

    #[test]
    fn resolve_single_group_drop_partial() {
        // [0,20] p=1, [5,15] p=2, [8,12] p=3
        // drop_partial=true → only [8,12] p=3 survives intact
        let table = IntervalTable::<Integer>::new(vec![0, 5, 8], vec![20, 15, 12])
            .unwrap()
            .with_column("priority", {
                let v = vec![1i64, 2, 3];
                let n = v.len();
                ColumnBuffer::from_vec(v).into_column(IxDyn(&[n])).unwrap()
            })
            .unwrap();

        let result = resolve_single_group(
            &table,
            &ColumnKey::new("priority"),
            PriorityOrder::Higher,
            true,
        )
        .unwrap();

        assert_eq!(result.len(), 1);
        assert_eq!(result.start(), vec![8]);
        assert_eq!(result.stop(), vec![12]);
    }

    // --- resolve_impl ---

    #[test]
    fn resolve_impl_simple_priority() {
        // [1, 5] p=1, [3, 4] p=2
        // Expected: [1, 2] p=1, [3, 4] p=2, [5, 5] p=1
        let table = IntervalTable::<Integer>::new(vec![1, 3], vec![5, 4])
            .unwrap()
            .with_column("probability", {
                let v = vec![1i64, 2];
                let n = v.len();
                ColumnBuffer::from_vec(v).into_column(IxDyn(&[n])).unwrap()
            })
            .unwrap();

        let result = resolve_impl(
            &table,
            &ColumnKey::new("probability"),
            PriorityOrder::Higher,
            &[],
            false,
        )
        .unwrap();

        let mut rows: Vec<(i64, i64, i64)> = result
            .start()
            .into_iter()
            .zip(result.stop())
            .zip(
                result
                    .column_values(&TypedKey::<I64>::new("probability"))
                    .unwrap(),
            )
            .map(|((s, e), p)| (s, e, p))
            .collect();
        rows.sort();
        assert_eq!(rows, vec![(1, 2, 1), (3, 4, 2), (5, 5, 1)]);
    }

    #[test]
    fn resolve_impl_masked() {
        // [0, 10] p=1, [1, 9] p=0 → [0, 10] p=1
        let table = IntervalTable::<Integer>::new(vec![0, 1], vec![10, 9])
            .unwrap()
            .with_column("probability", {
                let v = vec![1i64, 0];
                let n = v.len();
                ColumnBuffer::from_vec(v).into_column(IxDyn(&[n])).unwrap()
            })
            .unwrap();

        let result = resolve_impl(
            &table,
            &ColumnKey::new("probability"),
            PriorityOrder::Higher,
            &[],
            false,
        )
        .unwrap();

        assert_eq!(result.start(), vec![0]);
        assert_eq!(result.stop(), vec![10]);
    }

    #[test]
    fn resolve_impl_empty() {
        let table = IntervalTable::<Integer>::new(vec![], vec![])
            .unwrap()
            .with_column("p", {
                let v = Vec::<i64>::new();
                let n = v.len();
                ColumnBuffer::from_vec(v).into_column(IxDyn(&[n])).unwrap()
            })
            .unwrap();

        let result = resolve_impl(
            &table,
            &ColumnKey::new("p"),
            PriorityOrder::Higher,
            &[],
            false,
        )
        .unwrap();

        assert!(result.is_empty());
    }

    #[test]
    fn resolve_impl_drop_partial_all_clipped() {
        // [0, 20] p=1, [5, 15] p=2, [8, 12] p=3
        // All originals get clipped → only [8, 12] p=3 survives intact
        let table = IntervalTable::<Integer>::new(vec![0, 5, 8], vec![20, 15, 12])
            .unwrap()
            .with_column("priority", {
                let v = vec![1i64, 2, 3];
                let n = v.len();
                ColumnBuffer::from_vec(v).into_column(IxDyn(&[n])).unwrap()
            })
            .unwrap()
            .with_column("id", column_from_strings(&["A", "B", "C"]))
            .unwrap();

        let result = resolve_impl(
            &table,
            &ColumnKey::new("priority"),
            PriorityOrder::Higher,
            &[],
            true,
        )
        .unwrap();

        assert_eq!(result.len(), 1);
        assert_eq!(result.start(), vec![8]);
        assert_eq!(result.stop(), vec![12]);
    }

    #[test]
    fn resolve_impl_grouped_parallel() {
        // 3 groups, each with 2 overlapping intervals
        let table = IntervalTable::<Integer>::new(
            vec![0, 3, 100, 103, 200, 203],
            vec![5, 4, 105, 104, 205, 204],
        )
        .unwrap()
        .with_column("group", {
            let v = vec![0i64, 0, 1, 1, 2, 2];
            let n = v.len();
            ColumnBuffer::from_vec(v).into_column(IxDyn(&[n])).unwrap()
        })
        .unwrap()
        .with_column("priority", {
            let v = vec![1i64, 2, 1, 2, 1, 2];
            let n = v.len();
            ColumnBuffer::from_vec(v).into_column(IxDyn(&[n])).unwrap()
        })
        .unwrap();

        let result = resolve_impl(
            &table,
            &ColumnKey::new("priority"),
            PriorityOrder::Higher,
            &[ColumnKey::new("group")],
            false,
        )
        .unwrap();

        // Each group: [x, x+2] p=1, [x+3, x+4] p=2, [x+5, x+5] p=1
        assert_eq!(result.len(), 9); // 3 rows per group × 3 groups
    }

    #[test]
    fn resolve_impl_drop_partial_none_clipped() {
        // Disjoint intervals [0, 5] p=1, [10, 15] p=1 → both survive
        let table = IntervalTable::<Integer>::new(vec![0, 10], vec![5, 15])
            .unwrap()
            .with_column("p", {
                let v = vec![1i64, 1];
                let n = v.len();
                ColumnBuffer::from_vec(v).into_column(IxDyn(&[n])).unwrap()
            })
            .unwrap();

        let result = resolve_impl(
            &table,
            &ColumnKey::new("p"),
            PriorityOrder::Higher,
            &[],
            true,
        )
        .unwrap();

        assert_eq!(result.len(), 2);
        let mut pairs: Vec<(i64, i64)> = result.start().into_iter().zip(result.stop()).collect();
        pairs.sort();
        assert_eq!(pairs, vec![(0, 5), (10, 15)]);
    }
}
