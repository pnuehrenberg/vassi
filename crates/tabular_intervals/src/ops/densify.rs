use std::collections::HashSet;
use std::sync::Arc;

use columnar_store::{
    CollectionView, Column, ColumnBuffer, ColumnKey, ColumnWriter, DataStore, DiscreteScalar,
};
use ndarray::IxDyn;
use rayon::prelude::*;

use crate::error::{Error, Result};
use crate::ops::check::check_sorted_slices;
use crate::ops::clip::{GroupBounds, clip_to_group_bounds};
use crate::ops::helpers::{
    replicate_scalar, validate_discrete_column, validate_group_columns, validate_scalar_column,
};
use crate::table::IntervalTable;
use crate::types::{Bounds, ColumnDefaults, Integer};

/// Returns (min_start, max_stop) for non-empty interval slices.
fn data_range(starts: &[i64], stops: &[i64]) -> Option<(i64, i64)> {
    Some((*starts.iter().min()?, *stops.iter().max()?))
}

/// Find gaps between consecutive sorted intervals.
///
/// A gap exists between intervals i and i+1 when `stops[i] + 1 < starts[i+1]`.
/// Returns (gap_start, gap_stop) pairs.
fn find_gaps(starts: &[i64], stops: &[i64]) -> Vec<(i64, i64)> {
    let mut gaps = Vec::new();
    for i in 0..starts.len().saturating_sub(1) {
        let gap_start = stops[i] + 1;
        let gap_stop = starts[i + 1] - 1;
        if gap_start <= gap_stop {
            gaps.push((gap_start, gap_stop));
        }
    }
    gaps
}

/// Collect the synthetic intervals of a single sorted group.
///
/// Checks overlaps, detects gaps, computes padding. A group without intervals
/// is one gap from bound to bound. Returns raw (starts, stops) vectors.
fn collect_group_synthetics(
    starts: &[i64],
    stops: &[i64],
    bounds: Option<(i64, i64)>,
) -> Result<(Vec<i64>, Vec<i64>)> {
    check_sorted_slices(starts, stops)?;

    let mut synthetics = find_gaps(starts, stops);
    if let Some((bound_start, bound_stop)) = bounds {
        match data_range(starts, stops) {
            Some((min_start, max_stop)) => {
                if bound_start < min_start {
                    synthetics.push((bound_start, min_start - 1));
                }
                if max_stop < bound_stop {
                    synthetics.push((max_stop + 1, bound_stop));
                }
            }
            None => synthetics.push((bound_start, bound_stop)),
        }
    }
    Ok(synthetics.into_iter().unzip())
}

/// Validate that all metadata columns have one value per row and a default with
/// a matching DType.
///
/// Metadata columns = all columns in the store except start, stop, and group_by columns.
fn validate_defaults(
    view: &CollectionView,
    group_by: &[ColumnKey],
    defaults: &ColumnDefaults,
) -> Result<()> {
    let start_key = ColumnKey::new("start");
    let stop_key = ColumnKey::new("stop");
    let group_set: HashSet<&ColumnKey> = group_by.iter().collect();

    let store = view.store();
    for key in store.keys() {
        if *key == start_key || *key == stop_key || group_set.contains(key) {
            continue;
        }
        validate_scalar_column(view, key)?;
        let Some(default_val) = defaults.get(key) else {
            return Err(Error::MissingDefault(key.clone()));
        };
        // key comes from store.keys(), so dtype_for is guaranteed to succeed
        let expected = store
            .schema()
            .dtype_for(key)
            .expect("key from store.keys() must be in schema");
        let got = default_val.dtype();
        if got != *expected {
            return Err(Error::ValueTypeMismatch {
                argument: "default",
                column: key.clone(),
                expected: expected.clone(),
                got,
            });
        }
    }
    Ok(())
}

/// Build an IntervalTable from one or more synthetic rows (gaps or padding).
///
/// Uses the original table's schema to ensure DataStore::concatenate compatibility.
fn build_synthetic_table(
    original_view: &CollectionView,
    starts: Vec<i64>,
    stops: Vec<i64>,
    group_by: &[ColumnKey],
    group_keys_per_row: &[Vec<DiscreteScalar>],
    defaults: &ColumnDefaults,
) -> Result<IntervalTable<Integer>> {
    let n = starts.len();
    let start_key = ColumnKey::new("start");
    let stop_key = ColumnKey::new("stop");
    let group_set: HashSet<&ColumnKey> = group_by.iter().collect();

    let schema_arc = original_view.store().schema_arc().clone();
    let mut store = DataStore::new(schema_arc);

    store = store.with_column(
        "start",
        ColumnBuffer::from_vec(starts).into_column(IxDyn(&[n]))?,
    )?;
    store = store.with_column(
        "stop",
        ColumnBuffer::from_vec(stops).into_column(IxDyn(&[n]))?,
    )?;

    // Add group columns (transpose row-major group_keys to column-major)
    for (col_idx, key) in group_by.iter().enumerate() {
        let values: Vec<DiscreteScalar> = group_keys_per_row
            .iter()
            .map(|row| row[col_idx].clone())
            .collect();
        let dtype = validate_discrete_column(original_view, key)?;
        let col = Column::from_discrete_scalars(values, &dtype)?;
        store = store.with_column(key.as_str(), col)?;
    }

    // Add metadata columns (replicate defaults)
    let original_store = original_view.store();
    for key in original_store.keys() {
        if *key == start_key || *key == stop_key || group_set.contains(key) {
            continue;
        }
        let default_val = defaults
            .get(key)
            .ok_or_else(|| Error::MissingDefault(key.clone()))?;
        let col = replicate_scalar(default_val, n)?;
        store = store.with_column(key.as_str(), col)?;
    }

    let view = CollectionView::new(Arc::new(store));
    Ok(IntervalTable::from_view_unchecked(view))
}

/// Main densify implementation.
pub(crate) fn densify_impl(
    table: &IntervalTable<Integer>,
    group_by: &[ColumnKey],
    within: Option<Bounds<Integer>>,
    defaults: &ColumnDefaults,
) -> Result<IntervalTable<Integer>> {
    // 1. Validate, also for an empty table
    let within = match within {
        Some(bounds) => Some(GroupBounds::new(table, &bounds, group_by)?),
        None => {
            validate_group_columns(table.view(), group_by)?;
            None
        }
    };
    validate_defaults(table.view(), group_by, defaults)?;

    // 2. Clip to the bounds, sort and partition. Without group columns the
    //    table is one partition, also when it is empty.
    let sorted = match &within {
        Some(bounds) => clip_to_group_bounds(table, bounds, group_by)?,
        None => table.sort(group_by)?,
    };
    let partitions = sorted
        .partition_by_sorted(group_by)
        .expect("invariant: sorted by [group_by, start]");

    // 3. Collect synthetic rows from all groups in parallel
    let per_group_synthetics: Vec<Result<(Vec<i64>, Vec<i64>)>> = partitions
        .par_iter()
        .map(|(gk, sub_table)| {
            let bounds = within.as_ref().and_then(|bounds| bounds.of(gk));
            collect_group_synthetics(&sub_table.start(), &sub_table.stop(), bounds)
                .map_err(|err| err.in_group(table.view().schema(), group_by, gk))
        })
        .collect();

    // 4. Assemble bulk vectors (sequential — cheap)
    let mut all_starts = Vec::new();
    let mut all_stops = Vec::new();
    let mut all_groups: Vec<Vec<DiscreteScalar>> = Vec::new();

    for ((gk, _), result) in partitions.iter().zip(per_group_synthetics) {
        let (syn_starts, syn_stops) = result?;
        all_groups.extend(std::iter::repeat_n(gk.clone(), syn_starts.len()));
        all_starts.extend(syn_starts);
        all_stops.extend(syn_stops);
    }

    // 5. Groups found only in the bounds (full padding)
    if let Some(GroupBounds::PerGroup(by_group)) = &within {
        let partition_keys: HashSet<&Vec<DiscreteScalar>> =
            partitions.iter().map(|(gk, _)| gk).collect();
        for (gk, (start, stop)) in by_group {
            if !partition_keys.contains(gk) {
                all_starts.push(*start);
                all_stops.push(*stop);
                all_groups.push(gk.clone());
            }
        }
    }

    // 6. Build ONE synthetic table, ONE concatenation, ONE sort
    if all_starts.is_empty() {
        return Ok(sorted);
    }

    let synthetic = build_synthetic_table(
        table.view(),
        all_starts,
        all_stops,
        group_by,
        &all_groups,
        defaults,
    )?;

    IntervalTable::concatenate(&[&sorted, &synthetic])?.sort(group_by)
}

#[cfg(test)]
mod tests {
    use super::*;
    use columnar_store::{
        CategoricalColumnBuffer, CategoricalDtype, ColumnShape, DType, Scalar, Schema,
    };

    // --- find_gaps tests ---

    #[test]
    fn find_gaps_basic() {
        // [0,5], [10,15] -> gap [6,9]
        let gaps = find_gaps(&[0, 10], &[5, 15]);
        assert_eq!(gaps, vec![(6, 9)]);
    }

    #[test]
    fn find_gaps_no_gap_adjacent() {
        // [0,5], [6,10] -> no gap (adjacent)
        let gaps = find_gaps(&[0, 6], &[5, 10]);
        assert!(gaps.is_empty());
    }

    #[test]
    fn find_gaps_multiple() {
        // [0,2], [5,7], [20,25] -> gaps [3,4], [8,19]
        let gaps = find_gaps(&[0, 5, 20], &[2, 7, 25]);
        assert_eq!(gaps, vec![(3, 4), (8, 19)]);
    }

    #[test]
    fn find_gaps_single_unit() {
        // [0,3], [5,10] -> gap [4,4] (single unit)
        let gaps = find_gaps(&[0, 5], &[3, 10]);
        assert_eq!(gaps, vec![(4, 4)]);
    }

    #[test]
    fn find_gaps_empty() {
        let gaps = find_gaps(&[], &[]);
        assert!(gaps.is_empty());
    }

    #[test]
    fn find_gaps_single_interval() {
        let gaps = find_gaps(&[0], &[10]);
        assert!(gaps.is_empty());
    }

    // --- validate_defaults tests ---

    /// Build a view with a categorical "cat" column whose dtype includes "A" and "gap".
    fn make_view_with_metadata() -> (CollectionView, Arc<CategoricalDtype>) {
        let cat_dtype = Arc::new(CategoricalDtype::new(vec!["A".into(), "gap".into()]).unwrap());
        let mut buf = CategoricalColumnBuffer::new(&[1], Arc::clone(&cat_dtype), None).unwrap();
        buf.push_value("A").unwrap();
        let col = buf.into_column(IxDyn(&[1])).unwrap();

        let schema = Arc::new(
            Schema::new()
                .column("start", DType::I64, ColumnShape::Scalar)
                .unwrap()
                .column("stop", DType::I64, ColumnShape::Scalar)
                .unwrap()
                .column(
                    "cat",
                    DType::Categorical(Arc::clone(&cat_dtype)),
                    ColumnShape::Scalar,
                )
                .unwrap(),
        );
        let store = DataStore::new(schema)
            .with_column("start", {
                let v = vec![0_i64];
                let n = v.len();
                ColumnBuffer::from_vec(v).into_column(IxDyn(&[n])).unwrap()
            })
            .unwrap()
            .with_column("stop", {
                let v = vec![5_i64];
                let n = v.len();
                ColumnBuffer::from_vec(v).into_column(IxDyn(&[n])).unwrap()
            })
            .unwrap()
            .with_column("cat", col)
            .unwrap();
        (CollectionView::new(Arc::new(store)), cat_dtype)
    }

    #[test]
    fn build_synthetic_table_reports_an_absent_group_column_as_absent() {
        let (view, _) = make_view_with_metadata();
        let err = build_synthetic_table(
            &view,
            vec![6],
            vec![9],
            &[ColumnKey::new("no_such_col")],
            &[vec![DiscreteScalar::I64(1)]],
            &ColumnDefaults::new(),
        )
        .unwrap_err();

        assert!(
            err.to_string()
                .starts_with("no column 'no_such_col'; the table has the columns ")
        );
    }

    #[test]
    fn validate_defaults_ok() {
        let (view, cat_dtype) = make_view_with_metadata();
        let defaults = ColumnDefaults::new().with_default(
            "cat",
            Scalar::Categorical {
                code: cat_dtype.encode("gap").unwrap(),
                dtype: Arc::clone(&cat_dtype),
            },
        );
        assert!(validate_defaults(&view, &[], &defaults).is_ok());
    }

    #[test]
    fn validate_defaults_missing() {
        let (view, _) = make_view_with_metadata();
        let err = validate_defaults(&view, &[], &ColumnDefaults::new()).unwrap_err();
        assert!(matches!(err, Error::MissingDefault(k) if k == ColumnKey::new("cat")));
    }

    #[test]
    fn validate_defaults_type_mismatch() {
        let (view, _) = make_view_with_metadata();
        let defaults = ColumnDefaults::new().with_default("cat", Scalar::I64(42));
        let err = validate_defaults(&view, &[], &defaults).unwrap_err();
        assert!(matches!(err, Error::ValueTypeMismatch { .. }));
    }

    #[test]
    fn validate_defaults_group_col_skipped() {
        let (view, _) = make_view_with_metadata();
        assert!(validate_defaults(&view, &[ColumnKey::new("cat")], &ColumnDefaults::new()).is_ok());
    }

    #[test]
    fn validate_defaults_no_metadata() {
        let schema = Arc::new(
            Schema::new()
                .column("start", DType::I64, ColumnShape::Scalar)
                .unwrap()
                .column("stop", DType::I64, ColumnShape::Scalar)
                .unwrap(),
        );
        let store = DataStore::new(schema)
            .with_column("start", {
                let v = vec![0_i64];
                let n = v.len();
                ColumnBuffer::from_vec(v).into_column(IxDyn(&[n])).unwrap()
            })
            .unwrap()
            .with_column("stop", {
                let v = vec![5_i64];
                let n = v.len();
                ColumnBuffer::from_vec(v).into_column(IxDyn(&[n])).unwrap()
            })
            .unwrap();
        let view = CollectionView::new(Arc::new(store));
        assert!(validate_defaults(&view, &[], &ColumnDefaults::new()).is_ok());
    }

    // --- collect_group_synthetics ---

    #[test]
    fn collect_group_synthetics_basic_gaps() {
        // [0,5], [10,15] → gap [6,9]
        let starts = vec![0i64, 10];
        let stops = vec![5i64, 15];
        let (syn_starts, syn_stops) = collect_group_synthetics(&starts, &stops, None).unwrap();
        assert_eq!(syn_starts, vec![6]);
        assert_eq!(syn_stops, vec![9]);
    }

    #[test]
    fn collect_group_synthetics_with_padding() {
        // [5,10], bounds=(0, 15) → padding [0,4] and [11,15]
        let starts = vec![5i64];
        let stops = vec![10i64];
        let (syn_starts, syn_stops) =
            collect_group_synthetics(&starts, &stops, Some((0, 15))).unwrap();
        assert_eq!(syn_starts, vec![0, 11]);
        assert_eq!(syn_stops, vec![4, 15]);
    }

    #[test]
    fn collect_group_synthetics_without_intervals() {
        let (syn_starts, syn_stops) = collect_group_synthetics(&[], &[], Some((0, 15))).unwrap();
        assert_eq!((syn_starts, syn_stops), (vec![0], vec![15]));

        let (syn_starts, _) = collect_group_synthetics(&[], &[], None).unwrap();
        assert!(syn_starts.is_empty());
    }

    #[test]
    fn collect_group_synthetics_no_gaps() {
        // [0,5], [6,10] → adjacent, no gaps
        let starts = vec![0i64, 6];
        let stops = vec![5i64, 10];
        let (syn_starts, syn_stops) = collect_group_synthetics(&starts, &stops, None).unwrap();
        assert!(syn_starts.is_empty());
        assert!(syn_stops.is_empty());
    }

    #[test]
    fn collect_group_synthetics_overlapping_error() {
        // [0,10], [5,15] → overlap → error
        let starts = vec![0i64, 5];
        let stops = vec![10i64, 15];
        let result = collect_group_synthetics(&starts, &stops, None);
        assert!(result.is_err());
    }

    #[test]
    fn densify_impl_bulk_three_groups_with_bounds() {
        // 3 groups with uniform bounds, verifying bulk path handles padding
        let table = IntervalTable::<Integer>::new(vec![10, 110, 210], vec![20, 120, 220])
            .unwrap()
            .with_column("group", {
                let v = vec![0i64, 1, 2];
                let n = v.len();
                ColumnBuffer::from_vec(v).into_column(IxDyn(&[n])).unwrap()
            })
            .unwrap();

        let defaults = ColumnDefaults::new();
        let result = densify_impl(
            &table,
            &[ColumnKey::new("group")],
            Some(Bounds::Uniform(0, 230)),
            &defaults,
        )
        .unwrap();

        // Each group: original + start padding + end padding = 3 rows × 3 groups = 9
        assert_eq!(result.len(), 9);
    }

    #[test]
    fn densify_impl_grouped_parallel() {
        // 3 groups, each with 2 disjoint intervals and a gap
        // group 0: [0,5], [10,15] → gap [6,9]
        // group 1: [100,105], [110,115] → gap [106,109]
        // group 2: [200,205], [210,215] → gap [206,209]
        let table = IntervalTable::<Integer>::new(
            vec![0, 10, 100, 110, 200, 210],
            vec![5, 15, 105, 115, 205, 215],
        )
        .unwrap()
        .with_column("group", {
            let v = vec![0i64, 0, 1, 1, 2, 2];
            let n = v.len();
            ColumnBuffer::from_vec(v).into_column(IxDyn(&[n])).unwrap()
        })
        .unwrap();

        let defaults = ColumnDefaults::new();
        let result = densify_impl(&table, &[ColumnKey::new("group")], None, &defaults).unwrap();

        // Each group: 2 original + 1 gap = 3 rows × 3 groups = 9
        assert_eq!(result.len(), 9);
    }
}
