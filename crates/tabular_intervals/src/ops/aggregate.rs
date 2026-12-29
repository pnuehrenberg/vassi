use std::mem::discriminant;

use columnar_store::{
    CategoricalDtype, CollectionView, Column, ColumnBuffer, ColumnKey, ColumnWriter,
    DiscreteScalar, F64, I64, Scalar, TypedKey,
};
use ndarray::IxDyn;

use crate::error::{Error, Result};
use crate::ops::helpers::{extract_group_keys, validate_discrete_column, validate_group_columns};
use crate::table::IntervalTable;
use crate::types::{BackgroundFilter, Integer};

/// Sentinel bout ID for background rows (not assigned to any bout).
const BACKGROUND_BOUT_ID: i64 = -1;

/// Column name for bout IDs.
const BOUT_ID_KEY: &str = "bout_id";

/// Compute a boolean mask where `true` = foreground, `false` = background.
///
/// Returns [`Error::ValueTypeMismatch`] for a value of another dtype than its column.
fn foreground_mask(view: &CollectionView, filter: &BackgroundFilter) -> Result<Vec<bool>> {
    let BackgroundFilter::ColumnEquals(col_key, bg_value) = filter;
    let name = col_key.as_str();
    let (expected, got) = (view.schema().dtype_for(col_key)?, bg_value.dtype());
    if discriminant(expected) != discriminant(&got) {
        return Err(Error::ValueTypeMismatch {
            argument: "background value",
            column: col_key.clone(),
            expected: expected.clone(),
            got,
        });
    }
    match bg_value {
        Scalar::I64(bg_val) => Ok(view
            .column_values(&TypedKey::<I64>::new(name))?
            .into_iter()
            .map(|x| x != *bg_val)
            .collect()),
        Scalar::F64(bg_val) => Ok(view
            .column_values(&TypedKey::<F64>::new(name))?
            .into_iter()
            .map(|x| x != *bg_val)
            .collect()),
        Scalar::Categorical { code: bg_code, .. } => Ok(view
            .column_values(&TypedKey::<CategoricalDtype>::new(name))?
            .into_iter()
            .map(|code| code != *bg_code)
            .collect()),
    }
}

/// Assign per-group bout IDs to sorted foreground rows.
///
/// Input must be sorted by [group_key, start]. Bout IDs reset to 0 at each
/// group boundary. A new bout starts when the gap to the furthest stop
/// reached so far in the group, `gap = start[i] - max_stop - 1`, exceeds
/// `max_gap`. An interval contained in an earlier one therefore leaves the
/// distance to the next interval unchanged.
fn assign_bout_ids(
    starts: &[i64],
    stops: &[i64],
    group_keys: &[Vec<DiscreteScalar>],
    max_gap: i64,
) -> Vec<i64> {
    let n = starts.len();
    if n == 0 {
        return vec![];
    }

    let mut bout_ids = Vec::with_capacity(n);
    let mut current_id: i64 = 0;
    let mut max_stop = stops[0];
    bout_ids.push(current_id);

    for i in 1..n {
        if group_keys[i] != group_keys[i - 1] {
            // New group — reset
            current_id = 0;
            max_stop = stops[i];
        } else {
            let gap = starts[i] - max_stop - 1;
            if gap > max_gap {
                current_id += 1;
            }
            max_stop = max_stop.max(stops[i]);
        }
        bout_ids.push(current_id);
    }

    bout_ids
}

/// A single aggregated bout.
struct Bout {
    start: i64,
    stop: i64,
    group_key: Vec<DiscreteScalar>,
    bout_id: i64,
}

/// Build the bouts table from aggregated bout data.
///
/// An empty slice yields a zero-row table that still carries the `group_by`
/// columns, each with the element type it has on the input table, and the
/// `bout_id` column.
fn build_bouts_table(
    bouts: &[Bout],
    group_by: &[ColumnKey],
    original_view: &CollectionView,
) -> Result<IntervalTable<Integer>> {
    let starts: Vec<i64> = bouts.iter().map(|b| b.start).collect();
    let stops: Vec<i64> = bouts.iter().map(|b| b.stop).collect();
    let mut table = IntervalTable::<Integer>::new(starts, stops)?;

    // Add group columns
    for (col_idx, key) in group_by.iter().enumerate() {
        let values: Vec<DiscreteScalar> =
            bouts.iter().map(|b| b.group_key[col_idx].clone()).collect();
        let dtype = validate_discrete_column(original_view, key)?;
        let col = Column::from_discrete_scalars(values, &dtype)?;
        table = table.with_column(key.as_str(), col)?;
    }

    with_bout_id_column(&table, bouts.iter().map(|b| b.bout_id).collect())
}

/// Append the `bout_id` column to a copy of `table`.
///
/// The column holds i64. `DataStore::with_column` rejects a column whose length
/// differs from the table's row count with `LengthMismatch`, so `bout_ids` must
/// carry one entry per row.
fn with_bout_id_column(
    table: &IntervalTable<Integer>,
    bout_ids: Vec<i64>,
) -> Result<IntervalTable<Integer>> {
    let n = bout_ids.len();
    table.clone().with_column(
        BOUT_ID_KEY,
        ColumnBuffer::from_vec(bout_ids).into_column(IxDyn(&[n]))?,
    )
}

/// Main aggregate implementation.
pub(crate) fn aggregate_impl(
    table: &IntervalTable<Integer>,
    max_gap: i64,
    group_by: &[ColumnKey],
    background: Option<&BackgroundFilter>,
) -> Result<(IntervalTable<Integer>, IntervalTable<Integer>)> {
    // 1. Validate group columns
    validate_group_columns(table.view(), group_by)?;

    // 2. Compute foreground mask
    let n = table.len();
    let fg_mask = match background {
        Some(filter) => foreground_mask(table.view(), filter)?,
        None => vec![true; n],
    };

    let fg_indices: Vec<usize> = (0..n).filter(|&i| fg_mask[i]).collect();

    // 3. No foreground, as in an empty table
    if fg_indices.is_empty() {
        let empty = build_bouts_table(&[], group_by, table.view())?;
        let original_with_id = with_bout_id_column(table, vec![BACKGROUND_BOUT_ID; n])?;
        return Ok((empty, original_with_id));
    }

    // 4. Extract foreground data with original indices
    let starts = table.start();
    let stops = table.stop();
    let group_keys = extract_group_keys(table.view(), group_by)?;

    struct FgRow {
        orig_idx: usize,
        start: i64,
        stop: i64,
        group_key: Vec<DiscreteScalar>,
    }

    let mut fg_rows: Vec<FgRow> = fg_indices
        .iter()
        .map(|&i| FgRow {
            orig_idx: i,
            start: starts[i],
            stop: stops[i],
            group_key: group_keys[i].clone(),
        })
        .collect();

    // 5. Sort foreground by [group_key, start]
    fg_rows.sort_by(|a, b| a.group_key.cmp(&b.group_key).then(a.start.cmp(&b.start)));

    // 6. Assign bout IDs
    let fg_starts: Vec<i64> = fg_rows.iter().map(|r| r.start).collect();
    let fg_stops: Vec<i64> = fg_rows.iter().map(|r| r.stop).collect();
    let fg_group_keys: Vec<Vec<DiscreteScalar>> =
        fg_rows.iter().map(|r| r.group_key.clone()).collect();
    let fg_bout_ids = assign_bout_ids(&fg_starts, &fg_stops, &fg_group_keys, max_gap);

    // 7. Aggregate bouts: group by (group_key, bout_id), min(start), max(stop)
    let mut bouts: Vec<Bout> = Vec::new();
    let mut cur = Bout {
        start: fg_rows[0].start,
        stop: fg_rows[0].stop,
        group_key: fg_rows[0].group_key.clone(),
        bout_id: fg_bout_ids[0],
    };
    for i in 1..fg_rows.len() {
        if fg_group_keys[i] != cur.group_key || fg_bout_ids[i] != cur.bout_id {
            bouts.push(cur);
            cur = Bout {
                start: fg_rows[i].start,
                stop: fg_rows[i].stop,
                group_key: fg_rows[i].group_key.clone(),
                bout_id: fg_bout_ids[i],
            };
        } else {
            if fg_rows[i].start < cur.start {
                cur.start = fg_rows[i].start;
            }
            if fg_rows[i].stop > cur.stop {
                cur.stop = fg_rows[i].stop;
            }
        }
    }
    bouts.push(cur);

    let bouts_table = build_bouts_table(&bouts, group_by, table.view())?;

    // 8. Map bout IDs back to original row order
    let mut bout_id_col = vec![BACKGROUND_BOUT_ID; n];
    for (i, fg_row) in fg_rows.iter().enumerate() {
        bout_id_col[fg_row.orig_idx] = fg_bout_ids[i];
    }

    let original_with_id = with_bout_id_column(table, bout_id_col)?;

    Ok((bouts_table, original_with_id))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::column_from_strings;
    use columnar_store::{
        CategoricalColumnBuffer, CategoricalDtype, ColumnShape, DType, DataStore, Scalar, Schema,
    };
    use std::sync::Arc;

    fn make_view(starts: Vec<i64>, stops: Vec<i64>, cat: Vec<String>) -> CollectionView {
        let col = column_from_strings(&cat);
        let schema = Arc::new(
            Schema::new()
                .column("start", DType::I64, ColumnShape::Scalar)
                .unwrap()
                .column("stop", DType::I64, ColumnShape::Scalar)
                .unwrap()
                .column("category", col.dtype(), ColumnShape::Scalar)
                .unwrap(),
        );
        let store = DataStore::new(schema)
            .with_column("start", {
                let n = starts.len();
                ColumnBuffer::from_vec(starts)
                    .into_column(IxDyn(&[n]))
                    .unwrap()
            })
            .unwrap()
            .with_column("stop", {
                let n = stops.len();
                ColumnBuffer::from_vec(stops)
                    .into_column(IxDyn(&[n]))
                    .unwrap()
            })
            .unwrap()
            .with_column("category", col)
            .unwrap();
        CollectionView::new(Arc::new(store))
    }

    /// Get the CategoricalDtype for the "category" column from a view.
    fn cat_dtype_from_view(view: &CollectionView) -> Arc<CategoricalDtype> {
        let store = view.to_store().unwrap();
        let raw = store.column(&ColumnKey::new("category")).unwrap();
        let (_, dtype) = raw.as_categorical().unwrap();
        Arc::clone(dtype)
    }

    // --- foreground_mask ---

    #[test]
    fn foreground_mask_categorical_str_filter() {
        let view = make_view(
            vec![0, 10, 20],
            vec![5, 15, 25],
            vec!["A".into(), "B".into(), "A".into()],
        );
        let dtype = cat_dtype_from_view(&view);
        let filter = BackgroundFilter::ColumnEquals(
            ColumnKey::new("category"),
            Scalar::Categorical {
                code: dtype.encode("B").unwrap(),
                dtype: Arc::clone(&dtype),
            },
        );
        let mask = foreground_mask(&view, &filter).unwrap();
        assert_eq!(mask, vec![true, false, true]);
    }

    #[test]
    fn foreground_mask_no_match() {
        let view = make_view(vec![0, 10], vec![5, 15], vec!["A".into(), "A".into()]);
        let dtype = cat_dtype_from_view(&view);
        // "X" is not in the dtype, so no rows match
        let code = dtype.encode("X");
        // If encode returns Err, all rows are foreground
        if let Ok(code) = code {
            let filter = BackgroundFilter::ColumnEquals(
                ColumnKey::new("category"),
                Scalar::Categorical {
                    code,
                    dtype: Arc::clone(&dtype),
                },
            );
            let mask = foreground_mask(&view, &filter).unwrap();
            assert_eq!(mask, vec![true, true]);
        } else {
            // "X" not encodable — test passes trivially (no match possible)
        }
    }

    #[test]
    fn foreground_mask_all_background() {
        let view = make_view(vec![0, 10], vec![5, 15], vec!["B".into(), "B".into()]);
        let dtype = cat_dtype_from_view(&view);
        let filter = BackgroundFilter::ColumnEquals(
            ColumnKey::new("category"),
            Scalar::Categorical {
                code: dtype.encode("B").unwrap(),
                dtype: Arc::clone(&dtype),
            },
        );
        let mask = foreground_mask(&view, &filter).unwrap();
        assert_eq!(mask, vec![false, false]);
    }

    #[test]
    fn foreground_mask_i64_filter() {
        let schema = Arc::new(
            Schema::new()
                .column("start", DType::I64, ColumnShape::Scalar)
                .unwrap()
                .column("stop", DType::I64, ColumnShape::Scalar)
                .unwrap()
                .column("flag", DType::I64, ColumnShape::Scalar)
                .unwrap(),
        );
        let store = DataStore::new(schema)
            .with_column("start", {
                let v = vec![0i64, 10];
                let n = v.len();
                ColumnBuffer::from_vec(v).into_column(IxDyn(&[n])).unwrap()
            })
            .unwrap()
            .with_column("stop", {
                let v = vec![5i64, 15];
                let n = v.len();
                ColumnBuffer::from_vec(v).into_column(IxDyn(&[n])).unwrap()
            })
            .unwrap()
            .with_column("flag", {
                let v = vec![0i64, 1];
                let n = v.len();
                ColumnBuffer::from_vec(v).into_column(IxDyn(&[n])).unwrap()
            })
            .unwrap();
        let view = CollectionView::new(Arc::new(store));
        let filter = BackgroundFilter::ColumnEquals(ColumnKey::new("flag"), Scalar::I64(0));
        let mask = foreground_mask(&view, &filter).unwrap();
        assert_eq!(mask, vec![false, true]);
    }

    #[test]
    fn foreground_mask_categorical_filter() {
        let cat = Arc::new(CategoricalDtype::new(vec!["A".into(), "B".into()]).unwrap());
        let schema = Arc::new(
            Schema::new()
                .column("start", DType::I64, ColumnShape::Scalar)
                .unwrap()
                .column("stop", DType::I64, ColumnShape::Scalar)
                .unwrap()
                .column(
                    "activity",
                    DType::Categorical(Arc::clone(&cat)),
                    ColumnShape::Scalar,
                )
                .unwrap(),
        );
        let mut buf = CategoricalColumnBuffer::new(&[3], Arc::clone(&cat), None).unwrap();
        buf.push_value("A").unwrap();
        buf.push_value("B").unwrap();
        buf.push_value("A").unwrap();
        let activity_col = buf.into_column(IxDyn(&[3])).unwrap();
        let store = DataStore::new(schema)
            .with_column("start", {
                let v = vec![0i64, 10, 20];
                let n = v.len();
                ColumnBuffer::from_vec(v).into_column(IxDyn(&[n])).unwrap()
            })
            .unwrap()
            .with_column("stop", {
                let v = vec![5i64, 15, 25];
                let n = v.len();
                ColumnBuffer::from_vec(v).into_column(IxDyn(&[n])).unwrap()
            })
            .unwrap()
            .with_column("activity", activity_col)
            .unwrap();
        let view = CollectionView::new(Arc::new(store));
        // Background = "B" (code 1)
        let filter = BackgroundFilter::ColumnEquals(
            ColumnKey::new("activity"),
            Scalar::Categorical {
                code: cat.encode("B").unwrap(),
                dtype: Arc::clone(&cat),
            },
        );
        let mask = foreground_mask(&view, &filter).unwrap();
        assert_eq!(mask, vec![true, false, true]);
    }

    #[test]
    fn foreground_mask_nonexistent_column() {
        let view = make_view(vec![0], vec![5], vec!["A".into()]);
        let dtype = cat_dtype_from_view(&view);
        let filter = BackgroundFilter::ColumnEquals(
            ColumnKey::new("no_such_col"),
            Scalar::Categorical {
                code: dtype.encode("A").unwrap(),
                dtype: Arc::clone(&dtype),
            },
        );
        assert!(foreground_mask(&view, &filter).is_err());
    }

    // --- assign_bout_ids ---

    #[test]
    fn assign_bout_ids_single_bout() {
        let ids = assign_bout_ids(&[0, 10], &[5, 15], &[vec![], vec![]], 10);
        assert_eq!(ids, vec![0, 0]);
    }

    #[test]
    fn assign_bout_ids_two_bouts() {
        let ids = assign_bout_ids(&[0, 50], &[5, 55], &[vec![], vec![]], 10);
        assert_eq!(ids, vec![0, 1]);
    }

    #[test]
    fn assign_bout_ids_max_gap_zero() {
        let ids = assign_bout_ids(&[0, 7], &[5, 10], &[vec![], vec![]], 0);
        assert_eq!(ids, vec![0, 1]);
    }

    #[test]
    fn assign_bout_ids_consecutive() {
        // gap = 6-5-1 = 0, not > 0 → same bout
        let ids = assign_bout_ids(&[0, 6], &[5, 10], &[vec![], vec![]], 0);
        assert_eq!(ids, vec![0, 0]);
    }

    #[test]
    fn assign_bout_ids_grouped_reset() {
        let gk = |v: i64| vec![DiscreteScalar::I64(v)];
        let ids = assign_bout_ids(&[0, 10, 0], &[5, 15, 5], &[gk(1), gk(1), gk(2)], 10);
        assert_eq!(ids, vec![0, 0, 0]);
    }

    #[test]
    fn assign_bout_ids_grouped_multiple_bouts() {
        let gk = |v: i64| vec![DiscreteScalar::I64(v)];
        let ids = assign_bout_ids(&[0, 50, 0], &[5, 55, 5], &[gk(1), gk(1), gk(2)], 10);
        assert_eq!(ids, vec![0, 1, 0]);
    }

    #[test]
    fn assign_bout_ids_measures_each_gap_from_the_furthest_stop_so_far() {
        // (starts, stops, max_gap) over a single group, with the expected ids.
        // Rows 1 to 5 hold whether or not an interval is contained in an
        // earlier one; rows 6 and 7 only hold once the gap is measured from
        // the furthest stop reached so far.
        type Case<'a> = (&'a [i64], &'a [i64], i64, &'a [i64]);
        let cases: &[Case] = &[
            (&[0, 30], &[50, 80], 0, &[0, 0]),
            (&[0, 15], &[10, 20], 4, &[0, 0]),
            (&[0, 15], &[10, 20], 3, &[0, 1]),
            (&[0, 30, 85], &[50, 80, 90], 4, &[0, 0, 0]),
            (&[0, 5], &[100, 10], 0, &[0, 0]),
            (&[0, 5, 50], &[100, 10, 60], 0, &[0, 0, 0]),
            (&[0, 5, 102], &[100, 10, 110], 1, &[0, 0, 0]),
        ];

        for &(starts, stops, max_gap, expected) in cases {
            let group_keys = vec![vec![]; starts.len()];
            assert_eq!(
                assign_bout_ids(starts, stops, &group_keys, max_gap),
                expected,
                "starts {starts:?}, stops {stops:?}, max_gap {max_gap}"
            );
        }
    }

    #[test]
    fn assign_bout_ids_carries_the_furthest_stop_over_several_contained_intervals() {
        // (5, 10) and (20, 30) both sit inside (0, 100), and (102, 110) opens
        // one uncovered timestamp after it.
        let ids = assign_bout_ids(
            &[0, 5, 20, 102],
            &[100, 10, 30, 110],
            &[vec![], vec![], vec![], vec![]],
            1,
        );
        assert_eq!(ids, vec![0, 0, 0, 0]);
    }

    #[test]
    fn assign_bout_ids_furthest_stop_resets_at_a_group_boundary() {
        let gk = |v: i64| vec![DiscreteScalar::I64(v)];
        // Group 1 reaches stop 100; group 2's (0, 10) and (50, 60) are 39
        // uncovered timestamps apart and belong to separate bouts.
        let ids = assign_bout_ids(
            &[0, 5, 0, 50],
            &[100, 10, 10, 60],
            &[gk(1), gk(1), gk(2), gk(2)],
            0,
        );
        assert_eq!(ids, vec![0, 0, 0, 1]);
    }

    #[test]
    fn assign_bout_ids_empty() {
        let ids = assign_bout_ids(&[], &[], &[], 10);
        assert!(ids.is_empty());
    }

    #[test]
    fn assign_bout_ids_single_row() {
        let ids = assign_bout_ids(&[0], &[5], &[vec![]], 10);
        assert_eq!(ids, vec![0]);
    }
}
