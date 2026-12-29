use std::cmp::Ordering;

use columnar_store::ColumnKey;
use rayon::prelude::*;

use crate::error::Result;
use crate::ops::helpers::extract_discrete_column;
use crate::table::IntervalTable;
use crate::types::IntervalBound;

/// Sort by start only, no group column lookups.
pub(crate) fn sort_by_start_impl<S: IntervalBound>(
    table: &IntervalTable<S>,
) -> Result<IntervalTable<S>> {
    let n = table.len();
    if n <= 1 {
        return Ok(IntervalTable::from_view_unchecked(table.view().clone()));
    }

    let view = table.view();
    let starts = S::start(view)?;

    let mut indices: Vec<usize> = (0..n).collect();
    indices.par_sort_by(|&a, &b| starts[a].partial_cmp(&starts[b]).unwrap_or(Ordering::Equal));

    let new_view = view.select_indices(&indices)?;
    Ok(IntervalTable::from_view_unchecked(new_view))
}

/// Fallible — validates group columns, sorts by [group_by..., start].
pub(crate) fn sort_grouped_impl<S: IntervalBound>(
    table: &IntervalTable<S>,
    group_by: &[ColumnKey],
) -> Result<IntervalTable<S>> {
    // Validate group columns exist before the empty check
    crate::ops::helpers::validate_group_columns(table.view(), group_by)?;

    let n = table.len();
    if n <= 1 {
        return Ok(IntervalTable::from_view_unchecked(table.view().clone()));
    }

    let view = table.view();

    // Extract group columns (fallible — errors on invalid/unknown columns)
    let group_cols: Vec<Vec<_>> = group_by
        .iter()
        .map(|key| extract_discrete_column(view, key))
        .collect::<Result<Vec<_>>>()?;

    let starts = S::start(view)?;

    let mut indices: Vec<usize> = (0..n).collect();
    indices.par_sort_by(|&a, &b| {
        // Compare group columns first
        for gc in &group_cols {
            let cmp = gc[a].cmp(&gc[b]);
            if cmp != Ordering::Equal {
                return cmp;
            }
        }
        // Then compare start
        starts[a].partial_cmp(&starts[b]).unwrap_or(Ordering::Equal)
    });

    let new_view = view.select_indices(&indices)?;
    Ok(IntervalTable::from_view_unchecked(new_view))
}
