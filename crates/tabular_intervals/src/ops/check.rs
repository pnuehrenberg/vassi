use columnar_store::ColumnKey;
use rayon::prelude::*;

use crate::error::{Error, Result, check_duration};
use crate::ops::helpers::validate_group_columns;
use crate::table::IntervalTable;
use crate::types::IntervalBound;

/// Check validity: sorts first, then delegates to check_sorted_impl.
pub(crate) fn check_impl<S: IntervalBound>(
    table: &IntervalTable<S>,
    group_by: &[ColumnKey],
) -> Result<()> {
    let sorted = table.sort(group_by)?;
    check_sorted_impl(&sorted, group_by)
}

/// Check validity assuming data is already sorted by [group_by..., start].
pub(crate) fn check_sorted_impl<S: IntervalBound>(
    table: &IntervalTable<S>,
    group_by: &[ColumnKey],
) -> Result<()> {
    validate_group_columns(table.view(), group_by)?;

    if table.is_empty() {
        return Ok(());
    }

    if group_by.is_empty() {
        check_group::<S>(table)?;
    } else {
        let groups = table.partition_by_sorted(group_by)?;
        groups.par_iter().try_for_each(|(key, sub_table)| {
            check_group::<S>(sub_table)
                .map_err(|err| err.in_group(table.view().schema(), group_by, key))
        })?;
    }

    Ok(())
}

/// Validate that intervals have valid durations, are sorted by start and do not
/// overlap.
///
/// Works on pre-extracted start/stop slices to avoid redundant column extraction.
/// Used by both `check_group` (generic validation) and `densify`
/// (per-group processing where slices are already extracted for gap detection).
pub(crate) fn check_sorted_slices<V: PartialOrd + std::fmt::Display>(
    starts: &[V],
    stops: &[V],
) -> Result<()> {
    let n = starts.len();

    for i in 0..n {
        check_duration(i, &starts[i], &stops[i])?;
        if i > 0 && starts[i] < starts[i - 1] {
            return Err(Error::UnsortedIntervals {
                row: i - 1,
                start: starts[i - 1].to_string(),
                next_start: starts[i].to_string(),
                label: None,
            });
        }
    }

    // Overlap check: consecutive pairs
    let bounds = |row: usize| (starts[row].to_string(), stops[row].to_string());
    for i in 0..n.saturating_sub(1) {
        if starts[i + 1] <= stops[i] {
            return Err(Error::OverlappingIntervals {
                row_a: i,
                row_b: i + 1,
                bounds: Box::new([i, i + 1].map(bounds)),
                label: None,
            });
        }
    }

    Ok(())
}

fn check_group<S: IntervalBound>(table: &IntervalTable<S>) -> Result<()> {
    if table.is_empty() {
        return Ok(());
    }

    let starts = S::start(table.view())?;
    let stops = S::stop(table.view())?;
    check_sorted_slices(&starts, &stops)
}
