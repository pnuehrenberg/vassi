use std::collections::BTreeMap;
use std::collections::btree_map::Entry;

use columnar_store::{ColumnKey, DiscreteScalar};

use crate::error::{Error, Result};
use crate::ops::helpers::{
    build_table_with_replaced_intervals, extract_group_keys, validate_group_columns,
    validate_same_group_dtypes,
};
use crate::table::IntervalTable;
use crate::types::{Bounds, IntervalBound};

/// Bounds that were checked against the table they apply to.
pub(crate) enum GroupBounds<S: IntervalBound> {
    /// The same (start, stop) for every group.
    Uniform(S::Value, S::Value),
    /// (start, stop) by group key.
    PerGroup(BTreeMap<Vec<DiscreteScalar>, (S::Value, S::Value)>),
}

impl<S: IntervalBound> GroupBounds<S> {
    /// Check `bounds` and `group_by` for `table`.
    ///
    /// `clip` and `densify` both start here and report the same mistake first,
    /// whether the table has rows or not.
    pub(crate) fn new(
        table: &IntervalTable<S>,
        bounds: &Bounds<S>,
        group_by: &[ColumnKey],
    ) -> Result<Self> {
        if let Bounds::Uniform(start, stop) = *bounds
            && (S::is_nan(start) || S::is_nan(stop) || start > stop)
        {
            return Err(Error::InvalidBounds {
                start: start.to_string(),
                stop: stop.to_string(),
            });
        }
        validate_group_columns(table.view(), group_by)?;

        let bounds_table = match bounds {
            Bounds::Uniform(start, stop) => return Ok(Self::Uniform(*start, *stop)),
            Bounds::PerGroup(bounds_table) => bounds_table,
        };
        if group_by.is_empty() {
            return Err(Error::PerGroupRequiresGroupBy);
        }
        validate_group_columns(bounds_table.view(), group_by)
            .map_err(|err| err.missing_in("table of bounds"))?;
        validate_same_group_dtypes(table.view(), bounds_table.view(), group_by)?;

        let starts = S::start(bounds_table.view())?;
        let stops = S::stop(bounds_table.view())?;
        let mut by_group = BTreeMap::new();
        for (row, group_key) in extract_group_keys(bounds_table.view(), group_by)?
            .into_iter()
            .enumerate()
        {
            match by_group.entry(group_key) {
                Entry::Occupied(entry) => {
                    let schema = bounds_table.view().schema();
                    let group = schema.describe_group(group_by, entry.key());
                    return Err(Error::DuplicateGroupKey(group));
                }
                Entry::Vacant(entry) => entry.insert((starts[row], stops[row])),
            };
        }
        Ok(Self::PerGroup(by_group))
    }

    /// The bounds of a group, `None` for a group without a row of bounds.
    pub(crate) fn of(&self, group_key: &[DiscreteScalar]) -> Option<(S::Value, S::Value)> {
        match self {
            Self::Uniform(start, stop) => Some((*start, *stop)),
            Self::PerGroup(by_group) => by_group.get(group_key).copied(),
        }
    }
}

/// Clamp each interval to the bounds of its group. Rows outside of the bounds
/// and rows of a group without bounds are dropped.
pub(crate) fn clip_to_group_bounds<S: IntervalBound>(
    table: &IntervalTable<S>,
    bounds: &GroupBounds<S>,
    group_by: &[ColumnKey],
) -> Result<IntervalTable<S>> {
    let starts = S::start(table.view())?;
    let stops = S::stop(table.view())?;
    let row_bounds: Vec<Option<(S::Value, S::Value)>> = match bounds {
        GroupBounds::Uniform(start, stop) => vec![Some((*start, *stop)); table.len()],
        GroupBounds::PerGroup(_) => extract_group_keys(table.view(), group_by)?
            .iter()
            .map(|group_key| bounds.of(group_key))
            .collect(),
    };

    let mut new_starts = Vec::new();
    let mut new_stops = Vec::new();
    let mut kept_rows = Vec::new();
    for (row, bounds) in row_bounds.into_iter().enumerate() {
        let Some((bound_start, bound_stop)) = bounds else {
            continue;
        };
        let start = if starts[row] > bound_start {
            starts[row]
        } else {
            bound_start
        };
        let stop = if stops[row] < bound_stop {
            stops[row]
        } else {
            bound_stop
        };
        if start <= stop {
            new_starts.push(start);
            new_stops.push(stop);
            kept_rows.push(row);
        }
    }

    build_table_with_replaced_intervals::<S>(table.view(), &kept_rows, new_starts, new_stops)?
        .sort(group_by)
}

/// Implementation of the clip operation.
pub(crate) fn clip_impl<S: IntervalBound>(
    table: &IntervalTable<S>,
    bounds: &Bounds<S>,
    group_by: &[ColumnKey],
) -> Result<IntervalTable<S>> {
    let bounds = GroupBounds::new(table, bounds, group_by)?;
    clip_to_group_bounds(table, &bounds, group_by)
}
