use columnar_store::{CollectionView, Column, ColumnKey, DType, DiscreteScalar, Schema};

use crate::error::Result;
use crate::table::IntervalTable;
use crate::types::{Float, Integer, MergeCondition};

/// Partitioned result: group keys + sub-tables, plus a reference to the schema
/// for converting group keys to Python objects.
pub(crate) type Partitions<'a> = (Vec<(Vec<DiscreteScalar>, InnerTable)>, &'a Schema);

pub enum InnerTable {
    Float(IntervalTable<Float>),
    Integer(IntervalTable<Integer>),
}

/// Dispatch on both variants, binding `v`.
macro_rules! dispatch {
    ($self:expr, |$v:ident| $body:expr) => {
        match $self {
            InnerTable::Float($v) => $body,
            InnerTable::Integer($v) => $body,
        }
    };
}

impl InnerTable {
    pub fn as_integer(&self) -> Option<&IntervalTable<Integer>> {
        match self {
            InnerTable::Integer(v) => Some(v),
            _ => None,
        }
    }

    /// Return the integer representation: clone if already integer, or promote a
    /// float table whose bounds are all integer-valued. Errors otherwise.
    pub fn to_integer(&self) -> Result<IntervalTable<Integer>> {
        match self {
            InnerTable::Integer(v) => Ok(v.clone()),
            InnerTable::Float(v) => v.promote_integer_valued(),
        }
    }

    // --- Accessors ---
    pub(crate) fn len(&self) -> usize {
        dispatch!(self, |v| v.len())
    }
    pub(crate) fn is_empty(&self) -> bool {
        dispatch!(self, |v| v.is_empty())
    }
    pub(crate) fn view(&self) -> &CollectionView {
        dispatch!(self, |v| v.view())
    }
    pub(crate) fn dtype_for(&self, key: &ColumnKey) -> Result<&DType> {
        dispatch!(self, |v| v.dtype_for(key))
    }

    // --- State transitions (return same variant) ---
    pub(crate) fn sort(&self, group_by: &[ColumnKey]) -> Result<Self> {
        match self {
            InnerTable::Float(v) => Ok(InnerTable::Float(v.sort(group_by)?)),
            InnerTable::Integer(v) => Ok(InnerTable::Integer(v.sort(group_by)?)),
        }
    }

    pub(crate) fn with_sorted_start(&self) -> Result<Self> {
        match self {
            InnerTable::Float(v) => Ok(InnerTable::Float(v.clone().with_sorted_start()?)),
            InnerTable::Integer(v) => Ok(InnerTable::Integer(v.clone().with_sorted_start()?)),
        }
    }

    pub(crate) fn with_column(&self, name: &str, data: Column) -> Result<Self> {
        match self {
            InnerTable::Float(v) => Ok(InnerTable::Float(v.clone().with_column(name, data)?)),
            InnerTable::Integer(v) => Ok(InnerTable::Integer(v.clone().with_column(name, data)?)),
        }
    }

    pub(crate) fn merge(
        &self,
        group_by: &[ColumnKey],
        cond: Option<MergeCondition>,
    ) -> Result<Self> {
        match self {
            InnerTable::Float(v) => Ok(InnerTable::Float(v.merge(group_by, cond)?)),
            InnerTable::Integer(v) => Ok(InnerTable::Integer(v.merge(group_by, cond)?)),
        }
    }

    pub(crate) fn select_mask(&self, mask: &[bool]) -> Result<Self> {
        match self {
            InnerTable::Float(v) => Ok(InnerTable::Float(v.select_mask(mask)?)),
            InnerTable::Integer(v) => Ok(InnerTable::Integer(v.select_mask(mask)?)),
        }
    }

    pub(crate) fn select_indices(&self, indices: &[usize]) -> Result<Self> {
        match self {
            InnerTable::Float(v) => Ok(InnerTable::Float(v.select_indices(indices)?)),
            InnerTable::Integer(v) => Ok(InnerTable::Integer(v.select_indices(indices)?)),
        }
    }

    pub(crate) fn select_metadata_columns(&self, keys: &[&str]) -> Result<Self> {
        match self {
            InnerTable::Float(v) => Ok(InnerTable::Float(v.select_metadata_columns(keys)?)),
            InnerTable::Integer(v) => Ok(InnerTable::Integer(v.select_metadata_columns(keys)?)),
        }
    }

    pub(crate) fn slice(&self, range: std::ops::Range<usize>) -> Result<Self> {
        match self {
            InnerTable::Float(v) => Ok(InnerTable::Float(v.slice(range)?)),
            InnerTable::Integer(v) => Ok(InnerTable::Integer(v.slice(range)?)),
        }
    }

    pub(crate) fn select_ranges(&self, ranges: &[std::ops::Range<usize>]) -> Result<Self> {
        match self {
            InnerTable::Float(v) => Ok(InnerTable::Float(v.select_ranges(ranges)?)),
            InnerTable::Integer(v) => Ok(InnerTable::Integer(v.select_ranges(ranges)?)),
        }
    }

    // --- Partitioning ---
    pub(crate) fn partition_by(&self, group_keys: &[ColumnKey]) -> Result<Partitions<'_>> {
        self.partition_impl(group_keys, false)
    }

    pub(crate) fn partition_by_sorted(&self, group_keys: &[ColumnKey]) -> Result<Partitions<'_>> {
        self.partition_impl(group_keys, true)
    }

    fn partition_impl(&self, group_keys: &[ColumnKey], sorted: bool) -> Result<Partitions<'_>> {
        match self {
            InnerTable::Float(v) => {
                let schema = v.view().schema();
                let partitions = if sorted {
                    v.partition_by_sorted(group_keys)?
                } else {
                    v.partition_by(group_keys)?
                };
                Ok((
                    partitions
                        .into_iter()
                        .map(|(k, t)| (k, InnerTable::Float(t)))
                        .collect(),
                    schema,
                ))
            }
            InnerTable::Integer(v) => {
                let schema = v.view().schema();
                let partitions = if sorted {
                    v.partition_by_sorted(group_keys)?
                } else {
                    v.partition_by(group_keys)?
                };
                Ok((
                    partitions
                        .into_iter()
                        .map(|(k, t)| (k, InnerTable::Integer(t)))
                        .collect(),
                    schema,
                ))
            }
        }
    }

    // --- Persistence ---
    pub(crate) fn to_file(&self, path: &std::path::Path) -> Result<()> {
        dispatch!(self, |v| v.to_file(path))
    }

    pub(crate) fn to_csv<W: std::io::Write>(&self, writer: W) -> Result<()> {
        dispatch!(self, |v| v.to_csv(writer))
    }

    // --- Validation (no state change) ---
    pub(crate) fn check(&self, group_by: &[ColumnKey]) -> Result<()> {
        dispatch!(self, |v| v.check(group_by))
    }

    pub(crate) fn check_sorted(&self, group_by: &[ColumnKey]) -> Result<()> {
        dispatch!(self, |v| v.check_sorted(group_by))
    }
}
