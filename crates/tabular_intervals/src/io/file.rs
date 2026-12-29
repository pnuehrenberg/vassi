// Arrow IPC file persistence for IntervalTable.

use std::path::Path;

use columnar_store::{CollectionView, DataStore, ReadOptions};

use crate::error::Result;
use crate::table::IntervalTable;
use crate::types::IntervalBound;

pub(crate) fn to_file_impl<S: IntervalBound>(table: &IntervalTable<S>, path: &Path) -> Result<()> {
    let store = table.view().to_store()?;
    store.to_file(path)?;
    Ok(())
}

pub(crate) fn from_file_impl<S: IntervalBound>(
    path: &Path,
    options: ReadOptions,
) -> Result<IntervalTable<S>> {
    let store = DataStore::from_file(path, options)?;
    let view = CollectionView::new(store);
    IntervalTable::from_view(view)
}
