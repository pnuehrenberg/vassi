use std::collections::BTreeMap;

use rand::Rng;

use crate::dataset::selection::{CoveredTarget, Partitioning};
use crate::error::Result;
use crate::split::{Coverage, Proportion, UnitGrouping};

use super::{MultiTarget, Named, TargetDataset, check_targets};

impl<D: TargetDataset> MultiTarget<D> {
    /// Divide the actors in two. Every target has the same actors in each part.
    ///
    /// `categories` names the categories that both parts have to hold, for some
    /// of the targets. `None` requires every category of every target. The
    /// parts depend on the order of the targets. All targets together have at
    /// most 256 categories, required or not.
    pub fn split(
        &self,
        size: &Proportion,
        categories: Option<&BTreeMap<String, Vec<String>>>,
        grouping: Option<&UnitGrouping>,
        rng: &mut impl Rng,
    ) -> Result<(Self, Self)> {
        self.partitioning(categories, grouping)?
            .split(size, rng, |actors, mode| self.with_selection(actors, mode))
    }

    /// Divide the actors into `k` folds and return the complement and the data
    /// of each.
    ///
    /// `categories` names the categories that every fold and its complement
    /// have to hold, as in [`split`](Self::split).
    pub fn k_fold(
        &self,
        k: usize,
        categories: Option<&BTreeMap<String, Vec<String>>>,
        grouping: Option<&UnitGrouping>,
        rng: &mut impl Rng,
    ) -> Result<Vec<(Self, Self)>> {
        self.partitioning(categories, grouping)?
            .k_fold(k, rng, |actors, mode| self.with_selection(actors, mode))
    }

    pub(super) fn partitioning<'g>(
        &self,
        categories: Option<&BTreeMap<String, Vec<String>>>,
        grouping: Option<&'g UnitGrouping>,
    ) -> Result<Partitioning<'g>> {
        if let Some(categories) = categories {
            check_targets("categories", &self.names(), categories.keys(), Named::AnyOf)?;
        }
        let targets = self.iter().map(|(name, dataset)| {
            let required = categories.map(|c| c.get(name).map_or(&[][..], Vec::as_slice));
            CoveredTarget::new(&**dataset, required).named(name)
        });
        let coverage = Coverage::new(targets.collect())?;
        Ok(Partitioning::new(&**self.first(), Some(coverage), grouping))
    }
}
