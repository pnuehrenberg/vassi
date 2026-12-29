use std::collections::BTreeMap;
use std::sync::Arc;

use ndarray::Array2;
use rand::Rng;

use crate::category_config::CategoryConfig;
use crate::element::Container;
use crate::error::Result;
use crate::extractor::Extractor;
use crate::sample_description::SampleDescription;
use crate::sampler::{CategorySpec, extract_rows, sorted_rows, subsample_by_categories};
use crate::split::Proportion;

use super::{ByTarget, MultiTarget, Named, TargetCodes, TargetDataset, check_targets, try_map};

/// Training rows with labels for several targets.
#[derive(Clone, Debug)]
pub struct TargetSample {
    /// One row per sample and one column per feature.
    pub x: Array2<f64>,
    /// One row per sample and one column per target.
    pub y: TargetCodes,
    /// The categories that the codes in each column of `y` index into.
    pub category_configs: ByTarget<Arc<CategoryConfig>>,
}

impl<D: TargetDataset> MultiTarget<D> {
    /// Draw rows by the categories of some targets. The result is sorted.
    ///
    /// The targets are drawn in order, and the drawn rows depend on it. Rows
    /// drawn for the targets before and `pinned` rows count toward a size and
    /// are never cut, which makes every size a lower bound. A category without
    /// rows is skipped.
    pub fn subsample_by_categories(
        &self,
        category_sizes: &BTreeMap<String, BTreeMap<CategorySpec, Proportion>>,
        pinned: Vec<usize>,
        min_per_stratum: usize,
        rng: &mut impl Rng,
    ) -> Result<Vec<usize>> {
        check_targets(
            "category_sizes",
            &self.names(),
            category_sizes.keys(),
            Named::AnyOf,
        )?;
        let mut rows = sorted_rows(pinned, self.first().num_samples())?;
        let sized = self
            .iter()
            .filter_map(|(name, dataset)| Some((name, (dataset, category_sizes.get(name)?))));
        let draws = try_map(sized, |_, (dataset, sizes)| {
            let (config, description) = (dataset.category_config(), dataset.describe());
            check_sizes(sizes, config, &description)?;
            Ok((sizes, config, description))
        })?;
        for (name, (sizes, config, description)) in &draws {
            rows = subsample_by_categories(
                description,
                &[],
                &rows,
                sizes,
                config,
                min_per_stratum,
                rng,
            )
            .map_err(|error| error.in_target(name))?;
        }
        Ok(rows)
    }

    /// Draw rows as [`subsample_by_categories`](Self::subsample_by_categories)
    /// does, with their features and the labels of every target.
    #[allow(private_bounds)]
    pub fn sample_by_categories(
        &self,
        category_sizes: &BTreeMap<String, BTreeMap<CategorySpec, Proportion>>,
        extractor: &impl Extractor<<D as Container>::Elem>,
        pinned: Vec<usize>,
        min_per_stratum: usize,
        rng: &mut impl Rng,
    ) -> Result<TargetSample> {
        let rows = self.subsample_by_categories(category_sizes, pinned, min_per_stratum, rng)?;
        Ok(TargetSample {
            x: extract_rows(&**self.first(), &rows, extractor)?,
            y: self.codes(Some(&rows))?,
            category_configs: self.category_configs(),
        })
    }
}

/// Fail for a size that gives no row of a category that has rows.
fn check_sizes(
    sizes: &BTreeMap<CategorySpec, Proportion>,
    config: &CategoryConfig,
    description: &SampleDescription,
) -> Result<()> {
    let intervals = description.intervals_by_category()?;
    for (spec, size) in sizes {
        let codes = spec.codes(config)?;
        let matching = codes
            .iter()
            .filter_map(|code| intervals.get(code))
            .flatten();
        let rows: usize = matching.map(|(_, interval)| interval.len).sum();
        if rows > 0 {
            spec.resolve_size(size, rows)?;
        }
    }
    Ok(())
}
