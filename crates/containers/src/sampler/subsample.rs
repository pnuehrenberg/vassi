use std::borrow::Cow;
use std::collections::BTreeMap;
use std::sync::Arc;

use ndarray::{Array1, Array2, ShapeBuilder, s};
use rand::Rng;
use rand::seq::SliceRandom;

use crate::annotation::HasAnnotations;
use crate::category_config::CategoryConfig;
use crate::element::{Element, ElementIterable};
use crate::error::{Error, Result};
use crate::extractor::{Extractor, element_extractions};
use crate::sample_description::{Describable, IntervalInfo, SampleDescription};
use crate::split::{Proportion, resolve_sample_size};
use crate::split_indices::split_indices;
use crate::stratification::biased_stratified_subsample;

use super::dispatch_rng;
use super::indices_where::{excluded_within, merge_sorted, pick_indices_from_interval};
use super::types::{CategorySpec, Sampler};

/// The config of the sampled categories, and the new code of each old one.
///
/// The background has to be a sampled category. Without `background` it is the one
/// of `original`.
fn build_subset_config(
    original: &CategoryConfig,
    category_sizes: &BTreeMap<CategorySpec, crate::split::Proportion>,
    background: Option<&str>,
) -> Result<(CategoryConfig, BTreeMap<u8, u8>)> {
    let mut names: Vec<String> = Vec::new();
    for spec in category_sizes.keys() {
        match spec {
            CategorySpec::Single(name) => {
                if !names.contains(name) {
                    names.push(name.clone());
                }
            }
            CategorySpec::Multiple(ns) => {
                for n in ns {
                    if !names.contains(n) {
                        names.push(n.clone());
                    }
                }
            }
        }
    }

    original.subset(&names, background.unwrap_or(original.background()))
}

/// Draw rows by category. The result is sorted and holds the `pinned` rows,
/// which count toward the size of their category. `excluded` and `pinned` are
/// sorted.
///
/// A category without rows is skipped.
pub(crate) fn subsample_by_categories(
    description: &SampleDescription,
    excluded: &[usize],
    pinned: &[usize],
    category_sizes: &BTreeMap<CategorySpec, Proportion>,
    category_config: &CategoryConfig,
    min_per_stratum: usize,
    active_rng: &mut impl Rng,
) -> Result<Vec<usize>> {
    let intervals_by_cat = description.intervals_by_category()?;

    let mut specs: Vec<(&CategorySpec, Vec<u8>, &Proportion)> =
        Vec::with_capacity(category_sizes.len());
    for (spec, size) in category_sizes {
        specs.push((spec, spec.codes(category_config)?, size));
    }

    let mut pinned_per_spec = vec![0usize; specs.len()];
    for &idx in pinned {
        let interval = description.interval_for_index(idx);
        let code = interval.and_then(|i| description.intervals()[i].category_code);
        let Some(code) = code else { continue };
        if let Some(spec) = specs.iter().position(|(_, codes, _)| codes.contains(&code)) {
            pinned_per_spec[spec] += 1;
        }
    }

    let mut all_picked: Vec<usize> = pinned.to_vec();

    let combined_excluded = if pinned.is_empty() {
        Cow::Borrowed(excluded)
    } else {
        Cow::Owned(merge_sorted(excluded, pinned))
    };

    for ((spec, codes, size), n_pinned) in specs.into_iter().zip(pinned_per_spec) {
        let matching_intervals: Vec<(usize, &IntervalInfo)> = codes
            .iter()
            .filter_map(|code| intervals_by_cat.get(code))
            .flat_map(|v| v.iter().copied())
            .collect();

        if matching_intervals.is_empty() {
            continue;
        }

        let effective: Vec<usize> = matching_intervals
            .iter()
            .map(|(_, interval)| interval.len - excluded_within(interval, &combined_excluded).len())
            .collect();

        let available: usize = effective.iter().sum();
        if available == 0 {
            continue;
        }
        // The size includes the pinned rows, as in `subsample_with_rng`.
        let n = spec.resolve_size(size, available + n_pinned)?;
        let remaining = n.saturating_sub(n_pinned);
        if remaining == 0 {
            continue;
        }
        let actual_fill = remaining.min(available);
        let allocations =
            biased_stratified_subsample(&effective, actual_fill, min_per_stratum, active_rng);

        for ((_, interval), &alloc) in matching_intervals.iter().zip(allocations.iter()) {
            if alloc == 0 {
                continue;
            }
            all_picked.extend(pick_indices_from_interval(
                interval,
                alloc,
                excluded_within(interval, &combined_excluded),
                active_rng,
            ));
        }
    }

    all_picked.sort();
    all_picked.dedup();
    Ok(all_picked)
}

/// The features of the `picked` rows.
pub(crate) fn extract_rows<E: Element>(
    container: &impl ElementIterable<E>,
    picked: &[usize],
    extractor: &impl Extractor<E>,
) -> Result<Array2<f64>> {
    let n_samples = picked.len();
    let n_features = extractor.num_features();

    let extractions = element_extractions(container, extractor)?;
    let element_sizes: Vec<usize> = extractions.iter().map(|(n, _)| *n).collect();
    let per_element = split_indices(&element_sizes, picked);

    let mut x = if extractor.fortran_output() {
        Array2::<f64>::zeros((n_samples, n_features).f())
    } else {
        Array2::<f64>::zeros((n_samples, n_features))
    };

    let mut row_offset = 0;
    for ((_, extract), local_indices) in extractions.iter().zip(&per_element) {
        if local_indices.is_empty() {
            continue;
        }
        let n = local_indices.len();
        let mut x_slice = x.slice_mut(s![row_offset..row_offset + n, ..]);
        extract(local_indices, &mut x_slice);
        row_offset += n;
    }

    Ok(x)
}

impl<'a, C: Describable, R: Rng + Clone> Sampler<'a, C, R> {
    /// The pins and drawn rows that fill up the size, sorted.
    pub(super) fn subsample_with_rng(
        &self,
        size: &crate::split::Proportion,
        min_per_stratum: usize,
        active_rng: &mut impl Rng,
    ) -> Result<Vec<usize>> {
        let must_include = &*self.pinned;

        let combined_excluded = if must_include.is_empty() {
            Arc::clone(&self.excluded)
        } else {
            Arc::new(merge_sorted(&self.excluded, must_include))
        };

        let effective: Vec<usize> = self
            .description
            .intervals()
            .iter()
            .map(|interval| interval.len - excluded_within(interval, &combined_excluded).len())
            .collect();

        let available: usize = effective.iter().sum::<usize>() + must_include.len();
        if available == 0 {
            return Err(Error::NoRowsLeft {
                rows: self.description.num_samples(),
            });
        }
        let n = resolve_sample_size(size, available)?;
        let remaining_budget = n.saturating_sub(must_include.len());

        let mut picked: Vec<usize> = must_include.to_vec();

        if remaining_budget > 0 {
            let effective_available: usize = effective.iter().sum();
            let actual_fill = remaining_budget.min(effective_available);
            if actual_fill > 0 {
                let allocations = biased_stratified_subsample(
                    &effective,
                    actual_fill,
                    min_per_stratum,
                    active_rng,
                );
                for (interval, &alloc) in
                    self.description.intervals().iter().zip(allocations.iter())
                {
                    if alloc == 0 {
                        continue;
                    }
                    picked.extend(pick_indices_from_interval(
                        interval,
                        alloc,
                        excluded_within(interval, &combined_excluded),
                        active_rng,
                    ));
                }
            }
        }

        picked.sort();
        Ok(picked)
    }

    /// Draw rows from all intervals. An `rng` replaces the one of the sampler, which
    /// then stays as it is in the returned sampler.
    pub fn subsample_indices(
        &self,
        size: &crate::split::Proportion,
        min_per_stratum: usize,
        rng: Option<&mut impl Rng>,
    ) -> Result<(Vec<usize>, Self)> {
        let (picked, new_rng) = dispatch_rng!(self, rng, |active| {
            self.subsample_with_rng(size, min_per_stratum, active)?
        });
        let new_sampler = self.with_new_exclusions(picked.clone(), new_rng);
        Ok((picked, new_sampler))
    }

    /// The pins and rows from the pool that fill up the size, sorted.
    pub(super) fn subsample_from_with_rng(
        &self,
        pool: &[usize],
        size: &crate::split::Proportion,
        min_per_stratum: usize,
        active_rng: &mut impl Rng,
    ) -> Result<Vec<usize>> {
        let n_pinned = self.pinned.len();
        let no_rows = || Error::NoRowsInPool { rows: pool.len() };
        let mut picked =
            self.fill_from(pool, n_pinned, size, min_per_stratum, active_rng, no_rows)?;
        picked.extend_from_slice(&self.pinned);
        picked.sort();
        picked.dedup();
        Ok(picked)
    }

    /// Rows of `pool` that fill up `size` next to `n_pinned` pins, without the
    /// pins themselves. Excluded, pinned and out-of-range rows are never drawn.
    ///
    /// The size is resolved against the eligible rows and those `n_pinned`.
    ///
    /// Fails with `no_rows` if no row is eligible and the sampler has no pins.
    pub(super) fn fill_from(
        &self,
        pool: &[usize],
        n_pinned: usize,
        size: &crate::split::Proportion,
        min_per_stratum: usize,
        active_rng: &mut impl Rng,
        no_rows: impl FnOnce() -> Error,
    ) -> Result<Vec<usize>> {
        let total_samples = self.description.num_samples();
        let combined_excluded = if self.pinned.is_empty() {
            Arc::clone(&self.excluded)
        } else {
            Arc::new(merge_sorted(&self.excluded, &self.pinned))
        };
        let eligible = pool
            .iter()
            .copied()
            .filter(|&idx| idx < total_samples && combined_excluded.binary_search(&idx).is_err());

        let mut per_interval: Vec<Vec<usize>> = vec![Vec::new(); self.description.num_intervals()];
        for idx in eligible {
            if let Some(interval_idx) = self.description.interval_for_index(idx) {
                per_interval[interval_idx].push(idx);
            }
        }
        let interval_counts: Vec<usize> = per_interval.iter().map(|v| v.len()).collect();
        let n_eligible: usize = interval_counts.iter().sum();
        if n_eligible == 0 && self.pinned.is_empty() {
            return Err(no_rows());
        }
        if n_eligible + n_pinned == 0 {
            return Ok(Vec::new());
        }

        let n = resolve_sample_size(size, n_eligible + n_pinned)?;
        let actual_fill = n.saturating_sub(n_pinned).min(n_eligible);
        let mut picked: Vec<usize> = Vec::with_capacity(actual_fill);
        if actual_fill > 0 {
            let allocations = biased_stratified_subsample(
                &interval_counts,
                actual_fill,
                min_per_stratum,
                active_rng,
            );
            for (interval_indices, &alloc) in per_interval.iter_mut().zip(allocations.iter()) {
                if alloc == 0 {
                    continue;
                }
                let (shuffled, _) = interval_indices.partial_shuffle(active_rng, alloc);
                picked.extend_from_slice(shuffled);
            }
        }
        Ok(picked)
    }

    /// Draw rows from `pool`. Its excluded and out-of-range rows are ignored.
    pub fn subsample_indices_from(
        &self,
        pool: &[usize],
        size: &crate::split::Proportion,
        min_per_stratum: usize,
        rng: Option<&mut impl Rng>,
    ) -> Result<(Vec<usize>, Self)> {
        let (picked, new_rng) = dispatch_rng!(self, rng, |active| {
            self.subsample_from_with_rng(pool, size, min_per_stratum, active)?
        });
        let new_sampler = self.with_new_exclusions(picked.clone(), new_rng);
        Ok((picked, new_sampler))
    }

    fn sample_with_rng<E: Element>(
        &self,
        size: &crate::split::Proportion,
        min_per_stratum: usize,
        extractor: &impl Extractor<E>,
        active_rng: &mut impl Rng,
    ) -> Result<(Array2<f64>, Vec<usize>)>
    where
        C: ElementIterable<E>,
    {
        let picked = self.subsample_with_rng(size, min_per_stratum, active_rng)?;
        let x = extract_rows(self.container, &picked, extractor)?;
        Ok((x, picked))
    }

    fn sample_from_with_rng<E: Element>(
        &self,
        pool: &[usize],
        size: &crate::split::Proportion,
        min_per_stratum: usize,
        extractor: &impl Extractor<E>,
        active_rng: &mut impl Rng,
    ) -> Result<(Array2<f64>, Vec<usize>)>
    where
        C: ElementIterable<E>,
    {
        let picked = self.subsample_from_with_rng(pool, size, min_per_stratum, active_rng)?;
        let x = extract_rows(self.container, &picked, extractor)?;
        Ok((x, picked))
    }

    /// [`subsample_indices`](Self::subsample_indices) with the features of the drawn
    /// rows instead of their indices.
    pub fn sample<E: Element>(
        &self,
        size: &crate::split::Proportion,
        min_per_stratum: usize,
        extractor: &impl Extractor<E>,
        rng: Option<&mut impl Rng>,
    ) -> Result<(Array2<f64>, Self)>
    where
        C: ElementIterable<E>,
    {
        let ((x, picked), new_rng) = dispatch_rng!(self, rng, |active| {
            self.sample_with_rng(size, min_per_stratum, extractor, active)?
        });
        let new_sampler = self.with_new_exclusions(picked, new_rng);
        Ok((x, new_sampler))
    }

    /// [`subsample_indices_from`](Self::subsample_indices_from) with the features of
    /// the drawn rows instead of their indices.
    pub fn sample_from<E: Element>(
        &self,
        pool: &[usize],
        size: &crate::split::Proportion,
        min_per_stratum: usize,
        extractor: &impl Extractor<E>,
        rng: Option<&mut impl Rng>,
    ) -> Result<(Array2<f64>, Self)>
    where
        C: ElementIterable<E>,
    {
        let ((x, picked), new_rng) = dispatch_rng!(self, rng, |active| {
            self.sample_from_with_rng(pool, size, min_per_stratum, extractor, active)?
        });
        let new_sampler = self.with_new_exclusions(picked, new_rng);
        Ok((x, new_sampler))
    }
}

impl<'a, C: Describable + HasAnnotations, R: Rng + Clone> Sampler<'a, C, R> {
    /// Draw rows by category. A size for several categories is the size of their
    /// joint sample.
    ///
    /// Returns the rows, the config of the sampled categories and the next sampler.
    pub fn subsample_indices_by_categories(
        &self,
        category_sizes: &BTreeMap<CategorySpec, crate::split::Proportion>,
        min_per_stratum: usize,
        background: Option<&str>,
        rng: Option<&mut impl Rng>,
    ) -> Result<(Vec<usize>, CategoryConfig, Self)> {
        let (indices, subset_config, _remap, new_sampler) = self
            .subsample_indices_by_categories_inner(
                category_sizes,
                min_per_stratum,
                background,
                rng,
            )?;
        Ok((indices, subset_config, new_sampler))
    }

    /// Also returns the new code of each category code.
    #[allow(clippy::type_complexity)]
    fn subsample_indices_by_categories_inner(
        &self,
        category_sizes: &BTreeMap<CategorySpec, crate::split::Proportion>,
        min_per_stratum: usize,
        background: Option<&str>,
        rng: Option<&mut impl Rng>,
    ) -> Result<(Vec<usize>, CategoryConfig, BTreeMap<u8, u8>, Self)> {
        let category_config = self.container.category_config();
        let (subset_config, remap) =
            build_subset_config(category_config, category_sizes, background)?;
        let (picked, new_rng) = dispatch_rng!(self, rng, |active| {
            subsample_by_categories(
                &self.description,
                &self.excluded,
                &self.pinned,
                category_sizes,
                category_config,
                min_per_stratum,
                active,
            )?
        });
        let new_sampler = self.with_new_exclusions(picked.clone(), new_rng);
        Ok((picked, subset_config, remap, new_sampler))
    }

    /// [`subsample_indices_by_categories`](Self::subsample_indices_by_categories)
    /// with the features and the labels of the drawn rows. The labels are codes of
    /// the returned config.
    pub fn sample_by_categories<E2: Element>(
        &self,
        category_sizes: &BTreeMap<CategorySpec, crate::split::Proportion>,
        min_per_stratum: usize,
        extractor: &impl Extractor<E2>,
        background: Option<&str>,
        rng: Option<&mut impl Rng>,
    ) -> Result<(Array2<f64>, Array1<u8>, CategoryConfig, Self)>
    where
        C: ElementIterable<E2>,
    {
        let (indices, subset_config, remap, new_sampler) = self
            .subsample_indices_by_categories_inner(
                category_sizes,
                min_per_stratum,
                background,
                rng,
            )?;

        let container_y = self.container.y();
        let y_result: Result<Vec<u8>> = indices
            .iter()
            .map(|&i| {
                let old_code = container_y
                    .code(i)
                    .ok_or(Error::UnlabeledSample { index: i })?;
                remap.get(&old_code).copied().ok_or_else(|| {
                    let category = self
                        .container
                        .category_config()
                        .decode(old_code)
                        .unwrap_or("?")
                        .to_string();
                    Error::MandatoryIndexNotInSubset { index: i, category }
                })
            })
            .collect();
        let y = Array1::from_vec(y_result?);

        let x = extract_rows(self.container, &indices, extractor)?;
        Ok((x, y, subset_config, new_sampler))
    }
}
