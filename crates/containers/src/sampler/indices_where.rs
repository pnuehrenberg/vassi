use std::collections::BTreeMap;
use std::sync::Arc;

use rand::Rng;
use rand::seq::SliceRandom;

use crate::Id;
use crate::annotation::{Annotated, HasAnnotations};
use crate::category_config::{CategoryConfig, encode_category};
use crate::dataset::Dataset;
use crate::element::{Dyad, Element, HasMetadata};
use crate::error::{Error, Result};
use crate::group::Group;
use crate::group_metrics::{
    DistanceMatrix, dataset_distance_matrices, group_distance_matrix, neighbor_rank,
};
use crate::observations::Observations;
use crate::sample_description::{Describable, IntervalInfo};
use crate::split::Proportion;

use crate::prediction::PredictionState;

use super::dispatch_rng;
use super::types::{InteractionScope, Sampler};

impl<'a, P: PredictionState, R: Rng + Clone>
    Sampler<'a, Group<Dyad<Annotated, P>, Annotated, P>, R>
{
    /// The rows that pass all filters and are not excluded, sorted. Nothing is
    /// drawn.
    ///
    /// - `category`: rows with one of the categories.
    /// - `neighbor_rank_filter`: rows where the recipient has one of the ranks
    ///   among the neighbors of the actor.
    /// - `not_directed_at_recipient`: rows labeled background.
    ///
    /// A filter by rank also returns the distances for the next call.
    #[allow(clippy::type_complexity)]
    pub fn where_(
        &self,
        keypoint_key: &columnar_store::ColumnKey,
        category: Option<InteractionScope<'_>>,
        neighbor_rank_filter: Option<&[i32]>,
        not_directed_at_recipient: bool,
        dm: Option<&Arc<DistanceMatrix>>,
    ) -> Result<(Vec<usize>, Option<Arc<DistanceMatrix>>)> {
        self.container.with_precached_annotations(None);
        let cat_config = self.container.category_config();
        let background_code = cat_config.background_code()?;

        let target_codes = codes_of_scope(cat_config, category.as_ref())?;
        let is_any_dyad = matches!(&category, Some(InteractionScope::AnyDyad(_)));

        // A group without samples has no distance matrix.
        let dm_arc: Option<Arc<DistanceMatrix>> = if neighbor_rank_filter.is_some() {
            match dm {
                Some(existing) => Some(Arc::clone(existing)),
                None if self.container.num_samples() == 0 => None,
                None => Some(Arc::new(group_distance_matrix(
                    self.container,
                    &keypoint_key.clone().into(),
                    None,
                )?)),
            }
        } else {
            None
        };

        let mut filtered_indices: Vec<usize> = Vec::new();
        let mut global_offset: usize = 0;

        for ((actor_id, recipient_id), element) in self.container.iter() {
            let n = element.num_samples();
            if n == 0 {
                continue;
            }
            let start_ts = element.trajectory().start_timestamp();
            let stop_ts = element.trajectory().end_timestamp();

            let mut mask = vec![true; n];

            if let Some(ref codes) = target_codes {
                let mut shown = vec![false; n];
                for ((other_actor, other_recipient), other) in self.container.iter() {
                    if other_actor == actor_id && (is_any_dyad || other_recipient == recipient_id) {
                        mark_annotated(&mut shown, other.annotations(), start_ts, |code| {
                            codes.contains(&code)
                        })?;
                    }
                }
                mask = shown;
            }

            if not_directed_at_recipient {
                let mut background = vec![false; n];
                mark_annotated(&mut background, element.annotations(), start_ts, |code| {
                    code == background_code
                })?;
                for (m, b) in mask.iter_mut().zip(&background) {
                    *m = *m && *b;
                }
            }

            if let Some(rank_filter) = neighbor_rank_filter {
                let dm_ref = dm_arc
                    .as_ref()
                    .expect("dm_arc is Some when neighbor_rank_filter is Some");
                let ranks = neighbor_rank(
                    dm_ref,
                    actor_id,
                    recipient_id,
                    self.container.actor_dtype(),
                    start_ts,
                    stop_ts,
                )?;
                for (f, m) in mask.iter_mut().enumerate() {
                    if !rank_filter.contains(&ranks[f]) {
                        *m = false;
                    }
                }
            }

            for (f, &m) in mask.iter().enumerate() {
                let global_idx = global_offset + f;
                if m && self.excluded.binary_search(&global_idx).is_err() {
                    filtered_indices.push(global_idx);
                }
            }

            global_offset += n;
        }

        Ok((filtered_indices, dm_arc))
    }

    /// Draw rows where the actor shows a foreground category in another dyad and
    /// this one is background, with one size per key of neighbor ranks. See
    /// `Sampler::subsample_per_rank`.
    pub fn subsample_foreground_with_other(
        &self,
        keypoint_key: &columnar_store::ColumnKey,
        size_per_rank: &BTreeMap<Vec<i32>, Proportion>,
        min_per_stratum: usize,
        dm: Option<&Arc<DistanceMatrix>>,
        rng: Option<&mut impl Rng>,
    ) -> Result<(Vec<usize>, Arc<DistanceMatrix>, Self)> {
        let foreground = self.container.category_config().foreground_categories()?;
        self.subsample_per_rank(
            size_per_rank,
            min_per_stratum,
            dm.cloned(),
            rng,
            || group_distance_matrix(self.container, &keypoint_key.clone().into(), None),
            |ranks, dm| {
                let category = Some(InteractionScope::AnyDyad(&foreground));
                self.where_(keypoint_key, category, Some(ranks), true, dm)
            },
        )
    }
}

impl<'a, P: PredictionState, R: Rng + Clone>
    Sampler<'a, Dataset<Dyad<Annotated, P>, Annotated, P>, R>
{
    /// The filter of the groups, with rows of the dataset. Groups without samples
    /// have no distances.
    #[allow(clippy::type_complexity)]
    pub fn where_(
        &self,
        keypoint_key: &columnar_store::ColumnKey,
        category: Option<InteractionScope<'_>>,
        neighbor_rank: Option<&[i32]>,
        not_directed_at_recipient: bool,
        dm: Option<&Arc<BTreeMap<Id, Arc<DistanceMatrix>>>>,
    ) -> Result<(Vec<usize>, Option<Arc<BTreeMap<Id, Arc<DistanceMatrix>>>>)> {
        self.container.with_precached_annotations(None);
        // An unknown category fails before the distances are computed.
        codes_of_scope(self.container.category_config(), category.as_ref())?;
        let distances = match neighbor_rank {
            Some(_) => {
                let given = dm.map(|given| BTreeMap::clone(given)).unwrap_or_default();
                let keypoints = keypoint_key.clone().into();
                let distances = dataset_distance_matrices(self.container, &keypoints, None, given)?;
                Some(Arc::new(distances))
            }
            None => None,
        };
        let mut all_indices = Vec::new();
        let mut offset: usize = 0;

        for (group_id, group) in self.container.iter() {
            let group_samples = group.num_samples();

            let group_excluded: Vec<usize> = self
                .excluded
                .iter()
                .filter(|&&idx| idx >= offset && idx < offset + group_samples)
                .map(|&idx| idx - offset)
                .collect();

            let group_sampler = Sampler {
                container: group,
                description: Arc::new(group.describe()),
                excluded: Arc::new(group_excluded),
                pinned: Arc::new(Vec::new()),
                rng: self.rng.clone(),
            };

            let (group_indices, _) = group_sampler.where_(
                keypoint_key,
                category.clone(),
                neighbor_rank,
                not_directed_at_recipient,
                distances.as_ref().and_then(|dm| dm.get(group_id)),
            )?;

            all_indices.extend(group_indices.iter().map(|&idx| idx + offset));

            offset += group_samples;
        }

        Ok((all_indices, distances))
    }

    /// The draw of a group, over all groups. See `Sampler::subsample_per_rank`.
    #[allow(clippy::type_complexity)]
    pub fn subsample_foreground_with_other(
        &self,
        keypoint_key: &columnar_store::ColumnKey,
        size_per_rank: &BTreeMap<Vec<i32>, Proportion>,
        min_per_stratum: usize,
        dm: Option<&Arc<BTreeMap<Id, Arc<DistanceMatrix>>>>,
        rng: Option<&mut impl Rng>,
    ) -> Result<(Vec<usize>, Arc<BTreeMap<Id, Arc<DistanceMatrix>>>, Self)> {
        let foreground = self.container.category_config().foreground_categories()?;
        let keypoints = keypoint_key.clone().into();
        let distances = |given| dataset_distance_matrices(self.container, &keypoints, None, given);
        self.subsample_per_rank(
            size_per_rank,
            min_per_stratum,
            dm.map(|given| distances(BTreeMap::clone(given)).map(Arc::new))
                .transpose()?,
            rng,
            || distances(BTreeMap::new()),
            |ranks, dm| {
                let category = Some(InteractionScope::AnyDyad(&foreground));
                self.where_(keypoint_key, category, Some(ranks), true, dm)
            },
        )
    }
}

impl<C: Describable, R: Rng + Clone> Sampler<'_, C, R> {
    /// Draw one size per key of neighbor ranks, each from the rows that `bucket`
    /// finds for the ranks. Returns the drawn rows and the pins, sorted.
    ///
    /// `D` holds the distances: one matrix for a group, one per group for a
    /// dataset. `distances` computes them for an empty mapping, which draws
    /// nothing and leaves the pins in place.
    ///
    /// Every pin is returned. It counts toward the size of the first key, in
    /// ascending order, whose bucket holds it. A row in the buckets of two keys
    /// can be drawn for both and is returned once.
    fn subsample_per_rank<D>(
        &self,
        size_per_rank: &BTreeMap<Vec<i32>, Proportion>,
        min_per_stratum: usize,
        dm: Option<Arc<D>>,
        rng: Option<&mut impl Rng>,
        distances: impl FnOnce() -> Result<D>,
        bucket: impl Fn(&[i32], Option<&Arc<D>>) -> Result<(Vec<usize>, Option<Arc<D>>)>,
    ) -> Result<(Vec<usize>, Arc<D>, Self)> {
        if size_per_rank.is_empty() {
            let dm = dm.map_or_else(|| distances().map(Arc::new), Ok)?;
            let unchanged = Self::from_parts(
                self.container,
                Arc::clone(&self.description),
                Arc::clone(&self.excluded),
                Arc::clone(&self.pinned),
                self.rng.clone(),
            );
            return Ok((Vec::new(), dm, unchanged));
        }

        let mut dm_cache = dm;
        let (mut picked, new_rng) = dispatch_rng!(self, rng, |active| {
            let mut picked = Vec::new();
            let mut uncounted = self.pinned.to_vec();
            for (ranks, size) in size_per_rank {
                let (rows, new_dm) = bucket(ranks, dm_cache.as_ref())?;
                dm_cache = dm_cache.or(new_dm);
                let n_uncounted = uncounted.len();
                uncounted.retain(|pin| rows.binary_search(pin).is_err());
                let n_pinned = n_uncounted - uncounted.len();
                let no_rows = || Error::NoRowsAtRanks {
                    ranks: ranks.clone(),
                };
                picked.extend(self.fill_from(
                    &rows,
                    n_pinned,
                    size,
                    min_per_stratum,
                    active,
                    no_rows,
                )?);
            }
            picked
        });
        picked.extend_from_slice(&self.pinned);
        picked.sort();
        picked.dedup();

        let dm = dm_cache.expect(
            "only a group without samples has no matrix, and a draw from its empty pool raised",
        );
        let new_sampler = self.with_new_exclusions(picked.clone(), new_rng);
        Ok((picked, dm, new_sampler))
    }
}

/// The codes of the categories that a scope names.
fn codes_of_scope(
    config: &CategoryConfig,
    scope: Option<&InteractionScope<'_>>,
) -> Result<Option<Vec<u8>>> {
    let Some(InteractionScope::ThisDyad(names) | InteractionScope::AnyDyad(names)) = scope else {
        return Ok(None);
    };
    let names = names.iter();
    names
        .map(|name| encode_category(config.dtype(), "category", name))
        .collect::<Result<_>>()
        .map(Some)
}

/// Set the entries of `mask` that an annotated interval with an accepted
/// category code covers. `mask` holds one entry per timestamp from `start` on,
/// and the intervals are clipped to it.
fn mark_annotated(
    mask: &mut [bool],
    annotations: &Observations,
    start: i64,
    accepts: impl Fn(u8) -> bool,
) -> Result<()> {
    let table = annotations.table();
    let codes = annotations.codes("category")?;
    for ((first, last), code) in table.start().iter().zip(table.stop().iter()).zip(codes) {
        if accepts(code) {
            let from = (first - start).max(0) as usize;
            let to = ((last - start + 1).max(0) as usize).min(mask.len());
            if from < to {
                mask[from..to].fill(true);
            }
        }
    }
    Ok(())
}

/// The part of the sorted `excluded` indices that falls inside `interval`.
pub(super) fn excluded_within<'e>(interval: &IntervalInfo, excluded: &'e [usize]) -> &'e [usize] {
    let lo = excluded.partition_point(|&x| x < interval.global_start);
    let hi = excluded.partition_point(|&x| x < interval.global_start + interval.len);
    &excluded[lo..hi]
}

/// Draw `count` rows from an interval without those in the sorted
/// `excluded_in_interval`.
pub(super) fn pick_indices_from_interval(
    interval: &IntervalInfo,
    count: usize,
    excluded_in_interval: &[usize],
    rng: &mut impl Rng,
) -> Vec<usize> {
    let mut eligible: Vec<usize> = (interval.global_start..interval.global_start + interval.len)
        .filter(|idx| excluded_in_interval.binary_search(idx).is_err())
        .collect();
    let (shuffled, _) = eligible.partial_shuffle(rng, count);
    shuffled.to_vec()
}

/// The union of two sorted lists without duplicates, sorted and without
/// duplicates.
pub(super) fn merge_sorted(a: &[usize], b: &[usize]) -> Vec<usize> {
    let mut result = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => {
                result.push(a[i]);
                i += 1;
            }
            std::cmp::Ordering::Greater => {
                result.push(b[j]);
                j += 1;
            }
            std::cmp::Ordering::Equal => {
                result.push(a[i]);
                i += 1;
                j += 1;
            }
        }
    }
    result.extend_from_slice(&a[i..]);
    result.extend_from_slice(&b[j..]);
    result
}
