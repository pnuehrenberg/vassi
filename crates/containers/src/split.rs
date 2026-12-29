use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use rand::Rng;
use rand::seq::SliceRandom;

use crate::Id;
use crate::error::{Error, IdDtypes, Result, written_id};

/// Whether to keep or discard the elements of the specified actors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SelectionMode {
    Select,
    Discard,
    /// Keep the dyads whose actor and recipient are both specified.
    SelectDyads,
    /// Discard the dyads whose actor or recipient is specified.
    DiscardDyads,
}

impl SelectionMode {
    /// Whether the elements that remain are those of the specified actors.
    pub(crate) fn keeps_specified(self) -> bool {
        matches!(self, Self::Select | Self::SelectDyads)
    }

    pub(crate) fn reads_recipients(self) -> bool {
        matches!(self, Self::SelectDyads | Self::DiscardDyads)
    }
}

/// Actors to select or discard.
#[derive(Clone, Debug)]
pub enum SelectionSet {
    /// Bare actor IDs, applied to every group.
    Actors(BTreeSet<Id>),
    /// Specific (group_id, actor_id) pairs.
    Specific(BTreeSet<(Id, Id)>),
    /// Mix of bare actor IDs and specific (group_id, actor_id) pairs.
    Mixed {
        actors: BTreeSet<Id>,
        specific: BTreeSet<(Id, Id)>,
    },
}

/// The size of a split or a sample.
#[derive(Clone, Debug)]
pub enum Proportion {
    Count(usize),
    /// Fraction of the available items. It is above 0 and at most 1, for a split
    /// below 1.
    Fraction(f64),
}

impl fmt::Display for Proportion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Count(count) => write!(f, "{count}"),
            Self::Fraction(fraction) => write!(f, "{fraction:?}"),
        }
    }
}

/// The number of actors in the first part of a split. Both parts get at least one.
pub(crate) fn resolve_split_size(size: &Proportion, actors: usize) -> Result<usize> {
    let n = match size {
        Proportion::Count(count) => Some(*count),
        Proportion::Fraction(fraction) => (*fraction > 0.0 && *fraction < 1.0)
            .then(|| (fraction * actors as f64).round() as usize),
    };
    n.filter(|&n| n > 0 && n < actors)
        .ok_or_else(|| Error::InvalidSplitSize {
            size: size.clone(),
            actors,
        })
}

/// The number of rows to draw. A count above `rows` draws all of them, a count of
/// 0 fails.
pub(crate) fn resolve_sample_size(size: &Proportion, rows: usize) -> Result<usize> {
    let n = match size {
        Proportion::Count(count) => Some(*count),
        Proportion::Fraction(fraction) => {
            (*fraction > 0.0 && *fraction <= 1.0).then(|| (fraction * rows as f64).round() as usize)
        }
    };
    n.filter(|&n| n > 0)
        .map(|n| n.min(rows))
        .ok_or_else(|| Error::InvalidSampleSize {
            size: size.clone(),
            rows,
        })
}

/// Allocate `total` items over strata in proportion to their sizes, by the largest
/// remainder method. No stratum gets more than its size.
///
/// Strata of the same size are rounded up in random order. The remainders of other strata
/// are compared as floats, which can differ although the exact remainders are equal.
pub(crate) fn largest_remainder_allocation(
    strata_sizes: &[usize],
    total: usize,
    rng: &mut impl Rng,
) -> Vec<usize> {
    let grand_total: usize = strata_sizes.iter().sum();
    if grand_total == 0 || total == 0 {
        return vec![0; strata_sizes.len()];
    }
    let mut floors = Vec::with_capacity(strata_sizes.len());
    let mut remainders: Vec<f64> = Vec::with_capacity(strata_sizes.len());
    for &size in strata_sizes {
        let ideal = (size as f64 / grand_total as f64) * total as f64;
        let floor = ideal.floor() as usize;
        floors.push(floor.min(size));
        if floor >= size {
            remainders.push(-1.0);
        } else {
            remainders.push(ideal - floor as f64);
        }
    }
    let mut deficit = total.saturating_sub(floors.iter().sum());
    let mut indices: Vec<usize> = (0..strata_sizes.len()).collect();
    indices.shuffle(rng);
    indices.sort_by(|&a, &b| {
        remainders[b]
            .partial_cmp(&remainders[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    for &i in &indices {
        if deficit == 0 {
            break;
        }
        if remainders[i] >= 0.0 && floors[i] < strata_sizes[i] {
            floors[i] += 1;
            deficit -= 1;
        }
    }
    floors
}

/// The actors of both parts of a split, by group.
pub(crate) type SplitPair = (BTreeMap<Id, BTreeSet<Id>>, BTreeMap<Id, BTreeSet<Id>>);

/// What a partitioning assigns: an actor or a block.
pub(crate) trait AssignmentKey: Ord + Clone {
    /// The group of the key. The pre-assignment spreads the keys of one group over
    /// the partitions. A key with members of several groups has none.
    fn stratum(&self) -> Option<&Id>;
}

impl AssignmentKey for (Id, Id) {
    fn stratum(&self) -> Option<&Id> {
        Some(&self.0)
    }
}

/// The index of a block.
impl AssignmentKey for usize {
    fn stratum(&self) -> Option<&Id> {
        None
    }
}

/// Pre-assigned keys per partition + the set of all assigned keys.
pub(crate) type CoverageAssignment<K> = (Vec<Vec<K>>, BTreeSet<K>);

/// Why no covering pre-assignment could be built.
#[derive(Debug)]
pub(crate) enum CoverageFailure<K> {
    /// Fewer keys have `code` than there are partitions.
    Insufficient { code: u8, carriers: Vec<K> },
    /// The backtracking search ran past its recursion budget. `rarest` is the
    /// required code with the fewest keys, and `carriers` their number.
    SearchStopped { rarest: u8, carriers: usize },
}

/// What a search for parts that have the required categories assigns to them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoverageUnit {
    Actor,
    /// The actors of one block of a [`UnitGrouping`].
    Block,
}

/// The categories that every partition and its complement have to hold, with the
/// names that errors show.
#[derive(Clone, Debug)]
pub struct RequiredCategories {
    codes: Vec<u8>,
    names: Vec<String>,
}

impl RequiredCategories {
    /// `codes` and `names` have one entry per category.
    pub fn new(codes: Vec<u8>, names: Vec<String>) -> Self {
        debug_assert_eq!(codes.len(), names.len());
        Self { codes, names }
    }

    pub(crate) fn codes(&self) -> &[u8] {
        &self.codes
    }

    pub(crate) fn name_of(&self, code: u8) -> String {
        self.codes
            .iter()
            .position(|c| *c == code)
            .map_or_else(|| format!("code {code}"), |i| self.names[i].clone())
    }
}

/// The category codes of each actor.
pub(crate) type ActorCategories = BTreeMap<(Id, Id), BTreeSet<u8>>;

/// The categories that every part of a partitioning and its complement have to
/// hold, and the actors that exhibit them.
#[derive(Debug)]
pub(crate) struct Coverage {
    pub actor_categories: ActorCategories,
    pub required: RequiredCategories,
}

/// Assign keys to partitions until every partition holds every required code. The
/// remaining keys are left to the caller.
pub(crate) fn pre_assign_for_coverage<K: AssignmentKey, R: Rng>(
    num_partitions: usize,
    key_categories: &BTreeMap<K, BTreeSet<u8>>,
    required_codes: &[u8],
    rng: &mut R,
) -> std::result::Result<CoverageAssignment<K>, CoverageFailure<K>> {
    let mut keys_by_cat: BTreeMap<u8, Vec<K>> = BTreeMap::new();
    for (key, codes) in key_categories {
        for &code in codes {
            keys_by_cat.entry(code).or_default().push(key.clone());
        }
    }
    for &code in required_codes {
        let carriers = keys_by_cat.get(&code);
        if carriers.map_or(0, |v| v.len()) < num_partitions {
            return Err(CoverageFailure::Insufficient {
                code,
                carriers: carriers.cloned().unwrap_or_default(),
            });
        }
    }

    // The rarest code goes first, it leaves the fewest choices.
    let mut codes_by_freq: Vec<u8> = required_codes.to_vec();
    codes_by_freq.sort_by_key(|c| keys_by_cat.get(c).map_or(0, |v| v.len()));
    let carriers_of = |code: &u8| (*code, keys_by_cat.get(code).map_or(0, Vec::len));
    let rarest = codes_by_freq.first().map(carriers_of);
    let mut slots: Vec<(u8, usize)> = Vec::new();
    for &code in &codes_by_freq {
        for partition in 0..num_partitions {
            slots.push((code, partition));
        }
    }

    let max_keys_per_cat = keys_by_cat.values().map(|v| v.len()).max().unwrap_or(0);
    let depth_limit = required_codes.len() * num_partitions * max_keys_per_cat;

    struct SolverCtx<'a, K> {
        slots: Vec<(u8, usize)>,
        keys_by_cat: BTreeMap<u8, Vec<K>>,
        key_categories: &'a BTreeMap<K, BTreeSet<u8>>,
        required_codes: &'a [u8],
        depth_limit: usize,
    }

    let ctx = SolverCtx {
        slots,
        keys_by_cat,
        key_categories,
        required_codes,
        depth_limit,
    };

    let mut assigned: BTreeMap<K, usize> = BTreeMap::new();
    let mut covered: Vec<BTreeSet<u8>> = vec![BTreeSet::new(); num_partitions];
    let mut depth: usize = 0;

    fn solve<K: AssignmentKey, R: Rng>(
        slot_idx: usize,
        ctx: &SolverCtx<'_, K>,
        assigned: &mut BTreeMap<K, usize>,
        covered: &mut Vec<BTreeSet<u8>>,
        depth: &mut usize,
        rng: &mut R,
    ) -> std::result::Result<(), ()> {
        if slot_idx >= ctx.slots.len() {
            return Ok(());
        }
        *depth += 1;
        if *depth > ctx.depth_limit {
            return Err(());
        }

        let (code, partition) = ctx.slots[slot_idx];

        // A key with several categories, assigned earlier, covers it already.
        if covered[partition].contains(&code) {
            return solve(slot_idx + 1, ctx, assigned, covered, depth, rng);
        }

        let candidates_pool = match ctx.keys_by_cat.get(&code) {
            Some(v) => v,
            None => return Err(()),
        };
        let mut candidates: Vec<K> = candidates_pool
            .iter()
            .filter(|a| !assigned.contains_key(*a))
            .cloned()
            .collect();

        // Order: shuffle first, then stable-sort by tiebreaker.
        candidates.shuffle(rng);
        candidates.sort_by(|a, b| {
            let stratum_a = a.stratum();
            let stratum_b = b.stratum();
            let count_in = |stratum: Option<&Id>| match stratum {
                None => 0,
                Some(s) => assigned
                    .iter()
                    .filter(|(k, p)| **p == partition && k.stratum() == Some(s))
                    .count(),
            };
            let ord = count_in(stratum_a).cmp(&count_in(stratum_b));
            if ord != std::cmp::Ordering::Equal {
                return ord;
            }
            let uncovered_a = ctx.key_categories.get(a).map_or(0, |cats| {
                cats.iter()
                    .filter(|c| ctx.required_codes.contains(c) && !covered[partition].contains(c))
                    .count()
            });
            let uncovered_b = ctx.key_categories.get(b).map_or(0, |cats| {
                cats.iter()
                    .filter(|c| ctx.required_codes.contains(c) && !covered[partition].contains(c))
                    .count()
            });
            uncovered_b.cmp(&uncovered_a)
        });

        for candidate in candidates {
            assigned.insert(candidate.clone(), partition);
            let new_codes: Vec<u8> = ctx
                .key_categories
                .get(&candidate)
                .map(|cats| {
                    cats.iter()
                        .filter(|c| !covered[partition].contains(c))
                        .copied()
                        .collect()
                })
                .unwrap_or_default();
            for &c in &new_codes {
                covered[partition].insert(c);
            }

            if solve(slot_idx + 1, ctx, assigned, covered, depth, rng).is_ok() {
                return Ok(());
            }

            assigned.remove(&candidate);
            for &c in &new_codes {
                covered[partition].remove(&c);
            }
        }

        Err(())
    }

    let solve_result = solve(0, &ctx, &mut assigned, &mut covered, &mut depth, rng);

    if solve_result.is_err() {
        let uncovered = ctx
            .slots
            .iter()
            .find(|(code, partition)| !covered[*partition].contains(code));
        if let Some(&(code, _)) = uncovered.filter(|_| depth <= ctx.depth_limit) {
            return Err(CoverageFailure::Insufficient {
                code,
                carriers: ctx.keys_by_cat.get(&code).cloned().unwrap_or_default(),
            });
        }
        let (rarest, carriers) = rarest.expect("a search without required codes succeeds");
        return Err(CoverageFailure::SearchStopped { rarest, carriers });
    }

    let mut per_partition: Vec<Vec<K>> = vec![Vec::new(); num_partitions];
    let mut all_assigned: BTreeSet<K> = BTreeSet::new();
    for (key, partition) in &assigned {
        per_partition[*partition].push(key.clone());
        all_assigned.insert(key.clone());
    }

    Ok((per_partition, all_assigned))
}

/// The category codes of a set of actors.
fn codes_in(
    actors: &BTreeMap<Id, BTreeSet<Id>>,
    actor_categories: &ActorCategories,
) -> BTreeSet<u8> {
    let mut codes = BTreeSet::new();
    for (gid, ids) in actors {
        for aid in ids {
            if let Some(c) = actor_categories.get(&(gid.clone(), aid.clone())) {
                codes.extend(c);
            }
        }
    }
    codes
}

/// Whether every fold and its complement hold every required code.
fn folds_cover_codes(
    folds: &[&BTreeMap<Id, BTreeSet<Id>>],
    actor_categories: &ActorCategories,
    required_codes: &[u8],
) -> bool {
    for (i, fold) in folds.iter().enumerate() {
        let fold_codes = codes_in(fold, actor_categories);
        if required_codes.iter().any(|c| !fold_codes.contains(c)) {
            return false;
        }
        let mut complement_codes: BTreeSet<u8> = BTreeSet::new();
        for (j, other) in folds.iter().enumerate() {
            if j != i {
                complement_codes.extend(codes_in(other, actor_categories));
            }
        }
        if required_codes.iter().any(|c| !complement_codes.contains(c)) {
            return false;
        }
    }
    true
}

/// The error of a failed pre-assignment. `unit` says what is assigned, and
/// `name` writes one of them for the message.
fn coverage_error<K>(
    failure: CoverageFailure<K>,
    coverage: &Coverage,
    num_partitions: usize,
    unit: CoverageUnit,
    name: impl Fn(&K) -> String,
) -> Error {
    match failure {
        CoverageFailure::Insufficient { code, carriers } => Error::InsufficientCategoryCoverage {
            category: coverage.required.name_of(code),
            unit,
            carriers: carriers.iter().map(name).collect(),
            required: num_partitions,
        },
        CoverageFailure::SearchStopped { rarest, carriers } => Error::NoCoverageFound {
            category: coverage.required.name_of(rarest),
            unit,
            carriers,
        },
    }
}

/// One actor unit as an error names it.
fn written_unit((group, actor): &(Id, Id), id_dtypes: &IdDtypes) -> String {
    format!(
        "actor {} of group {}",
        written_id(actor, &id_dtypes.actor),
        written_id(group, &id_dtypes.group)
    )
}

/// Assign actors to `k` folds, spreading the actors of each group.
///
/// The actors go to the folds in turn, group after group. Without `coverage` the
/// sizes of two folds differ by at most one.
pub(crate) fn stratified_k_fold<R: Rng>(
    mut actors_per_group: BTreeMap<Id, Vec<Id>>,
    id_dtypes: &IdDtypes,
    coverage: Option<&Coverage>,
    k: usize,
    rng: &mut R,
) -> Result<Vec<BTreeMap<Id, BTreeSet<Id>>>> {
    let mut folds: Vec<BTreeMap<Id, BTreeSet<Id>>> = (0..k).map(|_| BTreeMap::new()).collect();

    if let Some(coverage) = coverage {
        let (cats, codes) = (&coverage.actor_categories, coverage.required.codes());
        let (per_partition, all_assigned) =
            pre_assign_for_coverage(k, cats, codes, rng).map_err(|failure| {
                coverage_error(failure, coverage, k, CoverageUnit::Actor, |unit| {
                    written_unit(unit, id_dtypes)
                })
            })?;

        for (partition, actors) in per_partition.into_iter().enumerate() {
            place_block(&mut folds[partition], &actors);
        }

        drop_assigned(&mut actors_per_group, &all_assigned);

        debug_assert!(folds_cover_codes(
            &folds.iter().collect::<Vec<_>>(),
            cats,
            codes
        ));
    }

    // Groups of one actor would give the same folds for every seed otherwise.
    let mut groups: Vec<(Id, Vec<Id>)> = actors_per_group.into_iter().collect();
    groups.shuffle(rng);

    let mut offset = 0;
    for (gid, mut actors) in groups {
        let n = actors.len();
        actors.shuffle(rng);
        for (i, actor) in actors.into_iter().enumerate() {
            folds[(offset + i) % k]
                .entry(gid.clone())
                .or_default()
                .insert(actor);
        }
        offset += n;
    }

    Ok(folds)
}

/// Split the actors into two sets, each group in proportion to its size. Groups of
/// the same size are rounded up in random order.
pub(crate) fn stratified_split<R: Rng>(
    mut actors_per_group: BTreeMap<Id, Vec<Id>>,
    id_dtypes: &IdDtypes,
    coverage: Option<&Coverage>,
    target_count: usize,
    rng: &mut R,
) -> Result<SplitPair> {
    let mut set_a: BTreeMap<Id, BTreeSet<Id>> = BTreeMap::new();
    let mut set_b: BTreeMap<Id, BTreeSet<Id>> = BTreeMap::new();

    if let Some(coverage) = coverage {
        let (cats, codes) = (&coverage.actor_categories, coverage.required.codes());
        let (per_partition, all_assigned) =
            pre_assign_for_coverage(2, cats, codes, rng).map_err(|failure| {
                coverage_error(failure, coverage, 2, CoverageUnit::Actor, |unit| {
                    written_unit(unit, id_dtypes)
                })
            })?;

        place_block(&mut set_a, &per_partition[0]);
        place_block(&mut set_b, &per_partition[1]);

        drop_assigned(&mut actors_per_group, &all_assigned);

        debug_assert!(folds_cover_codes(&[&set_a, &set_b], cats, codes));
    }

    let pre_a: usize = set_a.values().map(|s| s.len()).sum();
    let remaining_target = target_count.saturating_sub(pre_a);

    // Drawn before the allocation, whose random order matters only for ties. Without
    // ties the sides depend on these draws alone.
    for actors in actors_per_group.values_mut() {
        actors.shuffle(rng);
    }
    let strata_sizes: Vec<usize> = actors_per_group.values().map(|v| v.len()).collect();
    let allocations = largest_remainder_allocation(&strata_sizes, remaining_target, rng);

    for ((gid, mut a_actors), alloc) in actors_per_group.into_iter().zip(allocations) {
        let b_actors = a_actors.split_off(alloc);
        set_a.entry(gid.clone()).or_default().extend(a_actors);
        set_b.entry(gid).or_default().extend(b_actors);
    }

    Ok((set_a, set_b))
}

/// Blocks of actors that a split or a fold keeps together. `labels` holds the
/// name of each block for errors.
#[derive(Clone, Debug)]
pub struct UnitGrouping {
    scope: &'static str,
    block_of: BTreeMap<(Id, Id), usize>,
    labels: Vec<String>,
}

impl UnitGrouping {
    /// `blocks` holds the index of the block of each actor. `scope` names the
    /// grouping scope in the error about an actor without a block.
    pub fn new(
        scope: &'static str,
        block_of: BTreeMap<(Id, Id), usize>,
        labels: Vec<String>,
    ) -> Self {
        Self {
            scope,
            block_of,
            labels,
        }
    }

    pub(crate) fn block_of(&self, actor: &(Id, Id)) -> Option<usize> {
        self.block_of.get(actor).copied()
    }

    /// The name of the block at `index`, or the index if it has none.
    fn label(&self, index: usize) -> String {
        self.labels
            .get(index)
            .cloned()
            .unwrap_or_else(|| index.to_string())
    }

    /// The actors of each block and their category codes.
    fn resolve(
        &self,
        actors_per_group: &BTreeMap<Id, Vec<Id>>,
        id_dtypes: &IdDtypes,
        coverage: Option<&Coverage>,
    ) -> Result<ResolvedBlocks> {
        let mut members: BTreeMap<usize, Vec<(Id, Id)>> = BTreeMap::new();
        let mut block_categories: BTreeMap<usize, BTreeSet<u8>> = BTreeMap::new();
        for (gid, actors) in actors_per_group {
            for aid in actors {
                let unit = (gid.clone(), aid.clone());
                let Some(block) = self.block_of(&unit) else {
                    return Err(Error::UngroupedUnit {
                        scope: self.scope,
                        subject: written_unit(&unit, id_dtypes),
                        role: "actor",
                    });
                };
                if let Some(coverage) = coverage {
                    let codes = block_categories.entry(block).or_default();
                    if let Some(unit_codes) = coverage.actor_categories.get(&unit) {
                        codes.extend(unit_codes);
                    }
                }
                members.entry(block).or_default().push(unit);
            }
        }
        Ok((members, block_categories))
    }
}

/// The actors and the category codes of each block.
type ResolvedBlocks = (
    BTreeMap<usize, Vec<(Id, Id)>>,
    BTreeMap<usize, BTreeSet<u8>>,
);

/// Take the pre-assigned blocks out of `members`. Returns the actors of each
/// partition.
fn take_pre_assigned(
    members: &mut BTreeMap<usize, Vec<(Id, Id)>>,
    per_partition: Vec<Vec<usize>>,
) -> Vec<Vec<(Id, Id)>> {
    per_partition
        .into_iter()
        .map(|blocks| {
            blocks
                .into_iter()
                .filter_map(|block| members.remove(&block))
                .flatten()
                .collect()
        })
        .collect()
}

fn place_block(target: &mut BTreeMap<Id, BTreeSet<Id>>, block: &[(Id, Id)]) {
    for (gid, aid) in block {
        target.entry(gid.clone()).or_default().insert(aid.clone());
    }
}

/// Drop the assigned actors, and the groups left without actors.
fn drop_assigned(actors_per_group: &mut BTreeMap<Id, Vec<Id>>, all_assigned: &BTreeSet<(Id, Id)>) {
    for (gid, actors) in actors_per_group.iter_mut() {
        actors.retain(|aid| !all_assigned.contains(&(gid.clone(), aid.clone())));
    }
    actors_per_group.retain(|_, actors| !actors.is_empty());
}

/// Assign whole blocks to `k` folds. After the pre-assignment each block goes to
/// the fold with the fewest actors, in shuffled order.
pub(crate) fn grouped_k_fold<R: Rng>(
    actors_per_group: BTreeMap<Id, Vec<Id>>,
    id_dtypes: &IdDtypes,
    grouping: &UnitGrouping,
    coverage: Option<&Coverage>,
    k: usize,
    rng: &mut R,
) -> Result<Vec<BTreeMap<Id, BTreeSet<Id>>>> {
    let (mut members, block_categories) =
        grouping.resolve(&actors_per_group, id_dtypes, coverage)?;
    if members.len() < k {
        return Err(Error::TooFewBlocks {
            blocks: members.len(),
            required: k,
            partitions: "folds",
        });
    }
    let mut folds: Vec<BTreeMap<Id, BTreeSet<Id>>> = (0..k).map(|_| BTreeMap::new()).collect();
    let mut fold_sizes = vec![0usize; k];

    if let Some(coverage) = coverage {
        let (cats, codes) = (&coverage.actor_categories, coverage.required.codes());
        let (per_partition, _) = pre_assign_for_coverage(k, &block_categories, codes, rng)
            .map_err(|failure| {
                coverage_error(failure, coverage, k, CoverageUnit::Block, |block| {
                    grouping.label(*block)
                })
            })?;
        for (partition, units) in take_pre_assigned(&mut members, per_partition)
            .into_iter()
            .enumerate()
        {
            fold_sizes[partition] = units.len();
            place_block(&mut folds[partition], &units);
        }
        debug_assert!(folds_cover_codes(
            &folds.iter().collect::<Vec<_>>(),
            cats,
            codes
        ));
    }

    let mut remaining: Vec<(usize, Vec<(Id, Id)>)> = members.into_iter().collect();
    remaining.shuffle(rng);
    for (_, units) in remaining {
        let target = fold_sizes
            .iter()
            .enumerate()
            .min_by_key(|(_, size)| **size)
            .map(|(index, _)| index)
            .expect("k >= 2 folds");
        fold_sizes[target] += units.len();
        place_block(&mut folds[target], &units);
    }

    Ok(folds)
}

/// Split whole blocks into two sides. After the pre-assignment each block goes to
/// the first side if that stays within `target_count` actors, in shuffled order.
pub(crate) fn grouped_split<R: Rng>(
    actors_per_group: BTreeMap<Id, Vec<Id>>,
    id_dtypes: &IdDtypes,
    grouping: &UnitGrouping,
    coverage: Option<&Coverage>,
    target_count: usize,
    rng: &mut R,
) -> Result<SplitPair> {
    let (mut members, block_categories) =
        grouping.resolve(&actors_per_group, id_dtypes, coverage)?;
    if members.len() < 2 {
        return Err(Error::TooFewBlocks {
            blocks: members.len(),
            required: 2,
            partitions: "sides of a split",
        });
    }
    let smallest_block = members
        .values()
        .map(|units| units.len())
        .min()
        .expect("two or more blocks");
    if smallest_block > target_count {
        return Err(Error::NoBlockFitsSplitSize {
            smallest_block,
            size: target_count,
        });
    }
    let mut set_a: BTreeMap<Id, BTreeSet<Id>> = BTreeMap::new();
    let mut set_b: BTreeMap<Id, BTreeSet<Id>> = BTreeMap::new();
    let mut count_a = 0usize;

    if let Some(coverage) = coverage {
        let (cats, codes) = (&coverage.actor_categories, coverage.required.codes());
        let (per_partition, _) = pre_assign_for_coverage(2, &block_categories, codes, rng)
            .map_err(|failure| {
                coverage_error(failure, coverage, 2, CoverageUnit::Block, |block| {
                    grouping.label(*block)
                })
            })?;
        let pre_assigned = take_pre_assigned(&mut members, per_partition);
        count_a = pre_assigned[0].len();
        place_block(&mut set_a, &pre_assigned[0]);
        place_block(&mut set_b, &pre_assigned[1]);
        debug_assert!(folds_cover_codes(&[&set_a, &set_b], cats, codes));
    }

    let mut remaining: Vec<(usize, Vec<(Id, Id)>)> = members.into_iter().collect();
    remaining.shuffle(rng);
    for (_, units) in remaining {
        if count_a + units.len() <= target_count {
            count_a += units.len();
            place_block(&mut set_a, &units);
        } else {
            place_block(&mut set_b, &units);
        }
    }

    Ok((set_a, set_b))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use columnar_store::{CategoricalDtype, DiscreteDType, DiscreteScalar};
    use std::sync::Arc;

    /// Required categories with their codes as names.
    fn required(codes: &[u8]) -> RequiredCategories {
        RequiredCategories::new(
            codes.to_vec(),
            codes.iter().map(|code| format!("code {code}")).collect(),
        )
    }

    pub(crate) fn covering(actor_categories: &ActorCategories, codes: &[u8]) -> Coverage {
        Coverage {
            actor_categories: actor_categories.clone(),
            required: required(codes),
        }
    }

    #[test]
    fn a_search_that_gives_up_names_the_rarest_category() {
        let coverage = covering(&ActorCategories::new(), &[0, 1]);
        let message = |unit| {
            let failure = CoverageFailure::<usize>::SearchStopped {
                rarest: 1,
                carriers: 3,
            };
            coverage_error(failure, &coverage, 2, unit, usize::to_string).to_string()
        };
        assert_eq!(
            message(CoverageUnit::Actor),
            "the search found no parts that all have every required category. The rarest is \
             code 1, which occurs for 3 actors. Another random_state can succeed"
        );
        assert!(message(CoverageUnit::Block).contains("occurs in 3 blocks of group_by. "));
    }

    #[test]
    fn resolve_sample_size_count() {
        assert_eq!(resolve_sample_size(&Proportion::Count(3), 10).unwrap(), 3);
    }

    #[test]
    fn resolve_sample_size_fraction() {
        assert_eq!(
            resolve_sample_size(&Proportion::Fraction(0.3), 10).unwrap(),
            3
        );
    }

    #[test]
    fn resolve_sample_size_count_zero_errors() {
        assert!(resolve_sample_size(&Proportion::Count(0), 10).is_err());
    }

    #[test]
    fn resolve_sample_size_fraction_invalid_errors() {
        assert!(resolve_sample_size(&Proportion::Fraction(0.0), 10).is_err());
        assert!(resolve_sample_size(&Proportion::Fraction(1.1), 10).is_err());
    }

    #[test]
    fn resolve_sample_size_fraction_one_selects_all() {
        assert_eq!(
            resolve_sample_size(&Proportion::Fraction(1.0), 10).unwrap(),
            10
        );
    }

    #[test]
    fn resolve_sample_size_clamps_to_available() {
        assert_eq!(resolve_sample_size(&Proportion::Count(15), 10).unwrap(), 10);
    }

    #[test]
    fn resolve_sample_size_full_available() {
        assert_eq!(resolve_sample_size(&Proportion::Count(10), 10).unwrap(), 10);
    }

    #[test]
    fn resolve_size_count() {
        assert_eq!(resolve_split_size(&Proportion::Count(3), 10).unwrap(), 3);
    }

    #[test]
    fn resolve_size_fraction() {
        assert_eq!(
            resolve_split_size(&Proportion::Fraction(0.3), 10).unwrap(),
            3
        );
    }

    #[test]
    fn resolve_size_count_zero_errors() {
        assert!(resolve_split_size(&Proportion::Count(0), 10).is_err());
    }

    #[test]
    fn resolve_size_count_exceeds_total_errors() {
        assert!(resolve_split_size(&Proportion::Count(10), 10).is_err());
    }

    #[test]
    fn resolve_size_fraction_zero_errors() {
        assert!(resolve_split_size(&Proportion::Fraction(0.0), 10).is_err());
    }

    #[test]
    fn resolve_size_fraction_one_errors() {
        assert!(resolve_split_size(&Proportion::Fraction(1.0), 10).is_err());
    }

    #[test]
    fn lrm_proportional() {
        let alloc = largest_remainder_allocation(&[60, 40], 10, &mut rand::thread_rng());
        assert_eq!(alloc, vec![6, 4]);
    }

    #[test]
    fn lrm_breaks_ties_at_random() {
        use rand::SeedableRng;
        use rand::rngs::StdRng;

        let by_seed: BTreeSet<Vec<usize>> = (0..20)
            .map(|seed| largest_remainder_allocation(&[5, 5], 3, &mut StdRng::seed_from_u64(seed)))
            .collect();
        assert_eq!(by_seed, BTreeSet::from([vec![1, 2], vec![2, 1]]));
    }

    #[test]
    fn lrm_uneven() {
        let alloc = largest_remainder_allocation(&[7, 3], 5, &mut rand::thread_rng());
        assert_eq!(alloc.iter().sum::<usize>(), 5);
    }

    #[test]
    fn lrm_empty() {
        let alloc = largest_remainder_allocation(&[], 0, &mut rand::thread_rng());
        assert!(alloc.is_empty());
    }

    #[test]
    fn stratified_k_fold_assigns_all_actors() {
        use rand::SeedableRng;
        use rand::rngs::StdRng;
        let mut rng = StdRng::seed_from_u64(42);

        let mut actors_per_group = BTreeMap::new();
        actors_per_group.insert(
            DiscreteScalar::I64(1),
            vec![
                DiscreteScalar::I64(1),
                DiscreteScalar::I64(2),
                DiscreteScalar::I64(3),
                DiscreteScalar::I64(4),
                DiscreteScalar::I64(5),
            ],
        );

        let folds =
            stratified_k_fold(actors_per_group, &IdDtypes::INTEGERS, None, 3, &mut rng).unwrap();
        assert_eq!(folds.len(), 3);
        let total: usize = folds
            .iter()
            .map(|f| f.values().map(|s| s.len()).sum::<usize>())
            .sum();
        assert_eq!(total, 5);
    }

    #[test]
    fn stratified_k_fold_no_overlap() {
        use rand::SeedableRng;
        use rand::rngs::StdRng;
        let mut rng = StdRng::seed_from_u64(42);

        let mut actors_per_group = BTreeMap::new();
        actors_per_group.insert(
            DiscreteScalar::I64(1),
            vec![
                DiscreteScalar::I64(1),
                DiscreteScalar::I64(2),
                DiscreteScalar::I64(3),
            ],
        );

        let folds =
            stratified_k_fold(actors_per_group, &IdDtypes::INTEGERS, None, 3, &mut rng).unwrap();
        let gid = DiscreteScalar::I64(1);
        let f0 = folds[0].get(&gid).cloned().unwrap_or_default();
        let f1 = folds[1].get(&gid).cloned().unwrap_or_default();
        let f2 = folds[2].get(&gid).cloned().unwrap_or_default();
        assert!(f0.is_disjoint(&f1));
        assert!(f1.is_disjoint(&f2));
        assert!(f0.is_disjoint(&f2));
    }

    #[test]
    fn stratified_k_fold_multi_group_proportional() {
        use rand::SeedableRng;
        use rand::rngs::StdRng;
        let mut rng = StdRng::seed_from_u64(99);

        let mut actors_per_group = BTreeMap::new();
        // Group A: 6 actors, Group B: 4 actors → 3 folds
        // Expect each fold to have ~2 from A and ~1-2 from B.
        actors_per_group.insert(
            DiscreteScalar::I64(1),
            (10..16).map(DiscreteScalar::I64).collect(),
        );
        actors_per_group.insert(
            DiscreteScalar::I64(2),
            (20..24).map(DiscreteScalar::I64).collect(),
        );

        let folds =
            stratified_k_fold(actors_per_group, &IdDtypes::INTEGERS, None, 3, &mut rng).unwrap();
        assert_eq!(folds.len(), 3);

        let g1 = DiscreteScalar::I64(1);
        let g2 = DiscreteScalar::I64(2);

        for fold in &folds {
            let a_count = fold.get(&g1).map_or(0, |s| s.len());
            let b_count = fold.get(&g2).map_or(0, |s| s.len());
            assert!(a_count >= 1, "fold missing group A actors");
            assert!(b_count >= 1, "fold missing group B actors");
        }

        let total: usize = folds
            .iter()
            .map(|f| f.values().map(|s| s.len()).sum::<usize>())
            .sum();
        assert_eq!(total, 10);
    }

    #[test]
    fn stratified_k_fold_small_group_best_effort() {
        use rand::SeedableRng;
        use rand::rngs::StdRng;
        let mut rng = StdRng::seed_from_u64(77);

        let mut actors_per_group = BTreeMap::new();
        // Group A: 6 actors, Group B: 1 actor → 3 folds
        // Group B can only appear in 1 fold — best effort, no failure.
        actors_per_group.insert(
            DiscreteScalar::I64(1),
            (10..16).map(DiscreteScalar::I64).collect(),
        );
        actors_per_group.insert(DiscreteScalar::I64(2), vec![DiscreteScalar::I64(20)]);

        let folds =
            stratified_k_fold(actors_per_group, &IdDtypes::INTEGERS, None, 3, &mut rng).unwrap();
        assert_eq!(folds.len(), 3);

        // Group B's single actor appears in exactly one fold.
        let g2 = DiscreteScalar::I64(2);
        let b_folds_with_actors: usize = folds
            .iter()
            .filter(|f| f.get(&g2).is_some_and(|s| !s.is_empty()))
            .count();
        assert_eq!(b_folds_with_actors, 1);

        let total: usize = folds
            .iter()
            .map(|f| f.values().map(|s| s.len()).sum::<usize>())
            .sum();
        assert_eq!(total, 7);
    }

    #[test]
    fn stratified_k_fold_fold_sizes_within_one() {
        use rand::SeedableRng;
        use rand::rngs::StdRng;
        let mut rng = StdRng::seed_from_u64(42);

        let mut actors_per_group = BTreeMap::new();
        // 7 + 5 = 12 actors into 5 folds → sizes must be 2 or 3.
        actors_per_group.insert(
            DiscreteScalar::I64(1),
            (0..7).map(DiscreteScalar::I64).collect(),
        );
        actors_per_group.insert(
            DiscreteScalar::I64(2),
            (10..15).map(DiscreteScalar::I64).collect(),
        );

        let folds =
            stratified_k_fold(actors_per_group, &IdDtypes::INTEGERS, None, 5, &mut rng).unwrap();
        let sizes: Vec<usize> = folds
            .iter()
            .map(|f| f.values().map(|s| s.len()).sum::<usize>())
            .collect();
        let min = *sizes.iter().min().expect("non-empty");
        let max = *sizes.iter().max().expect("non-empty");
        assert!(
            max - min <= 1,
            "fold sizes differ by more than 1: {sizes:?}"
        );
        assert_eq!(sizes.iter().sum::<usize>(), 12);
    }

    #[test]
    fn stratified_k_fold_deterministic() {
        use rand::SeedableRng;
        use rand::rngs::StdRng;

        let mut actors_per_group = BTreeMap::new();
        actors_per_group.insert(
            DiscreteScalar::I64(1),
            (0..5).map(DiscreteScalar::I64).collect(),
        );
        actors_per_group.insert(
            DiscreteScalar::I64(2),
            (10..14).map(DiscreteScalar::I64).collect(),
        );

        let mut rng1 = StdRng::seed_from_u64(42);
        let mut rng2 = StdRng::seed_from_u64(42);
        let folds1 = stratified_k_fold(
            actors_per_group.clone(),
            &IdDtypes::INTEGERS,
            None,
            3,
            &mut rng1,
        )
        .unwrap();
        let folds2 =
            stratified_k_fold(actors_per_group, &IdDtypes::INTEGERS, None, 3, &mut rng2).unwrap();
        assert_eq!(folds1, folds2);
    }

    #[test]
    fn stratified_k_fold_extras_interleaved() {
        use rand::SeedableRng;
        use rand::rngs::StdRng;
        let mut rng = StdRng::seed_from_u64(42);

        let mut actors_per_group = BTreeMap::new();
        // Two groups of 4 into 3 folds → each group has 1 extra.
        // Interleaving should put the extras in different folds.
        actors_per_group.insert(
            DiscreteScalar::I64(1),
            (0..4).map(DiscreteScalar::I64).collect(),
        );
        actors_per_group.insert(
            DiscreteScalar::I64(2),
            (10..14).map(DiscreteScalar::I64).collect(),
        );

        let folds =
            stratified_k_fold(actors_per_group, &IdDtypes::INTEGERS, None, 3, &mut rng).unwrap();
        let g1 = DiscreteScalar::I64(1);
        let g2 = DiscreteScalar::I64(2);

        // Group 1 (offset 0): 4 actors → folds 0,1,2,0 → [2,1,1]
        // Group 2 (offset 4): 4 actors → folds 1,2,0,1 → [1,2,1]
        // The extras (the "2"s) land in different folds.
        let g1_counts: Vec<usize> = folds
            .iter()
            .map(|f| f.get(&g1).map_or(0, |s| s.len()))
            .collect();
        let g2_counts: Vec<usize> = folds
            .iter()
            .map(|f| f.get(&g2).map_or(0, |s| s.len()))
            .collect();

        let mut g1_sorted = g1_counts.clone();
        g1_sorted.sort();
        assert_eq!(g1_sorted, vec![1, 1, 2]);
        let mut g2_sorted = g2_counts.clone();
        g2_sorted.sort();
        assert_eq!(g2_sorted, vec![1, 1, 2]);

        let g1_heavy = g1_counts.iter().position(|&c| c == 2).expect("has heavy");
        let g2_heavy = g2_counts.iter().position(|&c| c == 2).expect("has heavy");
        assert_ne!(
            g1_heavy, g2_heavy,
            "extras should land in different folds, got both in fold {g1_heavy}"
        );
    }

    #[test]
    fn stratified_k_fold_all_groups_small() {
        use rand::SeedableRng;
        use rand::rngs::StdRng;
        let mut rng = StdRng::seed_from_u64(42);

        let mut actors_per_group = BTreeMap::new();
        // 3 groups each with 1 actor, k=3 → best effort, each fold gets 1.
        actors_per_group.insert(DiscreteScalar::I64(1), vec![DiscreteScalar::I64(10)]);
        actors_per_group.insert(DiscreteScalar::I64(2), vec![DiscreteScalar::I64(20)]);
        actors_per_group.insert(DiscreteScalar::I64(3), vec![DiscreteScalar::I64(30)]);

        let folds =
            stratified_k_fold(actors_per_group, &IdDtypes::INTEGERS, None, 3, &mut rng).unwrap();
        let sizes: Vec<usize> = folds
            .iter()
            .map(|f| f.values().map(|s| s.len()).sum::<usize>())
            .collect();
        // Each fold gets exactly 1 actor (offsets 0, 1, 2 → one per fold).
        assert_eq!(sizes, vec![1, 1, 1]);
        assert_eq!(sizes.iter().sum::<usize>(), 3);
    }

    #[test]
    fn stratified_k_fold_one_actor_per_group_varies_with_seed() {
        use rand::SeedableRng;
        use rand::rngs::StdRng;

        let make_groups = || {
            let mut m = BTreeMap::new();
            for i in 0..10 {
                m.insert(DiscreteScalar::I64(i), vec![DiscreteScalar::I64(i * 10)]);
            }
            m
        };

        let mut rng1 = StdRng::seed_from_u64(0);
        let mut rng2 = StdRng::seed_from_u64(999);
        let folds1 =
            stratified_k_fold(make_groups(), &IdDtypes::INTEGERS, None, 5, &mut rng1).unwrap();
        let folds2 =
            stratified_k_fold(make_groups(), &IdDtypes::INTEGERS, None, 5, &mut rng2).unwrap();

        assert_ne!(
            folds1, folds2,
            "one-actor-per-group folds must vary with seed"
        );
    }

    #[test]
    fn stratified_k_fold_mixed_group_sizes_varies_with_seed() {
        use rand::SeedableRng;
        use rand::rngs::StdRng;

        let make_groups = || {
            let mut m = BTreeMap::new();
            for i in 0..5 {
                m.insert(DiscreteScalar::I64(i), vec![DiscreteScalar::I64(i * 10)]);
            }
            m.insert(
                DiscreteScalar::I64(10),
                vec![
                    DiscreteScalar::I64(100),
                    DiscreteScalar::I64(101),
                    DiscreteScalar::I64(102),
                ],
            );
            m.insert(
                DiscreteScalar::I64(11),
                vec![
                    DiscreteScalar::I64(110),
                    DiscreteScalar::I64(111),
                    DiscreteScalar::I64(112),
                ],
            );
            m
        };

        let mut rng1 = StdRng::seed_from_u64(0);
        let mut rng2 = StdRng::seed_from_u64(999);
        let folds1 =
            stratified_k_fold(make_groups(), &IdDtypes::INTEGERS, None, 3, &mut rng1).unwrap();
        let folds2 =
            stratified_k_fold(make_groups(), &IdDtypes::INTEGERS, None, 3, &mut rng2).unwrap();

        assert_ne!(
            folds1, folds2,
            "mixed group sizes: folds must vary with seed"
        );

        let total = |folds: &[BTreeMap<_, BTreeSet<_>>]| -> usize {
            folds
                .iter()
                .map(|f| f.values().map(|s| s.len()).sum::<usize>())
                .sum()
        };
        assert_eq!(total(&folds1), 11); // 5×1 + 2×3
        assert_eq!(total(&folds2), 11);
    }

    #[test]
    fn stratified_split_preserves_total() {
        use rand::SeedableRng;
        use rand::rngs::StdRng;
        let mut rng = StdRng::seed_from_u64(42);

        let mut actors_per_group = BTreeMap::new();
        actors_per_group.insert(
            DiscreteScalar::I64(1),
            vec![
                DiscreteScalar::I64(10),
                DiscreteScalar::I64(11),
                DiscreteScalar::I64(12),
            ],
        );
        actors_per_group.insert(
            DiscreteScalar::I64(2),
            vec![DiscreteScalar::I64(20), DiscreteScalar::I64(21)],
        );

        let (set_a, set_b) =
            stratified_split(actors_per_group, &IdDtypes::INTEGERS, None, 2, &mut rng).unwrap();
        let a_count: usize = set_a.values().map(|s| s.len()).sum();
        let b_count: usize = set_b.values().map(|s| s.len()).sum();
        assert_eq!(a_count, 2);
        assert_eq!(b_count, 3);
    }

    #[test]
    fn stratified_split_no_overlap() {
        use rand::SeedableRng;
        use rand::rngs::StdRng;
        let mut rng = StdRng::seed_from_u64(123);

        let mut actors_per_group = BTreeMap::new();
        actors_per_group.insert(
            DiscreteScalar::I64(1),
            vec![
                DiscreteScalar::I64(1),
                DiscreteScalar::I64(2),
                DiscreteScalar::I64(3),
                DiscreteScalar::I64(4),
            ],
        );

        let (set_a, set_b) =
            stratified_split(actors_per_group, &IdDtypes::INTEGERS, None, 2, &mut rng).unwrap();
        let a = &set_a[&DiscreteScalar::I64(1)];
        let b = &set_b[&DiscreteScalar::I64(1)];
        assert!(a.is_disjoint(b));
        assert_eq!(a.len() + b.len(), 4);
    }

    fn actor_cats(entries: &[((i64, i64), &[u8])]) -> BTreeMap<(Id, Id), BTreeSet<u8>> {
        entries
            .iter()
            .map(|((gid, aid), codes)| {
                let key = (
                    Id::from(DiscreteScalar::I64(*gid)),
                    Id::from(DiscreteScalar::I64(*aid)),
                );
                let set: BTreeSet<u8> = codes.iter().copied().collect();
                (key, set)
            })
            .collect()
    }

    #[test]
    fn pre_assign_basic_coverage() {
        use rand::SeedableRng;
        use rand::rngs::StdRng;
        let mut rng = StdRng::seed_from_u64(42);

        // 5 actors, 3 partitions, 3 categories.
        // Cat 2 is rare — only actors 1, 3, 5 have it.
        let ac = actor_cats(&[
            ((1, 1), &[0, 1, 2]),
            ((1, 2), &[0, 1]),
            ((2, 3), &[0, 2]),
            ((2, 4), &[1]),
            ((3, 5), &[0, 1, 2]),
        ]);
        let (partitions, assigned) = pre_assign_for_coverage(3, &ac, &[0, 1, 2], &mut rng).unwrap();

        assert_eq!(partitions.len(), 3);

        for (p_idx, actors_in_p) in partitions.iter().enumerate() {
            let mut codes_in_p: BTreeSet<u8> = BTreeSet::new();
            for actor_id in actors_in_p {
                if let Some(cats) = ac.get(actor_id) {
                    codes_in_p.extend(cats);
                }
            }
            for &code in &[0u8, 1, 2] {
                assert!(
                    codes_in_p.contains(&code),
                    "partition {p_idx} missing code {code}"
                );
            }
        }

        let mut seen = BTreeSet::new();
        for actors_in_p in &partitions {
            for actor_id in actors_in_p {
                assert!(
                    seen.insert(actor_id.clone()),
                    "actor {actor_id:?} assigned to multiple partitions"
                );
            }
        }

        let from_partitions: BTreeSet<(Id, Id)> =
            partitions.iter().flat_map(|v| v.iter().cloned()).collect();
        assert_eq!(from_partitions, assigned);
    }

    #[test]
    fn pre_assign_overlapping_infeasible() {
        use rand::SeedableRng;
        use rand::rngs::StdRng;
        let mut rng = StdRng::seed_from_u64(42);

        // k=3, categories overlap such that assignment is impossible despite
        // per-category counts >= 3.
        // A{0,2}, B{0,1}, C{0,1}, D{1,2}, E{2}
        // cat 0: A,B,C (3) — cat 1: B,C,D (3) — cat 2: A,D,E (3)
        // But: assigning A to one partition fixes cat 0+2 there,
        // and the remaining combinations can't cover all 3 partitions.
        let ac = actor_cats(&[
            ((1, 1), &[0, 2]),
            ((1, 2), &[0, 1]),
            ((1, 3), &[0, 1]),
            ((1, 4), &[1, 2]),
            ((1, 5), &[2]),
        ]);
        let result = pre_assign_for_coverage(3, &ac, &[0, 1, 2], &mut rng);
        assert!(result.is_err(), "should be infeasible");
    }

    #[test]
    fn pre_assign_per_category_pre_check() {
        use rand::SeedableRng;
        use rand::rngs::StdRng;
        let mut rng = StdRng::seed_from_u64(42);

        // Cat 2 has only 1 actor, need 3 partitions.
        let ac = actor_cats(&[
            ((1, 1), &[0, 1]),
            ((1, 2), &[0, 1]),
            ((1, 3), &[0, 1]),
            ((1, 4), &[0, 1, 2]),
        ]);
        let result = pre_assign_for_coverage(3, &ac, &[0, 1, 2], &mut rng);
        match result {
            Err(CoverageFailure::Insufficient { code, carriers }) => {
                assert_eq!(code, 2);
                assert_eq!(carriers.len(), 1);
            }
            other => panic!("expected Insufficient, got {other:?}"),
        }
    }

    #[test]
    fn pre_assign_deterministic() {
        use rand::SeedableRng;
        use rand::rngs::StdRng;

        // 6 actors across 2 groups, same seed → same result.
        let ac = actor_cats(&[
            ((1, 1), &[0, 1]),
            ((1, 2), &[0]),
            ((1, 3), &[1]),
            ((2, 4), &[0, 1]),
            ((2, 5), &[0]),
            ((2, 6), &[1]),
        ]);

        let mut rng1 = StdRng::seed_from_u64(77);
        let mut rng2 = StdRng::seed_from_u64(77);
        let r1 = pre_assign_for_coverage(3, &ac, &[0, 1], &mut rng1).unwrap();
        let r2 = pre_assign_for_coverage(3, &ac, &[0, 1], &mut rng2).unwrap();
        assert_eq!(r1.1, r2.1, "assigned sets differ with same seed");
        for (a, b) in r1.0.iter().zip(r2.0.iter()) {
            let sa: BTreeSet<_> = a.iter().collect();
            let sb: BTreeSet<_> = b.iter().collect();
            assert_eq!(sa, sb);
        }
    }

    #[test]
    fn pre_assign_seed_variation() {
        use rand::SeedableRng;
        use rand::rngs::StdRng;

        // 6 identical actors (all have [0,1]), different seeds → different assignments.
        let ac = actor_cats(&[
            ((1, 1), &[0, 1]),
            ((1, 2), &[0, 1]),
            ((1, 3), &[0, 1]),
            ((2, 4), &[0, 1]),
            ((2, 5), &[0, 1]),
            ((2, 6), &[0, 1]),
        ]);

        let mut results = Vec::new();
        for seed in [0u64, 1, 2, 3, 42, 99, 123, 999] {
            let mut rng = StdRng::seed_from_u64(seed);
            let (partitions, _) = pre_assign_for_coverage(3, &ac, &[0, 1], &mut rng).unwrap();
            results.push(partitions);
        }
        let first = &results[0];
        let any_different = results[1..].iter().any(|r| {
            r.iter().zip(first.iter()).any(|(a, b)| {
                let sa: BTreeSet<_> = a.iter().collect();
                let sb: BTreeSet<_> = b.iter().collect();
                sa != sb
            })
        });
        assert!(
            any_different,
            "different seeds must produce different assignments"
        );
    }

    #[test]
    fn pre_assign_exact_boundary() {
        use rand::SeedableRng;
        use rand::rngs::StdRng;
        let mut rng = StdRng::seed_from_u64(42);

        // Exactly k=3 actors per category (6 actors, 2 categories, each with exactly 3).
        let ac = actor_cats(&[
            ((1, 1), &[0]),
            ((1, 2), &[0]),
            ((1, 3), &[0]),
            ((2, 4), &[1]),
            ((2, 5), &[1]),
            ((2, 6), &[1]),
        ]);
        let (partitions, assigned) = pre_assign_for_coverage(3, &ac, &[0, 1], &mut rng).unwrap();

        assert_eq!(partitions.len(), 3);
        for (p_idx, actors_in_p) in partitions.iter().enumerate() {
            let mut codes_in_p: BTreeSet<u8> = BTreeSet::new();
            for actor_id in actors_in_p {
                if let Some(cats) = ac.get(actor_id) {
                    codes_in_p.extend(cats);
                }
            }
            assert!(codes_in_p.contains(&0), "partition {p_idx} missing code 0");
            assert!(codes_in_p.contains(&1), "partition {p_idx} missing code 1");
        }
        assert_eq!(assigned.len(), 6);
    }

    #[test]
    fn pre_assign_all_actors_have_all_categories() {
        use rand::SeedableRng;
        use rand::rngs::StdRng;
        let mut rng = StdRng::seed_from_u64(42);

        // 4 actors all with [0,1,2], 3 partitions → solver assigns minimally (3 actors).
        let ac = actor_cats(&[
            ((1, 1), &[0, 1, 2]),
            ((1, 2), &[0, 1, 2]),
            ((2, 3), &[0, 1, 2]),
            ((2, 4), &[0, 1, 2]),
        ]);
        let (partitions, assigned) = pre_assign_for_coverage(3, &ac, &[0, 1, 2], &mut rng).unwrap();

        assert_eq!(partitions.len(), 3);
        for (p_idx, actors_in_p) in partitions.iter().enumerate() {
            assert!(
                !actors_in_p.is_empty(),
                "partition {p_idx} has no assigned actors"
            );
        }
        assert_eq!(assigned.len(), 3);
    }

    #[test]
    fn pre_assign_single_group() {
        use rand::SeedableRng;
        use rand::rngs::StdRng;
        let mut rng = StdRng::seed_from_u64(42);

        // All actors in group 1, 2 partitions, 2 categories.
        let ac = actor_cats(&[
            ((1, 1), &[0]),
            ((1, 2), &[1]),
            ((1, 3), &[0, 1]),
            ((1, 4), &[0]),
        ]);
        let (partitions, _) = pre_assign_for_coverage(2, &ac, &[0, 1], &mut rng).unwrap();

        assert_eq!(partitions.len(), 2);
        for (p_idx, actors_in_p) in partitions.iter().enumerate() {
            let mut codes_in_p: BTreeSet<u8> = BTreeSet::new();
            for actor_id in actors_in_p {
                if let Some(cats) = ac.get(actor_id) {
                    codes_in_p.extend(cats);
                }
            }
            assert!(codes_in_p.contains(&0), "partition {p_idx} missing code 0");
            assert!(codes_in_p.contains(&1), "partition {p_idx} missing code 1");
        }
    }

    #[test]
    fn pre_assign_k2_split() {
        use rand::SeedableRng;
        use rand::rngs::StdRng;
        let mut rng = StdRng::seed_from_u64(42);

        // 3 actors, 2 partitions → both partitions have both categories.
        let ac = actor_cats(&[((1, 1), &[0, 1]), ((1, 2), &[0]), ((2, 3), &[1])]);
        let (partitions, _) = pre_assign_for_coverage(2, &ac, &[0, 1], &mut rng).unwrap();

        assert_eq!(partitions.len(), 2);
        for (p_idx, actors_in_p) in partitions.iter().enumerate() {
            let mut codes_in_p: BTreeSet<u8> = BTreeSet::new();
            for actor_id in actors_in_p {
                if let Some(cats) = ac.get(actor_id) {
                    codes_in_p.extend(cats);
                }
            }
            assert!(codes_in_p.contains(&0), "partition {p_idx} missing code 0");
            assert!(codes_in_p.contains(&1), "partition {p_idx} missing code 1");
        }
    }

    #[test]
    fn stratified_k_fold_category_aware_all_assigned() {
        use rand::SeedableRng;
        use rand::rngs::StdRng;

        let actors: BTreeMap<Id, Vec<Id>> = BTreeMap::from([
            (
                Id::from(DiscreteScalar::I64(1)),
                vec![
                    Id::from(DiscreteScalar::I64(1)),
                    Id::from(DiscreteScalar::I64(2)),
                    Id::from(DiscreteScalar::I64(3)),
                    Id::from(DiscreteScalar::I64(4)),
                ],
            ),
            (
                Id::from(DiscreteScalar::I64(2)),
                vec![
                    Id::from(DiscreteScalar::I64(5)),
                    Id::from(DiscreteScalar::I64(6)),
                    Id::from(DiscreteScalar::I64(7)),
                ],
            ),
        ]);
        let cats = actor_cats(&[
            ((1, 1), &[0, 1]),
            ((1, 2), &[0, 2]),
            ((1, 3), &[1, 2]),
            ((1, 4), &[0, 1, 2]),
            ((2, 5), &[0, 1]),
            ((2, 6), &[0, 2]),
            ((2, 7), &[1, 2]),
        ]);
        let mut rng = StdRng::seed_from_u64(42);
        let folds = stratified_k_fold(
            actors,
            &IdDtypes::INTEGERS,
            Some(&covering(&cats, &[0, 1, 2])),
            3,
            &mut rng,
        )
        .unwrap();
        let total: usize = folds.iter().flat_map(|f| f.values().map(|s| s.len())).sum();
        assert_eq!(total, 7);
        for (i, fold) in folds.iter().enumerate() {
            let mut covered: BTreeSet<u8> = BTreeSet::new();
            for (gid, actors) in fold {
                for aid in actors {
                    if let Some(c) = cats.get(&(gid.clone(), aid.clone())) {
                        covered.extend(c);
                    }
                }
            }
            for &code in &[0u8, 1, 2] {
                assert!(covered.contains(&code), "fold {i} missing code {code}");
            }
        }
    }

    #[test]
    fn stratified_k_fold_none_categories_infallible() {
        use rand::SeedableRng;
        use rand::rngs::StdRng;

        let actors: BTreeMap<Id, Vec<Id>> = BTreeMap::from([(
            Id::from(DiscreteScalar::I64(1)),
            vec![
                Id::from(DiscreteScalar::I64(1)),
                Id::from(DiscreteScalar::I64(2)),
            ],
        )]);
        let mut rng = StdRng::seed_from_u64(42);
        assert!(stratified_k_fold(actors, &IdDtypes::INTEGERS, None, 2, &mut rng).is_ok());
    }

    #[test]
    fn stratified_k_fold_category_aware_deterministic() {
        use rand::SeedableRng;
        use rand::rngs::StdRng;

        let actors: BTreeMap<Id, Vec<Id>> = BTreeMap::from([(
            Id::from(DiscreteScalar::I64(1)),
            vec![
                Id::from(DiscreteScalar::I64(1)),
                Id::from(DiscreteScalar::I64(2)),
                Id::from(DiscreteScalar::I64(3)),
            ],
        )]);
        let cats = actor_cats(&[((1, 1), &[0, 1]), ((1, 2), &[0]), ((1, 3), &[1])]);
        let mut rng1 = StdRng::seed_from_u64(42);
        let mut rng2 = StdRng::seed_from_u64(42);
        let a = stratified_k_fold(
            actors.clone(),
            &IdDtypes::INTEGERS,
            Some(&covering(&cats, &[0, 1])),
            2,
            &mut rng1,
        )
        .unwrap();
        let b = stratified_k_fold(
            actors,
            &IdDtypes::INTEGERS,
            Some(&covering(&cats, &[0, 1])),
            2,
            &mut rng2,
        )
        .unwrap();
        assert_eq!(a, b);
    }

    #[test]
    fn an_actor_without_a_block_is_named_by_its_label() {
        let dtype = |labels: &[&str]| {
            let labels = labels.iter().map(|label| label.to_string()).collect();
            DiscreteDType::Categorical(Arc::new(CategoricalDtype::new(labels).unwrap()))
        };
        let id_dtypes = IdDtypes {
            group: dtype(&["cage_1", "cage_2"]),
            actor: dtype(&["mouse", "rat"]),
        };
        let grouping = UnitGrouping::new("Actor", BTreeMap::new(), vec!["left".into()]);
        let actors = BTreeMap::from([(Id::Categorical(1), vec![Id::Categorical(0)])]);

        let refused = grouping.resolve(&actors, &id_dtypes, None).unwrap_err();
        assert!(matches!(refused, Error::UngroupedUnit { subject, .. }
            if subject == "actor 'mouse' of group 'cage_2'"));
    }
}
