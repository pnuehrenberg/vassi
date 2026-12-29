use std::collections::{BTreeMap, BTreeSet};

use rand::Rng;

use crate::Id;
use crate::annotation::{Annotated, AnnotationState, CacheAccess, HasAnnotations, Labels};
use crate::category_config::{CategoryConfig, encode_category};
use crate::element::{
    Container, Dyad, Element, ElementExt, ElementIterable, HasMetadata, HasMetadataExt, Individual,
    distinct_actors, rebuild_metadata_from_children,
};
use crate::error::{Error, IdDtypes, Result, written_id};
use crate::prediction::PredictionState;
use crate::split::{
    ActorCategories, Coverage, Proportion, RequiredCategories, SelectionMode, SelectionSet,
    UnitGrouping,
};

use super::Dataset;

/// A selection without the cached tables of `dataset`.
pub(super) fn dataset_with_selection_core<
    E: ElementExt + HasMetadataExt,
    A: AnnotationState,
    P: PredictionState,
>(
    dataset: &Dataset<E, A, P>,
    actors: &SelectionSet,
    mode: SelectionMode,
) -> Result<Dataset<E, A, P>> {
    crate::group::check_mode::<E>(mode)?;
    let resolved = dataset.resolve_actors(actors, mode)?;

    let mut new_groups = BTreeMap::new();
    for (gid, group) in &dataset.groups {
        let per_group: BTreeSet<Id> = resolved
            .iter()
            .filter(|(g, _)| g == gid)
            .map(|(_, a)| a.clone())
            .collect();
        if per_group.is_empty() {
            if mode.keeps_specified() {
                continue;
            } else {
                new_groups.insert(gid.clone(), group.clone());
                continue;
            }
        }
        if let Some(filtered) = crate::group::with_selection_core(group, &per_group, mode)? {
            new_groups.insert(gid.clone(), filtered);
        }
    }
    if new_groups.is_empty() {
        let example = match actors {
            SelectionSet::Actors(ids) => ids.first(),
            // An actor that is not in its group is an error above.
            SelectionSet::Specific(_) | SelectionSet::Mixed { .. } => None,
        };
        let example = example.map(|id| written_id(id, dataset.actor_dtype()));
        return Err(Error::EmptySelection { mode, example });
    }
    let metadata = rebuild_metadata_from_children(
        &dataset.metadata,
        new_groups.values().map(|g| g.metadata()),
    )?;
    Ok(Dataset::from_parts(
        new_groups,
        metadata,
        dataset.annotation_config.clone(),
        dataset.prediction_config.clone(),
        dataset.group_dtype.clone(),
    ))
}

macro_rules! impl_dataset_with_selection {
    ($elem:ident) => {
        impl<A: AnnotationState, P: PredictionState> Dataset<$elem<A, P>, A, P> {
            pub fn with_selection(
                &self,
                actors: &SelectionSet,
                mode: SelectionMode,
            ) -> Result<Self> {
                let new_ds = dataset_with_selection_core(self, actors, mode)?;
                let lookups = Container::element_lookups(&new_ds);
                let keys = Container::identity_keys(&new_ds);

                if let Some(source_obs) = self.annotation_cache.get() {
                    crate::observations::precache_selection(source_obs, &keys, &lookups, |obs| {
                        crate::observations::precache_and_distribute(
                            &new_ds,
                            obs,
                            |ds| &ds.annotation_cache,
                            |group, group_obs| {
                                crate::observations::precache_and_distribute(
                                    group,
                                    group_obs,
                                    |g| &g.annotation_cache,
                                    |elem, elem_obs| {
                                        let _ = elem.annotation_cache.set(elem_obs);
                                    },
                                );
                            },
                        );
                    })?;
                }

                if let Some(source_obs) = self.prediction_cache.get() {
                    crate::observations::precache_selection(source_obs, &keys, &lookups, |obs| {
                        crate::observations::precache_and_distribute(
                            &new_ds,
                            obs,
                            |ds| &ds.prediction_cache,
                            |group, group_obs| {
                                crate::observations::precache_and_distribute(
                                    group,
                                    group_obs,
                                    |g| &g.prediction_cache,
                                    |elem, elem_obs| {
                                        let _ = elem.prediction_cache.set(elem_obs);
                                    },
                                );
                            },
                        );
                    })?;
                }

                if let Some(source_obs) = self.annotation_assignment_cache.get() {
                    crate::observations::precache_selection(source_obs, &keys, &lookups, |obs| {
                        crate::observations::precache_and_distribute(
                            &new_ds,
                            obs,
                            |ds| &ds.annotation_assignment_cache,
                            |group, group_obs| {
                                crate::observations::precache_and_distribute(
                                    group,
                                    group_obs,
                                    |g| &g.annotation_assignment_cache,
                                    |elem, elem_obs| {
                                        let _ = elem.annotation_assignment_cache.set(elem_obs);
                                    },
                                );
                            },
                        );
                    })?;
                }

                if let Some(source_obs) = self.prediction_assignment_cache.get() {
                    crate::observations::precache_selection(source_obs, &keys, &lookups, |obs| {
                        crate::observations::precache_and_distribute(
                            &new_ds,
                            obs,
                            |ds| &ds.prediction_assignment_cache,
                            |group, group_obs| {
                                crate::observations::precache_and_distribute(
                                    group,
                                    group_obs,
                                    |g| &g.prediction_assignment_cache,
                                    |elem, elem_obs| {
                                        let _ = elem.prediction_assignment_cache.set(elem_obs);
                                    },
                                );
                            },
                        );
                    })?;
                }
                Ok(new_ds)
            }

            pub fn split<R: Rng>(
                &self,
                size: &Proportion,
                grouping: Option<&UnitGrouping>,
                rng: &mut R,
            ) -> Result<(Self, Self)> {
                Partitioning::new(self, None, grouping)
                    .split(size, rng, |actors, mode| self.with_selection(actors, mode))
            }

            pub fn k_fold<R: Rng>(
                &self,
                k: usize,
                grouping: Option<&UnitGrouping>,
                rng: &mut R,
            ) -> Result<Vec<(Self, Self)>> {
                Partitioning::new(self, None, grouping)
                    .k_fold(k, rng, |actors, mode| self.with_selection(actors, mode))
            }
        }
    };
}

impl_dataset_with_selection!(Individual);
impl_dataset_with_selection!(Dyad);

macro_rules! impl_dataset_category_validated {
    ($elem:ident) => {
        impl<P: PredictionState> Dataset<$elem<Annotated, P>, Annotated, P>
        where
            Dataset<$elem<Annotated, P>, Annotated, P>: HasAnnotations,
        {
            pub fn k_fold_validated<R: Rng>(
                &self,
                k: usize,
                categories: Option<&[String]>,
                grouping: Option<&UnitGrouping>,
                rng: &mut R,
            ) -> Result<Vec<(Self, Self)>> {
                Partitioning::covering(self, categories, grouping)?.k_fold(
                    k,
                    rng,
                    |actors, mode| self.with_selection(actors, mode),
                )
            }

            pub fn split_validated<R: Rng>(
                &self,
                size: &Proportion,
                categories: Option<&[String]>,
                grouping: Option<&UnitGrouping>,
                rng: &mut R,
            ) -> Result<(Self, Self)> {
                Partitioning::covering(self, categories, grouping)?.split(
                    size,
                    rng,
                    |actors, mode| self.with_selection(actors, mode),
                )
            }
        }
    };
}

impl_dataset_category_validated!(Individual);
impl_dataset_category_validated!(Dyad);

/// Actors as `(group_id, actor_id)` pairs.
pub(crate) type ActorSet = BTreeSet<(Id, Id)>;

/// The category codes that each actor has in any of its elements. Unlabeled
/// samples have none.
fn compute_actor_categories<D>(dataset: &D) -> ActorCategories
where
    D: Container<ItemKey = Id, Item: HasMetadataExt> + HasAnnotations,
{
    let mut result = ActorCategories::new();
    for (gid, group) in dataset.items() {
        let y = Labels::from_metadata(group.metadata(), dataset.category_config());
        let mut offset = 0;
        for (_, key, elem) in group.keyed_elements() {
            let n = elem.num_samples();
            let mut codes = BTreeSet::new();
            for i in offset..offset + n {
                if let Some(code) = y.code(i) {
                    codes.insert(code);
                }
            }
            result
                .entry((gid.clone(), D::Elem::actor_id(key).clone()))
                .or_default()
                .extend(codes);
            offset += n;
        }
    }
    result
}

/// What the coverage of a partitioning reads from one target.
pub(crate) struct CoveredTarget<'a> {
    name: Option<&'a str>,
    category_config: &'a CategoryConfig,
    actor_categories: ActorCategories,
    required: &'a [String],
}

impl<'a> CoveredTarget<'a> {
    /// `required` names the categories that every part has to hold, `None` for
    /// all of them, the background included.
    pub(crate) fn new<D>(dataset: &'a D, required: Option<&'a [String]>) -> Self
    where
        D: Container<ItemKey = Id, Item: HasMetadataExt> + HasAnnotations,
    {
        let category_config = dataset.category_config();
        Self {
            name: None,
            category_config,
            actor_categories: compute_actor_categories(dataset),
            required: required.unwrap_or(category_config.categories()),
        }
    }

    /// Show `name` with the categories and in the errors of this target.
    pub(crate) fn named(self, name: &'a str) -> Self {
        Self {
            name: Some(name),
            ..self
        }
    }

    /// The code of a required category and how an error writes the category.
    fn encode(&self, category: &String) -> Result<(u8, String)> {
        let code = encode_category(self.category_config.dtype(), "categories", category);
        let code = code.map_err(|error| error.in_optional_target(self.name))?;
        let name = match self.name {
            None => format!("'{category}'"),
            Some(target) => format!("'{category}' of target {target:?}"),
        };
        Ok((code, name))
    }
}

impl Coverage {
    /// Fails for a required name that the configuration of its target does not
    /// list, and for more than 256 categories in all targets.
    pub(crate) fn new(targets: Vec<CoveredTarget<'_>>) -> Result<Self> {
        let sizes = targets.iter().map(|t| t.category_config.categories().len());
        let count: usize = sizes.sum();
        if count > usize::from(u8::MAX) + 1 {
            return Err(Error::TooManyCategoriesInFolds { count });
        }
        let mut actor_categories = ActorCategories::new();
        // The codes of a target follow those of the targets before it.
        let mut first_code = 0;
        let (mut codes, mut names) = (Vec::new(), Vec::new());
        for target in targets {
            let shifted = |code: u8| {
                u8::try_from(first_code + usize::from(code))
                    .expect("at most 256 categories in all targets")
            };
            for category in target.required {
                let (code, name) = target.encode(category)?;
                codes.push(shifted(code));
                names.push(name);
            }
            for (actor, exhibited) in target.actor_categories {
                let codes = exhibited.into_iter().map(shifted);
                actor_categories.entry(actor).or_default().extend(codes);
            }
            first_code += target.category_config.categories().len();
        }
        Ok(Self {
            actor_categories,
            required: RequiredCategories::new(codes, names),
        })
    }

    /// The parts that have each code. `members` pairs each actor with its part.
    fn parts_by_code<'a>(
        &self,
        members: impl Iterator<Item = (usize, &'a (Id, Id))>,
    ) -> BTreeMap<u8, BTreeSet<usize>> {
        let mut parts: BTreeMap<u8, BTreeSet<usize>> = BTreeMap::new();
        for (part, actor) in members {
            for code in self.actor_categories.get(actor).into_iter().flatten() {
                parts.entry(*code).or_default().insert(part);
            }
        }
        parts
    }
}

/// The parts of a cross-validation.
pub(crate) struct Folds {
    pub actors: Vec<ActorSet>,
    /// The index of the fold for each category that only one fold has. The
    /// complement of this fold lacks the category.
    pub sole_holders: BTreeMap<u8, usize>,
}

/// The actors of a dataset and the conditions for dividing them.
pub(crate) struct Partitioning<'a> {
    actors: BTreeMap<Id, Vec<Id>>,
    id_dtypes: IdDtypes,
    coverage: Option<Coverage>,
    grouping: Option<&'a UnitGrouping>,
}

impl<'a> Partitioning<'a> {
    pub(crate) fn new<D: Container<ItemKey = Id>>(
        dataset: &D,
        coverage: Option<Coverage>,
        grouping: Option<&'a UnitGrouping>,
    ) -> Self {
        let actors = dataset
            .items()
            .iter()
            .map(|(gid, group)| {
                let actors = distinct_actors(group).into_iter().cloned();
                (gid.clone(), actors.collect())
            })
            .collect();
        let mut dtypes = dataset.identity_dtypes().into_iter();
        let mut next_dtype = || dtypes.next().expect("a dataset has group and actor ids");
        let id_dtypes = IdDtypes {
            group: next_dtype(),
            actor: next_dtype(),
        };
        Self {
            actors,
            id_dtypes,
            coverage,
            grouping,
        }
    }

    /// Divide the actors of an annotated dataset into parts that hold the
    /// categories `required` names, `None` for all of them.
    pub(crate) fn covering<D>(
        dataset: &D,
        required: Option<&[String]>,
        grouping: Option<&'a UnitGrouping>,
    ) -> Result<Self>
    where
        D: Container<ItemKey = Id, Item: HasMetadataExt> + HasAnnotations,
    {
        let coverage = Coverage::new(vec![CoveredTarget::new(dataset, required)])?;
        Ok(Self::new(dataset, Some(coverage), grouping))
    }

    fn num_actors(&self) -> usize {
        self.actors.values().map(Vec::len).sum()
    }

    /// Divide the actors in two and `select` the data of both parts.
    pub(crate) fn split<T>(
        self,
        size: &Proportion,
        rng: &mut impl Rng,
        select: impl Fn(&SelectionSet, SelectionMode) -> Result<T>,
    ) -> Result<(T, T)> {
        let target = crate::split::resolve_split_size(size, self.num_actors())?;
        let (coverage, id_dtypes) = (self.coverage.as_ref(), &self.id_dtypes);
        let (a, b) = match self.grouping {
            None => crate::split::stratified_split(self.actors, id_dtypes, coverage, target, rng)?,
            Some(grouping) => crate::split::grouped_split(
                self.actors,
                id_dtypes,
                grouping,
                coverage,
                target,
                rng,
            )?,
        };
        let select_part = |part| {
            let actors = SelectionSet::Specific(actor_set(part));
            select(&actors, SelectionMode::Select)
        };
        Ok((select_part(a)?, select_part(b)?))
    }

    /// The codes that several units have. A unit is a block of the grouping, or
    /// an actor without one.
    fn codes_of_several_units(&self) -> BTreeSet<u8> {
        let Some(coverage) = &self.coverage else {
            return BTreeSet::new();
        };
        let block_of = |actor| self.grouping.and_then(|grouping| grouping.block_of(actor));
        // Without a grouping, the index of an actor stands for its block.
        let actors = coverage.actor_categories.keys().enumerate();
        let members = actors.map(|(i, actor)| (block_of(actor).unwrap_or(i), actor));
        let mut units_by_code = coverage.parts_by_code(members);
        units_by_code.retain(|_, units| units.len() > 1);
        units_by_code.into_keys().collect()
    }

    /// Divide the actors into `k` folds once. Only the required categories
    /// restrict the draw.
    fn draw_folds(&self, k: usize, rng: &mut impl Rng) -> Result<Folds> {
        let (coverage, id_dtypes) = (self.coverage.as_ref(), &self.id_dtypes);
        let actors = self.actors.clone();
        let folds = match self.grouping {
            None => crate::split::stratified_k_fold(actors, id_dtypes, coverage, k, rng)?,
            Some(grouping) => {
                crate::split::grouped_k_fold(actors, id_dtypes, grouping, coverage, k, rng)?
            }
        };
        let actors: Vec<ActorSet> = folds.into_iter().map(actor_set).collect();
        let members = actors.iter().enumerate();
        let members = members.flat_map(|(i, fold)| fold.iter().map(move |actor| (i, actor)));
        let folds_by_code = coverage.map(|coverage| coverage.parts_by_code(members));
        let sole_holders = folds_by_code
            .unwrap_or_default()
            .into_iter()
            .filter(|(_, folds)| folds.len() == 1)
            .flat_map(|(code, folds)| folds.into_iter().map(move |fold| (code, fold)))
            .collect();
        Ok(Folds {
            actors,
            sole_holders,
        })
    }

    /// Divide the actors into `k` folds.
    ///
    /// The folds are drawn again while one of them alone has a category that
    /// several units show. If this is the case in every draw, the result is one with
    /// the fewest such categories.
    pub(crate) fn folds(self, k: usize, rng: &mut impl Rng) -> Result<Folds> {
        // The required categories can keep another one in a single fold in every
        // draw. Otherwise, about one draw in 64 spreads six categories of two units
        // each over two folds, and 500 draws almost always contain such a draw.
        const MAX_DRAWS: usize = 500;
        let actors = self.num_actors();
        if k < 2 || k > actors {
            return Err(Error::InvalidFoldCount { k, actors });
        }
        let shared = self.codes_of_several_units();
        let gathered = |folds: &Folds| {
            let codes = folds.sole_holders.keys();
            codes.filter(|code| shared.contains(code)).count()
        };
        let mut best = self.draw_folds(k, rng)?;
        for _ in 1..MAX_DRAWS {
            if gathered(&best) == 0 {
                break;
            }
            if let Ok(folds) = self.draw_folds(k, rng)
                && gathered(&folds) < gathered(&best)
            {
                best = folds;
            }
        }
        Ok(best)
    }

    /// Divide the actors into `k` folds and `select` the data of each fold's
    /// complement and of the fold.
    pub(crate) fn k_fold<T>(
        self,
        k: usize,
        rng: &mut impl Rng,
        select: impl Fn(&SelectionSet, SelectionMode) -> Result<T>,
    ) -> Result<Vec<(T, T)>> {
        self.folds(k, rng)?
            .actors
            .into_iter()
            .map(|fold| {
                let actors = SelectionSet::Specific(fold);
                let complement = select(&actors, SelectionMode::Discard)?;
                Ok((complement, select(&actors, SelectionMode::Select)?))
            })
            .collect()
    }
}

fn actor_set(by_group: BTreeMap<Id, BTreeSet<Id>>) -> ActorSet {
    by_group
        .into_iter()
        .flat_map(|(gid, actors)| actors.into_iter().map(move |actor| (gid.clone(), actor)))
        .collect()
}

#[cfg(test)]
mod tests {
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    use super::*;
    use crate::split::tests::covering;

    /// Units with these codes, to be divided into `k` folds. A unit is an actor of
    /// one group, or a block with an actor in each of two groups.
    struct Units {
        codes: &'static [&'static [u8]],
        required: &'static [u8],
        k: usize,
    }

    impl Units {
        /// The first draw and the folds of a seed, each with the generator after it.
        fn draw(&self, blocks: bool, seed: u64) -> [(Result<Folds>, StdRng); 2] {
            let mut actors: BTreeMap<Id, Vec<Id>> = BTreeMap::new();
            let mut categories = ActorCategories::new();
            let mut block_of = BTreeMap::new();
            for group in 0..=i64::from(blocks) {
                for (block, codes) in self.codes.iter().enumerate() {
                    let actor = (Id::I64(group), Id::I64(block as i64));
                    actors
                        .entry(actor.0.clone())
                        .or_default()
                        .push(actor.1.clone());
                    categories.insert(actor.clone(), codes.iter().copied().collect());
                    block_of.insert(actor, block);
                }
            }
            let grouping = UnitGrouping::new("Actor", block_of, Vec::new());
            let partitioning = || Partitioning {
                actors: actors.clone(),
                id_dtypes: IdDtypes::INTEGERS,
                coverage: Some(covering(&categories, self.required)),
                grouping: blocks.then_some(&grouping),
            };
            let [mut a, mut b] = [seed; 2].map(StdRng::seed_from_u64);
            let first = partitioning().draw_folds(self.k, &mut a);
            let folds = partitioning().folds(self.k, &mut b);
            [(first, a), (folds, b)]
        }
    }

    #[test]
    fn folds_are_drawn_again_while_one_alone_has_a_category_of_two_units() {
        let units = Units {
            codes: &[&[0, 1], &[0, 1], &[0, 2], &[0], &[0], &[0]],
            required: &[0],
            k: 2,
        };
        for blocks in [false, true] {
            let mut kept = 0;
            for seed in 0..40 {
                let [(first, a), (folds, b)] = units.draw(blocks, seed);
                let (first, folds) = (first.unwrap(), folds.unwrap());
                assert!(folds.sole_holders.keys().eq(&[2]));
                if first.sole_holders.contains_key(&1) {
                    assert_ne!(a, b);
                } else {
                    assert_eq!((first.actors, a), (folds.actors, b));
                    kept += 1;
                }
            }
            assert!(kept > 0 && kept < 40, "{kept}");
        }
    }

    #[test]
    fn a_category_that_stays_in_one_fold_leaves_a_rarer_one_in_two() {
        // The fold without unit 3 needs units 0 to 2, which are all with code 3.
        let units = Units {
            codes: &[&[0, 3], &[1, 3], &[2, 3], &[0, 1, 2], &[4], &[4], &[], &[]],
            required: &[0, 1, 2],
            k: 2,
        };
        for blocks in [false, true] {
            for seed in 0..40 {
                let [_, (folds, _)] = units.draw(blocks, seed);
                assert!(folds.unwrap().sole_holders.keys().eq(&[3]));
            }
        }
    }

    #[test]
    fn folds_fail_only_if_their_first_draw_does() {
        // The search finds folds for some seeds, and code 5 is then in one of them.
        let units = Units {
            codes: &[
                &[2, 3, 4],
                &[1, 5],
                &[0, 1, 3, 4],
                &[0, 1, 4],
                &[0, 1, 2, 3],
                &[0, 3, 4],
                &[1, 2, 3],
                &[2, 4],
                &[0, 5],
            ],
            required: &[0, 1, 2, 3, 4],
            k: 4,
        };
        let mut failed = 0;
        for seed in 0..20 {
            let [(first, a), (folds, b)] = units.draw(false, seed);
            match (first, folds) {
                (Ok(_), Ok(folds)) => assert!(folds.sole_holders.contains_key(&5)),
                (Err(first), Err(error)) => {
                    assert_eq!((first.to_string(), a), (error.to_string(), b));
                    failed += 1;
                }
                _ => panic!("the first draw decides"),
            }
        }
        assert!(failed > 0 && failed < 20, "{failed}");
    }
}
