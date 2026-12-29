use std::collections::{BTreeMap, BTreeSet};

use columnar_store::ColumnBuffer;
use ndarray::{Array2, ArrayView2};
use rand::Rng;

use crate::Id;
use crate::annotation::{AnnotationState, HasAnnotations};
use crate::element::{Container, Dyad, Element, HasMetadataExt, Individual};
use crate::error::{Error, Result};
use crate::extractor::Extractor;
use crate::model::Model;
use crate::prediction::{Predicted, PredictionState, predict_elements, proba_blocks, single};
use crate::sampling::{SampleWeighting, SamplingFunction};
use crate::split::{SelectionMode, SelectionSet, UnitGrouping};
use crate::training::{Configs, Seeds, Training};

use super::Dataset;
use super::fit::OneTargetTraining;
use super::selection::{Folds, Partitioning};

/// Fit one model per fold and predict every element with the model whose
/// training data has nothing of its actor. Returns one buffer of probabilities
/// and one configuration per target. Fails before the first draw if `extractor`
/// cannot read every element.
///
/// `names` holds the name of each target. For each fold, `select` leaves out its
/// actors and `training` trains a model on the rest. An error in the training
/// contains the number of the fold.
///
/// The draws for the `sole_holders` come before the first fit, because they can
/// fail. Their rows stay in memory until the fit of their fold.
#[allow(clippy::too_many_arguments)]
pub(crate) fn cross_predict<C, T, Tr: Training<T>>(
    container: &C,
    folds: Folds,
    extractor: &dyn Extractor<C::Elem>,
    names: &[Option<&str>],
    rng: &mut impl Rng,
    select: impl Fn(&SelectionSet, SelectionMode) -> Result<T>,
    training: &Tr,
    predict_proba: impl Fn(&Tr::Model, ArrayView2<'_, f64>) -> Result<Vec<Array2<f64>>>,
) -> Result<(Vec<ColumnBuffer<f64>>, Configs)>
where
    C: Container + HasMetadataExt,
{
    extractor.validate_keyed(&container.keyed_elements())?;
    let Folds {
        actors: folds,
        sole_holders,
    } = folds;
    let seeds: Vec<Seeds> = folds.iter().map(|_| Seeds::next(rng)).collect();
    let mut fold_configs: Option<Configs> = None;
    let mut draw_fold = |i: usize| -> Result<(Tr::Sample, Configs)> {
        let test_set = SelectionSet::Specific(folds[i].clone());
        let train = select(&test_set, SelectionMode::Discard)?;
        let drawn = training.draw(&train, seeds[i].draw);
        let (sample, configs) = drawn.map_err(|e| e.in_fold(i + 1))?;
        let expected = fold_configs.get_or_insert_with(|| configs.clone());
        let pairs = expected.iter().zip(&configs);
        if let Some((_, target)) = pairs.zip(names).find(|((a, b), _)| a != b) {
            let error = Error::InconsistentFoldCategories.in_optional_target(*target);
            return Err(error.in_fold(i + 1));
        }
        Ok((sample, configs))
    };
    let at_risk: BTreeSet<usize> = sole_holders.into_values().collect();
    let mut drawn: BTreeMap<usize, (Tr::Sample, Configs)> = at_risk
        .into_iter()
        .map(|i| Ok((i, draw_fold(i)?)))
        .collect::<Result<_>>()?;
    let mut fold_models: Vec<Tr::Model> = Vec::with_capacity(folds.len());
    for (i, seeds) in seeds.iter().enumerate() {
        let (sample, configs) = drawn.remove(&i).map_or_else(|| draw_fold(i), Ok)?;
        let fitted = training.fit(sample, &configs, seeds.model);
        fold_models.push(fitted.map_err(|e| e.in_fold(i + 1))?);
    }
    let configs = fold_configs.expect("k >= 2 guarantees at least one fold");

    let mut actor_to_fold: BTreeMap<(Id, Id), usize> = BTreeMap::new();
    for (fold_idx, fold_actors) in folds.into_iter().enumerate() {
        actor_to_fold.extend(fold_actors.into_iter().map(|actor| (actor, fold_idx)));
    }
    let element_models: Vec<&Tr::Model> = container
        .keyed_elements()
        .iter()
        .map(|&(group_id, key, _)| {
            let group_id = group_id.expect("Dataset keyed_elements always provides group_id");
            let fold = actor_to_fold
                .get(&(group_id.clone(), C::Elem::actor_id(key).clone()))
                .expect("every actor assigned to a fold");
            &fold_models[*fold]
        })
        .collect();
    let blocks = proba_blocks(names, &configs);
    let buffers = predict_elements(container, extractor, &blocks, |i, x| {
        predict_proba(element_models[i], x)
    })?;
    Ok((buffers, configs))
}

macro_rules! impl_dataset_k_fold_predict {
    ($elem:ident) => {
        impl<A: AnnotationState, P: PredictionState> Dataset<$elem<A, P>, A, P>
        where
            Dataset<$elem<A, P>, A, P>: HasAnnotations,
        {
            /// Fit one model per fold and predict each fold with the one that saw
            /// nothing of it.
            ///
            /// `categories` names the categories that every fold and its complement
            /// must have, `None` for all of them. Every draw needs all categories of
            /// the configuration that `sampling_fn` returns.
            #[allow(clippy::too_many_arguments)]
            pub fn k_fold_predict<M, Ex, S>(
                &self,
                k: usize,
                categories: Option<&[String]>,
                grouping: Option<&UnitGrouping>,
                model: &M,
                extractor: &Ex,
                sampling_fn: &S,
                sample_weighting: SampleWeighting<'_>,
                rng: &mut impl Rng,
            ) -> Result<Dataset<$elem<A, Predicted>, A, Predicted>>
            where
                M: Model,
                Ex: Extractor<$elem<A, P>>,
                S: SamplingFunction<Self, $elem<A, P>>,
            {
                let folds = Partitioning::covering(self, categories, grouping)?.folds(k, rng)?;
                let training =
                    OneTargetTraining::new(model, extractor, sampling_fn, sample_weighting)?;
                let (buffers, configs) = cross_predict(
                    self,
                    folds,
                    extractor,
                    &[None],
                    rng,
                    |actors, mode| self.with_selection(actors, mode),
                    &training,
                    |fitted, x| Ok(vec![fitted.predict_proba(x)?]),
                )?;
                let (buf, category_config) = (single(buffers), single(configs));
                let pred = category_config.clone();
                crate::prediction::predict_and_rebuild(
                    self,
                    buf,
                    category_config,
                    |elem, metadata| {
                        elem.with_state(metadata, elem.annotation_config.clone(), pred.clone())
                    },
                )
            }
        }
    };
}
impl_dataset_k_fold_predict!(Individual);
impl_dataset_k_fold_predict!(Dyad);
