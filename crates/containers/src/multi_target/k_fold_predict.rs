use std::collections::BTreeMap;
use std::sync::Arc;

use columnar_store::ColumnBuffer;
use rand::Rng;

use crate::category_config::CategoryConfig;
use crate::dataset::k_fold_predict::cross_predict;
use crate::element::Container;
use crate::error::{Error, Result};
use crate::extractor::Extractor;
use crate::prediction::{predict_elements, proba_blocks};
use crate::sampling::SampleWeighting;
use crate::split::UnitGrouping;

use super::fit::{MultiTargetModel, MultiTargetSamplingFunction, SeveralTargetsTraining};
use super::{ByTarget, MultiTarget, Named, TargetDataset, check_targets, try_map};

#[allow(private_bounds)]
impl<D: TargetDataset> MultiTarget<D> {
    /// Predict every target with one fitted classifier. `category_configs`
    /// gives the categories of its matrices, in the order of the targets.
    pub fn predict(
        &self,
        model: &impl MultiTargetModel,
        extractor: &impl Extractor<<D as Container>::Elem>,
        category_configs: ByTarget<Arc<CategoryConfig>>,
    ) -> Result<MultiTarget<D::Predicted>> {
        let names = self.names();
        let (given, configs): (Vec<_>, Vec<_>) = category_configs.into_iter().unzip();
        check_targets("category_config", &names, &given, Named::All)?;
        if given != names {
            return Err(Error::TargetOrderDiffers {
                expected: super::owned(&names),
                got: given,
            });
        }
        if !model.is_fitted() {
            return Err(Error::NotFitted);
        }
        let blocks = proba_blocks(&self.targets_of_errors(), &configs);
        let proba = predict_elements(&**self.first(), extractor, &blocks, |_, x| {
            model.predict_proba(x)
        })?;
        self.with_proba_buffers(proba, configs)
    }

    /// Fit one classifier per fold and predict each fold with the one that saw
    /// nothing of it.
    ///
    /// `categories` names the categories that every fold and its complement
    /// must have, as in [`k_fold`](Self::k_fold). Every draw needs all categories
    /// of the configurations that `sampling_fn` returns. Weights are computed for
    /// each target from its labeled rows and are 0 elsewhere.
    #[allow(clippy::too_many_arguments)]
    pub fn k_fold_predict<M: MultiTargetModel>(
        &self,
        k: usize,
        categories: Option<&BTreeMap<String, Vec<String>>>,
        grouping: Option<&UnitGrouping>,
        model: &M,
        extractor: &impl Extractor<<D as Container>::Elem>,
        sampling_fn: &impl MultiTargetSamplingFunction<D>,
        sample_weighting: SampleWeighting<'_>,
        rng: &mut impl Rng,
    ) -> Result<MultiTarget<D::Predicted>> {
        let training = SeveralTargetsTraining::new(self, model, sampling_fn, sample_weighting)?;
        let folds = self.partitioning(categories, grouping)?.folds(k, rng)?;
        let (proba, configs) = cross_predict(
            &**self.first(),
            folds,
            extractor,
            &self.targets_of_errors(),
            rng,
            |actors, mode| self.with_selection(actors, mode),
            &training,
            |fitted, x| fitted.predict_proba(x),
        )?;
        self.with_proba_buffers(proba, configs)
    }

    fn targets_of_errors(&self) -> Vec<Option<&str>> {
        self.iter().map(|(name, _)| Some(name)).collect()
    }

    fn with_proba_buffers(
        &self,
        proba: Vec<ColumnBuffer<f64>>,
        configs: Vec<Arc<CategoryConfig>>,
    ) -> Result<MultiTarget<D::Predicted>> {
        let predictions = proba.into_iter().zip(configs);
        let targets = self.iter().zip(predictions);
        let targets = targets.map(|((name, dataset), prediction)| (name, (dataset, prediction)));
        MultiTarget::new(try_map(targets, |_, (dataset, (proba, config))| {
            Ok(Arc::new(dataset.with_proba_buffer(proba, config)?))
        })?)
    }
}
