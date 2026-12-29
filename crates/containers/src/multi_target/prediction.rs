use std::borrow::Cow;
use std::collections::BTreeMap;
use std::sync::Arc;

use ndarray::ArcArray2;

use crate::annotation::HasAnnotations;
use crate::category_config::CategoryConfig;
use crate::element::Container;
use crate::error::Result;
use crate::group::{confusion_intervals_container, confusion_timestamps_container};
use crate::prediction::{
    HasPredictions, PredictedElement, discretize_container, rebuild_predicted,
};
use crate::scoring::ConfusionCounts;

use super::{ByTarget, MultiTarget, Named, TargetDataset, check_elements, check_targets, try_map};

/// An annotated and predicted dataset that can be one target of a
/// [`MultiTarget`].
#[allow(private_bounds)]
pub trait PredictedTargetDataset:
    TargetDataset + HasPredictions + Container<Elem: PredictedElement + HasAnnotations>
{
}

impl<D> PredictedTargetDataset for D where
    D: TargetDataset + HasPredictions + Container<Elem: PredictedElement + HasAnnotations>
{
}

impl<D: TargetDataset> MultiTarget<D> {
    /// Attach or replace the probabilities of every target. Each matrix has one
    /// row per sample and one column per category of its configuration.
    pub fn with_predictions(
        &self,
        y_proba: BTreeMap<String, ArcArray2<f64>>,
        category_configs: BTreeMap<String, Arc<CategoryConfig>>,
    ) -> Result<MultiTarget<D::Predicted>> {
        let names = self.names();
        check_targets("y_proba", &names, y_proba.keys(), Named::All)?;
        check_targets(
            "category_config",
            &names,
            category_configs.keys(),
            Named::All,
        )?;
        let targets = try_map(self.iter(), |name, dataset| {
            let config = Arc::clone(&category_configs[name]);
            let predicted = dataset.with_predictions(y_proba[name].clone(), config)?;
            Ok(Arc::new(predicted))
        })?;
        MultiTarget::new(targets)
    }
}

impl<D: PredictedTargetDataset> MultiTarget<D> {
    /// Replace the dataset of each target with the one `function` returns for
    /// its name and dataset.
    ///
    /// Fails if a returned dataset has other elements.
    pub fn map_targets(
        &self,
        mut function: impl FnMut(&str, &Arc<D>) -> Result<Arc<D>>,
    ) -> Result<Self> {
        let targets = try_map(self.iter(), &mut function)?;
        check_elements(&targets, self.first())?;
        Self::new(targets)
    }

    /// Discretize the probabilities of every target. `thresholds` holds the
    /// thresholds by category of some targets. The others use none.
    #[allow(private_bounds)]
    pub fn discretize(&self, thresholds: &BTreeMap<String, BTreeMap<String, f64>>) -> Result<Self>
    where
        D: Container<
            Rebuilt<<D as Container>::Elem, <D as Container>::Ann, <D as Container>::Pred> = D,
        >,
    {
        check_targets("thresholds", &self.names(), thresholds.keys(), Named::AnyOf)?;
        self.map_targets(|name, dataset| {
            let metadata = discretize_container(&**dataset, thresholds.get(name))?;
            Ok(Arc::new(rebuild_predicted(&**dataset, metadata)?))
        })
    }

    /// Per-timestamp confusion matrix of each target. `ignore` names annotated
    /// categories of some targets to leave out.
    pub fn confusion_timestamps(
        &self,
        ignore: &BTreeMap<String, Vec<String>>,
    ) -> Result<ByTarget<ConfusionCounts>> {
        self.confusion(ignore, confusion_timestamps_container)
    }

    /// Confusion matrix over the annotation intervals of each target. `ignore`
    /// names annotated categories of some targets to leave out.
    pub fn confusion_annotations(
        &self,
        ignore: &BTreeMap<String, Vec<String>>,
    ) -> Result<ByTarget<ConfusionCounts>> {
        self.confusion(ignore, |dataset, ignored| {
            confusion_intervals_container(dataset, true, ignored)
        })
    }

    /// Confusion matrix over the prediction intervals of each target. `ignore`
    /// names annotated categories of some targets to leave out.
    pub fn confusion_predictions(
        &self,
        ignore: &BTreeMap<String, Vec<String>>,
    ) -> Result<ByTarget<ConfusionCounts>> {
        self.confusion(ignore, |dataset, ignored| {
            confusion_intervals_container(dataset, false, ignored)
        })
    }

    /// Per-category F1 scores of each target at timestamp level.
    pub fn f1_score_timestamps(
        &self,
        zero_division: f64,
        ignore: &BTreeMap<String, Vec<String>>,
    ) -> Result<ByTarget<Vec<f64>>> {
        Ok(f1_scores(self.confusion_timestamps(ignore)?, zero_division))
    }

    /// Per-category F1 scores of each target at annotation interval level.
    pub fn f1_score_annotations(
        &self,
        zero_division: f64,
        ignore: &BTreeMap<String, Vec<String>>,
    ) -> Result<ByTarget<Vec<f64>>> {
        Ok(f1_scores(
            self.confusion_annotations(ignore)?,
            zero_division,
        ))
    }

    /// Per-category F1 scores of each target at prediction interval level.
    pub fn f1_score_predictions(
        &self,
        zero_division: f64,
        ignore: &BTreeMap<String, Vec<String>>,
    ) -> Result<ByTarget<Vec<f64>>> {
        Ok(f1_scores(
            self.confusion_predictions(ignore)?,
            zero_division,
        ))
    }

    fn confusion(
        &self,
        ignore: &BTreeMap<String, Vec<String>>,
        confusion: impl for<'d> Fn(&'d D, &[String]) -> Result<Cow<'d, ConfusionCounts>>,
    ) -> Result<ByTarget<ConfusionCounts>> {
        check_targets("ignore", &self.names(), ignore.keys(), Named::AnyOf)?;
        try_map(self.iter(), |name, dataset| {
            let ignored = ignore.get(name).map_or(&[][..], Vec::as_slice);
            Ok(confusion(dataset, ignored)?.into_owned())
        })
    }
}

fn f1_scores(counts: ByTarget<ConfusionCounts>, zero_division: f64) -> ByTarget<Vec<f64>> {
    counts
        .into_iter()
        .map(|(name, counts)| (name, counts.into_f1(zero_division)))
        .collect()
}
