use std::sync::Arc;

use ndarray::{Array2, ArrayView2};
use rand::Rng;

use crate::category_config::CategoryConfig;
use crate::element::Container;
use crate::error::{Error, Result};
use crate::extractor::Extractor;
use crate::sampling::SampleWeighting;
use crate::training::{Configs, Training, check_drawn_labels, weights_of_labels};

use super::label_weights::{labeled_codes, weight_matrix};
use super::sampling::TargetSample;
use super::{ByTarget, MultiTarget, TargetCodes, TargetDataset, names_of, owned, try_map};

/// A classifier that learns several targets at once.
pub trait MultiTargetModel: Sized {
    /// A fitted copy. `y` has one column per target and is NaN where a target
    /// is unlabeled. `sample_weight` has the shape of `y`.
    fn fit(
        &self,
        x: ArrayView2<'_, f64>,
        y: ArrayView2<'_, f32>,
        sample_weight: Option<ArrayView2<'_, f64>>,
        random_state: u32,
    ) -> Result<Self>;
    /// One matrix per target, in the order of the columns of `y`, with one row
    /// per sample and one column per category in the order of the codes.
    /// Matrices of equal size in another order, or columns in another order
    /// inside a matrix, cannot be detected.
    fn predict_proba(&self, x: ArrayView2<'_, f64>) -> Result<Vec<Array2<f64>>>;
    fn is_fitted(&self) -> bool;
    /// Whether `fit` takes unlabeled samples and one weight per label.
    fn supports_unlabeled(&self) -> bool;
}

/// Draws the training rows of a model for several targets, with features from
/// the extractor that its predictions use.
pub trait MultiTargetSamplingFunction<D: TargetDataset> {
    fn sample(&self, train: &MultiTarget<D>, random_state: u32) -> Result<TargetSample>;
}

/// The labels of a draw as a classifier takes them, and the codes of the
/// labeled rows of each target.
pub(super) struct DrawnLabels {
    y: Array2<f32>,
    codes: Vec<Vec<u8>>,
}

impl DrawnLabels {
    /// Fails if the labels do not fit `n_samples` rows, the targets or their
    /// configurations, or leave out a category.
    fn new(
        y: TargetCodes,
        n_samples: usize,
        names: &[&str],
        configs: &[Arc<CategoryConfig>],
    ) -> Result<Self> {
        let y = y.into_labels();
        let expected = (n_samples, names.len());
        if y.dim() != expected {
            let got = y.dim();
            return Err(Error::LabelShapeMismatch { expected, got });
        }
        let targets = names
            .iter()
            .copied()
            .zip(y.columns().into_iter().zip(configs));
        let codes = try_map(targets, |_, (labels, config)| {
            let codes = labeled_codes(labels)?;
            check_drawn_labels(&codes, config)?;
            Ok(codes)
        })?;
        let codes = codes.into_iter().map(|(_, codes)| codes).collect();
        Ok(Self { y, codes })
    }

    fn has_unlabeled(&self) -> bool {
        self.codes.iter().any(|codes| codes.len() < self.y.nrows())
    }

    /// One weight per label and 0 where a target is unlabeled.
    fn weights(
        &self,
        names: &[&str],
        configs: &[Arc<CategoryConfig>],
        weighting: SampleWeighting<'_>,
    ) -> Result<Option<Array2<f64>>> {
        let targets = names.iter().copied().zip(self.codes.iter().zip(configs));
        let by_target = try_map(targets, |_, (codes, config)| {
            weights_of_labels(codes, config, weighting)
        })?;
        let by_column = by_target.into_iter().map(|(_, weights)| weights);
        let by_column: Option<Vec<_>> = by_column.collect();
        Ok(by_column.map(|by_column| weight_matrix(self.y.view(), by_column)))
    }
}

/// The training of a [`MultiTargetModel`].
pub(super) struct SeveralTargetsTraining<'a, M, S> {
    names: Vec<&'a str>,
    model: &'a M,
    sampling_fn: &'a S,
    weighting: SampleWeighting<'a>,
}

impl<'a, M: MultiTargetModel, S> SeveralTargetsTraining<'a, M, S> {
    /// Fails for weights that the model does not take.
    pub(super) fn new<D: TargetDataset>(
        targets: &'a MultiTarget<D>,
        model: &'a M,
        sampling_fn: &'a S,
        weighting: SampleWeighting<'a>,
    ) -> Result<Self> {
        let unweighted = matches!(weighting, SampleWeighting::Unweighted);
        if !unweighted && !model.supports_unlabeled() {
            return Err(Error::LabelWeightsUnsupported);
        }
        Ok(Self {
            names: targets.names(),
            model,
            sampling_fn,
            weighting,
        })
    }
}

impl<D, M, S> Training<MultiTarget<D>> for SeveralTargetsTraining<'_, M, S>
where
    D: TargetDataset,
    M: MultiTargetModel,
    S: MultiTargetSamplingFunction<D>,
{
    type Sample = (Array2<f64>, DrawnLabels);
    type Model = M;

    fn draw(&self, train: &MultiTarget<D>, seed: u32) -> Result<(Self::Sample, Configs)> {
        let sample = self.sampling_fn.sample(train, seed)?;
        let sampled = names_of(&sample.category_configs);
        if sampled != self.names {
            return Err(Error::SampledTargetsDiffer {
                expected: owned(&self.names),
                got: owned(&sampled),
            });
        }
        let configs = sample.category_configs.into_iter();
        let configs: Configs = configs.map(|(_, config)| config).collect();
        let labels = DrawnLabels::new(sample.y, sample.x.nrows(), &self.names, &configs)?;
        Ok(((sample.x, labels), configs))
    }

    fn fit(
        &self,
        (x, labels): Self::Sample,
        configs: &[Arc<CategoryConfig>],
        seed: u32,
    ) -> Result<M> {
        if labels.has_unlabeled() && !self.model.supports_unlabeled() {
            return Err(Error::UnlabeledUnsupported);
        }
        let weights = labels.weights(&self.names, configs, self.weighting)?;
        let weights = weights.as_ref().map(|weights| weights.view());
        self.model.fit(x.view(), labels.y.view(), weights, seed)
    }
}

#[allow(private_bounds)]
impl<D: TargetDataset> MultiTarget<D> {
    /// Fit a copy of `model` to rows of the whole dataset, as `k_fold_predict`
    /// does for the train part of a fold. Returns it with the configurations of
    /// the drawn rows, which [`predict`](Self::predict) takes.
    pub fn fit<M: MultiTargetModel>(
        &self,
        model: &M,
        extractor: &impl Extractor<<D as Container>::Elem>,
        sampling_fn: &impl MultiTargetSamplingFunction<D>,
        sample_weighting: SampleWeighting<'_>,
        rng: &mut impl Rng,
    ) -> Result<(M, ByTarget<Arc<CategoryConfig>>)> {
        let training = SeveralTargetsTraining::new(self, model, sampling_fn, sample_weighting)?;
        extractor.validate_keyed(&self.first().keyed_elements())?;
        let (fitted, configs) = training.train(self, rng)?;
        Ok((
            fitted,
            owned(&self.names()).into_iter().zip(configs).collect(),
        ))
    }
}
