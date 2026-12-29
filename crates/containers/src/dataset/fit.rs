use std::sync::Arc;

use ndarray::Array2;
use rand::Rng;

use crate::annotation::{AnnotationState, HasAnnotations};
use crate::category_config::CategoryConfig;
use crate::element::{Element, ElementIterable};
use crate::error::{Error, Result};
use crate::extractor::Extractor;
use crate::model::Model;
use crate::prediction::{PredictionState, single};
use crate::sampling::{SampleWeighting, SamplingFunction};
use crate::training::{Configs, Training, check_drawn_labels, weights_of_labels};

use super::Dataset;

/// The training of a [`Model`] for one target.
pub(super) struct OneTargetTraining<'a, M, E: Element, S> {
    model: &'a M,
    extractor: &'a dyn Extractor<E>,
    sampling_fn: &'a S,
    weighting: SampleWeighting<'a>,
}

impl<'a, M: Model, E: Element, S> OneTargetTraining<'a, M, E, S> {
    /// Fails if the model does not take a seed.
    pub(super) fn new(
        model: &'a M,
        extractor: &'a dyn Extractor<E>,
        sampling_fn: &'a S,
        weighting: SampleWeighting<'a>,
    ) -> Result<Self> {
        model.with_random_state(0)?;
        Ok(Self {
            model,
            extractor,
            sampling_fn,
            weighting,
        })
    }
}

impl<T, M, E, S> Training<T> for OneTargetTraining<'_, M, E, S>
where
    M: Model,
    E: Element,
    S: SamplingFunction<T, E>,
{
    type Sample = (Array2<f64>, Vec<u8>);
    type Model = M;

    fn draw(&self, train: &T, seed: u32) -> Result<(Self::Sample, Configs)> {
        let (x, y, config) = self.sampling_fn.sample(train, self.extractor, seed)?;
        let (rows, labels) = (x.nrows(), y.len());
        if rows != labels {
            return Err(Error::LabelCountMismatch { rows, labels });
        }
        check_drawn_labels(&y, &config)?;
        Ok(((x, y), vec![config]))
    }

    fn fit(&self, (x, y): Self::Sample, configs: &[Arc<CategoryConfig>], seed: u32) -> Result<M> {
        let weights = weights_of_labels(&y, &configs[0], self.weighting)?;
        let fresh = self.model.with_random_state(seed)?;
        fresh.fit(x.view(), &y, weights.as_deref())
    }
}

impl<E: Element, A: AnnotationState, P: PredictionState> Dataset<E, A, P>
where
    Dataset<E, A, P>: HasAnnotations,
{
    /// Fit a copy of `model` to rows of the whole dataset, as `k_fold_predict`
    /// does for the train part of a fold. Returns it with the configuration of
    /// the drawn rows.
    pub fn fit<M: Model>(
        &self,
        model: &M,
        extractor: &impl Extractor<E>,
        sampling_fn: &impl SamplingFunction<Self, E>,
        sample_weighting: SampleWeighting<'_>,
        rng: &mut impl Rng,
    ) -> Result<(M, Arc<CategoryConfig>)> {
        let training = OneTargetTraining::new(model, extractor, sampling_fn, sample_weighting)?;
        extractor.validate_keyed(&self.keyed_elements())?;
        let (fitted, configs) = training.train(self, rng)?;
        Ok((fitted, single(configs)))
    }
}
