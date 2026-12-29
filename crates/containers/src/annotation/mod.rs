use std::sync::OnceLock;

use crate::observations::Observations;

pub(crate) mod annotate;
pub(crate) mod element;
pub(crate) mod labels;

#[cfg(test)]
mod sparse_tests;
#[cfg(test)]
mod tests;

#[cfg(test)]
pub(crate) use annotate::dense_codes_into;
pub(crate) use annotate::{annotate_container, impl_with_annotations};
pub use labels::{Gaps, Labels};
pub(crate) use labels::{LabelEncoding, code_or_nan};
pub use state::{Annotated, AnnotationState, Raw};
pub use traits::HasAnnotations;

/// A slot for an observation table. `()` is the slot of a state that has none.
pub(crate) trait CacheAccess {
    fn get(&self) -> Option<&Observations>;
    fn set(&self, obs: Observations) -> std::result::Result<(), Observations>;
}

impl CacheAccess for OnceLock<Observations> {
    fn get(&self) -> Option<&Observations> {
        OnceLock::get(self)
    }
    fn set(&self, obs: Observations) -> std::result::Result<(), Observations> {
        OnceLock::set(self, obs)
    }
}

impl CacheAccess for () {
    fn get(&self) -> Option<&Observations> {
        None
    }
    fn set(&self, _obs: Observations) -> std::result::Result<(), Observations> {
        Ok(())
    }
}

pub(crate) mod state {
    use std::sync::{Arc, OnceLock};

    use crate::category_config::CategoryConfig;
    use crate::observations::Observations;
    use crate::scoring::ConfusionCache;

    use super::CacheAccess;

    /// Whether elements and containers have annotations.
    #[allow(private_bounds)]
    pub trait AnnotationState: Clone + std::fmt::Debug {
        type Config: Clone + std::fmt::Debug;
        type Cache: Default + CacheAccess;

        type ConfusionCache: Default;
    }

    #[derive(Clone, Debug)]
    pub struct Raw;
    impl AnnotationState for Raw {
        type Config = ();
        type Cache = ();
        type ConfusionCache = ();
    }

    #[derive(Clone, Debug)]
    pub struct Annotated;
    impl AnnotationState for Annotated {
        type Config = Arc<CategoryConfig>;
        type Cache = OnceLock<Observations>;
        type ConfusionCache = ConfusionCache;
    }
}

pub(crate) mod traits {
    use std::sync::Arc;

    use crate::category_config::CategoryConfig;
    use crate::element::{CacheKind, Container, HasMetadata};
    use crate::observations::Observations;

    use super::{Annotated, AnnotationState, Labels, annotate::container_to_annotations};

    pub trait HasAnnotations: HasMetadata {
        fn category_config(&self) -> &Arc<CategoryConfig>;
        fn y(&self) -> Labels<'_>;
        fn annotation_cache(&self) -> &<Annotated as AnnotationState>::Cache;

        /// The annotation table with the prediction assigned to each interval.
        /// Reading the plain table does not run the matching.
        fn annotation_assignment_cache(&self) -> &<Annotated as AnnotationState>::Cache;

        fn confusion_cache(&self) -> &<Annotated as AnnotationState>::ConfusionCache;

        #[allow(private_bounds)]
        fn annotations(&self) -> &Observations
        where
            Self: Container + Sized,
        {
            self.annotation_cache().get_or_init(|| {
                let obs = container_to_annotations(self)
                    .expect("y column is valid after with_annotations");
                crate::observations::distribute_to_items(self, &obs, |item, item_obs| {
                    item.distribute_observations(item_obs, CacheKind::Annotation)
                });
                obs
            })
        }
    }
}

#[cfg(test)]
pub(crate) use annotation_test_helpers::{categorical_column_from_labels, i64_column};

#[cfg(test)]
mod annotation_test_helpers {
    use std::sync::Arc;

    use columnar_store::{CategoricalDtype, Column, ColumnBuffer, ColumnWriter};
    use ndarray::IxDyn;

    pub(crate) fn categorical_column_from_labels(
        dtype: &Arc<CategoricalDtype>,
        labels: &[&str],
    ) -> columnar_store::Column {
        let codes: Vec<u8> = labels
            .iter()
            .map(|&s| dtype.encode(s).expect("label must be in dtype"))
            .collect();
        let len = codes.len();
        ColumnBuffer::from_vec(codes)
            .into_categorical_column(IxDyn(&[len]), Arc::clone(dtype))
            .expect("valid codes")
    }

    pub(crate) fn i64_column(values: Vec<i64>) -> Column {
        let len = values.len();
        ColumnBuffer::from_vec(values)
            .into_column(IxDyn(&[len]))
            .expect("i64 column from vec")
    }
}
