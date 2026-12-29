use std::sync::Arc;

use tabular_intervals::{Integer, IntervalTable};

use crate::annotation::{
    Annotated, AnnotationState, Gaps, HasAnnotations, Labels, annotate_container,
    impl_with_annotations,
};
use crate::category_config::CategoryConfig;
use crate::element::{Dyad, Individual};
use crate::error::Result;
use crate::observations::Observations;
use crate::prediction::PredictionState;

use super::Group;

impl<P: PredictionState> HasAnnotations for Group<Individual<Annotated, P>, Annotated, P> {
    fn category_config(&self) -> &Arc<CategoryConfig> {
        &self.annotation_config
    }

    fn y(&self) -> Labels<'_> {
        Labels::from_metadata(&self.metadata, &self.annotation_config)
    }

    fn annotation_cache(&self) -> &<Annotated as AnnotationState>::Cache {
        &self.annotation_cache
    }

    fn annotation_assignment_cache(&self) -> &<Annotated as AnnotationState>::Cache {
        &self.annotation_assignment_cache
    }

    fn confusion_cache(&self) -> &<Annotated as AnnotationState>::ConfusionCache {
        &self.confusion_cache
    }
}

impl<P: PredictionState> HasAnnotations for Group<Dyad<Annotated, P>, Annotated, P> {
    fn category_config(&self) -> &Arc<CategoryConfig> {
        &self.annotation_config
    }

    fn y(&self) -> Labels<'_> {
        Labels::from_metadata(&self.metadata, &self.annotation_config)
    }

    fn annotation_cache(&self) -> &<Annotated as AnnotationState>::Cache {
        &self.annotation_cache
    }

    fn annotation_assignment_cache(&self) -> &<Annotated as AnnotationState>::Cache {
        &self.annotation_assignment_cache
    }

    fn confusion_cache(&self) -> &<Annotated as AnnotationState>::ConfusionCache {
        &self.confusion_cache
    }
}

macro_rules! impl_group_precache {
    ($elem:ty) => {
        impl<P: PredictionState> Group<$elem, Annotated, P> {
            pub(crate) fn with_precached_annotations(&self, obs: Option<Observations>) {
                match obs {
                    Some(o) => {
                        if self.annotation_cache.set(o).is_err() {
                            return;
                        }
                    }
                    None => {
                        if self.annotation_cache.get().is_some() {
                            return;
                        }
                        let _ = self.annotations();
                        return;
                    }
                }
                if let Some(cached) = self.annotation_cache.get() {
                    crate::observations::distribute_to_items(self, cached, |elem, elem_obs| {
                        let _ = elem.annotation_cache.set(elem_obs);
                    });
                }
            }
        }
    };
}
impl_group_precache!(Dyad<Annotated, P>);

impl_with_annotations!(Group<Individual<A, P>, A, P> => Group<Individual<Annotated, P>, Annotated, P>);

impl<A: AnnotationState, P: PredictionState> Group<Individual<A, P>, A, P> {
    /// Label the elements by a table of intervals. `gaps` says what the
    /// timestamps between them are. Earlier labels are replaced.
    pub fn with_annotations_and_gaps(
        &self,
        raw_observations: &IntervalTable<Integer>,
        category_config: Arc<CategoryConfig>,
        gaps: Gaps,
    ) -> Result<Group<Individual<Annotated, P>, Annotated, P>> {
        let cfg = category_config.clone();
        annotate_container(
            self,
            raw_observations,
            category_config,
            gaps,
            |individual, metadata| {
                individual.with_state(metadata, cfg.clone(), individual.prediction_config.clone())
            },
        )
    }
}

impl_with_annotations!(Group<Dyad<A, P>, A, P> => Group<Dyad<Annotated, P>, Annotated, P>);

impl<A: AnnotationState, P: PredictionState> Group<Dyad<A, P>, A, P> {
    /// Label the elements by a table of intervals. `gaps` says what the
    /// timestamps between them are. Earlier labels are replaced.
    pub fn with_annotations_and_gaps(
        &self,
        raw_observations: &IntervalTable<Integer>,
        category_config: Arc<CategoryConfig>,
        gaps: Gaps,
    ) -> Result<Group<Dyad<Annotated, P>, Annotated, P>> {
        let cfg = category_config.clone();
        annotate_container(
            self,
            raw_observations,
            category_config,
            gaps,
            |dyad, metadata| dyad.with_state(metadata, cfg.clone(), dyad.prediction_config.clone()),
        )
    }
}
