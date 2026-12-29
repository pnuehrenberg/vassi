use std::collections::BTreeMap;

use columnar_store::{CollectionView, DiscreteDType};

use crate::annotation::{AnnotationState, CacheAccess, Raw};
use crate::element::{
    CacheKind, Container, Dyad, Element, ElementExt, ElementIterable, Individual,
};
use crate::prediction::{PredictionState, Unpredicted};

macro_rules! impl_cache_traits_container {
    ($ty:ident { $($field:ident),+ }) => {
        impl<E: Element, A: AnnotationState, P: PredictionState> Clone for $ty<E, A, P> {
            fn clone(&self) -> Self {
                Self {
                    $($field: self.$field.clone(),)*
                    annotation_cache: Default::default(),
                    prediction_cache: Default::default(),
                    annotation_assignment_cache: Default::default(),
                    prediction_assignment_cache: Default::default(),
                    confusion_cache: Default::default(),
                }
            }
        }
        impl<E: Element + std::fmt::Debug, A: AnnotationState, P: PredictionState> std::fmt::Debug for $ty<E, A, P> {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.debug_struct(stringify!($ty))
                    $(.field(stringify!($field), &self.$field))*
                    .finish()
            }
        }
    };
}

impl_cache_traits_container!(Group {
    elements,
    metadata,
    annotation_config,
    prediction_config,
    actor_dtype
});

/// Individuals by id, or dyads by the ids of actor and recipient.
pub struct Group<E: Element, A: AnnotationState = Raw, P: PredictionState = Unpredicted> {
    pub(crate) elements: BTreeMap<E::Key, E>,
    pub(crate) metadata: CollectionView,
    pub(crate) annotation_config: A::Config,
    pub(crate) prediction_config: P::Config,
    pub(crate) actor_dtype: DiscreteDType,
    pub(crate) annotation_cache: A::Cache,
    pub(crate) prediction_cache: P::Cache,
    pub(crate) annotation_assignment_cache: A::Cache,
    pub(crate) prediction_assignment_cache: P::Cache,
    pub(crate) confusion_cache: A::ConfusionCache,
}

macro_rules! impl_container_for_group {
    ($Elem:ty) => {
        impl<A: AnnotationState, P: PredictionState> Container for Group<$Elem, A, P> {
            type Elem = $Elem;
            type Item = $Elem;
            type ItemKey = <$Elem as Element>::Key;

            fn items(&self) -> &BTreeMap<<$Elem as Element>::Key, $Elem> {
                &self.elements
            }
            fn item_partition_keys(&self) -> Vec<columnar_store::ColumnKey> {
                <$Elem>::identity_column_names()
                    .iter()
                    .map(|s| columnar_store::ColumnKey::new(*s))
                    .collect()
            }
            fn item_key_to_lookup(
                key: &<$Elem as Element>::Key,
            ) -> Vec<columnar_store::DiscreteScalar> {
                <$Elem>::key_to_lookup(key)
            }
            fn identity_keys(&self) -> Vec<columnar_store::ColumnKey> {
                <$Elem>::identity_column_names()
                    .iter()
                    .map(|s| columnar_store::ColumnKey::new(*s))
                    .collect()
            }
            fn element_lookups(&self) -> Vec<Vec<columnar_store::DiscreteScalar>> {
                self.iter()
                    .map(|(k, _)| <$Elem>::key_to_lookup(k))
                    .collect()
            }
            fn identity_dtypes(&self) -> Vec<DiscreteDType> {
                std::iter::repeat_n(
                    self.actor_dtype.clone(),
                    <$Elem>::identity_column_names().len(),
                )
                .collect()
            }
            fn cache_by_kind(&self, kind: CacheKind) -> &dyn CacheAccess {
                match kind {
                    CacheKind::Annotation => &self.annotation_cache as &dyn CacheAccess,
                    CacheKind::Prediction => &self.prediction_cache as &dyn CacheAccess,
                    CacheKind::AnnotationAssignment => {
                        &self.annotation_assignment_cache as &dyn CacheAccess
                    }
                    CacheKind::PredictionAssignment => {
                        &self.prediction_assignment_cache as &dyn CacheAccess
                    }
                }
            }

            type Ann = A;
            type Pred = P;
            type Rebuilt<
                E2: Element<Key = <$Elem as Element>::Key>,
                Ao: AnnotationState,
                Po: PredictionState,
            > = Group<E2, Ao, Po>;

            fn annotation_config(&self) -> &A::Config {
                &self.annotation_config
            }
            fn prediction_config(&self) -> &P::Config {
                &self.prediction_config
            }

            fn assemble<E2, Ao, Po>(
                &self,
                rebuilt_items: BTreeMap<<$Elem as Element>::Key, E2>,
                metadata: CollectionView,
                annotation_config: Ao::Config,
                prediction_config: Po::Config,
            ) -> Group<E2, Ao, Po>
            where
                E2: Element<Key = <$Elem as Element>::Key>,
                Ao: AnnotationState,
                Po: PredictionState,
            {
                Group::from_parts(
                    rebuilt_items,
                    metadata,
                    annotation_config,
                    prediction_config,
                    self.actor_dtype.clone(),
                )
            }
        }
    };
}

impl_container_for_group!(Individual<A, P>);
impl_container_for_group!(Dyad<A, P>);

impl<E: Element, A: AnnotationState, P: PredictionState> ElementIterable<E> for Group<E, A, P> {
    fn elements(&self) -> Vec<&E> {
        self.iter().map(|(_, e)| e).collect()
    }

    fn keyed_elements(&self) -> Vec<crate::element::KeyedElement<'_, E>> {
        self.iter().map(|(key, elem)| (None, key, elem)).collect()
    }
}

pub(crate) mod annotation;
pub(crate) mod constructors;
pub(crate) mod from_view;
pub(crate) mod prediction;
pub(crate) mod selection;

#[cfg(test)]
mod tests;

pub(crate) use self::selection::{check_mode, with_selection_core};

pub(crate) use self::prediction::{
    annotations_with_predicted_category_container, confusion_intervals_container,
    confusion_timestamps_container, f1_score_intervals_container, f1_score_timestamps_container,
    impl_scoring_methods, predictions_with_true_category_container,
};
