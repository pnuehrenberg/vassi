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

impl_cache_traits_container!(Dataset {
    groups,
    metadata,
    annotation_config,
    prediction_config,
    group_dtype
});

/// Groups by id.
pub struct Dataset<E: Element, A: AnnotationState = Raw, P: PredictionState = Unpredicted> {
    pub(crate) groups: BTreeMap<crate::Id, crate::group::Group<E, A, P>>,
    pub(crate) metadata: CollectionView,
    pub(crate) annotation_config: A::Config,
    pub(crate) prediction_config: P::Config,
    pub(crate) group_dtype: DiscreteDType,
    pub(crate) annotation_cache: A::Cache,
    pub(crate) prediction_cache: P::Cache,
    pub(crate) annotation_assignment_cache: A::Cache,
    pub(crate) prediction_assignment_cache: P::Cache,
    pub(crate) confusion_cache: A::ConfusionCache,
}

macro_rules! impl_container_for_dataset {
    ($Elem:ty) => {
        impl<A: AnnotationState, P: PredictionState> Container for Dataset<$Elem, A, P> {
            type Elem = $Elem;
            type Item = crate::group::Group<$Elem, A, P>;
            type ItemKey = crate::Id;

            fn items(&self) -> &BTreeMap<crate::Id, crate::group::Group<$Elem, A, P>> {
                &self.groups
            }
            fn item_partition_keys(&self) -> Vec<columnar_store::ColumnKey> {
                vec![columnar_store::ColumnKey::new("group")]
            }
            fn item_key_to_lookup(key: &crate::Id) -> Vec<columnar_store::DiscreteScalar> {
                vec![key.clone()]
            }
            fn identity_keys(&self) -> Vec<columnar_store::ColumnKey> {
                let mut keys = vec![columnar_store::ColumnKey::new("group")];
                keys.extend(
                    <$Elem>::identity_column_names()
                        .iter()
                        .map(|s| columnar_store::ColumnKey::new(*s)),
                );
                keys
            }
            fn element_lookups(&self) -> Vec<Vec<columnar_store::DiscreteScalar>> {
                self.iter()
                    .flat_map(|(gid, group)| {
                        group.iter().map(move |(k, _)| {
                            let mut lookup = vec![gid.clone()];
                            lookup.extend(<$Elem>::key_to_lookup(k));
                            lookup
                        })
                    })
                    .collect()
            }
            fn identity_dtypes(&self) -> Vec<DiscreteDType> {
                let mut dtypes = vec![self.group_dtype.clone()];
                dtypes.extend(std::iter::repeat_n(
                    self.actor_dtype().clone(),
                    <$Elem>::identity_column_names().len(),
                ));
                dtypes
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
            > = Dataset<E2, Ao, Po>;

            fn annotation_config(&self) -> &A::Config {
                &self.annotation_config
            }
            fn prediction_config(&self) -> &P::Config {
                &self.prediction_config
            }

            fn assemble<E2, Ao, Po>(
                &self,
                rebuilt_items: BTreeMap<crate::Id, crate::group::Group<E2, Ao, Po>>,
                metadata: CollectionView,
                annotation_config: Ao::Config,
                prediction_config: Po::Config,
            ) -> Dataset<E2, Ao, Po>
            where
                E2: Element<Key = <$Elem as Element>::Key>,
                Ao: AnnotationState,
                Po: PredictionState,
            {
                Dataset {
                    groups: rebuilt_items,
                    metadata,
                    annotation_config,
                    prediction_config,
                    group_dtype: self.group_dtype.clone(),
                    annotation_cache: Default::default(),
                    prediction_cache: Default::default(),
                    annotation_assignment_cache: Default::default(),
                    prediction_assignment_cache: Default::default(),
                    confusion_cache: Default::default(),
                }
            }
        }
    };
}

impl_container_for_dataset!(Individual<A, P>);
impl_container_for_dataset!(Dyad<A, P>);

impl<E: Element, A: AnnotationState, P: PredictionState> ElementIterable<E> for Dataset<E, A, P> {
    fn elements(&self) -> Vec<&E> {
        self.iter()
            .flat_map(|(_, group)| group.iter().map(|(_, e)| e))
            .collect()
    }

    fn keyed_elements(&self) -> Vec<crate::element::KeyedElement<'_, E>> {
        self.iter()
            .flat_map(|(gid, group)| group.iter().map(move |(key, elem)| (Some(gid), key, elem)))
            .collect()
    }
}

pub(crate) mod annotation;
pub(crate) mod constructors;
mod fit;
mod from_view;
pub(crate) mod k_fold_predict;
pub(crate) mod prediction;
pub(crate) mod selection;

#[cfg(test)]
mod tests;
