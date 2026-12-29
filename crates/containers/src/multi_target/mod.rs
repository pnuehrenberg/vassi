use std::borrow::Cow;
use std::collections::BTreeMap;
use std::sync::Arc;

use columnar_store::ColumnBuffer;
use ndarray::{ArcArray2, Array2};
use tabular_intervals::{Integer, IntervalTable};

use crate::Id;
use crate::annotation::{Annotated, AnnotationState, Gaps, HasAnnotations, code_or_nan};
use crate::category_config::CategoryConfig;
use crate::dataset::Dataset;
use crate::element::{Container, Dyad, Element, HasMetadata, HasMetadataExt, Individual};
use crate::error::{Error, Result};
use crate::observations::empty_annotation_table;
use crate::prediction::{Predicted, Unpredicted};
use crate::sample_description::Describable;
use crate::split::{SelectionMode, SelectionSet};

pub(crate) mod fit;
pub(crate) mod k_fold_predict;
pub(crate) mod label_weights;
pub(crate) mod prediction;
pub(crate) mod sampling;
mod selection;

use prediction::PredictedTargetDataset;

/// One value per target, in the order of the targets.
pub type ByTarget<T> = Vec<(String, T)>;

/// An annotated dataset that can be one target of a [`MultiTarget`].
#[allow(private_bounds)]
pub trait TargetDataset:
    Container<ItemKey = Id, Item: HasMetadataExt>
    + HasMetadataExt
    + HasAnnotations
    + Describable
    + Sized
{
    /// This dataset with predictions.
    type Predicted: PredictedTargetDataset;

    fn with_selection(&self, actors: &SelectionSet, mode: SelectionMode) -> Result<Self>;
    fn with_predictions(
        &self,
        y_proba: ArcArray2<f64>,
        category_config: Arc<CategoryConfig>,
    ) -> Result<Self::Predicted>;
    /// `proba` has one row per sample and one column per category.
    fn with_proba_buffer(
        &self,
        proba: ColumnBuffer<f64>,
        category_config: Arc<CategoryConfig>,
    ) -> Result<Self::Predicted>;
}

macro_rules! impl_target_dataset {
    ($elem:ident, $pred_state:ident) => {
        impl TargetDataset for Dataset<$elem<Annotated, $pred_state>, Annotated, $pred_state> {
            type Predicted = Dataset<$elem<Annotated, Predicted>, Annotated, Predicted>;

            fn with_selection(&self, actors: &SelectionSet, mode: SelectionMode) -> Result<Self> {
                self.with_selection(actors, mode)
            }

            fn with_predictions(
                &self,
                y_proba: ArcArray2<f64>,
                category_config: Arc<CategoryConfig>,
            ) -> Result<Self::Predicted> {
                self.with_predictions(y_proba, category_config)
            }

            fn with_proba_buffer(
                &self,
                proba: ColumnBuffer<f64>,
                category_config: Arc<CategoryConfig>,
            ) -> Result<Self::Predicted> {
                self.with_predictions_from_buffer(proba, category_config)
            }
        }
    };
}
impl_target_dataset!(Individual, Unpredicted);
impl_target_dataset!(Individual, Predicted);
impl_target_dataset!(Dyad, Unpredicted);
impl_target_dataset!(Dyad, Predicted);

macro_rules! impl_with_target_annotations {
    ($elem:ident) => {
        impl<A: AnnotationState> Dataset<$elem<A, Unpredicted>, A, Unpredicted> {
            /// Annotate this dataset for several targets, each with a table and
            /// a configuration of its own. `gaps` holds for all of them.
            ///
            /// The targets have the order of `category_configs`. Intervals of
            /// actors outside this dataset are dropped. With unlabeled gaps, a
            /// target without a table is unlabeled everywhere.
            pub fn with_target_annotations(
                &self,
                observations: BTreeMap<String, IntervalTable<Integer>>,
                category_configs: ByTarget<Arc<CategoryConfig>>,
                gaps: Gaps,
            ) -> Result<MultiTarget<Dataset<$elem<Annotated, Unpredicted>, Annotated, Unpredicted>>>
            {
                let annotate =
                    |table: &_, config| self.with_annotations_and_gaps(table, config, gaps);
                MultiTarget::annotate(self, &observations, &category_configs, gaps, annotate)
            }
        }
    };
}
impl_with_target_annotations!(Individual);
impl_with_target_annotations!(Dyad);

/// The category codes of several targets, one row per sample and one column
/// per target.
#[derive(Clone, Debug, PartialEq)]
pub enum TargetCodes {
    /// Every target gives every sample a category.
    Dense(Array2<u8>),
    /// Some target can hold unlabeled samples, which are NaN.
    Sparse(Array2<f32>),
}

impl TargetCodes {
    /// The codes as floats, NaN for unlabeled samples.
    pub(crate) fn into_labels(self) -> Array2<f32> {
        match self {
            Self::Dense(codes) => codes.mapv(f32::from),
            Self::Sparse(labels) => labels,
        }
    }
}

/// The same elements annotated for several targets, with one dataset per
/// target.
///
/// The datasets have the same elements in the same order. The index of a sample
/// is valid in all of them. Clones share the datasets.
#[derive(Clone, Debug)]
pub struct MultiTarget<D> {
    targets: ByTarget<Arc<D>>,
}

impl<D: TargetDataset> MultiTarget<D> {
    /// Fails without targets, for a repeated name, and for datasets with
    /// different elements.
    pub fn new(targets: ByTarget<Arc<D>>) -> Result<Self> {
        check_names(&names_of(&targets))?;
        check_elements(&targets, &targets[0].1)?;
        Ok(Self { targets })
    }

    /// Annotate `dataset` once per target with `annotate`. A target can only lack a
    /// table if the time without intervals is unlabeled.
    pub(crate) fn annotate(
        dataset: &impl Container,
        observations: &BTreeMap<String, IntervalTable<Integer>>,
        category_configs: &ByTarget<Arc<CategoryConfig>>,
        gaps: Gaps,
        annotate: impl Fn(&IntervalTable<Integer>, Arc<CategoryConfig>) -> Result<D>,
    ) -> Result<Self> {
        let names = names_of(category_configs);
        check_names(&names)?;
        let named = match gaps {
            Gaps::Background => Named::All,
            Gaps::Unlabeled => Named::AnyOf,
        };
        check_targets("observations", &names, observations.keys(), named)?;
        let configs = category_configs.iter().map(|(name, c)| (name.as_str(), c));
        Self::new(try_map(configs, |name, config| {
            let table = match observations.get(name) {
                Some(table) => Cow::Borrowed(table),
                None => Cow::Owned(empty_annotation_table(dataset, config.dtype().clone())?),
            };
            annotate(&table, Arc::clone(config)).map(Arc::new)
        })?)
    }

    /// The names of the targets, in order.
    pub fn names(&self) -> Vec<&str> {
        names_of(&self.targets)
    }

    /// The dataset of one target. Its caches are shared with this one.
    pub fn target(&self, name: &str) -> Result<&Arc<D>> {
        self.iter()
            .find(|&(target, _)| target == name)
            .map(|(_, dataset)| dataset)
            .ok_or_else(|| Error::UnknownTarget {
                name: name.to_string(),
                targets: owned(&self.names()),
            })
    }

    /// Each target's name and dataset, in order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &Arc<D>)> {
        self.targets
            .iter()
            .map(|(name, dataset)| (name.as_str(), dataset))
    }

    /// The dataset of the first target. Its elements are those of every target.
    pub fn first(&self) -> &Arc<D> {
        &self.targets[0].1
    }

    /// The configuration of each target.
    pub fn category_configs(&self) -> ByTarget<Arc<CategoryConfig>> {
        self.iter()
            .map(|(name, dataset)| (name.to_string(), Arc::clone(dataset.category_config())))
            .collect()
    }

    /// The category codes of every target.
    pub fn y(&self) -> Result<TargetCodes> {
        self.codes(None)
    }

    /// The category codes of every target at `rows`, `None` for every sample.
    fn codes(&self, rows: Option<&[usize]>) -> Result<TargetCodes> {
        if self.iter().all(|(_, dataset)| !dataset.y().is_sparse()) {
            return Ok(TargetCodes::Dense(self.columns(rows, |code, _| code)?));
        }
        Ok(TargetCodes::Sparse(self.columns(rows, code_or_nan)?))
    }

    /// Whether each sample has a label, for every target.
    pub fn labeled(&self) -> Result<Array2<bool>> {
        self.columns(None, |code, unlabeled| Some(code) != unlabeled)
    }

    /// One row per entry of `rows`, or per sample, and one column per target,
    /// with the `value` of each code and of the code that marks unlabeled
    /// samples of its target.
    fn columns<T: Clone + Default>(
        &self,
        rows: Option<&[usize]>,
        value: impl Fn(u8, Option<u8>) -> T,
    ) -> Result<Array2<T>> {
        let n_rows = rows.map_or(self.first().num_samples(), <[usize]>::len);
        let mut columns = Array2::default((n_rows, self.targets.len()));
        for (mut column, (_, dataset)) in columns.columns_mut().into_iter().zip(self.iter()) {
            let labels = dataset.y();
            let (codes, unlabeled) = match rows {
                Some(rows) => labels.codes_at(rows),
                None => labels.codes_to_vec()?,
            };
            for (cell, code) in column.iter_mut().zip(codes) {
                *cell = value(code, unlabeled);
            }
        }
        Ok(columns)
    }

    /// Keep or drop actors in every target. Labels and predictions stay.
    pub fn with_selection(&self, actors: &SelectionSet, mode: SelectionMode) -> Result<Self> {
        let targets = self
            .iter()
            .map(|(name, dataset)| {
                let selected = dataset.with_selection(actors, mode)?;
                Ok((name.to_string(), Arc::new(selected)))
            })
            .collect::<Result<_>>()?;
        Self::new(targets)
    }
}

fn names_of<T>(values: &ByTarget<T>) -> Vec<&str> {
    values.iter().map(|(name, _)| name.as_str()).collect()
}

fn owned(names: &[&str]) -> Vec<String> {
    names.iter().map(|name| name.to_string()).collect()
}

/// Fail without names and for a repeated one.
fn check_names(names: &[&str]) -> Result<()> {
    if names.is_empty() {
        return Err(Error::NoTargets);
    }
    match (1..names.len()).find(|&i| names[..i].contains(&names[i])) {
        Some(repeated) => Err(Error::DuplicateTarget {
            target: names[repeated].to_string(),
        }),
        None => Ok(()),
    }
}

/// Fail if a dataset has other elements than `expected`.
fn check_elements<D: Container>(targets: &ByTarget<Arc<D>>, expected: &D) -> Result<()> {
    match targets.iter().find(|(_, d)| !same_elements(&**d, expected)) {
        Some((name, _)) => Err(Error::TargetElementsDiffer {
            target: name.clone(),
        }),
        None => Ok(()),
    }
}

/// Whether two datasets have the same elements in the same order, each with the
/// same timestamps.
fn same_elements<D: Container>(a: &D, b: &D) -> bool {
    let elements = |dataset| {
        D::keyed_elements(dataset)
            .into_iter()
            .map(|(group, key, element)| {
                let n = element.num_samples();
                let start = (n > 0).then(|| element.trajectory().start_timestamp());
                (group, key, n, start)
            })
    };
    a.identity_dtypes() == b.identity_dtypes() && elements(a).eq(elements(b))
}

/// Which targets the names in an argument have to include.
#[derive(Clone, Copy)]
pub(crate) enum Named {
    All,
    AnyOf,
}

/// Fail if `given` has a name that is not in `names`, or leaves out one that it
/// has to include. `argument` says in the error where `given` comes from.
pub(crate) fn check_targets<'a>(
    argument: &'static str,
    names: &[&str],
    given: impl IntoIterator<Item = &'a String>,
    named: Named,
) -> Result<()> {
    let given: Vec<&str> = given.into_iter().map(String::as_str).collect();
    let without = |names: &[&'_ str], other: &[&str]| -> Vec<String> {
        let left = names.iter().filter(|name| !other.contains(name));
        left.map(|name| name.to_string()).collect()
    };
    let missing = match named {
        Named::All => without(names, &given),
        Named::AnyOf => Vec::new(),
    };
    let unknown = without(&given, names);
    if missing.is_empty() && unknown.is_empty() {
        return Ok(());
    }
    Err(Error::TargetMismatch {
        argument,
        missing,
        unknown,
        targets: owned(names),
    })
}

/// The result of `function` for the name and value of each target. An error
/// names its target.
fn try_map<'a, V, T>(
    values: impl Iterator<Item = (&'a str, V)>,
    mut function: impl FnMut(&str, V) -> Result<T>,
) -> Result<ByTarget<T>> {
    values
        .map(|(name, value)| {
            let result = function(name, value).map_err(|e| e.in_target(name))?;
            Ok((name.to_string(), result))
        })
        .collect()
}
