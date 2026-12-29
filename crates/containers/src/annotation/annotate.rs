use std::collections::BTreeMap;
use std::sync::Arc;

use columnar_store::{
    CategoricalDtype, CollectionView, ColumnBuffer, ColumnKey, DType, DiscreteDType,
    DiscreteScalar, TypedKey,
};
use tabular_intervals::{Bounds, Integer, IntervalTable};

use crate::annotation::labels::{Gaps, LabelEncoding};
use crate::annotation::traits::HasAnnotations;
use crate::category_config::CategoryConfig;
use crate::element::{Container, Element, HasMetadata, HasMetadataExt};
use crate::error::{Error, Result, needed_column};
use crate::observations::{IdentityColumns, Observations, add_identity_columns, densify_error};
use crate::prediction::metadata_with_codes;
use crate::sample_timestamps::SampleTimestamps;

use super::state::Annotated;

/// Check that the "category" column has the categories of the config in the same
/// order.
pub(crate) fn validate_category_dtype(
    table: &IntervalTable<Integer>,
    category_config: &CategoryConfig,
) -> Result<()> {
    let column = ColumnKey::new("category");
    match table.dtype_for(&column).map_err(needed_column)? {
        DType::Categorical(dtype) if dtype == category_config.dtype() => Ok(()),
        DType::Categorical(dtype) => Err(Error::CategoriesMismatch {
            column,
            owner: "category_config in the same order",
            expected: category_config.categories().to_vec(),
            got: dtype.categories().to_vec(),
        }),
        other => Err(Error::ColumnTypeMismatch {
            column: column.to_string(),
            expected: "categorical",
            got: other.name(),
        }),
    }
}

/// Fail for a table with columns besides its bounds, "category" and the
/// `identity` columns of the container or element. The labels cannot carry them.
pub(crate) fn validate_no_unused_columns(
    table: &IntervalTable<Integer>,
    identity: &[ColumnKey],
) -> Result<()> {
    let mut used = vec![ColumnKey::new("category")];
    used.extend_from_slice(identity);
    // The bounds come first.
    let others = table.columns().into_iter().skip(2);
    let unused: Vec<ColumnKey> = others.filter(|key| !used.contains(key)).cloned().collect();
    if unused.is_empty() {
        Ok(())
    } else {
        Err(Error::UnusedColumns { unused, used })
    }
}

/// Check that the table has the identity columns with the element types of the ids.
pub(crate) fn validate_partition_key_types(
    stored_dtypes: &[DiscreteDType],
    raw_observations: &IntervalTable<Integer>,
    partition_keys: &[ColumnKey],
) -> Result<()> {
    for (i, pk) in partition_keys.iter().enumerate() {
        let col_dtype = raw_observations.dtype_for(pk).map_err(needed_column)?;

        let mismatch = |expected| Error::ColumnTypeMismatch {
            column: pk.to_string(),
            expected,
            got: col_dtype.name(),
        };
        match (&stored_dtypes[i], col_dtype) {
            (DiscreteDType::I64, DType::I64) => {}
            (DiscreteDType::I64, _) => return Err(mismatch(DType::I64.name())),
            (DiscreteDType::Categorical(ids), DType::Categorical(labels)) if ids != labels => {
                return Err(Error::CategoriesMismatch {
                    column: pk.clone(),
                    owner: "the ids",
                    expected: ids.categories().to_vec(),
                    got: labels.categories().to_vec(),
                });
            }
            (DiscreteDType::Categorical(_), DType::Categorical(_)) => {}
            (DiscreteDType::Categorical(_), _) => return Err(mismatch("categorical")),
        }
    }
    Ok(())
}

/// Write the code of each interval to `buf`, once per timestamp. `table` has no
/// gaps.
pub(crate) fn dense_codes_into(
    table: &IntervalTable<Integer>,
    buf: &mut ColumnBuffer<u8>,
) -> Result<()> {
    let cat_key = TypedKey::<CategoricalDtype>::new("category");
    let cat_col = table
        .column(&cat_key)
        .expect("invariant: expected dense table with category column");
    let starts = table.start();
    let stops = table.stop();
    for i in 0..table.len() {
        let code = cat_col
            .code(i)
            .expect("densified categorical column has valid codes");
        let duration = (stops[i] - starts[i] + 1) as usize;
        buf.fill_repeating(&[code], duration)?;
    }
    Ok(())
}

pub(crate) fn container_to_annotations<C>(container: &C) -> Result<Observations>
where
    C: Container + HasAnnotations,
{
    let timestamps = SampleTimestamps::of(container);
    crate::observations::build_annotation_table(
        &container.y().describe(Some(timestamps.offsets())),
        Arc::clone(container.category_config().dtype()),
        &timestamps,
        &IdentityColumns::of(container),
    )
}

/// Write an interval table onto every sample of `container` as the categorical
/// metadata column `column`, and return the extended metadata.
///
/// The table is densified per element, with the gap code of `encoding` between
/// the intervals. An element without samples has no timestamps to densify onto,
/// and intervals that name it are dropped.
pub(crate) fn metadata_with_dense_categories<C>(
    container: &C,
    intervals: &IntervalTable<Integer>,
    encoding: &LabelEncoding,
    column: &str,
) -> Result<CollectionView>
where
    C: Container + HasMetadataExt,
{
    let id = IdentityColumns::of(container);
    let elements = container.elements();
    let sampled: Vec<usize> = (0..elements.len())
        .filter(|&i| elements[i].num_samples() > 0)
        .collect();

    let trajectories = sampled.iter().map(|&i| elements[i].trajectory());
    let bounds = IntervalTable::<Integer>::new(
        trajectories.clone().map(|t| t.start_timestamp()).collect(),
        trajectories.map(|t| t.end_timestamp()).collect(),
    )?;
    let bounds = add_identity_columns(bounds, &sampled, &id)?;

    let dense = encoding
        .encode(intervals)?
        .densify(
            &id.col_names,
            Some(Bounds::PerGroup(bounds)),
            &encoding.defaults(),
        )
        .map_err(|error| densify_error(error, "an element"))?;
    let partitions: BTreeMap<Vec<DiscreteScalar>, CollectionView> = dense
        .view()
        .partition_by_sorted(&id.col_names)?
        .into_iter()
        .collect();

    let mut codes = container.buffer::<u8>(&[])?;
    for i in sampled {
        let partition = partitions
            .get(&id.lookups[i])
            .expect("densify with PerGroup bounds covers every bounded element");
        let remaining = codes.remaining();
        dense_codes_into(&IntervalTable::from_view(partition.clone())?, &mut codes)?;
        debug_assert_eq!(
            remaining - codes.remaining(),
            elements[i].num_samples(),
            "densify with PerGroup bounds covers each timestamp of an element once"
        );
    }

    metadata_with_codes(container, column, codes, encoding.dtype())
}

/// Implement `with_annotations` for the elements or containers of type `$from`
/// through their `with_annotations_and_gaps`.
macro_rules! impl_with_annotations {
    ($from:ty => $annotated:ty) => {
        impl<A: AnnotationState, P: PredictionState> $from {
            /// Annotate (or re-annotate) with categorical observations.
            /// Timestamps between the intervals are background.
            pub fn with_annotations(
                &self,
                raw_observations: &IntervalTable<Integer>,
                category_config: Arc<CategoryConfig>,
            ) -> crate::error::Result<$annotated> {
                self.with_annotations_and_gaps(raw_observations, category_config, Gaps::Background)
            }
        }
    };
}
pub(crate) use impl_with_annotations;

/// Annotate a container with categorical observations. `gaps` says what the
/// timestamps between them are.
pub(crate) fn annotate_container<C, E2>(
    container: &C,
    raw_observations: &IntervalTable<Integer>,
    category_config: Arc<CategoryConfig>,
    gaps: Gaps,
    mut build_annotated: impl FnMut(&C::Elem, CollectionView) -> E2,
) -> Result<C::Rebuilt<E2, Annotated, C::Pred>>
where
    C: Container + HasMetadataExt,
    C::Elem: Element,
    E2: Element<Key = <C::Elem as Element>::Key> + HasAnnotations,
{
    let identity_keys = container.identity_keys();
    let identity_dtypes = container.identity_dtypes();

    validate_category_dtype(raw_observations, &category_config)?;
    validate_partition_key_types(&identity_dtypes, raw_observations, &identity_keys)?;
    validate_no_unused_columns(raw_observations, &identity_keys)?;

    let encoding = LabelEncoding::new(&category_config, gaps)?;
    let metadata = metadata_with_dense_categories(container, raw_observations, &encoding, "y")?;

    container.rebuild(
        metadata,
        category_config,
        container.prediction_config().clone(),
        &mut build_annotated,
    )
}
