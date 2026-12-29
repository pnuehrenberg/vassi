use columnar_store::{
    CategoricalDtype, CollectionView, Column, ColumnBuffer, ColumnKey, ColumnSlice, ColumnWriter,
    DiscreteDType, DiscreteScalar, F64, TypedKey,
};
use ndarray::IxDyn;
use std::collections::BTreeMap;
use std::sync::Arc;
use tabular_intervals::{Integer, IntervalTable};

use crate::annotation::CacheAccess;
use crate::element::Container;
use crate::error::{Error, Result, needed_column};
use crate::sample_description::SampleDescription;
use crate::sample_timestamps::SampleTimestamps;

/// An interval table that has the columns which its use needs.
#[derive(Clone, Debug)]
pub struct Observations {
    intervals: IntervalTable<Integer>,
}

impl Observations {
    pub fn new(table: IntervalTable<Integer>, required_columns: &[&str]) -> Result<Self> {
        for &col_name in required_columns {
            table
                .dtype_for(&ColumnKey::new(col_name))
                .map_err(needed_column)?;
        }
        Ok(Self { intervals: table })
    }

    pub(crate) fn from_table_unchecked(table: IntervalTable<Integer>) -> Self {
        Self { intervals: table }
    }

    pub fn table(&self) -> &IntervalTable<Integer> {
        &self.intervals
    }

    pub fn len(&self) -> usize {
        self.intervals.len()
    }

    pub fn is_empty(&self) -> bool {
        self.intervals.is_empty()
    }

    pub fn into_table(self) -> IntervalTable<Integer> {
        self.intervals
    }

    pub fn category_codes(&self) -> Vec<u8> {
        self.codes("category")
            .expect("Observations guaranteed to have category column")
    }

    /// The codes of a categorical column.
    pub(crate) fn codes(&self, column: &str) -> Result<Vec<u8>> {
        let key = TypedKey::<CategoricalDtype>::new(column);
        let col = self.intervals.column(&key)?;
        Ok((0..col.len())
            .map(|i| col.code(i).expect("index below the column length"))
            .collect())
    }

    /// Build observations from the intervals of `description` that have a
    /// category.
    fn from_description(
        description: &SampleDescription,
        dtype: Arc<CategoricalDtype>,
        timestamp_at: impl Fn(usize) -> i64,
    ) -> Result<Self> {
        let (starts, stops, codes) = description.labeled_interval_bounds(timestamp_at);
        let table = category_intervals(starts, stops, codes, dtype)?;
        Self::new(table, &["category"])
    }

    /// Number of timestamps in all intervals together.
    pub fn total_duration(&self) -> usize {
        if self.is_empty() {
            return 0;
        }
        let starts = self.intervals.start();
        let stops = self.intervals.stop();
        starts
            .iter()
            .zip(stops.iter())
            .map(|(s, e)| (e - s + 1) as usize)
            .sum()
    }
}

/// A table with a row and a category code for each interval.
fn category_intervals(
    starts: Vec<i64>,
    stops: Vec<i64>,
    codes: Vec<u8>,
    dtype: Arc<CategoricalDtype>,
) -> Result<IntervalTable<Integer>> {
    let n = codes.len();
    let category = ColumnBuffer::from_vec(codes).into_categorical_column(IxDyn(&[n]), dtype)?;
    Ok(IntervalTable::<Integer>::new(starts, stops)?.with_column("category", category)?)
}

/// An annotation table for `container` without an interval.
pub(crate) fn empty_annotation_table<C: Container>(
    container: &C,
    cat_dtype: Arc<CategoricalDtype>,
) -> Result<IntervalTable<Integer>> {
    let table = category_intervals(Vec::new(), Vec::new(), Vec::new(), cat_dtype)?;
    add_identity_columns(table, &[], &IdentityColumns::of(container))
}

/// Build an annotation interval table from the intervals of `description` that
/// have a category, adding identity columns (actor, recipient, group) computed
/// from element keys.
///
/// `description` breaks at every element of `timestamps`.
pub(crate) fn build_annotation_table(
    description: &SampleDescription,
    cat_dtype: Arc<CategoricalDtype>,
    timestamps: &SampleTimestamps<'_>,
    id: &IdentityColumns,
) -> crate::error::Result<Observations> {
    let observations =
        Observations::from_description(description, cat_dtype, |i| timestamps.timestamp_at(i))?;
    let elements: Vec<usize> = description
        .labeled_intervals()
        .map(|(_, interval)| timestamps.element_at(interval.global_start))
        .collect();
    let table = add_identity_columns(observations.into_table(), &elements, id)?;
    Ok(Observations::from_table_unchecked(table))
}

/// The intervals of equal values in a categorical column of the trajectories.
///
/// Intervals of the `exclude` categories have no row, and the element type of
/// the "category" column leaves these categories out. Fails if that leaves no
/// category.
#[cfg(any(feature = "python", test))]
pub fn extract_observations<C>(
    container: &C,
    column: &str,
    exclude: &[String],
) -> Result<Observations>
where
    C: Container,
{
    use crate::element::Element;

    let views: Vec<&CollectionView> = container
        .elements()
        .into_iter()
        .map(|elem| elem.trajectory().as_collection())
        .collect();
    let store = CollectionView::concatenate(&views)?;

    let col_key = ColumnKey::new(column);
    let cat_dtype = match store.column(&col_key)? {
        Column::Categorical { dtype, .. } => Arc::clone(dtype),
        other => {
            return Err(Error::ColumnTypeMismatch {
                column: column.to_string(),
                expected: "categorical",
                got: other.dtype().name(),
            });
        }
    };

    let view = CollectionView::new(store);
    let key = TypedKey::<CategoricalDtype>::new(column);
    let col = view.column(&key)?;

    let timestamps = SampleTimestamps::of(container);
    let description = SampleDescription::from_categorical_column(&col, Some(timestamps.offsets()));
    let (description, cat_dtype) = if exclude.is_empty() {
        (description, cat_dtype)
    } else {
        let (remaining, codes) = without_categories(&cat_dtype, column, exclude)?;
        let description = description.with_codes(|code| codes[code as usize]);
        (description, Arc::new(remaining))
    };
    build_annotation_table(
        &description,
        cat_dtype,
        &timestamps,
        &IdentityColumns::of(container),
    )
}

/// The element type of `column` without the `exclude` categories, and the code
/// in it for each code of `dtype`.
#[cfg(any(feature = "python", test))]
fn without_categories(
    dtype: &CategoricalDtype,
    column: &str,
    exclude: &[String],
) -> Result<(CategoricalDtype, Vec<Option<u8>>)> {
    for name in exclude {
        crate::category_config::encode_category(dtype, "exclude", name)?;
    }
    let mut remaining = Vec::new();
    let mut codes = Vec::with_capacity(dtype.len());
    for name in dtype.categories() {
        if exclude.contains(name) {
            codes.push(None);
        } else {
            codes.push(Some(remaining.len() as u8));
            remaining.push(name.clone());
        }
    }
    if remaining.is_empty() {
        return Err(Error::NoCategoryLeft {
            column: column.to_string(),
        });
    }
    Ok((CategoricalDtype::new(remaining)?, codes))
}

/// The identity columns of a container: keys, dtypes and the values for each
/// element.
pub(crate) struct IdentityColumns {
    pub lookups: Vec<Vec<DiscreteScalar>>,
    pub col_names: Vec<ColumnKey>,
    pub col_dtypes: Vec<DiscreteDType>,
}

impl IdentityColumns {
    pub(crate) fn of<C: Container>(container: &C) -> Self {
        Self {
            lookups: container.element_lookups(),
            col_names: container.identity_keys(),
            col_dtypes: container.identity_dtypes(),
        }
    }
}

/// The `error` of densifying intervals, with the element whose intervals overlap. This
/// is `element` for a table without identity columns.
pub(crate) fn densify_error(error: tabular_intervals::Error, element: &str) -> Error {
    match error {
        tabular_intervals::Error::OverlappingIntervals { bounds, label, .. } => {
            Error::OverlappingIntervals {
                element: label.unwrap_or_else(|| element.to_string()),
                intervals: *bounds,
            }
        }
        other => other.into(),
    }
}

/// Append identity columns to an interval table. `elements` names the element
/// that owns each row.
pub(crate) fn add_identity_columns(
    mut table: IntervalTable<Integer>,
    elements: &[usize],
    id: &IdentityColumns,
) -> crate::error::Result<IntervalTable<Integer>> {
    for (i, (col_name, dtype)) in id.col_names.iter().zip(&id.col_dtypes).enumerate() {
        let values = elements
            .iter()
            .map(|&element| id.lookups[element][i].clone())
            .collect();
        let col = Column::from_discrete_scalars(values, dtype)?;
        table = table.with_column(col_name.as_str(), col)?;
    }
    Ok(table)
}

/// The table of predicted intervals, with identity columns and the mean and
/// maximum probability of each interval.
pub(crate) fn build_prediction_table(
    y_pred: &ColumnSlice<'_, CategoricalDtype>,
    y_proba: &ColumnSlice<'_, F64>,
    pred_dtype: Arc<CategoricalDtype>,
    timestamps: &SampleTimestamps<'_>,
    id: &IdentityColumns,
) -> crate::error::Result<Observations> {
    let segments = crate::segments::segments_from_predictions(y_pred, timestamps);
    let n = segments.num_rows();

    let mut starts = Vec::with_capacity(n);
    let mut stops = Vec::with_capacity(n);
    let mut codes = Vec::with_capacity(n);
    let mut elements = Vec::with_capacity(n);
    for i in 0..n {
        let segment = &segments.row(i)[0];
        elements.push(timestamps.element_at(segment.sample_start));
        starts.push(segment.start);
        stops.push(segment.stop);
        codes.push(segment.category_code);
    }

    let table = category_intervals(starts, stops, codes, pred_dtype)?;
    let table = add_identity_columns(table, &elements, id)?;

    let (mean_probs, max_probs) =
        crate::segments::aggregate_segment_probabilities(y_proba, &segments)?;
    let mean_col = ColumnBuffer::from_vec(mean_probs).into_column(IxDyn(&[n]))?;
    let max_col = ColumnBuffer::from_vec(max_probs).into_column(IxDyn(&[n]))?;

    Ok(Observations::from_table_unchecked(
        table
            .with_column("mean_probability", mean_col)?
            .with_column("max_probability", max_col)?,
    ))
}

/// Call `item_precache` with each item and the rows that belong to it.
pub(crate) fn distribute_to_items<C>(
    container: &C,
    obs: &Observations,
    item_precache: impl Fn(&C::Item, Observations),
) where
    C: Container,
{
    let keys = container.item_partition_keys();
    if keys.is_empty() {
        return;
    }
    if let Ok(partitions) = obs.table().view().partition_by_sorted(&keys) {
        let partition_map: BTreeMap<Vec<DiscreteScalar>, CollectionView> =
            partitions.into_iter().collect();
        for (key, item) in container.items() {
            let lookup = C::item_key_to_lookup(key);
            if let Some(view) = partition_map.get(&lookup)
                && let Ok(table) = IntervalTable::<Integer>::from_view(view.clone())
            {
                let item_obs = Observations::from_table_unchecked(table);
                item_precache(item, item_obs);
            }
        }
    }
}

/// Cache `obs` in the container, and in each item the rows that belong to it.
pub(crate) fn precache_and_distribute<C, Cache>(
    container: &C,
    obs: Observations,
    self_cache: impl Fn(&C) -> &Cache,
    item_precache: impl Fn(&C::Item, Observations),
) where
    C: Container,
    Cache: CacheAccess + Default,
{
    let cache = self_cache(container);
    let _ = cache.set(obs);
    if let Some(cached) = cache.get() {
        distribute_to_items(container, cached, item_precache);
    }
}

/// The rows of each element in a table that is sorted by identity. An element
/// without rows is absent.
pub(crate) fn observation_ranges_by_identity(
    obs: &Observations,
    identity_keys: &[ColumnKey],
) -> crate::error::Result<BTreeMap<Vec<DiscreteScalar>, std::ops::Range<usize>>> {
    let partitions = obs.table().view().partition_by_sorted(identity_keys)?;
    let mut result = BTreeMap::new();
    let mut offset = 0;
    for (key, view) in partitions {
        let len = view.len();
        debug_assert!(len > 0, "a partition holds at least one interval");
        result.insert(key, offset..offset + len);
        offset += len;
    }
    debug_assert_eq!(
        offset,
        obs.len(),
        "all observation rows must be accounted for"
    );
    Ok(result)
}

/// Pass the cached rows of the elements that a selection keeps to `precache`.
pub(crate) fn precache_selection(
    source_obs: &Observations,
    identity_keys: &[ColumnKey],
    surviving_lookups: &[Vec<DiscreteScalar>],
    precache_fn: impl FnOnce(Observations),
) -> crate::error::Result<()> {
    if source_obs.is_empty() {
        precache_fn(source_obs.clone());
        return Ok(());
    }
    let range_map = observation_ranges_by_identity(source_obs, identity_keys)?;
    let selected_ranges: Vec<std::ops::Range<usize>> = surviving_lookups
        .iter()
        .filter_map(|lookup| range_map.get(lookup).cloned())
        .collect();
    let selected_table = source_obs.table().select_ranges(&selected_ranges)?;
    precache_fn(Observations::from_table_unchecked(selected_table));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use columnar_store::{CollectionView, ColumnBuffer, ColumnShape, DType, DataStore, Schema};

    fn cat_view(codes: &[u8], labels: &[&str]) -> (Arc<DataStore>, CollectionView) {
        let dtype = Arc::new(
            CategoricalDtype::new(labels.iter().map(|s| s.to_string()).collect()).unwrap(),
        );
        let n = codes.len();
        let col = ColumnBuffer::from_vec(codes.to_vec())
            .into_categorical_column(IxDyn(&[n]), Arc::clone(&dtype))
            .unwrap();
        let schema = Arc::new(
            Schema::new()
                .column("y_pred", DType::Categorical(dtype), ColumnShape::Scalar)
                .unwrap(),
        );
        let store = Arc::new(DataStore::new(schema).with_column("y_pred", col).unwrap());
        let view = CollectionView::new(Arc::clone(&store));
        (store, view)
    }

    fn observations_of(
        col: &ColumnSlice<'_, CategoricalDtype>,
        dtype: Arc<CategoricalDtype>,
        timestamp_at: impl Fn(usize) -> i64,
        boundaries: Option<&[usize]>,
    ) -> Result<(Observations, SampleDescription)> {
        let description = SampleDescription::from_categorical_column(col, boundaries);
        let observations = Observations::from_description(&description, dtype, timestamp_at)?;
        Ok((observations, description))
    }

    #[test]
    fn from_description_basic() {
        let dtype = Arc::new(CategoricalDtype::new(vec!["a".into(), "b".into()]).unwrap());
        let (_store, view) = cat_view(&[0, 0, 1, 1, 1], &["a", "b"]);
        let key = TypedKey::<CategoricalDtype>::new("y_pred");
        let col = view.column(&key).unwrap();

        let (obs, desc) = observations_of(&col, dtype, |i| i as i64, None).unwrap();

        assert_eq!(desc.num_intervals(), 2);
        assert_eq!(obs.len(), 2);
        let starts = obs.table().start();
        let stops = obs.table().stop();
        assert_eq!(starts, vec![0, 2]);
        assert_eq!(stops, vec![1, 4]);
        let codes = obs.category_codes();
        assert_eq!(codes, vec![0, 1]);
    }

    #[test]
    fn from_description_empty() {
        let dtype = Arc::new(CategoricalDtype::new(vec!["a".into()]).unwrap());
        let (_store, view) = cat_view(&[], &["a"]);
        let key = TypedKey::<CategoricalDtype>::new("y_pred");
        let col = view.column(&key).unwrap();

        let (obs, desc) = observations_of(&col, dtype, |i| i as i64, None).unwrap();

        assert_eq!(desc.num_intervals(), 0);
        assert_eq!(obs.len(), 0);
        assert!(obs.is_empty());
    }

    #[test]
    fn from_description_single_sample() {
        let dtype = Arc::new(CategoricalDtype::new(vec!["a".into(), "b".into()]).unwrap());
        let (_store, view) = cat_view(&[1], &["a", "b"]);
        let key = TypedKey::<CategoricalDtype>::new("y_pred");
        let col = view.column(&key).unwrap();

        let (obs, desc) = observations_of(&col, dtype, |i| i as i64 * 10, None).unwrap();

        assert_eq!(desc.num_intervals(), 1);
        assert_eq!(obs.len(), 1);
        assert_eq!(obs.table().start(), vec![0]);
        assert_eq!(obs.table().stop(), vec![0]);
        assert_eq!(obs.category_codes(), vec![1]);
    }

    #[test]
    fn from_description_with_boundaries() {
        let dtype = Arc::new(CategoricalDtype::new(vec!["a".into()]).unwrap());
        let (_store, view) = cat_view(&[0, 0, 0, 0], &["a"]);
        let key = TypedKey::<CategoricalDtype>::new("y_pred");
        let col = view.column(&key).unwrap();

        let (obs, desc) = observations_of(&col, dtype, |i| i as i64, Some(&[2])).unwrap();

        assert_eq!(desc.num_intervals(), 2);
        assert_eq!(obs.len(), 2);
        assert_eq!(obs.table().start(), vec![0, 2]);
        assert_eq!(obs.table().stop(), vec![1, 3]);
    }

    #[test]
    fn total_duration_basic() {
        let dtype = Arc::new(CategoricalDtype::new(vec!["a".into(), "b".into()]).unwrap());
        let (_store, view) = cat_view(&[0, 0, 1, 1, 1], &["a", "b"]);
        let key = TypedKey::<CategoricalDtype>::new("y_pred");
        let col = view.column(&key).unwrap();

        let (obs, _) = observations_of(&col, dtype, |i| i as i64, None).unwrap();

        assert_eq!(obs.total_duration(), 5);
    }

    #[test]
    fn extract_observations_group_individual() {
        use crate::element::Individual;
        use crate::group::Group;
        use columnar_store::{ColumnShape, ColumnWriter, DType};
        use ndarray::IxDyn;
        use std::collections::BTreeMap;
        use trajectory::{Schema as TrajectorySchema, TimestampedView, Timestep};

        fn make_traj_with_cat(
            timestamps: &[f64],
            codes: &[u8],
            labels: &[&str],
        ) -> trajectory::TrajectoryView<trajectory::Quantized> {
            let n = timestamps.len();
            let cat_dtype = Arc::new(
                CategoricalDtype::new(labels.iter().map(|s| s.to_string()).collect()).unwrap(),
            );
            let schema = Arc::new(
                TrajectorySchema::new()
                    .column("timestamp", DType::F64, ColumnShape::Scalar)
                    .unwrap()
                    .column("x", DType::F64, ColumnShape::Scalar)
                    .unwrap()
                    .column(
                        "annotation",
                        DType::Categorical(Arc::clone(&cat_dtype)),
                        ColumnShape::Scalar,
                    )
                    .unwrap()
                    .timestamp_key("timestamp")
                    .unwrap()
                    .timestep(Timestep::Integer(1))
                    .unwrap(),
            );
            let ts_col = ColumnBuffer::from_vec(timestamps.to_vec())
                .into_column(IxDyn(&[n]))
                .unwrap();
            let x_col =
                ColumnBuffer::from_vec(timestamps.iter().map(|t| t * 10.0).collect::<Vec<f64>>())
                    .into_column(IxDyn(&[n]))
                    .unwrap();
            let cat_col = ColumnBuffer::from_vec(codes.to_vec())
                .into_categorical_column(IxDyn(&[n]), cat_dtype)
                .unwrap();
            let store = Arc::new(
                DataStore::new(schema.store_schema().clone())
                    .with_column("timestamp", ts_col)
                    .unwrap()
                    .with_column("x", x_col)
                    .unwrap()
                    .with_column("annotation", cat_col)
                    .unwrap(),
            );
            let view = CollectionView::new(store);
            let tv = TimestampedView::new(view, schema).unwrap();
            trajectory::TrajectoryView::new(tv.sort().unwrap())
                .quantize()
                .unwrap()
        }

        let labels = &["bg", "a", "b"];
        let traj1 = make_traj_with_cat(&[0.0, 1.0, 2.0, 3.0], &[0, 0, 1, 1], labels);
        let traj2 = make_traj_with_cat(&[10.0, 11.0, 12.0], &[2, 2, 1], labels);

        let ind1 = Individual::new(traj1);
        let ind2 = Individual::new(traj2);

        let mut elements = BTreeMap::new();
        elements.insert(crate::Id::I64(1), ind1);
        elements.insert(crate::Id::I64(2), ind2);

        let group = Group::from_elements(elements, columnar_store::DiscreteDType::I64).unwrap();

        let obs = extract_observations(&group, "annotation", &[]).unwrap();
        assert_eq!(obs.len(), 4);
        assert_eq!(obs.table().start(), vec![0, 2, 10, 12]);
        assert_eq!(obs.table().stop(), vec![1, 3, 11, 12]);
        assert_eq!(obs.category_codes(), vec![0, 1, 2, 1]);

        assert!(
            obs.table()
                .view()
                .schema()
                .dtype_for(&ColumnKey::new("actor"))
                .is_ok()
        );
    }

    #[test]
    fn extract_observations_missing_column_errors() {
        use crate::element::Individual;
        use crate::group::Group;
        use std::collections::BTreeMap;

        let traj = crate::element::make_trajectory(0, 4);
        let ind = Individual::new(traj);
        let mut elements = BTreeMap::new();
        elements.insert(crate::Id::I64(1), ind);
        let group = Group::from_elements(elements, columnar_store::DiscreteDType::I64).unwrap();

        let err = extract_observations(&group, "nonexistent", &[]).unwrap_err();
        assert!(
            matches!(err, Error::Data(_)),
            "expected Data error for missing column, got: {err}"
        );
    }

    #[test]
    fn extract_observations_non_categorical_column_errors() {
        use crate::element::Individual;
        use crate::group::Group;
        use std::collections::BTreeMap;

        let traj = crate::element::make_trajectory(0, 4);
        let ind = Individual::new(traj);
        let mut elements = BTreeMap::new();
        elements.insert(crate::Id::I64(1), ind);
        let group = Group::from_elements(elements, columnar_store::DiscreteDType::I64).unwrap();

        let err = extract_observations(&group, "x", &[]).unwrap_err();
        assert!(
            matches!(err, Error::ColumnTypeMismatch { .. }),
            "expected ColumnTypeMismatch for F64 column, got: {err}"
        );
    }
}
