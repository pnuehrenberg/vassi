use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;
use std::sync::Arc;

use ::trajectory::*;
use columnar_store::*;
use containers::{
    AnnotationState, CategoryConfig, ComputeKernel, ConfusionCounts, Dataset, Element,
    ElementIterable, Error, Extractor, HasAnnotations, HasMetadata, Id, KernelExtractor,
    KeypointSource, Labels, Model, Observations, PredictionState, Result, SamplingFunction,
    WeightingFunction,
};
use ndarray::{Array2, Array3, ArrayView2, IxDyn, ShapeBuilder, s};
use postural_features::logical::SourcePoints;
use postural_features::prelude::{
    Aggregation, ExprBuilder, MemoryLayout, Point, WindowAggregator, WindowedKernel,
};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use tabular_intervals::{Integer, IntervalTable};

// Explicit import to resolve ambiguity between columnar_store::Schema and trajectory::Schema.
use ::trajectory::Schema;

#[allow(dead_code)]
pub fn sample_category_config() -> Arc<CategoryConfig> {
    Arc::new(
        CategoryConfig::new(
            vec!["approach".into(), "background".into(), "groom".into()],
            "background",
        )
        .expect("valid config"),
    )
}

/// Build a `TrajectoryView<Quantized>` with integer timestamps [start..=stop]
/// and x-values equal to timestamp * 10.
pub fn make_trajectory(start: i64, stop: i64) -> TrajectoryView<Quantized> {
    let timestamps: Vec<f64> = (start..=stop).map(|t| t as f64).collect();
    let xs: Vec<f64> = timestamps.iter().map(|t| t * 10.0).collect();
    let n = timestamps.len();
    let schema = Arc::new(
        Schema::new()
            .column("timestamp", DType::F64, ColumnShape::Scalar)
            .expect("schema")
            .column("x", DType::F64, ColumnShape::Scalar)
            .expect("schema")
            .timestamp_key("timestamp")
            .expect("schema")
            .timestep(Timestep::Integer(1))
            .expect("schema"),
    );
    let ts_col = ColumnBuffer::from_vec(timestamps)
        .into_column(IxDyn(&[n]))
        .expect("ts column");
    let x_col = ColumnBuffer::from_vec(xs)
        .into_column(IxDyn(&[n]))
        .expect("x column");
    let store = Arc::new(
        DataStore::new(schema.store_schema().clone())
            .with_column("timestamp", ts_col)
            .expect("add timestamp column")
            .with_column("x", x_col)
            .expect("add x column"),
    );
    let view = CollectionView::new(store);
    let tv = TimestampedView::new(view, schema).expect("timestamped view");
    let sorted = tv.sort().expect("sort");
    TrajectoryView::new(sorted).quantize().expect("quantize")
}

pub fn i64_column(values: Vec<i64>) -> Column {
    let len = values.len();
    ColumnBuffer::from_vec(values)
        .into_column(IxDyn(&[len]))
        .expect("i64 column from vec")
}

#[allow(dead_code)]
pub fn f64_column(values: Vec<f64>) -> Column {
    let len = values.len();
    ColumnBuffer::from_vec(values)
        .into_column(IxDyn(&[len]))
        .expect("f64 column from vec")
}

pub fn categorical_column_from_labels(dtype: &Arc<CategoricalDtype>, labels: &[&str]) -> Column {
    let codes: Vec<u8> = labels
        .iter()
        .map(|&s| dtype.encode(s).expect("label must be in dtype"))
        .collect();
    let len = codes.len();
    ColumnBuffer::from_vec(codes)
        .into_categorical_column(IxDyn(&[len]), Arc::clone(dtype))
        .expect("valid codes")
}

/// An interval table with a "category" column of element type `dtype` and one
/// integer column per entry of `identity`.
#[allow(dead_code)]
pub fn labeled_intervals(
    dtype: &Arc<CategoricalDtype>,
    intervals: &[(i64, i64, &str)],
    identity: &[(&str, Vec<i64>)],
) -> IntervalTable<Integer> {
    let labels: Vec<&str> = intervals.iter().map(|&(_, _, label)| label).collect();
    let mut table = IntervalTable::<Integer>::new(
        intervals.iter().map(|&(start, _, _)| start).collect(),
        intervals.iter().map(|&(_, stop, _)| stop).collect(),
    )
    .expect("table")
    .with_column("category", categorical_column_from_labels(dtype, &labels))
    .expect("category column");
    for (name, ids) in identity {
        table = table
            .with_column(name, i64_column(ids.clone()))
            .expect("identity column");
    }
    table
}

/// An interval table for a dataset. Each interval has the group, the actor and,
/// for a dyad, the recipient in the same place of `ids`.
#[allow(dead_code)]
pub fn intervals_of(
    config: &CategoryConfig,
    intervals: &[(i64, i64, &str)],
    ids: &[Vec<&Id>],
) -> IntervalTable<Integer> {
    let width = ids[0].len();
    let identity: Vec<_> = ["group", "actor", "recipient"][..width]
        .iter()
        .enumerate()
        .map(|(column, name)| {
            let ids = ids.iter().map(|ids| match ids[column] {
                Id::I64(id) => *id,
                _ => unreachable!("integer ids"),
            });
            (*name, ids.collect())
        })
        .collect();
    labeled_intervals(config.dtype(), intervals, &identity)
}

/// Two groups of four actors, each with its own range of timestamps. One actor
/// has none, and some pairs share none.
#[allow(dead_code)]
pub fn random_groups(rng: &mut StdRng) -> BTreeMap<Id, BTreeMap<Id, TrajectoryView<Quantized>>> {
    let mut track = |actor| {
        let start = rng.gen_range(0..25);
        let n = if actor == 3 { 0 } else { rng.gen_range(1..40) };
        (Id::I64(actor), make_trajectory(start, start + n - 1))
    };
    (0..2)
        .map(|group| (Id::I64(group), (0..4).map(&mut track).collect()))
        .collect()
}

/// `n` codes below `limit`, in runs of one to seven.
#[allow(dead_code)]
pub fn random_runs(rng: &mut StdRng, n: usize, limit: u8) -> Vec<u8> {
    let mut codes = Vec::new();
    while codes.len() < n {
        let code = rng.gen_range(0..limit);
        codes.extend(std::iter::repeat_n(code, rng.gen_range(1..8)));
    }
    codes.truncate(n);
    codes
}

/// The ids of an element, the element and one code per sample.
#[allow(dead_code)]
pub type CodedElement<'d, E> = (Vec<&'d Id>, &'d E, Vec<u8>);

/// Random codes below `limit` for every element, in runs.
#[allow(dead_code)]
pub fn random_codes<'d, E: Element>(
    rng: &mut StdRng,
    dataset: &'d Dataset<E>,
    limit: u8,
) -> Vec<CodedElement<'d, E>>
where
    Dataset<E>: ElementIterable<E>,
{
    dataset
        .keyed_elements()
        .into_iter()
        .map(|(group, key, element)| {
            let ids = [group, Some(E::actor_id(key)), E::recipient_id(key)];
            let codes = random_runs(rng, element.num_samples(), limit);
            (ids.into_iter().flatten().collect(), element, codes)
        })
        .collect()
}

/// A table with one interval for every sample whose code is a category of
/// `config`.
#[allow(dead_code)]
pub fn table_of_codes<E: Element>(
    config: &CategoryConfig,
    elements: &[CodedElement<'_, E>],
) -> IntervalTable<Integer> {
    let (mut intervals, mut ids) = (vec![], vec![]);
    for (ids_of_one, element, codes) in elements {
        for (code, timestamp) in codes.iter().zip(element.trajectory().timestamps().iter()) {
            if let Some(name) = config.categories().get(*code as usize) {
                intervals.push((timestamp as i64, timestamp as i64, name.as_str()));
                ids.push(ids_of_one.clone());
            }
        }
    }
    intervals_of(config, &intervals, &ids)
}

/// The labels of a container, one per sample.
#[allow(dead_code)]
pub fn codes(labels: Labels<'_>) -> Vec<Option<u8>> {
    labels.codes().collect()
}

/// The intervals of a table as comparable rows.
#[allow(dead_code)]
pub fn rows(observations: &Observations) -> Vec<String> {
    let table = observations.table();
    let (starts, stops) = (table.start(), table.stop());
    (0..table.len())
        .map(|i| {
            let mut row = format!("[{}, {}]", starts[i], stops[i]);
            for name in ["group", "actor", "recipient"] {
                if let Ok(column) = table.column(&TypedKey::<I64>::new(name)) {
                    row += &format!(" {name} {}", column.get(i).expect("row"));
                }
            }
            for name in ["category", "predicted_category", "true_category"] {
                if let Ok(column) = table.column(&TypedKey::<CategoricalDtype>::new(name)) {
                    row += &format!(" {name} {}", column.code(i).expect("row"));
                }
            }
            for name in ["mean_probability", "max_probability"] {
                if let Ok(column) = table.column(&TypedKey::<F64>::new(name)) {
                    row += &format!(" {name} {}", column.get(i).expect("row"));
                }
            }
            row
        })
        .collect()
}

/// Build `Observations` from per-sample category codes.
///
/// Finds change points in `codes` to produce one interval per contiguous run of
/// the same code. The resulting `Observations` has a single "category" column.
///
/// If `timestamps` is `Some`, maps sample indices to timestamp values for
/// interval start/stop. If `None`, uses sample indices `0..N`.
#[allow(dead_code)]
pub fn observations_from_codes(
    codes: &[u8],
    dtype: Arc<CategoricalDtype>,
    timestamps: Option<&[i64]>,
) -> Result<Observations> {
    use containers::Error;

    if let Some(ts) = timestamps
        && ts.len() != codes.len()
    {
        return Err(Error::LengthMismatch {
            expected: codes.len(),
            got: ts.len(),
        });
    }

    // Validate that all codes are within the dtype's valid range.
    let n_categories = dtype.len();
    for &code in codes {
        if (code as usize) >= n_categories {
            return Err(Error::Data(columnar_store::Error::UnknownCategory(
                format!("code {code} out of range for dtype with {n_categories} categories"),
            )));
        }
    }

    if codes.is_empty() {
        let col =
            ColumnBuffer::from_vec(vec![0u8; 0]).into_categorical_column(IxDyn(&[0]), dtype)?;
        let table = IntervalTable::<Integer>::new(vec![], vec![])?.with_column("category", col)?;
        return Observations::new(table, &["category"]);
    }

    // Find interval boundaries (change points).
    let mut starts = vec![0usize];
    for i in 1..codes.len() {
        if codes[i] != codes[i - 1] {
            starts.push(i);
        }
    }

    // Build start/stop/code vectors.
    let n_intervals = starts.len();
    let mut start_vals = Vec::with_capacity(n_intervals);
    let mut stop_vals = Vec::with_capacity(n_intervals);
    let mut interval_codes = Vec::with_capacity(n_intervals);

    for (idx, &s) in starts.iter().enumerate() {
        let e = if idx + 1 < starts.len() {
            starts[idx + 1] - 1
        } else {
            codes.len() - 1
        };
        interval_codes.push(codes[s]);
        match timestamps {
            Some(ts) => {
                start_vals.push(ts[s]);
                stop_vals.push(ts[e]);
            }
            None => {
                start_vals.push(s as i64);
                stop_vals.push(e as i64);
            }
        }
    }

    let n = interval_codes.len();
    let col = ColumnBuffer::from_vec(interval_codes).into_categorical_column(IxDyn(&[n]), dtype)?;
    let table =
        IntervalTable::<Integer>::new(start_vals, stop_vals)?.with_column("category", col)?;
    Observations::new(table, &["category"])
}

/// A trivial model that memorizes n_classes during fit and returns uniform probabilities.
#[derive(Clone)]
#[allow(dead_code)]
pub struct UniformModel {
    pub n_classes: Option<usize>,
}

impl Model for UniformModel {
    fn with_random_state(&self, _seed: u32) -> Result<Self> {
        Ok(UniformModel { n_classes: None })
    }
    fn fit(&self, _x: ArrayView2<f64>, y: &[u8], _w: Option<&[f64]>) -> Result<Self> {
        let n_classes = *y.iter().max().unwrap() as usize + 1;
        Ok(UniformModel {
            n_classes: Some(n_classes),
        })
    }
    fn predict_proba(&self, x: ArrayView2<f64>) -> Result<Array2<f64>> {
        let nc = self.n_classes.ok_or(Error::NotFitted)?;
        let p = 1.0 / nc as f64;
        Ok(Array2::from_elem((x.nrows(), nc), p))
    }
    fn is_fitted(&self) -> bool {
        self.n_classes.is_some()
    }
}

/// Sampling function that extracts all samples, returning the annotation category config.
#[allow(dead_code)]
pub struct FullSampler;

impl<E, A, P> SamplingFunction<Dataset<E, A, P>, E> for FullSampler
where
    E: Element,
    Dataset<E, A, P>: HasAnnotations + HasMetadata,
    A: AnnotationState,
    P: PredictionState,
{
    fn sample(
        &self,
        container: &Dataset<E, A, P>,
        extractor: &dyn Extractor<E>,
        _random_state: u32,
    ) -> Result<(Array2<f64>, Vec<u8>, Arc<CategoryConfig>)> {
        let n = container.num_samples();
        let n_features = extractor.num_features();
        let mut x = Array2::<f64>::zeros((n, n_features));
        let mut offset = 0;
        for (_gid, group) in container.iter() {
            for (_key, elem) in group.iter() {
                let en = elem.num_samples();
                let indices: Vec<usize> = (0..en).collect();
                let mut slice = x.slice_mut(ndarray::s![offset..offset + en, ..]);
                extractor.extract(elem, &indices, &mut slice);
                offset += en;
            }
        }
        let y: Vec<u8> = container
            .y()
            .codes()
            .map(|code| code.expect("labeled sample"))
            .collect();
        let cat_config = container.category_config().clone();
        Ok((x, y, cat_config))
    }
}

/// Weights each label as twice its code plus two, which no other scheme here
/// reproduces.
#[allow(dead_code)]
pub struct DoubleTheCode;

impl WeightingFunction for DoubleTheCode {
    fn weigh(&self, labels: &[u8], _category_config: &Arc<CategoryConfig>) -> Result<Vec<f64>> {
        Ok(labels
            .iter()
            .map(|&code| (code as f64 + 1.0) * 2.0)
            .collect())
    }
}

/// Records the `sample_weight` slice handed to each `fit`, so a test can
/// assert what a fold was fitted with, or that no fold was fitted at all.
#[derive(Clone)]
#[allow(dead_code)]
pub struct RecordingModel {
    pub weights: Rc<RefCell<Vec<Option<Vec<f64>>>>>,
    pub fitted: bool,
}

impl Model for RecordingModel {
    fn with_random_state(&self, _seed: u32) -> Result<Self> {
        Ok(RecordingModel {
            weights: Rc::clone(&self.weights),
            fitted: false,
        })
    }

    fn fit(&self, _x: ArrayView2<f64>, _y: &[u8], w: Option<&[f64]>) -> Result<Self> {
        self.weights
            .borrow_mut()
            .push(w.map(|slice| slice.to_vec()));
        Ok(RecordingModel {
            weights: Rc::clone(&self.weights),
            fitted: true,
        })
    }

    fn predict_proba(&self, x: ArrayView2<f64>) -> Result<Array2<f64>> {
        if !self.fitted {
            return Err(Error::NotFitted);
        }
        Ok(Array2::from_elem((x.nrows(), 3), 1.0 / 3.0))
    }

    fn is_fitted(&self) -> bool {
        self.fitted
    }
}

/// A dataset of individuals, ten timestamps per actor.
///
/// `groups` names the actors of each group.
#[allow(dead_code)]
pub fn individual_dataset(groups: &[(i64, &[i64])]) -> containers::Dataset<containers::Individual> {
    use containers::*;

    let mut trajectories = BTreeMap::new();
    for (group_id, actors) in groups {
        let mut group = BTreeMap::new();
        for actor in *actors {
            group.insert(Id::I64(*actor), make_trajectory(0, 9));
        }
        trajectories.insert(Id::I64(*group_id), group);
    }
    Dataset::<Individual>::from_trajectories(trajectories, DiscreteDType::I64, DiscreteDType::I64)
        .expect("valid dataset")
}

/// An annotated dataset of individuals, ten timestamps per actor.
///
/// `groups` names the actors of each group. `labels_for` receives a
/// `(group_id, actor_id)` pair and supplies that actor's three category
/// labels, annotated over `[0, 3]`, `[4, 6]` and `[7, 9]`, so an actor's
/// category set is chosen per test.
#[allow(dead_code)]
pub fn annotated_individual_dataset(
    groups: &[(i64, &[i64])],
    labels_for: impl Fn(i64, i64) -> [&'static str; 3],
) -> containers::Dataset<containers::Individual<containers::Annotated>, containers::Annotated> {
    let config = sample_category_config();
    let dataset = individual_dataset(groups);

    let mut starts = vec![];
    let mut stops = vec![];
    let mut actor_ids = vec![];
    let mut group_ids = vec![];
    let mut labels: Vec<&'static str> = vec![];
    for (group_id, actors) in groups {
        for actor in *actors {
            starts.extend_from_slice(&[0, 4, 7]);
            stops.extend_from_slice(&[3, 6, 9]);
            actor_ids.extend_from_slice(&[*actor, *actor, *actor]);
            group_ids.extend_from_slice(&[*group_id, *group_id, *group_id]);
            labels.extend_from_slice(&labels_for(*group_id, *actor));
        }
    }

    let category = categorical_column_from_labels(config.dtype(), &labels);
    let observations = IntervalTable::<Integer>::new(starts, stops)
        .unwrap()
        .with_column("category", category)
        .unwrap()
        .with_column("actor", i64_column(actor_ids))
        .unwrap()
        .with_column("group", i64_column(group_ids))
        .unwrap();

    dataset
        .with_annotations(&observations, config)
        .expect("annotation ok")
}

/// Actors 1, 2 and 3 as a dyad group over `[0, last_timestamp]`, annotated with
/// an empty observation table and `sample_category_config`.
#[allow(dead_code)]
pub fn annotated_three_actor_dyad_group(
    last_timestamp: i64,
) -> containers::Group<containers::Dyad<containers::Annotated>, containers::Annotated> {
    use containers::*;

    let config = sample_category_config();
    let mut trajs = BTreeMap::new();
    for actor in 1..=3 {
        trajs.insert(Id::I64(actor), make_trajectory(0, last_timestamp));
    }
    let group = Group::<Dyad>::from_trajectories(trajs, DiscreteDType::I64).expect("valid group");

    let obs = IntervalTable::<Integer>::new(vec![], vec![])
        .unwrap()
        .with_column(
            "category",
            categorical_column_from_labels(config.dtype(), &[]),
        )
        .unwrap()
        .with_column("actor", i64_column(vec![]))
        .unwrap()
        .with_column("recipient", i64_column(vec![]))
        .unwrap();
    group.with_annotations(&obs, config).expect("annotation ok")
}

#[allow(dead_code)]
pub fn sample_annotated_dyad_group()
-> containers::Group<containers::Dyad<containers::Annotated>, containers::Annotated> {
    annotated_three_actor_dyad_group(9)
}

/// Build a `TrajectoryView<Quantized>` with integer timestamps [start..=stop],
/// a scalar `x` column, and a `(*, k, 2)` keypoint column named `kp`. Every
/// frame repeats the same `kp_values` (length `2 * k`, laid out as
/// `[x0, y0, x1, y1, ...]`), which fixes each individual at a constant
/// position so neighbor ranks are stable across the trajectory.
#[allow(dead_code)]
pub fn make_kp_trajectory(start: i64, stop: i64, kp_values: Vec<f64>) -> TrajectoryView<Quantized> {
    let shape = ((stop - start + 1) as usize, kp_values.len() / 2, 2);
    make_keypoint_track(
        start,
        Array3::from_shape_fn(shape, |(_, point, axis)| kp_values[2 * point + axis]),
    )
}

/// Some keypoints of the column "kp", which has `cardinality`.
#[allow(dead_code)]
pub fn selection(cardinality: usize, indices: &[usize]) -> KeypointSource {
    let points = SourcePoints {
        name: "kp".into(),
        cardinality,
        indices: Some(indices.to_vec()),
    };
    points.try_into().expect("a selection with keypoints")
}

/// A trajectory from the timestamp `start` on with the scalar `x` and the keypoints
/// `kp`, which have the shape `(T, K, 2)`.
#[allow(dead_code)]
pub fn make_keypoint_track(start: i64, keypoints: Array3<f64>) -> TrajectoryView<Quantized> {
    let (n, k, _) = keypoints.dim();
    let timestamps: Vec<f64> = (start..start + n as i64).map(|t| t as f64).collect();
    let kp_data = keypoints.into_iter().collect();
    let schema = Arc::new(
        Schema::new()
            .column("timestamp", DType::F64, ColumnShape::Scalar)
            .expect("schema")
            .column("x", DType::F64, ColumnShape::Scalar)
            .expect("schema")
            .column("kp", DType::F64, ColumnShape::Fixed(vec![k, 2]))
            .expect("schema")
            .timestamp_key("timestamp")
            .expect("schema")
            .timestep(Timestep::Integer(1))
            .expect("schema"),
    );
    let xs: Vec<f64> = timestamps.iter().map(|t| t * 10.0).collect();
    let ts_col = ColumnBuffer::from_vec(timestamps)
        .into_column(IxDyn(&[n]))
        .expect("ts column");
    let x_col = ColumnBuffer::from_vec(xs)
        .into_column(IxDyn(&[n]))
        .expect("x column");
    let kp_col = ColumnBuffer::from_vec(kp_data)
        .into_column(IxDyn(&[n, k, 2]))
        .expect("kp column");
    let store = Arc::new(
        DataStore::new(schema.store_schema().clone())
            .with_column("timestamp", ts_col)
            .expect("add timestamp column")
            .with_column("x", x_col)
            .expect("add x column")
            .with_column("kp", kp_col)
            .expect("add kp column"),
    );
    let view = CollectionView::new(store);
    let tv = TimestampedView::new(view, schema).expect("timestamped view");
    TrajectoryView::new(tv.sort().expect("sort"))
        .quantize()
        .expect("quantize")
}

/// Three individuals (ids 1, 2, 3) positioned so that, from actor 1's
/// perspective, individual 3 is the CLOSEST neighbor (rank 0) and individual 2
/// is the second-closest (rank 1). Each individual performs one foreground
/// interval toward its NEXT neighbor over timestamps [3, 6]: individual 1 does
/// "approach" toward 2, individual 2 does "groom" toward 3, individual 3 does
/// "approach" toward 1. The dyad whose recipient differs from the directed
/// target stays background, so `indices_where_foreground_with_other` (which
/// keeps actor-active-but-not-toward-this-recipient timestamps at a given neighbor
/// rank) has a non-empty draw: e.g. dyad (1, 3) -- actor 1 is foreground
/// (toward 2), not directed at 3, and 3 is actor 1's rank-0 neighbor.
fn annotated_dyad_keypoint_trajectories() -> BTreeMap<DiscreteScalar, TrajectoryView<Quantized>> {
    let mut trajs = BTreeMap::new();
    // Positions: 1 at (0, 0); 3 at (1, 0) -> distance 1 (closest to 1);
    // 2 at (5, 0) -> distance 5 (second-closest to 1).
    trajs.insert(
        DiscreteScalar::I64(1),
        make_kp_trajectory(0, 9, vec![0.0, 0.0]),
    );
    trajs.insert(
        DiscreteScalar::I64(2),
        make_kp_trajectory(0, 9, vec![5.0, 0.0]),
    );
    trajs.insert(
        DiscreteScalar::I64(3),
        make_kp_trajectory(0, 9, vec![1.0, 0.0]),
    );
    trajs
}

/// Observation table for the keypoint dyad fixtures: one foreground interval per
/// actor toward its next neighbor over timestamps [3, 6]. Optionally carries a
/// `group` column for the dataset fixture.
fn annotated_dyad_keypoint_observations(
    config: &Arc<CategoricalDtype>,
    group_id: Option<i64>,
) -> IntervalTable<Integer> {
    // (actor, recipient, behavior): 1 approaches 2, 2 grooms 3, 3 approaches 1.
    let intervals: [(i64, i64, &str); 3] =
        [(1, 2, "approach"), (2, 3, "groom"), (3, 1, "approach")];
    let starts: Vec<i64> = intervals.iter().map(|_| 3).collect();
    let stops: Vec<i64> = intervals.iter().map(|_| 6).collect();
    let labels: Vec<&str> = intervals.iter().map(|&(_, _, b)| b).collect();
    let actors: Vec<i64> = intervals.iter().map(|&(a, _, _)| a).collect();
    let recipients: Vec<i64> = intervals.iter().map(|&(_, r, _)| r).collect();

    let mut table = IntervalTable::<Integer>::new(starts, stops)
        .unwrap()
        .with_column("category", categorical_column_from_labels(config, &labels))
        .unwrap()
        .with_column("actor", i64_column(actors))
        .unwrap()
        .with_column("recipient", i64_column(recipients))
        .unwrap();
    if let Some(gid) = group_id {
        table = table
            .with_column("group", i64_column(vec![gid; intervals.len()]))
            .unwrap();
    }
    table
}

/// An annotated dyad GROUP with a real `(*, k, 2)` keypoint column named `kp`
/// and foreground intervals, so `indices_where`/`indices_where_foreground_with_other`
/// have a non-empty draw against a computable distance matrix.
#[allow(dead_code)]
pub fn sample_annotated_dyad_group_with_keypoints()
-> containers::Group<containers::Dyad<containers::Annotated>, containers::Annotated> {
    use containers::*;

    let config = Arc::new(
        CategoryConfig::new(
            vec!["approach".into(), "background".into(), "groom".into()],
            "background",
        )
        .expect("valid config"),
    );
    let group = Group::<Dyad>::from_trajectories(
        annotated_dyad_keypoint_trajectories(),
        DiscreteDType::I64,
    )
    .expect("valid group");
    let obs = annotated_dyad_keypoint_observations(config.dtype(), None);
    group.with_annotations(&obs, config).expect("annotation ok")
}

/// An annotated dyad DATASET (single group, id 100) with a real keypoint column
/// and foreground intervals -- the dataset analog of
/// `sample_annotated_dyad_group_with_keypoints`.
#[allow(dead_code)]
pub fn sample_annotated_dyad_dataset_with_keypoints()
-> containers::Dataset<containers::Dyad<containers::Annotated>, containers::Annotated> {
    use containers::*;

    let config = Arc::new(
        CategoryConfig::new(
            vec!["approach".into(), "background".into(), "groom".into()],
            "background",
        )
        .expect("valid config"),
    );
    let mut all_trajs = BTreeMap::new();
    all_trajs.insert(Id::I64(100), annotated_dyad_keypoint_trajectories());
    let dataset = Dataset::<Dyad>::from_trajectories(
        all_trajs,
        columnar_store::DiscreteDType::I64,
        columnar_store::DiscreteDType::I64,
    )
    .expect("valid dataset");
    let obs = annotated_dyad_keypoint_observations(config.dtype(), Some(100));
    dataset
        .with_annotations(&obs, config)
        .expect("annotation ok")
}

#[allow(dead_code)]
pub fn make_empty_observations_with_actor(
    cat_dtype: &Arc<CategoricalDtype>,
) -> IntervalTable<Integer> {
    labeled_intervals(cat_dtype, &[], &[("actor", vec![])])
}

#[allow(dead_code)]
pub fn make_empty_observations_with_actor_group(
    cat_dtype: &Arc<CategoricalDtype>,
) -> IntervalTable<Integer> {
    labeled_intervals(cat_dtype, &[], &[("actor", vec![]), ("group", vec![])])
}

/// A mock model that returns a fixed probability row for every sample.
#[derive(Clone)]
pub struct FixedModel {
    pub proba_row: Vec<f64>,
    pub fitted: bool,
}

impl containers::Model for FixedModel {
    fn with_random_state(&self, _seed: u32) -> containers::Result<Self> {
        Ok(Self {
            fitted: false,
            ..self.clone()
        })
    }
    fn fit(
        &self,
        _x: ndarray::ArrayView2<f64>,
        _y: &[u8],
        _w: Option<&[f64]>,
    ) -> containers::Result<Self> {
        Ok(Self {
            fitted: true,
            ..self.clone()
        })
    }
    fn predict_proba(
        &self,
        x: ndarray::ArrayView2<f64>,
    ) -> containers::Result<ndarray::Array2<f64>> {
        if !self.fitted {
            return Err(containers::Error::NotFitted);
        }
        let n = x.nrows();
        Ok(ndarray::Array2::from_shape_fn(
            (n, self.proba_row.len()),
            |(_, j)| self.proba_row[j],
        ))
    }
    fn is_fitted(&self) -> bool {
        self.fitted
    }
}

/// A mock extractor that fills output with 1.0.
pub struct OnesExtractor {
    pub n_features: usize,
}

impl<E: containers::Element> containers::Extractor<E> for OnesExtractor {
    fn num_features(&self) -> usize {
        self.n_features
    }
    fn extract(&self, _element: &E, _indices: &[usize], out: &mut ndarray::ArrayViewMut2<'_, f64>) {
        out.fill(1.0);
    }
}

#[allow(dead_code)]
pub fn sample_annotated_dyad_dataset()
-> containers::Dataset<containers::Dyad<containers::Annotated>, containers::Annotated> {
    use containers::*;

    let config = Arc::new(
        CategoryConfig::new(
            vec!["approach".into(), "background".into(), "groom".into()],
            "background",
        )
        .expect("valid config"),
    );

    let mut all_trajs = BTreeMap::new();
    let mut g1 = BTreeMap::new();
    g1.insert(Id::I64(1), make_trajectory(0, 9));
    g1.insert(Id::I64(2), make_trajectory(0, 9));
    g1.insert(Id::I64(3), make_trajectory(0, 9));
    all_trajs.insert(Id::I64(100), g1);
    let mut g2 = BTreeMap::new();
    g2.insert(Id::I64(4), make_trajectory(0, 9));
    g2.insert(Id::I64(5), make_trajectory(0, 9));
    all_trajs.insert(Id::I64(200), g2);
    let dataset = Dataset::<Dyad>::from_trajectories(
        all_trajs,
        columnar_store::DiscreteDType::I64,
        columnar_store::DiscreteDType::I64,
    )
    .unwrap();

    let obs = tabular_intervals::IntervalTable::<tabular_intervals::Integer>::new(vec![], vec![])
        .unwrap()
        .with_column(
            "category",
            categorical_column_from_labels(config.dtype(), &[]),
        )
        .unwrap()
        .with_column("actor", i64_column(vec![]))
        .unwrap()
        .with_column("recipient", i64_column(vec![]))
        .unwrap()
        .with_column("group", i64_column(vec![]))
        .unwrap();
    dataset
        .with_annotations(&obs, config)
        .expect("annotation ok")
}

/// A probability field in which sample `i` favors category `i % num_categories`,
/// so the elements' predicted intervals are offset against each other and one
/// actor's channels overlap.
fn cyclic_probabilities(num_samples: usize, num_categories: usize) -> ndarray::Array2<f64> {
    ndarray::Array2::from_shape_fn((num_samples, num_categories), |(sample, category)| {
        if category == sample % num_categories {
            0.7
        } else {
            0.15
        }
    })
}

/// The three-actor dyad group of `annotated_three_actor_dyad_group`, carrying
/// predictions from `cyclic_probabilities`.
///
/// Returned undiscretized, because one caller smooths first. Call
/// `.discretize(None)` for the discretized form the rest start from.
#[allow(dead_code)]
pub fn predicted_three_actor_dyad_group(
    last_timestamp: i64,
) -> containers::Group<
    containers::Dyad<containers::Annotated, containers::Predicted>,
    containers::Annotated,
    containers::Predicted,
> {
    use containers::*;

    let annotated = annotated_three_actor_dyad_group(last_timestamp);
    let config = sample_category_config();
    let y_proba = cyclic_probabilities(annotated.num_samples(), config.dtype().len());
    annotated
        .with_predictions(y_proba.into_shared(), config)
        .expect("prediction ok")
}

/// The two-group dyad dataset of `sample_annotated_dyad_dataset`, carrying
/// predictions from `cyclic_probabilities`.
///
/// Returned undiscretized, matching `predicted_three_actor_dyad_group`.
#[allow(dead_code)]
pub fn predicted_two_group_dyad_dataset() -> containers::Dataset<
    containers::Dyad<containers::Annotated, containers::Predicted>,
    containers::Annotated,
    containers::Predicted,
> {
    use containers::*;

    let annotated = sample_annotated_dyad_dataset();
    let config = sample_category_config();
    let y_proba = cyclic_probabilities(annotated.num_samples(), config.dtype().len());
    annotated
        .with_predictions(y_proba.into_shared(), config)
        .expect("prediction ok")
}

#[allow(dead_code)]
pub fn sample_annotated_predicted_dyad_group() -> containers::Group<
    containers::Dyad<containers::Annotated, containers::Predicted>,
    containers::Annotated,
    containers::Predicted,
> {
    use containers::*;
    use std::sync::Arc;

    let annotated = sample_annotated_dyad_group();
    let pred_config = Arc::new(
        CategoryConfig::new(
            vec!["approach".into(), "background".into(), "groom".into()],
            "background",
        )
        .unwrap(),
    );
    let model = FixedModel {
        proba_row: vec![0.1, 0.8, 0.1],
        fitted: true,
    };
    let ext = OnesExtractor { n_features: 3 };
    annotated.predict(&model, &ext, pred_config).unwrap()
}

#[allow(dead_code)]
pub fn sample_annotated_predicted_dyad_dataset() -> containers::Dataset<
    containers::Dyad<containers::Annotated, containers::Predicted>,
    containers::Annotated,
    containers::Predicted,
> {
    use containers::*;
    use std::sync::Arc;

    let annotated = sample_annotated_dyad_dataset();
    let pred_config = Arc::new(
        CategoryConfig::new(
            vec!["approach".into(), "background".into(), "groom".into()],
            "background",
        )
        .unwrap(),
    );
    let model = FixedModel {
        proba_row: vec![0.1, 0.8, 0.1],
        fitted: true,
    };
    let ext = OnesExtractor { n_features: 3 };
    annotated.predict(&model, &ext, pred_config).unwrap()
}

/// A view over `(group, actor, timestamps)` tracks, listed in group and actor
/// order. The schema declares `timestep`, if any.
#[allow(dead_code)]
pub fn track_view(
    timestep: Option<Timestep>,
    tracks: &[(i64, i64, Vec<f64>)],
) -> TimestampedView<MaybeUnsorted> {
    let mut schema = Schema::new()
        .column("timestamp", DType::F64, ColumnShape::Scalar)
        .expect("schema")
        .column("x", DType::F64, ColumnShape::Scalar)
        .expect("schema")
        .column("actor", DType::I64, ColumnShape::Scalar)
        .expect("schema")
        .column("group", DType::I64, ColumnShape::Scalar)
        .expect("schema")
        .timestamp_key("timestamp")
        .expect("schema")
        .identity_key("actor")
        .expect("schema")
        .group_key("group")
        .expect("schema");
    if let Some(timestep) = timestep {
        schema = schema.timestep(timestep).expect("schema");
    }
    let schema = Arc::new(schema);
    let mut timestamps = Vec::new();
    let mut actors = Vec::new();
    let mut groups = Vec::new();
    for (group, actor, track) in tracks {
        timestamps.extend_from_slice(track);
        actors.extend(track.iter().map(|_| *actor));
        groups.extend(track.iter().map(|_| *group));
    }
    let store = DataStore::new(schema.store_schema().clone())
        .with_column("x", f64_column(timestamps.clone()))
        .expect("col")
        .with_column("timestamp", f64_column(timestamps))
        .expect("col")
        .with_column("actor", i64_column(actors))
        .expect("col")
        .with_column("group", i64_column(groups))
        .expect("col");
    TimestampedView::new(CollectionView::new(Arc::new(store)), schema).expect("view")
}

/// `len` timestamps spaced `timestep` apart from `start`.
#[allow(dead_code)]
pub fn track(start: f64, timestep: f64, len: usize) -> Vec<f64> {
    (0..len).map(|i| start + i as f64 * timestep).collect()
}

/// Timestamps at `rate` per second, `offset` steps after the step nearest to
/// `start` seconds, for each of `offsets`.
#[allow(dead_code)]
pub fn sampled(rate: f64, start: f64, offsets: impl IntoIterator<Item = f64>) -> Vec<f64> {
    let first = (start * rate).round();
    offsets
        .into_iter()
        .map(|offset| (first + offset) / rate)
        .collect()
}

/// Two actors sorted within their partitions, uniform integer timestep.
/// actor_id=1: timestamps [0.0, 1.0, 2.0], x=[1.0, 2.0, 3.0]
/// actor_id=2: timestamps [0.0, 1.0, 2.0], x=[4.0, 5.0, 6.0]
/// Sorted by (actor_id, timestamp), so partition_by_sorted(["actor_id"]) succeeds.
/// Schema: identity_key="actor_id", timestep=Integer(1).
#[allow(dead_code)]
pub fn multi_actor_store() -> (Arc<DataStore>, Arc<Schema>) {
    let schema = Arc::new(
        Schema::new()
            .column("timestamp", DType::F64, ColumnShape::Scalar)
            .expect("schema")
            .column("x", DType::F64, ColumnShape::Scalar)
            .expect("schema")
            .column("actor_id", DType::I64, ColumnShape::Scalar)
            .expect("schema")
            .timestamp_key("timestamp")
            .expect("schema")
            .identity_key("actor_id")
            .expect("schema")
            .timestep(Timestep::Integer(1))
            .expect("schema"),
    );
    let store = Arc::new(
        DataStore::new(schema.store_schema().clone())
            .with_column("timestamp", f64_column(vec![0.0, 1.0, 2.0, 0.0, 1.0, 2.0]))
            .expect("col")
            .with_column("x", f64_column(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))
            .expect("col")
            .with_column("actor_id", i64_column(vec![1, 1, 1, 2, 2, 2]))
            .expect("col"),
    );
    (store, schema)
}

/// Two actors at fractional step 0.5: timestamps [0.0, 0.5, 1.0]. Schema has
/// `identity_key="actor_id"` but **no `timestep`**. Auto-inference yields
/// `Timestep::Float(0.5)` → `Complete` view's grid transform has
/// `scale = 2.0` → `try_quantize()` fails because timestep is not
/// `Integer(1)`. The `incomplete.quantize()` fallback re-interpolates to
/// step 1, producing 2 samples per actor (`[0.0, 1.0]`).
#[allow(dead_code)]
pub fn multi_actor_store_fractional_step() -> (Arc<DataStore>, Arc<Schema>) {
    let schema = Arc::new(
        Schema::new()
            .column("timestamp", DType::F64, ColumnShape::Scalar)
            .expect("schema")
            .column("x", DType::F64, ColumnShape::Scalar)
            .expect("schema")
            .column("actor_id", DType::I64, ColumnShape::Scalar)
            .expect("schema")
            .timestamp_key("timestamp")
            .expect("schema")
            .identity_key("actor_id")
            .expect("schema"),
    );
    let store = Arc::new(
        DataStore::new(schema.store_schema().clone())
            .with_column("timestamp", f64_column(vec![0.0, 0.5, 1.0, 0.0, 0.5, 1.0]))
            .expect("col")
            .with_column("x", f64_column(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))
            .expect("col")
            .with_column("actor_id", i64_column(vec![1, 1, 1, 2, 2, 2]))
            .expect("col"),
    );
    (store, schema)
}

/// Same as `multi_actor_store` but with `timestep` deliberately omitted from
/// the trajectory `Schema`. `TrajectoryView::timestep` must infer
/// `Timestep::Integer(1)` from the whole-number timestamps, after which
/// `try_quantize()` succeeds and the actors' grid transforms collapse to
/// `scale = 1.0`.
#[allow(dead_code)]
pub fn multi_actor_store_no_timestep() -> (Arc<DataStore>, Arc<Schema>) {
    let schema = Arc::new(
        Schema::new()
            .column("timestamp", DType::F64, ColumnShape::Scalar)
            .expect("schema")
            .column("x", DType::F64, ColumnShape::Scalar)
            .expect("schema")
            .column("actor_id", DType::I64, ColumnShape::Scalar)
            .expect("schema")
            .timestamp_key("timestamp")
            .expect("schema")
            .identity_key("actor_id")
            .expect("schema"),
    );
    let store = Arc::new(
        DataStore::new(schema.store_schema().clone())
            .with_column("timestamp", f64_column(vec![0.0, 1.0, 2.0, 0.0, 1.0, 2.0]))
            .expect("col")
            .with_column("x", f64_column(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))
            .expect("col")
            .with_column("actor_id", i64_column(vec![1, 1, 1, 2, 2, 2]))
            .expect("col"),
    );
    (store, schema)
}

/// Same shape as `multi_group_store` but with actor 2 (in group 1) shifted
/// to timestamps [10.0, 11.0, 12.0] instead of [0.0, 1.0, 2.0]. Group 1's
/// two actors land on a shared integer grid and construction succeeds; the
/// raw ranges `[0, 2]` and `[10, 12]` don't overlap, which `Dyad::new` then
/// handles by producing an empty dyad.
#[allow(dead_code)]
pub fn multi_group_store_offset_skew() -> (Arc<DataStore>, Arc<Schema>) {
    let schema = Arc::new(
        Schema::new()
            .column("timestamp", DType::F64, ColumnShape::Scalar)
            .expect("schema")
            .column("x", DType::F64, ColumnShape::Scalar)
            .expect("schema")
            .column("actor_id", DType::I64, ColumnShape::Scalar)
            .expect("schema")
            .column("group_id", DType::I64, ColumnShape::Scalar)
            .expect("schema")
            .timestamp_key("timestamp")
            .expect("schema")
            .identity_key("actor_id")
            .expect("schema")
            .group_key("group_id")
            .expect("schema")
            .timestep(Timestep::Integer(1))
            .expect("schema"),
    );
    let store = Arc::new(
        DataStore::new(schema.store_schema().clone())
            .with_column(
                "timestamp",
                f64_column(vec![
                    0.0, 1.0, 2.0, // g1 a1: starts at t=0
                    10.0, 11.0, 12.0, // g1 a2: starts at t=10 — different offset
                    0.0, 1.0, 2.0, // g2 a3
                    0.0, 1.0, 2.0, // g2 a4
                ]),
            )
            .expect("col")
            .with_column(
                "x",
                f64_column(vec![
                    1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
                ]),
            )
            .expect("col")
            .with_column(
                "actor_id",
                i64_column(vec![1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4]),
            )
            .expect("col")
            .with_column(
                "group_id",
                i64_column(vec![1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2]),
            )
            .expect("col"),
    );
    (store, schema)
}

/// Two groups. Group 1 has two actors whose raw ranges partially overlap on
/// a shared integer grid: actor 1 at `[0..=4]`, actor 2 at `[2..=6]`, so the
/// overlap is `[2, 4]` (three samples). Group 2 has two actors with
/// identical ranges `[0..=4]`. Schema: `timestep=Integer(1)`.
///
/// Used to verify that `Dataset<Dyad>::from_view` + `Dyad::new` correctly
/// aligns the overlap window via `slice_at` once both actors are on a shared grid.
#[allow(dead_code)]
pub fn multi_group_store_offset_overlap() -> (Arc<DataStore>, Arc<Schema>) {
    let schema = Arc::new(
        Schema::new()
            .column("timestamp", DType::F64, ColumnShape::Scalar)
            .expect("schema")
            .column("x", DType::F64, ColumnShape::Scalar)
            .expect("schema")
            .column("actor_id", DType::I64, ColumnShape::Scalar)
            .expect("schema")
            .column("group_id", DType::I64, ColumnShape::Scalar)
            .expect("schema")
            .timestamp_key("timestamp")
            .expect("schema")
            .identity_key("actor_id")
            .expect("schema")
            .group_key("group_id")
            .expect("schema")
            .timestep(Timestep::Integer(1))
            .expect("schema"),
    );
    let store = Arc::new(
        DataStore::new(schema.store_schema().clone())
            .with_column(
                "timestamp",
                f64_column(vec![
                    0.0, 1.0, 2.0, 3.0, 4.0, // g1 a1: [0..=4]
                    2.0, 3.0, 4.0, 5.0, 6.0, // g1 a2: [2..=6], overlap = [2,4]
                    0.0, 1.0, 2.0, 3.0, 4.0, // g2 a3
                    0.0, 1.0, 2.0, 3.0, 4.0, // g2 a4
                ]),
            )
            .expect("col")
            .with_column(
                "x",
                f64_column(vec![
                    1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0,
                    15.0, 16.0, 17.0, 18.0, 19.0, 20.0,
                ]),
            )
            .expect("col")
            .with_column(
                "actor_id",
                i64_column(vec![
                    1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4,
                ]),
            )
            .expect("col")
            .with_column(
                "group_id",
                i64_column(vec![
                    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
                ]),
            )
            .expect("col"),
    );
    (store, schema)
}

/// Two actors whose raw timestamp start offsets do NOT land on a shared
/// integer grid at the common timestep. Actor 1 at `[0.0, 0.5, 1.0]`,
/// actor 2 at `[0.3, 0.8, 1.3]`. Config: `timestep=Float(0.5)`.
///
/// Both actors are complete at step 0.5. The common transform
/// `{offset:0.0, scale:2.0}` maps actor 1 to effective `[0, 1, 2]` (integer)
/// and actor 2 to `[0.6, 1.6, 2.6]` (non-integer), which is
/// `OffsetsNotOnSharedGrid`.
#[allow(dead_code)]
pub fn multi_actor_store_offsets_not_on_shared_grid() -> (Arc<DataStore>, Arc<Schema>) {
    let schema = Arc::new(
        Schema::new()
            .column("timestamp", DType::F64, ColumnShape::Scalar)
            .expect("schema")
            .column("x", DType::F64, ColumnShape::Scalar)
            .expect("schema")
            .column("actor_id", DType::I64, ColumnShape::Scalar)
            .expect("schema")
            .timestamp_key("timestamp")
            .expect("schema")
            .identity_key("actor_id")
            .expect("schema")
            .timestep(Timestep::Float(0.5))
            .expect("schema"),
    );
    let store = Arc::new(
        DataStore::new(schema.store_schema().clone())
            .with_column("timestamp", f64_column(vec![0.0, 0.5, 1.0, 0.3, 0.8, 1.3]))
            .expect("col")
            .with_column("x", f64_column(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))
            .expect("col")
            .with_column("actor_id", i64_column(vec![1, 1, 1, 2, 2, 2]))
            .expect("col"),
    );
    (store, schema)
}

/// Four actors across two groups, sorted within their partitions.
/// group 1: actor 1 [0,1,2], actor 2 [0,1,2]
/// group 2: actor 3 [0,1,2], actor 4 [0,1,2]
/// Sorted by (group_id, actor_id, timestamp).
/// Schema: group_key="group_id", identity_key="actor_id", timestep=Integer(1).
#[allow(dead_code)]
pub fn multi_group_store() -> (Arc<DataStore>, Arc<Schema>) {
    let schema = Arc::new(
        Schema::new()
            .column("timestamp", DType::F64, ColumnShape::Scalar)
            .expect("schema")
            .column("x", DType::F64, ColumnShape::Scalar)
            .expect("schema")
            .column("actor_id", DType::I64, ColumnShape::Scalar)
            .expect("schema")
            .column("group_id", DType::I64, ColumnShape::Scalar)
            .expect("schema")
            .timestamp_key("timestamp")
            .expect("schema")
            .identity_key("actor_id")
            .expect("schema")
            .group_key("group_id")
            .expect("schema")
            .timestep(Timestep::Integer(1))
            .expect("schema"),
    );
    let store = Arc::new(
        DataStore::new(schema.store_schema().clone())
            .with_column(
                "timestamp",
                f64_column(vec![
                    0.0, 1.0, 2.0, // g1 a1
                    0.0, 1.0, 2.0, // g1 a2
                    0.0, 1.0, 2.0, // g2 a3
                    0.0, 1.0, 2.0, // g2 a4
                ]),
            )
            .expect("col")
            .with_column(
                "x",
                f64_column(vec![
                    1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
                ]),
            )
            .expect("col")
            .with_column(
                "actor_id",
                i64_column(vec![1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4]),
            )
            .expect("col")
            .with_column(
                "group_id",
                i64_column(vec![1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2]),
            )
            .expect("col"),
    );
    (store, schema)
}

// ---------------------------------------------------------------------------
// Confusion-matrix reference oracle
// ---------------------------------------------------------------------------

/// Counts per category without a confusion matrix: a match increments
/// `tp[reference]`, a mismatch increments `fp[assigned]` and `fn_[reference]`.
///
/// Every F1 score of the crate derives these counts from the confusion matrix.
/// This second way to count checks the derivation. Do not deduplicate it against
/// `ConfusionCounts`.
#[allow(dead_code)]
pub struct MarginalReference {
    pub tp: Vec<usize>,
    pub fp: Vec<usize>,
    pub fn_: Vec<usize>,
}

#[allow(dead_code)]
impl MarginalReference {
    pub fn new(n_categories: usize) -> Self {
        Self {
            tp: vec![0; n_categories],
            fp: vec![0; n_categories],
            fn_: vec![0; n_categories],
        }
    }

    /// Count one `(reference, assigned)` code pair stream.
    pub fn update_from_iter(&mut self, pairs: impl IntoIterator<Item = (u8, u8)>) {
        for (reference, assigned) in pairs {
            let reference = reference as usize;
            let assigned = assigned as usize;
            if reference == assigned {
                self.tp[reference] += 1;
            } else {
                self.fp[assigned] += 1;
                self.fn_[reference] += 1;
            }
        }
    }

    /// Per-category F1 from the marginals, scoring an empty denominator at
    /// `zero_division`.
    pub fn f1(&self, zero_division: f64) -> Vec<f64> {
        self.tp
            .iter()
            .zip(&self.fp)
            .zip(&self.fn_)
            .map(|((&tp, &fp), &fn_)| {
                let denom = 2 * tp + fp + fn_;
                if denom == 0 {
                    zero_division
                } else {
                    (2 * tp) as f64 / denom as f64
                }
            })
            .collect()
    }
}

/// Expand a confusion matrix back into the `(reference, assigned)` code pairs
/// it counted, so the oracle and the derivation read the same stream.
#[allow(dead_code)]
pub fn pairs_from_confusion(counts: &ConfusionCounts) -> Vec<(u8, u8)> {
    let n = counts.n_categories();
    let mut pairs = Vec::new();
    for reference in 0..n {
        for assigned in 0..n {
            let cell = counts.count(reference, assigned).expect("code in range");
            for _ in 0..cell {
                pairs.push((reference as u8, assigned as u8));
            }
        }
    }
    pairs
}

/// Assert that a confusion matrix and its published F1 scores agree with the
/// marginal oracle, cell for cell and score for score.
#[allow(dead_code)]
pub fn assert_confusion_matches_reference(
    counts: &ConfusionCounts,
    published_f1: &[f64],
    zero_division: f64,
) {
    let mut reference = MarginalReference::new(counts.n_categories());
    reference.update_from_iter(pairs_from_confusion(counts));
    assert_eq!(
        counts.true_positives(),
        reference.tp,
        "matrix diagonal disagrees with the reference true positives"
    );
    assert_eq!(
        counts.false_positives(),
        reference.fp,
        "matrix column margins disagree with the reference false positives"
    );
    assert_eq!(
        counts.false_negatives(),
        reference.fn_,
        "matrix row margins disagree with the reference false negatives"
    );
    assert_eq!(
        published_f1,
        reference.f1(zero_division),
        "published F1 scores disagree with the reference marginals"
    );
}

/// Extracts the timestamp of each row.
#[allow(dead_code)]
pub struct TimestampExtractor;

impl<E: Element> Extractor<E> for TimestampExtractor {
    fn num_features(&self) -> usize {
        1
    }

    fn extract(&self, element: &E, indices: &[usize], out: &mut ndarray::ArrayViewMut2<'_, f64>) {
        let timestamps: Vec<f64> = element.trajectory().timestamps().iter().collect();
        for (mut row, &index) in out.rows_mut().into_iter().zip(indices) {
            row[0] = timestamps[index];
        }
    }
}

/// The features at `indices` in a matrix of the order that `extractor` prefers.
#[allow(dead_code)]
pub fn features<E: Element>(
    extractor: &impl Extractor<E>,
    element: &E,
    indices: &[usize],
) -> Array2<f64> {
    let shape = (indices.len(), extractor.num_features());
    let mut out = Array2::zeros(shape.set_f(extractor.fortran_output()));
    extractor.extract(element, indices, &mut out.view_mut());
    out
}

/// Check that `extractor` writes its features into views of rows and columns of
/// matrices in both memory orders. The cells around a view keep their values.
#[allow(dead_code)]
pub fn assert_writes_into_any_view<E: Element>(
    name: &str,
    extractor: &impl Extractor<E>,
    element: &E,
    indices: &[usize],
) {
    let features = features(extractor, element, indices);
    let (n, width) = features.dim();
    // The shape of the matrix, the first row of the view, the step between its rows
    // and its first column.
    let views = [
        ("all of it", (n, width), 0, 1, 0),
        ("some rows", (n + 4, width), 2, 1, 0),
        ("some columns", (n, width + 5), 0, 1, 3),
        ("some rows and columns", (n + 4, width + 5), 2, 1, 3),
        ("every second row", (2 * n, width), 0, 2, 0),
    ];
    for order in ["C", "F"] {
        for (part, shape, row, step, column) in views {
            let view = s![row..row + n * step as usize; step, column..column + width];
            let mut matrix = Array2::from_elem(shape.set_f(order == "F"), -1.0);
            let mut expected = matrix.clone();
            expected.slice_mut(view).assign(&features);
            extractor.extract(element, indices, &mut matrix.slice_mut(view));
            assert_eq!(matrix, expected, "{name}, {part} in {order} order");
        }
    }
}

/// Extractors for any element with `timestamps` rows, which read three points
/// with random coordinates: raw and windowed kernels of scalars and of vectors,
/// in the memory orders that each of them supports.
#[allow(dead_code)]
pub fn point_extractors(timestamps: usize) -> Vec<(&'static str, KernelExtractor)> {
    let mut rng = StdRng::seed_from_u64(0);
    let points = Array3::from_shape_simple_fn((timestamps, 3, 2), || rng.gen_range(0.0..1.0));
    let sources = BTreeMap::from([("points".to_string(), Arc::new(points.into_dyn()))]);

    let vectors = ExprBuilder::<Point>::new("points", 3);
    let scalars = Arc::new(vectors.flatten().compile().expect("kernel"));
    let vectors = Arc::new(vectors.compile().expect("kernel"));
    let aggregations = vec![Aggregation::Mean, Aggregation::Max];
    let aggregator = Arc::new(WindowAggregator::new(3, aggregations, None).expect("aggregator"));
    let windowed = |kernel: &Arc<_>| {
        let windowed = WindowedKernel::new(Arc::clone(kernel), Arc::clone(&aggregator));
        ComputeKernel::Windowed(Arc::new(windowed))
    };
    let kernels = [
        ("raw", ComputeKernel::Raw(Arc::clone(&scalars)), None),
        (
            "raw vectors",
            ComputeKernel::Raw(Arc::clone(&vectors)),
            None,
        ),
        ("windowed", windowed(&scalars), Some(MemoryLayout::Fortran)),
        (
            "windowed vectors",
            windowed(&vectors),
            Some(MemoryLayout::Fortran),
        ),
        ("windowed C", windowed(&scalars), Some(MemoryLayout::C)),
        (
            "windowed vectors C",
            windowed(&vectors),
            Some(MemoryLayout::C),
        ),
    ];
    let extractor = |(name, kernel, layout)| {
        let sources = Some(sources.clone());
        let extractor = KernelExtractor::new(kernel, BTreeMap::new(), sources, None, layout);
        (name, extractor.expect("extractor"))
    };
    kernels.into_iter().map(extractor).collect()
}
