use std::collections::BTreeMap;
use std::sync::Arc;

use ndarray::{ArcArray2, Array2, ArrayView2, ArrayViewD, ArrayViewMut2, Axis, Ix2, IxDyn, s};

use crate::annotation::AnnotationState;
use crate::category_config::CategoryConfig;
use crate::dataset::Dataset;
use crate::element::{Container, Dyad, Element, HasMetadata, HasMetadataExt, Individual};
use crate::error::{Error, PREDICT_PROBA_RESULT, Result};
use crate::extractor::{ExtractFn, Extractor, element_extractions};
use crate::group::Group;

use columnar_store::{
    CategoricalDtype, CollectionView, Column, ColumnBuffer, ColumnKey, ColumnShape, ColumnWriter,
    DType, DataStore,
};

use postural_features::window::{Aggregation, WindowAggregator};

use super::discretize::{discretize_into, encode_thresholds, y_proba_from_metadata};
use super::{HasPredictions, Predicted};

pub(crate) fn build_aggregator(window_size: usize, mode: Aggregation) -> Result<WindowAggregator> {
    Ok(WindowAggregator::new(window_size, vec![mode], None)?)
}

/// Add or replace a column in the store.
pub(crate) fn upsert_column(
    store: &DataStore,
    key: &str,
    col: Column,
    dtype: DType,
    col_shape: ColumnShape,
) -> Result<DataStore> {
    let column_key = ColumnKey::new(key);
    if store.schema().dtype_for(&column_key).is_ok() {
        Ok(store.with_replaced_column(key, col)?)
    } else {
        let new_schema = Arc::new(store.schema().column(key, dtype, col_shape)?);
        Ok(store.with_schema(new_schema)?.with_column(key, col)?)
    }
}

/// Set one column in the metadata of `container` and drop the columns
/// `outdated`.
///
/// A column that is both set and outdated may change its element type and shape.
fn metadata_with_column(
    container: &impl HasMetadataExt,
    outdated: &[&str],
    key: &str,
    col: Column,
    dtype: DType,
    col_shape: ColumnShape,
) -> Result<CollectionView> {
    let store = container.owned_store()?;
    let keep: Vec<ColumnKey> = store
        .schema()
        .keys
        .iter()
        .filter(|key| !outdated.contains(&key.as_str()))
        .cloned()
        .collect();
    let store = upsert_column(&*store.select_columns(&keep)?, key, col, dtype, col_shape)?;
    Ok(CollectionView::new(Arc::new(store)))
}

/// Add or replace a scalar categorical column in the metadata of `container`,
/// from one category code per sample.
pub(crate) fn metadata_with_codes(
    container: &impl HasMetadataExt,
    key: &str,
    codes: ColumnBuffer<u8>,
    dtype: &Arc<CategoricalDtype>,
) -> Result<CollectionView> {
    let col =
        codes.into_categorical_column(IxDyn(&[container.num_samples()]), Arc::clone(dtype))?;
    metadata_with_column(
        container,
        &[key],
        key,
        col,
        DType::Categorical(Arc::clone(dtype)),
        ColumnShape::Scalar,
    )
}

/// The buffer of a probability matrix of the caller, for `num_samples` rows.
///
/// Refuses another shape, and values that are negative, infinite or NaN. Smoothed
/// probabilities do not pass through here: a filter can give values below 0.
pub(crate) fn proba_from_caller(
    y_proba: ArcArray2<f64>,
    num_samples: usize,
    category_config: &CategoryConfig,
) -> Result<ColumnBuffer<f64>> {
    let categories = category_config.categories();
    if y_proba.shape() != [num_samples, categories.len()] {
        return Err(Error::PredictionShapeMismatch {
            matrix: "y_proba",
            expected_rows: num_samples,
            expected_cols: categories.len(),
            got_shape: y_proba.shape().to_vec(),
        });
    }
    let is_refused = |p: f64| p < 0.0 || !p.is_finite();
    if let Some((row, column)) = first_cell(y_proba.view().into_dyn(), is_refused) {
        return Err(Error::InvalidProbability {
            value: y_proba[[row, column]],
            row,
            category: categories[column].clone(),
        });
    }
    Ok(ColumnBuffer::from_arc_array(y_proba)?)
}

/// The row and the column of the first probability that `is_refused` matches.
fn first_cell(
    y_proba: ArrayViewD<'_, f64>,
    is_refused: impl Fn(f64) -> bool,
) -> Option<(usize, usize)> {
    let cell = y_proba.iter().position(|&value| is_refused(value))?;
    let n_categories = y_proba.shape()[1];
    Some((cell / n_categories, cell % n_categories))
}

/// Set the probabilities in the metadata of `container`, from one row per
/// sample and one column per category.
///
/// The categories may differ from those of the current probabilities. `y_pred`
/// is dropped: its categories belong to the replaced probabilities.
///
/// Every way to predictions ends here. NaN is refused, as no category wins or
/// loses against it.
pub(crate) fn metadata_with_proba(
    container: &impl HasMetadataExt,
    proba: ColumnBuffer<f64>,
    category_config: &CategoryConfig,
) -> Result<CollectionView> {
    let categories = category_config.categories();
    let n_categories = categories.len();
    let col = proba.into_column(IxDyn(&[container.num_samples(), n_categories]))?;
    let metadata = metadata_with_column(
        container,
        &["y_proba", "y_pred"],
        "y_proba",
        col,
        DType::F64,
        ColumnShape::Fixed(vec![n_categories]),
    )?;
    let y_proba = y_proba_from_metadata(&metadata);
    if let Some((row, column)) = first_cell(y_proba.to_array().view(), f64::is_nan) {
        let category = categories[column].clone();
        return Err(Error::NanProbability { row, category });
    }
    Ok(metadata)
}

/// Smooth the probabilities of one element. A window does not reach into the next
/// one.
pub(crate) fn smooth_into(
    y_proba: &ndarray::ArrayView2<'_, f64>,
    aggregator: &postural_features::window::WindowAggregator,
    output: &mut ndarray::ArrayViewMut2<'_, f64>,
) -> Result<()> {
    debug_assert!(y_proba.is_standard_layout());
    Ok(aggregator.aggregate_2d_into(y_proba, None, output)?)
}

/// The metadata of `container` with new predicted labels.
pub(crate) fn discretize_container<C>(
    container: &C,
    thresholds: Option<&BTreeMap<String, f64>>,
) -> Result<CollectionView>
where
    C::Elem: HasPredictions,
    C: HasPredictions + HasMetadataExt + Container,
{
    let coded = encode_thresholds(thresholds, container.prediction_category_config())?;
    let bg = container
        .prediction_category_config()
        .background_code()
        .expect("CategoryConfig::new guarantees background");
    let mut buf = container.buffer::<u8>(&[])?;
    for elem in container.elements() {
        let y_proba_col = elem.y_proba();
        let y_proba_cow = y_proba_col.to_array();
        let y_proba_2d = y_proba_cow
            .view()
            .into_dimensionality::<Ix2>()
            .expect("y_proba is 2D");
        discretize_into(y_proba_2d, bg, coded.as_ref(), &mut buf)?;
    }
    let dtype = container.prediction_category_config().dtype();
    metadata_with_codes(container, "y_pred", buf, dtype)
}

/// The metadata of `container` with probabilities smoothed by `aggregator`.
pub(crate) fn smooth_container<C>(
    container: &C,
    aggregator: &WindowAggregator,
) -> Result<CollectionView>
where
    C::Elem: HasPredictions,
    C: HasPredictions + HasMetadataExt + Container,
{
    let n_categories = container.prediction_category_config().dtype().len();
    debug_assert_eq!(
        aggregator.num_output_features(n_categories),
        n_categories,
        "smooth requires exactly 1 aggregation and no slices"
    );
    let mut buf = container.buffer::<f64>(&[n_categories])?;
    {
        let slice = buf.as_mut_slice()?;
        let mut remaining =
            ndarray::ArrayViewMut2::from_shape((container.num_samples(), n_categories), slice)
                .expect("shape matches capacity");
        for elem in container.elements() {
            let n = elem.num_samples();
            let (mut elem_view, rest) = remaining.split_at(Axis(0), n);
            let y_proba_col = elem.y_proba();
            let y_proba_cow = y_proba_col.to_array();
            let y_proba_2d = y_proba_cow
                .view()
                .into_dimensionality::<Ix2>()
                .expect("y_proba is 2D");
            smooth_into(&y_proba_2d, aggregator, &mut elem_view)?;
            remaining = rest;
        }
    }
    metadata_with_proba(container, buf, container.prediction_category_config())
}

/// The metadata of `container` with probabilities smoothed by `per_column`. It
/// gets the element index, the category index, the input and the output column.
pub(crate) fn smooth_with_container<C, F>(
    container: &C,
    mut per_column: F,
) -> Result<CollectionView>
where
    C: HasPredictions + HasMetadataExt + Container,
    C::Elem: HasPredictions,
    F: FnMut(
        usize,
        usize,
        ndarray::ArrayView1<'_, f64>,
        ndarray::ArrayViewMut1<'_, f64>,
    ) -> Result<()>,
{
    let n_categories = container.prediction_category_config().dtype().len();
    let mut buf = container.buffer::<f64>(&[n_categories])?;
    {
        let slice = buf.as_mut_slice()?;
        let mut remaining =
            ndarray::ArrayViewMut2::from_shape((container.num_samples(), n_categories), slice)
                .expect("shape matches capacity");

        for (elem_idx, elem) in container.elements().iter().enumerate() {
            let n = elem.num_samples();
            if n == 0 {
                continue;
            }
            let (mut elem_view, rest) = remaining.split_at(Axis(0), n);

            let y_proba_col = elem.y_proba();
            let y_proba_cow = y_proba_col.to_array();
            let input_view = y_proba_cow
                .view()
                .into_dimensionality::<Ix2>()
                .expect("y_proba is 2D");

            for j in 0..n_categories {
                let input_col = input_view.column(j);
                let output_col = elem_view.column_mut(j);
                per_column(elem_idx, j, input_col, output_col)?;
            }

            remaining = rest;
        }
    }

    metadata_with_proba(container, buf, container.prediction_category_config())
}

/// An element whose metadata can be replaced under the same trajectories and
/// category configurations.
pub(crate) trait PredictedElement: Element + HasPredictions {
    /// This element over `metadata`, with every cache empty.
    fn with_metadata(&self, metadata: CollectionView) -> Self;
}

/// Rebuild a predicted container or element from metadata with new predictions.
pub(crate) fn rebuild_predicted<C>(container: &C, metadata: CollectionView) -> Result<C>
where
    C: Container<
        Rebuilt<<C as Container>::Elem, <C as Container>::Ann, <C as Container>::Pred> = C,
    >,
    C::Elem: PredictedElement,
{
    container.rebuild::<C::Elem, C::Ann, C::Pred>(
        metadata,
        container.annotation_config().clone(),
        container.prediction_config().clone(),
        &mut |elem, metadata| elem.with_metadata(metadata),
    )
}

/// Implement the post-processing methods on one predicted type.
macro_rules! impl_postprocessing_methods {
    ($ty:ty) => {
        impl<A: AnnotationState> $ty {
            /// Predict the most probable category of each sample, with an
            /// optional minimum probability by category.
            pub fn discretize(&self, thresholds: Option<&BTreeMap<String, f64>>) -> Result<Self> {
                rebuild_predicted(self, discretize_container(self, thresholds)?)
            }

            /// Smooth the probabilities within each element. This drops the
            /// predicted labels.
            pub fn smooth(&self, window_size: usize, mode: Aggregation) -> Result<Self> {
                let aggregator = build_aggregator(window_size, mode)?;
                rebuild_predicted(self, smooth_container(self, &aggregator)?)
            }

            /// Smooth the probabilities with a function of the element index,
            /// the category index, the input and the output column. This drops
            /// the predicted labels.
            pub fn smooth_with<F>(&self, per_column: F) -> Result<Self>
            where
                F: FnMut(
                    usize,
                    usize,
                    ndarray::ArrayView1<'_, f64>,
                    ndarray::ArrayViewMut1<'_, f64>,
                ) -> Result<()>,
            {
                rebuild_predicted(self, smooth_with_container(self, per_column)?)
            }
        }
    };
}
impl_postprocessing_methods!(Individual<A, Predicted>);
impl_postprocessing_methods!(Dyad<A, Predicted>);
impl_postprocessing_methods!(Group<Individual<A, Predicted>, A, Predicted>);
impl_postprocessing_methods!(Group<Dyad<A, Predicted>, A, Predicted>);
impl_postprocessing_methods!(Dataset<Individual<A, Predicted>, A, Predicted>);
impl_postprocessing_methods!(Dataset<Dyad<A, Predicted>, A, Predicted>);

/// The probabilities that `model` gives for the features of each element.
pub(crate) fn extract_and_predict<C, M>(
    container: &C,
    model: &M,
    extractor: &dyn Extractor<C::Elem>,
    n_categories: usize,
) -> Result<ColumnBuffer<f64>>
where
    C: Container + HasMetadataExt,
    M: crate::model::Model,
{
    if !model.is_fitted() {
        return Err(Error::NotFitted);
    }
    let block = ProbaBlock {
        target: None,
        n_categories,
    };
    let buffers = predict_elements(container, extractor, &[block], |_, x| {
        Ok(vec![model.predict_proba(x)?])
    })?;
    Ok(single(buffers))
}

/// The probabilities of one target: one column per category.
pub(crate) struct ProbaBlock<'a> {
    /// The target that an error names.
    pub target: Option<&'a str>,
    pub n_categories: usize,
}

/// One block per target, with the categories of its configuration.
pub(crate) fn proba_blocks<'a>(
    names: &[Option<&'a str>],
    configs: &[Arc<CategoryConfig>],
) -> Vec<ProbaBlock<'a>> {
    debug_assert_eq!(names.len(), configs.len());
    let targets = names.iter().zip(configs);
    let block = |(&target, config): (&Option<&'a str>, &Arc<CategoryConfig>)| ProbaBlock {
        target,
        n_categories: config.dtype().len(),
    };
    targets.map(block).collect()
}

/// The only entry of a list by target that was made for one target.
pub(crate) fn single<T>(by_target: Vec<T>) -> T {
    let mut values = by_target.into_iter();
    values.next().expect("one entry per target")
}

/// Extract features per element and fill one buffer per block.
///
/// `predict_proba` receives the position of the element in container order and
/// its features, and returns one matrix per block. A matrix with anything but
/// one row per sample and one column per category is refused.
pub(crate) fn predict_elements<C>(
    container: &C,
    extractor: &dyn Extractor<C::Elem>,
    blocks: &[ProbaBlock<'_>],
    predict_proba: impl Fn(usize, ArrayView2<'_, f64>) -> Result<Vec<Array2<f64>>>,
) -> Result<Vec<ColumnBuffer<f64>>>
where
    C: Container + HasMetadataExt,
{
    let n_features = extractor.num_features();
    let items = element_extractions(container, extractor)?;

    let mut buffers = blocks
        .iter()
        .map(|block| container.buffer::<f64>(&[block.n_categories]))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let outputs = blocks
        .iter()
        .zip(&mut buffers)
        .map(|(block, buffer)| {
            let shape = (container.num_samples(), block.n_categories);
            Ok(ArrayViewMut2::from_shape(shape, buffer.as_mut_slice()?)
                .expect("shape matches capacity"))
        })
        .collect::<Result<_>>()?;
    predict_with_extraction(&items, n_features, blocks, predict_proba, outputs)?;
    Ok(buffers)
}

/// Fill the outputs, one per block, from items of `(num_samples, extract)`.
///
/// Items without samples are skipped: a classifier may refuse an input without
/// rows.
fn predict_with_extraction(
    items: &[(usize, ExtractFn<'_>)],
    n_features: usize,
    blocks: &[ProbaBlock<'_>],
    predict_proba: impl Fn(usize, ArrayView2<'_, f64>) -> Result<Vec<Array2<f64>>>,
    mut outputs: Vec<ArrayViewMut2<'_, f64>>,
) -> Result<()> {
    let mut first_row = 0;
    for (i, (n, extract)) in items.iter().enumerate().filter(|(_, (n, _))| *n > 0) {
        let mut x = Array2::<f64>::zeros((*n, n_features));
        let indices: Vec<usize> = (0..*n).collect();
        extract(&indices, &mut x.view_mut());
        let probas = predict_proba(i, x.view())?;
        if probas.len() != blocks.len() {
            return Err(Error::PredictionCountMismatch {
                targets: blocks.len(),
                matrices: probas.len(),
            });
        }
        let rows = first_row..first_row + n;
        for ((block, proba), output) in blocks.iter().zip(&probas).zip(&mut outputs) {
            if proba.dim() != (*n, block.n_categories) {
                let error = Error::PredictionShapeMismatch {
                    matrix: PREDICT_PROBA_RESULT,
                    expected_rows: *n,
                    expected_cols: block.n_categories,
                    got_shape: proba.shape().to_vec(),
                };
                return Err(error.in_optional_target(block.target));
            }
            output.slice_mut(s![rows.clone(), ..]).assign(proba);
        }
        first_row = rows.end;
    }
    Ok(())
}

/// `container` with these probabilities as its predictions.
pub(crate) fn predict_and_rebuild<C, E2>(
    container: &C,
    proba_buf: ColumnBuffer<f64>,
    category_config: Arc<CategoryConfig>,
    mut build_element: impl FnMut(&C::Elem, CollectionView) -> E2,
) -> Result<C::Rebuilt<E2, C::Ann, Predicted>>
where
    C: Container + HasMetadataExt,
    E2: crate::element::Element<Key = <C::Elem as crate::element::Element>::Key>,
{
    let metadata = metadata_with_proba(container, proba_buf, &category_config)?;
    container.rebuild(
        metadata,
        container.annotation_config().clone(),
        category_config,
        &mut build_element,
    )
}
