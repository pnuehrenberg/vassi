use std::borrow::Cow;
use std::sync::Arc;

use columnar_store::{
    CategoricalDtype, CollectionView, ColumnBuffer, ColumnSlice, Scalar, TypedKey,
};
use ndarray::IxDyn;
use tabular_intervals::{ColumnDefaults, Integer, IntervalTable};

use crate::category_config::CategoryConfig;
use crate::error::{Error, Result};
use crate::sample_description::SampleDescription;
use crate::split_indices::cumulative_offsets;

/// What the timestamps between the annotated intervals are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gaps {
    /// Background: nothing else happens in them.
    Background,
    /// Unlabeled: nothing is known about them.
    Unlabeled,
}

/// Name of the entry that marks an unlabeled sample. The NUL character keeps it
/// apart from the names of categories.
const UNLABELED: &str = "\0unlabeled";

/// The element type of a column of labels and the code of its gaps.
pub(crate) struct LabelEncoding {
    dtype: Arc<CategoricalDtype>,
    gap_code: u8,
}

impl LabelEncoding {
    /// Fails for unlabeled gaps next to 256 categories, which leave no code for
    /// them.
    pub(crate) fn new(category_config: &CategoryConfig, gaps: Gaps) -> Result<Self> {
        let categories = category_config.categories();
        match gaps {
            Gaps::Background => Ok(Self {
                dtype: Arc::clone(category_config.dtype()),
                gap_code: category_config.background_code()?,
            }),
            Gaps::Unlabeled => {
                let gap_code = u8::try_from(categories.len()).map_err(|_| {
                    Error::TooManyCategoriesForUnlabeled {
                        count: categories.len(),
                    }
                })?;
                let mut entries = categories.to_vec();
                entries.push(UNLABELED.to_string());
                Ok(Self {
                    dtype: Arc::new(CategoricalDtype::new(entries)?),
                    gap_code,
                })
            }
        }
    }

    pub(crate) fn dtype(&self) -> &Arc<CategoricalDtype> {
        &self.dtype
    }

    /// The value of the "category" column in a gap.
    pub(crate) fn defaults(&self) -> ColumnDefaults {
        ColumnDefaults::new().with_default(
            "category",
            Scalar::Categorical {
                code: self.gap_code,
                dtype: Arc::clone(&self.dtype),
            },
        )
    }

    /// `table` with its "category" column in this element type. The codes of the
    /// column stay.
    pub(crate) fn encode<'t>(
        &self,
        table: &'t IntervalTable<Integer>,
    ) -> Result<Cow<'t, IntervalTable<Integer>>> {
        let key = TypedKey::<CategoricalDtype>::new("category");
        let column = table.column(&key)?;
        if *column.dtype() == *self.dtype {
            return Ok(Cow::Borrowed(table));
        }
        let category = ColumnBuffer::from_vec(column.codes_to_vec()?)
            .into_categorical_column(IxDyn(&[table.len()]), Arc::clone(&self.dtype))?;
        let others: Vec<&str> = table
            .view()
            .schema()
            .keys
            .iter()
            .map(|key| key.as_str())
            .filter(|name| !matches!(*name, "start" | "stop" | "category"))
            .collect();
        let table = table
            .select_metadata_columns(&others)?
            .with_column("category", category)?;
        Ok(Cow::Owned(table))
    }
}

/// The labels of an annotated element or container, one per sample.
///
/// A sample has a category of the configuration, or it is unlabeled: nothing
/// is known about it. Only sparse labels can hold unlabeled samples.
#[derive(Clone)]
pub struct Labels<'a> {
    column: ColumnSlice<'a, CategoricalDtype>,
    /// The code of an unlabeled sample in `column`, for sparse labels.
    unlabeled: Option<u8>,
}

impl<'a> Labels<'a> {
    /// Read the labels of an annotated container from its `metadata`.
    ///
    /// The element type of a sparse column has one entry more than
    /// `category_config`. That last entry marks an unlabeled sample.
    pub(crate) fn from_metadata(
        metadata: &'a CollectionView,
        category_config: &CategoryConfig,
    ) -> Self {
        let column = y_from_metadata(metadata);
        let n_categories = category_config.dtype().len();
        let unlabeled = (column.dtype().len() == n_categories + 1).then_some(n_categories as u8);
        Self { column, unlabeled }
    }

    pub fn len(&self) -> usize {
        self.column.len()
    }

    pub fn is_empty(&self) -> bool {
        self.column.is_empty()
    }

    /// Whether these labels can hold unlabeled samples. A selection of sparse
    /// labels is sparse even if every sample in it has a category.
    pub fn is_sparse(&self) -> bool {
        self.unlabeled.is_some()
    }

    /// The category code of one sample, `None` if it is unlabeled or out of
    /// range.
    pub fn code(&self, index: usize) -> Option<u8> {
        self.column
            .code(index)
            .filter(|&code| Some(code) != self.unlabeled)
    }

    /// The category code of every sample in order, `None` for an unlabeled one.
    pub fn codes(&self) -> impl Iterator<Item = Option<u8>> + '_ {
        (0..self.len()).map(|index| self.code(index))
    }

    /// The code of every sample, and the code of the unlabeled ones for sparse
    /// labels.
    pub(crate) fn codes_to_vec(&self) -> Result<(Vec<u8>, Option<u8>)> {
        Ok((self.column.codes_to_vec()?, self.unlabeled))
    }

    /// As [`codes_to_vec`](Self::codes_to_vec), for some samples.
    pub(crate) fn codes_at(&self, rows: &[usize]) -> (Vec<u8>, Option<u8>) {
        let code = |&row| self.column.code(row).expect("row in range");
        (rows.iter().map(code).collect(), self.unlabeled)
    }

    /// The runs of equal labels, as in
    /// [`SampleDescription::from_categorical_column`]. A run of unlabeled samples
    /// has no category.
    pub(crate) fn describe(&self, boundaries: Option<&[usize]>) -> SampleDescription {
        let description = SampleDescription::from_categorical_column(&self.column, boundaries);
        match self.unlabeled {
            Some(unlabeled) => {
                description.with_codes(|code| Some(code).filter(|&c| c != unlabeled))
            }
            None => description,
        }
    }

    /// [`describe`](Self::describe) with a break at every element. `sizes` holds
    /// the number of samples of each.
    pub(crate) fn describe_elements(&self, sizes: &[usize]) -> SampleDescription {
        self.describe(Some(&cumulative_offsets(sizes)))
    }
}

/// `code` as a float, NaN if it is the code of an unlabeled sample.
pub(crate) fn code_or_nan(code: u8, unlabeled: Option<u8>) -> f32 {
    if Some(code) == unlabeled {
        f32::NAN
    } else {
        f32::from(code)
    }
}

fn y_from_metadata(metadata: &CollectionView) -> ColumnSlice<'_, CategoricalDtype> {
    metadata
        .column(&TypedKey::<CategoricalDtype>::new("y"))
        .expect("metadata was built with a 'y' categorical column")
}
