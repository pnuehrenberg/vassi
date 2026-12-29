use std::sync::Arc;

use columnar_store::ColumnBuffer;
use tabular_intervals::{Bounds, Integer, IntervalTable};
use trajectory::{Quantized, TrajectoryView};

use crate::annotation::annotate::{
    dense_codes_into, impl_with_annotations, validate_category_dtype, validate_no_unused_columns,
};
use crate::annotation::labels::{Gaps, LabelEncoding, Labels};
use crate::annotation::state::{Annotated, AnnotationState};
use crate::annotation::traits::HasAnnotations;
use crate::category_config::CategoryConfig;
use crate::element::{Dyad, Element, HasMetadataExt, Individual};
use crate::error::Result;
use crate::observations::{Observations, densify_error};
use crate::prediction::{PredictionState, metadata_with_codes};
use crate::sample_description::{Describable, SampleDescription};

macro_rules! impl_has_annotations {
    ($ty:ident) => {
        impl<P: PredictionState> HasAnnotations for $ty<Annotated, P> {
            fn category_config(&self) -> &Arc<CategoryConfig> {
                &self.annotation_config
            }
            fn y(&self) -> Labels<'_> {
                Labels::from_metadata(self.metadata(), &self.annotation_config)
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
    };
}

impl_has_annotations!(Individual);
impl_has_annotations!(Dyad);

/// Write the category code of every timestamp of one element to `buf`. An error calls
/// it `element`.
fn annotate_element(
    element: &str,
    trajectory: &TrajectoryView<Quantized>,
    raw_observations: &IntervalTable<Integer>,
    category_config: &CategoryConfig,
    encoding: &LabelEncoding,
    buf: &mut ColumnBuffer<u8>,
) -> Result<()> {
    validate_category_dtype(raw_observations, category_config)?;
    validate_no_unused_columns(raw_observations, &[])?;
    let raw_observations = encoding.encode(raw_observations)?;
    let defaults = encoding.defaults();

    let densified = if trajectory.is_empty() {
        // Densifying no rows still checks the columns of the table.
        raw_observations
            .select_indices(&[])?
            .densify(&[], None, &defaults)?
    } else {
        let bounds = Bounds::Uniform(trajectory.start_timestamp(), trajectory.end_timestamp());
        raw_observations
            .densify(&[], Some(bounds), &defaults)
            .map_err(|error| densify_error(error, element))?
    };

    debug_assert_eq!(
        Observations::from_table_unchecked(densified.clone()).total_duration(),
        trajectory.len(),
        "the densified table covers each timestamp of the trajectory once"
    );

    dense_codes_into(&densified, buf)
}

impl_with_annotations!(Individual<A, P> => Individual<Annotated, P>);

impl<A: AnnotationState, P: PredictionState> Individual<A, P> {
    /// Label this individual by a table of intervals, which are clipped to its
    /// timestamps. `gaps` says what the timestamps between them are. Earlier
    /// labels are replaced.
    pub fn with_annotations_and_gaps(
        &self,
        raw_observations: &IntervalTable<Integer>,
        category_config: Arc<CategoryConfig>,
        gaps: Gaps,
    ) -> Result<Individual<Annotated, P>> {
        let encoding = LabelEncoding::new(&category_config, gaps)?;
        let mut buf = self.buffer::<u8>(&[])?;
        annotate_element(
            "the individual",
            self.trajectory(),
            raw_observations,
            &category_config,
            &encoding,
            &mut buf,
        )?;
        let metadata = metadata_with_codes(self, "y", buf, encoding.dtype())?;
        Ok(self.with_state(metadata, category_config, self.prediction_config.clone()))
    }
}

impl_with_annotations!(Dyad<A, P> => Dyad<Annotated, P>);

impl<A: AnnotationState, P: PredictionState> Dyad<A, P> {
    /// Label this dyad by a table of intervals, which are clipped to its
    /// timestamps. `gaps` says what the timestamps between them are. Earlier
    /// labels are replaced.
    pub fn with_annotations_and_gaps(
        &self,
        raw_observations: &IntervalTable<Integer>,
        category_config: Arc<CategoryConfig>,
        gaps: Gaps,
    ) -> Result<Dyad<Annotated, P>> {
        let encoding = LabelEncoding::new(&category_config, gaps)?;
        let mut buf = self.buffer::<u8>(&[])?;
        annotate_element(
            "the dyad",
            self.trajectory(),
            raw_observations,
            &category_config,
            &encoding,
            &mut buf,
        )?;
        let metadata = metadata_with_codes(self, "y", buf, encoding.dtype())?;
        Ok(self.with_state(metadata, category_config, self.prediction_config.clone()))
    }
}

macro_rules! impl_describable_annotated {
    ($ty:ident) => {
        impl<P: PredictionState> Describable for $ty<Annotated, P> {
            fn describe(&self) -> SampleDescription {
                self.y().describe(None)
            }
        }
    };
}

impl_describable_annotated!(Individual);
impl_describable_annotated!(Dyad);
