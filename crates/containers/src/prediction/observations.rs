use std::sync::Arc;

use crate::element::Container;
use crate::error::Result;
use crate::observations::Observations;
use crate::sample_timestamps::SampleTimestamps;

use super::HasPredictions;
use crate::error::Error;

pub(crate) fn container_to_predictions<C>(container: &C) -> Result<Observations>
where
    C: Container + HasPredictions,
{
    let y_pred = container.y_pred().ok_or(Error::NotDiscretized)?;
    let y_proba = container.y_proba();
    let pred_dtype = Arc::clone(container.prediction_category_config().dtype());

    let id = crate::observations::IdentityColumns::of(container);
    crate::observations::build_prediction_table(
        &y_pred,
        &y_proba,
        pred_dtype,
        &SampleTimestamps::of(container),
        &id,
    )
}
