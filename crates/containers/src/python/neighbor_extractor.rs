//! Python wrapper for `NeighborExtractor`.

use std::sync::Arc;

use columnar_store::DiscreteDType;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::any_extractor::AnyExtractor;
use crate::group_metrics::KeypointSource;
use crate::neighbor_extractor::NeighborExtractor;

use super::conversions::at_least_one;
use super::distance_matrix::keypoint_sources;
use super::extractor::{
    ExtractorDefinition, IdTypes, NameLimits, PyBaseExtractor, extractor_definition,
};

struct NeighborDefinition {
    /// Computes the features toward one neighbor.
    pair: Arc<dyn ExtractorDefinition>,
    keypoints: KeypointSource,
    keypoints_other: Option<KeypointSource>,
    k: usize,
}

impl ExtractorDefinition for NeighborDefinition {
    fn num_features(&self) -> usize {
        self.k * self.pair.num_features()
    }

    fn names(&self, limits: NameLimits) -> PyResult<Vec<String>> {
        let features = self.pair.names(limits)?;
        let toward = |rank| {
            let features = features.iter();
            features.map(move |feature| format!("neighbor {rank}: {feature}"))
        };
        Ok((0..self.k).flat_map(toward).collect())
    }

    /// Leaves out the recipient, which can be another one for each dyad of an actor.
    fn reads_recipient(&self) -> bool {
        true
    }

    fn build(&self, py: Python<'_>, ids: Option<IdTypes<'_>>) -> PyResult<AnyExtractor> {
        let extractor = NeighborExtractor::new(
            self.pair.build(py, ids)?,
            self.keypoints.clone(),
            self.keypoints_other.clone(),
            self.k,
        );
        // Only the elements of a dataset have a group id, which errors write by its type.
        let group = ids.and_then(|ids| ids.group);
        let extractor = extractor.with_group_dtype(group.unwrap_or(&DiscreteDType::I64).clone());
        Ok(AnyExtractor::Neighbors(extractor))
    }
}

//  @pyi-doc:NeighborExtractor:python/vassi/containers/sampling/__init__.pyi
/// Features of an actor toward its nearest neighbors.
#[pyclass(name = "NeighborExtractor", module = "vassi.containers.sampling", extends = PyBaseExtractor, frozen)]
pub struct PyNeighborExtractor {
    definition: Arc<NeighborDefinition>,
}

#[pymethods]
impl PyNeighborExtractor {
    //  @pyi-doc:NeighborExtractor.__init__:python/vassi/containers/sampling/__init__.pyi
    /// Choose the features and the distances by which the neighbors are ranked.
    #[new]
    #[pyo3(signature = (extractor, *, keypoint_key, keypoint_key_other=None, k))]
    fn __new__(
        extractor: &Bound<'_, PyAny>,
        keypoint_key: &Bound<'_, PyAny>,
        keypoint_key_other: Option<&Bound<'_, PyAny>>,
        k: i64,
    ) -> PyResult<(Self, PyBaseExtractor)> {
        let pair = extractor_definition("extractor", extractor)?;
        if !pair.reads_recipient() {
            return Err(PyValueError::new_err(
                "the extractor reads no data of the recipient, and the columns of all neighbors \
                 would be equal. Map a column in recipient_sources",
            ));
        }
        let (keypoints, keypoints_other) = keypoint_sources(keypoint_key, keypoint_key_other)?;
        let definition = Arc::new(NeighborDefinition {
            pair,
            keypoints,
            keypoints_other,
            k: at_least_one("k", k)?,
        });
        let base = PyBaseExtractor::new(Arc::clone(&definition) as _);
        Ok((Self { definition }, base))
    }

    fn __repr__(&self) -> String {
        format!(
            "NeighborExtractor(num_features={}, k={})",
            self.definition.num_features(),
            self.definition.k
        )
    }
}
