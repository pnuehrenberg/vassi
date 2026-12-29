//! Python wrapper for `CombinedExtractor`.

use std::sync::Arc;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::any_extractor::AnyExtractor;
use crate::combined_extractor::CombinedExtractor;

use super::conversions::named_items;
use super::errors::name_extractor;
use super::extractor::{
    ExtractorDefinition, IdTypes, NameLimits, PyBaseExtractor, extractor_definition,
};

struct CombinedDefinition {
    extractors: Vec<(String, Arc<dyn ExtractorDefinition>)>,
}

impl ExtractorDefinition for CombinedDefinition {
    fn num_features(&self) -> usize {
        self.extractors.iter().map(|(_, e)| e.num_features()).sum()
    }

    fn names(&self, limits: NameLimits) -> PyResult<Vec<String>> {
        let mut names = Vec::with_capacity(self.num_features());
        for (name, extractor) in &self.extractors {
            let features = extractor.names(limits)?.into_iter();
            names.extend(features.map(|feature| format!("{name}: {feature}")));
        }
        Ok(names)
    }

    fn reads_recipient(&self) -> bool {
        self.extractors.iter().any(|(_, e)| e.reads_recipient())
    }

    fn build(&self, py: Python<'_>, ids: Option<IdTypes<'_>>) -> PyResult<AnyExtractor> {
        let extractors = self.extractors.iter().map(|(name, extractor)| {
            let extractor = extractor.build(py, ids);
            let extractor = extractor.map_err(|error| name_extractor(py, name, error))?;
            Ok((name.clone(), extractor))
        });
        let extractors = extractors.collect::<PyResult<_>>()?;
        Ok(AnyExtractor::Combined(CombinedExtractor::new(extractors)))
    }
}

//  @pyi-doc:CombinedExtractor:python/vassi/containers/sampling/__init__.pyi
/// Several extractors with their columns side by side in one matrix.
#[pyclass(name = "CombinedExtractor", module = "vassi.containers.sampling", extends = PyBaseExtractor, frozen)]
pub struct PyCombinedExtractor {
    definition: Arc<CombinedDefinition>,
}

#[pymethods]
impl PyCombinedExtractor {
    #[new]
    fn __new__(extractors: &Bound<'_, PyAny>) -> PyResult<(Self, PyBaseExtractor)> {
        let items = named_items("extractors", "name", extractors)?;
        if items.is_empty() {
            return Err(PyValueError::new_err("extractors must not be empty"));
        }
        let extractors = items.into_iter().map(|(name, extractor)| {
            let definition = extractor_definition(&format!("extractors['{name}']"), &extractor)?;
            Ok((name, definition))
        });
        let extractors = extractors.collect::<PyResult<_>>()?;
        let definition = Arc::new(CombinedDefinition { extractors });
        let base = PyBaseExtractor::new(Arc::clone(&definition) as _);
        Ok((Self { definition }, base))
    }

    fn __repr__(&self) -> String {
        let extractors = self.definition.extractors.iter();
        let widths = extractors.map(|(name, e)| format!("'{name}': {}", e.num_features()));
        format!(
            "CombinedExtractor(num_features={}, extractors={{{}}})",
            self.definition.num_features(),
            widths.collect::<Vec<_>>().join(", ")
        )
    }
}
