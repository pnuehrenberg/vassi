//! Several extractors with their columns side by side.

use ndarray::{ArrayViewMut2, Axis};

use crate::Id;
use crate::any_extractor::AnyExtractor;
use crate::element::{Element, KeyedElement};
use crate::error::Result;
use crate::extractor::Extractor;
use crate::kernel_extractor::KernelExtractor;

pub struct CombinedExtractor {
    /// Each with the name that an error gives it.
    extractors: Vec<(String, AnyExtractor)>,
}

impl CombinedExtractor {
    /// The columns are in the order of `extractors`.
    pub fn new(extractors: Vec<(String, AnyExtractor)>) -> Self {
        Self { extractors }
    }

    /// Call `extract` with each extractor and its columns of `out`.
    fn extract_each<E: Element>(
        &self,
        out: &mut ArrayViewMut2<'_, f64>,
        extract: impl Fn(&AnyExtractor, &mut ArrayViewMut2<'_, f64>),
    ) where
        KernelExtractor: Extractor<E>,
    {
        let mut rest = out.view_mut();
        for (_, extractor) in &self.extractors {
            let width = Extractor::<E>::num_features(extractor);
            let (mut columns, others) = rest.split_at(Axis(1), width);
            extract(extractor, &mut columns);
            rest = others;
        }
    }

    fn validate_each(&self, validate: impl Fn(&AnyExtractor) -> Result<()>) -> Result<()> {
        for (name, extractor) in &self.extractors {
            validate(extractor).map_err(|error| error.in_extractor(name))?;
        }
        Ok(())
    }
}

impl<E: Element> Extractor<E> for CombinedExtractor
where
    KernelExtractor: Extractor<E>,
{
    fn num_features(&self) -> usize {
        let widths = self.extractors.iter();
        widths.map(|(_, e)| Extractor::<E>::num_features(e)).sum()
    }

    fn fortran_output(&self) -> bool {
        let mut extractors = self.extractors.iter();
        extractors.any(|(_, e)| Extractor::<E>::fortran_output(e))
    }

    fn extract(&self, element: &E, indices: &[usize], out: &mut ArrayViewMut2<'_, f64>) {
        self.extract_each::<E>(out, |extractor, columns| {
            extractor.extract(element, indices, columns);
        });
    }

    fn validate_keyed(&self, keyed: &[KeyedElement<'_, E>]) -> Result<()> {
        self.validate_each(|extractor| extractor.validate_keyed(keyed))
    }

    fn validate_element(&self, element: &E) -> Result<()> {
        self.validate_each(|extractor| extractor.validate_element(element))
    }

    fn extract_keyed(
        &self,
        element: &E,
        key: &E::Key,
        group_id: Option<&Id>,
        indices: &[usize],
        out: &mut ArrayViewMut2<'_, f64>,
    ) {
        self.extract_each::<E>(out, |extractor, columns| {
            extractor.extract_keyed(element, key, group_id, indices, columns);
        });
    }
}
