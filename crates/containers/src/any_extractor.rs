//! An extractor of a kind that is known only at run time.

use ndarray::ArrayViewMut2;

use crate::Id;
use crate::combined_extractor::CombinedExtractor;
use crate::element::{Element, KeyedElement};
use crate::error::Result;
use crate::extractor::Extractor;
use crate::kernel_extractor::KernelExtractor;
use crate::neighbor_extractor::NeighborExtractor;

pub enum AnyExtractor {
    Kernel(KernelExtractor),
    Neighbors(NeighborExtractor),
    Combined(CombinedExtractor),
}

impl AnyExtractor {
    fn inner<E: Element>(&self) -> &dyn Extractor<E>
    where
        KernelExtractor: Extractor<E>,
    {
        match self {
            Self::Kernel(extractor) => extractor,
            Self::Neighbors(extractor) => extractor,
            Self::Combined(extractor) => extractor,
        }
    }
}

impl<E: Element> Extractor<E> for AnyExtractor
where
    KernelExtractor: Extractor<E>,
{
    fn num_features(&self) -> usize {
        self.inner::<E>().num_features()
    }

    fn fortran_output(&self) -> bool {
        self.inner::<E>().fortran_output()
    }

    fn extract(&self, element: &E, indices: &[usize], out: &mut ArrayViewMut2<'_, f64>) {
        self.inner().extract(element, indices, out);
    }

    fn validate_keyed(&self, keyed: &[KeyedElement<'_, E>]) -> Result<()> {
        self.inner().validate_keyed(keyed)
    }

    fn validate_element(&self, element: &E) -> Result<()> {
        self.inner().validate_element(element)
    }

    fn extract_keyed(
        &self,
        element: &E,
        key: &E::Key,
        group_id: Option<&Id>,
        indices: &[usize],
        out: &mut ArrayViewMut2<'_, f64>,
    ) {
        self.inner()
            .extract_keyed(element, key, group_id, indices, out);
    }
}
