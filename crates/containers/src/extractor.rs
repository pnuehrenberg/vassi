use ndarray::ArrayViewMut2;

use crate::Id;
use crate::element::{Element, ElementIterable, KeyedElement};
use crate::error::Result;

/// Computes features of container elements.
///
/// `extract` and `extract_keyed` may panic on elements that were not validated.
/// Call `validate_keyed` with the elements first. For an element without a key,
/// call `validate_keyed(&[])` and `validate_element`.
pub trait Extractor<E: Element> {
    fn num_features(&self) -> usize;

    /// Whether this extractor writes faster into a Fortran-ordered matrix.
    fn fortran_output(&self) -> bool {
        false
    }

    /// Write the features at the given timestamps of `element` to `out`, of shape
    /// `(indices.len(), num_features())`.
    ///
    /// `out` can be a view of some rows and columns of a larger matrix in either
    /// memory order, without reversed axes. Write every cell of the view.
    fn extract(&self, element: &E, indices: &[usize], out: &mut ArrayViewMut2<'_, f64>);

    /// Check that this extractor can read every element of `keyed`.
    fn validate_keyed(&self, _keyed: &[KeyedElement<'_, E>]) -> Result<()> {
        Ok(())
    }

    /// Check that this extractor can read an element without a key.
    fn validate_element(&self, _element: &E) -> Result<()> {
        Ok(())
    }

    /// [`extract`](Self::extract) for an extractor that reads different data for
    /// different elements.
    fn extract_keyed(
        &self,
        element: &E,
        _key: &E::Key,
        _group_id: Option<&Id>,
        indices: &[usize],
        out: &mut ArrayViewMut2<'_, f64>,
    ) {
        self.extract(element, indices, out);
    }
}

/// [`Extractor::extract`] or [`Extractor::extract_keyed`] for one element.
pub(crate) type ExtractFn<'a> = Box<dyn Fn(&[usize], &mut ArrayViewMut2<'_, f64>) + 'a>;

/// The number of timestamps of each element of `container`, and how `extractor` reads
/// it. Fails if it cannot read one of them.
pub(crate) fn element_extractions<'a, E>(
    container: &'a impl ElementIterable<E>,
    extractor: &'a dyn Extractor<E>,
) -> Result<Vec<(usize, ExtractFn<'a>)>>
where
    E: Element<Key: 'a> + 'a,
{
    let keyed = container.keyed_elements();
    // An extractor for dyads refuses individuals here, also without keys.
    extractor.validate_keyed(&keyed)?;
    if !keyed.is_empty() {
        let extraction = |(group_id, key, element): KeyedElement<'a, E>| {
            let extract: ExtractFn<'a> = Box::new(move |indices, out| {
                extractor.extract_keyed(element, key, group_id, indices, out);
            });
            (element.num_samples(), extract)
        };
        return Ok(keyed.into_iter().map(extraction).collect());
    }
    let extraction = |element: &'a E| {
        extractor.validate_element(element)?;
        let extract: ExtractFn<'a> =
            Box::new(move |indices, out| extractor.extract(element, indices, out));
        Ok((element.num_samples(), extract))
    };
    container.elements().into_iter().map(extraction).collect()
}

/// Fills its output with zeros.
#[cfg(test)]
pub(crate) struct MockExtractor {
    pub n_features: usize,
}

#[cfg(test)]
impl<E: Element> Extractor<E> for MockExtractor {
    fn num_features(&self) -> usize {
        self.n_features
    }

    fn extract(&self, _element: &E, _indices: &[usize], out: &mut ArrayViewMut2<'_, f64>) {
        out.fill(0.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::element::{Individual, make_trajectory};
    use ndarray::Array2;

    #[test]
    fn mock_extractor_fills_zeros() {
        let mock = MockExtractor { n_features: 3 };
        let ind = Individual::new(make_trajectory(0, 9));
        let indices = [2, 5, 8];
        let mut out = Array2::<f64>::ones((3, 3));
        mock.extract(&ind, &indices, &mut out.view_mut());
        assert!(out.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn mock_extractor_fortran_output_default() {
        let mock = MockExtractor { n_features: 3 };
        assert!(!Extractor::<Individual>::fortran_output(&mock));
    }

    #[test]
    fn mock_extractor_num_features() {
        let mock = MockExtractor { n_features: 7 };
        assert_eq!(Extractor::<Individual>::num_features(&mock), 7);
    }
}
