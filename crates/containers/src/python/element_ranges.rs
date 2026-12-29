//! Row ranges of a container's elements along its sample axis.

use pyo3::prelude::*;
use pyo3::types::PyTuple;

use columnar_store::DiscreteDType;

use crate::element::{Element, ElementExt, ElementIterable, KeyedElement};
use crate::split_indices::cumulative_offsets;

use super::conversions::{element_key_to_python, id_to_python};

/// Half-open `[start, stop)` ranges tiling `[0, sum(sizes))`, one per size.
fn row_ranges(sizes: &[usize]) -> Vec<(usize, usize)> {
    cumulative_offsets(sizes)
        .windows(2)
        .map(|bounds| (bounds[0], bounds[1]))
        .collect()
}

/// Every element of a group or dataset with its key and row range.
fn keyed_row_ranges<E, C>(container: &C) -> Vec<(KeyedElement<'_, E>, usize, usize)>
where
    E: Element,
    C: ElementIterable<E> + ?Sized,
{
    let keyed = container.keyed_elements();
    let sizes: Vec<usize> = keyed
        .iter()
        .map(|(_, _, element)| element.num_samples())
        .collect();
    keyed
        .into_iter()
        .zip(row_ranges(&sizes))
        .map(|(element, (start, stop))| (element, start, stop))
        .collect()
}

/// `(element key, start, stop)` of each element of a group.
pub(crate) fn group_element_ranges<E, C>(
    py: Python<'_>,
    container: &C,
    actor_dtype: &DiscreteDType,
) -> PyResult<Vec<(Py<PyAny>, usize, usize)>>
where
    E: ElementExt,
    C: ElementIterable<E>,
{
    keyed_row_ranges::<E, C>(container)
        .into_iter()
        .map(|((_, key, _), start, stop)| {
            let element_key = element_key_to_python(py, &E::key_to_lookup(key), actor_dtype)?;
            Ok((element_key, start, stop))
        })
        .collect()
}

/// `((group id, element key), start, stop)` of each element of a dataset.
pub(crate) fn dataset_element_ranges<E, C>(
    py: Python<'_>,
    container: &C,
    actor_dtype: &DiscreteDType,
    group_dtype: &DiscreteDType,
) -> PyResult<Vec<(Py<PyAny>, usize, usize)>>
where
    E: ElementExt,
    C: ElementIterable<E>,
{
    keyed_row_ranges::<E, C>(container)
        .into_iter()
        .map(|((group_id, key, _), start, stop)| {
            let element_key = element_key_to_python(py, &E::key_to_lookup(key), actor_dtype)?;
            let key = match group_id {
                Some(gid) => {
                    let py_gid = id_to_python(py, gid, group_dtype)?;
                    PyTuple::new(py, [py_gid, element_key])?.into_any().unbind()
                }
                None => element_key,
            };
            Ok((key, start, stop))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::element::{Individual, make_trajectory};

    #[test]
    fn an_element_has_no_keyed_elements() {
        let individual = Individual::new(make_trajectory(0, 4));
        let keyed = keyed_row_ranges::<Individual, Individual>(&individual);
        assert!(keyed.is_empty());
    }
}
