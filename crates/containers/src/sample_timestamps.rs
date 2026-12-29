//! Timestamps along the sample axis of a container.

use trajectory::TimestampSlice;

use crate::element::{Element, ElementIterable};
use crate::split_indices::{cumulative_offsets, owning_element};

/// The timestamps of every sample, one slice per element.
pub(crate) struct SampleTimestamps<'a> {
    elements: Vec<TimestampSlice<'a>>,
    offsets: Vec<usize>,
}

impl<'a> SampleTimestamps<'a> {
    pub(crate) fn new(elements: Vec<TimestampSlice<'a>>) -> Self {
        let sizes: Vec<usize> = elements.iter().map(TimestampSlice::len).collect();
        Self {
            elements,
            offsets: cumulative_offsets(&sizes),
        }
    }

    pub(crate) fn of<E: Element + 'a>(container: &'a impl ElementIterable<E>) -> Self {
        let elements = container.elements().into_iter();
        Self::new(elements.map(|e| e.trajectory().timestamps()).collect())
    }

    /// First sample of each element, followed by the number of samples.
    pub(crate) fn offsets(&self) -> &[usize] {
        &self.offsets
    }

    /// Index of the element that sample `i` belongs to.
    pub(crate) fn element_at(&self, i: usize) -> usize {
        owning_element(&self.offsets, i)
    }

    pub(crate) fn timestamp_at(&self, i: usize) -> i64 {
        let element = self.element_at(i);
        self.elements[element]
            .get(i - self.offsets[element])
            .expect("in bounds")
            .round() as i64
    }
}
