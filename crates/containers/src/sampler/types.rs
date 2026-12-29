use std::sync::Arc;

use rand::Rng;

use crate::category_config::{CategoryConfig, encode_category};
use crate::error::{Error, Result};
use crate::sample_description::{Describable, SampleDescription};
use crate::split::{Proportion, resolve_sample_size};

use super::indices_where::merge_sorted;

/// Deconstructed sampler parts: (description, excluded, pinned, rng).
#[allow(dead_code)] // Used in PyO3 bindings; not visible to dead-code analysis.
pub(crate) type SamplerParts<R> = (Arc<SampleDescription>, Arc<Vec<usize>>, Arc<Vec<usize>>, R);

/// Categories that share one sample size.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum CategorySpec {
    Single(String),
    Multiple(Vec<String>),
}

impl CategorySpec {
    /// The names of the categories.
    pub(crate) fn names(&self) -> &[String] {
        match self {
            Self::Single(name) => std::slice::from_ref(name),
            Self::Multiple(names) => names,
        }
    }

    /// The codes of the categories in `category_sizes`. Fails for a name that `config`
    /// lacks.
    pub(crate) fn codes(&self, config: &CategoryConfig) -> Result<Vec<u8>> {
        self.names()
            .iter()
            .map(|name| encode_category(config.dtype(), "category_sizes", name))
            .collect()
    }

    /// The number of rows that `size` draws from the `rows` with these categories.
    /// An error names them.
    pub(crate) fn resolve_size(&self, size: &Proportion, rows: usize) -> Result<usize> {
        resolve_sample_size(size, rows).map_err(|_| Error::InvalidCategorySize {
            category: self.names().join("' or '"),
            size: size.clone(),
            rows,
        })
    }
}

/// Sort and deduplicate row indices. Fails for the first one that is not below
/// `total`.
pub(crate) fn sorted_rows(mut indices: Vec<usize>, total: usize) -> Result<Vec<usize>> {
    if let Some(&index) = indices.iter().find(|&&index| index >= total) {
        return Err(Error::IndexOutOfRange { index, total });
    }
    indices.sort_unstable();
    indices.dedup();
    Ok(indices)
}

/// The categories to match, and the annotations to match them with.
#[derive(Clone, Debug)]
pub enum InteractionScope<'a> {
    /// The annotations of the dyad itself.
    ThisDyad(&'a [&'a str]),
    /// The annotations of all dyads of the actor.
    AnyDyad(&'a [&'a str]),
}

/// Draws samples from a container without repetition. A method that draws returns
/// a sampler that excludes the drawn rows, and leaves `self` as it is.
pub struct Sampler<'a, C: Describable, R: Rng + Clone> {
    pub(super) container: &'a C,
    pub(super) description: Arc<SampleDescription>,
    pub(super) excluded: Arc<Vec<usize>>, // sorted, deduplicated
    pub(super) pinned: Arc<Vec<usize>>,   // sorted, deduplicated
    pub(super) rng: R,
}

#[allow(dead_code)] // Used in PyO3 bindings; not visible to dead-code analysis.
impl<'a, C: Describable, R: Rng + Clone> Sampler<'a, C, R> {
    /// The Python wrapper owns the container and cannot hold a `Sampler` that
    /// borrows it. It keeps the parts and builds a sampler for each call.
    pub(crate) fn from_parts(
        container: &'a C,
        description: Arc<SampleDescription>,
        excluded: Arc<Vec<usize>>,
        pinned: Arc<Vec<usize>>,
        rng: R,
    ) -> Self {
        Self {
            container,
            description,
            excluded,
            pinned,
            rng,
        }
    }

    pub(crate) fn into_parts(self) -> SamplerParts<R> {
        (self.description, self.excluded, self.pinned, self.rng)
    }

    pub fn new(container: &'a C, rng: R) -> Self {
        let description = Arc::new(container.describe());
        Self {
            container,
            description,
            excluded: Arc::new(Vec::new()),
            pinned: Arc::new(Vec::new()),
            rng,
        }
    }

    /// A sampler without excluded and pinned rows. The state of the RNG is kept.
    pub fn reset(&self) -> Self {
        Self {
            container: self.container,
            description: Arc::clone(&self.description),
            excluded: Arc::new(Vec::new()),
            pinned: Arc::new(Vec::new()),
            rng: self.rng.clone(),
        }
    }

    /// The excluded rows, sorted.
    pub fn excluded(&self) -> &[usize] {
        &self.excluded
    }

    /// The pinned rows, sorted.
    pub fn pinned(&self) -> &[usize] {
        &self.pinned
    }

    /// Add rows to the pinned ones. Fails for an excluded row.
    pub fn with_pinned(&self, indices: Vec<usize>) -> Result<Self> {
        let indices = sorted_rows(indices, self.description.num_samples())?;
        let both = |index: &&usize| self.excluded.binary_search(index).is_ok();
        if let Some(&index) = indices.iter().find(both) {
            return Err(Error::PinExcludeConflict { index });
        }
        Ok(Self {
            container: self.container,
            description: Arc::clone(&self.description),
            excluded: Arc::clone(&self.excluded),
            pinned: Arc::new(merge_sorted(&self.pinned, &indices)),
            rng: self.rng.clone(),
        })
    }

    /// Add rows to the excluded ones. Fails for a pinned row.
    pub fn with_excluded(&self, indices: Vec<usize>) -> Result<Self> {
        let indices = sorted_rows(indices, self.description.num_samples())?;
        let both = |index: &&usize| self.pinned.binary_search(index).is_ok();
        if let Some(&index) = indices.iter().find(both) {
            return Err(Error::PinExcludeConflict { index });
        }
        Ok(Self {
            container: self.container,
            description: Arc::clone(&self.description),
            excluded: Arc::new(merge_sorted(&self.excluded, &indices)),
            pinned: Arc::clone(&self.pinned),
            rng: self.rng.clone(),
        })
    }

    /// The sampler after a draw: the drawn rows are excluded, and no row is pinned.
    pub(super) fn with_new_exclusions(&self, mut new_indices: Vec<usize>, rng: R) -> Self {
        new_indices.sort();
        let merged = merge_sorted(&self.excluded, &new_indices);
        debug_assert!(
            merged.windows(2).all(|w| w[0] < w[1]),
            "exclusion set must be sorted and deduplicated"
        );
        Self {
            container: self.container,
            description: Arc::clone(&self.description),
            excluded: Arc::new(merged),
            pinned: Arc::new(Vec::new()),
            rng,
        }
    }
}
