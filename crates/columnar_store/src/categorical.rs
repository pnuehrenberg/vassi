use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use crate::error::{Error, Result};

/// Immutable bidirectional mapping between string categories and u8 codes.
/// Arc-shared so one mapping can be reused across multiple columns.
#[derive(Clone, Debug)]
pub struct CategoricalDtype {
    categories: Arc<[String]>,
    lookup: HashMap<String, u8>,
}

impl CategoricalDtype {
    /// Create from an ordered list of category strings.
    /// Errors if >256 categories or duplicates.
    pub fn new(categories: Vec<String>) -> Result<Self> {
        if categories.len() > 256 {
            return Err(Error::TooManyCategories {
                count: categories.len(),
                max: 256,
            });
        }
        let mut lookup = HashMap::with_capacity(categories.len());
        for (i, cat) in categories.iter().enumerate() {
            if lookup.insert(cat.clone(), i as u8).is_some() {
                return Err(Error::DuplicateCategory(cat.clone()));
            }
        }
        Ok(Self {
            categories: categories.into(),
            lookup,
        })
    }

    /// Extract sorted unique values from data.
    pub fn discover(strings: &[&str]) -> Result<Self> {
        let mut unique: Vec<String> = strings.iter().map(|s| s.to_string()).collect();
        unique.sort();
        unique.dedup();
        Self::new(unique)
    }

    /// Returns the category strings in order.
    pub fn categories(&self) -> &[String] {
        &self.categories
    }

    /// Returns the number of categories.
    pub fn len(&self) -> usize {
        self.categories.len()
    }

    /// Returns true if there are no categories.
    pub fn is_empty(&self) -> bool {
        self.categories.is_empty()
    }

    /// Encode a string to its u8 code.
    ///
    /// Returns `Err(UnknownCategory)` if the string is not in this dtype.
    pub fn encode(&self, s: &str) -> Result<u8> {
        self.lookup
            .get(s)
            .copied()
            .ok_or_else(|| Error::UnknownCategory(s.to_string()))
    }

    /// Decode a u8 code to its string category.
    ///
    /// Returns `Err(InvalidCategoricalCode)` if the code is out of range.
    pub fn decode(&self, code: u8) -> Result<&str> {
        self.categories
            .get(code as usize)
            .map(|s| s.as_str())
            .ok_or(Error::InvalidCategoricalCode {
                key: None,
                code,
                categories: self.categories.len(),
            })
    }

    /// The first code that stands for another category in `other`, with its
    /// category in both dtypes. The shorter dtype has none for a code.
    pub(crate) fn first_difference<'a>(
        &'a self,
        other: &'a Self,
    ) -> Option<(usize, [Option<&'a str>; 2])> {
        (0..self.len().max(other.len()))
            .map(|code| {
                let category = |dtype: &'a Self| dtype.categories.get(code).map(String::as_str);
                (code, [category(self), category(other)])
            })
            .find(|(_, [category, others])| category != others)
    }

    /// Check that every code has a category.
    ///
    /// Returns `Err(InvalidCategoricalCode)` with the highest code otherwise.
    pub fn check_codes<'a>(&self, codes: impl IntoIterator<Item = &'a u8>) -> Result<()> {
        let needed = codes
            .into_iter()
            .fold(0, |needed: u16, &code| needed.max(u16::from(code) + 1));
        if usize::from(needed) <= self.len() {
            return Ok(());
        }
        self.decode((needed - 1) as u8).map(|_| ())
    }
}

impl PartialEq for CategoricalDtype {
    fn eq(&self, other: &Self) -> bool {
        *self.categories == *other.categories
    }
}

impl Eq for CategoricalDtype {}

impl Hash for CategoricalDtype {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.categories.hash(state);
    }
}
