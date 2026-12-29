use std::collections::BTreeMap;
use std::sync::Arc;

use columnar_store::CategoricalDtype;

use crate::error::{Error, Result};

/// The code of a category that the caller names in `argument`.
pub(crate) fn encode_category(
    dtype: &CategoricalDtype,
    argument: &'static str,
    label: &str,
) -> Result<u8> {
    dtype.encode(label).map_err(|_| Error::InvalidCategory {
        argument,
        label: label.to_string(),
        categories: dtype.categories().to_vec(),
    })
}

/// The categories of annotations and which of them is the background.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CategoryConfig {
    dtype: Arc<CategoricalDtype>,
    background: String,
}

impl CategoryConfig {
    pub fn new(categories: Vec<String>, background: &str) -> Result<Self> {
        let dtype = CategoricalDtype::new(categories)?;
        encode_category(&dtype, "background", background)?;
        Ok(Self {
            dtype: Arc::new(dtype),
            background: background.to_string(),
        })
    }

    pub fn categories(&self) -> &[String] {
        self.dtype.categories()
    }

    pub fn background(&self) -> &str {
        &self.background
    }

    pub fn background_code(&self) -> Result<u8> {
        encode_category(&self.dtype, "background", &self.background)
    }

    /// Whether the background is one of the categories.
    pub fn valid(&self) -> bool {
        self.dtype.encode(&self.background).is_ok()
    }

    pub fn foreground_categories(&self) -> Result<Vec<&str>> {
        let bg = self.background_code()?;
        Ok(self
            .dtype
            .categories()
            .iter()
            .filter(|c| self.dtype.encode(c).expect("category from own dtype") != bg)
            .map(|s| s.as_str())
            .collect())
    }

    pub fn encode(&self, label: &str) -> Result<u8> {
        Ok(self.dtype.encode(label)?)
    }

    pub fn decode(&self, code: u8) -> Result<&str> {
        Ok(self.dtype.decode(code)?)
    }

    pub fn is_background(&self, code: u8) -> Result<bool> {
        Ok(code == self.background_code()?)
    }

    pub fn dtype(&self) -> &Arc<CategoricalDtype> {
        &self.dtype
    }

    pub fn foreground_codes(&self) -> Result<Vec<u8>> {
        let bg = self.background_code()?;
        Ok(self
            .dtype
            .categories()
            .iter()
            .filter_map(|c| {
                let code = self.dtype.encode(c).expect("category from own dtype");
                if code != bg { Some(code) } else { None }
            })
            .collect())
    }

    /// Some of the categories with the same background, which may not be among
    /// them.
    #[cfg(test)]
    pub(crate) fn with_categories(&self, categories: &[String]) -> Self {
        for cat in categories {
            assert!(
                self.dtype.encode(cat).is_ok(),
                "with_categories: '{cat}' is not in the original category set"
            );
        }
        let dtype =
            Arc::new(CategoricalDtype::new(categories.to_vec()).expect("non-empty categories"));
        Self {
            dtype,
            background: self.background.clone(),
        }
    }

    pub fn with_background(&self, background: &str) -> Result<Self> {
        Self::new(self.dtype.categories().to_vec(), background)
    }

    /// The config of some of the categories, and their new codes by old code.
    ///
    /// A subset keeps the relative order of this config: results by category are
    /// matched to it by position. `background` has to be in `categories`.
    pub fn subset(
        &self,
        categories: &[String],
        background: &str,
    ) -> Result<(CategoryConfig, BTreeMap<u8, u8>)> {
        for cat in categories {
            encode_category(&self.dtype, "category_sizes", cat)?;
        }
        if !categories.iter().any(|c| c == background) {
            return Err(Error::BackgroundNotSampled {
                background: background.into(),
            });
        }
        let all_categories: Vec<String> = self
            .categories()
            .iter()
            .filter(|c| categories.contains(c))
            .cloned()
            .collect();
        let new_config = CategoryConfig::new(all_categories, background)?;
        let mut remap = BTreeMap::new();
        for cat in new_config.categories() {
            let old_code = self.encode(cat)?;
            let new_code = new_config.encode(cat)?;
            remap.insert(old_code, new_code);
        }
        Ok((new_config, remap))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_config() -> CategoryConfig {
        CategoryConfig::new(
            vec!["approach".into(), "background".into(), "groom".into()],
            "background",
        )
        .expect("valid config")
    }

    fn unsorted_config() -> CategoryConfig {
        CategoryConfig::new(
            vec!["groom".into(), "background".into(), "approach".into()],
            "background",
        )
        .expect("valid config")
    }

    #[test]
    fn new_valid() {
        let cfg = sample_config();
        assert_eq!(cfg.categories().len(), 3);
    }

    #[test]
    fn new_unknown_background_errors() {
        let result = CategoryConfig::new(vec!["approach".into(), "groom".into()], "nonexistent");
        assert!(result.is_err());
    }

    #[test]
    fn valid_agrees_with_background_code() {
        let valid_cfg = sample_config();
        assert_eq!(valid_cfg.valid(), valid_cfg.background_code().is_ok());

        let invalid_cfg = valid_cfg.with_categories(&["approach".into(), "groom".into()]);
        assert_eq!(invalid_cfg.valid(), invalid_cfg.background_code().is_ok());
    }

    #[test]
    fn background_returns_background_label() {
        let cfg = sample_config();
        assert_eq!(cfg.background(), "background");
    }

    #[test]
    fn foreground_categories_excludes_background() {
        let cfg = sample_config();
        let fg = cfg.foreground_categories().unwrap();
        assert_eq!(fg.len(), 2);
        assert!(fg.contains(&"approach"));
        assert!(fg.contains(&"groom"));
        assert!(!fg.contains(&"background"));
    }

    #[test]
    fn encode_valid_label() {
        let cfg = sample_config();
        let code = cfg.encode("approach").expect("known label");
        assert_eq!(cfg.decode(code).expect("valid code"), "approach");
    }

    #[test]
    fn encode_unknown_label_errors() {
        let cfg = sample_config();
        let result = cfg.encode("nonexistent");
        assert!(result.is_err());
    }

    #[test]
    fn is_background() {
        let cfg = sample_config();
        let bg_code = cfg.encode("background").expect("known label");
        let fg_code = cfg.encode("approach").expect("known label");
        assert!(cfg.is_background(bg_code).unwrap());
        assert!(!cfg.is_background(fg_code).unwrap());
    }

    #[test]
    fn foreground_codes() {
        let cfg = sample_config();
        let fg_codes = cfg.foreground_codes().unwrap();
        assert_eq!(fg_codes.len(), 2);
        let bg_code = cfg.encode("background").expect("known label");
        assert!(!fg_codes.contains(&bg_code));
    }

    #[test]
    fn with_categories_valid_subset() {
        let config = CategoryConfig::new(vec!["a".into(), "b".into(), "c".into()], "c").unwrap();
        let subset = config.with_categories(&["a".into(), "b".into()]);
        assert!(!subset.valid()); // "c" not in subset
        assert_eq!(subset.categories().len(), 2);
        assert_eq!(subset.background(), "c");
        assert!(subset.background_code().is_err());
    }

    #[test]
    fn with_categories_background_retained_if_present() {
        let config = CategoryConfig::new(vec!["a".into(), "b".into(), "c".into()], "b").unwrap();
        let subset = config.with_categories(&["a".into(), "b".into()]);
        assert!(subset.valid()); // "b" still in subset
        assert_eq!(subset.background(), "b");
        assert!(subset.background_code().is_ok());
    }

    #[test]
    fn with_categories_no_silent_remapping() {
        // "c" takes the code of the background "b".
        let config = CategoryConfig::new(vec!["a".into(), "b".into(), "c".into()], "b").unwrap();
        let subset = config.with_categories(&["a".into(), "c".into()]);
        assert!(!subset.valid());
        assert_eq!(subset.background(), "b"); // label is "b", not "c"
    }

    #[test]
    fn with_background_fixes_invalid() {
        let config = CategoryConfig::new(vec!["a".into(), "b".into(), "c".into()], "c").unwrap();
        let subset = config.with_categories(&["a".into(), "b".into()]);
        assert!(!subset.valid());
        let fixed = subset.with_background("a").unwrap();
        assert!(fixed.valid());
        assert_eq!(fixed.background(), "a");
    }

    #[test]
    #[should_panic(expected = "not in the original category set")]
    fn with_categories_panics_on_invalid_subset() {
        let config = CategoryConfig::new(vec!["a".into(), "b".into()], "b").unwrap();
        config.with_categories(&["a".into(), "x".into()]);
    }

    #[test]
    fn with_background_invalid_errors() {
        let config = CategoryConfig::new(vec!["a".into(), "b".into()], "b").unwrap();
        assert!(config.with_background("x").is_err());
    }

    #[test]
    fn subset_with_background_in_categories() {
        let config = CategoryConfig::new(vec!["a".into(), "b".into(), "c".into()], "b").unwrap();
        let (subset, remap) = config.subset(&["a".into(), "b".into()], "b").unwrap();
        assert_eq!(subset.categories().len(), 2);
        assert!(subset.valid());
        assert_eq!(subset.background(), "b");
        for cat in subset.categories() {
            let old_code = config.encode(cat).unwrap();
            let new_code = subset.encode(cat).unwrap();
            assert_eq!(remap[&old_code], new_code);
        }
    }

    #[test]
    fn subset_background_not_in_selection_errors() {
        let config = CategoryConfig::new(vec!["a".into(), "b".into(), "c".into()], "b").unwrap();
        let result = config.subset(&["a".into(), "c".into()], "b");
        assert!(result.is_err());
    }

    #[test]
    fn subset_remap_codes_valid() {
        let config = CategoryConfig::new(
            vec!["approach".into(), "background".into(), "groom".into()],
            "background",
        )
        .unwrap();
        let (subset, remap) = config
            .subset(&["approach".into(), "background".into()], "background")
            .unwrap();
        assert_eq!(subset.categories().len(), 2);
        for (&old_code, &new_code) in &remap {
            let label = config.decode(old_code).unwrap();
            assert_eq!(subset.decode(new_code).unwrap(), label);
        }
    }

    #[test]
    fn subset_invalid_category_errors() {
        let config = CategoryConfig::new(vec!["a".into(), "b".into()], "b").unwrap();
        let result = config.subset(&["a".into(), "x".into()], "b");
        assert!(result.is_err());
    }

    #[test]
    fn subset_invalid_background_errors() {
        let config = CategoryConfig::new(vec!["a".into(), "b".into()], "b").unwrap();
        let result = config.subset(&["a".into()], "x");
        assert!(result.is_err());
    }

    #[test]
    fn subset_of_every_category_preserves_source_order() {
        let config = unsorted_config();
        let names: Vec<String> = vec!["groom".into(), "background".into(), "approach".into()];
        let (subset, _) = config.subset(&names, "background").expect("valid subset");
        assert_eq!(subset.categories(), config.categories());
    }

    #[test]
    fn subset_is_a_subsequence_of_the_source() {
        let config = unsorted_config();
        let names: Vec<String> = vec!["approach".into(), "background".into()];
        let (subset, _) = config.subset(&names, "background").expect("valid subset");
        assert_eq!(
            subset.categories(),
            &["background".to_string(), "approach".to_string()]
        );
    }

    #[test]
    fn subset_ignores_the_order_of_the_requested_names() {
        let config = unsorted_config();
        let ascending: Vec<String> = vec!["approach".into(), "groom".into(), "background".into()];
        let descending: Vec<String> = vec!["groom".into(), "background".into(), "approach".into()];
        let (a, _) = config
            .subset(&ascending, "background")
            .expect("valid subset");
        let (b, _) = config
            .subset(&descending, "background")
            .expect("valid subset");
        assert_eq!(a.categories(), b.categories());
    }

    #[test]
    fn partial_eq_same_config() {
        let a = CategoryConfig::new(
            vec!["approach".into(), "background".into(), "groom".into()],
            "background",
        )
        .unwrap();
        let b = CategoryConfig::new(
            vec!["approach".into(), "background".into(), "groom".into()],
            "background",
        )
        .unwrap();
        assert_eq!(a, b);
    }

    #[test]
    fn partial_eq_different_background() {
        let a = CategoryConfig::new(
            vec!["approach".into(), "background".into(), "groom".into()],
            "background",
        )
        .unwrap();
        let b = CategoryConfig::new(
            vec!["approach".into(), "background".into(), "groom".into()],
            "approach",
        )
        .unwrap();
        assert_ne!(a, b);
    }

    #[test]
    fn partial_eq_different_categories() {
        let a = CategoryConfig::new(vec!["approach".into(), "background".into()], "background")
            .unwrap();
        let b = CategoryConfig::new(
            vec!["approach".into(), "background".into(), "groom".into()],
            "background",
        )
        .unwrap();
        assert_ne!(a, b);
    }
}
