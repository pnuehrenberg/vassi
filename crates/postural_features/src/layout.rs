//! Names for the points of a source.

use std::collections::HashMap;
use std::sync::Arc;

/// Names for the points of a source, in order.
///
/// Several sources can share one layout.
///
/// # Example
/// ```
/// use postural_features::layout::Layout;
///
/// let body = Layout::new()
///     .entry("nose").unwrap()
///     .entry("left_eye").unwrap()
///     .entry("right_eye").unwrap();
///
/// assert_eq!(body.cardinality(), 3);
/// assert_eq!(body.get("nose").unwrap(), 0);
/// assert_eq!(body.name_at(1).unwrap(), "left_eye");
/// ```
#[derive(Clone, Debug)]
pub struct Layout {
    entries: Vec<String>,
    index: HashMap<String, usize>,
}

impl Layout {
    pub fn new() -> Self {
        Layout {
            entries: Vec::new(),
            index: HashMap::new(),
        }
    }

    /// Add an entry after the others.
    ///
    /// # Errors
    /// Returns an error if an entry with the same name already exists.
    pub fn entry(mut self, name: &str) -> Result<Self, String> {
        if self.index.contains_key(name) {
            return Err(format!(
                "duplicate entry name '{name}' (already at index {})",
                self.index[name]
            ));
        }
        let idx = self.entries.len();
        self.entries.push(name.to_string());
        self.index.insert(name.to_string(), idx);
        Ok(self)
    }

    /// The index of an entry.
    ///
    /// # Errors
    /// Returns an error if the name is not found.
    pub fn get(&self, name: &str) -> Result<usize, String> {
        self.index
            .get(name)
            .copied()
            .ok_or_else(|| format!("entry '{name}' not found in layout"))
    }

    /// The number of entries.
    pub fn cardinality(&self) -> usize {
        self.entries.len()
    }

    /// The names in order.
    pub fn entry_names(&self) -> &[String] {
        &self.entries
    }

    /// The layout of the entries at `indices`, in that order, or `None` for an
    /// index out of bounds and for one that occurs twice.
    pub fn sub_layout(&self, indices: &[usize]) -> Option<Layout> {
        let mut sub = Layout::new();
        for &idx in indices {
            let name = self.entries.get(idx)?;
            sub = sub.entry(name).ok()?;
        }
        Some(sub)
    }

    /// The name of the entry at `index`.
    ///
    /// # Errors
    /// Returns an error if the index is out of bounds.
    pub fn name_at(&self, index: usize) -> Result<&str, String> {
        self.entries.get(index).map(|s| s.as_str()).ok_or_else(|| {
            format!(
                "index {index} is out of bounds for layout with {} entries",
                self.entries.len()
            )
        })
    }
}

impl Default for Layout {
    fn default() -> Self {
        Self::new()
    }
}

/// The layout after a selection, or `None` without a layout and where
/// [`Layout::sub_layout`] has none.
pub fn select_sub_layout(layout: Option<&Layout>, indices: &[usize]) -> Option<Arc<Layout>> {
    layout.and_then(|layout| layout.sub_layout(indices).map(Arc::new))
}

/// The layout, if it still has one entry per feature. Repeated features have the
/// same name.
pub fn layout_over(layout: Option<Arc<Layout>>, cardinality: usize) -> Option<Arc<Layout>> {
    layout.filter(|layout| layout.cardinality() == cardinality)
}

/// A number of points, or a `&Layout` that names them.
pub trait IntoLayout {
    fn cardinality(&self) -> usize;
    fn layout(&self) -> Option<Arc<Layout>>;
}

impl IntoLayout for usize {
    fn cardinality(&self) -> usize {
        *self
    }

    fn layout(&self) -> Option<Arc<Layout>> {
        None
    }
}

impl IntoLayout for &Layout {
    fn cardinality(&self) -> usize {
        Layout::cardinality(self)
    }

    fn layout(&self) -> Option<Arc<Layout>> {
        Some(Arc::new((*self).clone()))
    }
}

/// An element of a selection: a position, or a name of the layout.
pub trait SelectIndex {
    /// The position on an axis of `cardinality` features.
    fn resolve(&self, layout: Option<&Layout>, cardinality: usize) -> Result<usize, String>;
}

/// The error for an index out of bounds, which shows it as it was written.
pub(crate) fn select_index_out_of_bounds(
    index: impl std::fmt::Display,
    cardinality: usize,
) -> String {
    format!("select index {index} is out of bounds for cardinality {cardinality}")
}

impl SelectIndex for usize {
    fn resolve(&self, _layout: Option<&Layout>, cardinality: usize) -> Result<usize, String> {
        if *self >= cardinality {
            return Err(select_index_out_of_bounds(self, cardinality));
        }
        Ok(*self)
    }
}

impl SelectIndex for &str {
    fn resolve(&self, layout: Option<&Layout>, _cardinality: usize) -> Result<usize, String> {
        match layout {
            Some(l) => l.get(self),
            None => Err(format!(
                "cannot select by name '{self}': no layout available (use integer indices or provide a Layout)"
            )),
        }
    }
}

/// One element of a selection in Python or in a config.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SelectTerm<'a> {
    /// An integer as it was written, also one that is no position.
    Position(i128),
    Name(&'a str),
}

/// The error for an element that is neither an integer nor a name.
pub(crate) fn select_term_type_error(type_name: &str) -> String {
    format!("select indices must be int or str, got {type_name}")
}

/// The positions of a selection in Python or in a config.
///
/// All elements are integers, or all are names. A list with both is an error.
pub(crate) fn resolve_select_terms(
    terms: &[SelectTerm<'_>],
    layout: Option<&Layout>,
    cardinality: usize,
) -> Result<Vec<usize>, String> {
    let has_position = terms
        .iter()
        .any(|term| matches!(term, SelectTerm::Position(_)));
    let has_name = terms.iter().any(|term| matches!(term, SelectTerm::Name(_)));
    if has_position && has_name {
        return Err("select indices must be all integers or all names, got both".to_string());
    }
    terms
        .iter()
        .map(|term| match term {
            SelectTerm::Position(index) => match usize::try_from(*index) {
                Ok(position) => position.resolve(layout, cardinality),
                Err(_) => Err(select_index_out_of_bounds(index, cardinality)),
            },
            SelectTerm::Name(name) => name.resolve(layout, cardinality),
        })
        .collect()
}

/// The `start`, `stop` and `step` of a slice, each optional as in Python.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SliceBounds {
    pub start: Option<i64>,
    pub stop: Option<i64>,
    pub step: Option<i64>,
}

/// The positions of a slice on an axis of `cardinality` features, as Python's
/// `slice.indices` gives them.
///
/// # Errors
/// Returns an error if the step is zero.
fn expand_slice(bounds: SliceBounds, cardinality: usize) -> Result<Vec<usize>, String> {
    let step = i128::from(bounds.step.unwrap_or(1));
    if step == 0 {
        return Err("slice() step must not be zero".to_string());
    }
    let len = cardinality as i128;
    let (lower, upper) = if step < 0 { (-1, len - 1) } else { (0, len) };
    let clamp = |endpoint: i64| {
        let endpoint = i128::from(endpoint);
        if endpoint < 0 {
            (endpoint + len).max(lower)
        } else {
            endpoint.min(upper)
        }
    };
    let open_start = if step < 0 { upper } else { lower };
    let open_stop = if step < 0 { lower } else { upper };
    let mut current = bounds.start.map_or(open_start, clamp);
    let stop = bounds.stop.map_or(open_stop, clamp);

    let mut positions = Vec::new();
    while (step > 0 && current < stop) || (step < 0 && current > stop) {
        // The endpoints are inside [0, cardinality).
        positions.push(current as usize);
        current += step;
    }
    Ok(positions)
}

/// The positions of a slice as terms for [`resolve_select_terms`].
///
/// # Errors
/// Returns an error if the step is zero.
pub(crate) fn slice_select_terms(
    bounds: SliceBounds,
    cardinality: usize,
) -> Result<Vec<SelectTerm<'static>>, String> {
    Ok(expand_slice(bounds, cardinality)?
        .into_iter()
        .map(|position| SelectTerm::Position(position as i128))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::logical::LogicalNode;

    #[test]
    fn test_layout_construction() {
        let layout = Layout::new()
            .entry("nose")
            .unwrap()
            .entry("left_eye")
            .unwrap()
            .entry("right_eye")
            .unwrap();
        assert_eq!(layout.cardinality(), 3);
    }

    #[test]
    fn test_layout_get() {
        let layout = Layout::new()
            .entry("nose")
            .unwrap()
            .entry("left_eye")
            .unwrap();
        assert_eq!(layout.get("nose").unwrap(), 0);
        assert_eq!(layout.get("left_eye").unwrap(), 1);
    }

    #[test]
    fn test_layout_get_not_found() {
        let layout = Layout::new().entry("nose").unwrap();
        let err = layout.get("missing").unwrap_err();
        assert!(err.contains("not found"));
    }

    #[test]
    fn test_layout_duplicate_error() {
        let err = Layout::new()
            .entry("nose")
            .unwrap()
            .entry("nose")
            .unwrap_err();
        assert!(err.contains("duplicate"));
        assert!(err.contains("nose"));
    }

    #[test]
    fn test_layout_name_at() {
        let layout = Layout::new()
            .entry("a")
            .unwrap()
            .entry("b")
            .unwrap()
            .entry("c")
            .unwrap();
        assert_eq!(layout.name_at(0).unwrap(), "a");
        assert_eq!(layout.name_at(1).unwrap(), "b");
        assert_eq!(layout.name_at(2).unwrap(), "c");
    }

    #[test]
    fn test_layout_name_at_oob() {
        let layout = Layout::new().entry("a").unwrap();
        let err = layout.name_at(1).unwrap_err();
        assert!(err.contains("out of bounds"));
    }

    #[test]
    fn test_layout_entry_names() {
        let layout = Layout::new()
            .entry("x")
            .unwrap()
            .entry("y")
            .unwrap()
            .entry("z")
            .unwrap();
        assert_eq!(layout.entry_names(), &["x", "y", "z"]);
    }

    #[test]
    fn test_layout_forkable() {
        let base = Layout::new()
            .entry("nose")
            .unwrap()
            .entry("left_eye")
            .unwrap();
        let extended = base.clone().entry("right_eye").unwrap();
        assert_eq!(base.cardinality(), 2);
        assert_eq!(extended.cardinality(), 3);
    }

    #[test]
    fn test_into_layout_usize() {
        let card: usize = 5;
        assert_eq!(IntoLayout::cardinality(&card), 5);
        assert!(IntoLayout::layout(&card).is_none());
    }

    #[test]
    fn test_into_layout_layout_ref() {
        let layout = Layout::new().entry("a").unwrap().entry("b").unwrap();
        let layout_ref: &Layout = &layout;
        assert_eq!(IntoLayout::cardinality(&layout_ref), 2);
        let arc = IntoLayout::layout(&layout_ref).unwrap();
        assert_eq!(arc.cardinality(), 2);
    }

    #[test]
    fn test_sub_layout() {
        let layout = Layout::new()
            .entry("a")
            .unwrap()
            .entry("b")
            .unwrap()
            .entry("c")
            .unwrap();
        let sub = layout.sub_layout(&[2, 0]).unwrap();
        assert_eq!(sub.cardinality(), 2);
        assert_eq!(sub.entry_names(), &["c", "a"]);
    }

    #[test]
    fn test_sub_layout_out_of_bounds() {
        let layout = Layout::new().entry("a").unwrap();
        assert!(layout.sub_layout(&[0, 5]).is_none());
    }

    #[test]
    fn test_sub_layout_duplicate_index() {
        let layout = Layout::new().entry("a").unwrap().entry("b").unwrap();
        assert!(layout.sub_layout(&[0, 0]).is_none());
    }

    #[test]
    fn test_select_index_usize() {
        assert_eq!(0usize.resolve(None, 5).unwrap(), 0);
        assert_eq!(4usize.resolve(None, 5).unwrap(), 4);
        assert!(5usize.resolve(None, 5).is_err());
    }

    #[test]
    fn test_select_index_str_with_layout() {
        let layout = Layout::new()
            .entry("nose")
            .unwrap()
            .entry("left_eye")
            .unwrap();
        assert_eq!("nose".resolve(Some(&layout), 2).unwrap(), 0);
        assert_eq!("left_eye".resolve(Some(&layout), 2).unwrap(), 1);
    }

    #[test]
    fn test_select_index_str_no_layout() {
        let err = "nose".resolve(None, 5).unwrap_err();
        assert!(err.contains("no layout available"));
    }

    #[test]
    fn test_select_index_str_not_found() {
        let layout = Layout::new().entry("nose").unwrap();
        let err = "missing".resolve(Some(&layout), 1).unwrap_err();
        assert!(err.contains("not found"));
    }

    fn neighbor_layout() -> Layout {
        Layout::new()
            .entry("near_a")
            .unwrap()
            .entry("near_b")
            .unwrap()
            .entry("near_c")
            .unwrap()
    }

    #[test]
    fn test_resolve_select_terms_all_positions() {
        let layout = neighbor_layout();
        let terms = [SelectTerm::Position(0), SelectTerm::Position(2)];
        assert_eq!(
            resolve_select_terms(&terms, Some(&layout), 3).unwrap(),
            vec![0, 2]
        );
    }

    #[test]
    fn test_resolve_select_terms_all_names() {
        let layout = neighbor_layout();
        let terms = [SelectTerm::Name("near_a"), SelectTerm::Name("near_c")];
        assert_eq!(
            resolve_select_terms(&terms, Some(&layout), 3).unwrap(),
            vec![0, 2]
        );
    }

    #[test]
    fn test_resolve_select_terms_rejects_a_mix() {
        let layout = neighbor_layout();
        for terms in [
            [SelectTerm::Position(0), SelectTerm::Name("near_c")],
            [SelectTerm::Name("near_a"), SelectTerm::Position(2)],
        ] {
            assert_eq!(
                resolve_select_terms(&terms, Some(&layout), 3).unwrap_err(),
                "select indices must be all integers or all names, got both"
            );
        }
    }

    #[test]
    fn test_resolve_select_terms_reports_the_element_condition() {
        let layout = neighbor_layout();
        let terms = [SelectTerm::Position(5)];
        assert_eq!(
            resolve_select_terms(&terms, Some(&layout), 3).unwrap_err(),
            "select index 5 is out of bounds for cardinality 3"
        );
    }

    #[test]
    fn test_resolve_select_terms_quotes_a_negative_index_as_written() {
        let layout = neighbor_layout();
        let terms = [SelectTerm::Position(-1)];
        assert_eq!(
            resolve_select_terms(&terms, Some(&layout), 3).unwrap_err(),
            "select index -1 is out of bounds for cardinality 3"
        );
    }

    #[test]
    fn test_select_index_out_of_bounds_has_one_producer() {
        assert_eq!(
            5usize.resolve(None, 3).unwrap_err(),
            select_index_out_of_bounds(5, 3)
        );
        assert_eq!(
            LogicalNode::select(
                Arc::new(LogicalNode::input("pose", 3, 2, None).unwrap()),
                vec![5]
            )
            .unwrap_err(),
            select_index_out_of_bounds(5, 3)
        );
        assert_eq!(
            resolve_select_terms(&[SelectTerm::Position(5)], None, 3).unwrap_err(),
            select_index_out_of_bounds(5, 3)
        );
    }

    fn bounds(start: Option<i64>, stop: Option<i64>, step: Option<i64>) -> SliceBounds {
        SliceBounds { start, stop, step }
    }

    /// The positions a slice addresses are the ones Python's `slice.indices`
    /// picks out of `list(range(cardinality))`.
    #[test]
    fn expand_slice_addresses_what_python_does() {
        let cases: [(usize, SliceBounds, Vec<usize>); 20] = [
            (4, bounds(None, None, None), vec![0, 1, 2, 3]),
            (4, bounds(None, None, Some(-1)), vec![3, 2, 1, 0]),
            (4, bounds(Some(1), Some(3), None), vec![1, 2]),
            (4, bounds(Some(1), None, None), vec![1, 2, 3]),
            (4, bounds(None, Some(2), None), vec![0, 1]),
            (4, bounds(Some(-2), None, None), vec![2, 3]),
            (4, bounds(None, Some(-1), None), vec![0, 1, 2]),
            (4, bounds(Some(-3), Some(-1), None), vec![1, 2]),
            (4, bounds(Some(0), Some(10), None), vec![0, 1, 2, 3]),
            (4, bounds(Some(-10), Some(10), None), vec![0, 1, 2, 3]),
            (4, bounds(Some(3), Some(0), Some(-1)), vec![3, 2, 1]),
            (4, bounds(None, None, Some(2)), vec![0, 2]),
            (4, bounds(None, None, Some(-2)), vec![3, 1]),
            (4, bounds(Some(2), Some(2), None), vec![]),
            (4, bounds(Some(3), Some(1), None), vec![]),
            (0, bounds(None, None, None), vec![]),
            (0, bounds(None, None, Some(-1)), vec![]),
            (0, bounds(Some(0), Some(5), None), vec![]),
            (5, bounds(Some(-1), Some(-5), Some(-1)), vec![4, 3, 2, 1]),
            (
                5,
                bounds(Some(10), Some(-10), Some(-1)),
                vec![4, 3, 2, 1, 0],
            ),
        ];
        for (cardinality, slice, expected) in cases {
            assert_eq!(
                expand_slice(slice, cardinality).unwrap(),
                expected,
                "{slice:?} over {cardinality} entries"
            );
        }
    }

    #[test]
    fn expand_slice_refuses_a_zero_step() {
        assert_eq!(
            expand_slice(bounds(None, None, Some(0)), 4).unwrap_err(),
            "slice() step must not be zero"
        );
    }

    #[test]
    fn test_resolve_select_terms_empty() {
        assert!(
            resolve_select_terms(&[], Some(&neighbor_layout()), 3)
                .unwrap()
                .is_empty()
        );
    }
}
