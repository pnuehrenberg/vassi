//! The arrays a kernel reads.

use ndarray::{ArrayView1, ArrayView2, ArrayView3, Axis};
use std::collections::HashMap;
use std::fmt;

/// The array shape one of the `add` methods of [`InputData`] accepts.
///
/// A source of scalars has no axis for the components: `(T, N, 1)` is refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SourceShape {
    /// `(T, N, 2)`: a temporal source of points or vectors.
    Temporal,
    /// `(T, N)`: a temporal source of scalars.
    TemporalScalar,
    /// `(N, 2)`: a static source of points or vectors.
    Static,
    /// `(N,)`: a static source of scalars.
    StaticScalar,
}

impl SourceShape {
    pub fn accepts(self, shape: &[usize]) -> bool {
        shape.len() == self.rank()
            && match self {
                SourceShape::Temporal => shape[2] == 2,
                SourceShape::Static => shape[1] == 2,
                SourceShape::TemporalScalar | SourceShape::StaticScalar => true,
            }
    }

    /// Number of axes the accepted shape has.
    fn rank(self) -> usize {
        match self {
            SourceShape::Temporal => 3,
            SourceShape::TemporalScalar | SourceShape::Static => 2,
            SourceShape::StaticScalar => 1,
        }
    }

    /// Whether sources of this shape carry a leading time axis.
    pub fn is_temporal(self) -> bool {
        matches!(self, SourceShape::Temporal | SourceShape::TemporalScalar)
    }
}

impl fmt::Display for SourceShape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SourceShape::Temporal => write!(f, "(T, N, 2)"),
            SourceShape::TemporalScalar => write!(f, "(T, N)"),
            SourceShape::Static => write!(f, "(N, 2)"),
            SourceShape::StaticScalar => write!(f, "(N,)"),
        }
    }
}

impl SourceShape {
    /// The meaning of the letters in the shape.
    fn legend(self) -> &'static str {
        match self {
            SourceShape::Temporal => {
                "T is the number of timestamps and N the number of points or vectors"
            }
            SourceShape::TemporalScalar => {
                "T is the number of timestamps and N the number of features"
            }
            SourceShape::Static => "N is the number of points or vectors",
            SourceShape::StaticScalar => "N is the number of features",
        }
    }
}

/// A shape as numpy prints it: `(5, 4, 2)`, `(4,)`.
fn format_shape(shape: &[usize]) -> String {
    let extents: Vec<String> = shape.iter().map(|n| n.to_string()).collect();
    match shape.len() {
        1 => format!("({},)", extents[0]),
        _ => format!("({})", extents.join(", ")),
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum InputError {
    /// A source with the same name already exists.
    DuplicateSource { name: String },
    /// The number of timestamps differs from the other sources.
    TemporalMismatch {
        name: String,
        expected: usize,
        got: usize,
    },
    /// The method does not accept this shape.
    ShapeMismatch {
        name: String,
        expected: SourceShape,
        got: Vec<usize>,
    },
}

impl fmt::Display for InputError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            InputError::DuplicateSource { name } => {
                write!(f, "Duplicate source name '{name}': source already exists")
            }
            InputError::TemporalMismatch {
                name,
                expected,
                got,
            } => {
                write!(
                    f,
                    "Source '{name}' has {got} timestamps, but the sources added before it \
                     have {expected}"
                )
            }
            InputError::ShapeMismatch {
                name,
                expected,
                got,
            } => {
                write!(
                    f,
                    "Shape mismatch for source '{name}': expected {expected}, got {}. {}",
                    format_shape(got),
                    expected.legend()
                )
            }
        }
    }
}

impl std::error::Error for InputError {}

/// Check a source before it is added, in Rust and in Python.
///
/// `existing_t_len` is the number of timestamps of the other temporal sources,
/// and `None` for a static source and for the first temporal one.
///
/// # Errors
/// - Returns `InputError::DuplicateSource` if a source with the same name already exists
/// - Returns `InputError::ShapeMismatch` if `accepts` does not accept `shape`
/// - Returns `InputError::TemporalMismatch` if the T dimension differs from the other sources
pub fn validate_source_addition<'a>(
    name: &str,
    shape: &[usize],
    accepts: SourceShape,
    existing_names: impl Iterator<Item = &'a String>,
    existing_t_len: Option<usize>,
) -> Result<(), InputError> {
    for existing_name in existing_names {
        if existing_name == name {
            return Err(InputError::DuplicateSource {
                name: name.to_string(),
            });
        }
    }

    // The compiled code would read outside an array of another shape.
    if !accepts.accepts(shape) {
        return Err(InputError::ShapeMismatch {
            name: name.to_string(),
            expected: accepts,
            got: shape.to_vec(),
        });
    }

    if let Some(expected) = existing_t_len
        && shape[0] != expected
    {
        return Err(InputError::TemporalMismatch {
            name: name.to_string(),
            expected,
            got: shape[0],
        });
    }

    Ok(())
}

/// Views of the arrays a kernel reads, by name.
///
/// A source of scalars is stored with a last axis of extent 1. The last extent of
/// every view is the number of values per point.
#[derive(Clone, Debug)]
pub struct InputData<'a> {
    sources: HashMap<String, ArrayView3<'a, f64>>,
    static_sources: HashMap<String, ArrayView2<'a, f64>>,
}

impl<'a> InputData<'a> {
    /// An empty container.
    ///
    /// ```ignore
    /// let inputs = InputData::new()
    ///     .add("human", human_data.view())?
    ///     .add("dog", dog_data.view())?
    ///     .add_static("reference", ref_data.view())?;
    /// ```
    pub fn new() -> Self {
        Self {
            sources: HashMap::new(),
            static_sources: HashMap::new(),
        }
    }

    /// Add a temporal source of points or vectors, shaped `(T, N, 2)`.
    ///
    /// Returns a new container and leaves this one unchanged, as every `add*`
    /// method does. The arrays are not copied.
    ///
    /// # Errors
    /// - Returns `InputError::DuplicateSource` if a source with the same name already exists
    ///   (in either temporal or static sources).
    /// - Returns `InputError::ShapeMismatch` if `data` is not `(T, N, 2)`.
    /// - Returns `InputError::TemporalMismatch` if the T dimension differs from the other sources.
    pub fn add(
        &self,
        name: impl Into<String>,
        data: ArrayView3<'a, f64>,
    ) -> Result<Self, InputError> {
        let name = name.into();
        self.validate(&name, data.shape(), SourceShape::Temporal)?;
        Ok(self.with_temporal(name, data))
    }

    /// Add a temporal source of scalars, shaped `(T, N)`.
    ///
    /// # Errors
    /// - Returns `InputError::DuplicateSource` if a source with the same name already exists
    ///   (in either temporal or static sources).
    /// - Returns `InputError::ShapeMismatch` if `data` is not `(T, N)`.
    /// - Returns `InputError::TemporalMismatch` if the T dimension differs from the other sources.
    pub fn add_scalar(
        &self,
        name: impl Into<String>,
        data: ArrayView2<'a, f64>,
    ) -> Result<Self, InputError> {
        let name = name.into();
        self.validate(&name, data.shape(), SourceShape::TemporalScalar)?;
        Ok(self.with_temporal(name, data.insert_axis(Axis(2))))
    }

    /// A container of sources that `validate_source_addition` checked before.
    pub fn from_views(
        sources: impl IntoIterator<Item = (String, ArrayView3<'a, f64>)>,
        static_sources: impl IntoIterator<Item = (String, ArrayView2<'a, f64>)>,
    ) -> Self {
        Self {
            sources: sources.into_iter().collect(),
            static_sources: static_sources.into_iter().collect(),
        }
    }

    pub fn get(&self, name: &str) -> Option<&ArrayView3<'a, f64>> {
        self.sources.get(name)
    }

    /// Add a static source of points or vectors, shaped `(N, 2)`. It has the same
    /// value at every timestamp.
    ///
    /// # Errors
    /// - Returns `InputError::DuplicateSource` if a source with the same name
    ///   already exists (in either temporal or static sources).
    /// - Returns `InputError::ShapeMismatch` if `data` is not `(N, 2)`.
    pub fn add_static(
        &self,
        name: impl Into<String>,
        data: ArrayView2<'a, f64>,
    ) -> Result<Self, InputError> {
        let name = name.into();
        self.validate(&name, data.shape(), SourceShape::Static)?;
        Ok(self.with_static(name, data))
    }

    /// Add a static source of scalars, shaped `(N,)`.
    ///
    /// # Errors
    /// - Returns `InputError::DuplicateSource` if a source with the same name
    ///   already exists (in either temporal or static sources).
    /// - Returns `InputError::ShapeMismatch` if `data` is not `(N,)`.
    pub fn add_static_scalar(
        &self,
        name: impl Into<String>,
        data: ArrayView1<'a, f64>,
    ) -> Result<Self, InputError> {
        let name = name.into();
        self.validate(&name, data.shape(), SourceShape::StaticScalar)?;
        Ok(self.with_static(name, data.insert_axis(Axis(1))))
    }

    fn validate(
        &self,
        name: &str,
        shape: &[usize],
        accepts: SourceShape,
    ) -> Result<(), InputError> {
        let existing_t_len =
            (accepts.is_temporal() && !self.sources.is_empty()).then(|| self.t_len());
        validate_source_addition(
            name,
            shape,
            accepts,
            self.sources.keys().chain(self.static_sources.keys()),
            existing_t_len,
        )
    }

    /// This container with one more temporal source, which was checked before.
    fn with_temporal(&self, name: String, data: ArrayView3<'a, f64>) -> Self {
        let mut sources = self.sources.clone();
        sources.insert(name, data);
        Self {
            sources,
            static_sources: self.static_sources.clone(),
        }
    }

    /// This container with one more static source, which was checked before.
    fn with_static(&self, name: String, data: ArrayView2<'a, f64>) -> Self {
        let mut static_sources = self.static_sources.clone();
        static_sources.insert(name, data);
        Self {
            sources: self.sources.clone(),
            static_sources,
        }
    }

    pub fn get_static(&self, name: &str) -> Option<&ArrayView2<'a, f64>> {
        self.static_sources.get(name)
    }

    /// The number of timestamps, the same for all sources, or 0 without one.
    pub fn t_len(&self) -> usize {
        self.sources
            .values()
            .next()
            .map(|d| d.shape()[0])
            .unwrap_or(0)
    }

    /// Names of the temporal sources, in no fixed order
    pub fn source_names(&self) -> Vec<&String> {
        self.sources.keys().collect()
    }

    /// Names of the static sources, in no fixed order
    pub fn static_source_names(&self) -> Vec<&String> {
        self.static_sources.keys().collect()
    }

    /// The views of the temporal sources `names`, or `None` if one is missing.
    pub fn resolve_sources<S: AsRef<str>>(&self, names: &[S]) -> Option<Vec<ArrayView3<'a, f64>>> {
        names
            .iter()
            .map(|name| self.sources.get(name.as_ref()).copied())
            .collect()
    }

    /// The views of the static sources `names`, or `None` if one is missing.
    pub fn resolve_static_sources<S: AsRef<str>>(
        &self,
        names: &[S],
    ) -> Option<Vec<ArrayView2<'a, f64>>> {
        names
            .iter()
            .map(|name| self.static_sources.get(name.as_ref()).copied())
            .collect()
    }
}

impl Default for InputData<'_> {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{Array2, Array3, array};

    fn make_test_data() -> Array3<f64> {
        array![
            [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [3.0, 4.0]],
            [[1.0, 1.0], [2.0, 1.0], [1.0, 2.0], [4.0, 5.0]],
            [[2.0, 2.0], [3.0, 2.0], [2.0, 3.0], [5.0, 6.0]],
            [[3.0, 3.0], [4.0, 3.0], [3.0, 4.0], [6.0, 7.0]],
            [[4.0, 4.0], [5.0, 4.0], [4.0, 5.0], [7.0, 8.0]],
        ]
    }

    #[test]
    fn test_input_data_builder() {
        let data = make_test_data();
        let inputs = InputData::new().add("pose", data.view()).unwrap();

        assert_eq!(inputs.t_len(), 5);
        assert!(inputs.get("pose").is_some());
        assert!(inputs.get("other").is_none());
    }

    #[test]
    fn test_input_data_multi_source() {
        let human_data = make_test_data();
        let dog_data = make_test_data();

        let inputs = InputData::new()
            .add("human", human_data.view())
            .unwrap()
            .add("dog", dog_data.view())
            .unwrap();

        assert_eq!(inputs.t_len(), 5);
        assert!(inputs.get("human").is_some());
        assert!(inputs.get("dog").is_some());
        assert_eq!(inputs.source_names().len(), 2);
    }

    #[test]
    fn test_input_data_temporal_mismatch() {
        let data_5_timestamps = make_test_data();
        let data_3_frames: Array3<f64> = array![
            [[0.0, 0.0], [1.0, 0.0]],
            [[1.0, 1.0], [2.0, 1.0]],
            [[2.0, 2.0], [3.0, 2.0]],
        ]; // 3 timestamps

        let result = InputData::new()
            .add("human", data_5_timestamps.view())
            .unwrap()
            .add("dog", data_3_frames.view());

        assert!(matches!(
            result,
            Err(InputError::TemporalMismatch {
                name,
                expected: 5,
                got: 3,
            }) if name == "dog"
        ));
    }

    #[test]
    fn test_input_data_duplicate_name() {
        let data = make_test_data();
        let result = InputData::new()
            .add("pose", data.view())
            .unwrap()
            .add("pose", data.view());

        assert!(matches!(
            result,
            Err(InputError::DuplicateSource { name }) if name == "pose"
        ));
    }

    #[test]
    fn test_add_rejects_trailing_axis_other_than_two() {
        // The compiled code would read outside such an array.
        for trailing in [1usize, 3] {
            let data = Array3::<f64>::zeros((5, 4, trailing));
            let result = InputData::new().add("pose", data.view());
            assert!(
                matches!(
                    &result,
                    Err(InputError::ShapeMismatch { name, expected, got })
                        if name == "pose"
                            && *expected == SourceShape::Temporal
                            && got == &[5, 4, trailing]
                ),
                "trailing {trailing} should be rejected, got {result:?}"
            );
        }
    }

    #[test]
    fn test_add_static_rejects_trailing_axis_other_than_two() {
        for trailing in [1usize, 3] {
            let data = Array2::<f64>::zeros((4, trailing));
            let result = InputData::new().add_static("reference", data.view());
            assert!(
                matches!(
                    &result,
                    Err(InputError::ShapeMismatch { name, expected, got })
                        if name == "reference"
                            && *expected == SourceShape::Static
                            && got == &[4, trailing]
                ),
                "trailing {trailing} should be rejected, got {result:?}"
            );
        }
    }

    #[test]
    fn test_shape_mismatch_message_names_both_shapes() {
        let data = Array3::<f64>::zeros((5, 4, 3));
        let message = InputData::new()
            .add("pose", data.view())
            .expect_err("trailing axis 3 is rejected")
            .to_string();
        assert_eq!(
            message,
            "Shape mismatch for source 'pose': expected (T, N, 2), got (5, 4, 3). \
             T is the number of timestamps and N the number of points or vectors"
        );
    }

    #[test]
    fn test_input_data_persistence() {
        let data = make_test_data();
        let empty = InputData::new();
        let with_pose = empty.add("pose", data.view()).unwrap();

        assert_eq!(empty.source_names().len(), 0);
        assert_eq!(with_pose.source_names().len(), 1);
    }

    fn make_static_test_data() -> Array2<f64> {
        array![[0.0, 0.0], [1.0, 0.0], [0.5, 0.5]]
    }

    #[test]
    fn test_input_data_static_source() {
        let static_data = make_static_test_data();
        let inputs = InputData::new()
            .add_static("reference", static_data.view())
            .unwrap();

        assert!(inputs.get_static("reference").is_some());
        assert!(inputs.get_static("other").is_none());
        assert_eq!(inputs.static_source_names().len(), 1);
    }

    #[test]
    fn test_input_data_mixed_sources() {
        let temporal_data = make_test_data();
        let static_data = make_static_test_data();

        let inputs = InputData::new()
            .add("pose", temporal_data.view())
            .unwrap()
            .add_static("reference", static_data.view())
            .unwrap();

        assert!(inputs.get("pose").is_some());
        assert!(inputs.get_static("reference").is_some());
        assert_eq!(inputs.source_names().len(), 1);
        assert_eq!(inputs.static_source_names().len(), 1);
    }

    #[test]
    fn test_static_duplicate_with_temporal() {
        let temporal_data = make_test_data();
        let static_data = make_static_test_data();

        let result = InputData::new()
            .add("pose", temporal_data.view())
            .unwrap()
            .add_static("pose", static_data.view());

        assert!(matches!(
            result,
            Err(InputError::DuplicateSource { name }) if name == "pose"
        ));
    }

    #[test]
    fn test_temporal_duplicate_with_static() {
        let temporal_data = make_test_data();
        let static_data = make_static_test_data();

        let result = InputData::new()
            .add_static("pose", static_data.view())
            .unwrap()
            .add("pose", temporal_data.view());

        assert!(matches!(
            result,
            Err(InputError::DuplicateSource { name }) if name == "pose"
        ));
    }

    #[test]
    fn test_static_source_persistence() {
        let static_data = make_static_test_data();
        let empty = InputData::new();
        let with_ref = empty.add_static("reference", static_data.view()).unwrap();

        assert_eq!(empty.static_source_names().len(), 0);
        assert_eq!(with_ref.static_source_names().len(), 1);
    }

    #[test]
    fn test_resolve_sources_ordering() {
        let data1 = make_test_data();
        let data2 = array![
            [[10.0, 10.0], [11.0, 10.0], [10.0, 11.0], [13.0, 14.0]],
            [[11.0, 11.0], [12.0, 11.0], [11.0, 12.0], [14.0, 15.0]],
            [[12.0, 12.0], [13.0, 12.0], [12.0, 13.0], [15.0, 16.0]],
            [[13.0, 13.0], [14.0, 13.0], [13.0, 14.0], [16.0, 17.0]],
            [[14.0, 14.0], [15.0, 14.0], [14.0, 15.0], [17.0, 18.0]],
        ];

        let inputs = InputData::from_views(
            vec![
                ("alpha".to_string(), data1.view()),
                ("beta".to_string(), data2.view()),
            ],
            vec![],
        );

        let resolved = inputs.resolve_sources(&["beta", "alpha"]).unwrap();
        assert_eq!(resolved.len(), 2);
        assert_eq!(resolved[0][[0, 0, 0]], 10.0);
        assert_eq!(resolved[1][[0, 0, 0]], 0.0);
    }

    #[test]
    fn test_resolve_sources_missing() {
        let data = make_test_data();
        let inputs = InputData::from_views(vec![("pose".to_string(), data.view())], vec![]);
        assert!(inputs.resolve_sources(&["missing"]).is_none());
    }

    #[test]
    fn test_input_data_from_views() {
        let data1 = make_test_data();
        let data2 = make_test_data();
        let static_data = make_static_test_data();

        let temporal = vec![
            ("human".to_string(), data1.view()),
            ("dog".to_string(), data2.view()),
        ];
        let statics = vec![("reference".to_string(), static_data.view())];

        let inputs = InputData::from_views(temporal, statics);
        assert_eq!(inputs.t_len(), 5);
        assert!(inputs.get("human").is_some());
        assert!(inputs.get("dog").is_some());
        assert!(inputs.get_static("reference").is_some());
    }
}
