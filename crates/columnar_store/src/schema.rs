use std::collections::{BTreeSet, HashMap};
use std::path::Path;

use crate::error::{Error, MissingColumn, Result, SchemaDifference};
use crate::types::{ColumnKey, ColumnShape, DType, DiscreteScalar};

/// Immutable column schema shared across all stores and views.
#[derive(Clone, Debug, PartialEq)]
pub struct Schema {
    /// The full set of valid column names.
    pub keys: BTreeSet<ColumnKey>,

    /// Column data types.
    pub column_dtypes: HashMap<ColumnKey, DType>,

    /// Column shapes.
    pub column_shapes: HashMap<ColumnKey, ColumnShape>,
}

impl Default for Schema {
    fn default() -> Self {
        Self::new()
    }
}

impl Schema {
    /// Create an empty schema.
    pub fn new() -> Self {
        Self {
            keys: BTreeSet::new(),
            column_dtypes: HashMap::new(),
            column_shapes: HashMap::new(),
        }
    }

    /// Add a column with explicit dtype and shape.
    ///
    /// # Example
    /// ```
    /// use columnar_store::{Schema, DType, ColumnShape, Result};
    /// # fn main() -> Result<()> {
    /// let schema = Schema::new()
    ///     .column("x", DType::F64, ColumnShape::Scalar)?
    ///     .column("y", DType::I64, ColumnShape::Scalar)?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn column(
        &self,
        name: impl Into<ColumnKey>,
        dtype: DType,
        shape: ColumnShape,
    ) -> Result<Self> {
        let col_key = name.into();
        if self.keys.contains(&col_key) {
            return Err(Error::DuplicateColumn(col_key));
        }
        let mut schema = self.clone();
        schema.keys.insert(col_key.clone());
        schema.column_dtypes.insert(col_key.clone(), dtype);
        schema.column_shapes.insert(col_key, shape);
        Ok(schema)
    }

    /// Return a new `Schema` containing only the requested keys.
    ///
    /// # Errors
    ///
    /// Returns [`Error::MissingKey`] for the first requested key that is
    /// not present in `self.keys`.
    pub fn select_keys(&self, keys: &BTreeSet<ColumnKey>) -> Result<Self> {
        if let Some(missing) = keys.iter().find(|k| !self.keys.contains(*k)) {
            return Err(self.missing(missing));
        }

        let column_dtypes = self
            .column_dtypes
            .iter()
            .filter(|(k, _)| keys.contains(*k))
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();

        let column_shapes = self
            .column_shapes
            .iter()
            .filter(|(k, _)| keys.contains(*k))
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();

        Ok(Self {
            keys: keys.clone(),
            column_dtypes,
            column_shapes,
        })
    }

    /// The error for a column that this schema does not declare.
    pub(crate) fn missing(&self, key: &ColumnKey) -> Error {
        Error::MissingKey(MissingColumn {
            key: key.clone(),
            owner: "schema",
            declared: false,
            columns: self.keys.iter().cloned().collect(),
        })
    }

    /// A group as a message names it, for example `actor 'mouse', recipient 3`.
    /// `values` has one value for each of the `keys`.
    pub fn describe_group(&self, keys: &[ColumnKey], values: &[DiscreteScalar]) -> String {
        let parts: Vec<String> = keys
            .iter()
            .zip(values)
            .map(|(key, value)| {
                let value = self
                    .dtype_for(key)
                    .map_or_else(|_| value.to_string(), |dtype| dtype.describe_value(value));
                format!("{key} {value}")
            })
            .collect();
        parts.join(", ")
    }

    /// Get the dtype for a column.
    ///
    /// # Errors
    ///
    /// Returns [`Error::MissingKey`] when `key` is not in `self.keys`.
    pub fn dtype_for(&self, key: &ColumnKey) -> Result<&DType> {
        self.column_dtypes.get(key).ok_or_else(|| self.missing(key))
    }

    /// Get the shape for a column.
    ///
    /// # Errors
    ///
    /// Returns [`Error::MissingKey`] when `key` is not in `self.keys`.
    pub fn shape_for(&self, key: &ColumnKey) -> Result<&ColumnShape> {
        self.column_shapes.get(key).ok_or_else(|| self.missing(key))
    }

    /// Read a `Schema` and its schema-level `extra_metadata` from an Arrow
    /// IPC file at `path` without reading any column data.
    ///
    /// The file has to be one that `DataStore::from_file` accepts, except that
    /// it may hold no record batch.
    ///
    /// This is the canonical low-level entry point for loading a schema
    /// from disk. A crate that stores metadata in `extra_metadata`, such as
    /// `trajectory`, calls this directly to build its typed schema. When the
    /// metadata is not needed, prefer [`Schema::from_file`].
    pub fn from_file_with_metadata(
        path: impl AsRef<Path>,
    ) -> Result<(Self, HashMap<String, String>)> {
        crate::storage::ipc_reader::read_schema_from_file(path)
    }

    /// Read a `Schema` from an Arrow IPC file at `path`, discarding any
    /// schema-level `extra_metadata`.
    ///
    /// Thin wrapper around [`Schema::from_file_with_metadata`]. Use that
    /// method directly if you need the `extra_metadata` written by
    /// `DataStore::to_file`.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_file_with_metadata(path).map(|(schema, _)| schema)
    }

    /// Returns true if this schema is a superset of `other`:
    /// all keys in `other` exist in `self` with the same dtype and shape.
    /// `self` may have additional keys not in `other`.
    pub fn is_superset_of(&self, other: &Schema) -> bool {
        other.first_unmet(self).is_none()
    }

    /// The first column of this schema that `other` does not declare in the same way.
    pub(crate) fn first_unmet(&self, other: &Schema) -> Option<SchemaDifference> {
        self.differences(other)
            .find(|difference| !matches!(difference, SchemaDifference::OnlyInSecond(_)))
    }

    /// The columns that this schema, the first one, and `other`, the second one, do
    /// not both declare in the same way, in the order of their names.
    pub fn differences<'a>(
        &'a self,
        other: &'a Schema,
    ) -> impl Iterator<Item = SchemaDifference> + 'a {
        self.keys.union(&other.keys).filter_map(move |key| {
            let dtypes = [self, other].map(|schema| schema.column_dtypes.get(key));
            let (dtype, other_dtype) = match dtypes {
                [Some(dtype), Some(other_dtype)] => (dtype, other_dtype),
                [_, None] => return Some(SchemaDifference::OnlyInFirst(key.clone())),
                [None, _] => return Some(SchemaDifference::OnlyInSecond(key.clone())),
            };
            if dtype != other_dtype {
                return Some(SchemaDifference::DType {
                    key: key.clone(),
                    dtypes: [dtype, other_dtype].map(DType::clone),
                });
            }
            let shapes = [self, other].map(|schema| &schema.column_shapes[key]);
            (shapes[0] != shapes[1]).then(|| SchemaDifference::Shape {
                key: key.clone(),
                shapes: shapes.map(|shape| shape.trailing_dims().to_vec()),
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schema_minimal() {
        let schema = Schema::new()
            .column("x", DType::F64, ColumnShape::Scalar)
            .unwrap()
            .column("y", DType::F64, ColumnShape::Scalar)
            .unwrap();
        assert_eq!(schema.keys.len(), 2);
    }

    #[test]
    fn schema_equality() {
        let a = Schema::new()
            .column("x", DType::F64, ColumnShape::Scalar)
            .unwrap()
            .column("y", DType::F64, ColumnShape::Scalar)
            .unwrap();
        let b = Schema::new()
            .column("x", DType::F64, ColumnShape::Scalar)
            .unwrap()
            .column("y", DType::F64, ColumnShape::Scalar)
            .unwrap();
        assert_eq!(a, b);
    }

    #[test]
    fn schema_equality_independent_of_insertion_order() {
        let a = Schema::new()
            .column("x", DType::F64, ColumnShape::Scalar)
            .unwrap()
            .column("y", DType::I64, ColumnShape::Scalar)
            .unwrap();
        let b = Schema::new()
            .column("y", DType::I64, ColumnShape::Scalar)
            .unwrap()
            .column("x", DType::F64, ColumnShape::Scalar)
            .unwrap();
        assert_eq!(a, b);
    }

    #[test]
    fn schema_inequality_different_keys() {
        let a = Schema::new()
            .column("x", DType::F64, ColumnShape::Scalar)
            .unwrap()
            .column("y", DType::F64, ColumnShape::Scalar)
            .unwrap();
        let b = Schema::new()
            .column("x", DType::F64, ColumnShape::Scalar)
            .unwrap()
            .column("z", DType::F64, ColumnShape::Scalar)
            .unwrap();
        assert_ne!(a, b);
    }

    #[test]
    fn schema_behind_arc() {
        use std::sync::Arc;
        let schema = Arc::new(
            Schema::new()
                .column("x", DType::F64, ColumnShape::Scalar)
                .unwrap(),
        );
        let schema2 = Arc::clone(&schema);
        assert_eq!(schema.keys, schema2.keys);
    }

    #[test]
    fn schema_clone() {
        let schema = Schema::new()
            .column("a", DType::F64, ColumnShape::Scalar)
            .unwrap()
            .column("b", DType::F64, ColumnShape::Scalar)
            .unwrap();
        let schema2 = schema.clone();
        assert_eq!(schema, schema2);
    }

    #[test]
    fn schema_duplicate_column_error() {
        let result = Schema::new()
            .column("x", DType::F64, ColumnShape::Scalar)
            .unwrap()
            .column("x", DType::F64, ColumnShape::Scalar);
        assert!(result.is_err());
        match result.unwrap_err() {
            Error::DuplicateColumn(k) => assert_eq!(k, ColumnKey::new("x")),
            e => panic!("expected DuplicateColumn, got {e}"),
        }
    }

    #[test]
    fn schema_dtype_and_shape_accessors() {
        let schema = Schema::new()
            .column("keypoints", DType::F64, ColumnShape::Fixed(vec![17, 2]))
            .unwrap()
            .column("x", DType::F64, ColumnShape::Scalar)
            .unwrap();

        assert_eq!(
            schema.dtype_for(&ColumnKey::new("keypoints")).unwrap(),
            &DType::F64
        );
        assert_eq!(schema.dtype_for(&ColumnKey::new("x")).unwrap(), &DType::F64);
        assert!(matches!(
            schema.dtype_for(&ColumnKey::new("unknown")),
            Err(Error::MissingKey(_))
        ));

        assert_eq!(
            schema.shape_for(&ColumnKey::new("keypoints")).unwrap(),
            &ColumnShape::Fixed(vec![17, 2])
        );
        assert_eq!(
            schema.shape_for(&ColumnKey::new("x")).unwrap(),
            &ColumnShape::Scalar
        );
        assert!(matches!(
            schema.shape_for(&ColumnKey::new("unknown")),
            Err(Error::MissingKey(_))
        ));
    }

    #[test]
    fn schema_nd_column() {
        let schema = Schema::new()
            .column("keypoints", DType::F64, ColumnShape::Fixed(vec![17, 2]))
            .unwrap()
            .column("x", DType::F64, ColumnShape::Scalar)
            .unwrap();

        assert_eq!(schema.keys.len(), 2);
        assert_eq!(
            schema.shape_for(&ColumnKey::new("keypoints")).unwrap(),
            &ColumnShape::Fixed(vec![17, 2])
        );
    }

    #[test]
    fn schema_dtype_inferred_from_typed_key() {
        let schema = Schema::new()
            .column("float_col", DType::F64, ColumnShape::Scalar)
            .unwrap()
            .column("int_col", DType::I64, ColumnShape::Scalar)
            .unwrap();

        assert_eq!(
            schema.dtype_for(&ColumnKey::new("float_col")).unwrap(),
            &DType::F64
        );
        assert_eq!(
            schema.dtype_for(&ColumnKey::new("int_col")).unwrap(),
            &DType::I64
        );
    }

    // --- is_superset_of tests ---

    #[test]
    fn is_superset_of_equal_schemas() {
        let schema = Schema::new()
            .column("x", DType::F64, ColumnShape::Scalar)
            .unwrap()
            .column("y", DType::I64, ColumnShape::Scalar)
            .unwrap();
        assert!(schema.is_superset_of(&schema));
    }

    #[test]
    fn is_superset_of_true_when_superset() {
        let small = Schema::new()
            .column("x", DType::F64, ColumnShape::Scalar)
            .unwrap();
        let big = Schema::new()
            .column("x", DType::F64, ColumnShape::Scalar)
            .unwrap()
            .column("y", DType::I64, ColumnShape::Scalar)
            .unwrap();
        assert!(big.is_superset_of(&small));
    }

    #[test]
    fn is_superset_of_false_missing_key() {
        let small = Schema::new()
            .column("x", DType::F64, ColumnShape::Scalar)
            .unwrap()
            .column("z", DType::F64, ColumnShape::Scalar)
            .unwrap();
        let big = Schema::new()
            .column("x", DType::F64, ColumnShape::Scalar)
            .unwrap()
            .column("y", DType::I64, ColumnShape::Scalar)
            .unwrap();
        assert!(!big.is_superset_of(&small));
    }

    #[test]
    fn is_superset_of_false_wrong_dtype() {
        let a = Schema::new()
            .column("x", DType::F64, ColumnShape::Scalar)
            .unwrap();
        let b = Schema::new()
            .column("x", DType::I64, ColumnShape::Scalar)
            .unwrap();
        assert!(!a.is_superset_of(&b));
    }

    #[test]
    fn is_superset_of_false_wrong_shape() {
        let a = Schema::new()
            .column("x", DType::F64, ColumnShape::Scalar)
            .unwrap();
        let b = Schema::new()
            .column("x", DType::F64, ColumnShape::Fixed(vec![3]))
            .unwrap();
        assert!(!a.is_superset_of(&b));
    }

    // --- select_keys tests ---

    fn make_schema() -> Schema {
        Schema::new()
            .column("x", DType::F64, ColumnShape::Scalar)
            .unwrap()
            .column("y", DType::F64, ColumnShape::Scalar)
            .unwrap()
            .column("group", DType::I64, ColumnShape::Scalar)
            .unwrap()
    }

    #[test]
    fn select_keys_basic_subset() {
        let schema = make_schema();
        let keys: BTreeSet<ColumnKey> = ["x", "y"].iter().map(|s| ColumnKey::new(*s)).collect();
        let sub = schema.select_keys(&keys).unwrap();
        assert_eq!(sub.keys, keys);
        assert!(sub.column_dtypes.contains_key(&ColumnKey::new("x")));
        assert!(sub.column_dtypes.contains_key(&ColumnKey::new("y")));
        assert!(sub.column_shapes.contains_key(&ColumnKey::new("x")));
        assert!(sub.column_shapes.contains_key(&ColumnKey::new("y")));
        assert!(!sub.column_dtypes.contains_key(&ColumnKey::new("group")));
    }

    #[test]
    fn select_keys_empty_set_returns_empty_schema() {
        let schema = make_schema();
        let keys: BTreeSet<ColumnKey> = BTreeSet::new();
        let sub = schema.select_keys(&keys).unwrap();
        assert!(sub.keys.is_empty());
        assert!(sub.column_dtypes.is_empty());
        assert!(sub.column_shapes.is_empty());
    }

    #[test]
    fn select_keys_unknown_key_errors() {
        let schema = make_schema();
        let keys: BTreeSet<ColumnKey> = ["x", "nonexistent"]
            .iter()
            .map(|s| ColumnKey::new(*s))
            .collect();
        match schema.select_keys(&keys) {
            Err(Error::MissingKey(missing)) => assert_eq!(missing.as_str(), "nonexistent"),
            other => panic!("expected MissingKey, got {other:?}"),
        }
    }
}
