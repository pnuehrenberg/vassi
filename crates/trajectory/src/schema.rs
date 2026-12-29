use std::collections::{BTreeSet, HashMap};
use std::ops::Deref;
use std::path::Path;
use std::sync::Arc;

use columnar_store::{ColumnKey, ColumnShape, DType, DataStore};

use crate::error::{Error, Result};
use crate::types::Timestep;

/// Metadata key of a [`Timestep::Integer`].
const TIMESTEP_INT: &str = "timestep_int";

/// Metadata key of a [`Timestep::Float`]. `f64::to_string` writes 2.0 as "2", which
/// reads like an integer.
const TIMESTEP_FLOAT: &str = "timestep_float";

/// Every metadata key that a [`Schema`] writes.
const METADATA_KEYS: [&str; 5] = [
    "timestamp_key",
    "identity_key",
    "group_key",
    TIMESTEP_INT,
    TIMESTEP_FLOAT,
];

/// Time-series schema wrapping a columnar store [`Schema`](columnar_store::Schema).
///
/// Adds `timestamp_key`, `identity_key`, `group_key`, and `timestep` metadata
/// on top of the base column schema. Derefs to `columnar_store::Schema` so
/// all storage methods (`.column()`, `.dtype_for()`, etc.) are available directly.
#[derive(Clone, Debug)]
pub struct Schema {
    inner: Arc<columnar_store::Schema>,
    pub timestamp_key: Option<ColumnKey>,
    pub identity_key: Option<ColumnKey>,
    pub group_key: Option<ColumnKey>,
    pub timestep: Option<Timestep>,
}

impl PartialEq for Schema {
    fn eq(&self, other: &Self) -> bool {
        *self.inner == *other.inner
            && self.timestamp_key == other.timestamp_key
            && self.identity_key == other.identity_key
            && self.group_key == other.group_key
            && self.timestep == other.timestep
    }
}

impl Deref for Schema {
    type Target = columnar_store::Schema;
    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl Schema {
    /// Create a new trajectory schema with an empty column schema.
    pub fn new() -> Self {
        Self {
            inner: Arc::new(columnar_store::Schema::new()),
            timestamp_key: None,
            identity_key: None,
            group_key: None,
            timestep: None,
        }
    }

    /// Create a trajectory schema wrapping an existing store schema.
    pub fn from_store_schema(schema: Arc<columnar_store::Schema>) -> Self {
        Self {
            inner: schema,
            timestamp_key: None,
            identity_key: None,
            group_key: None,
            timestep: None,
        }
    }

    /// Get the underlying store schema Arc.
    pub fn store_schema(&self) -> &Arc<columnar_store::Schema> {
        &self.inner
    }

    /// Read a trajectory `Schema` and the full schema-level
    /// `extra_metadata` from an Arrow IPC file at `path`.
    ///
    /// Parses only the file's schema (not record batches) and the
    /// schema-level metadata where `timestamp_key`, `identity_key`,
    /// `group_key`, and `timestep` are persisted by `to_store_metadata`.
    /// Equivalent to `DataStore::from_file` followed by
    /// `Schema::from_store_metadata`, but without paying the cost of
    /// decoding column data.
    ///
    /// Returns both the reconstructed `Schema` and the raw
    /// `extra_metadata` map so callers can preserve arbitrary user keys
    /// (anything beyond the trajectory metadata) through a roundtrip.
    /// When the raw map is not needed, prefer [`Schema::from_file`].
    pub fn from_file_with_metadata(
        path: impl AsRef<Path>,
    ) -> Result<(Self, HashMap<String, String>)> {
        let (store_schema, extra_metadata) =
            columnar_store::Schema::from_file_with_metadata(path).map_err(Error::from)?;
        let schema = Self::from_store_metadata(Arc::new(store_schema), &extra_metadata)?;
        Ok((schema, extra_metadata))
    }

    /// Read a trajectory `Schema` from an Arrow IPC file at `path`,
    /// discarding any non-trajectory schema metadata.
    ///
    /// Thin wrapper around [`Schema::from_file_with_metadata`].
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_file_with_metadata(path).map(|(schema, _)| schema)
    }

    // --- Delegated builder methods (pass through to inner) ---

    /// Add a column to the schema.
    pub fn column(
        &self,
        name: impl Into<ColumnKey>,
        dtype: DType,
        shape: ColumnShape,
    ) -> Result<Self> {
        let new_inner = self.inner.column(name, dtype, shape)?;
        Ok(Self {
            inner: Arc::new(new_inner),
            timestamp_key: self.timestamp_key.clone(),
            identity_key: self.identity_key.clone(),
            group_key: self.group_key.clone(),
            timestep: self.timestep,
        })
    }

    // --- Timeseries-specific builder methods ---

    /// Set the timestamp key. Validates: key exists, dtype is F64, shape is Scalar.
    pub fn timestamp_key(&self, key: impl Into<ColumnKey>) -> Result<Self> {
        let key = key.into();
        if *self.inner.dtype_for(&key)? != DType::F64 || !self.inner.shape_for(&key)?.is_scalar() {
            return Err(Error::TimestampMustBeScalar(key));
        }
        Ok(Self {
            timestamp_key: Some(key),
            ..self.clone()
        })
    }

    /// Set the identity key. Validates: key exists, dtype is discrete (I64 or Categorical).
    pub fn identity_key(&self, key: impl Into<ColumnKey>) -> Result<Self> {
        let key = key.into();
        validate_discrete_key(&key, &self.inner)?;
        Ok(Self {
            identity_key: Some(key),
            ..self.clone()
        })
    }

    /// Set the group key. Validates: key exists, dtype is discrete (I64 or Categorical).
    pub fn group_key(&self, key: impl Into<ColumnKey>) -> Result<Self> {
        let key = key.into();
        validate_discrete_key(&key, &self.inner)?;
        Ok(Self {
            group_key: Some(key),
            ..self.clone()
        })
    }

    /// Set the default timestep, a positive and finite one. Requires timestamp_key
    /// to be set.
    pub fn timestep(&self, ts: Timestep) -> Result<Self> {
        if self.timestamp_key.is_none() {
            return Err(Error::NoTimestampKey);
        }
        Ok(Self {
            timestep: Some(ts.validated()?),
            ..self.clone()
        })
    }

    /// Filter to a subset of columns, preserving metadata keys that survive.
    ///
    /// # Errors
    ///
    /// Returns [`columnar_store::Error::MissingKey`] for the first
    /// requested key that is not in the inner schema.
    pub fn select_keys(&self, keys: &BTreeSet<ColumnKey>) -> Result<Self> {
        let new_inner = self.inner.select_keys(keys)?;
        let new_ts = self
            .timestamp_key
            .as_ref()
            .filter(|k| keys.contains(k))
            .cloned();
        let new_timestep = if new_ts.is_some() {
            self.timestep
        } else {
            None
        };
        let new_id = self
            .identity_key
            .as_ref()
            .filter(|k| keys.contains(k))
            .cloned();
        let new_group = self
            .group_key
            .as_ref()
            .filter(|k| keys.contains(k))
            .cloned();
        Ok(Self {
            inner: Arc::new(new_inner),
            timestamp_key: new_ts,
            identity_key: new_id,
            group_key: new_group,
            timestep: new_timestep,
        })
    }

    /// Validate timestamps in a DataStore (checks for duplicates).
    pub fn validate_timestamps(&self, store: &DataStore) -> Result<()> {
        if let Some(ref ts_key) = self.timestamp_key {
            let timestamps = store.column(ts_key)?.as_f64_view()?;
            crate::utils::validate_timestamps(timestamps.iter().copied())?;
        }
        Ok(())
    }

    /// Serialize trajectory-level metadata (timestamp_key, identity_key, group_key,
    /// timestep) into a `HashMap<String, String>` suitable for storage in a
    /// `DataStore`'s `extra_metadata`. The inverse of `from_store_metadata`.
    pub fn to_store_metadata(&self) -> HashMap<String, String> {
        let mut meta = HashMap::new();
        if let Some(key) = &self.timestamp_key {
            meta.insert("timestamp_key".to_string(), key.as_str().to_string());
        }
        if let Some(key) = &self.identity_key {
            meta.insert("identity_key".to_string(), key.as_str().to_string());
        }
        if let Some(key) = &self.group_key {
            meta.insert("group_key".to_string(), key.as_str().to_string());
        }
        meta.extend(self.timestep.map(timestep_entry));
        meta
    }

    /// `store` with metadata that declares the keys and the timestep of this schema, and
    /// no others. Entries of the user stay.
    pub(crate) fn describe(&self, store: Arc<DataStore>) -> Arc<DataStore> {
        let mut metadata = store.extra_metadata().clone();
        metadata.retain(|key, _| !METADATA_KEYS.contains(&key.as_str()));
        metadata.extend(self.to_store_metadata());
        if metadata == *store.extra_metadata() {
            return store;
        }
        Arc::new(store.with_extra_metadata(metadata))
    }

    /// Reconstruct a trajectory Schema from DataStore extra_metadata (IPC round-trip).
    ///
    /// Errors with `Error::InvalidStoredMetadata` when the stored timestep
    /// is unparseable or refused by [`timestep`](Self::timestep), or when both
    /// `timestep_int` and `timestep_float` are present simultaneously.
    pub fn from_store_metadata(
        store_schema: Arc<columnar_store::Schema>,
        meta: &HashMap<String, String>,
    ) -> Result<Self> {
        let mut schema = Self::from_store_schema(store_schema);
        if let Some(ts) = meta.get("timestamp_key") {
            schema = schema.timestamp_key(ts.as_str())?;
        }
        if let Some(id) = meta.get("identity_key") {
            schema = schema.identity_key(id.as_str())?;
        }
        if let Some(gk) = meta.get("group_key") {
            schema = schema.group_key(gk.as_str())?;
        }
        let with_timestep = |schema: Self, key: &str, timestep: Timestep| {
            schema
                .timestep(timestep)
                .map_err(|error| Error::InvalidStoredMetadata {
                    key: key.to_string(),
                    reason: match error {
                        Error::NoTimestampKey => "the entry 'timestamp_key' is missing".to_string(),
                        error => error.to_string(),
                    },
                })
        };
        match (meta.get(TIMESTEP_INT), meta.get(TIMESTEP_FLOAT)) {
            (Some(_), Some(_)) => {
                return Err(Error::InvalidStoredMetadata {
                    key: "timestep".to_string(),
                    reason: "both 'timestep_int' and 'timestep_float' are set".to_string(),
                });
            }
            (Some(int_str), None) => {
                let i = int_str
                    .parse::<i64>()
                    .map_err(|_| Error::InvalidStoredMetadata {
                        key: TIMESTEP_INT.to_string(),
                        reason: format!("'{int_str}' is not an int64 number"),
                    })?;
                schema = with_timestep(schema, TIMESTEP_INT, Timestep::Integer(i))?;
            }
            (None, Some(float_str)) => {
                let f = float_str
                    .parse::<f64>()
                    .map_err(|_| Error::InvalidStoredMetadata {
                        key: TIMESTEP_FLOAT.to_string(),
                        reason: format!("'{float_str}' is not a float64 number"),
                    })?;
                schema = with_timestep(schema, TIMESTEP_FLOAT, Timestep::Float(f))?;
            }
            (None, None) => {}
        }
        Ok(schema)
    }
}

impl Default for Schema {
    fn default() -> Self {
        Self::new()
    }
}

/// The metadata entry that declares `timestep`.
fn timestep_entry(timestep: Timestep) -> (String, String) {
    match timestep {
        Timestep::Integer(i) => (TIMESTEP_INT.to_string(), i.to_string()),
        Timestep::Float(f) => (TIMESTEP_FLOAT.to_string(), f.to_string()),
    }
}

fn validate_discrete_key(key: &ColumnKey, schema: &columnar_store::Schema) -> Result<()> {
    match schema.dtype_for(key)? {
        DType::I64 | DType::Categorical(_) => Ok(()),
        other => Err(columnar_store::Error::NotDiscrete {
            key: Some(key.clone()),
            got: other.clone(),
        }
        .into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schema_new_is_empty() {
        let schema = Schema::new();
        assert!(schema.keys.is_empty());
        assert!(schema.timestamp_key.is_none());
        assert!(schema.identity_key.is_none());
        assert!(schema.group_key.is_none());
        assert!(schema.timestep.is_none());
    }

    #[test]
    fn schema_column_and_timestamp_key() {
        let schema = Schema::new()
            .column("timestamp", DType::F64, ColumnShape::Scalar)
            .expect("column")
            .column("x", DType::F64, ColumnShape::Scalar)
            .expect("column")
            .timestamp_key("timestamp")
            .expect("timestamp_key");
        assert_eq!(schema.timestamp_key, Some(ColumnKey::from("timestamp")));
        assert_eq!(schema.keys.len(), 2);
    }

    #[test]
    fn schema_identity_key_rejects_f64() {
        let result = Schema::new()
            .column("id", DType::F64, ColumnShape::Scalar)
            .expect("column")
            .identity_key("id");
        assert!(matches!(
            result,
            Err(Error::Store(columnar_store::Error::NotDiscrete { .. }))
        ));
    }

    #[test]
    fn schema_group_key_rejects_f64() {
        let result = Schema::new()
            .column("g", DType::F64, ColumnShape::Scalar)
            .expect("column")
            .group_key("g");
        assert!(matches!(
            result,
            Err(Error::Store(columnar_store::Error::NotDiscrete { .. }))
        ));
    }

    #[test]
    fn schema_identity_key_accepts_i64() {
        let schema = Schema::new()
            .column("id", DType::I64, ColumnShape::Scalar)
            .expect("column")
            .identity_key("id")
            .expect("identity_key");
        assert_eq!(schema.identity_key, Some(ColumnKey::from("id")));
    }

    #[test]
    fn schema_timestep_requires_timestamp_key() {
        let result = Schema::new()
            .column("x", DType::F64, ColumnShape::Scalar)
            .expect("column")
            .timestep(Timestep::Integer(1));
        assert!(result.is_err());
    }

    #[test]
    fn schema_partial_eq() {
        let a = Schema::new()
            .column("x", DType::F64, ColumnShape::Scalar)
            .expect("column");
        let b = Schema::new()
            .column("x", DType::F64, ColumnShape::Scalar)
            .expect("column");
        assert_eq!(a, b);
    }

    #[test]
    fn schema_deref_to_store_schema() {
        let schema = Schema::new()
            .column("x", DType::F64, ColumnShape::Scalar)
            .expect("column");
        // Deref allows calling store schema methods directly
        assert_eq!(
            schema.dtype_for(&ColumnKey::from("x")).unwrap(),
            &DType::F64
        );
    }

    #[test]
    fn schema_select_keys_drops_timestamp() {
        let schema = Schema::new()
            .column("timestamp", DType::F64, ColumnShape::Scalar)
            .expect("column")
            .column("x", DType::F64, ColumnShape::Scalar)
            .expect("column")
            .timestamp_key("timestamp")
            .expect("timestamp_key")
            .timestep(Timestep::Integer(1))
            .expect("timestep");

        let keys: BTreeSet<ColumnKey> = ["x"].iter().map(|s| ColumnKey::from(*s)).collect();
        let sub = schema.select_keys(&keys).expect("select_keys");
        assert!(sub.timestamp_key.is_none());
        assert!(sub.timestep.is_none());
    }

    #[test]
    fn schema_select_keys_preserves_timestamp() {
        let schema = Schema::new()
            .column("timestamp", DType::F64, ColumnShape::Scalar)
            .expect("column")
            .column("x", DType::F64, ColumnShape::Scalar)
            .expect("column")
            .timestamp_key("timestamp")
            .expect("timestamp_key")
            .timestep(Timestep::Integer(1))
            .expect("timestep");

        let keys: BTreeSet<ColumnKey> = ["timestamp", "x"]
            .iter()
            .map(|s| ColumnKey::from(*s))
            .collect();
        let sub = schema.select_keys(&keys).expect("select_keys");
        assert_eq!(sub.timestamp_key, Some(ColumnKey::from("timestamp")));
        assert_eq!(sub.timestep, Some(Timestep::Integer(1)));
    }

    #[test]
    fn schema_from_store_schema() {
        let store_schema = Arc::new(
            columnar_store::Schema::new()
                .column("x", DType::F64, ColumnShape::Scalar)
                .expect("column"),
        );
        let schema = Schema::from_store_schema(Arc::clone(&store_schema));
        assert_eq!(schema.keys.len(), 1);
        assert!(schema.timestamp_key.is_none());
    }

    #[test]
    fn schema_default() {
        let schema = Schema::default();
        assert!(schema.keys.is_empty());
    }

    #[test]
    fn schema_store_metadata_roundtrip_all_fields() {
        let schema = Schema::new()
            .column("t", DType::F64, ColumnShape::Scalar)
            .expect("col")
            .column("id", DType::I64, ColumnShape::Scalar)
            .expect("col")
            .column("g", DType::I64, ColumnShape::Scalar)
            .expect("col")
            .timestamp_key("t")
            .expect("ts")
            .identity_key("id")
            .expect("id")
            .group_key("g")
            .expect("gk")
            .timestep(Timestep::Integer(2))
            .expect("step");

        let meta = schema.to_store_metadata();
        assert_eq!(meta.get("timestamp_key").map(String::as_str), Some("t"));
        assert_eq!(meta.get("identity_key").map(String::as_str), Some("id"));
        assert_eq!(meta.get("group_key").map(String::as_str), Some("g"));
        assert_eq!(meta.get("timestep_int").map(String::as_str), Some("2"));
        assert!(!meta.contains_key("timestep_float"));

        let rebuilt =
            Schema::from_store_metadata(Arc::clone(schema.store_schema()), &meta).expect("rebuild");
        assert_eq!(rebuilt.timestamp_key, schema.timestamp_key);
        assert_eq!(rebuilt.identity_key, schema.identity_key);
        assert_eq!(rebuilt.group_key, schema.group_key);
        assert_eq!(rebuilt.timestep, schema.timestep);
    }

    #[test]
    fn schema_store_metadata_roundtrip_empty() {
        let schema = Schema::new()
            .column("x", DType::F64, ColumnShape::Scalar)
            .expect("col");
        let meta = schema.to_store_metadata();
        assert!(meta.is_empty());
        let rebuilt =
            Schema::from_store_metadata(Arc::clone(schema.store_schema()), &meta).expect("rebuild");
        assert!(rebuilt.timestamp_key.is_none());
        assert!(rebuilt.identity_key.is_none());
        assert!(rebuilt.group_key.is_none());
        assert!(rebuilt.timestep.is_none());
    }

    #[test]
    fn schema_store_metadata_roundtrip_float_timestep() {
        let schema = Schema::new()
            .column("t", DType::F64, ColumnShape::Scalar)
            .expect("col")
            .timestamp_key("t")
            .expect("ts")
            .timestep(Timestep::Float(0.5))
            .expect("step");
        let meta = schema.to_store_metadata();
        let rebuilt =
            Schema::from_store_metadata(Arc::clone(schema.store_schema()), &meta).expect("rebuild");
        assert_eq!(rebuilt.timestep, Some(Timestep::Float(0.5)));
    }

    #[test]
    fn a_whole_float_timestep_is_an_integer() {
        let schema = Schema::new()
            .column("t", DType::F64, ColumnShape::Scalar)
            .and_then(|schema| schema.timestamp_key("t"))
            .expect("schema");
        for whole in [1, 2, 40] {
            let expected = schema.timestep(Timestep::Integer(whole)).expect("step");
            let float = Timestep::Float(whole as f64);
            let declared = schema.timestep(float).expect("step");
            assert_eq!(declared.timestep, Some(Timestep::Integer(whole)));
            assert_eq!(declared, expected);
            assert_eq!(declared.to_store_metadata(), expected.to_store_metadata());

            let mut meta = schema.to_store_metadata();
            meta.insert(TIMESTEP_FLOAT.to_string(), whole.to_string());
            let loaded = Schema::from_store_metadata(Arc::clone(schema.store_schema()), &meta)
                .expect("rebuild");
            assert_eq!(loaded, expected);
        }
    }

    /// A timestep that cannot be parsed is an error and is not dropped.
    #[test]
    fn schema_from_store_metadata_errors_on_bogus_timestep() {
        let schema = Schema::new()
            .column("t", DType::F64, ColumnShape::Scalar)
            .expect("col")
            .timestamp_key("t")
            .expect("ts");
        let mut meta = HashMap::new();
        meta.insert("timestamp_key".to_string(), "t".to_string());
        meta.insert("timestep_int".to_string(), "not-a-number".to_string());
        let err = Schema::from_store_metadata(Arc::clone(schema.store_schema()), &meta)
            .expect_err("must reject bogus timestep");
        match err {
            Error::InvalidStoredMetadata { .. } => {}
            other => panic!("expected InvalidStoredMetadata, got {other:?}"),
        }
    }

    #[test]
    fn schema_from_store_metadata_names_the_refused_timestep() {
        let schema = Schema::new()
            .column("t", DType::F64, ColumnShape::Scalar)
            .and_then(|schema| schema.timestamp_key("t"))
            .expect("schema");
        for (key, value) in [("timestep_int", "-1"), ("timestep_float", "NaN")] {
            let mut meta = schema.to_store_metadata();
            meta.insert(key.to_string(), value.to_string());
            let error = Schema::from_store_metadata(Arc::clone(schema.store_schema()), &meta)
                .expect_err("a refused timestep");
            assert_eq!(
                error.to_string(),
                format!(
                    "invalid stored metadata for key '{key}': timestep must be positive and \
                     finite, got {value}"
                )
            );
        }
    }

    /// Metadata that declares two timesteps is an error.
    #[test]
    fn schema_from_store_metadata_errors_on_conflicting_timestep_keys() {
        let schema = Schema::new()
            .column("t", DType::F64, ColumnShape::Scalar)
            .expect("col")
            .timestamp_key("t")
            .expect("ts");
        let mut meta = HashMap::new();
        meta.insert("timestamp_key".to_string(), "t".to_string());
        meta.insert("timestep_int".to_string(), "1".to_string());
        meta.insert("timestep_float".to_string(), "0.5".to_string());
        let err = Schema::from_store_metadata(Arc::clone(schema.store_schema()), &meta)
            .expect_err("must reject conflicting timestep metadata");
        match err {
            Error::InvalidStoredMetadata { .. } => {}
            other => panic!("expected InvalidStoredMetadata, got {other:?}"),
        }
    }
}
