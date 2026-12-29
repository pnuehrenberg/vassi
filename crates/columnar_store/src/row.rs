use std::collections::HashMap;
use std::sync::Arc;

use ndarray::{Array, IxDyn};

use crate::categorical::CategoricalDtype;
use crate::error::{Error, Result};
use crate::schema::Schema;
use crate::store::DataStore;
use crate::types::{CellValue, ColumnKey, Scalar};

/// Owned cell value for the materialized `Row` type.
/// Supports both scalar (1-D) and N-D column values.
#[derive(Clone, Debug)]
pub enum OwnedCellValue {
    Scalar(Scalar),
    F64Array(Array<f64, IxDyn>),
    I64Array(Array<i64, IxDyn>),
    CategoricalArray {
        codes: Array<u8, IxDyn>,
        dtype: Arc<CategoricalDtype>,
    },
}

/// Zero-copy reference to a single row in a DataStore.
/// Supports both scalar (1-D) and N-D columns via `CellValue`.
pub struct RowRef<'a> {
    store: &'a DataStore,
    index: usize,
}

impl<'a> RowRef<'a> {
    pub fn new(store: &'a DataStore, index: usize) -> Result<Self> {
        if index >= store.len() {
            return Err(Error::IndexOutOfBounds {
                index,
                len: store.len(),
            });
        }
        Ok(Self { store, index })
    }

    pub fn schema(&self) -> &Schema {
        self.store.schema()
    }

    /// Get the cell value for any column (scalar or N-D).
    pub fn get(&self, key: &ColumnKey) -> Result<CellValue<'a>> {
        let col = self.store.column(key)?;
        col.get_cell(self.index).ok_or(Error::IndexOutOfBounds {
            index: self.index,
            len: col.len(),
        })
    }

    pub fn keys(&self) -> Vec<&ColumnKey> {
        self.store.keys()
    }

    /// Returns cell values for all columns.
    pub fn values(&self) -> Vec<CellValue<'a>> {
        self.store
            .keys()
            .iter()
            .filter_map(|k| self.get(k).ok())
            .collect()
    }

    /// Returns (key, cell value) pairs for all columns.
    pub fn items(&self) -> Vec<(&ColumnKey, CellValue<'a>)> {
        self.store
            .keys()
            .iter()
            .filter_map(|&k| self.get(k).ok().map(|v| (k, v)))
            .collect()
    }

    /// Create an owned row with all column values materialized.
    pub fn to_owned_row(&self) -> Row {
        let data: HashMap<ColumnKey, OwnedCellValue> = self
            .store
            .keys()
            .iter()
            .filter_map(|&k| {
                self.get(k).ok().map(|cell| {
                    let owned = match cell {
                        CellValue::Scalar(s) => OwnedCellValue::Scalar(s),
                        CellValue::F64Array(view) => OwnedCellValue::F64Array(view.to_owned()),
                        CellValue::I64Array(view) => OwnedCellValue::I64Array(view.to_owned()),
                        CellValue::CategoricalArray { codes, dtype } => {
                            OwnedCellValue::CategoricalArray {
                                codes: codes.to_owned(),
                                dtype: Arc::clone(dtype),
                            }
                        }
                    };
                    (k.clone(), owned)
                })
            })
            .collect();
        Row {
            schema: Arc::clone(self.store.schema_arc()),
            data,
        }
    }
}

/// Owned single-row data, independent of any DataStore. Read-only.
/// Supports both scalar (1-D) and N-D column values.
#[derive(Clone, Debug)]
pub struct Row {
    schema: Arc<Schema>,
    data: HashMap<ColumnKey, OwnedCellValue>,
}

impl Row {
    pub fn new(schema: Arc<Schema>, data: HashMap<ColumnKey, OwnedCellValue>) -> Result<Self> {
        // Validate all keys are in schema
        for key in data.keys() {
            if !schema.keys.contains(key) {
                return Err(schema.missing(key));
            }
        }
        Ok(Self { schema, data })
    }

    pub fn schema(&self) -> &Schema {
        &self.schema
    }

    pub fn get(&self, key: &ColumnKey) -> Option<&OwnedCellValue> {
        self.data.get(key)
    }

    pub fn keys(&self) -> Vec<&ColumnKey> {
        let mut keys: Vec<&ColumnKey> = self.data.keys().collect();
        keys.sort();
        keys
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::Schema;
    use crate::store::DataStore;
    use crate::types::{CellValue, Column, ColumnShape, DType};

    fn test_store() -> Arc<DataStore> {
        let schema = Arc::new(
            Schema::new()
                .column("x", DType::F64, ColumnShape::Scalar)
                .unwrap()
                .column("y", DType::F64, ColumnShape::Scalar)
                .unwrap(),
        );
        Arc::new(
            DataStore::new(schema)
                .with_column("x", Column::from_vec_f64(vec![1.0, 2.0, 3.0]))
                .unwrap()
                .with_column("y", Column::from_vec_f64(vec![10.0, 20.0, 30.0]))
                .unwrap(),
        )
    }

    /// Store with both scalar and N-D columns for testing CellValue access.
    fn test_store_with_nd() -> Arc<DataStore> {
        let schema = Arc::new(
            Schema::new()
                .column("x", DType::F64, ColumnShape::Scalar)
                .unwrap()
                .column("kp", DType::F64, ColumnShape::Fixed(vec![3]))
                .unwrap(),
        );
        Arc::new(
            DataStore::new(schema)
                .with_column("x", Column::from_vec_f64(vec![1.0, 2.0]))
                .unwrap()
                .with_column(
                    "kp",
                    Column::from_shape_vec_f64(&[2, 3], vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0])
                        .expect("valid shape"),
                )
                .unwrap(),
        )
    }

    #[test]
    fn row_ref_get() {
        let store = test_store();
        let row = RowRef::new(&store, 1).unwrap();
        match row.get(&ColumnKey::new("x")).unwrap() {
            CellValue::Scalar(Scalar::F64(v)) => assert_eq!(v, 2.0),
            other => panic!("expected Scalar(F64), got {other:?}"),
        }
        match row.get(&ColumnKey::new("y")).unwrap() {
            CellValue::Scalar(Scalar::F64(v)) => assert_eq!(v, 20.0),
            other => panic!("expected Scalar(F64), got {other:?}"),
        }
    }

    #[test]
    fn row_ref_out_of_bounds() {
        let store = test_store();
        let result = RowRef::new(&store, 5);
        assert!(result.is_err());
    }

    #[test]
    fn row_ref_keys() {
        let store = test_store();
        let row = RowRef::new(&store, 0).unwrap();
        let keys = row.keys();
        assert_eq!(keys.len(), 2);
    }

    #[test]
    fn row_ref_values() {
        let store = test_store();
        let row = RowRef::new(&store, 0).unwrap();
        let values = row.values();
        assert_eq!(values.len(), 2);
    }

    #[test]
    fn row_ref_items() {
        let store = test_store();
        let row = RowRef::new(&store, 0).unwrap();
        let items = row.items();
        assert_eq!(items.len(), 2);
    }

    #[test]
    fn row_ref_to_owned() {
        let store = test_store();
        let row = RowRef::new(&store, 1).unwrap();
        let owned = row.to_owned_row();
        match owned.get(&ColumnKey::new("x")) {
            Some(OwnedCellValue::Scalar(Scalar::F64(v))) => assert_eq!(*v, 2.0),
            other => panic!("expected OwnedCellValue::Scalar(F64(2.0)), got {other:?}"),
        }
        match owned.get(&ColumnKey::new("y")) {
            Some(OwnedCellValue::Scalar(Scalar::F64(v))) => assert_eq!(*v, 20.0),
            other => panic!("expected OwnedCellValue::Scalar(F64(20.0)), got {other:?}"),
        }
    }

    // -- CellValue tests for N-D column support --

    #[test]
    fn row_ref_get_nd_column_returns_f64_array() {
        let store = test_store_with_nd();
        let row = RowRef::new(&store, 1).unwrap();
        let cell = row.get(&ColumnKey::new("kp")).unwrap();
        match cell {
            CellValue::F64Array(view) => {
                assert_eq!(view.shape(), &[3]);
                assert_eq!(view.as_slice().expect("contiguous"), &[40.0, 50.0, 60.0]);
            }
            other => panic!("expected F64Array, got {other:?}"),
        }
    }

    #[test]
    fn row_ref_values_includes_nd_columns() {
        let store = test_store_with_nd();
        let row = RowRef::new(&store, 0).unwrap();
        let values = row.values();
        // Should include both "x" (scalar) and "kp" (N-D) = 2 columns total
        assert_eq!(values.len(), 2);
    }

    #[test]
    fn row_ref_items_includes_nd_columns() {
        let store = test_store_with_nd();
        let row = RowRef::new(&store, 0).unwrap();
        let items = row.items();
        // Should include both "x" (scalar) and "kp" (N-D) = 2 columns total
        assert_eq!(items.len(), 2);
        // Verify the N-D column is accessible by key
        let kp_item = items
            .iter()
            .find(|(k, _)| k.as_str() == "kp")
            .expect("kp should be in items");
        match &kp_item.1 {
            CellValue::F64Array(view) => {
                assert_eq!(view.shape(), &[3]);
                assert_eq!(view.as_slice().expect("contiguous"), &[10.0, 20.0, 30.0]);
            }
            other => panic!("expected F64Array, got {other:?}"),
        }
    }

    #[test]
    fn to_owned_row_includes_nd_keys() {
        let store = test_store_with_nd();
        let row = RowRef::new(&store, 0).unwrap();
        let owned = row.to_owned_row();
        // Owned row should contain ALL keys, including N-D columns
        assert_eq!(owned.keys().len(), 2);
        assert!(owned.get(&ColumnKey::new("x")).is_some());
        assert!(owned.get(&ColumnKey::new("kp")).is_some());
    }

    #[test]
    fn to_owned_row_nd_key_returns_f64_array() {
        let store = test_store_with_nd();
        let row = RowRef::new(&store, 1).unwrap();
        let owned = row.to_owned_row();
        match owned.get(&ColumnKey::new("kp")) {
            Some(OwnedCellValue::F64Array(arr)) => {
                assert_eq!(arr.shape(), &[3]);
                assert_eq!(arr.as_slice().expect("contiguous"), &[40.0, 50.0, 60.0]);
            }
            other => panic!("expected OwnedCellValue::F64Array, got {other:?}"),
        }
    }
}
