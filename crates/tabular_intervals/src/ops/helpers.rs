use std::sync::Arc;

use columnar_store::{
    CategoricalDtype, CollectionView, Column, ColumnBuffer, ColumnKey, ColumnWriter, DType,
    DiscreteDType, DiscreteScalar, I64, Scalar, TypedKey,
};
use ndarray::IxDyn;

use crate::error::{Error, Result};
use crate::table::{IntervalTable, START_KEY, STOP_KEY};
use crate::types::IntervalBound;

/// Build an IntervalTable by gathering rows from a view and replacing start/stop.
///
/// Materializes the view, gathers at `indices`, then constructs a new table
/// with the gathered metadata columns and the provided start/stop values.
pub(crate) fn build_table_with_replaced_intervals<S: IntervalBound>(
    view: &CollectionView,
    indices: &[usize],
    new_starts: Vec<S::Value>,
    new_stops: Vec<S::Value>,
) -> Result<IntervalTable<S>> {
    let selected = view.select_indices(indices)?;
    let store = selected.to_store()?;
    let out = store
        .with_replaced_column(START_KEY, S::column_from_values(new_starts)?)?
        .with_replaced_column(STOP_KEY, S::column_from_values(new_stops)?)?;

    let out_view = CollectionView::new(Arc::new(out));
    Ok(IntervalTable::from_view_unchecked(out_view))
}

/// Copy columns from a source view to a target table, skipping those matched by `skip`.
///
/// Materializes the source view and copies all columns except those for which
/// `skip(key_str)` returns true. Used by quantize (skip start/stop) and
/// resolve (skip start/stop and proxy columns).
pub(crate) fn copy_columns_filtered<T: IntervalBound>(
    source_view: &CollectionView,
    mut target: IntervalTable<T>,
    skip: impl Fn(&str) -> bool,
) -> Result<IntervalTable<T>> {
    let store = source_view.to_store()?;
    let schema = store.schema().clone();
    for key in &schema.keys {
        if skip(key.as_str()) {
            continue;
        }
        let col = store.column(key)?;
        target = target.with_column(key.as_str(), col.clone())?;
    }
    Ok(target)
}

/// Check that a column has one value per row.
///
/// Pure metadata lookup, with no data extraction and no allocation, so every
/// column an operation needs can be checked before any of them is read. A read
/// reports the same condition. An absent column passes. The caller reports the
/// absence.
pub(crate) fn validate_scalar_column(view: &CollectionView, key: &ColumnKey) -> Result<()> {
    match view.schema().shape_for(key) {
        Ok(shape) if !shape.is_scalar() => Err(Error::ColumnNotScalar {
            column: key.clone(),
            shape: shape.full_shape(view.len()),
        }),
        _ => Ok(()),
    }
}

/// Check that every column has one value per row.
pub(crate) fn validate_scalar_columns(view: &CollectionView) -> Result<()> {
    view.schema()
        .keys
        .iter()
        .try_for_each(|key| validate_scalar_column(view, key))
}

/// Check that a column exists, has a discrete dtype (I64 or Categorical), and
/// has one value per row. Returns the dtype.
pub(crate) fn validate_discrete_column(
    view: &CollectionView,
    key: &ColumnKey,
) -> Result<DiscreteDType> {
    let dtype = view.schema().dtype_for(key)?;
    let dtype = DiscreteDType::try_from(dtype).map_err(|_| columnar_store::Error::NotDiscrete {
        key: Some(key.clone()),
        got: dtype.clone(),
    })?;
    validate_scalar_column(view, key)?;
    Ok(dtype)
}

/// Validate all group_by columns exist and are discrete.
pub(crate) fn validate_group_columns(view: &CollectionView, group_by: &[ColumnKey]) -> Result<()> {
    for key in group_by {
        validate_discrete_column(view, key)?;
    }
    Ok(())
}

/// Validate that a table and its bounds have the same dtype in each group-by
/// column. Categorical dtypes are the same if their labels are, in the same
/// order.
pub(crate) fn validate_same_group_dtypes(
    table: &CollectionView,
    bounds: &CollectionView,
    group_by: &[ColumnKey],
) -> Result<()> {
    for key in group_by {
        match (
            table.schema().dtype_for(key)?,
            bounds.schema().dtype_for(key)?,
        ) {
            (table, bounds) if table == bounds => {}
            (DType::Categorical(_), DType::Categorical(_)) => {
                return Err(Error::IncompatibleCategoricalDtype {
                    column: key.clone(),
                });
            }
            (table, bounds) => {
                return Err(Error::GroupTypeMismatch {
                    column: key.clone(),
                    table: table.clone(),
                    bounds: bounds.clone(),
                });
            }
        }
    }
    Ok(())
}

/// Extract all values from a discrete column as `DiscreteScalar`.
///
/// Fails as [`validate_discrete_column`] does.
pub(crate) fn extract_discrete_column(
    view: &CollectionView,
    key: &ColumnKey,
) -> Result<Vec<DiscreteScalar>> {
    let name = key.as_str();
    match validate_discrete_column(view, key)? {
        DiscreteDType::I64 => Ok(view
            .column_values(&TypedKey::<I64>::new(name))?
            .into_iter()
            .map(DiscreteScalar::I64)
            .collect()),
        DiscreteDType::Categorical(_) => Ok(view
            .column_values(&TypedKey::<CategoricalDtype>::new(name))?
            .into_iter()
            .map(DiscreteScalar::Categorical)
            .collect()),
    }
}

/// Extract per-row group keys from multiple discrete columns.
///
/// Returns a `Vec<Vec<DiscreteScalar>>` where the outer index is the row
/// and the inner `Vec` contains the group key values for that row.
/// Returns empty vecs per row when `group_cols` is empty.
pub(crate) fn extract_group_keys(
    view: &CollectionView,
    group_cols: &[ColumnKey],
) -> Result<Vec<Vec<DiscreteScalar>>> {
    if group_cols.is_empty() {
        let n = view.len();
        return Ok(vec![vec![]; n]);
    }

    let columns: Vec<Vec<DiscreteScalar>> = group_cols
        .iter()
        .map(|key| extract_discrete_column(view, key))
        .collect::<Result<Vec<_>>>()?;

    let n = view.len();
    let keys: Vec<Vec<DiscreteScalar>> = (0..n)
        .map(|i| columns.iter().map(|col| col[i].clone()).collect())
        .collect();
    Ok(keys)
}

/// Replicate a Scalar value `n` times into a Column.
pub(crate) fn replicate_scalar(value: &Scalar, n: usize) -> Result<Column> {
    match value {
        Scalar::I64(v) => {
            let mut buf = ColumnBuffer::<i64>::new(&[n], None)?;
            buf.fill_repeating(&[*v], n)?;
            Ok(buf.into_column(IxDyn(&[n]))?)
        }
        Scalar::F64(v) => {
            let mut buf = ColumnBuffer::<f64>::new(&[n], None)?;
            buf.fill_repeating(&[*v], n)?;
            Ok(buf.into_column(IxDyn(&[n]))?)
        }
        Scalar::Categorical { code, dtype } => {
            let mut buf = ColumnBuffer::<u8>::new(&[n], None)?;
            buf.fill_repeating(&[*code], n)?;
            Ok(buf.into_categorical_column(IxDyn(&[n]), Arc::clone(dtype))?)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::column_from_strings;
    use columnar_store::{
        CategoricalColumnBuffer, CategoricalDtype, CollectionView, ColumnShape, DType, DataStore,
        Scalar, Schema,
    };
    use std::sync::Arc;

    /// Build a CollectionView with a single I64 column named `col`.
    fn view_with_i64(name: &str, values: Vec<i64>) -> CollectionView {
        let schema = Arc::new(
            Schema::new()
                .column(name, DType::I64, ColumnShape::Scalar)
                .unwrap(),
        );
        let n = values.len();
        let store = DataStore::new(schema)
            .with_column(
                name,
                ColumnBuffer::from_vec(values)
                    .into_column(IxDyn(&[n]))
                    .unwrap(),
            )
            .unwrap();
        CollectionView::new(Arc::new(store))
    }

    /// Build a CollectionView with a single Categorical column named `col`.
    fn view_with_str(name: &str, values: Vec<String>) -> CollectionView {
        let col = column_from_strings(&values);
        let schema = Arc::new(
            Schema::new()
                .column(name, col.dtype(), ColumnShape::Scalar)
                .unwrap(),
        );
        let store = DataStore::new(schema).with_column(name, col).unwrap();
        CollectionView::new(Arc::new(store))
    }

    /// Build a CollectionView with a single I64 column of shape (n, 2).
    fn view_with_non_scalar_i64(name: &str, rows: usize) -> CollectionView {
        let schema = Arc::new(
            Schema::new()
                .column(name, DType::I64, ColumnShape::Fixed(vec![2]))
                .unwrap(),
        );
        let values: Vec<i64> = (0..(rows * 2) as i64).collect();
        let store = DataStore::new(schema)
            .with_column(
                name,
                ColumnBuffer::from_vec(values)
                    .into_column(IxDyn(&[rows, 2]))
                    .unwrap(),
            )
            .unwrap();
        CollectionView::new(Arc::new(store))
    }

    /// Build a CollectionView with a single F64 column.
    fn view_with_f64(name: &str, values: Vec<f64>) -> CollectionView {
        let schema = Arc::new(
            Schema::new()
                .column(name, DType::F64, ColumnShape::Scalar)
                .unwrap(),
        );
        let n = values.len();
        let store = DataStore::new(schema)
            .with_column(
                name,
                ColumnBuffer::from_vec(values)
                    .into_column(IxDyn(&[n]))
                    .unwrap(),
            )
            .unwrap();
        CollectionView::new(Arc::new(store))
    }

    #[test]
    fn extract_i64_column() {
        let view = view_with_i64("col", vec![10, 20, 30]);
        let result = extract_discrete_column(&view, &ColumnKey::new("col")).unwrap();
        assert_eq!(
            result,
            vec![
                DiscreteScalar::I64(10),
                DiscreteScalar::I64(20),
                DiscreteScalar::I64(30),
            ]
        );
    }

    #[test]
    fn extract_categorical_column_from_strings() {
        let view = view_with_str(
            "col",
            vec!["a".to_string(), "b".to_string(), "c".to_string()],
        );
        let result = extract_discrete_column(&view, &ColumnKey::new("col")).unwrap();
        assert_eq!(result.len(), 3);
        for val in &result {
            assert!(matches!(val, DiscreteScalar::Categorical(_)));
        }
    }

    #[test]
    fn extract_f64_column_returns_error() {
        let view = view_with_f64("col", vec![1.0, 2.0]);
        let result = extract_discrete_column(&view, &ColumnKey::new("col"));
        assert!(result.is_err());
        match result.unwrap_err() {
            Error::Data(columnar_store::Error::NotDiscrete { key: Some(key), .. }) => {
                assert_eq!(key, ColumnKey::new("col"));
            }
            other => panic!("expected NotDiscrete, got {other}"),
        }
    }

    #[test]
    fn extract_nonexistent_column_returns_error() {
        let view = view_with_i64("col", vec![1, 2]);
        let result = extract_discrete_column(&view, &ColumnKey::new("no_such_col"));
        assert!(result.is_err());
        match result.unwrap_err() {
            Error::Data(columnar_store::Error::MissingKey(missing)) => {
                assert_eq!(missing.as_str(), "no_such_col");
            }
            other => panic!("expected MissingKey, got {other}"),
        }
    }

    #[test]
    fn extract_non_scalar_column_returns_error() {
        let view = view_with_non_scalar_i64("col", 2);
        let err = extract_discrete_column(&view, &ColumnKey::new("col")).unwrap_err();
        match &err {
            Error::ColumnNotScalar { column, shape } => {
                assert_eq!(column, &ColumnKey::new("col"));
                assert_eq!(shape, &vec![2, 2]);
            }
            other => panic!("expected ColumnNotScalar, got {other}"),
        }
        assert_eq!(
            err.to_string(),
            "column 'col' has shape (2, 2); an interval table needs one value per row"
        );
    }

    #[test]
    fn extract_group_keys_rejects_a_non_scalar_column() {
        let view = view_with_non_scalar_i64("col", 2);
        let err = extract_group_keys(&view, &[ColumnKey::new("col")]).unwrap_err();
        assert!(matches!(err, Error::ColumnNotScalar { .. }));
    }

    #[test]
    fn validate_discrete_column_rejects_a_non_scalar_column() {
        let view = view_with_non_scalar_i64("col", 2);
        let err = validate_discrete_column(&view, &ColumnKey::new("col")).unwrap_err();
        assert!(matches!(err, Error::ColumnNotScalar { .. }));
    }

    #[test]
    fn extract_categorical_column() {
        let cat = Arc::new(CategoricalDtype::new(vec!["x".into(), "y".into()]).unwrap());
        let schema = Arc::new(
            Schema::new()
                .column(
                    "col",
                    DType::Categorical(Arc::clone(&cat)),
                    ColumnShape::Scalar,
                )
                .unwrap(),
        );
        let mut buf = CategoricalColumnBuffer::new(&[3], Arc::clone(&cat), None).unwrap();
        buf.push_value("y").unwrap();
        buf.push_value("x").unwrap();
        buf.push_value("y").unwrap();
        let col = buf.into_column(IxDyn(&[3])).unwrap();
        let store = DataStore::new(schema).with_column("col", col).unwrap();
        let view = CollectionView::new(Arc::new(store));

        let result = extract_discrete_column(&view, &ColumnKey::new("col")).unwrap();
        // "x" -> code 0, "y" -> code 1
        assert_eq!(
            result,
            vec![
                DiscreteScalar::Categorical(1),
                DiscreteScalar::Categorical(0),
                DiscreteScalar::Categorical(1),
            ]
        );
    }

    // --- replicate_scalar tests ---

    #[test]
    fn replicate_scalar_i64() {
        let col = replicate_scalar(&Scalar::I64(42), 3).unwrap();
        assert_eq!(
            col.as_i64_view().unwrap().as_slice().unwrap(),
            &[42, 42, 42]
        );
    }

    #[test]
    fn replicate_scalar_f64() {
        let col = replicate_scalar(&Scalar::F64(1.5), 2).unwrap();
        assert_eq!(col.as_f64_view().unwrap().as_slice().unwrap(), &[1.5, 1.5]);
    }
}
