// CSV import/export for IntervalTable.
use std::collections::BTreeSet;
use std::io::{Read, Write};
use std::sync::Arc;

use columnar_store::{
    CollectionView, ColumnBuffer, ColumnKey, ColumnWriter, DType, DataStore, Schema,
};
use ndarray::IxDyn;

use crate::error::{Error, Result};
use crate::ops::helpers::validate_scalar_columns;
use crate::table::IntervalTable;
use crate::types::IntervalBound;

pub(crate) fn to_csv_impl<S: IntervalBound, W: Write>(
    table: &IntervalTable<S>,
    writer: W,
) -> Result<()> {
    let store = table.view().to_store()?;
    let schema = store.schema();

    // Column keys in BTreeSet order (alphabetical, deterministic).
    let columns: Vec<&ColumnKey> = schema.keys.iter().collect();
    validate_scalar_columns(table.view())?;

    let mut wtr = csv::Writer::from_writer(writer);

    // Header row.
    wtr.write_record(columns.iter().map(|k| k.as_str()))
        .map_err(|e| Error::Io(e.to_string()))?;

    // Build column data as strings (column-major, then write row-major).
    let n = table.len();
    let string_columns: Vec<Vec<String>> = columns
        .iter()
        .map(|key| {
            let col = store.column(key)?;
            let dtype = schema.dtype_for(key).expect("key in schema");
            match dtype {
                DType::I64 => {
                    let view = col.as_i64_view()?;
                    Ok(view.iter().map(|v| v.to_string()).collect())
                }
                DType::F64 => {
                    let view = col.as_f64_view()?;
                    Ok(view.iter().map(|v| v.to_string()).collect())
                }
                DType::Categorical(_) => {
                    let (codes, cat_dtype) = col.as_categorical()?;
                    codes
                        .iter()
                        .map(|&c| {
                            cat_dtype
                                .decode(c)
                                .map(|s| s.to_string())
                                .map_err(|e| e.into())
                        })
                        .collect::<Result<Vec<String>>>()
                }
            }
        })
        .collect::<Result<Vec<_>>>()?;

    // Write rows.
    for row_idx in 0..n {
        let record: Vec<&str> = string_columns
            .iter()
            .map(|col| col[row_idx].as_str())
            .collect();
        wtr.write_record(&record)
            .map_err(|e| Error::Io(e.to_string()))?;
    }

    wtr.flush().map_err(|e| Error::Io(e.to_string()))?;
    Ok(())
}

/// Tell a failed read from content that is not valid CSV.
fn csv_read_error(err: csv::Error) -> Error {
    if err.is_io_error() {
        Error::Io(err.to_string())
    } else {
        Error::CsvMalformed(err.to_string())
    }
}

/// Result of `from_csv_impl`: the table result plus any warning messages
/// from the error path (e.g., type suggestions for misconfigured columns).
pub(crate) struct CsvParseOutput<S: IntervalBound> {
    pub(crate) result: Result<IntervalTable<S>>,
    /// Warning messages collected during parsing (emitted even on error).
    /// Only consumed by Python bindings.
    #[cfg_attr(not(feature = "python"), allow(dead_code))]
    pub(crate) warnings: Vec<String>,
}

pub(crate) fn from_csv_impl<S: IntervalBound, R: Read>(
    reader: R,
    schema: &Schema,
) -> CsvParseOutput<S> {
    // Phase 1: header validation and raw string reading.
    let (headers, raw_columns) = match read_csv_raw(reader, schema) {
        Ok(v) => v,
        Err(e) => {
            return CsvParseOutput {
                result: Err(e),
                warnings: Vec::new(),
            };
        }
    };
    // Phase 2: parse typed columns, collecting errors and warnings.
    parse_csv_columns::<S>(&headers, raw_columns, schema)
}

/// Read and validate CSV header + raw strings. No type parsing yet.
fn read_csv_raw<R: Read>(reader: R, schema: &Schema) -> Result<(Vec<String>, Vec<Vec<String>>)> {
    for key in &schema.keys {
        let shape = schema.shape_for(key)?;
        if !shape.is_scalar() {
            return Err(Error::CsvTrailingShape {
                column: key.clone(),
                shape: shape.trailing_dims().to_vec(),
            });
        }
    }

    let mut rdr = csv::ReaderBuilder::new().from_reader(reader);

    let headers: Vec<String> = rdr
        .headers()
        .map_err(csv_read_error)?
        .iter()
        .map(String::from)
        .collect();

    let header_set: BTreeSet<ColumnKey> = headers.iter().map(ColumnKey::new).collect();
    let schema_set = &schema.keys;

    let missing: Vec<String> = schema_set
        .difference(&header_set)
        .map(|k| k.to_string())
        .collect();
    let extra: Vec<String> = header_set
        .difference(schema_set)
        .map(|k| k.to_string())
        .collect();
    if !missing.is_empty() || !extra.is_empty() {
        return Err(Error::CsvHeader { missing, extra });
    }
    let mut seen = BTreeSet::new();
    if let Some(repeated) = headers.iter().find(|header| !seen.insert(*header)) {
        return Err(Error::CsvMalformed(format!(
            "column '{repeated}' appears more than once in the header"
        )));
    }

    let n_cols = headers.len();
    let mut raw_columns: Vec<Vec<String>> = vec![Vec::new(); n_cols];

    for result in rdr.records() {
        let record = result.map_err(csv_read_error)?;
        for (col_idx, field) in record.iter().enumerate() {
            raw_columns[col_idx].push(field.to_string());
        }
    }

    Ok((headers, raw_columns))
}

/// Parse raw strings into typed columns, collecting all errors and warnings.
fn parse_csv_columns<S: IntervalBound>(
    headers: &[String],
    raw_columns: Vec<Vec<String>>,
    schema: &Schema,
) -> CsvParseOutput<S> {
    let n_rows = raw_columns.first().map_or(0, |c| c.len());
    let arc_schema = Arc::new(schema.clone());
    let mut store = DataStore::new(arc_schema);
    let mut collector = super::csv_errors::CsvErrorCollector::new();

    for (col_idx, header) in headers.iter().enumerate() {
        let key = ColumnKey::new(header);
        let dtype = schema.dtype_for(&key).expect("validated above");

        let column = match dtype {
            DType::I64 => {
                let mut values = Vec::with_capacity(n_rows);
                let mut unique_bad: BTreeSet<String> = BTreeSet::new();
                for (row_idx, s) in raw_columns[col_idx].iter().enumerate() {
                    match s.parse::<i64>() {
                        Ok(v) => values.push(v),
                        Err(_) => {
                            unique_bad.insert(s.clone());
                            collector.record(
                                row_idx + 1,
                                header,
                                &format!("not an integer: '{s}'"),
                            );
                            values.push(0);
                        }
                    }
                }
                if !unique_bad.is_empty() {
                    let all_float = unique_bad.iter().all(|s| s.parse::<f64>().is_ok());
                    if all_float {
                        collector.hint_int_is_float(header);
                    } else {
                        collector.hint_int_is_categorical(header, &unique_bad);
                    }
                }
                match ColumnBuffer::from_vec(values).into_column(IxDyn(&[n_rows])) {
                    Ok(c) => c,
                    Err(e) => return collector.into_output(Err(e.into())),
                }
            }
            DType::F64 => {
                let mut values = Vec::with_capacity(n_rows);
                let mut unique_bad: BTreeSet<String> = BTreeSet::new();
                for (row_idx, s) in raw_columns[col_idx].iter().enumerate() {
                    match s.parse::<f64>() {
                        Ok(v) => values.push(v),
                        Err(_) => {
                            unique_bad.insert(s.clone());
                            collector.record(row_idx + 1, header, &format!("not a float: '{s}'"));
                            values.push(0.0);
                        }
                    }
                }
                if !unique_bad.is_empty() {
                    collector.hint_float_is_categorical(header, &unique_bad);
                }
                match ColumnBuffer::from_vec(values).into_column(IxDyn(&[n_rows])) {
                    Ok(c) => c,
                    Err(e) => return collector.into_output(Err(e.into())),
                }
            }
            DType::Categorical(cat_dtype) => {
                let mut codes = Vec::with_capacity(n_rows);
                for (row_idx, s) in raw_columns[col_idx].iter().enumerate() {
                    match cat_dtype.encode(s) {
                        Ok(code) => codes.push(code),
                        Err(e) => collector.record(row_idx + 1, header, &e.to_string()),
                    }
                }
                // The recorded errors are returned instead of a table.
                if codes.len() < n_rows {
                    continue;
                }
                let dtype = Arc::clone(cat_dtype);
                match ColumnBuffer::from_vec(codes).into_categorical_column(IxDyn(&[n_rows]), dtype)
                {
                    Ok(c) => c,
                    Err(e) => return collector.into_output(Err(e.into())),
                }
            }
        };

        store = match store.with_column(header.as_str(), column) {
            Ok(s) => s,
            Err(e) => return collector.into_output(Err(e.into())),
        };
    }

    let (errors, warnings) = collector.finish();
    if !errors.is_empty() {
        return CsvParseOutput {
            result: Err(Error::CsvParseErrors(errors)),
            warnings,
        };
    }

    let view = CollectionView::new(Arc::new(store));
    CsvParseOutput {
        result: IntervalTable::from_view(view),
        warnings,
    }
}
