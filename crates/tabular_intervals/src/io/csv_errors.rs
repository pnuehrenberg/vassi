use std::collections::{BTreeSet, HashMap};

use crate::error::CsvParseDetail;
use crate::io::csv::CsvParseOutput;
use crate::types::IntervalBound;

/// Collects CSV parse errors, deduplicating by (column, detail).
/// Also collects warning messages for type suggestions.
pub(crate) struct CsvErrorCollector {
    /// (column, detail) -> (first_row, count)
    seen: HashMap<(String, String), (usize, usize)>,
    /// Warning messages (type suggestions shown even on error).
    warnings: Vec<String>,
}

impl CsvErrorCollector {
    pub(crate) fn new() -> Self {
        Self {
            seen: HashMap::new(),
            warnings: Vec::new(),
        }
    }

    /// Record an error. Deduplicates by (column, detail).
    pub(crate) fn record(&mut self, row: usize, column: &str, detail: &str) {
        let key = (column.to_string(), detail.to_string());
        self.seen
            .entry(key)
            .and_modify(|(_, count)| *count += 1)
            .or_insert((row, 1));
    }

    /// Hint: an int column has values that are all floats.
    pub(crate) fn hint_int_is_float(&mut self, column: &str) {
        self.warnings.push(format!(
            "column '{column}': values look like floats (hint: use float instead of int)"
        ));
    }

    /// Hint: a numeric column has non-numeric values.
    pub(crate) fn hint_int_is_categorical(&mut self, column: &str, values: &BTreeSet<String>) {
        let formatted: Vec<String> = values.iter().map(|v| format!("\"{v}\"")).collect();
        self.warnings.push(format!(
            "column '{column}': non-numeric values [{}] (hint: use DType.categorical(...))",
            formatted.join(", ")
        ));
    }

    /// Hint: a float column has non-numeric values.
    pub(crate) fn hint_float_is_categorical(&mut self, column: &str, values: &BTreeSet<String>) {
        let formatted: Vec<String> = values.iter().map(|v| format!("\"{v}\"")).collect();
        self.warnings.push(format!(
            "column '{column}': non-numeric values [{}] (hint: use DType.categorical(...))",
            formatted.join(", ")
        ));
    }

    /// Wrap a result with the collected warnings into a `CsvParseOutput`.
    pub(crate) fn into_output<S: IntervalBound>(
        self,
        result: crate::error::Result<crate::table::IntervalTable<S>>,
    ) -> CsvParseOutput<S> {
        CsvParseOutput {
            result,
            warnings: self.warnings,
        }
    }

    /// Drain into sorted error details and warning messages.
    pub(crate) fn finish(self) -> (Vec<CsvParseDetail>, Vec<String>) {
        let mut details: Vec<CsvParseDetail> = self
            .seen
            .into_iter()
            .map(|((column, detail), (row, count))| CsvParseDetail {
                row,
                column,
                detail,
                count,
            })
            .collect();
        details.sort_by(|a, b| a.column.cmp(&b.column).then(a.row.cmp(&b.row)));
        (details, self.warnings)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dedup_same_column_same_detail() {
        let mut c = CsvErrorCollector::new();
        c.record(2, "cat", "unknown label 'C'");
        c.record(5, "cat", "unknown label 'C'");
        c.record(9, "cat", "unknown label 'C'");
        let (details, _) = c.finish();
        assert_eq!(details.len(), 1);
        assert_eq!(details[0].row, 2);
        assert_eq!(details[0].count, 3);
    }

    #[test]
    fn different_details_same_column() {
        let mut c = CsvErrorCollector::new();
        c.record(2, "cat", "unknown label 'C'");
        c.record(5, "cat", "unknown label 'D'");
        let (details, _) = c.finish();
        assert_eq!(details.len(), 2);
    }

    #[test]
    fn different_columns() {
        let mut c = CsvErrorCollector::new();
        c.record(3, "start", "invalid digit");
        c.record(7, "cat", "unknown label 'X'");
        let (details, _) = c.finish();
        assert_eq!(details.len(), 2);
        assert_eq!(details[0].column, "cat");
        assert_eq!(details[1].column, "start");
    }

    #[test]
    fn empty_collector() {
        let c = CsvErrorCollector::new();
        let (errors, warnings) = c.finish();
        assert!(errors.is_empty());
        assert!(warnings.is_empty());
    }
}
