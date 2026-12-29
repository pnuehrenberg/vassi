//! Rich text and HTML repr for IntervalTable.

use std::sync::Arc;

use columnar_store::{ColumnKey, DType};

use super::inner_table::InnerTable;
use columnar_store::fmt_shape;

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

const MAX_COL_WIDTH: usize = 16;
const MAX_TABLE_WIDTH: usize = 96;
const HEAD_ROWS: usize = 5;
const TAIL_ROWS: usize = 5;
const SHOW_ALL_THRESHOLD: usize = 12;

/// Stands in for the values of a column with trailing dimensions and for the
/// middle columns of a wide table.
const ELIDED_CELL: &str = "\u{2026}";

// ---------------------------------------------------------------------------
// Formatting helpers
// ---------------------------------------------------------------------------

fn dtype_label(dtype: &DType) -> String {
    match dtype {
        DType::I64 => "int".to_string(),
        DType::F64 => "float".to_string(),
        DType::Categorical(cat) => format!("cat[{}]", cat.len()),
    }
}

/// Format a float: up to 4 decimal places, strip trailing zeros.
/// Finite values show at least one decimal place so floats are distinguishable from ints.
fn fmt_float(v: f64) -> String {
    if !v.is_finite() {
        return v.to_string();
    }
    let s = format!("{v:.4}");
    let s = s.trim_end_matches('0');
    let s = s.trim_end_matches('.');
    if !s.contains('.') {
        format!("{s}.0")
    } else {
        s.to_string()
    }
}

fn fmt_int(v: i64) -> String {
    v.to_string()
}

/// Format a number with thousands separators (5035 -> "5,035").
fn fmt_count(n: usize) -> String {
    let s = n.to_string();
    let mut result = String::new();
    for (i, c) in s.chars().rev().enumerate() {
        if i > 0 && i % 3 == 0 {
            result.push(',');
        }
        result.push(c);
    }
    result.chars().rev().collect()
}

/// Truncate to max_len characters, appending "\u{2026}" if truncated. Unicode-safe.
fn truncate(s: &str, max_len: usize) -> String {
    let char_count = s.chars().count();
    if char_count <= max_len {
        s.to_string()
    } else {
        let truncated: String = s.chars().take(max_len - 1).collect();
        format!("{truncated}\u{2026}")
    }
}

// ---------------------------------------------------------------------------
// Column display order
// ---------------------------------------------------------------------------

/// start, stop first, then remaining keys in BTreeSet (alphabetical) order.
fn display_keys(schema: &columnar_store::Schema) -> Vec<&ColumnKey> {
    let start_key = ColumnKey::new("start");
    let stop_key = ColumnKey::new("stop");
    let mut keys = Vec::new();
    if let Some(k) = schema.keys.get(&start_key) {
        keys.push(k);
    }
    if let Some(k) = schema.keys.get(&stop_key) {
        keys.push(k);
    }
    for key in &schema.keys {
        if key.as_str() != "start" && key.as_str() != "stop" {
            keys.push(key);
        }
    }
    keys
}

// ---------------------------------------------------------------------------
// Cell extraction
// ---------------------------------------------------------------------------

struct DisplayColumn {
    name: String,
    dtype: String,
    cells: Vec<String>,
    is_numeric: bool,
}

/// Head/tail row indices. Returns (head, tail) -- tail is empty if showing all.
fn head_tail_indices(len: usize) -> (Vec<usize>, Vec<usize>) {
    if len <= SHOW_ALL_THRESHOLD {
        ((0..len).collect(), Vec::new())
    } else {
        let head: Vec<usize> = (0..HEAD_ROWS).collect();
        let tail: Vec<usize> = (len - TAIL_ROWS..len).collect();
        (head, tail)
    }
}

/// Extract display columns for the given row indices.
/// Materializes a subset store (head+tail) to avoid selector indirection.
fn extract_display_columns(inner: &InnerTable, row_indices: &[usize]) -> Vec<DisplayColumn> {
    let view = inner.view();
    let schema = view.store().schema();
    let keys = display_keys(schema);

    let sub_store = if row_indices.is_empty() {
        Arc::clone(view.store())
    } else {
        match view.select_indices(row_indices) {
            Ok(sub_view) => match sub_view.to_store() {
                Ok(store) => store,
                Err(_) => return Vec::new(),
            },
            Err(_) => return Vec::new(),
        }
    };

    let n = row_indices.len();

    keys.iter()
        .map(|key| {
            let dtype = schema.dtype_for(key).expect("key in schema");
            let dtype_str = dtype_label(dtype);
            let is_numeric = matches!(dtype, DType::I64 | DType::F64);

            let col = sub_store.column(key).expect("key in store");

            // Each row of a column with trailing dimensions contains several
            // values, which one cell cannot print. Give its full shape, the
            // same form an error reports, and elide the values.
            let shape = col.column_shape();
            if !shape.is_scalar() {
                return DisplayColumn {
                    name: key.as_str().to_owned(),
                    dtype: truncate(
                        &format!("{dtype_str} {}", fmt_shape(&shape.full_shape(view.len()))),
                        MAX_COL_WIDTH,
                    ),
                    cells: vec![ELIDED_CELL.to_string(); n],
                    is_numeric: false,
                };
            }

            let cells: Vec<String> = match dtype {
                DType::I64 => {
                    let arr = col.as_i64_view().expect("dtype checked");
                    (0..n)
                        .map(|i| truncate(&fmt_int(arr[[i]]), MAX_COL_WIDTH))
                        .collect()
                }
                DType::F64 => {
                    let arr = col.as_f64_view().expect("dtype checked");
                    (0..n)
                        .map(|i| truncate(&fmt_float(arr[[i]]), MAX_COL_WIDTH))
                        .collect()
                }
                DType::Categorical(_) => {
                    let (codes, cat_dtype) = col.as_categorical().expect("dtype checked");
                    (0..n)
                        .map(|i| {
                            let label = cat_dtype.decode(codes[[i]]).unwrap_or("?");
                            truncate(label, MAX_COL_WIDTH)
                        })
                        .collect()
                }
            };

            DisplayColumn {
                name: key.as_str().to_owned(),
                dtype: dtype_str,
                cells,
                is_numeric,
            }
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Text repr
// ---------------------------------------------------------------------------

/// Compute the display width for a column (header, dtype, or max cell width).
fn col_width(col: &DisplayColumn) -> usize {
    let max_cell = col
        .cells
        .iter()
        .map(|s| s.chars().count())
        .max()
        .unwrap_or(0);
    col.name
        .chars()
        .count()
        .max(col.dtype.chars().count())
        .max(max_cell)
        .clamp(3, MAX_COL_WIDTH)
}

/// Total table width for given column widths: one border, then per column two
/// spaces, the value and a border.
fn table_width(widths: &[usize]) -> usize {
    if widths.is_empty() {
        return 0;
    }
    1 + widths.iter().map(|w| w + 3).sum::<usize>()
}

/// Select which columns to display with their widths. A table that is too wide
/// shows `ellipsis` in place of its middle columns.
fn select_visible_columns<'a>(
    cols: &'a [DisplayColumn],
    ellipsis: &'a DisplayColumn,
) -> (Vec<&'a DisplayColumn>, Vec<usize>) {
    let with_widths = |visible: Vec<&'a DisplayColumn>| {
        let widths: Vec<usize> = visible.iter().map(|col| col_width(col)).collect();
        (visible, widths)
    };

    let all = with_widths(cols.iter().collect());
    if table_width(&all.1) <= MAX_TABLE_WIDTH || cols.len() <= 2 {
        return all;
    }

    // The first and the last n columns, for the largest n that fits. n = 1
    // always does: three columns of MAX_COL_WIDTH stay below MAX_TABLE_WIDTH.
    let ends = |n: usize| {
        with_widths(
            cols[..n]
                .iter()
                .chain(std::iter::once(ellipsis))
                .chain(&cols[cols.len() - n..])
                .collect(),
        )
    };
    (2..=cols.len() / 2)
        .rev()
        .map(ends)
        .find(|(_, widths)| table_width(widths) <= MAX_TABLE_WIDTH)
        .unwrap_or_else(|| ends(1))
}

pub(crate) fn text_repr(inner: &InnerTable) -> String {
    let class_name = match inner {
        InnerTable::Float(_) => "IntervalTable",
        InnerTable::Integer(_) => "QuantizedIntervalTable",
    };
    let len = inner.len();
    let n_cols = inner.view().store().schema().keys.len();

    if n_cols == 0 {
        return format!("{class_name}: {} rows x 0 columns", fmt_count(len));
    }

    let (head_idx, tail_idx) = head_tail_indices(len);
    let all_indices: Vec<usize> = head_idx.iter().chain(tail_idx.iter()).copied().collect();
    let all_cols = extract_display_columns(inner, &all_indices);

    if all_cols.is_empty() {
        return format!("{class_name}: {} rows x {n_cols} columns", fmt_count(len));
    }

    let ellipsis_col = DisplayColumn {
        name: ELIDED_CELL.to_string(),
        dtype: ELIDED_CELL.to_string(),
        cells: vec![ELIDED_CELL.to_string(); all_cols[0].cells.len()],
        is_numeric: false,
    };
    let (display_cols, vis_widths) = select_visible_columns(&all_cols, &ellipsis_col);

    let head_count = head_idx.len();
    let has_row_tail = !tail_idx.is_empty();

    let mut out = String::new();

    // Title
    out.push_str(&format!(
        "{class_name}: {} rows x {n_cols} columns\n",
        fmt_count(len)
    ));

    // Top border
    out.push_str(&border_line(
        &vis_widths,
        '\u{250C}',
        '\u{252C}',
        '\u{2510}',
        '\u{2500}',
    ));

    // Column names
    out.push_str(&data_row(
        &vis_widths,
        &display_cols
            .iter()
            .map(|c| c.name.as_str())
            .collect::<Vec<_>>(),
        &display_cols,
    ));

    // Separator line
    out.push_str(&data_row(
        &vis_widths,
        &vec!["---"; display_cols.len()],
        &display_cols,
    ));

    // Dtype row
    out.push_str(&data_row(
        &vis_widths,
        &display_cols
            .iter()
            .map(|c| c.dtype.as_str())
            .collect::<Vec<_>>(),
        &display_cols,
    ));

    // Header/body separator
    out.push_str(&border_line(
        &vis_widths,
        '\u{255E}',
        '\u{256A}',
        '\u{2561}',
        '\u{2550}',
    ));

    // Head rows
    for row_i in 0..head_count {
        let row: Vec<&str> = display_cols
            .iter()
            .map(|c| c.cells[row_i].as_str())
            .collect();
        out.push_str(&data_row(&vis_widths, &row, &display_cols));
    }

    // Ellipsis + tail (row-wise)
    if has_row_tail {
        out.push_str(&data_row(
            &vis_widths,
            &vec!["\u{2026}"; display_cols.len()],
            &display_cols,
        ));
        for row_i in head_count..all_cols[0].cells.len() {
            let row: Vec<&str> = display_cols
                .iter()
                .map(|c| c.cells[row_i].as_str())
                .collect();
            out.push_str(&data_row(&vis_widths, &row, &display_cols));
        }
    }

    // Bottom border
    out.push_str(&border_line(
        &vis_widths,
        '\u{2514}',
        '\u{2534}',
        '\u{2518}',
        '\u{2500}',
    ));

    out.trim_end_matches('\n').to_string()
}

fn border_line(widths: &[usize], left: char, mid: char, right: char, fill: char) -> String {
    let mut s = String::new();
    s.push(left);
    for (i, &w) in widths.iter().enumerate() {
        for _ in 0..w + 2 {
            s.push(fill);
        }
        if i < widths.len() - 1 {
            s.push(mid);
        }
    }
    s.push(right);
    s.push('\n');
    s
}

fn data_row(widths: &[usize], values: &[&str], cols: &[&DisplayColumn]) -> String {
    let mut s = String::new();
    s.push('\u{2502}');
    for (i, (&w, val)) in widths.iter().zip(values.iter()).enumerate() {
        let display_val = truncate(val, w);
        if cols[i].is_numeric && *val != "\u{2026}" && *val != "---" {
            s.push_str(&format!(" {display_val:>w$} "));
        } else {
            s.push_str(&format!(" {display_val:<w$} "));
        }
        s.push('\u{2502}');
    }
    s.push('\n');
    s
}

// ---------------------------------------------------------------------------
// HTML repr
// ---------------------------------------------------------------------------

pub(crate) fn html_repr(inner: &InnerTable) -> String {
    let class_name = match inner {
        InnerTable::Float(_) => "IntervalTable",
        InnerTable::Integer(_) => "QuantizedIntervalTable",
    };
    let len = inner.len();
    let n_cols = inner.view().store().schema().keys.len();

    let (head_idx, tail_idx) = head_tail_indices(len);
    let all_indices: Vec<usize> = head_idx.iter().chain(tail_idx.iter()).copied().collect();
    let cols = extract_display_columns(inner, &all_indices);

    let mut out = format!(
        "<div>\n<small>{class_name}: {} rows &times; {n_cols} columns</small>\n",
        fmt_count(len)
    );
    if cols.is_empty() {
        out.push_str("</div>");
        return out;
    }

    // Fonts and colors come from the page, which can be light or dark.
    let muted = " style=\"opacity:0.7\"";
    out.push_str(
        "<table style=\"border-collapse:collapse;margin-top:4px\">\n\
         <thead style=\"border-bottom:1px solid rgba(128,128,128,0.4)\">\n",
    );
    out.push_str(&html_row("th", "", &cols, |col| &col.name));
    out.push_str(&html_row("td", muted, &cols, |col| &col.dtype));
    out.push_str("</thead>\n<tbody>\n");
    for row_i in 0..all_indices.len() {
        if row_i == head_idx.len() {
            out.push_str(&html_row("td", muted, &cols, |_| ELIDED_CELL));
        }
        out.push_str(&html_row("td", "", &cols, |col| &col.cells[row_i]));
    }
    out.push_str("</tbody>\n</table>\n</div>");
    out
}

/// One table row, with numbers on the right side of their cells.
fn html_row<'a>(
    tag: &str,
    attributes: &str,
    cols: &'a [DisplayColumn],
    text: impl Fn(&'a DisplayColumn) -> &'a str,
) -> String {
    let mut row = format!("<tr{attributes}>");
    for col in cols {
        let align = if col.is_numeric { "right" } else { "left" };
        row.push_str(&format!(
            "<{tag} style=\"padding:3px 10px;white-space:nowrap;text-align:{align}\">{}</{tag}>",
            html_escape(&truncate(text(col), MAX_COL_WIDTH))
        ));
    }
    row.push_str("</tr>\n");
    row
}

fn html_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dtype_label_i64() {
        assert_eq!(dtype_label(&DType::I64), "int");
    }

    #[test]
    fn test_dtype_label_f64() {
        assert_eq!(dtype_label(&DType::F64), "float");
    }

    #[test]
    fn test_dtype_label_categorical() {
        use columnar_store::CategoricalDtype;
        let cat =
            Arc::new(CategoricalDtype::new(vec!["a".into(), "b".into(), "c".into()]).unwrap());
        assert_eq!(dtype_label(&DType::Categorical(cat)), "cat[3]");
    }

    #[test]
    fn test_fmt_float_integer_valued() {
        assert_eq!(fmt_float(5.0), "5.0");
        assert_eq!(fmt_float(0.0), "0.0");
    }

    #[test]
    #[allow(clippy::approx_constant)]
    fn test_fmt_float_fractional() {
        assert_eq!(fmt_float(1.5), "1.5");
        assert_eq!(fmt_float(3.14159), "3.1416");
    }

    #[test]
    fn test_fmt_float_trailing_zeros() {
        assert_eq!(fmt_float(1.1), "1.1");
        assert_eq!(fmt_float(100.0), "100.0");
    }

    #[test]
    fn test_fmt_count() {
        assert_eq!(fmt_count(0), "0");
        assert_eq!(fmt_count(999), "999");
        assert_eq!(fmt_count(1000), "1,000");
        assert_eq!(fmt_count(5035), "5,035");
        assert_eq!(fmt_count(1000000), "1,000,000");
    }

    #[test]
    fn test_truncate_short() {
        assert_eq!(truncate("hello", 10), "hello");
    }

    #[test]
    fn test_truncate_long() {
        assert_eq!(truncate("abcdefghij", 5), "abcd\u{2026}");
    }

    #[test]
    fn test_truncate_unicode() {
        assert_eq!(
            truncate("\u{e1}\u{e9}\u{ed}\u{f3}\u{fa}", 3),
            "\u{e1}\u{e9}\u{2026}"
        );
    }

    #[test]
    fn test_head_tail_small() {
        let (h, t) = head_tail_indices(5);
        assert_eq!(h, vec![0, 1, 2, 3, 4]);
        assert!(t.is_empty());
    }

    #[test]
    fn test_head_tail_large() {
        let (h, t) = head_tail_indices(100);
        assert_eq!(h, vec![0, 1, 2, 3, 4]);
        assert_eq!(t, vec![95, 96, 97, 98, 99]);
    }

    #[test]
    fn test_text_repr_no_trailing_newline_float() {
        let table = crate::IntervalTable::<crate::Float>::new(vec![0.5, 2.0], vec![1.0, 3.0])
            .expect("construct float table");
        let inner = InnerTable::Float(table);
        let s = text_repr(&inner);
        assert!(
            !s.ends_with('\n'),
            "text_repr must not end with newline; got: {s:?}"
        );
    }

    #[test]
    fn test_text_repr_no_trailing_newline_integer() {
        let table = crate::IntervalTable::<crate::Integer>::new(vec![0, 10], vec![5, 20])
            .expect("construct integer table");
        let inner = InnerTable::Integer(table);
        let s = text_repr(&inner);
        assert!(
            !s.ends_with('\n'),
            "text_repr must not end with newline; got: {s:?}"
        );
    }
}
