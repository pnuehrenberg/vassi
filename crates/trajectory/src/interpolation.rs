use std::sync::Arc;

use ndarray::{Array, ArrayView, Axis, CowArray, IxDyn};

use columnar_store::storage::arrow_backed_array::ArrowElement;
use columnar_store::{Column, ColumnBuffer, ColumnWriter, MmapPolicy, Selector};

use crate::error::{Error, Result};

/// Largest memory that filling at an inferred timestep may add, in bytes.
const MAX_ADDED_BYTES: u128 = 1 << 30;

/// Whether resampling `columns` from `rows` to `target_rows` rows adds more than
/// [`MAX_ADDED_BYTES`].
pub(crate) fn exceeds_added_bytes_limit<'a>(
    columns: impl IntoIterator<Item = &'a Column>,
    rows: usize,
    target_rows: usize,
) -> bool {
    let row_bytes: u128 = columns
        .into_iter()
        .map(|column| {
            let element_bytes = match column {
                Column::F64(_) => size_of::<f64>(),
                Column::I64(_) => size_of::<i64>(),
                Column::Categorical { .. } => size_of::<u8>(),
            };
            (element_bytes * column.trailing_shape().iter().product::<usize>()) as u128
        })
        .sum();
    let added_rows = target_rows.saturating_sub(rows) as u128;
    added_rows.saturating_mul(row_bytes) > MAX_ADDED_BYTES
}

/// Select rows from an N-D ArrayView according to a Selector.
///
/// The result is in standard layout, contiguous and in row order. It borrows from a
/// column in this layout when the selector is All or a contiguous Range, and is a copy
/// otherwise.
pub(crate) fn select_rows_view<'a, T: Clone>(
    mut arr: ArrayView<'a, T, IxDyn>,
    selector: &Selector,
) -> CowArray<'a, T, IxDyn> {
    let selected = if selector.is_all() {
        CowArray::from(arr)
    } else if let Some(range) = selector.as_range() {
        arr.slice_axis_inplace(Axis(0), ndarray::Slice::from(range.start..range.end));
        CowArray::from(arr)
    } else if let Some(indices) = selector.as_indices() {
        gather_rows(&arr, indices)
    } else if let Some(ranges) = selector.as_ranges() {
        let indices: Vec<usize> = ranges.iter().flat_map(|r| r.clone()).collect();
        gather_rows(&arr, &indices)
    } else {
        // Fallback: treat as all
        CowArray::from(arr)
    };
    if selected.is_standard_layout() {
        selected
    } else {
        CowArray::from(selected.as_standard_layout().into_owned())
    }
}

/// The values of a scalar column that [`select_rows_view`] selected.
pub(crate) fn selected_slice<'a, T>(selected: &'a CowArray<'_, T, IxDyn>) -> &'a [T] {
    selected
        .as_slice()
        .expect("invariant: selected rows are in standard layout")
}

/// Gather rows by index from an ArrayView into an owned CowArray.
fn gather_rows<'a, T: Clone>(
    arr: &ArrayView<'a, T, IxDyn>,
    indices: &[usize],
) -> CowArray<'a, T, IxDyn> {
    let trailing_shape = &arr.shape()[1..];
    let trailing_size: usize = trailing_shape.iter().product();
    let selected_len = indices.len();
    let mut output_shape = vec![selected_len];
    output_shape.extend(trailing_shape);
    let mut result = Vec::with_capacity(selected_len * trailing_size);
    for &i in indices {
        let row = arr.index_axis(Axis(0), i);
        result.extend(row.iter().cloned());
    }
    CowArray::from(
        Array::from_shape_vec(IxDyn(&output_shape), result)
            .expect("select_rows: shape mismatch (internal error)"),
    )
}

/// Repeat the first selected row of a column `n` times.
pub(crate) fn repeat_first_row(
    column: &Column,
    selector: &Selector,
    store_len: usize,
    n: usize,
) -> Result<Column> {
    let first = selector.absolute_index(0, store_len).ok_or(Error::Empty)?;
    Ok(column.slice_axis0(first, first + 1).replicate_first_row(n))
}

/// Pre-compute slopes for each interval.
fn precompute_slopes(values: &[f64], old_ts: &[f64]) -> Vec<f64> {
    let n = old_ts.len();
    let mut slopes = Vec::with_capacity(n.saturating_sub(1));
    for i in 0..n.saturating_sub(1) {
        // SAFETY: i+1 < n guaranteed by loop bound
        let dt = unsafe { *old_ts.get_unchecked(i + 1) - *old_ts.get_unchecked(i) };
        if dt.abs() < f64::EPSILON {
            slopes.push(0.0);
        } else {
            let dv = unsafe { *values.get_unchecked(i + 1) - *values.get_unchecked(i) };
            slopes.push(dv / dt);
        }
    }
    slopes
}

/// Interval-based 1D linear interpolation with pre-computed slopes.
fn interp_1d_intervals(
    out: &mut [f64],
    vals: &[f64],
    slopes: &[f64],
    old_ts: &[f64],
    new_ts: &[f64],
) {
    let n_old = old_ts.len();
    let n_new = out.len();
    let n_intervals = n_old.saturating_sub(1);

    unsafe {
        let out_ptr: *mut f64 = out.as_mut_ptr();
        let mut cursor = 0usize;

        for j in 0..n_intervals {
            let base = *vals.get_unchecked(j);
            let slope = *slopes.get_unchecked(j);
            let t0 = *old_ts.get_unchecked(j);
            let t_end = *old_ts.get_unchecked(j + 1);

            let start = cursor;
            while cursor < n_new && *new_ts.get_unchecked(cursor) < t_end {
                cursor += 1;
            }

            for k in start..cursor {
                let t = *new_ts.get_unchecked(k);
                out_ptr.add(k).write(base + slope * (t - t0));
            }
        }

        if n_intervals > 0 {
            let j = n_intervals - 1;
            let base = *vals.get_unchecked(j);
            let slope = *slopes.get_unchecked(j);
            let t0 = *old_ts.get_unchecked(j);
            for k in cursor..n_new {
                let t = *new_ts.get_unchecked(k);
                out_ptr.add(k).write(base + slope * (t - t0));
            }
        }
    }
}

/// Two-pointer scan yielding the nearest-neighbor index for each output timestamp.
fn scan_nearest_indices(old_ts: &[f64], new_ts: &[f64]) -> Vec<usize> {
    let n_old = old_ts.len();
    let last = n_old.saturating_sub(2);
    let mut indices = Vec::with_capacity(new_ts.len());
    let mut pos = 0usize;
    for &t in new_ts {
        while pos < last && old_ts[pos + 1] <= t {
            pos += 1;
        }
        let dt = old_ts[pos + 1] - old_ts[pos];
        let frac = if dt.abs() < f64::EPSILON {
            0.0
        } else {
            (t - old_ts[pos]) / dt
        };
        indices.push(if frac < 0.5 { pos } else { pos + 1 });
    }
    indices
}

/// Put recorded values where `resampled` is not finite, in the rows that lie within
/// `tolerance` of a recorded timestamp.
///
/// A slope towards NaN or infinity is not finite, and neither is the interpolated value
/// at the finite end of it.
fn restore_recorded_values(
    resampled: &mut [f64],
    recorded: &ArrayView<'_, f64, IxDyn>,
    old_ts: &[f64],
    new_ts: &[f64],
    tolerance: f64,
) {
    let row_size: usize = recorded.shape()[1..].iter().product();
    let mut pos = 0usize;
    for (&t, values) in new_ts
        .iter()
        .zip(resampled.chunks_exact_mut(row_size.max(1)))
    {
        if values.iter().all(|value| value.is_finite()) {
            continue;
        }
        while pos + 1 < old_ts.len() && old_ts[pos + 1] <= t + tolerance {
            pos += 1;
        }
        if (old_ts[pos] - t).abs() > tolerance {
            continue;
        }
        for (value, &recorded) in values.iter_mut().zip(recorded.index_axis(Axis(0), pos)) {
            if !value.is_finite() {
                *value = recorded;
            }
        }
    }
}

/// Resample a single column via fused scan + interpolation.
///
/// A new timestamp within `tolerance` of an old one stands for the same row.
pub(crate) fn resample_column_scan(
    column: &Column,
    selector: &Selector,
    store_len: usize,
    old_ts: &[f64],
    new_ts: &[f64],
    tolerance: f64,
    policy: Option<&MmapPolicy>,
) -> Result<Column> {
    let n_old = old_ts.len();
    let n_new = new_ts.len();
    if n_old == 1 {
        // A single row has no neighbor to interpolate with.
        return repeat_first_row(column, selector, store_len, n_new);
    }
    let last = n_old.saturating_sub(2);
    debug_assert!(
        n_old >= 2,
        "resample_column_scan requires at least 2 input timestamps, got {n_old}"
    );

    match column {
        Column::F64(_) => {
            let view = column.as_f64_view()?;
            let selected = select_rows_view(view, selector);
            let mut output_shape = vec![n_new];
            output_shape.extend(&selected.shape()[1..]);
            let mut buf = ColumnBuffer::<f64>::new(&output_shape, policy)?;
            if column.ndim() == 1 {
                // Hot path: interval-based vectorisable interpolation
                let vals = selected_slice(&selected);
                let slopes = precompute_slopes(vals, old_ts);
                interp_1d_intervals(
                    buf.as_mut_slice()
                        .expect("interpolation buffer is not shared-backed"),
                    vals,
                    &slopes,
                    old_ts,
                    new_ts,
                );
            } else {
                // N-D: per-row linear interpolation with fused scan
                let mut pos = 0usize;
                for &t in new_ts {
                    while pos < last && old_ts[pos + 1] <= t {
                        pos += 1;
                    }
                    let dt = old_ts[pos + 1] - old_ts[pos];
                    let frac = if dt.abs() < f64::EPSILON {
                        0.0
                    } else {
                        (t - old_ts[pos]) / dt
                    };
                    let row0 = selected.index_axis(Axis(0), pos);
                    let row1 = selected.index_axis(Axis(0), pos + 1);
                    for (v0, v1) in row0.iter().zip(row1.iter()) {
                        buf.push(v0 + frac * (v1 - v0))?;
                    }
                }
            }
            restore_recorded_values(
                buf.as_mut_slice()
                    .expect("interpolation buffer is not shared-backed"),
                &selected.view(),
                old_ts,
                new_ts,
                tolerance,
            );
            Ok(buf.into_column(IxDyn(&output_shape))?)
        }
        Column::I64(_) => {
            let view = column.as_i64_view()?;
            let selected = select_rows_view(view, selector);
            if column.ndim() == 1 {
                // Hot path: fused scan — lerp in f64, round, write i64 directly
                let vals = selected_slice(&selected);
                let mut buf = ColumnBuffer::<i64>::new(&[n_new], policy)?;
                let out = buf
                    .as_mut_slice()
                    .expect("interpolation buffer is not shared-backed");
                let mut pos = 0usize;
                for (k, &t) in new_ts.iter().enumerate() {
                    while pos < last && old_ts[pos + 1] <= t {
                        pos += 1;
                    }
                    let dt = old_ts[pos + 1] - old_ts[pos];
                    let frac = if dt.abs() < f64::EPSILON {
                        0.0
                    } else {
                        (t - old_ts[pos]) / dt
                    };
                    let v0 = vals[pos] as f64;
                    let v1 = vals[pos + 1] as f64;
                    out[k] = (v0 + frac * (v1 - v0)).round() as i64;
                }
                Ok(buf.into_column(IxDyn(&[n_new]))?)
            } else {
                // N-D: nearest-neighbor
                let indices = scan_nearest_indices(old_ts, new_ts);
                gather_nd_rows_buffered(&selected, &indices, policy, |buf, shape| {
                    buf.into_column(IxDyn(&shape)).map_err(Error::from)
                })
            }
        }
        Column::Categorical { dtype, .. } => {
            let view = column.as_u8_view()?;
            let selected = select_rows_view(view, selector);
            let indices = scan_nearest_indices(old_ts, new_ts);
            if column.ndim() == 1 {
                let vals = selected_slice(&selected);
                let mut buf = ColumnBuffer::<u8>::new(&[indices.len()], policy)?;
                let out = buf
                    .as_mut_slice()
                    .expect("interpolation buffer is not shared-backed");
                for (k, &i) in indices.iter().enumerate() {
                    out[k] = vals[i];
                }
                Ok(buf.into_categorical_column(IxDyn(&[indices.len()]), Arc::clone(dtype))?)
            } else {
                let dtype = Arc::clone(dtype);
                gather_nd_rows_buffered(&selected, &indices, policy, |buf, shape| {
                    buf.into_categorical_column(IxDyn(&shape), Arc::clone(&dtype))
                        .map_err(Error::from)
                })
            }
        }
    }
}

/// Gather N-D rows by index into a ColumnBuffer, respecting MmapPolicy.
fn gather_nd_rows_buffered<T>(
    selected: &CowArray<T, IxDyn>,
    indices: &[usize],
    policy: Option<&MmapPolicy>,
    build: impl FnOnce(ColumnBuffer<T>, Vec<usize>) -> Result<Column>,
) -> Result<Column>
where
    T: Clone + ArrowElement,
{
    let trailing_shape = &selected.shape()[1..];
    let mut output_shape = vec![indices.len()];
    output_shape.extend(trailing_shape);
    let mut buf = ColumnBuffer::new(&output_shape, policy)?;
    for &i in indices {
        let row = selected.index_axis(Axis(0), i);
        if let Some(slice) = row.as_slice() {
            buf.extend_from_slice(slice)?;
        } else {
            for &v in row.iter() {
                buf.push(v)?;
            }
        }
    }
    build(buf, output_shape)
}

#[cfg(test)]
mod tests {
    use super::*;
    use columnar_store::{CategoricalDtype, ColumnBuffer, ColumnWriter};
    use ndarray::IxDyn;

    #[test]
    fn added_bytes_are_limited_to_one_gibibyte() {
        const GIB: usize = 1 << 30;
        let scalar = [col_f64(&[0.0])];
        let codes = [col_codes(
            &[0],
            Arc::new(CategoricalDtype::new(vec!["a".into()]).expect("cat")),
        )];
        let vector = [col_f64_shaped(&[1, 2, 4], &[0.0; 8])];
        // 8 + 8 + 48 bytes per row.
        let several = [
            col_f64(&[0.0]),
            col_i64(&[0]),
            col_f64_shaped(&[1, 2, 3], &[0.0; 6]),
        ];
        for (columns, row_bytes) in [
            (&scalar[..], 8),
            (&codes[..], 1),
            (&vector[..], 64),
            (&several[..], 64),
        ] {
            let rows = 5;
            let at_limit = rows + GIB / row_bytes;
            for (target_rows, exceeds) in [
                (rows, false),
                (rows - 1, false),
                (at_limit - 1, false),
                (at_limit, false),
                (at_limit + 1, true),
                (usize::MAX, true),
            ] {
                assert_eq!(
                    exceeds_added_bytes_limit(columns, rows, target_rows),
                    exceeds,
                    "{row_bytes} bytes per row, {target_rows} rows"
                );
            }
        }
    }

    fn old_ts_3() -> [f64; 3] {
        [0.0, 1.0, 2.0]
    }
    fn new_ts_2() -> [f64; 2] {
        [0.5, 1.5]
    }

    fn col_f64(values: &[f64]) -> Column {
        let len = values.len();
        let mut buf = ColumnBuffer::<f64>::new(&[len], None).expect("buf");
        buf.extend_from_slice(values).expect("extend");
        buf.into_column(IxDyn(&[len])).expect("finish")
    }

    fn col_f64_shaped(shape: &[usize], data: &[f64]) -> Column {
        let mut buf = ColumnBuffer::<f64>::new(shape, None).expect("buf");
        buf.extend_from_slice(data).expect("extend");
        buf.into_column(IxDyn(shape)).expect("finish")
    }

    fn col_i64(values: &[i64]) -> Column {
        let len = values.len();
        let mut buf = ColumnBuffer::<i64>::new(&[len], None).expect("buf");
        buf.extend_from_slice(values).expect("extend");
        buf.into_column(IxDyn(&[len])).expect("finish")
    }

    fn col_i64_shaped(shape: &[usize], data: &[i64]) -> Column {
        let mut buf = ColumnBuffer::<i64>::new(shape, None).expect("buf");
        buf.extend_from_slice(data).expect("extend");
        buf.into_column(IxDyn(shape)).expect("finish")
    }

    fn col_codes(codes: &[u8], dtype: Arc<CategoricalDtype>) -> Column {
        let len = codes.len();
        let mut buf = ColumnBuffer::<u8>::new(&[len], None).expect("buf");
        buf.extend_from_slice(codes).expect("extend");
        buf.into_categorical_column(IxDyn(&[len]), dtype)
            .expect("finish")
    }

    // --- select_rows_view ---

    #[test]
    fn select_rows_view_all() {
        let arr = ndarray::Array::from_vec(vec![10.0, 20.0, 30.0])
            .into_dyn()
            .into_shared();
        let cow = select_rows_view(arr.view(), &Selector::all());
        assert!(cow.is_view());
        assert_eq!(cow.as_slice().expect("slice"), &[10.0, 20.0, 30.0]);
    }

    #[test]
    fn select_rows_view_range() {
        let arr = ndarray::Array::from_vec(vec![10.0, 20.0, 30.0, 40.0])
            .into_dyn()
            .into_shared();
        let cow = select_rows_view(arr.view(), &Selector::range(1..3, 4).expect("valid range"));
        assert!(cow.is_view());
        assert_eq!(cow.as_slice().expect("slice"), &[20.0, 30.0]);
    }

    #[test]
    fn select_rows_view_indices() {
        let arr = ndarray::Array::from_vec(vec![10.0, 20.0, 30.0, 40.0])
            .into_dyn()
            .into_shared();
        let cow = select_rows_view(
            arr.view(),
            &Selector::indices(vec![0, 2, 3], 4).expect("valid indices"),
        );
        assert!(cow.is_owned());
        assert_eq!(cow.as_slice().expect("slice"), &[10.0, 30.0, 40.0]);
    }

    #[test]
    fn select_rows_view_copies_a_strided_column() {
        let table = ndarray::arr2(&[[10.0, 1.0], [20.0, 2.0], [30.0, 3.0]]);
        let strided = table.column(0).into_dyn();
        for (selector, expected) in [
            (Selector::all(), &[10.0, 20.0, 30.0][..]),
            (Selector::range(1..3, 3).expect("range"), &[20.0, 30.0]),
        ] {
            let cow = select_rows_view(strided.clone(), &selector);
            assert!(cow.is_owned());
            assert_eq!(selected_slice(&cow), expected);
        }
        let columns_first = table.t().into_dyn();
        let cow = select_rows_view(columns_first, &Selector::all());
        assert_eq!(selected_slice(&cow), &[10.0, 20.0, 30.0, 1.0, 2.0, 3.0]);
    }

    // --- resample_column_scan ---

    #[test]
    fn resample_scan_f64_1d() {
        let col = col_f64(&[0.0, 10.0, 20.0]);
        let old_ts = old_ts_3();
        let new_ts = new_ts_2();
        let result = resample_column_scan(&col, &Selector::all(), 3, &old_ts, &new_ts, 0.0, None)
            .expect("ok");
        let arr = result.as_f64_view().expect("f64");
        assert_eq!(arr.len(), 2);
        assert!((arr[[0]] - 5.0).abs() < 1e-10);
        assert!((arr[[1]] - 15.0).abs() < 1e-10);
    }

    #[test]
    fn resample_scan_f64_nd() {
        let col = col_f64_shaped(&[3, 2], &[0.0, 100.0, 10.0, 200.0, 20.0, 300.0]);
        let old_ts = old_ts_3();
        let new_ts = new_ts_2();
        let result = resample_column_scan(&col, &Selector::all(), 3, &old_ts, &new_ts, 0.0, None)
            .expect("ok");
        let arr = result.as_f64_view().expect("f64");
        assert_eq!(arr.shape(), &[2, 2]);
        assert!((arr[[0, 0]] - 5.0).abs() < 1e-10);
        assert!((arr[[0, 1]] - 150.0).abs() < 1e-10);
    }

    #[test]
    fn resample_scan_keeps_recorded_values_beside_nan() {
        // The first value of the second row is unknown.
        let data = [1.0, 2.0, f64::NAN, 4.0, 5.0, 6.0];
        let new_ts = [1e-5, 1.0, 1.5, 2.0 - 1e-5];
        let result = resample_column_scan(
            &col_f64_shaped(&[3, 2], &data),
            &Selector::all(),
            3,
            &old_ts_3(),
            &new_ts,
            1e-4,
            None,
        )
        .expect("ok");
        let arr = result.as_f64_view().expect("f64");
        assert_eq!((arr[[0, 0]], arr[[3, 0]]), (1.0, 5.0));
        assert!(arr[[1, 0]].is_nan() && arr[[2, 0]].is_nan());
        // Finite values are interpolated.
        let finite = [2.0 + 2e-5, 4.0, 5.0, 6.0 - 2e-5];
        for (row, expected) in finite.into_iter().enumerate() {
            assert!((arr[[row, 1]] - expected).abs() < 1e-10);
        }
    }

    #[test]
    fn resample_scan_i64_1d() {
        let col = col_i64(&[0i64, 10, 20]);
        let old_ts = old_ts_3();
        let new_ts = new_ts_2();
        let result = resample_column_scan(&col, &Selector::all(), 3, &old_ts, &new_ts, 0.0, None)
            .expect("ok");
        let arr = result.as_i64_view().expect("i64");
        assert_eq!(arr[[0]], 5);
        assert_eq!(arr[[1]], 15);
    }

    #[test]
    fn resample_scan_i64_nd() {
        let col = col_i64_shaped(&[3, 2], &[1i64, 2, 3, 4, 5, 6]);
        let old_ts = old_ts_3();
        let new_ts = [0.3, 1.7];
        let result = resample_column_scan(&col, &Selector::all(), 3, &old_ts, &new_ts, 0.0, None)
            .expect("ok");
        let arr = result.as_i64_view().expect("i64");
        assert_eq!(arr.shape(), &[2, 2]);
        assert_eq!(arr[[0, 0]], 1);
        assert_eq!(arr[[1, 0]], 5);
    }

    #[test]
    fn resample_scan_categorical_1d() {
        let cat = Arc::new(
            CategoricalDtype::new(vec!["low".into(), "mid".into(), "high".into()]).expect("cat"),
        );
        let col = col_codes(&[0u8, 1, 2], Arc::clone(&cat));
        let old_ts = old_ts_3();
        let new_ts = [0.3, 1.7];
        let result = resample_column_scan(&col, &Selector::all(), 3, &old_ts, &new_ts, 0.0, None)
            .expect("ok");
        let view = result.as_u8_view().expect("u8 view");
        assert_eq!(view.len(), 2);
        assert_eq!(view[[0]], 0);
        assert_eq!(view[[1]], 2);
        if let Column::Categorical { dtype, .. } = &result {
            assert!(Arc::ptr_eq(dtype, &cat));
        } else {
            panic!("expected Categorical");
        }
    }

    #[test]
    fn resample_scan_returns_the_error_of_a_buffer_without_a_directory() {
        let cat = Arc::new(CategoricalDtype::new(vec!["a".into(), "b".into()]).expect("cat"));
        let mut codes = ColumnBuffer::<u8>::new(&[3, 2], None).expect("buf");
        codes
            .extend_from_slice(&[0, 1, 0, 1, 0, 1])
            .expect("extend");
        let codes = codes
            .into_categorical_column(IxDyn(&[3, 2]), cat)
            .expect("finish");
        let policy = MmapPolicy {
            threshold_bytes: 0,
            scratch_dir: Some("/no/such/directory".into()),
        };
        for column in [
            col_f64_shaped(&[3, 2], &[0.0; 6]),
            col_i64_shaped(&[3, 2], &[0; 6]),
            codes,
        ] {
            let result = resample_column_scan(
                &column,
                &Selector::all(),
                3,
                &old_ts_3(),
                &new_ts_2(),
                0.0,
                Some(&policy),
            );
            assert!(
                matches!(result, Err(Error::Store(columnar_store::Error::Io(_)))),
                "{result:?}"
            );
        }
    }

    #[test]
    fn resample_scan_f64_1d_indices() {
        let col = col_f64(&[0.0, 10.0, 20.0, 30.0]);
        let sel = Selector::indices(vec![0, 2, 3], 4).expect("valid indices");
        let old_ts = old_ts_3();
        let new_ts = new_ts_2();
        let result = resample_column_scan(&col, &sel, 4, &old_ts, &new_ts, 0.0, None).expect("ok");
        let arr = result.as_f64_view().expect("f64");
        assert!((arr[[0]] - 10.0).abs() < 1e-10);
        assert!((arr[[1]] - 25.0).abs() < 1e-10);
    }
}
