//! Sliding window aggregation, one input channel at a time.
//!
//! Neighboring targets share most of their window. The accumulators add the
//! values that enter it and remove those that leave.

use crate::window::deque::MonotonicDeque;
use crate::window::resolve::{clip_window, resolve_slice};
use crate::window::running_sum::RunningSum;
use crate::window::sorted_window::SortedWindow;
use crate::window::targets::WriteTarget;
use crate::window::types::Aggregation;

/// Where the results of one channel go in the output `(T, out_k, D)`.
///
/// - C-order:     `row_stride = out_k * D`, `ok_stride = D`, `dim_offset = dim`
/// - Fortran-order: `row_stride = 1`, `ok_stride = T`, `dim_offset = dim * T * out_k`
///
/// Index formula: `output[t * row_stride + ok * ok_stride + dim_offset]`
pub(crate) struct OutputMapping {
    /// Stride between output timestamps.
    pub row_stride: isize,
    /// Stride between consecutive output feature slots (the `out_k` axis).
    pub ok_stride: isize,
    /// Base feature index for this input channel (`feat * channels_per_feature`).
    pub ok_base: usize,
    /// Offset for the dimension axis (`dim * d_stride`).
    pub dim_offset: isize,
}

/// What all channels share.
pub(crate) struct StreamConfig<'a> {
    pub half_window: usize,
    pub window_size: usize,
    pub t_len: usize,
    pub slices: &'a [(f64, f64)],
    pub aggregations: &'a [Aggregation],
    /// Whether the value at the target is the first output slot of a channel.
    pub passthrough: bool,
}

/// The accumulators of one channel, for each slice.
struct SliceAccumulators {
    min_deques: Vec<MonotonicDeque>,
    max_deques: Vec<MonotonicDeque>,
    mean_sums: Vec<RunningSum>,
    sorted_windows: Vec<SortedWindow>,
    /// Previous absolute slice bounds `(abs_start, abs_end)` per slice.
    prev_bounds: Vec<(usize, usize)>,
    /// Current absolute slice bounds `(abs_start, abs_end)` per slice.
    cur_bounds: Vec<(usize, usize)>,
}

impl SliceAccumulators {
    fn new(num_slices: usize, aggregations: &[Aggregation]) -> Self {
        let has_min = aggregations.iter().any(|a| matches!(a, Aggregation::Min));
        let has_max = aggregations.iter().any(|a| matches!(a, Aggregation::Max));
        let has_mean = aggregations.iter().any(|a| matches!(a, Aggregation::Mean));
        let has_quantile = aggregations
            .iter()
            .any(|a| matches!(a, Aggregation::Quantile(_)));

        Self {
            min_deques: if has_min {
                (0..num_slices).map(|_| MonotonicDeque::new(true)).collect()
            } else {
                Vec::new()
            },
            max_deques: if has_max {
                (0..num_slices)
                    .map(|_| MonotonicDeque::new(false))
                    .collect()
            } else {
                Vec::new()
            },
            mean_sums: if has_mean {
                (0..num_slices).map(|_| RunningSum::new()).collect()
            } else {
                Vec::new()
            },
            sorted_windows: if has_quantile {
                (0..num_slices).map(|_| SortedWindow::new()).collect()
            } else {
                Vec::new()
            },
            prev_bounds: vec![(0, 0); num_slices],
            cur_bounds: vec![(0, 0); num_slices],
        }
    }

    fn swap_bounds(&mut self) {
        std::mem::swap(&mut self.prev_bounds, &mut self.cur_bounds);
    }

    fn clear_all(&mut self) {
        for d in &mut self.min_deques {
            d.clear();
        }
        for d in &mut self.max_deques {
            d.clear();
        }
        for rs in &mut self.mean_sums {
            rs.clear();
        }
        for sw in &mut self.sorted_windows {
            sw.clear();
        }
    }

    /// Add a value to the accumulators of slice `s`.
    #[inline]
    fn push_all(&mut self, s: usize, index: usize, value: f64) {
        if !self.min_deques.is_empty() {
            self.min_deques[s].push(index, value);
        }
        if !self.max_deques.is_empty() {
            self.max_deques[s].push(index, value);
        }
        if !self.mean_sums.is_empty() {
            self.mean_sums[s].add(value);
        }
        if !self.sorted_windows.is_empty() {
            self.sorted_windows[s].insert(value);
        }
    }

    /// Remove a value from the mean and the quantiles of slice `s`. The deques of
    /// min and max drop entries by their index.
    #[inline]
    fn remove_departing(&mut self, s: usize, value: f64) {
        if !self.mean_sums.is_empty() {
            self.mean_sums[s].remove(value);
        }
        if !self.sorted_windows.is_empty() {
            self.sorted_windows[s].remove(value);
        }
    }

    /// Sum slice `s` again from `values`, the values it contains, if an
    /// infinity left its running sum without a value.
    #[inline]
    fn restore_mean(&mut self, s: usize, values: impl Iterator<Item = f64>) {
        if let Some(running) = self.mean_sums.get_mut(s)
            && running.is_lost()
        {
            running.clear();
            values.for_each(|value| running.add(value));
        }
    }

    /// Expire min/max deque entries whose index is before `new_start` for slice `s`.
    #[inline]
    fn pop_expired_all(&mut self, s: usize, new_start: usize) {
        if !self.min_deques.is_empty() {
            self.min_deques[s].pop_expired(new_start);
        }
        if !self.max_deques.is_empty() {
            self.max_deques[s].pop_expired(new_start);
        }
    }
}

/// The value of the channel at the timestamp `t`.
#[inline]
fn read_value(data: &[f64], t: usize, stride: usize) -> f64 {
    data[t * stride]
}

/// # Safety
/// `ptr.offset(idx)` must be inside a valid allocation.
#[inline]
unsafe fn write_output(ptr: *mut f64, idx: isize, value: f64) {
    unsafe { ptr.offset(idx).write(value) };
}

/// Aggregate one channel for all targets.
///
/// # Arguments
/// * `data`: flat slice starting at the first value of the channel
/// * `stride`: values between timestamps (K×D)
/// * `targets`: targets sorted by `t`
/// * `output`: pointer to the flat output
///
/// # Safety
/// `output` must point to an allocation that contains every index of `out_map`,
/// and concurrent callers must write to different indices.
pub(crate) fn aggregate_channel(
    data: &[f64],
    stride: usize,
    targets: &[WriteTarget],
    output: *mut f64,
    config: &StreamConfig,
    out_map: &OutputMapping,
) {
    if targets.is_empty() {
        return;
    }

    let num_slices = config.slices.len();
    let mut accs = SliceAccumulators::new(num_slices, config.aggregations);
    let mut prev_t: Option<usize> = None;
    // Slice bounds within a window of `resolved_len`. No window is empty.
    let mut relative_bounds = vec![(0, 0); num_slices];
    let mut resolved_len = 0;

    for target in targets {
        let t = target.t;
        let (w_start, w_end) = clip_window(t, config.half_window, config.t_len);
        let w_len = w_end - w_start;

        // The window length changes only where the window is clipped.
        if w_len != resolved_len {
            for (bounds, &(start, end)) in relative_bounds.iter_mut().zip(config.slices) {
                *bounds = resolve_slice(start, end, w_len);
            }
            resolved_len = w_len;
        }
        for (bounds, &(start, end)) in accs.cur_bounds.iter_mut().zip(&relative_bounds) {
            *bounds = (w_start + start, w_start + end);
        }

        let gap = prev_t.map(|pt| t.wrapping_sub(pt)).unwrap_or(usize::MAX);

        if gap == 0 {
            // The same timestamp again: the accumulators are right already.
        } else if gap < config.window_size && prev_t.is_some() {
            // The bounds never decrease in `t`. A target further away than the
            // slice is wide leaves no overlap, and the clamps replace every
            // value of the slice.
            #[allow(clippy::needless_range_loop)]
            for s in 0..num_slices {
                let (old_s, old_e) = accs.prev_bounds[s];
                let (new_s, new_e) = accs.cur_bounds[s];

                accs.pop_expired_all(s, new_s);

                let rm_end = old_e.min(new_s);
                for i in old_s..rm_end {
                    accs.remove_departing(s, read_value(data, i, stride));
                }

                let push_start = new_s.max(old_e);
                for i in push_start..new_e {
                    accs.push_all(s, i, read_value(data, i, stride));
                }

                accs.restore_mean(s, (new_s..new_e).map(|i| read_value(data, i, stride)));
            }
        } else {
            // The first target, or no overlap with the last window.
            rebuild_all(&mut accs, data, stride, config);
        }

        if config.passthrough {
            let out_idx = target.out_row as isize * out_map.row_stride
                + out_map.ok_base as isize * out_map.ok_stride
                + out_map.dim_offset;
            // SAFETY: `out_map` and the target give every channel its own positions.
            unsafe { write_output(output, out_idx, read_value(data, t, stride)) };
        }

        let agg_base = out_map.ok_base + usize::from(config.passthrough);
        for (a, agg) in config.aggregations.iter().enumerate() {
            for s in 0..num_slices {
                let ok = agg_base + a * num_slices + s;
                let out_idx = target.out_row as isize * out_map.row_stride
                    + ok as isize * out_map.ok_stride
                    + out_map.dim_offset;
                let value = match agg {
                    Aggregation::Min => accs.min_deques[s].current(),
                    Aggregation::Max => accs.max_deques[s].current(),
                    Aggregation::Mean => accs.mean_sums[s].mean(),
                    Aggregation::Quantile(q) => accs.sorted_windows[s].quantile(*q),
                };
                // SAFETY: `out_map` and the target give every channel its own positions.
                unsafe { write_output(output, out_idx, value) };
            }
        }

        accs.swap_bounds();
        prev_t = Some(t);
    }
}

/// Fill the accumulators with the values in `accs.cur_bounds`.
fn rebuild_all(accs: &mut SliceAccumulators, data: &[f64], stride: usize, config: &StreamConfig) {
    accs.clear_all();
    let num_slices = config.slices.len();

    #[allow(clippy::needless_range_loop)]
    for s in 0..num_slices {
        let (abs_start, abs_end) = accs.cur_bounds[s];
        for i in abs_start..abs_end {
            accs.push_all(s, i, read_value(data, i, stride));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_config<'a>(
        half_window: usize,
        window_size: usize,
        t_len: usize,
        slices: &'a [(f64, f64)],
        aggregations: &'a [Aggregation],
    ) -> StreamConfig<'a> {
        StreamConfig {
            half_window,
            window_size,
            t_len,
            slices,
            aggregations,
            passthrough: false,
        }
    }

    /// `make_config` with the value at the target as the first slot.
    fn make_passthrough_config<'a>(
        half_window: usize,
        window_size: usize,
        t_len: usize,
        slices: &'a [(f64, f64)],
        aggregations: &'a [Aggregation],
    ) -> StreamConfig<'a> {
        StreamConfig {
            passthrough: true,
            ..make_config(half_window, window_size, t_len, slices, aggregations)
        }
    }

    /// C-order, for D=1 and one channel.
    fn row_major(row_stride: usize) -> OutputMapping {
        OutputMapping {
            row_stride: row_stride as isize,
            ok_stride: 1,
            ok_base: 0,
            dim_offset: 0,
        }
    }

    #[test]
    fn test_single_min() {
        let data = vec![5.0, 3.0, 7.0, 1.0, 4.0];
        let targets = (0..5)
            .map(|t| WriteTarget { t, out_row: t })
            .collect::<Vec<_>>();
        let slices = [(0.0, 1.0)];
        let aggs = [Aggregation::Min];
        let config = make_config(1, 3, 5, &slices, &aggs);

        let mut output = vec![0.0; 5];
        aggregate_channel(
            &data,
            1,
            &targets,
            output.as_mut_ptr(),
            &config,
            &row_major(1),
        );

        // t=0: window [5, 3] → 3
        assert_eq!(output[0], 3.0);
        // t=1: window [5, 3, 7] → 3
        assert_eq!(output[1], 3.0);
        // t=2: window [3, 7, 1] → 1
        assert_eq!(output[2], 1.0);
        // t=3: window [7, 1, 4] → 1
        assert_eq!(output[3], 1.0);
        // t=4: window [1, 4] → 1
        assert_eq!(output[4], 1.0);
    }

    #[test]
    fn test_min_max_mean() {
        let data: Vec<f64> = (1..=5).map(|v| v as f64).collect();
        let targets = (0..5)
            .map(|t| WriteTarget { t, out_row: t })
            .collect::<Vec<_>>();
        let slices = [(0.0, 1.0)];
        let aggs = [Aggregation::Min, Aggregation::Max, Aggregation::Mean];
        let config = make_config(1, 3, 5, &slices, &aggs);

        let mut output = vec![0.0; 15]; // 5 * 3
        aggregate_channel(
            &data,
            1,
            &targets,
            output.as_mut_ptr(),
            &config,
            &row_major(3),
        );

        // t=2: window [2, 3, 4] → min=2, max=4, mean=3
        assert_eq!(output[6], 2.0); // min
        assert_eq!(output[7], 4.0); // max
        assert_eq!(output[8], 3.0); // mean
    }

    #[test]
    fn test_nan_handling() {
        let data = vec![f64::NAN, 2.0, 3.0, f64::NAN, 5.0];
        let targets = (0..5)
            .map(|t| WriteTarget { t, out_row: t })
            .collect::<Vec<_>>();
        let slices = [(0.0, 1.0)];
        let aggs = [Aggregation::Min, Aggregation::Max, Aggregation::Mean];
        let config = make_config(1, 3, 5, &slices, &aggs);

        let mut output = vec![0.0; 15];
        aggregate_channel(
            &data,
            1,
            &targets,
            output.as_mut_ptr(),
            &config,
            &row_major(3),
        );

        // t=1: window [NaN, 2, 3] → min=2, max=3, mean=2.5
        assert_eq!(output[3], 2.0);
        assert_eq!(output[4], 3.0);
        assert!((output[5] - 2.5).abs() < 1e-10);
    }

    #[test]
    fn test_slices() {
        let data: Vec<f64> = (0..11).map(|v| v as f64).collect();
        let targets = (0..11)
            .map(|t| WriteTarget { t, out_row: t })
            .collect::<Vec<_>>();
        let slices = [(0.0, 0.5), (0.5, 1.0)];
        let aggs = [Aggregation::Min, Aggregation::Max];
        let config = make_config(5, 11, 11, &slices, &aggs);

        let mut output = vec![0.0; 44]; // 11 * 4
        aggregate_channel(
            &data,
            1,
            &targets,
            output.as_mut_ptr(),
            &config,
            &row_major(4),
        );

        // t=5: full window [0..11]
        // First half: resolve_slice(0.0, 0.5, 11) → (0, 6) → abs [0, 6)
        // Second half: resolve_slice(0.5, 1.0, 11) → (5, 11) → abs [5, 11)
        let row = 5 * 4;
        let min_first = output[row]; // min, slice 0
        let min_second = output[row + 1]; // min, slice 1
        let max_first = output[row + 2]; // max, slice 0
        let max_second = output[row + 3]; // max, slice 1

        assert!(min_first < min_second);
        assert!(max_first < max_second);
    }

    #[test]
    fn test_quantile() {
        let data: Vec<f64> = (1..=7).map(|v| v as f64).collect();
        let targets = (0..7)
            .map(|t| WriteTarget { t, out_row: t })
            .collect::<Vec<_>>();
        let slices = [(0.0, 1.0)];
        let aggs = [
            Aggregation::Quantile(0.0),
            Aggregation::Quantile(0.5),
            Aggregation::Quantile(1.0),
        ];
        let config = make_config(2, 5, 7, &slices, &aggs);

        let mut output = vec![0.0; 21]; // 7 * 3
        aggregate_channel(
            &data,
            1,
            &targets,
            output.as_mut_ptr(),
            &config,
            &row_major(3),
        );

        // t=3: window [2, 3, 4, 5, 6] → q0=2, q0.5=4, q1=6
        assert_eq!(output[9], 2.0); // q=0.0
        assert_eq!(output[10], 4.0); // q=0.5
        assert_eq!(output[11], 6.0); // q=1.0
    }

    #[test]
    fn test_sparse_with_gaps() {
        let data: Vec<f64> = (0..100).map(|v| v as f64).collect();
        let targets = vec![
            WriteTarget { t: 10, out_row: 0 },
            WriteTarget { t: 50, out_row: 1 },
            WriteTarget { t: 90, out_row: 2 },
        ];
        let slices = [(0.0, 1.0)];
        let aggs = [Aggregation::Min, Aggregation::Max];
        let config = make_config(5, 11, 100, &slices, &aggs);

        let mut output = vec![0.0; 6]; // 3 * 2
        aggregate_channel(
            &data,
            1,
            &targets,
            output.as_mut_ptr(),
            &config,
            &row_major(2),
        );

        // t=10: window [5, 16) → min=5, max=15
        assert_eq!(output[0], 5.0);
        assert_eq!(output[1], 15.0);
        // t=50: window [45, 56) → min=45, max=55
        assert_eq!(output[2], 45.0);
        assert_eq!(output[3], 55.0);
        // t=90: window [85, 96) → min=85, max=95
        assert_eq!(output[4], 85.0);
        assert_eq!(output[5], 95.0);
    }

    #[test]
    fn test_incremental_slide_disjoint_slice_quantile() {
        // The targets are so far apart that the ranges of a slice do not overlap
        // (new_s >= old_e). A value that was never added must not be removed.
        let t_len = 100usize;
        let data: Vec<f64> = (0..t_len).map(|v| v as f64).collect();
        let targets = vec![
            WriteTarget { t: 2, out_row: 0 },
            WriteTarget { t: 7, out_row: 1 },
        ];
        let slices = [(0.0, 1.0 / 3.0), (1.0 / 3.0, 2.0 / 3.0), (2.0 / 3.0, 1.0)];
        let aggs = [Aggregation::Quantile(0.5)];
        let config = make_config(5, 11, t_len, &slices, &aggs);

        let mut output = vec![0.0; 2 * 3];
        aggregate_channel(
            &data,
            1,
            &targets,
            output.as_mut_ptr(),
            &config,
            &row_major(3),
        );

        // At t=7, w_len=11, w_start=2, data is 0..100. `resolve_slice` uses
        // floor/ceil so the three thirds resolve to rel ranges (0,4), (3,8),
        // (7,11), yielding absolute ranges:
        //   slice 0 abs [2, 6): median of [2,3,4,5] = 3.5
        //   slice 1 abs [5, 10): median of [5,6,7,8,9] = 7.0
        //   slice 2 abs [9, 13): median of [9,10,11,12] = 10.5
        let row = 3;
        assert!(
            (output[row] - 3.5).abs() < 1e-10,
            "slice 0 median: {}",
            output[row]
        );
        assert!(
            (output[row + 1] - 7.0).abs() < 1e-10,
            "slice 1 median: {}",
            output[row + 1]
        );
        assert!(
            (output[row + 2] - 10.5).abs() < 1e-10,
            "slice 2 median: {}",
            output[row + 2]
        );
    }

    #[test]
    fn test_incremental_slide_disjoint_slice_mean() {
        // As in the quantile test: a value between two ranges of a slice must not
        // be added.
        let t_len = 100usize;
        let data: Vec<f64> = (0..t_len).map(|v| v as f64).collect();
        let targets = vec![
            WriteTarget { t: 2, out_row: 0 },
            WriteTarget { t: 7, out_row: 1 },
        ];
        let slices = [(0.0, 1.0 / 3.0), (1.0 / 3.0, 2.0 / 3.0), (2.0 / 3.0, 1.0)];
        let aggs = [Aggregation::Mean];
        let config = make_config(5, 11, t_len, &slices, &aggs);

        let mut output = vec![0.0; 2 * 3];
        aggregate_channel(
            &data,
            1,
            &targets,
            output.as_mut_ptr(),
            &config,
            &row_major(3),
        );

        // At t=7, w_len=11, w_start=2:
        //   slice 0 abs [2, 6): mean of [2,3,4,5] = 3.5
        //   slice 1 abs [5, 10): mean of [5,6,7,8,9] = 7.0
        //   slice 2 abs [9, 13): mean of [9,10,11,12] = 10.5
        let row = 3;
        assert!(
            (output[row] - 3.5).abs() < 1e-10,
            "slice 0 mean: {}",
            output[row]
        );
        assert!(
            (output[row + 1] - 7.0).abs() < 1e-10,
            "slice 1 mean: {}",
            output[row + 1]
        );
        assert!(
            (output[row + 2] - 10.5).abs() < 1e-10,
            "slice 2 mean: {}",
            output[row + 2]
        );
    }

    #[test]
    fn test_passthrough_channel_precedes_aggregations() {
        let data = vec![5.0, 3.0, 7.0, 1.0, 4.0];
        let targets = (0..5)
            .map(|t| WriteTarget { t, out_row: t })
            .collect::<Vec<_>>();
        let slices = [(0.0, 1.0)];
        let aggs = [Aggregation::Min, Aggregation::Max];
        let config = make_passthrough_config(1, 3, 5, &slices, &aggs);

        let mut output = vec![0.0; 15];
        aggregate_channel(
            &data,
            1,
            &targets,
            output.as_mut_ptr(),
            &config,
            &row_major(3),
        );

        for (t, &value) in data.iter().enumerate() {
            assert_eq!(output[t * 3], value, "raw channel at t={t}");
        }
        // t=2: window [3, 7, 1] -> min=1, max=7
        assert_eq!(output[7], 1.0);
        assert_eq!(output[8], 7.0);
    }
}
