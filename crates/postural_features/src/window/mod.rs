//! Aggregates features over a sliding window.
//!
//! An input `(T, K, D)` gives an output `(T, K*C, D)`. C is the number of output
//! channels per input feature: `A*S` for A aggregations over S slices, and one more
//! for the value itself under pass-through.

pub(crate) mod deque;
pub mod resolve;
pub(crate) mod running_sum;
pub(crate) mod sorted_window;
pub(crate) mod streaming;
pub(crate) mod targets;
pub mod types;

pub use types::{Aggregation, MemoryLayout, WindowError};

use std::sync::Arc;

use ndarray::{Array3, ArrayView1, ArrayView2, ArrayView3, Axis, ShapeBuilder};
use rayon::prelude::*;

use crate::input::InputData;
use crate::kernel::Kernel;

use resolve::expand_sparse_indices;
use streaming::{OutputMapping, StreamConfig, aggregate_channel};
use targets::{WriteTarget, dense_targets, sparse_targets};

// ============================================================================
// Pointers that the parallel tasks share
// ============================================================================

/// A `*const T` that is `Send + Sync`.
///
/// # Safety
/// The data must stay valid and unchanged while tasks read it.
#[derive(Clone, Copy)]
struct SendPtr<T>(*const T);
unsafe impl<T> Send for SendPtr<T> {}
unsafe impl<T> Sync for SendPtr<T> {}

impl<T> SendPtr<T> {
    /// A closure that calls this captures the whole `SendPtr`. With the field it
    /// would capture the pointer alone, which is not `Send`.
    fn ptr(self) -> *const T {
        self.0
    }
}

/// A `*mut T` that is `Send + Sync`.
///
/// # Safety
/// Two tasks must never write to the same place.
#[derive(Clone, Copy)]
struct SendPtrMut<T>(*mut T);
unsafe impl<T> Send for SendPtrMut<T> {}
unsafe impl<T> Sync for SendPtrMut<T> {}

impl<T> SendPtrMut<T> {
    fn ptr(self) -> *mut T {
        self.0
    }
}

// ============================================================================
// Parallel channel dispatch
// ============================================================================

/// What the channels of one aggregation share.
struct ChannelDispatchConfig<'a> {
    k: usize,
    d: usize,
    channels_per_feature: usize,
    data_ptr: SendPtr<f64>,
    data_stride: usize,
    out_ptr: SendPtrMut<f64>,
    out_strides: [isize; 3],
    targets: &'a [WriteTarget],
    config: &'a StreamConfig<'a>,
}

/// Aggregate the K×D channels in parallel. Each one reads the row-major
/// `(T, K*D)` data with the stride `data_stride`.
///
/// # Safety
/// Both pointers of `dispatch` must be valid for the call, and no two channels
/// may write to the same output.
fn par_aggregate_channels(dispatch: &ChannelDispatchConfig) {
    let num_channels = dispatch.k * dispatch.d;
    debug_assert_eq!(dispatch.data_stride, num_channels);

    // The last value of a channel is at (t_len - 1) * stride + ch.
    let t_len = dispatch.config.t_len;
    let strided_len = if t_len == 0 {
        0
    } else {
        (t_len - 1) * dispatch.data_stride + 1
    };

    let d = dispatch.d;
    let k = dispatch.k;
    let data_ptr = dispatch.data_ptr;
    let data_stride = dispatch.data_stride;
    let out_ptr = dispatch.out_ptr;
    let channels_per_feature = dispatch.channels_per_feature;
    let out_strides = dispatch.out_strides;
    let targets = dispatch.targets;
    let config = dispatch.config;

    let process_channel = |feat: usize, dim: usize| {
        let ch = feat * d + dim;

        // SAFETY: ch < K*D, and data[ch] to data[(t_len-1)*stride + ch] lie inside the
        // T × K*D input. `aggregate_impl_into` makes the input C-contiguous.
        let channel_data =
            unsafe { std::slice::from_raw_parts(data_ptr.ptr().add(ch), strided_len) };

        let ok_base = feat * channels_per_feature;
        let out_map = OutputMapping {
            row_stride: out_strides[0],
            ok_stride: out_strides[1],
            ok_base,
            dim_offset: dim as isize * out_strides[2],
        };

        aggregate_channel(
            channel_data,
            data_stride,
            targets,
            out_ptr.ptr(),
            config,
            &out_map,
        );
    };

    if d == 1 || out_strides[2] != 1 {
        // The components of a feature are not neighbors in memory.
        (0..num_channels).into_par_iter().for_each(|ch| {
            process_channel(ch / d, ch % d);
        });
    } else {
        // The components of a feature are neighbors in memory. One task writes
        // them all, and no two tasks write to one cache line at every timestamp.
        (0..k).into_par_iter().for_each(|feat| {
            for dim in 0..d {
                process_channel(feat, dim);
            }
        });
    }
}

/// Refuse an index past the end of the time axis.
fn check_indices(indices: &[usize], t_len: usize) -> Result<(), WindowError> {
    match indices.iter().find(|&&index| index >= t_len) {
        Some(&index) => Err(WindowError::IndexOutOfBounds { index, t_len }),
        None => Ok(()),
    }
}

/// Refuse an output of another shape. [`dispatch_aggregation_into`] writes through
/// raw pointers, and every path to it passes here.
fn check_output_shape(
    output: &ndarray::ArrayViewMut3<'_, f64>,
    expected: [usize; 3],
) -> Result<(), WindowError> {
    if output.shape() == expected {
        return Ok(());
    }
    Err(WindowError::ShapeMismatch {
        expected: expected.to_vec(),
        actual: output.shape().to_vec(),
    })
}

/// Aggregate into an output of any memory order.
///
/// `data` must be C-contiguous.
fn dispatch_aggregation_into(
    data: &ArrayView3<'_, f64>,
    targets: &[WriteTarget],
    aggregator: &WindowAggregator,
    output: &mut ndarray::ArrayViewMut3<'_, f64>,
) {
    let k = data.shape()[1];
    let d = data.shape()[2];

    let config = StreamConfig {
        half_window: aggregator.half_window,
        window_size: aggregator.window_size,
        t_len: data.shape()[0],
        slices: &aggregator.slices,
        aggregations: &aggregator.aggregations,
        passthrough: aggregator.passthrough,
    };

    let out_strides: [isize; 3] = [
        output.strides()[0],
        output.strides()[1],
        output.strides()[2],
    ];

    let dispatch = ChannelDispatchConfig {
        k,
        d,
        channels_per_feature: aggregator.channels_per_feature,
        data_ptr: SendPtr(data.as_ptr()),
        data_stride: k * d,
        out_ptr: SendPtrMut(output.as_mut_ptr()),
        out_strides,
        targets,
        config: &config,
    };

    // SAFETY: each channel writes to its own output positions, and both arrays
    // outlive the call.
    par_aggregate_channels(&dispatch);
}

// ============================================================================
// Labels
// ============================================================================

/// The smallest number of decimals, at least two, at which different values have
/// different texts.
fn decimals_to_tell_apart<T: PartialEq>(values: &[T], text: impl Fn(&T, usize) -> String) -> usize {
    (2..)
        .find(|&decimals| {
            let texts: Vec<String> = values.iter().map(|value| text(value, decimals)).collect();
            (0..values.len())
                .all(|i| (0..i).all(|j| values[i] == values[j] || texts[i] != texts[j]))
        })
        .expect("different numbers differ in one of their decimals")
}

/// The bounds of a slice in a feature name, such as `0.00:0.33`.
fn slice_label(&(start, end): &(f64, f64), decimals: usize) -> String {
    format!("{start:.decimals$}:{end:.decimals$}")
}

// ============================================================================
// WindowAggregator
// ============================================================================

/// Aggregates features over a sliding window, see the [module](self) for the shapes.
#[derive(Clone)]
pub struct WindowAggregator {
    /// Number of timestamps, odd.
    window_size: usize,
    half_window: usize,
    /// The whole window is `[(0.0, 1.0)]`.
    slices: Vec<(f64, f64)>,
    channels_per_feature: usize,
    aggregations: Vec<Aggregation>,
    /// Whether the slices were given, which shows in the names.
    has_custom_slices: bool,
    /// Whether the value itself is the first output channel of a feature.
    passthrough: bool,
}

impl WindowAggregator {
    /// Create an aggregator without pass-through.
    ///
    /// `window_size` must be odd. Each slice `(start, end)` must satisfy
    /// `0.0 <= start < end <= 1.0`, and `None` is the whole window.
    ///
    /// # Errors
    /// A `WindowError` for any other argument, or for an empty list.
    pub fn new(
        window_size: usize,
        aggregations: Vec<Aggregation>,
        slices: Option<Vec<(f64, f64)>>,
    ) -> Result<Self, WindowError> {
        if window_size.is_multiple_of(2) {
            return Err(WindowError::EvenWindowSize { size: window_size });
        }

        if aggregations.is_empty() {
            return Err(WindowError::EmptyAggregations);
        }

        for agg in &aggregations {
            if let Aggregation::Quantile(q) = agg
                && !(*q >= 0.0 && *q <= 1.0)
            {
                return Err(WindowError::InvalidQuantile { q: *q });
            }
        }

        let has_custom_slices = slices.is_some();
        let slices = slices.unwrap_or_else(|| vec![(0.0, 1.0)]);
        if slices.is_empty() {
            return Err(WindowError::EmptySlices);
        }
        for &(start, end) in &slices {
            if !(start >= 0.0 && start < end && end <= 1.0) {
                return Err(WindowError::InvalidSliceBounds { start, end });
            }
        }

        let half_window = window_size / 2;
        let channels_per_feature = aggregations.len() * slices.len();

        Ok(Self {
            window_size,
            half_window,
            slices,
            channels_per_feature,
            aggregations,
            has_custom_slices,
            passthrough: false,
        })
    }

    /// Put the value at the timestamp itself before the aggregations of each feature.
    pub fn with_passthrough(mut self, passthrough: bool) -> Self {
        let num_agg_slices = self.aggregations.len() * self.slices.len();
        self.channels_per_feature = usize::from(passthrough) + num_agg_slices;
        self.passthrough = passthrough;
        self
    }

    /// Aggregate `(T, K, D)` to `(T_out, K*C, D)`, for the timestamps `at` or for all.
    pub fn aggregate(
        &self,
        data: &Array3<f64>,
        at: Option<&[usize]>,
        layout: MemoryLayout,
    ) -> Result<Array3<f64>, WindowError> {
        self.aggregate_impl(&data.view(), at, layout)
    }

    /// As [`aggregate`](Self::aggregate), into `output`.
    pub fn aggregate_into(
        &self,
        data: &Array3<f64>,
        at: Option<&[usize]>,
        output: &mut ndarray::ArrayViewMut3<'_, f64>,
    ) -> Result<(), WindowError> {
        self.aggregate_impl_into(&data.view(), at, output)
    }

    /// Aggregate `(T, K)` to `(T_out, K*C)`.
    pub fn aggregate_2d(
        &self,
        data: &ArrayView2<'_, f64>,
        at: Option<&[usize]>,
        layout: MemoryLayout,
    ) -> Result<ndarray::Array2<f64>, WindowError> {
        let view3 = data.insert_axis(Axis(2));
        let result = self.aggregate_impl(&view3, at, layout)?;
        Ok(result.remove_axis(Axis(2)))
    }

    /// As [`aggregate_2d`](Self::aggregate_2d), into `output`.
    pub fn aggregate_2d_into(
        &self,
        data: &ArrayView2<'_, f64>,
        at: Option<&[usize]>,
        output: &mut ndarray::ArrayViewMut2<'_, f64>,
    ) -> Result<(), WindowError> {
        let view3 = data.insert_axis(Axis(2));
        let mut out3 = output.view_mut().insert_axis(Axis(2));
        self.aggregate_impl_into(&view3, at, &mut out3)
    }

    /// Aggregate `(T,)` to `(T_out, C)`.
    pub fn aggregate_1d(
        &self,
        data: &ArrayView1<'_, f64>,
        at: Option<&[usize]>,
        layout: MemoryLayout,
    ) -> Result<ndarray::Array2<f64>, WindowError> {
        let view3 = data.insert_axis(Axis(1)).insert_axis(Axis(2));
        let result = self.aggregate_impl(&view3, at, layout)?;
        Ok(result.remove_axis(Axis(2)))
    }

    /// As [`aggregate_1d`](Self::aggregate_1d), into `output`.
    pub fn aggregate_1d_into(
        &self,
        data: &ArrayView1<'_, f64>,
        at: Option<&[usize]>,
        output: &mut ndarray::ArrayViewMut2<'_, f64>,
    ) -> Result<(), WindowError> {
        let view3 = data.insert_axis(Axis(1)).insert_axis(Axis(2));
        let mut out3 = output.view_mut().insert_axis(Axis(2));
        self.aggregate_impl_into(&view3, at, &mut out3)
    }

    pub(crate) fn aggregate_impl(
        &self,
        data: &ArrayView3<'_, f64>,
        at: Option<&[usize]>,
        layout: MemoryLayout,
    ) -> Result<Array3<f64>, WindowError> {
        let t_len = data.shape()[0];
        let k = data.shape()[1];
        let d = data.shape()[2];
        let out_k = k * self.channels_per_feature;
        let out_t = at.map_or(t_len, |idx| idx.len());

        let mut output = match layout {
            MemoryLayout::C => Array3::<f64>::zeros((out_t, out_k, d)),
            MemoryLayout::Fortran => Array3::<f64>::zeros((out_t, out_k, d).f()),
        };

        self.aggregate_impl_into(data, at, &mut output.view_mut())?;
        Ok(output)
    }

    pub(crate) fn aggregate_impl_into(
        &self,
        data: &ArrayView3<'_, f64>,
        at: Option<&[usize]>,
        output: &mut ndarray::ArrayViewMut3<'_, f64>,
    ) -> Result<(), WindowError> {
        // Copies an input that is not C-contiguous.
        let data = data.as_standard_layout();
        let data = data.view();

        let t_len = data.shape()[0];
        let k = data.shape()[1];
        let d = data.shape()[2];
        let out_k = k * self.channels_per_feature;
        let out_t = at.map_or(t_len, |idx| idx.len());

        check_output_shape(output, [out_t, out_k, d])?;

        match at {
            None => {
                let targets = dense_targets(t_len);
                dispatch_aggregation_into(&data, &targets, self, output);
            }
            Some(indices) => {
                if indices.is_empty() {
                    return Ok(());
                }

                check_indices(indices, t_len)?;

                let targets = sparse_targets(indices);
                dispatch_aggregation_into(&data, &targets, self, output);
            }
        }

        Ok(())
    }

    /// Number of output features for a number of input features.
    pub fn num_output_features(&self, num_input_features: usize) -> usize {
        num_input_features * self.channels_per_feature
    }

    /// Number of timestamps of the window.
    pub fn window_size(&self) -> usize {
        self.window_size
    }

    /// The aggregations, in the order they were given.
    pub fn aggregations(&self) -> &[Aggregation] {
        &self.aggregations
    }

    /// The names of the aggregations. Quantiles have two decimals, or as many as
    /// tell all of them apart.
    pub fn aggregation_names(&self) -> Vec<String> {
        let quantiles: Vec<f64> = self
            .aggregations
            .iter()
            .filter_map(|aggregation| match aggregation {
                Aggregation::Quantile(q) => Some(*q),
                _ => None,
            })
            .collect();
        let decimals = decimals_to_tell_apart(&quantiles, |q, decimals| format!("{q:.decimals$}"));
        self.aggregations
            .iter()
            .map(|aggregation| aggregation.display_name(decimals))
            .collect()
    }

    /// The slices, in the order they were given.
    pub fn slices(&self) -> &[(f64, f64)] {
        &self.slices
    }

    /// Whether the value itself is the first output channel of a feature.
    pub fn passthrough(&self) -> bool {
        self.passthrough
    }

    /// The names of the output features, in their order: for each input feature the
    /// value itself under pass-through, then each aggregation over each slice.
    pub fn compose_names(&self, inner_names: &[String]) -> Vec<String> {
        let windows: Vec<String> = if self.has_custom_slices {
            let decimals = decimals_to_tell_apart(&self.slices, slice_label);
            self.slices
                .iter()
                .map(|slice| {
                    format!(
                        "[window={}, {}]",
                        self.window_size,
                        slice_label(slice, decimals)
                    )
                })
                .collect()
        } else {
            vec![format!("[window={}]", self.window_size)]
        };
        let aggregation_names = self.aggregation_names();

        let mut result = Vec::with_capacity(inner_names.len() * self.channels_per_feature);
        for name in inner_names {
            if self.passthrough {
                result.push(name.clone());
            }
            for aggregation in &aggregation_names {
                for window in &windows {
                    result.push(format!("{aggregation}{window}({name})"));
                }
            }
        }
        result
    }
}

impl std::fmt::Debug for WindowAggregator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WindowAggregator")
            .field("window_size", &self.window_size)
            .field("slices", &self.slices)
            .field("channels_per_feature", &self.channels_per_feature)
            .field("passthrough", &self.passthrough)
            .finish()
    }
}

// ============================================================================
// WindowedKernel
// ============================================================================

/// A [`Kernel`] whose features a [`WindowAggregator`] aggregates.
pub struct WindowedKernel {
    aggregator: Arc<WindowAggregator>,
    kernel: Arc<Kernel>,
}

impl WindowedKernel {
    pub fn new(kernel: Arc<Kernel>, aggregator: Arc<WindowAggregator>) -> Self {
        Self { kernel, aggregator }
    }

    /// The aggregator.
    pub fn aggregator(&self) -> &Arc<WindowAggregator> {
        &self.aggregator
    }

    /// The kernel.
    pub fn kernel(&self) -> &Arc<Kernel> {
        &self.kernel
    }

    /// The names of the output features, see [`WindowAggregator::compose_names`].
    pub fn names(
        &self,
        depth: Option<usize>,
        max_args: usize,
        max_reduce_args: usize,
    ) -> Result<Vec<String>, String> {
        let inner = self.kernel.names(depth, max_args, max_reduce_args)?;
        Ok(self.aggregator.compose_names(&inner))
    }

    /// Shape of the output for `t_len` timestamps.
    pub fn output_shape(&self, t_len: usize) -> (usize, usize, usize) {
        (t_len, self.num_features(), self.kernel.dimensionality())
    }

    /// Names of the temporal sources the kernel reads.
    pub fn required_sources(&self) -> &[String] {
        self.kernel.required_sources()
    }

    /// Names of the static sources the kernel reads.
    pub fn required_static_sources(&self) -> &[String] {
        self.kernel.required_static_sources()
    }

    /// Number of output features, K * C.
    pub fn num_features(&self) -> usize {
        self.aggregator
            .num_output_features(self.kernel.num_features())
    }

    /// 1 for scalar features, 2 for vectors.
    pub fn dimensionality(&self) -> usize {
        self.kernel.dimensionality()
    }

    /// Compute and aggregate the features, for the timestamps `at` or for all.
    ///
    /// With `at` the kernel computes only the timestamps that the windows read.
    pub fn compute(
        &self,
        inputs: &InputData,
        at: Option<&[usize]>,
        layout: MemoryLayout,
    ) -> Result<Array3<f64>, WindowError> {
        let out_t = at.map_or(inputs.t_len(), |idx| idx.len());
        let out_k = self.num_features();
        let d = self.kernel.dimensionality();

        let mut output = match layout {
            MemoryLayout::C => Array3::<f64>::zeros((out_t, out_k, d)),
            MemoryLayout::Fortran => Array3::<f64>::zeros((out_t, out_k, d).f()),
        };

        self.compute_into(inputs, at, &mut output.view_mut())?;
        Ok(output)
    }

    /// As [`compute`](Self::compute), into `output`.
    pub fn compute_into(
        &self,
        inputs: &InputData,
        at: Option<&[usize]>,
        output: &mut ndarray::ArrayViewMut3<'_, f64>,
    ) -> Result<(), WindowError> {
        match at {
            None => {
                let first_pass = self.kernel.compute(inputs, None)?;
                self.aggregator
                    .aggregate_impl_into(&first_pass.view(), None, output)
            }
            Some(indices) => {
                let t_len = inputs.t_len();
                self.kernel.check_sources(inputs)?;
                check_indices(indices, t_len)?;
                check_output_shape(
                    output,
                    [indices.len(), self.num_features(), self.dimensionality()],
                )?;
                if indices.is_empty() {
                    return Ok(());
                }

                let expanded = expand_sparse_indices(indices, t_len, self.aggregator.half_window);

                let first_pass = self.kernel.compute(inputs, Some(&expanded))?;

                // Each requested timestamp by its position in the expanded ones.
                let targets: Vec<WriteTarget> = {
                    let mut tgts: Vec<WriteTarget> = indices
                        .iter()
                        .enumerate()
                        .map(|(out_row, &orig_t)| WriteTarget {
                            t: expanded
                                .binary_search(&orig_t)
                                .expect("the window of an index contains the index"),
                            out_row,
                        })
                        .collect();
                    tgts.sort_by_key(|wt| wt.t);
                    tgts
                };

                dispatch_aggregation_into(&first_pass.view(), &targets, &self.aggregator, output);

                Ok(())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `WindowedKernel` is `Send + Sync`: threads share it in an `Arc`.
    const _: () = {
        const fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<WindowedKernel>();
    };

    /// `(t_len, k, d)` input whose every element is distinct.
    fn ramp(t_len: usize, k: usize, d: usize) -> Array3<f64> {
        Array3::from_shape_fn((t_len, k, d), |(t, feat, dim)| {
            (t * k * d + feat * d + dim) as f64
        })
    }

    /// Channels per input feature without pass-through: 3 aggregations over
    /// 2 slices.
    const AGGREGATION_CHANNELS: usize = 6;
    /// Channels per input feature with pass-through: the raw channel first.
    const PASSTHROUGH_CHANNELS: usize = AGGREGATION_CHANNELS + 1;

    /// Three aggregations over two half-window slices.
    fn sliced_aggregator(passthrough: bool) -> WindowAggregator {
        WindowAggregator::new(
            5,
            vec![Aggregation::Min, Aggregation::Max, Aggregation::Mean],
            Some(vec![(0.0, 0.5), (0.5, 1.0)]),
        )
        .expect("valid aggregator configuration")
        .with_passthrough(passthrough)
    }

    #[test]
    fn test_default_output_is_the_cross_product() {
        let aggregator = WindowAggregator::new(
            3,
            vec![Aggregation::Min, Aggregation::Max, Aggregation::Mean],
            None,
        )
        .expect("valid aggregator configuration");
        assert!(!aggregator.passthrough());
        assert_eq!(aggregator.num_output_features(4), 12);

        let data = Array3::from_shape_fn((5, 1, 1), |(t, _, _)| (t + 1) as f64);
        let result = aggregator
            .aggregate(&data, None, MemoryLayout::C)
            .expect("aggregation succeeds");

        assert_eq!(result.shape(), &[5, 3, 1]);
        // t=2: window [1, 2, 3] over values [2, 3, 4].
        assert_eq!(result[[2, 0, 0]], 2.0);
        assert_eq!(result[[2, 1, 0]], 4.0);
        assert_eq!(result[[2, 2, 0]], 3.0);
    }

    #[test]
    fn test_passthrough_output_feature_count() {
        let aggregator = sliced_aggregator(true);
        assert!(aggregator.passthrough());
        // 3 aggregations * 2 slices, plus the raw channel.
        assert_eq!(aggregator.num_output_features(1), PASSTHROUGH_CHANNELS);
        assert_eq!(aggregator.num_output_features(4), 4 * PASSTHROUGH_CHANNELS);

        let data = ramp(11, 4, 2);
        let result = aggregator
            .aggregate(&data, None, MemoryLayout::C)
            .expect("aggregation succeeds");
        assert_eq!(result.shape(), &[11, 28, 2]);
    }

    #[test]
    fn test_passthrough_raw_channel_is_the_input_value() {
        let aggregator = sliced_aggregator(true);
        let data = ramp(11, 3, 2);

        for layout in [MemoryLayout::C, MemoryLayout::Fortran] {
            let result = aggregator
                .aggregate(&data, None, layout)
                .expect("aggregation succeeds");
            // The windows at 0, 1, 9 and 10 are cut at the ends.
            for t in 0..11 {
                for feat in 0..3 {
                    for dim in 0..2 {
                        assert_eq!(
                            result[[t, feat * PASSTHROUGH_CHANNELS, dim]],
                            data[[t, feat, dim]],
                            "raw channel at t={t}, feature={feat}, dim={dim}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_passthrough_raw_channel_at_sparse_targets() {
        let aggregator = sliced_aggregator(true);
        let data = ramp(40, 2, 1);
        let at = [0usize, 7, 8, 25, 39];

        let result = aggregator
            .aggregate(&data, Some(&at), MemoryLayout::C)
            .expect("aggregation succeeds");

        assert_eq!(result.shape(), &[5, 14, 1]);
        for (out_row, &t) in at.iter().enumerate() {
            for feat in 0..2 {
                assert_eq!(
                    result[[out_row, feat * PASSTHROUGH_CHANNELS, 0]],
                    data[[t, feat, 0]],
                    "raw channel at t={t}, feature={feat}"
                );
            }
        }
    }

    #[test]
    fn test_passthrough_leaves_the_aggregation_channels_untouched() {
        let plain = sliced_aggregator(false);
        let with_raw = sliced_aggregator(true);
        let data = ramp(11, 3, 2);

        let plain_result = plain
            .aggregate(&data, None, MemoryLayout::C)
            .expect("aggregation succeeds");
        let raw_result = with_raw
            .aggregate(&data, None, MemoryLayout::C)
            .expect("aggregation succeeds");

        for t in 0..11 {
            for feat in 0..3 {
                for channel in 0..AGGREGATION_CHANNELS {
                    for dim in 0..2 {
                        assert_eq!(
                            raw_result[[t, feat * PASSTHROUGH_CHANNELS + 1 + channel, dim]],
                            plain_result[[t, feat * AGGREGATION_CHANNELS + channel, dim]],
                            "aggregation channel {channel} of feature {feat} at t={t}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_compose_names_passthrough_keeps_the_inner_name_first() {
        let plain = sliced_aggregator(false);
        let with_raw = sliced_aggregator(true);
        let inner = vec!["speed".to_string(), "distance".to_string()];

        let plain_names = plain.compose_names(&inner);
        let raw_names = with_raw.compose_names(&inner);

        assert_eq!(plain_names.len(), plain.num_output_features(inner.len()));
        assert_eq!(raw_names.len(), with_raw.num_output_features(inner.len()));

        for (feat, name) in inner.iter().enumerate() {
            assert_eq!(&raw_names[feat * PASSTHROUGH_CHANNELS], name);
            assert_eq!(
                &raw_names[feat * PASSTHROUGH_CHANNELS + 1..(feat + 1) * PASSTHROUGH_CHANNELS],
                &plain_names[feat * AGGREGATION_CHANNELS..(feat + 1) * AGGREGATION_CHANNELS]
            );
        }
    }
}
