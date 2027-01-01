//! `finalize_shift` fills the rows of the finalized expression.
//!
//! Each `finalize_shift` closes the shifted reads beneath it that no inner
//! `finalize_shift` already closed. Those reads use a set of time offsets
//! relative to the output row; with `lo` the smallest of them and zero, and
//! `hi` the largest of them and zero, row `t` is valid when `t + lo >= 0` and
//! `t + hi < T`, and is a boundary row otherwise. A constant fill replaces
//! every component of a boundary row with that constant, and never enters a
//! computation; `Edge` copies the nearest valid row, which is row `t` clamped
//! into `[-lo, T - 1 - hi]`.

use std::collections::BTreeSet;

use ndarray::{Array2, Array3};
use postural_features::builder::{ExprBuilder, cached_scalar, concatenate};
use postural_features::common::{gradient_diff, speed};
use postural_features::input::InputData;
use postural_features::kernel::Kernel;
use postural_features::physical::Instruction;
use postural_features::primitives::{BroadcastMode, FillMode, GradientMode};
use postural_features::types::{HasShift, Point, Scalar};

const EPSILON: f64 = 1e-10;

/// A scalar source rising by one per timestamp.
fn rising_scalar(timestamps: usize) -> Array2<f64> {
    Array2::from_shape_fn((timestamps, 1), |(t, _)| t as f64 + 1.0)
}

/// A point source moving one unit per timestamp along x.
fn rising_point(timestamps: usize) -> Array3<f64> {
    Array3::from_shape_fn((timestamps, 1, 2), |(t, _, axis)| {
        if axis == 0 { 10.0 + t as f64 } else { 0.0 }
    })
}

/// The one feature of `kernel` over every row, computed against `inputs`.
fn column(kernel: &Kernel, inputs: &InputData) -> Vec<f64> {
    feature(kernel, inputs, 0)
}

/// Feature `k` of `kernel` over every row, computed against `inputs`.
fn feature(kernel: &Kernel, inputs: &InputData, k: usize) -> Vec<f64> {
    let out = kernel.compute(inputs, None).expect("compute");
    (0..out.shape()[0]).map(|t| out[[t, k, 0]]).collect()
}

fn scalar_inputs(data: &Array2<f64>) -> InputData<'_> {
    InputData::new()
        .add_scalar("r", data.view())
        .expect("add scalar source")
}

fn point_inputs(data: &Array3<f64>) -> InputData<'_> {
    InputData::new().add("p", data.view()).expect("add source")
}

fn assert_column(got: &[f64], want: &[f64], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: width");
    for (t, (got, want)) in got.iter().zip(want).enumerate() {
        assert!(
            (got - want).abs() < EPSILON || (got.is_nan() && want.is_nan()),
            "{what}: row {t} is {got}, expected {want}"
        );
    }
}

/// One lag, so row 0 is the only boundary row.
#[test]
fn a_single_lag_fills_only_its_first_row() {
    let data = rising_scalar(5);
    let kernel = ExprBuilder::<Scalar>::new("r", 1)
        .shift(&[-1], BroadcastMode::Cross)
        .expect("shift")
        .finalize_shift(FillMode::Constant(0.0))
        .compile()
        .expect("compile");

    assert_column(
        &column(&kernel, &scalar_inputs(&data)),
        &[0.0, 1.0, 2.0, 3.0, 4.0],
        "one lag under a constant fill",
    );
}

/// A centered window reads one row either side, so both ends are boundary rows
/// and neither may be computed from the constant.
#[test]
fn a_centered_window_fills_both_ends_with_the_constant() {
    let data = rising_scalar(5);
    let kernel = gradient_diff(
        &ExprBuilder::<Scalar>::new("r", 1),
        &[-3],
        FillMode::Constant(0.0),
        BroadcastMode::Cross,
        GradientMode::Derivative,
        1,
    )
    .expect("gradient")
    .compile()
    .expect("compile");

    assert_column(
        &column(&kernel, &scalar_inputs(&data)),
        &[0.0, 1.0, 1.0, 1.0, 0.0],
        "a centered window under a constant fill",
    );
}

/// `Edge` copies the nearest row whose window fits. Both ends then read a
/// full window, at the interior slope.
#[test]
fn a_centered_window_copies_the_nearest_valid_row() {
    let data = rising_scalar(5);
    let kernel = gradient_diff(
        &ExprBuilder::<Scalar>::new("r", 1),
        &[-3],
        FillMode::Edge,
        BroadcastMode::Cross,
        GradientMode::Derivative,
        1,
    )
    .expect("gradient")
    .compile()
    .expect("compile");

    assert_column(
        &column(&kernel, &scalar_inputs(&data)),
        &[1.0, 1.0, 1.0, 1.0, 1.0],
        "a centered window under an edge fill",
    );
}

/// A constant fill on a point expression never enters the geometry. A speed
/// at the boundary is the constant itself.
#[test]
fn a_speed_boundary_row_is_the_constant_and_not_a_distance_to_it() {
    let data = rising_point(5);
    let kernel = speed(
        &ExprBuilder::<Point>::new("p", 1),
        &[3],
        FillMode::Constant(0.0),
        BroadcastMode::Cross,
    )
    .expect("speed")
    .compile()
    .expect("compile");

    assert_column(
        &column(&kernel, &point_inputs(&data)),
        &[0.0, 1.0, 1.0, 1.0, 0.0],
        "speed under a constant fill",
    );
}

/// An edge-filled speed copies the nearest row whose window fits, so every row
/// reads two real timestamps.
#[test]
fn a_speed_boundary_row_copies_a_row_that_read_two_timestamps() {
    let data = rising_point(5);
    let kernel = speed(
        &ExprBuilder::<Point>::new("p", 1),
        &[3],
        FillMode::Edge,
        BroadcastMode::Cross,
    )
    .expect("speed")
    .compile()
    .expect("compile");

    assert_column(
        &column(&kernel, &point_inputs(&data)),
        &[1.0, 1.0, 1.0, 1.0, 1.0],
        "speed under an edge fill",
    );
}

/// Stacked shifts read the sums of their offsets, and the reach is those sums.
///
/// Reading three ahead and then one back is a read two ahead. The last two
/// rows are the boundary ones, and row 0 is computable.
#[test]
fn stacked_shifts_reach_their_composed_offsets() {
    let data = rising_scalar(5);
    let kernel = ExprBuilder::<Scalar>::new("r", 1)
        .shift(&[3], BroadcastMode::Cross)
        .expect("shift ahead")
        .shift(&[-1], BroadcastMode::Cross)
        .expect("shift back")
        .finalize_shift(FillMode::Constant(0.0))
        .compile()
        .expect("compile");

    assert_column(
        &column(&kernel, &scalar_inputs(&data)),
        &[3.0, 4.0, 5.0, 0.0, 0.0],
        "a stacked shift under a constant fill",
    );
}

/// A shifted expression that nothing finalizes follows the same row rule with
/// `NaN`. A boundary row is NaN in every component, and a reduction excluding
/// NaN skips it.
#[test]
fn an_unfinalized_shift_leaves_nan_in_its_boundary_rows() {
    let data = rising_scalar(5);
    let kernel = ExprBuilder::<Scalar>::new("r", 1)
        .shift(&[-1], BroadcastMode::Cross)
        .expect("shift")
        .compile()
        .expect("compile");

    let got = column(&kernel, &scalar_inputs(&data));
    assert!(got[0].is_nan(), "row 0 is a boundary row, got {}", got[0]);
    assert_column(&got[1..], &[1.0, 2.0, 3.0, 4.0], "the interior rows");
}

/// An inner `finalize_shift` resolves the boundary rows beneath it, and an
/// outer one masks each feature by the offsets that feature reads.
///
/// The inner point series is one lag of `p` under `Edge`, so its row 0 copies
/// row 1 and reads `p[0]`. The displacement against `p` is zero at row 0 and
/// the step at every other row, which `step` below spells out. The outer
/// window lays five offsets over that series, and the sum adds the five
/// features, each resolved where the offset it reads leaves the time axis.
#[test]
fn an_inner_fill_resolves_rows_the_outer_window_then_reads() {
    let steps = [0.0, 1.0, 3.0, 6.0, 10.0, 15.0, 21.0, 28.0];
    let mut data = Array3::<f64>::zeros((8, 1, 2));
    for (t, x) in steps.iter().enumerate() {
        data[[t, 0, 0]] = *x;
    }
    let inputs = InputData::new().add("p", data.view()).expect("add source");

    let p = ExprBuilder::<Point>::new("p", 1);
    let lagged = p
        .shift(&[-1], BroadcastMode::Cross)
        .expect("shift")
        .finalize_shift(FillMode::Edge);
    let step = lagged.to(&p, false).expect("to").magnitude();

    let kernel = step
        .shift(&[-2, -1, 0, 1, 2], BroadcastMode::Cross)
        .expect("outer shift")
        .finalize_shift(FillMode::Constant(0.0))
        .reduce_sum()
        .compile()
        .expect("compile");

    // step = [0, 1, 2, 3, 4, 5, 6, 7]: row 0 is the inner edge copy against
    // itself, and row t is p[t] - p[t - 1] elsewhere. Feature `o` reads
    // step[t + o] and takes the fill where `t + o` leaves the axis, so row 0
    // adds step[1] + step[2] from the two features reading ahead and the fill
    // from the three reading back.
    let want = [3.0, 6.0, 10.0, 15.0, 20.0, 25.0, 22.0, 18.0];

    assert_column(
        &column(&kernel, &inputs),
        &want,
        "an inner fill under a window",
    );
}

/// A time axis shorter than the reach leaves no valid row to copy, so `Edge`
/// is `NaN` everywhere and a constant is the constant everywhere.
#[test]
fn a_time_axis_shorter_than_the_reach_has_no_valid_row() {
    let mut data = Array3::<f64>::zeros((2, 1, 2));
    data[[0, 0, 0]] = 1.0;
    data[[1, 0, 0]] = 2.0;
    let inputs = InputData::new().add("p", data.view()).expect("add source");
    let p = ExprBuilder::<Point>::new("p", 1);

    let edge = speed(&p, &[5], FillMode::Edge, BroadcastMode::Cross)
        .expect("speed")
        .compile()
        .expect("compile");
    for (t, value) in column(&edge, &inputs).iter().enumerate() {
        assert!(
            value.is_nan(),
            "row {t} has no valid row to copy, got {value}"
        );
    }

    // The fill is the speed itself, not the length of a filled velocity.
    let constant = speed(&p, &[5], FillMode::Constant(9.0), BroadcastMode::Cross)
        .expect("speed")
        .compile()
        .expect("compile");
    assert_column(
        &column(&constant, &inputs),
        &[9.0, 9.0],
        "every row is a boundary row",
    );
}

/// Sparse compute and a pre-allocated output give the rows a full compute
/// gives, boundary rows included.
#[test]
fn sparse_and_preallocated_computes_agree_with_a_full_one() {
    let data = rising_point(5);
    let inputs = point_inputs(&data);
    let kernel = speed(
        &ExprBuilder::<Point>::new("p", 1),
        &[3],
        FillMode::Constant(0.0),
        BroadcastMode::Cross,
    )
    .expect("speed")
    .compile()
    .expect("compile");

    let full = kernel.compute(&inputs, None).expect("compute");

    let rows = [0usize, 2, 4];
    let sparse = kernel
        .compute(&inputs, Some(&rows))
        .expect("sparse compute");
    for (position, row) in rows.iter().enumerate() {
        assert!(
            (sparse[[position, 0, 0]] - full[[*row, 0, 0]]).abs() < EPSILON,
            "sparse row {row} is {}, expected {}",
            sparse[[position, 0, 0]],
            full[[*row, 0, 0]],
        );
    }

    let mut buffer = Array3::<f64>::zeros((5, 1, 1));
    kernel
        .compute_into(&inputs, None, &mut buffer.view_mut())
        .expect("compute_into");
    for t in 0..5 {
        assert!(
            (buffer[[t, 0, 0]] - full[[t, 0, 0]]).abs() < EPSILON,
            "pre-allocated row {t} is {}, expected {}",
            buffer[[t, 0, 0]],
            full[[t, 0, 0]],
        );
    }
}

/// A non-finite constant fill is a value like any other, on a multi-offset
/// shift under a reduction as anywhere else.
#[test]
fn a_non_finite_constant_fill_compiles_under_a_reduction() {
    let data = rising_scalar(5);
    let kernel = ExprBuilder::<Scalar>::new("r", 1)
        .shift(&[-3, 1], BroadcastMode::Cross)
        .expect("shift")
        .finalize_shift(FillMode::Constant(f64::NAN))
        .reduce_mean()
        .compile()
        .expect("a non-finite fill must compile");

    // The reach is [-3, 1], so only row 3 is valid: it averages r[0] and r[4].
    let got = column(&kernel, &scalar_inputs(&data));
    assert!((got[3] - 3.0).abs() < EPSILON, "row 3 is {}", got[3]);
    for t in [0usize, 1, 2, 4] {
        assert!(got[t].is_nan(), "row {t} is a boundary row, got {}", got[t]);
    }
}

/// One window per feature, so one reach per feature: a feature whose window
/// fits at a timestamp is computed there, whatever the other windows need.
#[test]
fn each_window_of_a_multi_window_gradient_masks_by_its_own_reach() {
    let data = rising_scalar(13);
    let inputs = scalar_inputs(&data);
    let gradient = |windows: &[i32]| {
        gradient_diff(
            &ExprBuilder::<Scalar>::new("r", 1),
            windows,
            FillMode::Constant(0.0),
            BroadcastMode::Cross,
            GradientMode::Derivative,
            1,
        )
        .expect("gradient")
        .compile()
        .expect("compile")
    };

    let both = gradient(&[-3, -5]);
    assert_eq!(both.num_features(), 2);

    let mut narrow = vec![1.0; 13];
    narrow[0] = 0.0;
    narrow[12] = 0.0;
    let mut wide = vec![1.0; 13];
    wide[0] = 0.0;
    wide[1] = 0.0;
    wide[11] = 0.0;
    wide[12] = 0.0;

    assert_column(&feature(&both, &inputs, 0), &narrow, "the window-3 feature");
    assert_column(&feature(&both, &inputs, 1), &wide, "the window-5 feature");

    // The two windows together are the two single-window calls stacked.
    assert_column(
        &column(&gradient(&[-3]), &inputs),
        &narrow,
        "window 3 alone",
    );
    assert_column(&column(&gradient(&[-5]), &inputs), &wide, "window 5 alone");
}

/// The same rule on a windowed function over points.
#[test]
fn each_window_of_a_multi_window_speed_masks_by_its_own_reach() {
    let data = rising_point(13);
    let inputs = point_inputs(&data);
    let kernel = speed(
        &ExprBuilder::<Point>::new("p", 1),
        &[3, 13],
        FillMode::Constant(0.0),
        BroadcastMode::Cross,
    )
    .expect("speed")
    .compile()
    .expect("compile");
    assert_eq!(kernel.num_features(), 2);

    let mut narrow = vec![1.0; 13];
    narrow[0] = 0.0;
    narrow[12] = 0.0;
    let mut wide = vec![0.0; 13];
    wide[6] = 1.0;

    assert_column(&feature(&kernel, &inputs, 0), &narrow, "the window-3 speed");
    assert_column(&feature(&kernel, &inputs, 1), &wide, "the window-13 speed");
}

/// A cross shift lays one offset over each feature, and each feature's
/// boundary rows follow the offset it reads.
#[test]
fn a_cross_shift_masks_each_feature_by_the_offset_it_reads() {
    let data = rising_scalar(8);
    let inputs = scalar_inputs(&data);
    let kernel = ExprBuilder::<Scalar>::new("r", 1)
        .shift(&[-1, -5], BroadcastMode::Cross)
        .expect("shift")
        .finalize_shift(FillMode::Constant(0.0))
        .compile()
        .expect("compile");
    assert_eq!(kernel.num_features(), 2);

    assert_column(
        &feature(&kernel, &inputs, 0),
        &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
        "the one-lag feature",
    );
    assert_column(
        &feature(&kernel, &inputs, 1),
        &[0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0],
        "the five-lag feature",
    );
}

/// A reduction folds the feature axis. The row it produces is computable
/// where every feature it reads is, so the reduced feature's reach is the
/// union of theirs.
#[test]
fn a_reduction_over_several_offsets_takes_the_union_of_their_reaches() {
    let data = rising_scalar(8);
    let kernel = ExprBuilder::<Scalar>::new("r", 1)
        .shift(&[-1, -5], BroadcastMode::Cross)
        .expect("shift")
        .reduce_sum()
        .compile()
        .expect("compile");

    let got = column(&kernel, &scalar_inputs(&data));
    for (t, value) in got.iter().enumerate().take(5) {
        assert!(value.is_nan(), "row {t} reads past the start, got {value}");
    }
    // r[t - 1] + r[t - 5], both real from row 5 on.
    assert_column(&got[5..], &[6.0, 8.0, 10.0], "the rows both offsets reach");
}

/// A concatenation lays its legs end to end, and a feature is fed by the leg
/// it comes from. The unshifted leg has no boundary rows, however far the
/// other leg reads.
#[test]
fn a_concatenated_feature_reaches_only_what_its_own_leg_reads() {
    let data = rising_scalar(5);
    let r = ExprBuilder::<Scalar>::new("r", 1);
    let kernel = r
        .shift(&[-2], BroadcastMode::Cross)
        .expect("lagged leg")
        .concatenate(&r.shift(&[0], BroadcastMode::Cross).expect("present leg"))
        .finalize_shift(FillMode::Constant(0.0))
        .compile()
        .expect("compile");
    assert_eq!(kernel.num_features(), 2);

    let inputs = scalar_inputs(&data);
    assert_column(
        &feature(&kernel, &inputs, 0),
        &[0.0, 0.0, 1.0, 2.0, 3.0],
        "the lagged leg",
    );
    assert_column(
        &feature(&kernel, &inputs, 1),
        &[1.0, 2.0, 3.0, 4.0, 5.0],
        "the present leg",
    );
}

/// The caches that the main program of `kernel` reads.
fn caches_read(kernel: &Kernel) -> BTreeSet<u32> {
    let reads = kernel.bytecode().instructions().iter();
    reads
        .filter_map(|instruction| match instruction {
            Instruction::LoadCacheValue { cache_idx, .. } => Some(*cache_idx),
            _ => None,
        })
        .collect()
}

/// Two features of a shared expression are filled one by one. The compiler makes a
/// cache of the expression, which has a row for both offsets.
#[test]
fn a_cached_feature_fills_the_rows_of_its_own_offset() {
    let data = rising_scalar(8);
    let next = ExprBuilder::<Scalar>::new("r", 1).add(1.0).expect("add");
    for fill in [-1.0, f64::NAN] {
        for (offsets, first, second) in [
            (
                [-1, -2, -4],
                [fill, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
                [fill, fill, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
            ),
            (
                [1, 2, 4],
                [3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, fill],
                [4.0, 5.0, 6.0, 7.0, 8.0, 9.0, fill, fill],
            ),
        ] {
            let lags = next.shift(&offsets, BroadcastMode::Cross).expect("shift");
            let filled = |k| {
                let lag = lags.select(&[k]).expect("select");
                lag.finalize_shift(FillMode::Constant(fill))
            };
            let kernel = concatenate([&filled(0), &filled(1)])
                .compile()
                .expect("compile");
            assert_eq!(caches_read(&kernel).len(), 1);

            let inputs = scalar_inputs(&data);
            assert_column(&feature(&kernel, &inputs, 0), &first, "the first offset");
            assert_column(&feature(&kernel, &inputs, 1), &second, "the second offset");
        }
    }
}

/// A shift that takes back a part of another one. The cache is read at the offset -2,
/// and the offsets on the way there do not count.
#[test]
fn a_cached_feature_fills_the_rows_of_its_composed_offset() {
    let data = rising_scalar(6);
    let lagged = ExprBuilder::<Scalar>::new("r", 1)
        .shift(&[-3], BroadcastMode::Cross)
        .expect("shift")
        .multiply(2.0)
        .expect("multiply");
    let later = lagged.shift(&[1], BroadcastMode::Cross).expect("shift");
    for fill in [-1.0, f64::NAN] {
        let fill_mode = FillMode::Constant(fill);
        let kernel = concatenate([
            &later.finalize_shift(fill_mode),
            &lagged.finalize_shift(fill_mode),
        ])
        .compile()
        .expect("compile");
        assert_eq!(caches_read(&kernel).len(), 1);

        let inputs = scalar_inputs(&data);
        assert_column(
            &feature(&kernel, &inputs, 0),
            &[fill, fill, 2.0, 4.0, 6.0, 8.0],
            "the offset -3 + 1",
        );
        assert_column(
            &feature(&kernel, &inputs, 1),
            &[fill, fill, fill, 2.0, 4.0, 6.0],
            "the offset -3",
        );
    }
}

/// A number has no boundary rows, also as a feature of a cache by hand. The second
/// cache reads the first one.
#[test]
fn a_cache_by_hand_does_not_fill_the_rows_of_a_number() {
    let data = rising_scalar(5);
    let joined = ExprBuilder::<Scalar>::new("r", 1).concatenate(7.0);
    let doubled = cached_scalar("joined", 2).multiply(2.0).expect("multiply");
    for fill in [-1.0, f64::NAN] {
        for (offset, rows) in [
            (-2, [fill, fill, 1.0, 2.0, 3.0]),
            (2, [3.0, 4.0, 5.0, fill, fill]),
        ] {
            let moved = |cached: &ExprBuilder<Scalar>| {
                cached
                    .shift(&[offset], BroadcastMode::ElementWise)
                    .expect("shift")
                    .finalize_shift(FillMode::Constant(fill))
            };
            let kernel = concatenate([
                &moved(&joined.cache("joined")),
                &moved(&doubled.cache("doubled")),
            ])
            .compile()
            .expect("compile");
            assert_eq!(caches_read(&kernel).len(), 2);

            let inputs = scalar_inputs(&data);
            let twice = rows.map(|row| if row == fill { fill } else { 2.0 * row });
            assert_column(&feature(&kernel, &inputs, 0), &rows, "the source");
            assert_column(&feature(&kernel, &inputs, 1), &[7.0; 5], "the number");
            assert_column(&feature(&kernel, &inputs, 2), &twice, "twice the source");
            assert_column(
                &feature(&kernel, &inputs, 3),
                &[14.0; 5],
                "twice the number",
            );
        }
    }
}

/// A fill depends on the timestamp, also if it is the fill of a number. The pass caches
/// `number`, which is read at two offsets.
#[test]
fn a_cached_number_with_a_fill_keeps_the_offset_of_each_read() {
    let data = rising_scalar(5);
    let number = ExprBuilder::<Scalar>::constant(2.5)
        .shift(&[0], BroadcastMode::ElementWise)
        .expect("shift")
        .finalize_shift(FillMode::Edge);
    let ahead = number
        .shift(&[2], BroadcastMode::ElementWise)
        .expect("shift")
        .finalize_shift(FillMode::Constant(-3.5));
    let source = ExprBuilder::<Scalar>::new("r", 1);
    let kernel = concatenate([&ahead, &number, &source])
        .compile()
        .expect("compile");

    let inputs = scalar_inputs(&data);
    assert_column(
        &feature(&kernel, &inputs, 0),
        &[2.5, 2.5, 2.5, -3.5, -3.5],
        "two timestamps ahead",
    );
    assert_column(&feature(&kernel, &inputs, 1), &[2.5; 5], "the number");
}

/// The compiler makes a cache of the lags, and another one of an expression that
/// reads some of them in another order.
#[test]
fn a_cache_that_reads_a_cache_fills_the_rows_of_each_offset() {
    let data = rising_scalar(6);
    let lags = ExprBuilder::<Scalar>::new("r", 1)
        .add(1.0)
        .expect("add")
        .shift(&[-1, -2, -4], BroadcastMode::Cross)
        .expect("shift");
    let reordered = lags.select(&[2, 0]).expect("select");
    let doubled = reordered.multiply(2.0).expect("multiply");
    for fill in [-1.0, f64::NAN] {
        let filled = |lags: &ExprBuilder<Scalar, HasShift>, k| {
            let lag = lags.select(&[k]).expect("select");
            lag.finalize_shift(FillMode::Constant(fill))
        };
        let kernel = concatenate([
            &filled(&lags, 0),
            &filled(&lags, 1),
            &filled(&doubled, 0),
            &filled(&doubled, 1),
        ])
        .compile()
        .expect("compile");
        assert_eq!(caches_read(&kernel).len(), 2);

        let inputs = scalar_inputs(&data);
        for (k, rows) in [
            [fill, 2.0, 3.0, 4.0, 5.0, 6.0],
            [fill, fill, 2.0, 3.0, 4.0, 5.0],
            [fill, fill, fill, fill, 4.0, 6.0],
            [fill, 4.0, 6.0, 8.0, 10.0, 12.0],
        ]
        .iter()
        .enumerate()
        {
            assert_column(&feature(&kernel, &inputs, k), rows, "a filled lag");
        }
    }
}

/// A cached difference between the value 2 timestamps later and the one before.
#[test]
fn a_cached_feature_fills_the_rows_of_both_operands() {
    let data = rising_scalar(8);
    let read = ExprBuilder::<Scalar>::new("r", 1);
    let at = |offset| read.shift(&[offset], BroadcastMode::Cross).expect("shift");
    let difference = at(2).subtract(&at(-1)).expect("subtract");
    for fill in [-1.0, f64::NAN] {
        let filled = |difference: &ExprBuilder<Scalar, HasShift>| {
            difference.finalize_shift(FillMode::Constant(fill))
        };
        let doubled = difference.multiply(2.0).expect("multiply");
        let kernel = concatenate([&filled(&difference), &filled(&doubled)])
            .compile()
            .expect("compile");
        assert_eq!(caches_read(&kernel).len(), 1);

        let inputs = scalar_inputs(&data);
        for (k, value) in [3.0, 6.0].into_iter().enumerate() {
            let rows = [fill, value, value, value, value, value, fill, fill];
            assert_column(&feature(&kernel, &inputs, k), &rows, "a difference");
        }
    }
}

/// Each expression reads a cache by hand below a fill.
#[test]
fn a_cached_feature_counts_only_the_samples_that_it_reads() {
    let data = rising_scalar(6);
    let read = ExprBuilder::<Scalar>::new("r", 1);
    for fill in [-1.0, f64::NAN] {
        let lag = |expression: &ExprBuilder<Scalar>, offset| {
            let shifted = expression.shift(&[offset], BroadcastMode::ElementWise);
            shifted.expect("shift")
        };
        let filled = |shifted: ExprBuilder<Scalar, HasShift>| {
            shifted.finalize_shift(FillMode::Constant(fill))
        };

        let inner = lag(&read, -2).finalize_shift(FillMode::Constant(0.0));
        let below_another_fill = filled(lag(&inner.cache("inner"), -1));
        let beside_the_cache = filled(lag(&read.cache("read"), -3).concatenate(&lag(&read, -1)));
        let joined = read.concatenate(7.0).cache("joined");
        let in_another_cache = filled(lag(&joined, -1)).cache("outer");

        for (what, expression, rows) in [
            (
                "a fill below another one",
                below_another_fill,
                vec![[fill, 0.0, 0.0, 1.0, 2.0, 3.0]],
            ),
            (
                "an item beside a cached one",
                beside_the_cache,
                vec![
                    [fill, fill, fill, 1.0, 2.0, 3.0],
                    [fill, 1.0, 2.0, 3.0, 4.0, 5.0],
                ],
            ),
            (
                "a fill in a cache that reads another one",
                in_another_cache,
                vec![[fill, 1.0, 2.0, 3.0, 4.0, 5.0], [7.0; 6]],
            ),
        ] {
            let kernel = expression.compile().expect("compile");
            for (k, rows) in rows.iter().enumerate() {
                let got = feature(&kernel, &scalar_inputs(&data), k);
                assert_column(&got, rows, what);
            }
        }
    }
}

/// One read before an edge fill, inside it and after it. The fill moves the row
/// its own copy is taken from, and the other two keep theirs.
#[test]
fn a_read_repeated_inside_an_edge_fill_takes_the_row_of_its_own_scope() {
    let data = rising_scalar(4);
    let read = ExprBuilder::<Scalar>::new("r", 1);
    let back = read
        .shift(&[-1], BroadcastMode::Cross)
        .expect("shift")
        .subtract(&read)
        .expect("subtract")
        .finalize_shift(FillMode::Edge);
    let kernel = read
        .subtract(&back)
        .expect("subtract")
        .add(&read)
        .expect("add")
        .compile()
        .expect("compile");

    // The fill is -1 on every row, which leaves r + 1 + r.
    assert_column(
        &feature(&kernel, &scalar_inputs(&data), 0),
        &[3.0, 5.0, 7.0, 9.0],
        "the read around its own lag",
    );
}
