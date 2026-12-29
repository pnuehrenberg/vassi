//! Inference of the timestep from the timestamps.

use crate::error::{Error, Result};
use crate::timestamp_slice::TimestampSlice;
use crate::types::Timestep;
use crate::utils;

/// Smallest non-zero spacing of timestamps with an inferred timestep.
const SMALLEST_SPACING: f64 = 1e-7;

/// Largest distance from a grid position, in steps, at which the estimated spacing
/// still identifies that position.
const POSITION_TOLERANCE: f64 = 0.1;

/// Largest uncertainty of a step count, in steps, that still identifies the count.
const LARGEST_COUNT_UNCERTAINTY: f64 = 0.5;

/// Smallest greatest common divisor that counts as a timestep, in multiples of the
/// float rounding of the timestamps.
///
/// Rounded spacings that share no divisor still share a small multiple of the
/// float resolution. The multiple grows with the steps between rows; 250 covers
/// gaps of about 1000 steps.
const SMALLEST_DIVISOR: f64 = 250.0;

/// Largest deviation from a grid position of timestamps that nobody rounded, in steps.
const EXACT_TOLERANCE: f64 = 1e-6;

/// Infer the timestep of ascending timestamps:
///
/// 1. 1 for whole-number timestamps.
/// 2. The smallest spacing, where every timestamp lies on its grid.
/// 3. The greatest common divisor of the spacings.
///
/// The first two rules are tried for exact timestamps and then for rounded ones.
///
/// Returns [`Error::NoCommonTimestep`] where none of these gives a timestep.
pub(crate) fn infer_timestep(timestamps: &TimestampSlice<'_>) -> Result<Timestep> {
    if timestamps.len() < 2 {
        return Err(Error::InsufficientDataForTimestep);
    }
    // Rows that share one timestamp fit any spacing.
    let smallest = smallest_nonzero_spacing(timestamps).unwrap_or(1.0);
    // Float rounding can shorten a spacing.
    if smallest + timestamps.float_rounding() < SMALLEST_SPACING {
        return Err(Error::NoCommonTimestep);
    }
    if let Some(timestep) = exact_timestep(timestamps, smallest)? {
        return Ok(timestep);
    }
    if let Some(timestep) = rounded_timestep(timestamps, smallest) {
        return Ok(timestep);
    }
    common_divisor(timestamps).map(Timestep::Float)
}

fn smallest_nonzero_spacing(timestamps: &TimestampSlice<'_>) -> Option<f64> {
    timestamps
        .pairs()?
        .map(|(a, b)| b - a)
        .filter(|&spacing| spacing > 0.0)
        .min_by(f64::total_cmp)
}

/// The timestep of timestamps within [`EXACT_TOLERANCE`] of its grid.
///
/// Returns [`Error::NoCommonTimestep`] like [`refined_spacing`].
fn exact_timestep(timestamps: &TimestampSlice<'_>, smallest: f64) -> Result<Option<Timestep>> {
    if are_whole_numbers(timestamps, smallest, EXACT_TOLERANCE) {
        return Ok(Some(Timestep::Integer(1)));
    }
    Ok(
        refined_spacing(timestamps, smallest, 0.0)?.and_then(|spacing| {
            let best = utils::rational_approximations(spacing).last();
            let candidates = best.into_iter().chain([spacing]);
            first_on_grid(timestamps, candidates, EXACT_TOLERANCE)
        }),
    )
}

/// The timestep of timestamps within [`utils::GRID_TOLERANCE`] of its grid, like
/// seconds with 6 decimals. Rounded timestamps leave the spacing inexact, and the
/// simplest fraction stands for it.
///
/// `None` also where rounding leaves a step count uncertain.
fn rounded_timestep(timestamps: &TimestampSlice<'_>, smallest: f64) -> Option<Timestep> {
    if are_whole_numbers(timestamps, smallest, utils::GRID_TOLERANCE) {
        return Some(Timestep::Integer(1));
    }
    let spacing = refined_spacing(timestamps, smallest, utils::GRID_TOLERANCE).ok()??;
    let candidates = utils::rational_approximations(spacing).chain([spacing]);
    first_on_grid(timestamps, candidates, utils::GRID_TOLERANCE)
}

/// Whether every timestamp is a whole number, within `tolerance`.
///
/// Rows less than half a step apart cannot all be one, even where each lies within the
/// tolerance.
fn are_whole_numbers(timestamps: &TimestampSlice<'_>, smallest: f64, tolerance: f64) -> bool {
    smallest >= 0.5 && timestamps.is_on_spaced_grid_within(tolerance, 0.0, 1.0)
}

/// The first of `candidates` whose grid, from the first timestamp on, holds every
/// timestamp.
fn first_on_grid(
    timestamps: &TimestampSlice<'_>,
    mut candidates: impl Iterator<Item = f64>,
    tolerance: f64,
) -> Option<Timestep> {
    let first = timestamps.get(0)?;
    candidates
        .find(|&spacing| {
            spacing > 0.0 && timestamps.is_on_spaced_grid_within(tolerance, first, spacing)
        })
        .map(Timestep::Float)
}

/// Average the rounding of `spacing` out over the steps from the first timestamp to
/// the last.
///
/// Each timestamp improves the estimate that counts the steps to the next one.
/// `None` where a timestamp lies between two grid positions. `deviation` is the
/// distance of a timestamp from its position, in steps, that float rounding does not
/// explain.
///
/// Returns [`Error::NoCommonTimestep`] where rounding leaves a step count uncertain. A
/// smaller divisor would be more uncertain still.
fn refined_spacing(
    timestamps: &TimestampSlice<'_>,
    spacing: f64,
    deviation: f64,
) -> Result<Option<f64>> {
    let first = first_timestamp(timestamps)?;
    let rounding = timestamps.float_rounding();
    let mut estimate = spacing;
    let mut counted_steps = 1.0;
    for t in timestamps.iter() {
        let position = (t - first) / estimate;
        let steps = position.round();
        // The rounding at both ends of a spacing, spread over the steps counted before.
        let step_uncertainty = (rounding / estimate + 2.0 * deviation) / counted_steps;
        if step_uncertainty * steps > LARGEST_COUNT_UNCERTAINTY {
            return Err(Error::NoCommonTimestep);
        }
        if !utils::is_whole(position, POSITION_TOLERANCE) {
            return Ok(None);
        }
        if steps >= 1.0 {
            estimate = (t - first) / steps;
            counted_steps = steps;
        }
    }
    Ok(Some(estimate))
}

/// The spacing of the timestamps, where `timestep` stands for it but counts another
/// number of steps than `steps` from the first timestamp to the last.
///
/// A timestep stands for a spacing that differs from it by at most
/// [`utils::GRID_TOLERANCE`] per step. Any other one asks for another rate.
///
/// After a long gap, the spacing of a few rounded timestamps can be the worse estimate.
/// A timestep whose grid holds every timestamp counts right, unless the timestamps are
/// exact at that spacing.
pub(crate) fn miscounted_spacing(
    timestamps: &TimestampSlice<'_>,
    timestep: f64,
    steps: f64,
) -> Option<f64> {
    let first = timestamps.get(0)?;
    let spacing = refined_spacing(timestamps, timestep, 0.0).ok()??;
    let duration = timestamps.get(timestamps.len() - 1)? - first;
    let counted = (duration / spacing).round();
    let difference = (counted - steps).abs();
    let counts_differ =
        difference >= 1.0 && difference <= utils::GRID_TOLERANCE * steps.max(counted);
    let counts_right = || {
        timestamps.is_on_spaced_grid(first, timestep)
            && !timestamps.is_on_spaced_grid_within(EXACT_TOLERANCE, first, spacing)
    };
    (counts_differ && !counts_right()).then_some(spacing)
}

fn first_timestamp(timestamps: &TimestampSlice<'_>) -> Result<f64> {
    timestamps.get(0).ok_or(Error::InsufficientDataForTimestep)
}

/// The greatest common divisor of the spacings.
///
/// Returns [`Error::NoCommonTimestep`] where [`utils::GcdAccumulator`] cannot
/// represent it, or where it is below [`SMALLEST_DIVISOR`].
fn common_divisor(timestamps: &TimestampSlice<'_>) -> Result<f64> {
    let mut divisor = utils::GcdAccumulator::new();
    for (a, b) in timestamps.pairs().into_iter().flatten() {
        divisor.update(b - a)?;
    }
    let divisor = divisor.result();
    if divisor < SMALLEST_DIVISOR * timestamps.float_rounding() {
        return Err(Error::NoCommonTimestep);
    }
    Ok(divisor)
}
