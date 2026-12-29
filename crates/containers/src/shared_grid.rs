//! Whether trajectories lie on one integer time grid.

use trajectory::utils::grid_tolerance;
use trajectory::{Quantized, TimestampTransform, TrajectoryView};

/// Where a trajectory with rows lies in time and on its own grid.
struct Track {
    /// Timestamps of the first and the last row, before the transform.
    ends: [f64; 2],
    to_position: TimestampTransform,
}

impl Track {
    /// `None` for a trajectory without rows. Without a transform a timestamp is
    /// its own position.
    fn of(trajectory: &TrajectoryView<Quantized>) -> Option<Self> {
        let raw = trajectory.raw_timestamps();
        Some(Self {
            ends: [*raw.get(0)?, *raw.get(trajectory.len() - 1)?],
            to_position: trajectory
                .timestamp_transform()
                .unwrap_or_else(TimestampTransform::identity),
        })
    }

    /// Positions of the first and the last row.
    fn positions(&self) -> [f64; 2] {
        self.ends.map(|timestamp| self.to_position.apply(timestamp))
    }

    /// Longer tracks have a higher rank. The first timestamp decides between tracks
    /// of one length, whatever their order.
    fn rank(&self) -> [f64; 2] {
        let [first, last] = self.positions();
        [last - first, self.ends[0]]
    }

    /// Whether both tracks place the first and the last row of `other` on the same
    /// positions.
    ///
    /// The rows of each track are within the [`grid_tolerance`] of whole positions,
    /// which allows twice that between two tracks. Beyond the rows of this track the
    /// error of its transform grows with the distance relative to its length.
    fn agrees_with(&self, other: &Self) -> bool {
        let [first, last] = self.positions();
        let [other_first, other_last] = other.ends.map(|end| self.to_position.apply(end));
        let [own_first, own_last] = other.positions();
        let errors = [other_first - own_first, other_last - own_last];

        let ends = self.ends.iter().chain(&other.ends);
        let magnitude = ends.fold(0.0, |largest: f64, end| largest.max(end.abs()));
        let tolerance = 2.0 * grid_tolerance(magnitude * self.to_position.scale);
        let beyond = (first - other_first).max(other_last - last).max(0.0);
        let widened = tolerance * (1.0 + beyond / (last - first).max(1.0));

        // The distance between the tracks does not affect a comparison of their rates.
        let is_same_rate = (errors[1] - errors[0]).abs() <= 2.0 * tolerance;
        // A quarter step keeps neighboring positions apart.
        is_same_rate && errors.iter().all(|error| error.abs() <= widened.min(0.25))
    }
}

/// Two trajectories, by their labels, that place equal timestamps on different
/// positions. `None` if all share one grid.
///
/// The longest trajectory is the reference. A timestep inferred from few rows is
/// less exact than one from many. Rows numbered at two sampling rates have no
/// transform and look alike.
pub(crate) fn off_shared_grid<'t, L: Copy>(
    trajectories: impl IntoIterator<Item = (L, &'t TrajectoryView<Quantized>)>,
) -> Option<(L, L)> {
    let (labels, tracks): (Vec<L>, Vec<Track>) = trajectories
        .into_iter()
        .filter_map(|(label, trajectory)| Some((label, Track::of(trajectory)?)))
        .unzip();
    let longest = (0..tracks.len()).reduce(|longest, i| {
        if tracks[i].rank() > tracks[longest].rank() {
            i
        } else {
            longest
        }
    })?;
    let off = tracks
        .iter()
        .position(|track| !tracks[longest].agrees_with(track))?;
    Some((labels[longest.min(off)], labels[longest.max(off)]))
}
