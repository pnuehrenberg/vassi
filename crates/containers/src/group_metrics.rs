use std::collections::BTreeMap;
use std::sync::Arc;

use columnar_store::{ColumnKey, ColumnShape, DType, DiscreteDType, TypedKey, fmt_shape};
use ndarray::{Array1, Array2, Array3, ArrayView1, ArrayViewMut2, Axis, CowArray, Ix3, s};
use postural_features::input::SourceShape;
use postural_features::logical::SourcePoints;
use rayon::prelude::*;
use trajectory::{Quantized, TrajectoryView};

use crate::Id;
use crate::annotation::AnnotationState;
use crate::dataset::Dataset;
use crate::element::Element;
use crate::error::{Error, Result, written_id};
use crate::group::Group;
use crate::kernel_extractor::describe_shape;
use crate::prediction::PredictionState;

/// The distances between the individuals of a group at every timestamp.
///
/// `matrix` has shape `(T, N, N)` with `T = stop - start + 1`. Entry `(t, i, j)`
/// is the smallest distance from the keypoints of `i` to those of `j` at timestamp
/// `start + t`. It is NaN on the diagonal and where keypoints of `i` or `j` are
/// missing.
pub struct DistanceMatrix {
    pub matrix: Array3<f64>,
    pub start: i64,
    pub stop: i64,
    pub individuals: BTreeMap<Id, usize>,
}

/// The keypoints at one end of a distance: all of a column, or a selection of at
/// least one.
#[derive(Clone, Debug)]
pub struct KeypointSource {
    column: ColumnKey,
    /// The number of keypoints that the column must have. `None` for any number.
    cardinality: Option<usize>,
    /// The keypoints to read. `None` for all.
    indices: Option<Vec<usize>>,
}

impl From<ColumnKey> for KeypointSource {
    fn from(column: ColumnKey) -> Self {
        Self {
            column,
            cardinality: None,
            indices: None,
        }
    }
}

impl TryFrom<SourcePoints> for KeypointSource {
    type Error = Error;

    /// Fails for an empty selection.
    fn try_from(points: SourcePoints) -> Result<Self> {
        let column = ColumnKey::new(points.name);
        if points.indices.as_ref().is_some_and(Vec::is_empty) {
            return Err(Error::NoKeypointsSelected { column });
        }
        Ok(Self {
            column,
            cardinality: Some(points.cardinality),
            indices: points.indices,
        })
    }
}

/// An individual with one of its trajectories, whose rows are at consecutive
/// timestamps. An individual has one in each of its dyads.
pub(crate) type Track<'a> = (&'a Id, &'a TrajectoryView<Quantized>);

/// The first and the last timestamp of a trajectory.
fn span(trajectory: &TrajectoryView<Quantized>) -> (i64, i64) {
    (trajectory.start_timestamp(), trajectory.end_timestamp())
}

/// The tracks without those inside the last one kept for the same individual.
///
/// All tracks of an individual in a group are cut from one trajectory. Their rows
/// are equal at equal timestamps.
fn distinct_tracks(mut tracks: Vec<Track<'_>>) -> Vec<Track<'_>> {
    let mut last_kept: BTreeMap<&Id, (i64, i64)> = BTreeMap::new();
    tracks.retain(|&(id, trajectory)| {
        let (first, last) = span(trajectory);
        let kept = last_kept.get(id);
        let is_inside = kept.is_some_and(|&(start, stop)| start <= first && last <= stop);
        if !is_inside {
            last_kept.insert(id, (first, last));
        }
        !is_inside
    });
    tracks
}

impl KeypointSource {
    /// The indices to read from the column. Fails if two tracks have different
    /// numbers of keypoints there, or if the source expects another number.
    ///
    /// Panics without a track.
    pub(crate) fn indices(
        &self,
        tracks: &[Track<'_>],
        actor_dtype: &DiscreteDType,
    ) -> Result<Vec<usize>> {
        let mut num_keypoints = None;
        for (id, trajectory) in tracks {
            let got_k = self.count(trajectory)?;
            let expected_k = *num_keypoints.get_or_insert(got_k);
            if got_k != expected_k {
                return Err(Error::InconsistentKeypoints {
                    column: self.column.clone(),
                    expected_k,
                    got_k,
                    individual: written_id(id, actor_dtype),
                });
            }
        }
        let got = num_keypoints.expect("at least one track");
        match self.cardinality {
            Some(expected) if expected != got => Err(Error::KeypointCountMismatch {
                column: self.column.clone(),
                expected,
                got,
            }),
            _ => Ok(self.indices.clone().unwrap_or_else(|| (0..got).collect())),
        }
    }

    /// The number of keypoints in the column of a trajectory.
    fn count(&self, trajectory: &TrajectoryView<Quantized>) -> Result<usize> {
        let schema = trajectory.as_collection().schema();
        let dtype = schema.dtype_for(&self.column)?;
        if !matches!(dtype, DType::F64) {
            return Err(Error::ColumnTypeMismatch {
                column: self.column.to_string(),
                expected: DType::F64.name(),
                got: dtype.name(),
            });
        }
        match schema.shape_for(&self.column)? {
            ColumnShape::Fixed(dims) if dims.len() == 2 && dims[1] == 2 => Ok(dims[0]),
            shape => {
                let dims = [&[trajectory.len()], shape.trailing_dims()].concat();
                Err(Error::InvalidColumnShape {
                    column: self.column.clone(),
                    expected: describe_shape(SourceShape::Temporal, None),
                    got: fmt_shape(&dims),
                })
            }
        }
    }
}

/// Some of the keypoints in a column of a track.
pub(crate) struct TrackKeypoints<'a> {
    /// The first and the last timestamp.
    span: (i64, i64),
    /// Shape `(T, K, 2)`.
    column: CowArray<'a, f64, Ix3>,
    indices: &'a [usize],
}

impl<'a> TrackKeypoints<'a> {
    /// The keypoints that `source` selects. `indices` are its
    /// [`indices`](KeypointSource::indices).
    pub(crate) fn new(
        trajectory: &'a TrajectoryView<Quantized>,
        source: &KeypointSource,
        indices: &'a [usize],
    ) -> Result<Self> {
        let key = TypedKey::<columnar_store::F64>::new(source.column.as_str());
        let column = trajectory.column(&key)?.to_array();
        Ok(Self {
            span: span(trajectory),
            column: column
                .into_dimensionality()
                .expect("the shape that KeypointSource::indices checks"),
            indices,
        })
    }

    /// The keypoints at a timestamp, `None` without a row for it.
    #[inline]
    fn at(&self, timestamp: i64) -> Option<impl Iterator<Item = [f64; 2]> + '_> {
        let (first, last) = self.span;
        let row = (first..=last)
            .contains(&timestamp)
            .then(|| (timestamp - first) as usize)?;
        let points = self.column.index_axis(Axis(0), row);
        let points = move |&index| [points[[index, 0]], points[[index, 1]]];
        Some(self.indices.iter().map(points))
    }
}

/// The individuals and the first and last timestamp of a distance matrix.
pub(crate) struct Extent {
    individuals: BTreeMap<Id, usize>,
    start: i64,
    stop: i64,
}

impl Extent {
    /// The individuals that share a timestamp with another one, from the first to
    /// the last shared timestamp, and the tracks of these individuals. `None` without
    /// a shared timestamp.
    pub(crate) fn shared_by(mut tracks: Vec<Track<'_>>) -> Option<(Self, Vec<Track<'_>>)> {
        tracks.retain(|(_, trajectory)| !trajectory.is_empty());
        let mut spans: BTreeMap<&Id, (i64, i64)> = BTreeMap::new();
        for (id, trajectory) in &tracks {
            let (first, last) = span(trajectory);
            let whole = spans.entry(id).or_insert((first, last));
            *whole = (whole.0.min(first), whole.1.max(last));
        }

        let mut individuals = BTreeMap::new();
        let mut window: Option<(i64, i64)> = None;
        for (&id, &(start, stop)) in &spans {
            for (&other, &(other_start, other_stop)) in &spans {
                let shared = (start.max(other_start), stop.min(other_stop));
                if id == other || shared.0 > shared.1 {
                    continue;
                }
                let (first, last) = window.unwrap_or(shared);
                window = Some((first.min(shared.0), last.max(shared.1)));
                let index = individuals.len();
                individuals.entry(id.clone()).or_insert(index);
            }
        }
        let (start, stop) = window?;
        tracks.retain(|(id, _)| individuals.contains_key(id));
        let extent = Self {
            individuals,
            start,
            stop,
        };
        Some((extent, tracks))
    }

    fn duration(&self) -> usize {
        (self.stop - self.start + 1) as usize
    }

    /// The keypoints of each track, with the index of its individual. `indices` are
    /// those of `source`.
    fn keypoints<'a>(
        &self,
        tracks: &[Track<'a>],
        source: &KeypointSource,
        indices: &'a [usize],
    ) -> Result<Vec<(usize, TrackKeypoints<'a>)>> {
        let tracks = tracks.iter().map(|(id, trajectory)| {
            let keypoints = TrackKeypoints::new(trajectory, source, indices)?;
            Ok((self.individuals[id], keypoints))
        });
        tracks.collect()
    }
}

/// Write the keypoints of each individual at a timestamp to its row of `points`. NaN
/// without a row in its tracks.
fn gather(tracks: &[(usize, TrackKeypoints<'_>)], timestamp: i64, points: &mut Array2<[f64; 2]>) {
    points.fill([f64::NAN; 2]);
    for (individual, track) in tracks {
        let cells = points.row_mut(*individual).into_iter();
        for (cell, point) in cells.zip(track.at(timestamp).into_iter().flatten()) {
            *cell = point;
        }
    }
}

/// The smallest distance between two sets of points. NaN if every distance is NaN.
#[inline]
fn smallest_distance(points: ArrayView1<[f64; 2]>, others: ArrayView1<[f64; 2]>) -> f64 {
    let mut smallest = f64::NAN;
    for [x, y] in points {
        for [other_x, other_y] in others {
            let (dx, dy) = (x - other_x, y - other_y);
            smallest = smallest.min(dx * dx + dy * dy);
        }
    }
    smallest.sqrt()
}

/// Write the distance from each row of `points` to each other row of `others`. Without
/// `others`, both ends are `points` and the distances are symmetric. An entry without a
/// distance keeps its value.
fn write_distances(
    points: &Array2<[f64; 2]>,
    others: Option<&Array2<[f64; 2]>>,
    mut distances: ArrayViewMut2<f64>,
) {
    let n = points.nrows();
    let is_symmetric = others.is_none();
    let others = others.unwrap_or(points);
    for i in 0..n {
        let first = if is_symmetric { i + 1 } else { 0 };
        for j in first..n {
            if i == j {
                continue;
            }
            let distance = smallest_distance(points.row(i), others.row(j));
            if distance.is_nan() {
                continue;
            }
            distances[[i, j]] = distance;
            if is_symmetric {
                distances[[j, i]] = distance;
            }
        }
    }
}

/// The distances from `keypoints` to `keypoints_other` between the individuals of
/// `tracks`. `None` without a timestamp that two of them share.
fn track_distances(
    tracks: Vec<Track<'_>>,
    actor_dtype: &DiscreteDType,
    keypoints: &KeypointSource,
    keypoints_other: &KeypointSource,
) -> Result<Option<DistanceMatrix>> {
    let Some((extent, tracks)) = Extent::shared_by(tracks) else {
        return Ok(None);
    };
    let tracks = distinct_tracks(tracks);

    let indices = keypoints.indices(&tracks, actor_dtype)?;
    let indices_other = keypoints_other.indices(&tracks, actor_dtype)?;
    let is_symmetric = keypoints.column == keypoints_other.column && indices == indices_other;
    let from = extent.keypoints(&tracks, keypoints, &indices)?;
    let to = if is_symmetric {
        None
    } else {
        Some(extent.keypoints(&tracks, keypoints_other, &indices_other)?)
    };

    let n = extent.individuals.len();
    let mut matrix = Array3::<f64>::from_elem((extent.duration(), n, n), f64::NAN);
    matrix
        .axis_iter_mut(Axis(0))
        .into_par_iter()
        .enumerate()
        .for_each_init(
            || [&indices, &indices_other].map(|side| Array2::default((n, side.len()))),
            |[points, points_other], (t, distances)| {
                let timestamp = extent.start + t as i64;
                gather(&from, timestamp, points);
                let others = to.as_ref().map(|to| {
                    gather(to, timestamp, points_other);
                    &*points_other
                });
                write_distances(points, others, distances);
            },
        );

    Ok(Some(DistanceMatrix {
        matrix,
        start: extent.start,
        stop: extent.stop,
        individuals: extent.individuals,
    }))
}

fn tracks_of<E: Element, A: AnnotationState, P: PredictionState>(
    group: &Group<E, A, P>,
) -> Vec<Track<'_>> {
    let elements = group.iter();
    elements
        .flat_map(|(key, element)| element.trajectories(key))
        .collect()
}

/// The distances from `keypoints` of one individual to `keypoints_other` of
/// another. `keypoints_other` defaults to `keypoints`. Fails without a timestamp
/// that two individuals of the group share.
pub fn group_distance_matrix<E: Element, A: AnnotationState, P: PredictionState>(
    group: &Group<E, A, P>,
    keypoints: &KeypointSource,
    keypoints_other: Option<&KeypointSource>,
) -> Result<DistanceMatrix> {
    track_distances(
        tracks_of(group),
        group.actor_dtype(),
        keypoints,
        keypoints_other.unwrap_or(keypoints),
    )?
    .ok_or(Error::NoSharedTimestamp)
}

/// The distance matrix of each group by group id. Groups in `given` keep their
/// matrix there, and other ids in `given` are left out. Groups without a timestamp
/// that two individuals share are left out as well.
pub(crate) fn dataset_distance_matrices<E: Element, A: AnnotationState, P: PredictionState>(
    dataset: &Dataset<E, A, P>,
    keypoints: &KeypointSource,
    keypoints_other: Option<&KeypointSource>,
    given: BTreeMap<Id, Arc<DistanceMatrix>>,
) -> Result<BTreeMap<Id, Arc<DistanceMatrix>>> {
    let mut distances = given;
    distances.retain(|group_id, _| dataset.get(group_id).is_some());
    let missing: Vec<_> = dataset
        .iter()
        .filter(|(group_id, _)| !distances.contains_key(group_id))
        .map(|(group_id, group)| (group_id, tracks_of(group)))
        .collect();
    let actor_dtype = dataset.actor_dtype();
    let keypoints_other = keypoints_other.unwrap_or(keypoints);
    let computed: Vec<_> = missing
        .into_par_iter()
        .map(|(group_id, tracks)| {
            let matrix = track_distances(tracks, actor_dtype, keypoints, keypoints_other);
            (group_id, matrix)
        })
        .collect();
    // The first error in the order of the groups, whichever was found first.
    for (group_id, matrix) in computed {
        if let Some(matrix) = matrix? {
            distances.insert(group_id.clone(), Arc::new(matrix));
        }
    }
    Ok(distances)
}

/// How many others are closer to the actor than the recipient, for each timestamp
/// from `start` to `stop`. Rank -1 marks a NaN distance to the recipient.
///
/// `actor_dtype` is the type of the two ids, which an error writes as labels.
pub fn neighbor_rank(
    dm: &DistanceMatrix,
    actor: &Id,
    recipient: &Id,
    actor_dtype: &DiscreteDType,
    start: i64,
    stop: i64,
) -> Result<Array1<i32>> {
    let index = |id: &Id| {
        let index = dm.individuals.get(id).copied();
        index.ok_or_else(|| Error::UnknownIndividual(written_id(id, actor_dtype)))
    };
    let actor_idx = index(actor)?;
    let recipient_idx = index(recipient)?;

    if start < dm.start || stop > dm.stop {
        return Err(Error::TemporalOutOfBounds {
            dyad: [actor, recipient].map(|id| written_id(id, actor_dtype)),
            requested: (start, stop),
            available: (dm.start, dm.stop),
        });
    }

    let t0 = (start - dm.start) as usize;
    let t1 = (stop - dm.start + 1) as usize;
    let n = dm.individuals.len();
    let len = t1 - t0;

    let mut ranks = Array1::<i32>::zeros(len);

    for (out_idx, t) in (t0..t1).enumerate() {
        let d_recipient = dm.matrix[[t, actor_idx, recipient_idx]];
        if d_recipient.is_nan() {
            ranks[out_idx] = -1;
            continue;
        }
        let mut rank: i32 = 0;
        for j in 0..n {
            if j == actor_idx {
                continue;
            }
            let d_j = dm.matrix[[t, actor_idx, j]];
            if !d_j.is_nan() && d_j < d_recipient {
                rank += 1;
            }
        }
        ranks[out_idx] = rank;
    }

    Ok(ranks)
}

/// Write the partners with a distance to `partners`, ascending by distance and by
/// index within a tie. `distances` has them in ascending order of the index.
fn observed_partners(
    distances: impl Iterator<Item = (usize, f64)>,
    partners: &mut Vec<(f64, i32)>,
) {
    let observed = distances.filter(|(_, distance)| !distance.is_nan());
    partners.clear();
    partners.extend(observed.map(|(index, distance)| (distance, index as i32)));
    // A stable sort keeps the order of the indices within a tie.
    partners.sort_by(|(left, _), (right, _)| left.total_cmp(right));
}

/// The index of each other individual and its distance from `actor_idx` in row `t`.
fn partner_distances(
    matrix: &Array3<f64>,
    t: usize,
    actor_idx: usize,
) -> impl Iterator<Item = (usize, f64)> {
    let distances = matrix.slice(s![t, actor_idx, ..]).into_iter().copied();
    distances
        .enumerate()
        .filter(move |(partner_idx, _)| *partner_idx != actor_idx)
}

/// The `k` nearest of `others` to an actor at each of `timestamps`, as indices in an
/// array of shape `(timestamps.len(), k)`. -1 marks a missing one.
///
/// The order is that of [`nearest_neighbors`].
pub(crate) fn nearest_at(
    timestamps: &[i64],
    actor: &TrackKeypoints<'_>,
    others: &[TrackKeypoints<'_>],
    k: usize,
) -> Array2<i32> {
    let mut nearest = Array2::from_elem((timestamps.len(), k), -1);
    let rows = nearest.axis_iter_mut(Axis(0)).into_par_iter();
    rows.zip(timestamps).for_each_init(
        || (Vec::new(), Vec::new(), Vec::new()),
        |(from, to, partners), (mut places, &timestamp)| {
            let Some(points) = actor.at(timestamp) else {
                return;
            };
            from.clear();
            from.extend(points);
            let distances = others.iter().enumerate().filter_map(|(index, other)| {
                to.clear();
                to.extend(other.at(timestamp)?);
                let distance = smallest_distance(from.as_slice().into(), to.as_slice().into());
                Some((index, distance))
            });
            observed_partners(distances, partners);
            for (place, &(_, index)) in places.iter_mut().zip(partners.iter()) {
                *place = index;
            }
        },
    );
    nearest
}

/// The distances to the `k` nearest partners of each individual and the indices
/// of these partners, in arrays of shape `(T, N, k)`.
///
/// Entries beyond the partners with a distance are NaN and -1.
pub fn nearest_neighbors(distance_matrix: &DistanceMatrix, k: usize) -> (Array3<f64>, Array3<i32>) {
    let (duration, n, _) = distance_matrix.matrix.dim();
    let mut distances = Array3::<f64>::from_elem((duration, n, k), f64::NAN);
    let mut partner_indices = Array3::<i32>::from_elem((duration, n, k), -1);
    let mut partners: Vec<(f64, i32)> = Vec::with_capacity(n);
    for t in 0..duration {
        for actor_idx in 0..n {
            observed_partners(
                partner_distances(&distance_matrix.matrix, t, actor_idx),
                &mut partners,
            );
            for (slot, &(distance, partner_idx)) in partners.iter().take(k).enumerate() {
                distances[[t, actor_idx, slot]] = distance;
                partner_indices[[t, actor_idx, slot]] = partner_idx;
            }
        }
    }
    (distances, partner_indices)
}

/// [`neighbor_rank`] for all pairs and timestamps: entry `(t, i, j)` counts the
/// partners of `i` that are closer than `j`. Partners at equal distance share a
/// rank.
pub fn neighbor_rank_matrix(distance_matrix: &DistanceMatrix) -> Array3<i32> {
    let (duration, n, _) = distance_matrix.matrix.dim();
    let mut ranks = Array3::<i32>::from_elem((duration, n, n), -1);
    let mut partners: Vec<(f64, i32)> = Vec::with_capacity(n);
    for t in 0..duration {
        for actor_idx in 0..n {
            observed_partners(
                partner_distances(&distance_matrix.matrix, t, actor_idx),
                &mut partners,
            );
            let mut rank: i32 = 0;
            let mut previous_distance = f64::NEG_INFINITY;
            for (position, &(distance, partner_idx)) in partners.iter().enumerate() {
                if distance > previous_distance {
                    rank = position as i32;
                    previous_distance = distance;
                }
                ranks[[t, actor_idx, partner_idx as usize]] = rank;
            }
        }
    }
    ranks
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::element::make_trajectory;

    #[test]
    fn a_track_inside_the_last_one_of_an_individual_is_left_out() {
        let spans = [
            (1, 5, 9),
            (2, 5, 9),
            (1, 5, 9),
            (1, 6, 8),
            (1, 2, 8),
            (2, 6, 12),
        ];
        let tracks = spans.map(|(id, start, stop)| (Id::I64(id), make_trajectory(start, stop)));
        let tracks = tracks.iter().map(|(id, trajectory)| (id, trajectory));
        let distinct: Vec<_> = distinct_tracks(tracks.collect())
            .into_iter()
            .map(|(id, trajectory)| {
                let (start, stop) = span(trajectory);
                (id.clone(), start, stop)
            })
            .collect();
        let expected = [(1, 5, 9), (2, 5, 9), (1, 2, 8), (2, 6, 12)];
        assert_eq!(
            distinct,
            expected.map(|(id, start, stop)| (Id::I64(id), start, stop))
        );
    }
}
