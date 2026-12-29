//! Features of an actor toward its nearest neighbors.

use std::collections::BTreeMap;
use std::sync::Arc;

use columnar_store::DiscreteDType;
use ndarray::{Array2, ArrayViewMut2, ShapeBuilder, s};

use crate::Id;
use crate::any_extractor::AnyExtractor;
use crate::element::{Dyad, Element, KeyedElement};
use crate::error::{Error, Result, written_id};
use crate::extractor::Extractor;
use crate::group_metrics::{Extent, KeypointSource, Track, TrackKeypoints, nearest_at};
use crate::group_tracks::{GroupTracks, shared_span};

/// The features of the dyads from an actor to its `k` nearest neighbors.
///
/// The actor is an individual, or the actor of a dyad. The recipient of a dyad is not
/// one of its neighbors. All other individuals that the group was created with can be.
pub struct NeighborExtractor {
    /// Computes the features toward one neighbor.
    pair: Box<AnyExtractor>,
    /// The end of the distances at the actor.
    keypoints: KeypointSource,
    /// The end of the distances at the neighbors.
    keypoints_other: KeypointSource,
    k: usize,
    /// The type of the group ids of a dataset.
    group_dtype: DiscreteDType,
}

impl NeighborExtractor {
    /// Rank the neighbors by the distances from `keypoints` of the actor to
    /// `keypoints_other` of the others, which defaults to `keypoints`.
    pub fn new(
        pair: AnyExtractor,
        keypoints: KeypointSource,
        keypoints_other: Option<KeypointSource>,
        k: usize,
    ) -> Self {
        Self {
            pair: Box::new(pair),
            keypoints_other: keypoints_other.unwrap_or_else(|| keypoints.clone()),
            keypoints,
            k,
            group_dtype: DiscreteDType::I64,
        }
    }

    /// Write the group ids in errors by this type. Without it an id of a categorical
    /// type is written as its code.
    pub fn with_group_dtype(self, group_dtype: DiscreteDType) -> Self {
        Self {
            group_dtype,
            ..self
        }
    }

    fn pair(&self) -> &dyn Extractor<Dyad> {
        &*self.pair
    }

    /// Check the columns of the distances in the tracks that the distance matrix of a
    /// group reads.
    fn validate_keypoints(&self, tracks: &GroupTracks) -> Result<()> {
        let Some((_, shared)) = Extent::shared_by(tracks.iter().collect()) else {
            return Ok(());
        };
        for source in [&self.keypoints, &self.keypoints_other] {
            source.indices(&shared, tracks.actor_dtype())?;
        }
        Ok(())
    }

    /// The nearest of `neighbors` to an actor at each timestamp, as [`nearest_at`]
    /// returns them.
    fn rank(
        &self,
        timestamps: &[i64],
        actor: Track<'_>,
        neighbors: &[Track<'_>],
        actor_dtype: &DiscreteDType,
    ) -> Result<Array2<i32>> {
        let indices = self.keypoints.indices(&[actor], actor_dtype)?;
        let from = TrackKeypoints::new(actor.1, &self.keypoints, &indices)?;
        let indices = self.keypoints_other.indices(neighbors, actor_dtype)?;
        let to = neighbors
            .iter()
            .map(|(_, track)| TrackKeypoints::new(track, &self.keypoints_other, &indices))
            .collect::<Result<Vec<_>>>()?;
        Ok(nearest_at(timestamps, &from, &to, self.k.min(to.len())))
    }
}

/// The tracks of the individuals that can be neighbors of the actor of `key`: those
/// that share a timestamp with it, without the recipient.
fn possible_neighbors<'a, E: Element>(tracks: &'a GroupTracks, key: &E::Key) -> Vec<Track<'a>> {
    let (actor, recipient) = (E::actor_id(key), E::recipient_id(key));
    let track = tracks.trajectory(actor);
    let others = tracks
        .iter()
        .filter(|&(id, _)| id != actor && Some(id) != recipient);
    others
        .filter(|(_, other)| shared_span(track, other).is_some())
        .collect()
}

impl<E: Element> Extractor<E> for NeighborExtractor {
    fn num_features(&self) -> usize {
        self.k * self.pair().num_features()
    }

    fn fortran_output(&self) -> bool {
        self.pair().fortran_output()
    }

    fn extract(&self, element: &E, indices: &[usize], out: &mut ArrayViewMut2<'_, f64>) {
        let membership = element.membership();
        let key = &membership.expect("validate_element was called").key;
        self.extract_keyed(element, key, None, indices, out);
    }

    fn validate_keyed(&self, keyed: &[KeyedElement<'_, E>]) -> Result<()> {
        let mut last: Option<&Arc<GroupTracks>> = None;
        // Each actor with the recipient that its validated neighbors leave out.
        let mut validated: BTreeMap<&Id, Option<&Id>> = BTreeMap::new();
        for (group_id, key, element) in keyed {
            let tracks = &element.membership().ok_or(Error::NoGroup)?.tracks;
            if !last.is_some_and(|last| Arc::ptr_eq(last, tracks)) {
                self.validate_keypoints(tracks)?;
                validated.clear();
                last = Some(tracks);
            }
            let (actor, recipient) = (E::actor_id(key), E::recipient_id(key));
            let missing = match validated.get(actor) {
                None => {
                    validated.insert(actor, recipient);
                    possible_neighbors::<E>(tracks, key)
                }
                // A dyad with another recipient adds the one that was left out.
                Some(&Some(left_out)) if Some(left_out) != recipient => {
                    validated.insert(actor, None);
                    let mut neighbors = possible_neighbors::<E>(tracks, key);
                    neighbors.retain(|&(id, _)| id == left_out);
                    neighbors
                }
                Some(_) => continue,
            };
            for (neighbor, _) in missing {
                let dyad = Dyad::of_group(tracks, actor, neighbor);
                let key = (actor.clone(), neighbor.clone());
                self.pair()
                    .validate_keyed(&[(*group_id, &key, &dyad)])
                    .map_err(|error| {
                        let written = |id| written_id(id, tracks.actor_dtype());
                        let error = error.in_dyad([actor, neighbor].map(written));
                        match group_id {
                            Some(id) => error.in_group(written_id(id, &self.group_dtype)),
                            None => error,
                        }
                    })?;
            }
        }
        Ok(())
    }

    fn validate_element(&self, element: &E) -> Result<()> {
        let membership = element.membership().ok_or(Error::NoGroup)?;
        self.validate_keyed(&[(None, &membership.key, element)])
    }

    fn extract_keyed(
        &self,
        element: &E,
        key: &E::Key,
        group_id: Option<&Id>,
        indices: &[usize],
        out: &mut ArrayViewMut2<'_, f64>,
    ) {
        const VALIDATED: &str = "validate_keyed was called";
        out.fill(f64::NAN);
        let tracks = &element.membership().expect(VALIDATED).tracks;
        let actor = E::actor_id(key);
        let neighbors = possible_neighbors::<E>(tracks, key);
        if neighbors.is_empty() || indices.is_empty() {
            return;
        }

        let first = element.trajectory().start_timestamp();
        let timestamps: Vec<i64> = indices.iter().map(|&index| first + index as i64).collect();
        let track = (actor, tracks.trajectory(actor));
        let nearest = self
            .rank(&timestamps, track, &neighbors, tracks.actor_dtype())
            .expect(VALIDATED);
        // The row and the place among the nearest of each neighbor. It is at most once in
        // a row: one call for each neighbor computes the features of all places.
        let mut cells: Vec<Vec<(usize, usize)>> = vec![Vec::new(); neighbors.len()];
        for (cell, &neighbor) in nearest.indexed_iter() {
            if let Ok(neighbor) = usize::try_from(neighbor) {
                cells[neighbor].push(cell);
            }
        }

        let width = self.pair().num_features();
        for ((neighbor, _), cells) in neighbors.into_iter().zip(cells) {
            if cells.is_empty() {
                continue;
            }
            let dyad = Dyad::of_group(tracks, actor, neighbor);
            let first = dyad.trajectory().start_timestamp();
            let rows = cells
                .iter()
                .map(|&(row, _)| (timestamps[row] - first) as usize);
            let rows: Vec<usize> = rows.collect();
            let shape = (rows.len(), width).set_f(self.pair().fortran_output());
            let mut features = Array2::zeros(shape);
            let key = (actor.clone(), neighbor.clone());
            self.pair()
                .extract_keyed(&dyad, &key, group_id, &rows, &mut features.view_mut());
            for (values, (row, place)) in features.rows().into_iter().zip(cells) {
                let columns = place * width..(place + 1) * width;
                out.slice_mut(s![row, columns]).assign(&values);
            }
        }
    }
}
