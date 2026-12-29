"""Dyads whose individuals share no timestamps, inside a dataset."""

import numpy as np
import pytest

from tests._columns import make_quantized_with_keypoints
from tests.containers.conftest import (
    CHASE_CONFIG,
    make_chase_labels,
    make_proba_with_argmax,
    make_track_dataset,
)
from vassi.containers.dataset import AnnotatedDataset, Dataset


@pytest.fixture
def annotated() -> AnnotatedDataset:
    """Actors 0 and 1 overlap; actor 2 is tracked after both.

    The label on pair (0, 2) names a dyad without timestamps.
    """
    dataset = make_track_dataset(
        [
            (0, 0, np.arange(0.0, 10.0).tolist()),
            (0, 1, np.arange(0.0, 10.0).tolist()),
            (0, 2, np.arange(12.0, 20.0).tolist()),
        ],
        "dyad",
    )
    labels = make_chase_labels([(2, 4), (0, 15)], recipients=[1, 2])
    return dataset.with_annotations(labels, category_config=CHASE_CONFIG)


def test_labels_reach_the_dyads_that_have_timestamps(annotated: AnnotatedDataset):
    labels = {
        key: annotated.y[start:stop].tolist()
        for (_, key), start, stop in annotated.element_ranges()
    }
    assert labels == {
        (0, 1): [0, 0, 1, 1, 1, 0, 0, 0, 0, 0],
        (0, 2): [],
        (1, 0): [0] * 10,
        (1, 2): [],
        (2, 0): [],
        (2, 1): [],
    }
    assert annotated.annotations.column("recipient").tolist() == [1, 1, 1, 0]


def test_predictions_skip_dyads_without_timestamps(annotated: AnnotatedDataset):
    codes = annotated.y.astype(np.uint8).tolist()
    lengths: list[int] = []

    def smooth(column: np.ndarray) -> np.ndarray:
        lengths.append(len(column))
        return column

    predicted = (
        annotated.with_predictions(
            make_proba_with_argmax(codes, 2), category_config=CHASE_CONFIG
        )
        .smooth_with(smooth)
        .discretize()
    )

    assert lengths == [10] * 4
    assert predicted.predictions.start.tolist() == [0, 2, 5, 0]
    assert predicted.f1_score_annotations().tolist() == [1.0, 1.0]
    resolved = predicted.resolve_overlapping_predictions("mean_probability")
    assert np.asarray(resolved.y_pred).tolist() == codes


_EARLY, _LATE = [0.0, 1.0], [5.0, 6.0]


def _keypoint_dataset(*groups: tuple[list[float], list[float]]) -> Dataset:
    """Dyads of two actors per group, from the timestamps of each actor."""
    return Dataset.from_trajectories(
        {
            group: {
                actor: make_quantized_with_keypoints(
                    timestamps, [(0.0, 0.0), (3.0, 4.0)]
                )
                for actor, timestamps in enumerate(tracks)
            }
            for group, tracks in enumerate(groups)
        },
        group_dtype=int,
        actor_dtype=int,
        element_type="dyad",
    )


def test_only_groups_with_shared_timestamps_have_a_distance_matrix():
    dataset = _keypoint_dataset((_EARLY, _EARLY), (_EARLY, _LATE))

    assert list(dataset.distance_matrix("keypoints")) == [0]
    with pytest.raises(ValueError, match="no two individuals .* share a timestamp"):
        _ = dataset.get(1).distance_matrix("keypoints")


def test_a_rank_filter_maps_no_group_without_shared_timestamps():
    dataset = _keypoint_dataset((_EARLY, _LATE))
    assert dataset.distance_matrix("keypoints") == {}

    sampler = dataset.with_annotations(
        make_chase_labels([(0, 1)], recipients=[1]), category_config=CHASE_CONFIG
    ).sampler()

    indices, matrices = sampler.where(neighbor_rank=[0], keypoint_key="keypoints")
    assert indices.tolist() == []
    assert matrices == {}
    _, matrices = sampler.where(keypoint_key="keypoints")
    assert matrices is None
