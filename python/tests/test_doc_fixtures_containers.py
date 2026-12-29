"""Self-tests for what a containers fixture promises in its ``Returns:`` block.

The shared contract (naming, docstrings, freshness) is checked for every
fixture module in ``test_doc_fixtures_contract.py``.
"""

from __future__ import annotations

from itertools import permutations

import numpy as np

from vassi.doc_fixtures.containers import (
    annotated_dataset_two_cages,
    dataset_three_actors,
    dataset_three_individuals,
    multi_target_dataset_two_cages,
    predicted_dataset_two_cages,
    predicted_multi_target_dataset_two_cages,
    sparsely_annotated_dataset_two_cages,
)


def test_sparse_fixture_leaves_two_timestamps_per_dyad_unlabeled() -> None:
    sparse = sparsely_annotated_dataset_two_cages()
    labeled = np.tile([True] * 6 + [False] * 2, 4)
    np.testing.assert_array_equal(sparse.labeled, labeled)
    assert sparse.num_samples_by_category() == {"background": 16, "approach": 8}


def test_sparse_fixture_agrees_with_the_dense_one_where_it_is_labeled() -> None:
    sparse = sparsely_annotated_dataset_two_cages()
    dense = annotated_dataset_two_cages()
    assert dense.labeled.all()
    np.testing.assert_array_equal(sparse.y[sparse.labeled], dense.y[sparse.labeled])
    assert np.isnan(sparse.y[~sparse.labeled]).all()


def test_multi_target_fixture_adds_contact_to_the_labels_of_one_target() -> None:
    annotated = multi_target_dataset_two_cages()
    contact = np.tile([0] * 6 + [1] * 2, 4)
    assert (len(annotated), annotated.num_samples) == (2, 32)
    assert list(annotated.category_configs) == ["approach", "contact"]
    assert annotated.labeled.all()
    np.testing.assert_array_equal(
        annotated.y, np.column_stack([annotated_dataset_two_cages().y, contact])
    )


def test_predicted_multi_target_fixture_repeats_one_matrix_without_labels() -> None:
    predicted = predicted_multi_target_dataset_two_cages()
    y_proba = predicted_dataset_two_cages().y_proba
    assert list(predicted.category_configs) == ["approach", "contact"]
    for name in predicted.category_configs:
        target = predicted.target(name)
        np.testing.assert_array_equal(target.y_proba, y_proba)
        assert target.y_pred is None


def test_individuals_fixture_has_the_animals_and_tracks_of_the_dyads() -> None:
    individuals, dyads = dataset_three_individuals(), dataset_three_actors()
    assert individuals.num_samples == 24
    assert individuals.actors == dyads.actors
    for actor, recipient in permutations(["rat_a", "rat_b", "rat_c"], 2):
        track = individuals.get("colony").get(actor).trajectory
        expected = dyads.get("colony").get((actor, recipient)).trajectory
        for column in ("t", "keypoints"):
            np.testing.assert_array_equal(track.column(column), expected.column(column))
