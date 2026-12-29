"""Row ranges reported for every element of a group or a dataset."""

from __future__ import annotations

import numpy as np
import pytest

from vassi.containers.dataset import AnnotatedDataset
from vassi.containers.dyad import AnnotatedDyad
from vassi.containers.group import AnnotatedGroup
from vassi.containers.individual import AnnotatedIndividual

CONTAINER_FIXTURES = [
    "annotated_individual_group_with_keypoints",
    "annotated_dyad_group_with_keypoints",
    "annotated",
    "annotated_three_actor_dataset_with_named_groups",
]


def _elements_with_ranges(
    container: AnnotatedGroup | AnnotatedDataset,
) -> list[tuple[AnnotatedIndividual | AnnotatedDyad, int, int]]:
    """Pair every element with the row range its container reports for it."""
    if isinstance(container, AnnotatedDataset):
        pairs = [
            (container.get(group_id).get(element_key), start, stop)
            for (group_id, element_key), start, stop in container.element_ranges()
        ]
    else:
        pairs = [
            (container.get(key), start, stop)
            for key, start, stop in container.element_ranges()
        ]
    resolved: list[tuple[AnnotatedIndividual | AnnotatedDyad, int, int]] = []
    for element, start, stop in pairs:
        assert isinstance(element, AnnotatedIndividual | AnnotatedDyad)
        resolved.append((element, start, stop))
    return resolved


@pytest.mark.parametrize("fixture", CONTAINER_FIXTURES)
class TestElementRanges:
    def test_tiles_every_row_exactly_once(
        self, fixture: str, request: pytest.FixtureRequest
    ) -> None:
        container: AnnotatedGroup | AnnotatedDataset = request.getfixturevalue(fixture)

        ranges = container.element_ranges()

        covered = [row for _, start, stop in ranges for row in range(start, stop)]
        assert covered == list(range(container.num_samples))

    def test_spans_each_element(
        self, fixture: str, request: pytest.FixtureRequest
    ) -> None:
        container: AnnotatedGroup | AnnotatedDataset = request.getfixturevalue(fixture)

        pairs = _elements_with_ranges(container)

        assert [stop - start for _, start, stop in pairs] == [
            element.num_samples for element, _, _ in pairs
        ]

    def test_slices_the_labels_of_each_element(
        self, fixture: str, request: pytest.FixtureRequest
    ) -> None:
        container: AnnotatedGroup | AnnotatedDataset = request.getfixturevalue(fixture)

        pairs = _elements_with_ranges(container)

        for element, start, stop in pairs:
            np.testing.assert_array_equal(container.y[start:stop], element.y)
