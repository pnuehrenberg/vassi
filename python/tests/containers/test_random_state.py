"""Tests for `random_state` acceptance via `numpy.random.Generator`.

Exercises the shared `rng_from_python` helper that backs the `Sampler`
constructor (and all other PyO3 entry points taking `random_state`).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
from sklearn.tree import DecisionTreeClassifier

from vassi.containers import CategoryConfig
from vassi.containers.dataset import AnnotatedDataset
from vassi.containers.group import AnnotatedGroup
from vassi.containers.protocols import SamplingFn, ensure_valid_classifier
from vassi.containers.sampling import KernelExtractor, Sampler
from vassi.containers.scoping.interaction_scope import AnyDyad


def _draw(sampler: Sampler) -> np.ndarray:
    """Standard sample draw used to compare RNG outcomes across seedings."""
    pool, _ = sampler.where(
        category=AnyDyad("a"),
        keypoint_key="keypoints",
    )
    indices, _ = sampler.subsample_indices_from(pool, 5)
    return indices


class TestGeneratorAccepted:
    """`numpy.random.Generator` is accepted regardless of bit generator."""

    def test_default_rng_zero_accepted(
        self, annotated_dyad_group_with_keypoints: AnnotatedGroup
    ) -> None:
        # The state of PCG64, the default, has 128 bits.
        sampler = Sampler(
            annotated_dyad_group_with_keypoints,
            random_state=np.random.default_rng(0),
        )
        assert isinstance(_draw(sampler), np.ndarray)

    @pytest.mark.parametrize(
        "make_bg",
        [
            pytest.param(lambda: np.random.PCG64(0), id="pcg64"),
            pytest.param(lambda: np.random.PCG64DXSM(0), id="pcg64dxsm"),
            pytest.param(lambda: np.random.MT19937(0), id="mt19937"),
            pytest.param(lambda: np.random.Philox(0), id="philox"),
            pytest.param(lambda: np.random.SFC64(0), id="sfc64"),
        ],
    )
    def test_all_numpy_bit_generators_accepted(
        self,
        annotated_dyad_group_with_keypoints: AnnotatedGroup,
        make_bg: Callable[[], np.random.BitGenerator],
    ) -> None:
        # `random_raw()` is part of the BitGenerator ABC, so every NumPy
        # bit generator works uniformly through the new code path.
        gen = np.random.Generator(make_bg())
        sampler = Sampler(annotated_dyad_group_with_keypoints, random_state=gen)
        assert isinstance(_draw(sampler), np.ndarray)


class TestGeneratorDeterminism:
    """Two same-seed `Generator`s produce identical samples."""

    def test_two_default_rng_same_seed_produce_identical_samples(
        self, annotated_dyad_group_with_keypoints: AnnotatedGroup
    ) -> None:
        s1 = Sampler(
            annotated_dyad_group_with_keypoints,
            random_state=np.random.default_rng(123),
        )
        s2 = Sampler(
            annotated_dyad_group_with_keypoints,
            random_state=np.random.default_rng(123),
        )
        np.testing.assert_array_equal(_draw(s1), _draw(s2))

    def test_two_mt19937_same_seed_produce_identical_samples(
        self, annotated_dyad_group_with_keypoints: AnnotatedGroup
    ) -> None:
        # Determinism contract holds for non-PCG bit generators too.
        s1 = Sampler(
            annotated_dyad_group_with_keypoints,
            random_state=np.random.Generator(np.random.MT19937(7)),
        )
        s2 = Sampler(
            annotated_dyad_group_with_keypoints,
            random_state=np.random.Generator(np.random.MT19937(7)),
        )
        np.testing.assert_array_equal(_draw(s1), _draw(s2))

    def test_k_fold_predict_draws_the_same_seeds_from_two_generators(
        self,
        annotated: AnnotatedDataset,
        keypoint_extractor_and_sampling_fn: tuple[
            KernelExtractor,
            SamplingFn[AnnotatedDataset, KernelExtractor, CategoryConfig],
        ],
    ) -> None:
        extractor, sampling_fn = keypoint_extractor_and_sampling_fn

        def fold_seeds(seed: int) -> list[int | None]:
            seeds: list[int | None] = []

            def draw(
                train: AnnotatedDataset,
                extractor: KernelExtractor,
                /,
                *,
                random_state: int | None = None,
            ) -> tuple[
                np.ndarray[tuple[int, int], np.dtype[np.float64]],
                np.ndarray[tuple[int], np.dtype[np.uint8]],
                CategoryConfig,
            ]:
                seeds.append(random_state)
                return sampling_fn(train, extractor, random_state=random_state)

            _ = annotated.k_fold_predict(
                2,
                ensure_valid_classifier(DecisionTreeClassifier(random_state=0)),
                extractor,
                draw,
                random_state=np.random.default_rng(seed),
            )
            return seeds

        assert fold_seeds(3) == fold_seeds(3)
        assert fold_seeds(3) != fold_seeds(4)


class TestNonEquivalence:
    """`int N` and `default_rng(N)` seed via different paths and must not collide."""

    def test_int_seed_and_default_rng_with_same_int_produce_different_samples(
        self, annotated_dyad_group_with_keypoints: AnnotatedGroup
    ) -> None:
        # `int N` -> StdRng::seed_from_u64(N).
        # `default_rng(N)` -> StdRng seeded from its first `random_raw()` u64.
        from_int = Sampler(annotated_dyad_group_with_keypoints, random_state=42)
        from_gen = Sampler(
            annotated_dyad_group_with_keypoints,
            random_state=np.random.default_rng(42),
        )
        assert not np.array_equal(_draw(from_int), _draw(from_gen))


class TestOtherSeeds:
    """`int`, `None` and values of another type."""

    def test_int_seed_works(
        self, annotated_dyad_group_with_keypoints: AnnotatedGroup
    ) -> None:
        sampler = Sampler(annotated_dyad_group_with_keypoints, random_state=42)
        assert isinstance(_draw(sampler), np.ndarray)

    def test_none_random_state_works(
        self, annotated_dyad_group_with_keypoints: AnnotatedGroup
    ) -> None:
        sampler = Sampler(annotated_dyad_group_with_keypoints, random_state=None)
        assert isinstance(_draw(sampler), np.ndarray)

    def test_omitted_random_state_works(
        self, annotated_dyad_group_with_keypoints: AnnotatedGroup
    ) -> None:
        sampler = Sampler(annotated_dyad_group_with_keypoints)
        assert isinstance(_draw(sampler), np.ndarray)

    def test_string_random_state_raises_typeerror(
        self, annotated_dyad_group_with_keypoints: AnnotatedGroup
    ) -> None:
        with pytest.raises(
            TypeError,
            match=(
                "^random_state must be an int, None or a numpy.random.Generator,"
                " got 'not-a-seed'$"
            ),
        ):
            _ = Sampler(
                annotated_dyad_group_with_keypoints,
                random_state="not-a-seed",  # pyright: ignore[reportArgumentType]
            )
