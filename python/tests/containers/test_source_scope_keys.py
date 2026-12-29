"""Tests of the keys of a source_scope.

`KernelExtractor` stores source-scope keys unencoded and resolves them
against the container's id dtype at use time (predict / sample). This
lets `str` keys work against categorical-id containers and surfaces key
type mismatches as `TypeError` at use time rather than silently failing.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
from sklearn.tree import DecisionTreeClassifier

from tests._columns import make_quantized_with_keypoints
from vassi.columnar_store.dtype import CategoricalDType
from vassi.containers import CategoryConfig
from vassi.containers.dataset import Dataset
from vassi.containers.dyad import Dyad
from vassi.containers.group import Group
from vassi.containers.individual import Individual
from vassi.containers.protocols import Classifier, ensure_valid_classifier
from vassi.containers.sampling import KernelExtractor, Sampler
from vassi.containers.scoping import selection_scope, source_scope
from vassi.postural_features import concatenate
from vassi.postural_features.expressions.static import StaticScalar
from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.kernel import Kernel
from vassi.trajectory.trajectory import QuantizedTrajectoryView

_Array3 = np.ndarray[tuple[int, int, int], np.dtype[np.float64]]


def _two_source_kernel() -> Kernel:
    """Kernel consuming a "pose" actor source and an "extra" additional source."""
    pose = Point("pose", 1).flatten()
    extra = Point("extra", 1).flatten()
    compiled = concatenate([pose, extra]).compile()
    assert isinstance(compiled, Kernel)
    return compiled


def _extra_array(n: int, base: float) -> _Array3:
    """3-D (n, 1, 2) source array with a constant offset."""
    arr = np.zeros((n, 1, 2), dtype=np.float64)
    for t in range(n):
        arr[t, 0, 0] = base
        arr[t, 0, 1] = base + t
    return arr


def _individual_keypoint_traj(n: int = 10) -> QuantizedTrajectoryView:
    return make_quantized_with_keypoints(
        [float(i) for i in range(1, n + 1)],
        [(float(i), 0.0) for i in range(n)],
    )


def _build_group(
    actor_dtype: type[int] | CategoricalDType, keys: list[int] | list[str]
) -> Group:
    trajs = {k: _individual_keypoint_traj() for k in keys}
    return Group.from_trajectories(
        trajs, actor_dtype=actor_dtype, element_type="individual"
    )


def _build_dyad_group(
    actor_dtype: type[int] | CategoricalDType, keys: list[int] | list[str]
) -> Group:
    trajs = {k: _individual_keypoint_traj() for k in keys}
    return Group.from_trajectories(trajs, actor_dtype=actor_dtype, element_type="dyad")


def _build_dataset(
    group_dtype: type[int] | CategoricalDType,
    actor_dtype: type[int] | CategoricalDType,
    group_keys: list[int] | list[str],
    actor_keys: list[int] | list[str],
) -> Dataset:
    """Dataset of individuals holding the same actors in every group.

    Each actor gets a 10-sample keypoint trajectory.
    """
    trajectories: dict[int | str, dict[int | str, QuantizedTrajectoryView]] = {
        g: {a: _individual_keypoint_traj() for a in actor_keys} for g in group_keys
    }
    return Dataset.from_trajectories(
        trajectories,
        group_dtype=group_dtype,
        actor_dtype=actor_dtype,
        element_type="individual",
    )


def _dyad_kernel() -> Kernel:
    """Kernel consuming actor_pose, recipient_pose, and extra sources."""
    actor_pose = Point("actor_pose", 1).flatten()
    recipient_pose = Point("recipient_pose", 1).flatten()
    extra = Point("extra", 1).flatten()
    compiled = concatenate([actor_pose, recipient_pose, extra]).compile()
    assert isinstance(compiled, Kernel)
    return compiled


def _fitted_model(num_features: int) -> Classifier:
    """A trivially-fitted classifier accepting `num_features`-wide rows."""
    x = np.zeros((3, num_features), dtype=np.float64)
    y = np.array([0, 1, 2], dtype=np.int64)
    model = DecisionTreeClassifier(random_state=0).fit(x, y)
    return ensure_valid_classifier(model)


# ---------------------------------------------------------------------------
# str-keyed scopes against a categorical-id container
# ---------------------------------------------------------------------------


class TestStrKeyedScopesCategoricalContainer:
    def test_actor_scope_str_keys_sample(self) -> None:
        group = _build_group(CategoricalDType(["a1", "a2"]), ["a1", "a2"])
        kernel = _two_source_kernel()
        extractor = KernelExtractor(
            kernel,
            {"keypoints": "pose"},
            additional_sources={
                "extra": source_scope.Actor(
                    {"a1": _extra_array(10, 100.0), "a2": _extra_array(10, 200.0)}
                )
            },
        )
        # Reaching extraction at all proves str keys encoded against the
        # categorical dtype and matched the container ids.
        sampler = Sampler(group, random_state=0)
        x, _ = sampler.sample(1.0, extractor)
        assert x.shape[1] == extractor.num_features
        assert x.shape[0] > 0


class TestIntKeyedScopesI64Container:
    def test_actor_scope_int_keys_sample(self) -> None:
        group = _build_group(int, [1, 2])
        kernel = _two_source_kernel()
        extractor = KernelExtractor(
            kernel,
            {"keypoints": "pose"},
            additional_sources={
                "extra": source_scope.Actor(
                    {1: _extra_array(10, 100.0), 2: _extra_array(10, 200.0)}
                )
            },
        )
        sampler = Sampler(group, random_state=0)
        x, _ = sampler.sample(1.0, extractor)
        assert x.shape[1] == extractor.num_features
        assert x.shape[0] > 0


# ---------------------------------------------------------------------------
# Key type mismatches surface as TypeError at use time
# ---------------------------------------------------------------------------


class TestKeyTypeMismatch:
    def test_str_keys_against_i64_container_raises(self) -> None:
        group = _build_group(int, [1, 2])
        kernel = _two_source_kernel()
        extractor = KernelExtractor(
            kernel,
            {"keypoints": "pose"},
            additional_sources={
                "extra": source_scope.Actor(
                    {"1": _extra_array(10, 100.0), "2": _extra_array(10, 200.0)}
                )
            },
        )
        sampler = Sampler(group, random_state=0)
        expected = "source 'extra': '1' is no actor id; the actor ids are integers$"
        with pytest.raises(TypeError, match=expected):
            _ = sampler.sample(1.0, extractor)

    def test_int_keys_against_categorical_container_raises(self) -> None:
        group = _build_group(CategoricalDType(["a1", "a2"]), ["a1", "a2"])
        kernel = _two_source_kernel()
        extractor = KernelExtractor(
            kernel,
            {"keypoints": "pose"},
            additional_sources={
                "extra": source_scope.Actor(
                    {1: _extra_array(10, 100.0), 2: _extra_array(10, 200.0)}
                )
            },
        )
        sampler = Sampler(group, random_state=0)
        expected = "source 'extra': 1 is no actor id; the actor ids are 'a1', 'a2'$"
        with pytest.raises(TypeError, match=expected):
            _ = sampler.sample(1.0, extractor)


# ---------------------------------------------------------------------------
# PerGroup scope against a non-Dataset container
# ---------------------------------------------------------------------------


def test_a_source_of_another_type_is_named() -> None:
    message = "^data for source 'extra' must be an array or a source_scope, got int$"
    with pytest.raises(TypeError, match=message):
        _ = KernelExtractor(
            _two_source_kernel(),
            {"keypoints": "pose"},
            additional_sources={"extra": 3},  # pyright: ignore[reportArgumentType]
        )


class TestPerGroupRequiresDataset:
    def test_group_scope_on_group_container_raises(self) -> None:
        group = _build_group(int, [1, 2])
        kernel = _two_source_kernel()
        extractor = KernelExtractor(
            kernel,
            {"keypoints": "pose"},
            additional_sources={
                "extra": source_scope.Group(
                    {
                        0: source_scope.Actor(
                            {1: _extra_array(10, 100.0), 2: _extra_array(10, 200.0)}
                        )
                    }
                )
            },
        )
        sampler = Sampler(group, random_state=0)
        message = (
            "^source_scope.Group of source 'extra' names groups, which only a Dataset "
            "has. For a Group, pass the scope inside it$"
        )
        with pytest.raises(ValueError, match=message):
            _ = sampler.sample(1.0, extractor)


# ---------------------------------------------------------------------------
# Scoped extractor rejected on standalone Individual / Dyad
# ---------------------------------------------------------------------------


NO_IDS = (
    "^source 'extra' has one array per id, but an Individual or Dyad that was created "
    "without a group has no ids. Pass one array for it, or use a Group or a Dataset$"
)


class TestScopedRejectedOnStandalone:
    def test_scoped_extractor_on_individual_predict_raises(
        self, category_config: CategoryConfig
    ) -> None:
        individual = Individual(_individual_keypoint_traj())
        kernel = _two_source_kernel()
        extractor = KernelExtractor(
            kernel,
            {"keypoints": "pose"},
            additional_sources={
                "extra": source_scope.Actor({1: _extra_array(10, 100.0)})
            },
        )
        model = _fitted_model(extractor.num_features)
        with pytest.raises(ValueError, match=NO_IDS):
            _ = individual.predict(model, extractor, category_config=category_config)

    def test_scoped_extractor_on_dyad_predict_raises(
        self, category_config: CategoryConfig
    ) -> None:
        dyad = Dyad(_individual_keypoint_traj(), _individual_keypoint_traj())
        actor_pose = Point("actor_pose", 1).flatten()
        recipient_pose = Point("recipient_pose", 1).flatten()
        extra = Point("extra", 1).flatten()
        kernel = concatenate([actor_pose, recipient_pose, extra]).compile()
        assert isinstance(kernel, Kernel)
        extractor = KernelExtractor(
            kernel,
            {"keypoints": "actor_pose"},
            recipient_sources={"keypoints": "recipient_pose"},
            additional_sources={
                "extra": source_scope.Actor({1: _extra_array(10, 100.0)})
            },
        )
        model = _fitted_model(extractor.num_features)
        with pytest.raises(ValueError, match=NO_IDS):
            _ = dyad.predict(model, extractor, category_config=category_config)


#: One array per actor of a group with the ids "a1" and "a2".
BY_ACTOR = source_scope.Actor(
    {"a1": _extra_array(10, 100.0), "a2": _extra_array(10, 200.0)}
)


class TestScopedOnElementsOfAGroup:
    """An element of a group has the ids of the group."""

    @staticmethod
    def _predicted(
        element: Individual | Dyad,
        scope: source_scope.Actor[_Array3] | source_scope.Group[_Array3],
        category_config: CategoryConfig,
    ) -> set[int]:
        """The categories of a model that splits by the array of the actor."""
        additional = {"extra": scope}
        if isinstance(element, Individual):
            extractor = KernelExtractor(
                _two_source_kernel(),
                {"keypoints": "pose"},
                additional_sources=additional,
            )
        else:
            extractor = KernelExtractor(
                _dyad_kernel(),
                {"keypoints": "actor_pose"},
                recipient_sources={"keypoints": "recipient_pose"},
                additional_sources=additional,
            )
        rows = np.zeros((3, extractor.num_features))
        rows[:, -2] = [100.0, 200.0, 300.0]
        tree = DecisionTreeClassifier(random_state=0).fit(rows, np.arange(3))
        model = ensure_valid_classifier(tree)
        predicted = element.predict(model, extractor, category_config=category_config)
        return set(predicted.y_proba.argmax(axis=1).tolist())

    @pytest.mark.parametrize("build", [_build_group, _build_dyad_group])
    def test_reads_the_array_of_its_actor(
        self, build: Callable[..., Group], category_config: CategoryConfig
    ) -> None:
        group = build(CategoricalDType(["a1", "a2"]), ["a1", "a2"])
        for (_, element), expected in zip(group, [0, 1], strict=True):
            predicted = self._predicted(element, BY_ACTOR, category_config)
            assert predicted == {expected}

    @pytest.mark.parametrize("build", [_build_group, _build_dyad_group])
    def test_has_no_group_id(
        self, build: Callable[..., Group], category_config: CategoryConfig
    ) -> None:
        group = build(CategoricalDType(["a1", "a2"]), ["a1", "a2"])
        scope = source_scope.Group({0: BY_ACTOR})
        message = "^source_scope.Group of source 'extra' names groups, which only a "
        for _, element in group:
            with pytest.raises(ValueError, match=message):
                _ = self._predicted(element, scope, category_config)


class TestRecipientExtractorRejectedOnStandalone:
    def test_dyad_extractor_on_individual_predict_raises(
        self, category_config: CategoryConfig
    ) -> None:
        individual = Individual(_individual_keypoint_traj())
        actor_pose = Point("actor_pose", 1).flatten()
        recipient_pose = Point("recipient_pose", 1).flatten()
        kernel = concatenate([actor_pose, recipient_pose]).compile()
        assert isinstance(kernel, Kernel)
        extractor = KernelExtractor(
            kernel,
            {"keypoints": "actor_pose"},
            recipient_sources={"keypoints": "recipient_pose"},
        )
        model = _fitted_model(extractor.num_features)
        message = (
            "^the extractor reads the recipient source 'recipient_pose', but "
            "individuals have no recipient. Use it on dyads or in a "
            "NeighborExtractor, or use a kernel without this source$"
        )
        with pytest.raises(ValueError, match=message):
            _ = individual.predict(model, extractor, category_config=category_config)


# ---------------------------------------------------------------------------
# Flat extractor still works on standalone Individual / Dyad
# ---------------------------------------------------------------------------


class TestFlatExtractorOnStandalone:
    def test_flat_global_source_on_individual_predict(
        self, category_config: CategoryConfig
    ) -> None:
        individual = Individual(_individual_keypoint_traj())
        kernel = _two_source_kernel()
        extractor = KernelExtractor(
            kernel,
            {"keypoints": "pose"},
            additional_sources={"extra": source_scope.Global(_extra_array(10, 0.0))},
        )
        model = _fitted_model(extractor.num_features)
        predicted = individual.predict(
            model, extractor, category_config=category_config
        )
        assert predicted is not None

    def test_flat_global_source_on_dyad_predict(
        self, category_config: CategoryConfig
    ) -> None:
        dyad = Dyad(_individual_keypoint_traj(), _individual_keypoint_traj())
        actor_pose = Point("actor_pose", 1).flatten()
        recipient_pose = Point("recipient_pose", 1).flatten()
        extra = Point("extra", 1).flatten()
        kernel = concatenate([actor_pose, recipient_pose, extra]).compile()
        assert isinstance(kernel, Kernel)
        extractor = KernelExtractor(
            kernel,
            {"keypoints": "actor_pose"},
            recipient_sources={"keypoints": "recipient_pose"},
            additional_sources={"extra": source_scope.Global(_extra_array(10, 0.0))},
        )
        model = _fitted_model(extractor.num_features)
        predicted = dyad.predict(model, extractor, category_config=category_config)
        assert predicted is not None


# ---------------------------------------------------------------------------
# Dyad-scoped and Group-scoped success cases
# ---------------------------------------------------------------------------


class TestDyadScopeStrKeysCategoricalContainer:
    def test_dyad_scope_str_keys_sample(self) -> None:
        """source_scope.Dyad with str keys resolves correctly against a
        categorical-id dyad Group."""
        group = _build_dyad_group(CategoricalDType(["d1", "d2"]), ["d1", "d2"])
        kernel = _dyad_kernel()
        extractor = KernelExtractor(
            kernel,
            {"keypoints": "actor_pose"},
            recipient_sources={"keypoints": "recipient_pose"},
            additional_sources={
                "extra": source_scope.Dyad(
                    {
                        ("d1", "d2"): _extra_array(10, 100.0),
                        ("d2", "d1"): _extra_array(10, 200.0),
                    }
                )
            },
        )
        sampler = Sampler(group, random_state=0)
        x, _ = sampler.sample(1.0, extractor)
        # Reaching here proves str keys encoded against the categorical dtype.
        assert x.shape[1] == extractor.num_features
        assert x.shape[0] > 0


class TestGroupScopeStrKeysCategoricalDataset:
    def test_group_scope_str_keys_sample(self) -> None:
        """source_scope.Group with str group keys and nested Actor str keys
        resolves correctly against a categorical-id Dataset."""
        group_keys = ["g1", "g2"]
        actor_keys = ["a1", "a2"]
        dataset = _build_dataset(
            CategoricalDType(group_keys),
            CategoricalDType(actor_keys),
            group_keys,
            actor_keys,
        )
        kernel = _two_source_kernel()
        extractor = KernelExtractor(
            kernel,
            {"keypoints": "pose"},
            additional_sources={
                "extra": source_scope.Group(
                    {
                        "g1": source_scope.Actor(
                            {
                                "a1": _extra_array(10, 100.0),
                                "a2": _extra_array(10, 200.0),
                            }
                        ),
                        "g2": source_scope.Actor(
                            {
                                "a1": _extra_array(10, 300.0),
                                "a2": _extra_array(10, 400.0),
                            }
                        ),
                    }
                )
            },
        )
        sampler = Sampler(dataset, random_state=0)
        x, _ = sampler.sample(1.0, extractor)
        # Reaching here proves both group and actor str keys encoded correctly.
        assert x.shape[1] == extractor.num_features
        assert x.shape[0] > 0


# ---------------------------------------------------------------------------
# Group-qualified subject keys
# ---------------------------------------------------------------------------


def _sampled(container: Dataset | Group, extractor: KernelExtractor) -> np.ndarray:
    x, _ = Sampler(container, random_state=0).sample(1.0, extractor)
    return x


def _extractor(scope: object) -> KernelExtractor:
    return KernelExtractor(
        _two_source_kernel(),
        {"keypoints": "pose"},
        additional_sources={"extra": scope},  # pyright: ignore[reportArgumentType]
    )


class TestGroupQualifiedKeys:
    def test_a_pair_key_tells_two_groups_apart_like_the_nested_form(self) -> None:
        dataset = _build_dataset(int, int, [10, 20], [6, 7])
        first, second, third, fourth = (
            _extra_array(10, base) for base in (100.0, 200.0, 300.0, 400.0)
        )
        qualified = _extractor(
            source_scope.Actor(
                {
                    (10, 6): first,
                    (10, 7): second,
                    (20, 6): third,
                    (20, 7): fourth,
                }
            )
        )
        nested = _extractor(
            source_scope.Group(
                {
                    10: source_scope.Actor({6: first, 7: second}),
                    20: source_scope.Actor({6: third, 7: fourth}),
                }
            )
        )
        bare = _extractor(source_scope.Actor({6: first, 7: second}))

        assert np.array_equal(_sampled(dataset, qualified), _sampled(dataset, nested))
        assert not np.array_equal(_sampled(dataset, qualified), _sampled(dataset, bare))

    def test_a_specific_actor_key_reads_as_the_pair_it_names(self) -> None:
        dataset = _build_dataset(int, int, [10, 20], [6, 7])
        first, second, third, fourth = (
            _extra_array(10, base) for base in (100.0, 200.0, 300.0, 400.0)
        )
        specific = _extractor(
            source_scope.Actor(
                {
                    selection_scope.SpecificActor(10, 6): first,
                    selection_scope.SpecificActor(10, 7): second,
                    selection_scope.SpecificActor(20, 6): third,
                    selection_scope.SpecificActor(20, 7): fourth,
                }
            )
        )
        paired = _extractor(
            source_scope.Actor(
                {
                    (10, 6): first,
                    (10, 7): second,
                    (20, 6): third,
                    (20, 7): fourth,
                }
            )
        )

        assert np.array_equal(_sampled(dataset, specific), _sampled(dataset, paired))

    def test_a_mapping_mixing_the_two_key_spellings_is_rejected(self) -> None:
        dataset = _build_dataset(int, int, [10, 20], [6, 7])
        mixed = _extractor(
            source_scope.Actor(
                {6: _extra_array(10, 100.0), (20, 7): _extra_array(10, 200.0)}
            )
        )

        with pytest.raises(TypeError) as raised:
            _ = _sampled(dataset, mixed)

        assert str(raised.value) == (
            "source_scope.Actor of source 'extra' has keys with and without a group,"
            " for example 6 without one. Write every key the same way"
        )

    def test_a_qualified_key_inside_a_group_is_rejected(self) -> None:
        dataset = _build_dataset(int, int, [10, 20], [6, 7])
        doubly_qualified = _extractor(
            source_scope.Group(
                {
                    10: source_scope.Actor({(10, 6): _extra_array(10, 100.0)}),
                    20: source_scope.Global(_extra_array(10, 200.0)),
                }
            )
        )

        with pytest.raises(TypeError) as raised:
            _ = _sampled(dataset, doubly_qualified)

        assert str(raised.value) == (
            "source_scope.Actor inside Group of source 'extra' takes actor ids"
            " without a group, got (10, 6). Pass the actor id alone"
        )

    def test_a_group_reads_a_bare_array_as_that_group_s_global(self) -> None:
        dataset = _build_dataset(int, int, [10, 20], [6, 7])
        first = _extra_array(10, 100.0)
        second = _extra_array(10, 200.0)
        bare_array = _extractor(source_scope.Group({10: first, 20: second}))
        wrapped = _extractor(
            source_scope.Group(
                {10: source_scope.Global(first), 20: source_scope.Global(second)}
            )
        )

        assert np.array_equal(_sampled(dataset, bare_array), _sampled(dataset, wrapped))

    def test_a_container_without_groups_refuses_a_qualified_key(self) -> None:
        group = _build_group(int, [1, 2])
        qualified = _extractor(source_scope.Actor({(0, 1): _extra_array(10, 100.0)}))

        with pytest.raises(TypeError) as raised:
            _ = _sampled(group, qualified)

        assert str(raised.value) == (
            "source_scope.Actor of source 'extra' takes actor ids without a group,"
            " got (0, 1). Pass the actor id alone"
        )


def _static_source_kernel() -> Kernel:
    """Kernel consuming a "pose" actor source and a "prior" static source."""
    pose = Point("pose", 1).flatten()
    prior = StaticScalar("prior", 1)
    compiled = concatenate([pose, prior]).compile()
    assert isinstance(compiled, Kernel)
    return compiled


def _static_extractor(scope: object) -> KernelExtractor:
    return KernelExtractor(
        _static_source_kernel(),
        {"keypoints": "pose"},
        static_sources={"prior": scope},  # pyright: ignore[reportArgumentType]
    )


class TestBareArrayAtTheTopLevel:
    def test_an_additional_source_array_reads_as_a_global(self) -> None:
        group = _build_group(int, [1, 2])
        array = _extra_array(10, 100.0)

        assert np.array_equal(
            _sampled(group, _extractor(array)),
            _sampled(group, _extractor(source_scope.Global(array))),
        )

    def test_a_static_source_array_reads_as_a_global(self) -> None:
        group = _build_group(int, [1, 2])
        array = np.array([7.0], dtype=np.float64)

        assert np.array_equal(
            _sampled(group, _static_extractor(array)),
            _sampled(group, _static_extractor(source_scope.Global(array))),
        )
