"""Shared fixtures of the tests of ``vassi.containers``."""

from collections import Counter
from collections.abc import Callable
from typing import Literal

import numpy as np
import pytest

from tests._columns import (
    build_dyad_annotations,
    encode_categorical_buffer,
    identity_column,
    make_quantized_with_keypoints,
)
from vassi.columnar_store.dtype import CategoricalDType
from vassi.columnar_store.store import ColumnBuffer, DataStore
from vassi.containers import CategoryConfig
from vassi.containers.dataset import AnnotatedDataset, Dataset
from vassi.containers.dyad import Dyad
from vassi.containers.group import AnnotatedGroup, Group
from vassi.containers.individual import Individual
from vassi.containers.protocols import SamplingFn
from vassi.containers.sampling import KernelExtractor, Sampler
from vassi.postural_features.expressions.temporal import Point
from vassi.tabular_intervals import QuantizedIntervalTable
from vassi.trajectory import Schema, TimestampTransform
from vassi.trajectory.trajectory import QuantizedTrajectoryView
from vassi.trajectory.view import TimestampedView


def make_quantized(
    timestamps: list[float],
    x_values: list[float],
) -> QuantizedTrajectoryView:
    """Build a QuantizedTrajectoryView from timestamps and x values."""
    config = (
        Schema()
        .column("t", float, None)
        .column("x", float, None)
        .with_timestamp_key("t")
    )
    store = (
        DataStore(config)
        .with_column("t", np.array(timestamps))
        .with_column("x", np.array(x_values))
    )
    ts_view = TimestampedView(store.as_view(), config)
    return ts_view.sort().as_trajectory().quantize()


def make_track(
    timestamps: list[float], *transforms: TimestampTransform
) -> QuantizedTrajectoryView:
    """A trajectory whose timestamps are mapped before it is quantized."""
    schema = Schema().column("t", float, None).with_timestamp_key("t")
    store = DataStore(schema).with_column("t", np.array(timestamps))
    view = TimestampedView(store.as_view(), schema)
    for transform in transforms:
        view = view.map_timestamps(transform)
    return view.sort().as_trajectory().quantize()


def make_trajectory_with_annotation(
    timestamps: list[float],
    codes: list[int],
    categories: list[str],
) -> QuantizedTrajectoryView:
    """Build a trajectory carrying a categorical 'annotation' column."""
    cat_dtype = CategoricalDType(categories)
    config = (
        Schema()
        .column("t", float, None)
        .column("x", float, None)
        .column("annotation", cat_dtype, None)
        .with_timestamp_key("t")
    )
    store = (
        DataStore(config)
        .with_column("t", np.array(timestamps))
        .with_column("x", np.array([t * 10.0 for t in timestamps]))
        .with_column("annotation", np.array(codes, dtype=np.uint8))
    )
    ts_view = TimestampedView(store.as_view(), config)
    return ts_view.sort().as_trajectory().quantize()


def make_proba_with_argmax(
    codes: list[int],
    n_categories: int,
) -> "np.ndarray[tuple[int, int], np.dtype[np.float64]]":
    """Build a probability matrix whose per-row argmax is `codes`.

    One row per entry in `codes`, each summing to 1.0 with a single dominant
    column, so `discretize()` reproduces `codes` exactly.
    """
    proba = np.full((len(codes), n_categories), 0.1)
    proba[np.arange(len(codes)), codes] = 0.8
    return proba / proba.sum(axis=1, keepdims=True)


def make_categorical_annotations(
    starts: list[int],
    stops: list[int],
    labels: list[str],
    categories: list[str],
) -> QuantizedIntervalTable:
    """Build a QuantizedIntervalTable with a categorical 'category' column."""
    buf = encode_categorical_buffer(labels, categories)
    table = QuantizedIntervalTable(
        np.array(starts, dtype=np.int64),
        np.array(stops, dtype=np.int64),
    )
    return table.with_column("category", buf.into_column())


def rows_by_category(table: QuantizedIntervalTable) -> dict[str, int]:
    """Count the rows of each category that occurs in a table of intervals."""
    dtype = table.dtype_for("category")
    assert isinstance(dtype, CategoricalDType)
    return dict(Counter(dtype.categories[code] for code in table.column("category")))


@pytest.fixture
def quantized_trajectory() -> QuantizedTrajectoryView:
    return make_quantized(
        [1.0, 2.0, 3.0, 4.0, 5.0],
        [10.0, 20.0, 30.0, 40.0, 50.0],
    )


@pytest.fixture
def category_config() -> CategoryConfig:
    return CategoryConfig(["bg", "a", "b"], "bg")


@pytest.fixture
def annotations() -> QuantizedIntervalTable:
    # The closed intervals [1,2] and [3,5] do not overlap.
    return make_categorical_annotations(
        starts=[1, 3],
        stops=[2, 5],
        labels=["a", "b"],
        categories=["bg", "a", "b"],
    )


@pytest.fixture
def individual(quantized_trajectory: QuantizedTrajectoryView) -> Individual:
    return Individual(quantized_trajectory)


@pytest.fixture
def dyad() -> Dyad:
    traj_a = make_quantized([1.0, 2.0, 3.0, 4.0, 5.0], [10.0, 20.0, 30.0, 40.0, 50.0])
    traj_b = make_quantized([1.0, 2.0, 3.0, 4.0, 5.0], [50.0, 40.0, 30.0, 20.0, 10.0])
    return Dyad(traj_a, traj_b)


@pytest.fixture
def annotated_dyad_group_with_keypoints() -> AnnotatedGroup:
    """Annotated dyad group with keypoint trajectories for sampler tests.

    Two actors (1, 2), 10 timestamps, xy keypoints per actor. Foreground
    intervals on timestamps [2, 5] and [7, 9] give enough eligible draws for
    both the where filter (>=10 matches for AnyDyad("a")) and for the
    subsample_foreground_with_other method across ranks 0 and 1.
    """
    category_config = CategoryConfig(categories=["bg", "a"], background="bg")
    group = make_raw_dyad_group()
    annotations = build_dyad_annotations(
        rows=[
            (1, 2, 2, 5, "a"),
            (2, 1, 2, 5, "a"),
            (1, 2, 7, 9, "a"),
            (2, 1, 7, 9, "a"),
        ],
        categories=["bg", "a"],
    )
    return group.with_annotations(annotations, category_config=category_config)


@pytest.fixture
def annotated_three_actor_dyad_group_with_keypoints() -> AnnotatedGroup:
    """Annotated three-actor dyad group with directed foreground intervals.

    Three actors (1, 2, 3) placed at distinct x positions so the
    neighbor-rank order is stable across ranks 0 and 1. Each actor
    performs an ``"a"`` interval directed at the next actor cyclically
    (1->2, 2->3, 3->1) on timestamps [2, 5] and [7, 9]. Because each
    interval names a recipient, every actor's other dyad is a directed
    negative, the structure ``subsample_foreground_with_other`` surfaces
    and that the two-actor fixture cannot express.
    """
    category_config = CategoryConfig(categories=["bg", "a"], background="bg")
    positions = {1: 0.0, 2: 1.0, 3: 3.0}
    trajs: dict[int | str, QuantizedTrajectoryView] = {
        actor: make_quantized_with_keypoints(
            [float(i) for i in range(1, 11)],
            [(x, 0.0) for _ in range(10)],
        )
        for actor, x in positions.items()
    }
    group = Group.from_trajectories(trajs, actor_dtype=int, element_type="dyad")
    targets = {1: 2, 2: 3, 3: 1}
    rows: list[tuple[int | str, int | str, int, int, str]] = []
    for actor, recipient in targets.items():
        rows.append((actor, recipient, 2, 5, "a"))
        rows.append((actor, recipient, 7, 9, "a"))
    annotations = build_dyad_annotations(rows=rows, categories=["bg", "a"])
    return group.with_annotations(annotations, category_config=category_config)


@pytest.fixture
def annotated_group_with_an_untracked_actor() -> AnnotatedGroup:
    """Annotated three-actor dyad group where actor 3 has no keypoints.

    Actors 1 and 2 sit 5.0 apart at every timestamp, while actor 3's
    keypoints are not-a-number throughout, so every distance involving it
    is unknown. Actor 1 therefore has one observed partner and one
    unobserved partner, and actor 3 has none observed, which is the pair
    of cases the neighbor-ranking accessors pad. Intervals follow the same
    cyclic directed layout as the tracked three-actor fixture.
    """
    category_config = CategoryConfig(categories=["bg", "a"], background="bg")
    positions = {1: 0.0, 2: 5.0}
    trajs: dict[int | str, QuantizedTrajectoryView] = {
        actor: make_quantized_with_keypoints(
            [float(i) for i in range(1, 11)],
            [(x, 0.0) for _ in range(10)],
        )
        for actor, x in positions.items()
    }
    trajs[3] = make_quantized_with_keypoints(
        [float(i) for i in range(1, 11)],
        [(float("nan"), float("nan")) for _ in range(10)],
    )
    group = Group.from_trajectories(trajs, actor_dtype=int, element_type="dyad")
    targets = {1: 2, 2: 3, 3: 1}
    rows: list[tuple[int | str, int | str, int, int, str]] = []
    for actor, recipient in targets.items():
        rows.append((actor, recipient, 2, 5, "a"))
        rows.append((actor, recipient, 7, 9, "a"))
    annotations = build_dyad_annotations(rows=rows, categories=["bg", "a"])
    return group.with_annotations(annotations, category_config=category_config)


@pytest.fixture
def annotated_group_with_equidistant_actors() -> AnnotatedGroup:
    """Annotated four-actor dyad group with two actors tied for nearest.

    Actors sit on a line at x = 0, 5, -5 and 20, so actors 2 and 3 are both
    5.0 from actor 1 while actor 4 is 20.0 away. Rank counts the strictly
    closer partners, so actor 1 ranks its partners 0, 0 and 2, leaving rank
    1 unused, while the nearest accessor gives the tied pair consecutive
    slots. Intervals follow the same cyclic directed layout as the tracked
    three-actor fixture.
    """
    category_config = CategoryConfig(categories=["bg", "a"], background="bg")
    positions = {1: 0.0, 2: 5.0, 3: -5.0, 4: 20.0}
    trajs: dict[int | str, QuantizedTrajectoryView] = {
        actor: make_quantized_with_keypoints(
            [float(i) for i in range(1, 11)],
            [(x, 0.0) for _ in range(10)],
        )
        for actor, x in positions.items()
    }
    group = Group.from_trajectories(trajs, actor_dtype=int, element_type="dyad")
    targets = {1: 2, 2: 3, 3: 4, 4: 1}
    rows: list[tuple[int | str, int | str, int, int, str]] = []
    for actor, recipient in targets.items():
        rows.append((actor, recipient, 2, 5, "a"))
        rows.append((actor, recipient, 7, 9, "a"))
    annotations = build_dyad_annotations(rows=rows, categories=["bg", "a"])
    return group.with_annotations(annotations, category_config=category_config)


@pytest.fixture
def annotated_three_actor_dataset_with_named_groups() -> AnnotatedDataset:
    """Three-actor dataset with two named groups and directed foreground intervals.

    Like :func:`annotated_dyad_dataset_with_named_groups` but with three
    actors per group so ``subsample_foreground_with_other`` finds a
    non-empty directed-negative pool. Each actor performs an ``"a"`` interval
    directed at the next actor cyclically (alice->bob, bob->carol,
    carol->alice) in each session.
    """
    category_config = CategoryConfig(categories=["bg", "a"], background="bg")
    group_dtype = CategoricalDType(["session_a", "session_b"])
    actor_dtype = CategoricalDType(["alice", "bob", "carol"])
    positions = {"alice": 0.0, "bob": 1.0, "carol": 3.0}

    def _make_group_trajs() -> dict[int | str, QuantizedTrajectoryView]:
        return {
            actor: make_quantized_with_keypoints(
                [float(i) for i in range(1, 11)],
                [(x, 0.0) for _ in range(10)],
            )
            for actor, x in positions.items()
        }

    trajectories: dict[int | str, dict[int | str, QuantizedTrajectoryView]] = {
        "session_a": _make_group_trajs(),
        "session_b": _make_group_trajs(),
    }
    dataset = Dataset.from_trajectories(
        trajectories,
        group_dtype=group_dtype,
        actor_dtype=actor_dtype,
        element_type="dyad",
    )
    targets = {"alice": "bob", "bob": "carol", "carol": "alice"}
    rows: list[tuple[int | str, int | str, int, int, str]] = []
    groups: list[int | str] = []
    for g in ("session_a", "session_b"):
        for actor, recipient in targets.items():
            rows.append((actor, recipient, 2, 5, "a"))
            groups.append(g)
            rows.append((actor, recipient, 7, 9, "a"))
            groups.append(g)
    annotations = build_dyad_annotations(
        rows=rows,
        categories=["bg", "a"],
        group_values=groups,
    )
    return dataset.with_annotations(annotations, category_config=category_config)


def make_alice_and_bob() -> dict[int | str, QuantizedTrajectoryView]:
    """Two actors that move along different axes for ten timestamps."""
    return {
        "alice": make_quantized_with_keypoints(
            [float(i) for i in range(1, 11)],
            [(float(i), 0.0) for i in range(10)],
        ),
        "bob": make_quantized_with_keypoints(
            [float(i) for i in range(1, 11)],
            [(0.0, float(i)) for i in range(10)],
        ),
    }


@pytest.fixture
def annotated_dyad_dataset_with_named_groups() -> AnnotatedDataset:
    """Dataset with two named groups (categorical group dtype) and dyad actors.

    Used to prove that dataset-level DM maps are keyed by the decoded group
    name, and that `PyDistanceMatrix.individuals` decodes categorical actor
    codes.
    """
    category_config = CategoryConfig(categories=["bg", "a"], background="bg")
    group_dtype = CategoricalDType(["session_a", "session_b"])
    actor_dtype = CategoricalDType(["alice", "bob"])

    trajectories: dict[int | str, dict[int | str, QuantizedTrajectoryView]] = {
        "session_a": make_alice_and_bob(),
        "session_b": make_alice_and_bob(),
    }
    dataset = Dataset.from_trajectories(
        trajectories,
        group_dtype=group_dtype,
        actor_dtype=actor_dtype,
        element_type="dyad",
    )
    rows: list[tuple[int | str, int | str, int, int, str]] = []
    groups: list[int | str] = []
    for g in ("session_a", "session_b"):
        for a, r in (("alice", "bob"), ("bob", "alice")):
            rows.append((a, r, 2, 5, "a"))
            groups.append(g)
            rows.append((a, r, 7, 9, "a"))
            groups.append(g)
    annotations = build_dyad_annotations(
        rows=rows,
        categories=["bg", "a"],
        group_values=groups,
    )
    return dataset.with_annotations(annotations, category_config=category_config)


@pytest.fixture
def annotated_dataset_unsorted_categories() -> AnnotatedDataset:
    """Dataset whose categories are declared in a non-alphabetical order.

    Categories are ``["groom", "background", "chase"]``: neither ascending
    nor descending sorting reproduces that order, and the background sits in
    the middle rather than at an end. A config derived by sampling every
    category therefore only matches the source order if the derivation
    preserves it.

    Two named groups of two actors each. In every group ``alice`` grooms
    ``bob`` and ``bob`` chases ``alice`` over timestamps [2, 5] and [7, 9],
    which leaves each dyad with both foreground and background rows.
    """
    categories = ["groom", "background", "chase"]
    category_config = CategoryConfig(categories=categories, background="background")
    group_dtype = CategoricalDType(["session_a", "session_b"])
    actor_dtype = CategoricalDType(["alice", "bob"])

    trajectories: dict[int | str, dict[int | str, QuantizedTrajectoryView]] = {
        "session_a": make_alice_and_bob(),
        "session_b": make_alice_and_bob(),
    }
    dataset = Dataset.from_trajectories(
        trajectories,
        group_dtype=group_dtype,
        actor_dtype=actor_dtype,
        element_type="dyad",
    )
    rows: list[tuple[int | str, int | str, int, int, str]] = []
    groups: list[int | str] = []
    for group_name in ("session_a", "session_b"):
        for actor, recipient, label in (
            ("alice", "bob", "groom"),
            ("bob", "alice", "chase"),
        ):
            rows.append((actor, recipient, 2, 5, label))
            groups.append(group_name)
            rows.append((actor, recipient, 7, 9, label))
            groups.append(group_name)
    annotations = build_dyad_annotations(
        rows=rows,
        categories=categories,
        group_values=groups,
    )
    return dataset.with_annotations(annotations, category_config=category_config)


def _build_individual_annotations(
    rows: list[tuple[int | str, int, int, str]],
    categories: list[str],
) -> QuantizedIntervalTable:
    """Build an individual-scoped annotations table.

    Each row is (actor, start, stop, category). Returns a sorted
    `QuantizedIntervalTable` with columns (start, stop, category, actor).
    Mirrors `build_dyad_annotations` but with one identity column instead
    of two.
    """
    actors = [r[0] for r in rows]
    starts = [r[1] for r in rows]
    stops = [r[2] for r in rows]
    labels = [r[3] for r in rows]

    cat_buf = encode_categorical_buffer(labels, categories)

    table = QuantizedIntervalTable(
        np.array(starts, dtype=np.int64),
        np.array(stops, dtype=np.int64),
    )
    table = table.with_column("category", cat_buf.into_column())
    table = table.with_column("actor", identity_column(actors))
    return table.sort(["actor"])


def make_quantized_with_keypoints_and_identity(
    timestamps: list[float],
    xy_values: list[tuple[float, float]],
    identity_values: list[int],
) -> QuantizedTrajectoryView:
    """Build a trajectory with 't', 'keypoints' (F64 3-D), and 'identity' (I64) columns.

    Used to trigger TypeMismatch when the extractor maps the I64 column as F64.
    """
    config = (
        Schema()
        .column("t", float, None)
        .column("keypoints", float, (1, 2))
        .column("identity", int, None)
        .with_timestamp_key("t")
    )
    kp_data = np.array(xy_values, dtype=np.float64).reshape(len(timestamps), 1, 2)
    store = (
        DataStore(config)
        .with_column("t", np.array(timestamps))
        .with_column("keypoints", kp_data)
        .with_column("identity", np.array(identity_values, dtype=np.int64))
    )
    ts_view = TimestampedView(store.as_view(), config)
    return ts_view.sort().as_trajectory().quantize()


@pytest.fixture
def annotated_individual_group_with_i64_column() -> AnnotatedGroup:
    """Annotated Group[Individual] where each trajectory has a 'keypoints' (F64 3-D)
    column and an 'identity' (I64 scalar) column.

    Used to test that pointing actor_sources at an I64 column raises TypeError
    (TypeMismatch path).
    """
    trajs: dict[int | str, QuantizedTrajectoryView] = {
        1: make_quantized_with_keypoints_and_identity(
            [float(i) for i in range(1, 11)],
            [(float(i), 0.0) for i in range(10)],
            list(range(10)),
        ),
        2: make_quantized_with_keypoints_and_identity(
            [float(i) for i in range(11, 21)],
            [(0.0, float(i)) for i in range(10)],
            list(range(10)),
        ),
    }
    group = Group.from_trajectories(trajs, actor_dtype=int, element_type="individual")
    category_config = CategoryConfig(categories=["bg", "a"], background="bg")
    annotations = _build_individual_annotations(
        rows=[
            (1, 2, 5, "a"),
            (2, 12, 15, "a"),
        ],
        categories=["bg", "a"],
    )
    return group.with_annotations(annotations, category_config=category_config)


def keypoint_grid(
    rows: int, points: int
) -> "np.ndarray[tuple[int, int, int], np.dtype[np.float64]]":
    """Keypoint array whose keypoint ``k`` of row ``i`` holds ``(k, i)``.

    A feature extracted from it names both the keypoint it was selected from
    and the row it came from.
    """
    return np.array(
        [[[float(k), float(i)] for k in range(points)] for i in range(rows)],
        dtype=np.float64,
    )


def make_quantized_with_scalar_columns(
    timestamps: list[float],
    xy_values: list[tuple[float, float]],
) -> QuantizedTrajectoryView:
    """Build a trajectory carrying one column of each temporal source shape.

    Alongside 't', the trajectory holds 'keypoints' of shape ``(T, 1, 2)``,
    'speeds' of shape ``(T, 1)``, 'triples' of shape ``(T, 3)``, 'pose' of shape
    ``(T, 7, 2)``, and 'padded' of shape ``(T, 1, 1)``. Row ``i`` of 'speeds'
    holds ``100.0 + i`` and row ``i`` of 'padded' holds ``i``, so an extracted
    feature value names the row it came from. 'triples' carries three values per
    timestamp, more points than a kernel reading a single one accepts. 'pose' is
    a seven-keypoint `keypoint_grid`.
    """
    n = len(timestamps)
    config = (
        Schema()
        .column("t", float, None)
        .column("keypoints", float, (1, 2))
        .column("speeds", float, (1,))
        .column("triples", float, (3,))
        .column("pose", float, (7, 2))
        .column("padded", float, (1, 1))
        .with_timestamp_key("t")
    )
    store = (
        DataStore(config)
        .with_column("t", np.array(timestamps))
        .with_column(
            "keypoints", np.array(xy_values, dtype=np.float64).reshape(n, 1, 2)
        )
        .with_column(
            "speeds", np.array([[100.0 + i] for i in range(n)], dtype=np.float64)
        )
        .with_column(
            "triples",
            np.array([[float(i)] * 3 for i in range(n)], dtype=np.float64),
        )
        .with_column("pose", keypoint_grid(n, 7))
        .with_column(
            "padded", np.array([[[float(i)]] for i in range(n)], dtype=np.float64)
        )
    )
    ts_view = TimestampedView(store.as_view(), config)
    return ts_view.sort().as_trajectory().quantize()


_TrajectoryFactory = Callable[
    [list[float], list[tuple[float, float]]], QuantizedTrajectoryView
]


def _annotated_individual_group(
    make_trajectory: _TrajectoryFactory,
) -> AnnotatedGroup:
    """Two-actor annotated Group[Individual] over trajectories from `make_trajectory`.

    Mirrors `annotated_dyad_group_with_keypoints`. The two actors span
    non-overlapping timestamp ranges, so the concatenated annotation table stays
    globally sorted, which annotation joining requires. Each actor carries one
    foreground interval.
    """
    trajs: dict[int | str, QuantizedTrajectoryView] = {
        1: make_trajectory(
            [float(i) for i in range(1, 11)],
            [(float(i), 0.0) for i in range(10)],
        ),
        2: make_trajectory(
            [float(i) for i in range(11, 21)],
            [(0.0, float(i)) for i in range(10)],
        ),
    }
    group = Group.from_trajectories(trajs, actor_dtype=int, element_type="individual")
    category_config = CategoryConfig(categories=["bg", "a"], background="bg")
    annotations = _build_individual_annotations(
        rows=[
            (1, 2, 5, "a"),
            (2, 12, 15, "a"),
        ],
        categories=["bg", "a"],
    )
    return group.with_annotations(annotations, category_config=category_config)


@pytest.fixture
def annotated_individual_group_with_keypoints() -> AnnotatedGroup:
    """Annotated Group[Individual] with keypoint trajectories."""
    return _annotated_individual_group(make_quantized_with_keypoints)


@pytest.fixture
def annotated_individual_group_with_scalar_columns() -> AnnotatedGroup:
    """Annotated Group[Individual] whose trajectories carry every column shape.

    Each trajectory holds 'keypoints' ``(T, 1, 2)``, 'speeds' ``(T, 1)``,
    'triples' ``(T, 3)``, 'pose' ``(T, 7, 2)``, and 'padded' ``(T, 1, 1)``: one
    group covers the accepted temporal shapes, the rejected one, and two columns
    carrying more points than a single-point read takes.
    """
    return _annotated_individual_group(make_quantized_with_scalar_columns)


def make_raw_dyad_group(
    make_trajectory: _TrajectoryFactory = make_quantized_with_keypoints,
) -> Group:
    """Two-actor raw Group[Dyad] over trajectories from `make_trajectory`.

    Actors 1 and 2 both span timestamps 1 through 10, actor 1 moving along x
    and actor 2 along y.
    """
    trajs: dict[int | str, QuantizedTrajectoryView] = {
        1: make_trajectory(
            [float(i) for i in range(1, 11)],
            [(float(i), 0.0) for i in range(10)],
        ),
        2: make_trajectory(
            [float(i) for i in range(1, 11)],
            [(0.0, float(i)) for i in range(10)],
        ),
    }
    return Group.from_trajectories(trajs, actor_dtype=int, element_type="dyad")


@pytest.fixture
def raw_dyad_group() -> Group:
    """Raw (unannotated) Group[Dyad] with keypoint trajectories."""
    return make_raw_dyad_group()


@pytest.fixture
def keypoint_extractor_and_sampling_fn() -> tuple[
    KernelExtractor, SamplingFn[AnnotatedDataset, KernelExtractor, CategoryConfig]
]:
    """A keypoint extractor and a sampling function drawing "a" against "b".

    The sampling function names its two container arguments `container` and
    `ext` on purpose: ``SamplingFn`` takes them positionally, so an
    implementation is free to name them for its own call site, and the
    different names here are what pins that freedom.
    """
    extractor = KernelExtractor(
        Point("actor", 1).flatten().compile(), {"keypoints": "actor"}
    )

    def sampling_fn(
        container: AnnotatedDataset,
        ext: KernelExtractor,
        *,
        random_state: int | None = None,
    ) -> tuple[
        np.ndarray[tuple[int, int], np.dtype[np.float64]],
        np.ndarray[tuple[int], np.dtype[np.uint8]],
        CategoryConfig,
    ]:
        del random_state  # forwarded per fold; these tests draw the same rows
        (features, labels, config), _ = Sampler(
            container, random_state=0
        ).sample_by_categories({"a": 1.0, "b": 1.0}, ext, background="a")
        return (features, labels, config)

    return extractor, sampling_fn


@pytest.fixture
def annotated_with_scarce_b(category_config: CategoryConfig) -> AnnotatedDataset:
    """The two-group keypoint dataset whose "b" reaches only actors 0 and 1."""
    return make_annotated_two_group_keypoint_dataset(
        category_config, make_two_group_annotations_with_scarce_b()
    )


@pytest.fixture
def annotated_repeated_actors(category_config: CategoryConfig) -> AnnotatedDataset:
    """The two-group keypoint dataset holding actors 6 and 7 in both groups.

    A bare actor key cannot tell the two actors numbered 6 apart, so this is
    the dataset the group-qualified spellings are read against.
    """
    return make_two_group_keypoint_dataset(actor_ids=((6, 7), (6, 7))).with_annotations(
        make_two_group_annotations_with_background(actors=[6, 6, 7, 7, 6, 6, 7, 7]),
        category_config=category_config,
    )


@pytest.fixture
def annotated(category_config: CategoryConfig) -> AnnotatedDataset:
    """The two-group keypoint dataset in which every declared category appears.

    Every actor is annotated with all three declared categories, which
    ``k_fold_predict`` and a grouped k-fold require on both sides of every
    fold.
    """
    return make_annotated_two_group_keypoint_dataset(
        category_config, make_two_group_annotations_with_background()
    )


# Second-interval stops that leave each actor a timestamp for the background
# category.
_BACKGROUND_GAP_STOPS = [1, 4, 6, 9, 11, 14, 16, 19]


def make_two_group_annotations() -> QuantizedIntervalTable:
    """Annotations for a two-group, four-actor dataset spanning 20 timestamps.

    Each actor carries two intervals, alternating between the "a" and "b"
    categories, together covering every one of that actor's timestamps. The
    table carries "category", "group" and "actor" columns, so the intervals
    partition down through groups to individuals.
    """
    return _two_group_annotations([2, 5, 7, 10, 12, 15, 17, 20])


def make_two_group_annotations_with_background(
    actors: list[int] | None = None,
) -> QuantizedIntervalTable:
    """The same annotations, leaving each actor's last timestamp unlabeled.

    Densification fills that timestamp with the background category, so all
    three declared categories appear for every actor.
    """
    return _two_group_annotations(_BACKGROUND_GAP_STOPS, actors=actors)


def make_two_group_annotations_with_scarce_b() -> QuantizedIntervalTable:
    """The background-gap annotations with "b" confined to actors 0 and 1.

    Two actors carry "b", enough to fill two folds on their own. A grouping
    that puts both in one block therefore leaves a fold without the category.
    """
    return _two_group_annotations(
        _BACKGROUND_GAP_STOPS,
        labels=["a", "b", "b", "a", "a", "a", "a", "a"],
    )


def _two_group_annotations(
    stops: list[int],
    labels: list[str] | None = None,
    actors: list[int] | None = None,
) -> QuantizedIntervalTable:
    categories = ["bg", "a", "b"]
    if labels is None:
        labels = ["a", "b", "b", "a", "a", "b", "b", "a"]
    if actors is None:
        actors = [0, 0, 1, 1, 2, 2, 3, 3]
    cat_dtype = CategoricalDType(categories)
    codes = cat_dtype.encode_array(np.array(labels))
    buf = ColumnBuffer(cat_dtype, (len(labels),))
    buf.extend(codes)
    col = buf.into_column()

    # Disjoint ranges per actor, two intervals each, with `stops` deciding how far
    # into the actor's five timestamps the second interval reaches:
    # Actor 0 (group 0) over 1..5, actor 1 over 6..10,
    # actor 2 over 11..15, actor 3 over 16..20.
    starts = [1, 3, 6, 8, 11, 13, 16, 18]

    table = QuantizedIntervalTable(
        np.array(starts, dtype=np.int64),
        np.array(stops, dtype=np.int64),
    )
    table = table.with_column("category", col)
    table = table.with_column(
        "group", np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64)
    )
    table = table.with_column("actor", np.array(actors, dtype=np.int64))
    return table.sort(["group", "actor"])


def make_two_group_keypoint_dataset(
    actor_ids: tuple[tuple[int, int], tuple[int, int]] = ((0, 1), (2, 3)),
) -> Dataset:
    """Two groups of two individuals each, over keypoint trajectories.

    Every actor holds five timestamps of a single ``(1, 2)`` keypoint, and the
    four actors span disjoint timestamp ranges covering 1 through 20, which is
    the layout :func:`make_two_group_annotations` labels. ``actor_ids`` gives
    the two actor ids of each group, in order.
    """
    positions_toward = [
        (0.0, 0.0),
        (0.1, 0.0),
        (10.0, 10.0),
        (10.1, 10.0),
        (10.2, 10.0),
    ]
    positions_away = [(10.0, 10.0), (10.1, 10.0), (0.0, 0.0), (0.1, 0.0), (0.2, 0.0)]
    (first_a, first_b), (second_a, second_b) = actor_ids
    trajectories: dict[int | str, dict[int | str, QuantizedTrajectoryView]] = {
        0: {
            first_a: make_quantized_with_keypoints(
                [1.0, 2.0, 3.0, 4.0, 5.0], positions_toward
            ),
            first_b: make_quantized_with_keypoints(
                [6.0, 7.0, 8.0, 9.0, 10.0], positions_away
            ),
        },
        1: {
            second_a: make_quantized_with_keypoints(
                [11.0, 12.0, 13.0, 14.0, 15.0], positions_toward
            ),
            second_b: make_quantized_with_keypoints(
                [16.0, 17.0, 18.0, 19.0, 20.0], positions_away
            ),
        },
    }
    return Dataset.from_trajectories(
        trajectories, group_dtype=int, actor_dtype=int, element_type="individual"
    )


def make_annotated_two_group_keypoint_dataset(
    category_config: CategoryConfig,
    annotations: QuantizedIntervalTable | None = None,
) -> AnnotatedDataset:
    """The two-group keypoint dataset carrying interval annotations.

    ``annotations`` defaults to :func:`make_two_group_annotations`; pass
    :func:`make_two_group_annotations_with_background` for a dataset in which
    every declared category appears.
    """
    if annotations is None:
        annotations = make_two_group_annotations()
    return make_two_group_keypoint_dataset().with_annotations(
        annotations, category_config=category_config
    )


def make_track_view(
    tracks: list[tuple[int, int, list[float]]], timestep: float | None = None
) -> TimestampedView:
    """A view over ``(group, actor, timestamps)`` tracks.

    Tracks are listed in group and actor order. The schema declares
    ``timestep``, if any.
    """
    schema = (
        Schema()
        .column("timestamp", float, None)
        .column("x", float, None)
        .column("actor", int, None)
        .column("group", int, None)
        .with_timestamp_key("timestamp")
        .with_identity_key("actor")
        .with_group_key("group")
    )
    if timestep is not None:
        schema = schema.with_timestep(timestep)
    sizes = [len(timestamps) for _, _, timestamps in tracks]
    store = (
        DataStore(schema)
        .with_column("timestamp", np.concatenate([track[2] for track in tracks]))
        .with_column("x", np.arange(sum(sizes), dtype=np.float64))
        .with_column("actor", np.repeat([actor for _, actor, _ in tracks], sizes))
        .with_column("group", np.repeat([group for group, _, _ in tracks], sizes))
    )
    return TimestampedView(store.as_view(), schema)


def make_track_dataset(
    tracks: list[tuple[int, int, list[float]]],
    element_type: Literal["individual", "dyad"],
    timestep: float | None = None,
) -> Dataset:
    """Load a dataset from the tracks of `make_track_view`."""
    return Dataset.from_view(
        make_track_view(tracks, timestep), element_type=element_type
    )


CHASE_CONFIG = CategoryConfig(["background", "chase"], background="background")


def make_chase_labels(
    intervals: list[tuple[int, int]], recipients: list[int] | None = None
) -> QuantizedIntervalTable:
    """Chase intervals of actor 0 in group 0, for `CHASE_CONFIG`.

    A dataset of dyads needs one recipient per interval.
    """
    starts, stops = [list(bounds) for bounds in zip(*intervals, strict=True)]
    zeros = np.zeros(len(intervals), dtype=np.int64)
    labels = (
        make_categorical_annotations(
            starts, stops, ["chase"] * len(intervals), ["background", "chase"]
        )
        .with_column("group", zeros)
        .with_column("actor", zeros)
    )
    if recipients is None:
        return labels
    return labels.with_column("recipient", np.array(recipients))
