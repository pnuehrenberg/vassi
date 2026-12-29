"""KernelExtractor with a WindowedKernel, called by a Sampler.

The sampler writes into slices of a Fortran-ordered array, and the drawn
timestamps are so far apart that their windows do not overlap. The dataset is
large enough that a window of 91 timestamps lies inside the trajectory for every
drawn index.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pytest

from vassi.columnar_store.dtype import CategoricalDType
from vassi.columnar_store.store import ColumnBuffer, DataStore
from vassi.containers import CategoryConfig
from vassi.containers.dataset import AnnotatedDataset, Dataset
from vassi.containers.sampling import KernelExtractor, Sampler
from vassi.postural_features.expressions.temporal import Point
from vassi.postural_features.window import WindowAggregator, WindowedKernel
from vassi.tabular_intervals import QuantizedIntervalTable
from vassi.trajectory import Schema
from vassi.trajectory.trajectory import QuantizedTrajectoryView
from vassi.trajectory.view import TimestampedView

TIMESTEPS_PER_ACTOR = 150
NUM_GROUPS = 2
ACTORS_PER_GROUP = 2
WINDOW_SIZE = 91  # half_window = 45, the interior range is t in [45, 104] per actor
SAMPLES_PER_CATEGORY = 50


def _make_actor_trajectory(
    t_start: float,
    num_timesteps: int,
) -> QuantizedTrajectoryView:
    """Build a single-actor keypoint trajectory with slightly varying coords.

    One keypoint ``k=0`` at ``(x, y) = (0 + 0.01 * rel_t, float(rel_t))`` where
    ``rel_t`` is the 0-indexed timestep within the actor. The variation is
    intentionally gentle so the sorted-window quantile path sees a realistic
    distribution rather than constants.
    """
    timestamps: list[float] = [t_start + float(i) for i in range(num_timesteps)]
    kp_data = np.empty((num_timesteps, 1, 2), dtype=np.float64)
    for rel_t in range(num_timesteps):
        kp_data[rel_t, 0, 0] = 0.01 * float(rel_t)
        kp_data[rel_t, 0, 1] = float(rel_t)
    config = (
        Schema()
        .column("t", float, None)
        .column("keypoints", float, (1, 2))
        .with_timestamp_key("t")
    )
    store = (
        DataStore(config)
        .with_column("t", np.array(timestamps, dtype=np.float64))
        .with_column("keypoints", kp_data)
    )
    ts_view = TimestampedView(store.as_view(), config)
    return ts_view.sort().as_trajectory().quantize()


def _make_annotated_dataset() -> tuple[AnnotatedDataset, CategoryConfig]:
    """Build a 2-group x 2-actor dataset with 150 timesteps per actor.

    Each actor carries two nontrivial intervals ("a" and "b") that each span at
    least a few dozen interior timesteps so sampled indices genuinely hit
    the sliding-window path for both categories.
    """
    trajectories: dict[int | str, dict[int | str, QuantizedTrajectoryView]] = {}
    actor_id = 0
    # Allocate disjoint global timestamp windows per actor so quantization
    # across the dataset remains sorted and unambiguous.
    gap = TIMESTEPS_PER_ACTOR + 10
    for g in range(NUM_GROUPS):
        group_trajs: dict[int | str, QuantizedTrajectoryView] = {}
        for _ in range(ACTORS_PER_GROUP):
            t_start = float(actor_id * gap + 1)
            group_trajs[actor_id] = _make_actor_trajectory(t_start, TIMESTEPS_PER_ACTOR)
            actor_id += 1
        trajectories[g] = group_trajs

    dataset = Dataset.from_trajectories(
        trajectories,
        group_dtype=int,
        actor_dtype=int,
        element_type="individual",
    )

    # Build annotations: two intervals per actor, one "a" and one "b", both
    # landing strictly inside the [half_window, T-1-half_window] interior
    # so every sampled frame has a fully-defined centered window.
    half_window = WINDOW_SIZE // 2  # 45
    categories = ["bg", "a", "b"]
    cat_dtype = CategoricalDType(categories)

    labels: list[str] = []
    starts: list[int] = []
    stops: list[int] = []
    groups: list[int] = []
    actors: list[int] = []

    actor_id = 0
    for g in range(NUM_GROUPS):
        for _ in range(ACTORS_PER_GROUP):
            t_start_int = actor_id * gap + 1
            # Interior-safe range: [t_start + half_window, t_start + T-1 - half_window]
            interior_lo = t_start_int + half_window
            interior_hi = t_start_int + TIMESTEPS_PER_ACTOR - 1 - half_window
            # Split the interior evenly between "a" and "b".
            mid = (interior_lo + interior_hi) // 2
            # Interval "a": interior_lo .. mid-1 (must be nontrivial: >= 10 samples)
            # Interval "b": mid .. interior_hi
            labels.extend(["a", "b"])
            starts.extend([interior_lo, mid])
            stops.extend([mid - 1, interior_hi])
            groups.extend([g, g])
            actors.extend([actor_id, actor_id])
            actor_id += 1

    codes = cat_dtype.encode_array(np.array(labels))
    buf = ColumnBuffer(cat_dtype, (len(labels),))
    buf.extend(codes)
    cat_col = buf.into_column()

    table = QuantizedIntervalTable(
        np.array(starts, dtype=np.int64),
        np.array(stops, dtype=np.int64),
    )
    table = table.with_column("category", cat_col)
    table = table.with_column("group", np.array(groups, dtype=np.int64))
    table = table.with_column("actor", np.array(actors, dtype=np.int64))
    table = table.sort(["group", "actor"])

    category_config = CategoryConfig(categories, "bg")
    annotated = dataset.with_annotations(table, category_config=category_config)
    return annotated, category_config


@pytest.mark.parametrize("order", ["auto", "C", "F"])
def test_windowed_kernel_extractor_end_to_end(
    order: Literal["auto", "C", "F"],
) -> None:
    """Combined WindowedKernel + KernelExtractor + sample_by_categories path.

    Catches both the sliced-Fortran reborrow panic and the disjoint-slice
    slide-clamp panic by sampling enough per-actor frames that the sparse
    incremental-slide path is actually exercised.
    """
    annotated, _ = _make_annotated_dataset()

    kernel = Point("actor", 1).flatten().compile()
    aggregator = WindowAggregator(
        WINDOW_SIZE,
        [("quantile", 0.1), "median", ("quantile", 0.9)],
        slices=[(0.0, 1.0 / 3.0), (1.0 / 3.0, 2.0 / 3.0), (2.0 / 3.0, 1.0)],
    )
    windowed = WindowedKernel(kernel, aggregator)
    extractor = KernelExtractor(
        windowed,
        {"keypoints": "actor"},
        order=order,
    )

    sampler = Sampler(annotated, random_state=42)
    (X, y, train_cfg), _ = sampler.sample_by_categories(
        {"a": SAMPLES_PER_CATEGORY, "b": SAMPLES_PER_CATEGORY},
        extractor,
        background="a",
        min_per_stratum=5,
    )

    # Shape / bookkeeping -----------------------------------------------------
    assert X.ndim == 2, f"expected 2D X, got ndim={X.ndim}"
    assert X.shape[1] == extractor.num_features, (
        f"X.shape[1]={X.shape[1]} != extractor.num_features={extractor.num_features}"
    )
    assert X.shape[0] == y.shape[0], f"row mismatch: X={X.shape[0]} y={y.shape[0]}"
    assert X.shape[0] > 0, "sampler returned zero rows"

    assert np.isfinite(X).all(), "X contains non-finite values"

    # The coordinates change over time, and the features therefore vary.
    assert X.var(axis=0).max() > 0.0, "no feature has nonzero variance"

    # y codes should be a subset of the training-time category codes.
    training_codes: set[int] = set(range(len(train_cfg.categories)))
    observed_codes: set[int] = {int(c) for c in np.unique(y).tolist()}
    assert observed_codes.issubset(training_codes), (
        f"observed y codes {observed_codes} escape training codes {training_codes}"
    )


def test_windowed_kernel_extractor_layouts_differ() -> None:
    """Sanity: C and F orders must produce genuinely different memory layouts.

    This proves that ``order='F'`` takes the Fortran path. Without it, a test
    that passes under all three orders could write C-ordered arrays only.
    """
    annotated, _ = _make_annotated_dataset()

    kernel = Point("actor", 1).flatten().compile()
    aggregator = WindowAggregator(
        WINDOW_SIZE,
        [("quantile", 0.1), "median", ("quantile", 0.9)],
        slices=[(0.0, 1.0 / 3.0), (1.0 / 3.0, 2.0 / 3.0), (2.0 / 3.0, 1.0)],
    )
    windowed = WindowedKernel(kernel, aggregator)

    layouts: dict[str, tuple[bool, bool]] = {}
    for order in ("C", "F"):
        extractor = KernelExtractor(
            windowed,
            {"keypoints": "actor"},
            order=order,
        )
        sampler = Sampler(annotated, random_state=42)
        (X, _, _), _ = sampler.sample_by_categories(
            {"a": SAMPLES_PER_CATEGORY, "b": SAMPLES_PER_CATEGORY},
            extractor,
            background="a",
            min_per_stratum=5,
        )
        layouts[order] = (
            bool(X.flags["C_CONTIGUOUS"]),
            bool(X.flags["F_CONTIGUOUS"]),
        )

    # C layout must not advertise Fortran contiguity for a >1-column array,
    # and F layout must advertise Fortran contiguity. This guarantees the
    # sliced-Fortran reborrow code path actually runs for order='F'.
    c_flags = layouts["C"]
    f_flags = layouts["F"]
    assert c_flags != f_flags, (
        f"C and F orders produced identical layouts: C={c_flags} F={f_flags}"
    )
    assert f_flags[1], f"order='F' did not yield F-contiguous output: {f_flags}"
