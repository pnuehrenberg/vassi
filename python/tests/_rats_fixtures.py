"""The rats of the worked prompts: three in each of two sessions, as dyads.

Module name starts with ``_`` so pytest does not auto-collect it. Other
test modules import via ``from tests._rats_fixtures import ...``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt

from vassi.columnar_store.dtype import CategoricalDType
from vassi.columnar_store.store import Column, ColumnBuffer, DataStore
from vassi.containers import CategoryConfig
from vassi.containers.dataset import Dataset
from vassi.containers.multi_target import MultiTargetDataset
from vassi.containers.sampling import KernelExtractor
from vassi.postural_features.expressions.temporal import Point
from vassi.tabular_intervals import QuantizedIntervalTable
from vassi.trajectory import Schema

RATS = ["rat_a", "rat_b", "rat_c"]
SESSIONS = ["session_01", "session_02"]
ETHOGRAM = ["background", "approach", "following", "attack"]

_RAT_ID_DTYPE = CategoricalDType(RATS)
_SESSION_DTYPE = CategoricalDType(SESSIONS)


def write_rats(
    path: Path,
    n_timestamps: int,
    labels: Mapping[str, tuple[CategoricalDType, npt.NDArray[np.int64]]] | None = None,
    *,
    signals: npt.NDArray[np.float64] | None = None,
) -> None:
    """Write the trajectories of all rats to ``path``.

    ``labels`` adds categorical columns by name. Its codes cover one series and
    repeat for every rat and session. ``signals`` has shape ``(series, timestamps,
    signals)`` with the rats of the first session first. Each is added to the x of
    one keypoint.
    """
    labels = labels or {}
    schema = (
        Schema()
        .column("keypoints", float, (9, 2))
        .column("rat_id", _RAT_ID_DTYPE, None)
        .with_identity_key("rat_id")
        .column("session", _SESSION_DTYPE, None)
        .with_group_key("session")
        .column("timestamp", float, None)
        .with_timestamp_key("timestamp")
        .with_timestep(1)
    )
    for name, (dtype, _) in labels.items():
        schema = schema.column(name, dtype, None)
    n_series = len(RATS) * len(SESSIONS)
    n_rows = n_series * n_timestamps
    keypoints = np.random.default_rng(0).standard_normal((n_rows, 9, 2))
    if signals is not None:
        n_signals = signals.shape[-1]
        keypoints[:, :n_signals, 0] += signals.reshape(n_rows, n_signals)
    rat_ids = np.repeat(np.arange(len(RATS)), n_timestamps)
    columns = {
        "keypoints": keypoints,
        "rat_id": np.tile(rat_ids, len(SESSIONS)).astype(np.uint8),
        "session": np.repeat(np.arange(len(SESSIONS)), rat_ids.size).astype(np.uint8),
        "timestamp": np.tile(np.arange(float(n_timestamps)), n_series),
    }
    for name, (_, codes) in labels.items():
        columns[name] = np.tile(codes, n_series).astype(np.uint8)
    store = DataStore(schema)
    for name, values in columns.items():
        store = store.with_column(name, values)
    store.to_file(path)


def _categorical_column(dtype: CategoricalDType, labels: Sequence[str]) -> Column:
    buffer = ColumnBuffer(dtype, (len(labels),))
    buffer.extend(dtype.encode_array(np.array(labels)))
    return buffer.into_column()


def dyad_intervals(
    rows: Sequence[tuple[int, int, str, str, str, str]],
    categories: Sequence[str] = ETHOGRAM,
) -> QuantizedIntervalTable:
    """Build observations from ``(start, stop, group, actor, recipient, category)``."""
    starts, stops, groups, actors, recipients, labels = zip(*rows, strict=True)
    return (
        QuantizedIntervalTable(
            np.array(starts, dtype=np.int64), np.array(stops, dtype=np.int64)
        )
        .with_column("group", _categorical_column(_SESSION_DTYPE, groups))
        .with_column("actor", _categorical_column(_RAT_ID_DTYPE, actors))
        .with_column("recipient", _categorical_column(_RAT_ID_DTYPE, recipients))
        .with_column(
            "category", _categorical_column(CategoricalDType(list(categories)), labels)
        )
    )


# Two yes-or-no targets and the sessions scored for each.
SCORED_SESSIONS = {"approach": SESSIONS, "contact": SESSIONS[:1]}
SCORED_CONFIGS = {
    name: CategoryConfig(["none", name], background="none") for name in SCORED_SESSIONS
}


def write_partly_scored_rats(
    folder: Path, *, without_contact: Sequence[str] = RATS[2:]
) -> None:
    """Write ``rats.arrow`` and one table per target, such as ``approach.arrow``.

    A rat shows a behavior toward both others, for whole stretches of ten
    timestamps, and one of its keypoints moves while it does, except in one
    stretch. By default, two rats show a contact, too few for three folds.
    """
    n_stretches, length = 20, 10
    shape = (len(SESSIONS), len(RATS), n_stretches, len(SCORED_SESSIONS))
    shown = np.random.default_rng(0).integers(0, 2, shape)
    # every rat shows and stops every behavior, except for a contact
    shown[:, :, 0] = 0
    shown[:, :, 1] = 1
    shown[:, [RATS.index(rat) for rat in without_contact], :, 1] = 0
    # no keypoint moves in one stretch, where a behavior cannot be predicted
    moving = shown.copy()
    moving[:, :, 6] = 0
    write_rats(
        folder / "rats.arrow",
        n_stretches * length,
        signals=3 * np.repeat(moving.astype(np.float64), length, axis=2),
    )
    for target, (name, sessions) in enumerate(SCORED_SESSIONS.items()):
        categories = ["none", name]
        rows = [
            (
                stretch * length,
                (stretch + 1) * length - 1,
                session,
                actor,
                recipient,
                categories[shown[s, a, stretch, target]],
            )
            for s, session in enumerate(sessions)
            for a, actor in enumerate(RATS)
            for recipient in RATS
            if recipient != actor
            for stretch in range(n_stretches)
        ]
        dyad_intervals(rows, categories).to_file(folder / f"{name}.arrow")


def partly_scored_rats(folder: Path) -> MultiTargetDataset:
    """The rats and tables of :func:`write_partly_scored_rats`, read from ``folder``."""
    write_partly_scored_rats(folder)
    tables = {
        name: QuantizedIntervalTable.from_file(folder / f"{name}.arrow")
        for name in SCORED_CONFIGS
    }
    dataset = Dataset.from_file(folder / "rats.arrow", element_type="dyad")
    return dataset.with_annotations(
        tables, category_config=SCORED_CONFIGS, gaps="unlabeled"
    )


def actor_keypoint_extractor() -> KernelExtractor:
    """The coordinates of all keypoints of the actor as features."""
    kernel = Point("actor", 9).flatten().compile()
    return KernelExtractor(kernel, actor_sources={"keypoints": "actor"})
