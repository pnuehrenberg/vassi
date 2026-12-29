"""Columns, tracks and annotation tables that the tests of several packages build."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from numpy.typing import NDArray

from vassi.columnar_store.dtype import CategoricalDType
from vassi.columnar_store.store import Column, ColumnBuffer, DataStore
from vassi.tabular_intervals import QuantizedIntervalTable
from vassi.trajectory import Schema
from vassi.trajectory.trajectory import QuantizedTrajectoryView
from vassi.trajectory.view import TimestampedView


def as_record_field[T: np.generic](values: NDArray[T]) -> NDArray[T]:
    """``values`` as a field of a packed record array, with unaligned elements."""
    field = ("values", values.dtype, values.shape[1:])
    records = np.zeros(len(values), dtype=[("flag", np.uint8), field])
    records["values"] = values
    assert not records["values"].flags.aligned
    return records["values"]


def encode_categorical_buffer(labels: list[str], categories: list[str]) -> ColumnBuffer:
    """A buffer with the codes of ``labels`` in ``categories``."""
    cat_dtype = CategoricalDType(categories)
    codes = cat_dtype.encode_array(np.array(labels))
    buf = ColumnBuffer(cat_dtype, (len(labels),))
    buf.extend(codes)
    return buf


def identity_column(values: list[int | str]) -> NDArray[np.int64] | Column:
    """Ids as a column of an annotation table.

    Ids that are all integers give an int64 array. Otherwise, the column is
    categorical, with the sorted ids as its labels.
    """
    if all(isinstance(v, int) for v in values):
        return np.array(values, dtype=np.int64)
    names = [str(v) for v in values]
    return encode_categorical_buffer(names, sorted(set(names))).into_column()


def make_keypoint_track(
    timestamps: list[float] | NDArray[np.float64],
    columns: Mapping[str, NDArray[np.float64]],
) -> QuantizedTrajectoryView:
    """Build a trajectory with 't' and keypoint columns of shape ``(T, K, 2)``.

    The trajectory shares the memory of ``columns``.
    """
    schema = Schema().column("t", float, None).with_timestamp_key("t")
    for name, points in columns.items():
        schema = schema.column(name, float, (points.shape[1], 2))
    store = DataStore(schema).with_column("t", np.array(timestamps))
    for name, points in columns.items():
        store = store.with_column(name, points)
    view = TimestampedView(store.as_view(), schema)
    return view.sort().as_trajectory().quantize()


def make_quantized_with_keypoints(
    timestamps: list[float],
    xy_values: list[tuple[float, float]],
    n_keypoints: int = 1,
) -> QuantizedTrajectoryView:
    """Build a trajectory with 't' and 3-D 'keypoints' (N=n_keypoints, D=2) columns.

    `xy_values` holds the keypoints of the first timestamp, then those of the next.
    """
    points = np.array(xy_values, dtype=np.float64)
    shape = (len(timestamps), n_keypoints, 2)
    return make_keypoint_track(timestamps, {"keypoints": points.reshape(shape)})


def build_dyad_annotations(
    rows: list[tuple[int | str, int | str, int, int, str]],
    categories: list[str],
    *,
    group_values: list[int | str] | None = None,
) -> QuantizedIntervalTable:
    """Build a table with the columns actor, recipient and category.

    Each row is (actor, recipient, start, stop, category). ``group_values`` adds
    the column group, with one id for each row.
    """
    actors = [r[0] for r in rows]
    recipients = [r[1] for r in rows]
    starts = [r[2] for r in rows]
    stops = [r[3] for r in rows]
    labels = [r[4] for r in rows]
    table = (
        QuantizedIntervalTable(
            np.array(starts, dtype=np.int64),
            np.array(stops, dtype=np.int64),
        )
        .with_column(
            "category", encode_categorical_buffer(labels, categories).into_column()
        )
        .with_column("actor", identity_column(actors))
        .with_column("recipient", identity_column(recipients))
    )
    if group_values is None:
        return table.sort(["actor", "recipient"])
    assert len(group_values) == len(rows)
    table = table.with_column("group", identity_column(group_values))
    return table.sort(["group", "actor", "recipient"])
