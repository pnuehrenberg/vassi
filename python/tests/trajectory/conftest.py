from collections.abc import Sequence

import numpy as np
import pytest

from vassi.columnar_store.store import DataStore
from vassi.trajectory import Schema
from vassi.trajectory.trajectory import TrajectoryView
from vassi.trajectory.view import TimestampedView


def make_trajectory(
    timestamps: Sequence[float] = (1.0, 2.0, 4.0, 5.0),
    x: Sequence[float] | None = None,
    timestep: int | float | None = None,
) -> TrajectoryView:
    """Build a trajectory whose ``x`` defaults to ten times its timestamps."""
    schema = (
        Schema()
        .column("t", float, None)
        .column("x", float, None)
        .with_timestamp_key("t")
    )
    if timestep is not None:
        schema = schema.with_timestep(timestep)
    t = np.array(timestamps)
    store = (
        DataStore(schema)
        .with_column("t", t)
        .with_column("x", 10.0 * t if x is None else np.array(x))
    )
    return TimestampedView(store.as_view(), schema).sort().as_trajectory()


@pytest.fixture
def trajectory_schema() -> Schema:
    return (
        Schema()
        .column("t", float, None)
        .column("x", float, None)
        .column("y", float, None)
        .with_timestamp_key("t")
    )


@pytest.fixture
def trajectory_store(trajectory_schema: Schema) -> DataStore:
    return (
        DataStore(trajectory_schema)
        .with_column("t", np.array([1.0, 2.0, 3.0, 5.0, 6.0]))
        .with_column("x", np.array([10.0, 20.0, 30.0, 50.0, 60.0]))
        .with_column("y", np.array([100.0, 200.0, 300.0, 500.0, 600.0]))
    )
