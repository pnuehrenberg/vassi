"""Write the aggregated events of BORIS to a table of annotations for vassi.

https://vassi.readthedocs.io/en/latest/guides/import_boris.html explains the script.
"""

import re
from pathlib import Path

import numpy as np
import polars as pl

from vassi.columnar_store.dtype import CategoricalDType
from vassi.columnar_store.store import Column, ColumnBuffer
from vassi.tabular_intervals import QuantizedIntervalTable

FILE = "boris.tsv"
# The sessions and rats of the tracks, in the same order
SESSIONS = ["session_01", "session_02"]
RATS = ["rat_a", "rat_b", "rat_c"]
# The background, and the behaviors in the file
ETHOGRAM = ["background", "approach", "following", "attack"]
# Behaviors in the file that are left out
LEFT_OUT = ["rearing"]
# The column with the recipient: a modifier, or "Behavior" for names such as
# approach_rat_b. Write None for the behaviors of single animals.
RECIPIENT: str | None = "Modifier #1"
# All videos need the same number.
FRAMES_PER_SECOND = 30
# The file to write
OBSERVATIONS = "observations.arrow"


def categorical_column(labels: pl.Series, categories: list[str]) -> Column:
    dtype = CategoricalDType(categories)
    buffer = ColumnBuffer(dtype, (len(labels),))
    buffer.extend(dtype.encode_array(labels.to_numpy()))
    return buffer.into_column()


events = pl.read_csv(FILE, separator="\t", infer_schema_length=0)
behavior = pl.col("Behavior")
recipient = pl.lit(None) if RECIPIENT is None else pl.col(RECIPIENT)
if RECIPIENT == "Behavior":
    # `re.escape` is for names with characters such as "." and "+"
    ending = f"_({'|'.join(re.escape(rat) for rat in RATS)})$"
    recipient = behavior.str.extract(ending)
    behavior = behavior.str.replace(ending, "")
seconds = pl.col("Start (s)", "Stop (s)", "Time offset (s)")
events = events.select(
    seconds.cast(pl.Float64, strict=False),
    group="Observation id",
    actor="Subject",
    recipient=recipient,
    category=behavior,
).filter(~pl.col("category").is_in(LEFT_OUT))

wrong = events.filter(~pl.all_horizontal(seconds.is_finite().fill_null(False)))
if not wrong.is_empty():
    raise ValueError(f"events without a time: {wrong}")
if RECIPIENT is not None:
    other_rat = pl.col("recipient").is_in(RATS)
    other_rat &= pl.col("recipient") != pl.col("actor")
    wrong = events.filter(~other_rat.fill_null(False))
    if not wrong.is_empty():
        raise ValueError(f"events without another rat as the recipient: {wrong}")
without = [session for session in SESSIONS if session not in events["group"]]
if without:
    print(f"sessions without events: {without}. All of their time is background.")

# BORIS adds the offset of an observation to its times.
bounds = (
    (events[bound] - events["Time offset (s)"]).to_numpy() * FRAMES_PER_SECOND
    for bound in ("Start (s)", "Stop (s)")
)
starts, stops = (np.round(bound).astype(np.int64) for bound in bounds)
# The stops of BORIS are exclusive, and those of vassi are not. A point event, whose
# start and stop are equal, gets one timestamp.
stops = np.maximum(starts, stops - 1)

observations = (
    QuantizedIntervalTable(starts, stops)
    .with_column("group", categorical_column(events["group"], SESSIONS))
    .with_column("actor", categorical_column(events["actor"], RATS))
    .with_column("category", categorical_column(events["category"], ETHOGRAM))
)
if RECIPIENT is not None:
    observations = observations.with_column(
        "recipient", categorical_column(events["recipient"], RATS)
    )
observations.to_file(Path(OBSERVATIONS))
