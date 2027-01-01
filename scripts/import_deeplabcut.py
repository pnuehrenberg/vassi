"""Write the tracks of DeepLabCut to a file from which vassi builds a dataset.

https://vassi.readthedocs.io/en/latest/guides/import_deeplabcut.html explains the
script.
"""

from collections.abc import Iterable

import numpy as np
import polars as pl
from write_tracks import Track, check_names, write_tracks

# The names of the keypoints, in the order of the feature config, and of the
# individuals. If the project has a single animal, write names of your choice.
KEYPOINTS = [
    "snout",
    "left_ear",
    "right_ear",
    "neck",
    "left_hip",
    "right_hip",
    "tail_base",
    "tail_mid",
    "tail_tip",
]
RATS = ["rat_a", "rat_b", "rat_c"]
# The file of each session
FILES = {
    "session_01": "session_01_deeplabcut.csv",
    "session_02": "session_02_deeplabcut.csv",
}
# The rats that are not in a session, for example {"session_02": ["rat_a"]}
ABSENT: dict[str, list[str]] = {}
# A keypoint with a lower likelihood is missing. The value is an example. Choose yours.
MIN_LIKELIHOOD = 0.6
# The file to write
STORE = "rats.arrow"


def read(file: str, rats: list[str]) -> Iterable[Track]:
    # Three or four rows of names: scorer, individuals (only for several animals),
    # bodyparts and coords
    header = pl.read_csv(file, has_header=False, n_rows=4, infer_schema_length=0)
    first_column = header.to_series(0).to_list()
    check_names(file, ["coords"], first_column)
    n_rows = first_column.index("coords") + 1
    # the individual, the keypoint, and "x", "y" or "likelihood" of each column
    columns = [
        (column[1] if n_rows == 4 else rats[0], column[n_rows - 2], column[n_rows - 1])
        for column in header.get_columns()
    ]
    table = pl.read_csv(
        file,
        has_header=False,
        skip_rows=n_rows,
        schema_overrides=[pl.Float64] * len(columns),
    ).to_numpy()
    wanted = [(rat, keypoint) for rat in rats for keypoint in KEYPOINTS]
    found = [(rat, keypoint) for rat, keypoint, value in columns if value == "x"]
    check_names(file, wanted, found)
    for rat in rats:
        x, y, likelihood = (
            table[:, [columns.index((rat, keypoint, value)) for keypoint in KEYPOINTS]]
            for value in ("x", "y", "likelihood")
        )
        poses = np.stack([x, y], axis=-1)
        poses[~(likelihood >= MIN_LIKELIHOOD)] = np.nan
        yield rat, table[:, 0].astype(np.int64), poses


write_tracks(read, FILES, RATS, ABSENT, STORE)
