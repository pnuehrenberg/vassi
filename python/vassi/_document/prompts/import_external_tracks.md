# Importing external tracking data into vassi's format

Load your tracking data (SLEAP, DeepLabCut, or another tool) into vassi and build
a dataset of dyads from it.

The example uses three rats in an arena, tracked with nine keypoints in two sessions of
120 timestamps. The other guides continue with these rats. The script builds a store, a
table with one column each for the pose (the coordinates of all keypoints), the rat, the
session and the timestamp, and saves it to a file. `vassi.containers.dataset.Dataset`
reads this file and builds the dyads, the ordered pairs of two rats.

The guide covers poses only. `import_annotations.md` imports behavior annotations. If
you want to try a kernel on numpy arrays, you do not need a store
(`running_a_kernel.md`).

<!-- agent-only -->
## Pull the reference for this prompt

Run these commands in order where vassi is installed, or put `uv run` before each. Add
`--clipboard` if the user passes the output on to you.

```bash
# list the schema and trajectory layers
vassi document vassi.trajectory vassi.trajectory.trajectory --index

# list the store and column layers
vassi document vassi.columnar_store.store vassi.columnar_store.dtype --index

# the schema builder, in full
vassi document vassi.trajectory.Schema.column \
  vassi.trajectory.Schema.with_identity_key \
  vassi.trajectory.Schema.with_group_key \
  vassi.trajectory.Schema.with_timestamp_key \
  vassi.trajectory.Schema.with_timestep vassi.trajectory.Schema.keys \
  vassi.trajectory.Schema.dtype_for vassi.trajectory.Schema.buffer

# the store methods this task calls, in full. The page of the whole class is long:
# list it with --index if you need the others.
vassi document vassi.columnar_store.store.DataStore.with_column \
  vassi.columnar_store.store.DataStore.to_file

# the column types, in full
vassi document vassi.columnar_store.store.ColumnBuffer \
  vassi.columnar_store.store.Column vassi.columnar_store.dtype.DType

# load-time gap interpolation, which fills absent timestamps, in full
vassi document vassi.trajectory.trajectory.TrajectoryView.interpolate

# the complete view it returns, only what this task calls
vassi document vassi.trajectory.trajectory.CompleteTrajectoryView.column
```

The `--index` listings show which other symbols exist. Pull the page of a symbol in
full, as the later commands do, before you use it.

For the next step, which reads the file and builds the containers, pull
`vassi.containers.dataset.Dataset.from_file`.

Option B reads the CSV with polars. vassi installs it as a dependency (`polars>=1.0`), and
these pages do not cover it.

## The task prompt

> I have pose tracking for three rats across two sessions, exported from an
> external tool. Some timestamps have missing detections. I want to convert
> this into vassi's format so I can build a dataset of dyads.
<!-- /agent-only -->

## Decide first

<!-- agent-only -->
Confirm with the user whatever the request leaves open.
<!-- /agent-only -->
Settle these points before you write code. If the axes are in another order than you
think, or missing values are encoded in another way, the file still loads without an
error and its data are wrong.

- **Structure of the source file.** For JSON, HDF5, Parquet or another format, look up
  the keys, datasets or columns with their shapes and element types. Find out the order
  of the axes for timestamps, keypoints and individuals, and how missing detections are
  encoded. Do not write a reader for a structure that you have not seen (see "Other file
  formats").
<!-- agent-only -->
  If the user has not given you the structure, say that you cannot write the reader
  without it.
<!-- /agent-only -->
- **Animals and sessions.** Find the fields with the id of the animal (the identity key)
  and with the session (the group key). A dataset needs a group key, also for a single
  session. Give the same animal the same id in every session, because a later split by
  animal depends on it.
- **Keypoints.** Their number and order have to match the `Layout` of your feature
  config (`feature_config.md`). The last axis of a pose is x, y.
- **Timestamps.** They are whole numbers or seconds, and `with_timestep` needs their
  spacing in this unit, for example `1/25` for seconds at 25 rows per second. A smaller
  timestep loads without an error if it divides the times, and adds timestamps between the
  rows. A larger one usually raises an error, because rows would not be used.
  Check whether the export has a row for every timestamp, also before the first detection.
  The CSV of SLEAP, for example, leaves out the row of an animal at a timestamp where it
  was not detected.
- **Missing detections.** Fill poses in which some keypoints are missing, or leave these
  rows out (see "Missing keypoints and missing timestamps"). If your tool exports a
  score for each keypoint, you can also set keypoints below a threshold to NaN first.
  vassi does not have a function for this step.

<!-- agent-only -->
Cover everything the request asks for.
<!-- /agent-only -->
Import every session and every tracked animal, each with the right id, session and
timestamps.

## A complete script

The code blocks run in order as one script. It first collects the poses in the list
`tracks`, with one entry for each animal and session: the session, the rat, the times of
the rows, and the poses as a float64 array of the shape `(timestamps, 9, 2)`. Use Option
A if your poses are numpy arrays, and Option B if they are in a CSV. The steps after it
fill the missing keypoints and write the file. They are the same for both options.

```python
KEYPOINTS = ["snout", "left_ear", "right_ear", "neck", "left_hip", "right_hip",
             "tail_base", "tail_mid", "tail_tip"]
RATS = ["rat_a", "rat_b", "rat_c"]
SESSIONS = ["session_01", "session_02"]
```

Both options use the row numbers 0, 1, 2, ... as the times of the rows. This is correct
only if the export has a row for every timestamp. If it leaves out timestamps, all later
rows get timestamps that are too small, without an error. In that case, take the times
from your file, one per row and in ascending order. Assign them to `times` in place of
`np.arange`, for example `table["time"].to_numpy()` in Option B. Set `with_timestep` to
their spacing.

### Option A: poses in numpy arrays

Use this option if you have one array of the shape `(timestamps, 9, 2)` per animal, with
NaN where a keypoint was not detected. The documentation of SLEAP and of DeepLabCut
describes how to load their output into numpy. In the HDF5 analysis file of SLEAP, the
array `tracks` has the axes `(tracks, 2, keypoints, timestamps)`, and `tracks[i].T` has
the right shape for one animal.

`load_my_session` stands for your function. It returns a dict from the ids of the rats
to their arrays in one session.

```python
import numpy as np

tracks = []
for session in SESSIONS:
    for rat, poses in load_my_session(session).items():
        times = np.arange(len(poses))
        tracks.append((session, rat, times, poses.astype(np.float64)))
```

### Option B: a wide CSV (`polars`)

Use this option for one CSV per session, with a column for each coordinate of each
keypoint (`rat_a_snout_x`, `rat_a_snout_y`, ..., `rat_b_snout_x`, ...). The script reads
it with polars, which is installed with vassi. You do not need pandas.

```python
from pathlib import Path

import polars as pl

tables = {session: pl.read_csv(Path(f"{session}.csv")) for session in SESSIONS}
```

The next block selects the columns of a rat by name, in the order of `KEYPOINTS`, and
`np.stack` puts x and y next to each other on the last axis. The order of the columns in
the file does not matter, and other columns, such as the likelihood in the files of
DeepLabCut, are left out. A missing value becomes NaN, also if its cell is empty. If a
tool reports a missed keypoint only by a low likelihood, set it to NaN first (see
"Missing detections").

```python
import numpy as np

tracks = []
for session, table in tables.items():
    for rat in RATS:
        x = table.select(f"{rat}_{keypoint}_x" for keypoint in KEYPOINTS).to_numpy()
        y = table.select(f"{rat}_{keypoint}_y" for keypoint in KEYPOINTS).to_numpy()
        times = np.arange(table.height)
        poses = np.stack([x, y], axis=-1).astype(np.float64)
        tracks.append((session, rat, times, poses))
```

### CSV files of DeepLabCut (`skip_rows`)

The CSV files of DeepLabCut have the names in several header rows. For them, use the
next block in place of the one that reads `tables`. In a project with several animals,
the file starts with the four rows `scorer`, `individuals`, `bodyparts` and `coords`.
The first column contains the numbers of the rows. The block joins the names to
`rat_a_snout_x`, `rat_a_snout_y`, `rat_a_snout_likelihood` and so on. `RATS` and
`KEYPOINTS` have to contain the names of your project. With a single animal, the row
`individuals` is missing. Read three rows then, and put the id of the animal in front of
the names.

```python
from pathlib import Path

import polars as pl

tables = {}
for session in SESSIONS:
    path = Path(f"{session}_deeplabcut.csv")
    header = pl.read_csv(path, has_header=False, n_rows=4, infer_schema_length=0)
    names = ["_".join(column[1:]) for column in header.iter_columns()]
    names[0] = "row"
    tables[session] = pl.read_csv(
        path, has_header=False, skip_rows=4, schema=dict.fromkeys(names, pl.Float64)
    )
```

### Interpolation of missing keypoints (`np.interp`)

vassi does not fill a keypoint that is NaN in an existing row. Fill it before you build
the store. The next block interpolates each of the 9 * 2 coordinates over the times of
the rows and leaves the detected values as they are. `np.interp` does not extrapolate.
NaN at the start or the end gets the nearest detected value. A coordinate that is NaN at
every timestamp stays NaN.

```python
for _, _, times, poses in tracks:
    for keypoint, axis in np.ndindex(9, 2):
        missing = np.isnan(poses[:, keypoint, axis])
        if not missing.all():
            poses[missing, keypoint, axis] = np.interp(
                times[missing], times[~missing], poses[~missing, keypoint, axis]
            )
```

### Rows with missing keypoints left out (`np.isfinite`)

Instead of filling the keypoints, you can leave out every row in which a keypoint is
NaN. Use the next block in place of the one above. This shorter way is fine if missing
keypoints are rare. The other rows keep their times, and vassi fills the missing
timestamps between them when it loads the file. You lose the detected keypoints of the
rows that you leave out, and a long run of such rows is filled with one straight line
per coordinate. Rows at the start or the end of a track are not filled. A dyad contains
only the timestamps from the later start to the earlier end of its two tracks.

```python
complete = []
for session, rat, times, poses in tracks:
    finite = np.isfinite(poses).all(axis=(1, 2))
    complete.append((session, rat, times[finite], poses[finite]))
tracks = complete
```

### Schema of the file (`Schema`)

The file has one row per timestamp and animal. A table with all animals side by side in
one row per timestamp does not fit. The `Schema` declares the columns with their types
and sets the keys. The columns with the animal and the session have to be integer or
categorical, and the timestamp has to be float. A categorical column has a fixed list of
labels and stores each label as an integer code. Declare a column before you make it a
key, and set the timestamp key before `with_timestep`.

```python
from vassi.columnar_store.dtype import CategoricalDType
from vassi.trajectory import Schema

RAT_ID_DTYPE = CategoricalDType(RATS)
SESSION_DTYPE = CategoricalDType(SESSIONS)

schema = (
    Schema()
    .column("keypoints", float, (9, 2))
    .column("rat_id", RAT_ID_DTYPE, None)
    .with_identity_key("rat_id")
    .column("session", SESSION_DTYPE, None)
    .with_group_key("session")
    .column("timestamp", float, None)
    .with_timestamp_key("timestamp")
    .with_timestep(1)
)
```

### Columns of the file (`ColumnBuffer`)

`schema.buffer` creates a `ColumnBuffer` with the final number of rows for each column,
and you write the animals into it one after the other. All rows of one animal in one
session have to be next to each other. `extend` appends the poses and the timestamps of
an animal. `fill_repeating` writes the codes of the rat and the session, which are the
same in all of its rows. If a column already is a single array of the right type for all
animals, pass it to `with_column` directly.

`encode` returns the code of one label, and `encode_array` those of an array of labels.
Both are methods of `CategoricalDType`. `schema.dtype_for("rat_id")` returns
`RAT_ID_DTYPE`, but type checkers reject `.encode()` on its result, because it is
declared as a general `DType`. If the column is not categorical, `.encode()` raises an
`AttributeError`.

```python
n_rows = sum(len(times) for _, _, times, _ in tracks)
buffers = {name: schema.buffer(name, n_rows) for name in schema.keys()}
for session, rat, times, poses in tracks:
    buffers["keypoints"].extend(poses)
    buffers["timestamp"].extend(times.astype(np.float64))
    buffers["rat_id"].fill_repeating(RAT_ID_DTYPE.encode(rat), count=len(times))
    buffers["session"].fill_repeating(SESSION_DTYPE.encode(session), count=len(times))
```

### File and dataset (`Dataset.from_file`)

A `DataStore` is the table with all columns. `to_file` saves the keys and the timestep
together with the data.

```python
from pathlib import Path

from vassi.columnar_store.store import DataStore

store = DataStore(schema)
for name, buffer in buffers.items():
    store = store.with_column(name, buffer.into_column())
store.to_file(Path("rats.arrow"))
```

`Dataset.from_file` reads them and builds one group per session, with a dyad for each
ordered pair of rats.

```python
from vassi.containers.dataset import Dataset

dataset = Dataset.from_file(Path("rats.arrow"), element_type="dyad")
```

## Other file formats

Only the reader depends on the format. Read the file into one `(timestamps, 9, 2)` array
per animal, with the keypoints in the order of the `Layout`, and get the animal, the
session and the timestamps. Put them into `tracks`, as Option A and Option B do. The
steps after it stay the same.

To write a reader, you need the structure of the file. Look up the names of the
datasets, the nesting of the keys, the element types, the order of the axes, the
arrangement of individuals, timestamps and keypoints, and the encoding of missing
values. A reader for a guessed structure can run without an error and return wrong data.

<!-- agent-only -->
Ask the user for this structure. If you do not get it, say so and give the steps above,
which are the same for every format. Describe the reader as an outline in words, state
that it is a guide and not correct code for their file, and ask for the structure. Do
not write a made-up reader that looks like working code.
<!-- /agent-only -->

### Order of the coordinates (`reshape`)

If your reader reshapes a table with 18 columns per rat to `(n, 9, 2)`, the right way
depends on the order of the columns:

- **x and y next to each other** (`snout_x, snout_y, left_ear_x, left_ear_y, ...`).
  `array.reshape(n, 9, 2)` is correct.
- **All x before all y.** Reshape to `(n, 2, 9)` and swap the last two axes with
  `swapaxes(-1, -2)`. Arrays that end in `(..., 2, keypoints)`, such as the CalMS21 data
  in the notebook, need the same swap.

If you mix up the two, keypoints get the coordinates of other keypoints, without an
error, and the features are meaningless.

## Missing keypoints and missing timestamps

Two kinds of data can be missing, and they are filled in different places:

- **Keypoints that are NaN in an existing row.** Fill them before you build the store,
  with `np.interp`. The detected keypoints of the row stay as they are. vassi does not
  fill them, and it does not have a function that estimates a keypoint from the other
  keypoints.
- **Timestamps without a row.** Leave them out. `Dataset.from_file` sorts the rows of
  each animal by timestamp and fills the missing timestamps between the first and the
  last row by linear interpolation. It then divides the timestamps by the timestep, and
  they become whole numbers. Do not add rows of NaN for missing timestamps, because vassi
  does not fill existing rows.

The store accepts NaN, and the file keeps it. If a coordinate next to a missing timestamp
is NaN, all values that vassi fills for it in this gap are NaN too. Features computed
from a NaN keypoint are NaN. `sum()`, `mean()` and arithmetic also return NaN. `min()`
and `max()` skip NaN by default, and window aggregations always do.

## Mistakes to avoid

### Wrong results without an error

- **Row numbers as timestamps although rows are missing.** All later poses are too
  early, and annotations are attached to the wrong poses. Use the timestamps of the file.
- **A timestep that is not the spacing of the timestamps.** With 0.02 for rows every 0.04
  seconds, the tracks load with twice as many timestamps. With `1/30` for 45 rows per
  second, they load with fewer timestamps than rows. Compare the number of timestamps with
  the number of rows of one animal.
- **Another order of the keypoints than in the `Layout`.** The features are computed from
  the wrong keypoints.
- **A reshape that does not fit the order of the columns.** Keypoints and coordinates are
  mixed up. See "Order of the coordinates".
- **NaN left in the poses.** vassi fills missing timestamps only. Fill the keypoints or
  leave the rows out.
- **Rows of NaN for missing timestamps.** They stay NaN, and so do the values that are
  filled next to them. Leave these timestamps out.
- **A reader for a guessed file structure.** Look up the structure first. See "Other file
  formats".

### Errors

- **`TypeError: ... must be an array of dtype uint8`.** You passed labels to a categorical
  buffer or column. Encode them with `encode` or `encode_array` first.
- **`ValueError: buffer incomplete` or `ValueError: buffer full`.** `n_rows` is not the
  number of rows that you wrote. Compute it from the arrays of all sessions and animals.
  In the script, a track has more times than poses (`incomplete`) or fewer (`full`).
- **`ValueError: group '...': the declared timestep ... leaves out the row of individual
  ...`.** Usually the timestep is larger than the spacing of the rows, for example 0.04
  for rows every 0.02 seconds. Declare the spacing. If the timestep is the spacing, the
  message names a single row that lies between the others, such as 2.5 in 0, 1, 2, 2.5, 3.
  Leave this row out before you build the store.
- **`ValueError: group '...': individual '...': the rows span ..., which is not a whole
  number of timesteps of ...`.** The timestamps of the animal are rounded too coarsely
  (for example 0.033 seconds for 1/30), or the timestep is wrong, such as 1 for times in
  seconds. Use unrounded seconds, or divide the times by the timestep, round them with
  `np.round` and set `with_timestep(1)`.
- **`ComputeError: could not parse ...` or `TypeError: ufunc 'isnan' not supported ...`.**
  `pl.read_csv` chooses the type of a column from its first 100 rows. If they are all
  empty or whole numbers, the type can be wrong. Pass `infer_schema_length=None` to use
  all rows.

## Next step

`import_annotations.md` attaches behavior annotations to the dataset. If yours have
duplicates, overlaps or times that do not match the timestamps, start with
`cleaning_annotations.md`.
