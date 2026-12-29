# Importing behavior annotations into a vassi dataset

Import your behavior annotations (from BORIS, a CSV with start and stop times, or a
column with one label per timestamp) and build an annotated dataset for training.

The example uses the dataset `rats.arrow` from `import_external_tracks.md`, with three
rats in two sessions of 120 timestamps, loaded as dyads. Approach, following and attack
were scored for each ordered pair of rats, one behavior at a time. The script builds a
table with one row per interval and attaches it to the dataset with `with_annotations`.
The result is an `AnnotatedDataset`. Its attribute `y` contains the code of the category
at each timestamp. The script also saves the table to `observations.arrow`, from which
`extraction_pipeline.md` continues.

The annotations can come from software for manual scoring such as BORIS, from a CSV, or
from a classifier that writes a label for each timestamp (see "Intervals from a label
column"). DeepLabCut and SLEAP export poses, which `import_external_tracks.md` imports.
If your table has duplicates or overlaps, start with `cleaning_annotations.md`. The
example uses the three intervals of the clean table from that guide.

<!-- agent-only -->
## Pull the reference for this prompt

Run these commands in order where vassi is installed, or put `uv run` before each. Add
`--clipboard` if the user passes the output on to you.

```bash
# list the interval layer and the container package
vassi document vassi.tabular_intervals vassi.containers --index

# list the dataset module
vassi document vassi.containers.dataset --index

# list the column dtypes
vassi document vassi.columnar_store.dtype --index

# list the column store
vassi document vassi.columnar_store.store --index

# the interval and category pages this task always needs, in full
vassi document vassi.tabular_intervals.QuantizedIntervalTable.__init__ \
  vassi.tabular_intervals.IntervalTable.with_column \
  vassi.tabular_intervals.QuantizedIntervalTable.with_column \
  vassi.tabular_intervals.QuantizedIntervalTable.densify \
  vassi.tabular_intervals.QuantizedIntervalTable.to_file \
  vassi.tabular_intervals.QuantizedIntervalTable.from_file \
  vassi.containers.CategoryConfig vassi.containers.extract_observations

# the annotated dataset, in full
vassi document vassi.containers.dataset.Dataset.with_annotations \
  vassi.containers.dataset.AnnotatedDataset.y \
  vassi.containers.dataset.AnnotatedDataset.labeled \
  vassi.containers.dataset.AnnotatedDataset.num_samples_by_category

# behaviors that can occur at the same time: the dataset with several targets, in full
vassi document vassi.containers.multi_target.MultiTargetDataset.target \
  vassi.containers.multi_target.MultiTargetDataset.y

# the types for the categorical columns, in full
vassi document vassi.columnar_store.dtype.CategoricalDType \
  vassi.columnar_store.store.ColumnBuffer vassi.columnar_store.store.Column
```

The `--index` listings show which other symbols exist. Pull the page of a symbol in
full, as the later commands do, before you use it.

For the next step, which computes the features of the annotated dataset, read
`extraction_pipeline.md` and list `vassi.containers.sampling`.

## The task prompt

> I have the `rats.arrow` dataset of three rats across two sessions (built by
> `import_external_tracks.md`). I scored approach, following and attack for each ordered
> pair of rats, one behavior at a time. My scores come out of BORIS as a table with
> start, stop and behavior, in seconds. A colleague has the same kind of table as a
> plain CSV. I want to attach these annotations to the dataset so that I can train a
> classifier.
<!-- /agent-only -->

## Decide first

<!-- agent-only -->
Confirm with the user whatever the request leaves open. Ask for the timestep, for
overlapping labels and for the scored time. Do not assume them.
<!-- /agent-only -->
Settle these points before you write code. With a wrong timestep, or with actor and
recipient swapped, the wrong rows get the labels. `with_annotations` does not raise an
error, and a classifier is trained on wrong labels.

- **Unit of the bounds and the timestep.** The bounds are a time, for example the
  seconds of BORIS, or already the timestamps of the loaded tracks, which are whole
  numbers. To convert a time, you need the timestep of the tracks in the same unit. This
  is the time between two timestamps, for example `1/30` seconds for 30 captures per
  second. Look it up in your data.
- **Start of the time.** Find out whether time 0 of the log is timestamp 0 of the
  tracks, and whether a table with timestamps counts from 0 or from 1. An offset moves
  all intervals, without an error.
- **Inclusive or exclusive stop.** In a `QuantizedIntervalTable`, the timestamp `stop`
  is part of the interval. Check whether this is also the case in your export. If one
  behavior often stops at the time when the next one starts, or less than one timestep
  before it, the stop is exclusive. Subtract one timestep from it, or 1 if the bounds
  are timestamps. Otherwise each interval is one timestamp too long, and intervals that
  follow each other overlap. A point event, whose start and stop are equal, keeps its
  stop.
- **Categories and background.** List all categories. One of them is the background, the
  label for time without a behavior of interest, here `background`.
- **Behaviors that can occur at the same time.** The categories of one `CategoryConfig`
  exclude each other. A rat can touch another one while it approaches it. Approach and
  contact then belong to separate targets, each with a background category. List the
  labels that can overlap, and for each target the scored sessions. A behavior that was
  scored in only some of the sessions also needs a separate target. Otherwise it can
  count as background in the other sessions.
- **Time without an interval.** If everything was scored, this time does not contain a
  behavior of interest and is background, the default (`gaps="background"`). If only a
  part was scored, the behavior in the rest is not known. Attach the table with
  `gaps="unlabeled"`. This time then does not have a category, and scores and draws by
  category leave it out. The scored time without a behavior needs intervals of
  `background` in this case. Find out whether the scorer marked this time, or which
  window was scored in full.
- **Individuals or dyads.** The columns that name the animals of an interval are called
  identity columns. The example has dyads, and each interval needs a `group` (the
  session), an `actor` and a `recipient`. In a dataset of individuals, an interval has a
  `group` and an `actor`, and a column `recipient` raises an error.
- **Ids of the animals and sessions.** The identity columns need the same ids as the
  tracks (`session_01`, `rat_a`, ...), listed in the same order. Another spelling or
  order raises a `ValueError`. For integer ids, use integer columns. Intervals of a dyad
  that is not in the dataset are ignored without an error, for example if an integer id
  is wrong or a rat was not tracked in this session.

<!-- agent-only -->
Cover everything the request asks for.
<!-- /agent-only -->
Every interval needs the right group, actor, recipient and category, and its bounds have
to be timestamps of the tracks.

## A complete script

Every table goes through the same steps. Convert the bounds to timestamps, add the
identity columns and the column `category`, and pass the table to `with_annotations`.
There is one section for bounds in seconds and one for bounds in timestamps. Use the one
that fits your table, and continue with "Table of intervals". If you have saved a clean
table with `cleaning_annotations.md`, you need neither. "Table of intervals" shows how to
load it. The sections after it are for partly scored tables and for behaviors that can
occur at the same time.

The lists in the examples have one entry per interval. In your script, take the columns
of the table that you read in their place. polars is installed with vassi, and you do not
need pandas.

### Ids and categories (`CategoricalDType`)

A categorical column has a fixed list of labels and stores each label as an integer
code. Create one `CategoricalDType` with this list for the rats, one for the sessions
and one for the categories, and use them for all columns. The ids are those of the
trajectory store, in its order.

```python
from vassi.columnar_store.dtype import CategoricalDType

RATS = ["rat_a", "rat_b", "rat_c"]
SESSIONS = ["session_01", "session_02"]
ETHOGRAM = ["background", "approach", "following", "attack"]

RAT_ID_DTYPE = CategoricalDType(RATS)
SESSION_DTYPE = CategoricalDType(SESSIONS)
CATEGORY_DTYPE = CategoricalDType(ETHOGRAM)
```

If you do not know which ids are in an export, `CategoricalDType.discover(labels)` lists
each label once, sorted, for at most 256 different labels. Print the result. A rat that
does not occur in the export is missing in the list, and `with_annotations` then raises
an error. Write out the categories yourself, because an export may not contain all of
them.

`CategoryConfig.from_dtype` takes the categories from the dtype of the column
`category`, and a category has the same code in both. `CategoryConfig(ETHOGRAM,
background="background")` gives the same config. The background can be at any position
in the list.

```python
from pathlib import Path

from vassi.containers import CategoryConfig
from vassi.containers.dataset import Dataset

dataset = Dataset.from_file(Path("rats.arrow"), element_type="dyad")
category_config = CategoryConfig.from_dtype(CATEGORY_DTYPE, background="background")
```

`with_column` accepts arrays only for numeric columns. The next function turns a list of
labels into a column, and every table below needs it several times.

```python
import numpy as np

from vassi.columnar_store.store import ColumnBuffer


def categorical_column(dtype, labels):
    buffer = ColumnBuffer(dtype, (len(labels),))
    buffer.extend(dtype.encode_array(np.array(labels)))
    return buffer.into_column()
```

### Bounds in seconds, for example from BORIS (`np.round`)

Divide each bound by the timestep and round the result to a whole number. The times in a
real export are usually between two timestamps, and rounding gives the closest one.
Here, the timestep is that of 30 captures per second. Take it from your data.

```python
start_seconds = np.array([1.01, 1.51, 1.99])
stop_seconds = np.array([1.47, 3.01, 3.49])  # inclusive

timestep_seconds = 1 / 30
starts = np.round(start_seconds / timestep_seconds).astype(np.int64)
stops = np.round(stop_seconds / timestep_seconds).astype(np.int64)
print(starts, stops)  # [30 45 60] [ 44  90 105]
```

If the stops are exclusive, use `np.maximum(starts, stops - 1)` as the stops. A point
event then labels one timestamp.

Timestamp 0 of the tracks has to be at time 0 of the log. If the timestamps are row
numbers and the first row is 2 seconds after the start of the log, subtract 2 from the
bounds in seconds first. If the tracks were saved with times that count from the start
of the log, do not subtract anything. `Dataset.from_file` divides these times by the
timestep. A track that starts at 12.48 seconds, with 25 rows per second, then starts at
timestamp 312. If the start is not a multiple of the timestep, the reference page of
`Dataset.with_annotations` describes what to subtract. To print the first timestamp of a
dyad, use
`dataset.get("session_01").get(("rat_a", "rat_b")).trajectory.start_timestamp`.

### Bounds in timestamps, for example from a CSV (`np.int64`)

If the bounds are already timestamps of the tracks, you need them only as int64 arrays.
These are the same three intervals:

```python
starts = np.array([30, 45, 60], dtype=np.int64)
stops = np.array([44, 90, 105], dtype=np.int64)  # inclusive
```

### Table of intervals (`QuantizedIntervalTable`)

A `QuantizedIntervalTable` contains the bounds as timestamps. In the example, `rat_a`
approaches and then attacks `rat_b`, and `rat_b` approaches `rat_c`. `with_column`
returns a new table.

```python
from vassi.tabular_intervals import QuantizedIntervalTable

groups = ["session_01", "session_01", "session_01"]
actors = ["rat_a", "rat_a", "rat_b"]
recipients = ["rat_b", "rat_b", "rat_c"]
behaviors = ["approach", "attack", "approach"]

observations = (
    QuantizedIntervalTable(starts, stops)
    .with_column("group", categorical_column(SESSION_DTYPE, groups))
    .with_column("actor", categorical_column(RAT_ID_DTYPE, actors))
    .with_column("recipient", categorical_column(RAT_ID_DTYPE, recipients))
    .with_column("category", categorical_column(CATEGORY_DTYPE, behaviors))
)
```

Save the table. The later guides load it from this file.

```python
observations.to_file(Path("observations.arrow"))
```

If you have saved the file with `cleaning_annotations.md`, leave out the bounds and the
two blocks above, and load the table:

```python
from vassi.tabular_intervals import QuantizedIntervalTable

observations = QuantizedIntervalTable.from_file(Path("observations.arrow"))
```

`with_annotations` attaches the table. `y` contains the labels as uint8 codes, with the
background between the intervals.

```python
annotated = dataset.with_annotations(observations, category_config=category_config)
labels = annotated.y
counts = annotated.num_samples_by_category()
print(counts)  # {'approach': 61, 'attack': 46, 'background': 1333}
```

Compare `counts` with your table. The count of a behavior should be the sum of
`stop - start + 1` over its intervals in timestamps. If it is smaller, or if the
behavior is missing in `counts`, some intervals are partly or completely outside the
tracks, or their dyad is not in the dataset. `with_annotations` ignores both without an
error. The counts do not show whether the intervals that are inside the tracks have the
right timestamps.

`with_annotations` also accepts an `IntervalTable` if all of its bounds are whole
numbers, such as `10.0` and `20.0`. It reads them as timestamps, even if they are
seconds.

### Partly scored time (`gaps="unlabeled"`)

If the table covers only the time that was scored, with `background` intervals where
none of the behaviors occurred, pass `gaps="unlabeled"`. `y` is then a float32 array
with NaN at the unlabeled timestamps, and the mask `labeled` is `True` at all others.
Select the labeled timestamps before you compare or convert the codes. For NaN,
`y != code` is true with every code, and a conversion to `uint8` can give the code of a
category.

```python
sparse = dataset.with_annotations(
    observations, category_config=category_config, gaps="unlabeled"
)
codes = sparse.y[sparse.labeled].astype(np.uint8)
counts = sparse.num_samples_by_category()  # labeled timestamps only
```

Check that `counts` contains `background`. Here it does not, because `observations` does
not have background intervals, and your table would need some. Without them, a
classifier does not get any examples of time without a behavior. The F1 of the behaviors
can also be too high, because a behavior that is predicted between the intervals does
not count as wrong. If a window was scored in full, `densify` adds the background
intervals (`cleaning_annotations.md`).

Some tables mark time that was not scored with a label such as `undefined`. Remove these
rows before you build the columns, and do not list the label in the ethogram. A listed
label becomes a category like any other.

### Behaviors that can occur at the same time (`MultiTargetDataset`)

A target is a set of categories that exclude each other, one of them the background.
Each target has a table and a config. In the example, approach and contact are two
targets. Both were scored as yes or no, and their background is `none`. A target can also
have more categories. For the whole ethogram, use `observations` and `category_config`.

Each table has the same identity columns as before. Its column `category` uses the
categories of its target. The first table contains the two approaches:

```python
APPROACH_DTYPE = CategoricalDType(["none", "approach"])

approach = (
    QuantizedIntervalTable(
        np.array([30, 60], dtype=np.int64), np.array([44, 105], dtype=np.int64)
    )
    .with_column("group", categorical_column(SESSION_DTYPE, ["session_01"] * 2))
    .with_column("actor", categorical_column(RAT_ID_DTYPE, ["rat_a", "rat_b"]))
    .with_column("recipient", categorical_column(RAT_ID_DTYPE, ["rat_b", "rat_c"]))
    .with_column("category", categorical_column(APPROACH_DTYPE, ["approach"] * 2))
)
```

A contact is scored for the rat that touches the other one with its snout or a paw. Here,
`rat_a` touches `rat_b` during its approach and its attack:

```python
CONTACT_DTYPE = CategoricalDType(["none", "contact"])

contact = (
    QuantizedIntervalTable(
        np.array([40, 55], dtype=np.int64), np.array([54, 70], dtype=np.int64)
    )
    .with_column("group", categorical_column(SESSION_DTYPE, ["session_01"] * 2))
    .with_column("actor", categorical_column(RAT_ID_DTYPE, ["rat_a", "rat_a"]))
    .with_column("recipient", categorical_column(RAT_ID_DTYPE, ["rat_b", "rat_b"]))
    .with_column("category", categorical_column(CONTACT_DTYPE, ["contact", "none"]))
)
```

Pass two mappings from the names of the targets, one to the tables and one to the
configs. The result is a `MultiTargetDataset`. Its `y` and `labeled` have one column per
target, in the order of the configs.

```python
tables = {"approach": approach, "contact": contact}
configs = {
    "approach": CategoryConfig.from_dtype(APPROACH_DTYPE, background="none"),
    "contact": CategoryConfig.from_dtype(CONTACT_DTYPE, background="none"),
}
both = dataset.with_annotations(tables, category_config=configs)
print(both.y.shape)  # (1440, 2)
```

`target(name)` returns the `AnnotatedDataset` of one target. You need it for everything
that works on a single target, such as a `Sampler`, `num_samples_by_category`, or a loop
over the groups. A row index is the same dyad and timestamp in all targets.

### Sessions scored for only some targets (`densify`)

`gaps` applies to all targets. If a session was scored for only some of them, pass
`gaps="unlabeled"`. A target without intervals in this session is then unlabeled there.
With the default, the whole session is background for this target. If a target was not
scored in any session, leave its table out of the mapping. It is then unlabeled in the
whole dataset, and with the default the call raises a `ValueError`.

With `gaps="unlabeled"`, every table needs its background intervals. If a window was
scored in full, `densify` adds them. `within` is a table with one row per scored dyad
and the window as its bounds. In the example, the window of every dyad starts at 0 and
stops at 119, the last timestamp of each session:

```python
rows = [
    (session, actor, recipient)
    for session in SESSIONS
    for actor in RATS
    for recipient in RATS
    if actor != recipient
]
groups, actors, recipients = zip(*rows)
windows = (
    QuantizedIntervalTable(
        np.zeros(len(rows), dtype=np.int64), np.full(len(rows), 119, dtype=np.int64)
    )
    .with_column("group", categorical_column(SESSION_DTYPE, groups))
    .with_column("actor", categorical_column(RAT_ID_DTYPE, actors))
    .with_column("recipient", categorical_column(RAT_ID_DTYPE, recipients))
)
```

`densify` cuts the intervals of a dyad to its window. A dyad without a behavior in its
window gets one background interval, and the intervals of dyads that are not in `within`
are dropped. `cleaning_annotations.md` describes the other forms of `within`. Contact
was scored in `session_01` only, and its windows are the rows of this session:

```python
DYAD = ["group", "actor", "recipient"]
in_session_01 = windows.column("group") == SESSION_DTYPE.encode("session_01")
filled = {
    "approach": approach.densify(DYAD, within=windows, defaults={"category": "none"}),
    "contact": contact.densify(
        DYAD, within=windows.select_mask(in_session_01), defaults={"category": "none"}
    ),
}
```

Attach the tables, and count the labels of each target:

```python
partly_scored = dataset.with_annotations(
    filled, category_config=configs, gaps="unlabeled"
)
print(partly_scored.labeled.sum(axis=0))  # [1440  720]
counts = {
    name: partly_scored.target(name).num_samples_by_category() for name in configs
}
```

Save each table to a file. `several_targets.md` starts from `approach.arrow` and
`contact.arrow`.

```python
for name, table in filled.items():
    table.to_file(Path(f"{name}.arrow"))
```

## Intervals from a label column (`extract_observations`)

If the tracks already have a categorical column with one label per timestamp, for
example from a classifier, `extract_observations` converts it to a
`QuantizedIntervalTable`. Each uninterrupted stretch of one label becomes one interval,
and its `stop` is the last timestamp with this label. The table has the column
`category` and the identity columns. You can inspect it, or pass it to
`with_annotations` as it is. In a dataset of dyads, the function reads the column of the
actor, and the dyads of this actor with all other rats get the same labels. Save the
table for the later guides with `observations.to_file(Path("observations.arrow"))`.

`tracked` stands for your `Dataset`, whose tracks have the categorical column
`behavior`:

```python
from vassi.containers import extract_observations

observations = extract_observations(tracked, column="behavior")
annotated = tracked.with_annotations(observations, category_config=category_config)
```

A label column can have a label for time that was not scored, such as `undefined`.
`exclude` leaves out its intervals and removes it from the labels of the column
`category`. The config has to list the remaining labels in the same order. Pass
`gaps="unlabeled"` too, because the excluded time becomes background with the default.
In the example, the column `review` has the labels of `ETHOGRAM`, and `undefined` where
the behavior was not scored.

```python
scored = extract_observations(tracked, column="review", exclude=["undefined"])
partly = tracked.with_annotations(
    scored, category_config=category_config, gaps="unlabeled"
)
```

## Mistakes to avoid

### Wrong results without an error

- **Whole seconds that are not converted.** An interval from 1 to 3 seconds labels the
  timestamps 1 to 3. Convert every time to timestamps first.
- **Conversion of bounds that are already timestamps.** They are divided by the
  timestep, and 30 becomes 900. Use them as they are.
- **A wrong timestep or an offset.** The intervals are at the wrong timestamps, and the
  part outside the tracks is lost. Comparing the counts with the table (see "Table of
  intervals") finds only this part.
- **The default `gaps` for time that was not scored.** This time becomes background, and
  the predictions of a behavior in it count as errors. Pass `gaps="unlabeled"`.
- **`gaps="unlabeled"` without background intervals.** The dataset does not have any
  background, and the F1 of the behaviors can be too high (see "Partly scored time").

### Errors

- **`ValueError: interval bounds are not all integer-valued`.** You passed an
  `IntervalTable` with times. Round them to timestamps as in "Bounds in seconds".
- **`TypeError: start must be a 1-D array of dtype int64`.** If the bounds are times,
  convert them as in "Bounds in seconds". `astype(np.int64)` alone cuts off the decimals
  and does not divide by the timestep. For a list of timestamps, use
  `np.array(starts, dtype=np.int64)`.
- **`ValueError: the interval in row ... starts at ... and stops at ...`.** This happens
  if you subtract 1 from the stop of a point event. Use `np.maximum(starts, stops - 1)`.
- **`ValueError: column 'actor' must have the categories of the ids`.** The message lists
  up to ten ids of the tracks and of the column, and the first place where they differ.
  Build the `CategoricalDType` of the column from the ids of the tracks, in their order.
- **`TypeError: data for column 'category' must be an array`, or `ValueError: column
  'category' has dtype int64, expected categorical`.** You passed labels or codes to
  `with_column`. Build the column with `categorical_column`.
- **`ValueError: column 'category' must have the categories of category_config`.** The
  column and the config were built from different lists. Use one `CategoricalDType` for
  both (see "Ids and categories").
- **`ValueError: the intervals of group ... overlap within its timestamps`.** The `stop`
  is part of the interval, and the intervals 5 to 12 and 12 to 20 overlap. If most
  intervals that follow each other share a timestamp in this way, the stops are exclusive
  (see "Decide first"). If the same time has two labels that exclude each other,
  `QuantizedIntervalTable.resolve` with `group_by` keeps one interval at each timestamp of
  a dyad (`cleaning_annotations.md`). Behaviors that can occur at the same time go into
  separate targets, because `resolve` would cut one of them.
- **`KeyError: "no column '...'"` in `extract_observations`.** The function reads the
  columns of the tracks. `with_annotations` does not add its labels to them.
  `annotated.annotations` returns these labels as a table of intervals.

## Next step

`extraction_pipeline.md` computes the features of the annotated dataset and draws the
training data `(X, y)`, with a chosen number of rows for each category. `sampling.md`
explains the `Sampler` in detail, and `feature_config.md` describes how to define the
features. For a dataset with several targets, continue with `several_targets.md` after
`extraction_pipeline.md`.
