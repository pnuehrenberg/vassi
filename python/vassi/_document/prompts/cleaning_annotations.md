# Cleaning messy behavior annotations

Clean up an exported behavior log (duplicates, disagreements between annotators, times
between two timestamps, intervals split into short pieces) and get one annotation table
without overlaps.

The example is a log about the three arena rats of `import_external_tracks.md`, with the
start and the stop of each interval in seconds. A person and a predictor both labeled
some of the time and disagree, and some intervals are split into several rows. The guide
turns this log into a `QuantizedIntervalTable`, whose bounds are whole numbers, the
timestamps of the loaded tracks. `import_annotations.md` then attaches it to the dataset
with `with_annotations`. All steps are methods of the tables in
`vassi.tabular_intervals`. You do not need the `groupby` of pandas or the `group_by` of
polars for them.

<!-- agent-only -->
## Pull the reference for this prompt

Run these commands in order where vassi is installed, or put `uv run` before each. Add
`--clipboard` if the user passes the output on to you.

```bash
# list the interval layer, signatures and one line each
vassi document vassi.tabular_intervals --index

# list the column dtypes
vassi document vassi.columnar_store.dtype --index

# list the column store
vassi document vassi.columnar_store.store --index

# the unquantized cleaning operations, in full
vassi document vassi.tabular_intervals.IntervalTable.merge \
  vassi.tabular_intervals.IntervalTable.quantize \
  vassi.tabular_intervals.IntervalTable.with_column

# the quantized ones, in full
vassi document vassi.tabular_intervals.QuantizedIntervalTable.merge \
  vassi.tabular_intervals.QuantizedIntervalTable.resolve \
  vassi.tabular_intervals.QuantizedIntervalTable.aggregate \
  vassi.tabular_intervals.QuantizedIntervalTable.densify \
  vassi.tabular_intervals.QuantizedIntervalTable.dequantize

# the types for the `category` column, in full
vassi document vassi.columnar_store.dtype.CategoricalDType \
  vassi.columnar_store.store.ColumnBuffer vassi.columnar_store.store.Column

# saving the clean table, in full
vassi document vassi.tabular_intervals.QuantizedIntervalTable.to_file
```

The `--index` listings show which other symbols exist. Pull the page of a symbol in
full, as the later commands do, before you use it.

For the next step, which attaches the clean table, read `import_annotations.md` and pull
`vassi.containers.CategoryConfig` and
`vassi.containers.dataset.Dataset.with_annotations`.

## The task prompt

> I scored approach, following and attack for my arena rats and exported a behavior log,
> but it is a mess. A predictor and I both labeled some of the time, and we disagree. I
> split single approach intervals into several rows by accident, and the same behavior
> shows up as touching intervals. The start and stop times are in seconds and do not
> match the timestamps. A few stretches of one behavior were logged as several short
> intervals with tiny gaps. Clean it into one annotation table that I can attach to the
> dataset.
<!-- /agent-only -->

## Decide first

<!-- agent-only -->
Confirm with the user whatever the request leaves open. Ask for the timestep, and do not
assume it. Have the user paste the config or a sample of the export if you need it.
<!-- /agent-only -->
Settle these points before you write code. With a wrong timestep, the intervals are at
the wrong timestamps, and `with_annotations` still accepts them without an error.

- **Unit of the bounds and the timestep.** The bounds are seconds, milliseconds, or
  timestamps as whole numbers. For a time you need the timestep of the tracks in the
  same unit. This is the time between two timestamps, for example `1/30` seconds for 30
  captures per second. Look it up in your data. Step 3 divides the bounds by it. The
  time also has to start at the same moment as the timestamps of the tracks. An offset
  moves all intervals, without an error. If you know the offset, correct the bounds
  first.
- **Duplicates or conflicts.** Join overlapping rows with the same label with `merge`
  (step 2). Different labels for the same time are a conflict, and `resolve` keeps the
  one with the higher priority (step 4). Find out which column has the priority, for
  example a confidence, and whether the higher or the lower value should win. Usually a
  person has priority over a predictor. Give the person the higher number and keep the
  default `priority_order="higher"`. Labels that can occur at the same time are neither
  duplicates nor conflicts. Make a separate table for each set of labels that exclude
  each other, and clean them one by one. `import_annotations.md` attaches them as
  targets.
- **Dyad of each interval.** A log of several rats needs columns for the group, the actor
  and the recipient of each interval. Pass their names to `merge`, `resolve`,
  `aggregate`, `densify` and `check` as `group_by`. Otherwise these methods treat the
  intervals of all rats as one series.
- **Background category.** The label for time without a behavior of interest, here
  `background`. `aggregate` needs its name to leave it out of the bouts.
- **Inclusive or exclusive stop.** In a `QuantizedIntervalTable`, the timestamp `stop` is
  part of the interval. Check whether this is also the case in your export. If the stop
  is exclusive there, subtract one timestep from it. Otherwise each interval is one
  timestamp too long. A point event, whose start and stop are equal, keeps its stop.
- **Bouts.** Decide whether several short intervals of a behavior with short gaps between
  them are one bout. If they are, choose the largest gap in timestamps, the `max_gap` of
  `aggregate` (see "Short intervals as bouts").
- **Rows for the background.** Usually you do not need them. By default,
  `with_annotations` counts all time between the intervals as background. Add them with
  `densify` if you attach the table with `gaps="unlabeled"` and a window was scored in
  full, or if other software needs a table without gaps (see "Mistakes to avoid").

## A complete script

The code blocks of the five steps run in order as one script. The table lists the methods
that the script calls, in their order. The last two are optional and not part of it.

| Method | Effect | Explained in |
|---|---|---|
| `merge` on the category and the priority | Joins the pieces of one interval. | step 2 |
| `quantize` | Converts seconds to timestamps. Round the bounds before you build the table. | steps 1 and 3 |
| `resolve` | Keeps the label with the highest priority where labels overlap. | step 4 |
| `select_metadata_columns` | Drops the priority, which `with_annotations` does not accept. | step 5 |
| `merge` on the category | Joins intervals with the same label, for example of two scorers. | step 5 |
| `check` | Raises an error if two intervals of one dyad overlap. | step 5 |
| `aggregate`, optional | Groups short intervals with short gaps into bouts, in a separate table. | "Short intervals as bouts" |
| `densify`, optional and always last | Adds rows for the time without a behavior. | "Decide first" |

<!-- agent-only -->
The same order as calls:

```text
merge(group_by=DYAD, condition=["category", "priority"]) -> quantize(timestep)
     -> resolve("priority", group_by=DYAD) -> drop the priority column
     -> merge(group_by=DYAD, condition=["category"])
     -> check(DYAD)            (aggregate is optional; densify is optional and last)
```
<!-- /agent-only -->

`merge` works on seconds and on timestamps. `resolve`, `aggregate`, `densify` and
`dequantize` exist only on `QuantizedIntervalTable` and come after `quantize`. The rows
do not have to be sorted for any of these methods.

### 1. Log as a table (`IntervalTable`)

A categorical column has a fixed list of labels and stores each label as an integer
code. The ids of the sessions and the rats are those of the trajectory store, in its
order. The categories are those of the `CategoryConfig` with which you attach the table.

```python
from vassi.columnar_store.dtype import CategoricalDType

ETHOGRAM = ["background", "approach", "following", "attack"]
CATEGORY_DTYPE = CategoricalDType(ETHOGRAM)
SESSION_DTYPE = CategoricalDType(["session_01", "session_02"])
RAT_ID_DTYPE = CategoricalDType(["rat_a", "rat_b", "rat_c"])
```

This function makes a column from a list of labels, as in `import_annotations.md`:

```python
import numpy as np

from vassi.columnar_store.store import ColumnBuffer


def categorical_column(dtype, labels):
    buffer = ColumnBuffer(dtype, (len(labels),))
    buffer.extend(dtype.encode_array(np.array(labels)))
    return buffer.into_column()
```

The example has four intervals, and each list has one entry per interval. In your
script, take the columns of the table that you read with polars or pandas and convert
them to numpy arrays. `rat_a` approaches `rat_b` in two rows, and the attack overlaps
them. The person has the priority 2 and the predictor the priority 1.

```python
start_seconds = np.array([1.01, 2.01, 1.49, 1.99])
stop_seconds = np.array([2.01, 3.01, 2.99, 3.49])  # inclusive
actors = ["rat_a", "rat_a", "rat_a", "rat_b"]
recipients = ["rat_b", "rat_b", "rat_b", "rat_c"]
behaviors = ["approach", "approach", "attack", "approach"]
priorities = np.array([1, 1, 2, 1], dtype=np.int64)
```

The times in a real export are usually between two timestamps. Round them to the nearest
multiple of the timestep. If the stop is exclusive, subtract the timestep before you
round, except for point events. Here, the timestep is that of 30 captures per second.
Take it from your data. With a wrong value, the intervals are at the wrong timestamps.

```python
timestep_seconds = 1 / 30
starts = np.round(start_seconds / timestep_seconds) * timestep_seconds
stops = np.round(stop_seconds / timestep_seconds) * timestep_seconds
print(starts, stops)  # [1.  2.  1.5 2. ] [2.  3.  3.  3.5]
```

All intervals of the example are in `session_01`:

```python
from vassi.tabular_intervals import IntervalTable

log = (
    IntervalTable(starts, stops)
    .with_column("group", categorical_column(SESSION_DTYPE, ["session_01"] * 4))
    .with_column("actor", categorical_column(RAT_ID_DTYPE, actors))
    .with_column("recipient", categorical_column(RAT_ID_DTYPE, recipients))
    .with_column("category", categorical_column(CATEGORY_DTYPE, behaviors))
    .with_column("priority", priorities)
)
```

### 2. Pieces of one interval (`merge`)

The two `approach` rows of `rat_a` share the bound 2.0 and are one interval. The `attack`
row overlaps them and has to stay a separate row. `rat_b` approaches at the same time in
another dyad. `merge` joins rows that overlap or share a bound if they have the same dyad
(`group_by`), and the same category and priority (`condition`).

Different rats act at the same time, and their intervals may overlap. Pass `DYAD` as
`group_by` to every method that takes it. Without it, `merge` and `aggregate` join the
intervals of different rats and `resolve` cuts them, without an error.

```python
DYAD = ["group", "actor", "recipient"]
pieces = log.merge(group_by=DYAD, condition=["category", "priority"])
```

`pieces` has three rows: the approach of `rat_a` from 1.0 to 3.0, its attack from 1.5 to
3.0, and the approach of `rat_b` from 2.0 to 3.5. Without `group_by`, both approaches
become one row of `rat_a` from 1.0 to 3.5.

A row that `merge` returns has the other columns of the earliest interval in it. Merge on
the priority as well before you call `resolve`. Otherwise an interval of the person that
starts after an overlapping one of the predictor gets the priority of the predictor. A
log without overlapping labels does not need a priority or `resolve`, and one merge on
the category is enough.

### 3. Seconds to timestamps (`quantize`)

`quantize(timestep_seconds)` divides each bound by the timestep and returns
`(QuantizedIntervalTable, factor)`, where `factor` is the timestep that you passed. The
new bounds are timestamps as whole numbers. Each bound has to be a multiple of the
timestep. Otherwise `quantize` does not round it and raises a `ValueError` (`boundary ...
is not a multiple of the conversion factor ...`). After the rounding of step 1, it also
accepts a wrong timestep without an error.

```python
quantized, _ = pieces.quantize(timestep_seconds)
```

The three rows now go from 30 to 90, from 45 to 90 and from 60 to 105.

### 4. Conflicts between labels (`resolve`)

`resolve("priority", group_by=DYAD)` keeps one interval at each timestamp of a dyad, the
one with the highest priority. The other one is cut, or split into two rows if it
continues on both sides. With `priority_order="lower"` the lowest value wins, and with
`drop_partial=True` an interval that loses any timestamp is dropped completely. If the
priorities are equal, the interval in the later row of the table is kept. A `merge` with
`"category"` in `condition` orders the rows of a dyad by category. After it, the category
that comes later in `ETHOGRAM` is kept.

```python
resolved = quantized.resolve("priority", group_by=DYAD)
```

The approach of `rat_a` now stops at 44, one timestamp before its attack starts. `rat_b`
keeps its interval. Without `group_by`, it is cut to the timestamps from 91 to 105.

### 5. Table without overlaps (`check`)

`with_annotations` does not accept a priority, and `select_metadata_columns` drops it.
If two scorers gave the same label to the same time, `resolve` can return two pieces
next to each other. A second `merge`, on the category alone, joins them. `check` raises
an error if two intervals of one dyad overlap.

```python
clean = resolved.select_metadata_columns([*DYAD, "category"])
clean = clean.merge(group_by=DYAD, condition=["category"])
clean.check(DYAD)
```

`clean` has three rows: `rat_a` approaches from 30 to 44 and attacks from 45 to 90, and
`rat_b` approaches from 60 to 105. Save the table as it is, without filled gaps.
`import_annotations.md` loads this file and attaches the table to the dataset.

```python
from pathlib import Path

clean.to_file(Path("observations.arrow"))
```

`dequantize` with the same timestep converts the bounds back to seconds, for example to
inspect them. They can differ from the original seconds by float rounding, and by the
rounding of step 1.

```python
back_to_seconds = clean.dequantize(timestep_seconds)
```

## Other options

The script above works without them.

### Short intervals as bouts (`aggregate`)

If one stretch of a behavior was logged as several short intervals,
`aggregate(max_gap, group_by=, background=)` groups them into bouts. An interval joins a
bout if at most `max_gap` timestamps lie between the furthest `stop` in the bout and the
`start` of the interval (`start - furthest_stop - 1 <= max_gap`). An interval inside an
earlier one does not change this distance for the next interval. `background` names the
column and the label of the rows that are left out of the bouts.

The example has three intervals of `rat_a` and one of `rat_b`, with the actors and
recipients of step 1:

```python
from vassi.tabular_intervals import QuantizedIntervalTable

short = (
    QuantizedIntervalTable(
        np.array([30, 50, 100, 60], dtype=np.int64),
        np.array([45, 90, 110, 80], dtype=np.int64),
    )
    .with_column("group", categorical_column(SESSION_DTYPE, ["session_01"] * 4))
    .with_column("actor", categorical_column(RAT_ID_DTYPE, actors))
    .with_column("recipient", categorical_column(RAT_ID_DTYPE, recipients))
    .with_column(
        "category",
        categorical_column(
            CATEGORY_DTYPE, ["approach", "approach", "background", "approach"]
        ),
    )
)
```

With `group_by=DYAD`, a bout can contain intervals of different categories. Add
`"category"` for bouts of one category each. The call returns
`(bouts, intervals_with_ids)`. The first table has one row per bout. The second one has
the original rows. The column `bout_id` in both names the bout and counts from 0 in each
group of `group_by`. Background rows have the `bout_id` -1.

```python
bouts, with_ids = short.aggregate(
    max_gap=10, group_by=[*DYAD, "category"], background=("category", "background")
)
```

The gap between the two approaches of `rat_a` is 50 - 45 - 1 = 4 timestamps, and they
are one bout from 30 to 90. The bout of `rat_b` goes from 60 to 80.

### Adjacent intervals on timestamps (`merge`)

After `quantize`, `merge` joins more intervals than on seconds. `[0, 5]` and `[5, 10]`
both contain 5 and are joined in either table. `[0, 5]` and `[6, 10]` do not share a
timestamp, but none lies between them. The `merge` of a `QuantizedIntervalTable` joins
them too (`start - furthest_stop <= 1`), and that of an `IntervalTable` keeps them
separate.

```python
adjacent = QuantizedIntervalTable(
    np.array([0, 6], dtype=np.int64), np.array([5, 10], dtype=np.int64)
)
print(len(adjacent.merge()))  # 1
print(len(adjacent.dequantize(1.0).merge()))  # 2
```

## Mistakes to avoid

### Wrong results without an error

- **A merge on the category alone before `resolve`.** For example, the predictor
  (priority 1) labels approach (0, 10) and attack (12, 30), and the person (priority 2)
  labels approach (5, 15). Merged on the category, the approach (0, 15) has priority 1,
  and `resolve` cuts it to (0, 11). Merged on the category and the priority, resolved and
  merged again, it is (0, 15) and the attack starts at 16.
- **A missing `group_by`.** `merge` and `aggregate` join the intervals of different
  dyads, and `resolve` cuts them.
- **A plain `densify` for `gaps="unlabeled"`.** Time that was not scored then counts as
  background. If a window was scored in full, `densify(["group", "actor",
  "recipient"], within=(first, last), defaults={"category": "background"})` fills only
  the gaps in this window. It cuts the table to the window, and a dyad without an interval
  in the window does not get a row. To fill these dyads as well, or to use another window
  for each dyad, pass a `QuantizedIntervalTable` as `within`. It has one row per scored
  dyad with the window and the three identity columns. List every scored dyad, because
  the intervals of a dyad that is missing there are dropped. With the default
  `gaps="background"` you do not need `densify`, because `with_annotations` fills the
  gaps itself.
- **Bouts attached with `gaps="unlabeled"`.** `with_annotations` accepts the bouts once
  you drop `bout_id`. They do not include the background rows, and a bout covers the gaps
  inside it. The dataset then does not have any background, and time that was not scored
  is labeled with a behavior. Attach the intervals instead.
- **A table with filled gaps as the only copy.** The background rows from `densify` look
  the same as scored background, also in a CSV from `to_csv`. If you later score another
  behavior in this time, its intervals overlap the added rows, and `with_annotations`
  raises an error. Save the table without filled gaps, as CSV for other software or with
  `to_file` as an Arrow file, which also keeps the column types (`from_file` reads it).
  Run `densify` as the last step.

### Errors

- **`ValueError: overlapping intervals ...`.** `densify` and `check` raise it if two
  intervals of a group overlap. Join intervals of the same category with `merge` and
  `condition=["category"]`, and use `resolve` for different categories. Without
  `condition`, `merge` joins these too and keeps the category of the earliest interval.
  `check()` without `group_by` also raises the error for different rats that act at the
  same time. Pass `DYAD` in this case, and do not change the table.
- **`ValueError: the intervals of group ... overlap within its timestamps`.**
  `with_annotations` raises it. This can happen with your own `groupby` code if it treats
  `[0, 5]` and `[5, 10]` as separate. Both contain timestamp 5. Use `merge` and `resolve`,
  which count the `stop` as part of the interval, and `check` the table.
- **`ValueError: the interval in row ... starts at ... and stops at ...`.** This happens
  if you subtract the timestep from the exclusive stop of an interval that is shorter than
  one timestep. Set the stop to the start in this case.
- **`DTypeError: column 'priority' has dtype FloatDType`.** `merge` accepts whole numbers
  and categories in `group_by` and `condition`. If the priority is a decimal number, leave
  out the first `merge`. `resolve` accepts it, and the second `merge` joins the pieces.
- **`ValueError: missing default value for column 'priority'`.** `densify` needs a value
  in `defaults` for every column that is not in `group_by`, except the bounds.
- **`AttributeError` for a method of the other table.** `resolve`, `aggregate`, `densify`
  and `dequantize` do not exist on `IntervalTable`, and `quantize` does not exist on
  `QuantizedIntervalTable`.

## Next step

`import_annotations.md` attaches the clean table with `with_annotations` and a
`CategoryConfig`. The result is an `AnnotatedDataset`, from which
`extraction_pipeline.md` and `sampling.md` draw the training data `(X, y)`.
