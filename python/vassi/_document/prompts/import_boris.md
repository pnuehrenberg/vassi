# Importing annotations from BORIS

Attach the events that you scored in BORIS to the tracks, and build an annotated dataset for
training.

The script `import_boris.py` reads the aggregated events of all observations. It writes the
file `observations.arrow`, a table with one row per interval, which vassi attaches to the
tracks in `rats.arrow`. The example uses the three rats of the other guides. Approach,
following and attack were scored for each ordered pair of rats.

<!-- agent-only -->
## Pull the reference for this prompt

Download the script from the address below "A complete script" into the folder with the
exported file, and read it. Do not write another reader if you have the script. Change only
the names at its top.

If you cannot open the address, ask the user for the file `import_boris.py`. Without it, read
the columns in step 1 with polars, subtract the offset, and continue with "Bounds in seconds"
in `import_annotations.md`.

```bash
# attaching the table that the script writes, in full
vassi document vassi.containers.dataset.Dataset.with_annotations \
  vassi.containers.CategoryConfig \
  vassi.tabular_intervals.QuantizedIntervalTable.from_file
```

For the next step, read `extraction_pipeline.md`.

## The task prompt

> I scored approach, following and attack of my arena rats in BORIS, with the recipient as
> a modifier. Attach these annotations to my tracks so that I can train a classifier.
<!-- /agent-only -->

## Decide first

<!-- agent-only -->
Confirm with the user whatever the request leaves open. Ask where the recipient is, how many
frames per second the videos have, and whether each video was scored in full.
<!-- /agent-only -->
Settle these points before you run the script. If the subject is not the actor, the script
does not raise an error, and a classifier is trained on wrong labels.

- **Actor.** The script takes the subject of an event as the actor.
- **Recipient.** BORIS does not have a field for the recipient. It can be a modifier of the
  behavior, or a part of its name, such as `approach_rat_b`. If your events have neither,
  the export does not contain the recipient, and you have to add it in BORIS.
- **Behaviors without a recipient.** They belong in a dataset of individuals. Run the script
  once for the behaviors of dyads and once for those of single animals (step 2).
- **Names.** The observations need the names of the sessions in your tracks, and the
  subjects and recipients those of the animals.
- **Frames per second.** BORIS exports seconds, and the timestamps of the tracks are the
  numbers of the frames. With a wrong value, the intervals are at the wrong timestamps.
- **Time without an event.** If you scored the whole video, this time is background. If you
  scored only a part of it, the behavior in the rest is not known. In this case, read "Partly
  scored time" in `import_annotations.md` before step 4.
- **Sessions that you did not score.** A session of the tracks without events becomes
  background completely. Write the tracks of these sessions to another file, as `import_sleap.md`
  and `import_deeplabcut.md` describe for `STORE`.

## A complete script

Open the script [`import_boris.py`](https://raw.githubusercontent.com/pnuehrenberg/vassi/main/scripts/import_boris.py),
and save it in the folder with your file.

### 1. Export from BORIS (`Aggregated events`)

Export the events with `Observations > Export events > Aggregated events`, and choose the
format TSV. Select all observations. They are written to one file.

The file has one row for each event. The script reads the columns `Observation id`,
`Subject`, `Behavior`, `Modifier #1`, `Start (s)`, `Stop (s)` and `Time offset (s)`. These
are the names in BORIS 9 and 10.

### 2. Names at the top of the script (`RECIPIENT`)

Change the names at the top:

- `FILE` is the name of your file.
- `SESSIONS` and `RATS` list the sessions and the animals in the tracks. They need the same
  order as `FILES` and `RATS` in the script that wrote the tracks.
- `ETHOGRAM` lists the background and all behaviors that you import.
- `RECIPIENT` is the column with the recipient: `"Modifier #1"` for the first modifier, or
  `"Behavior"` if it is the last part of the name of the behavior. The script then removes
  it from the name, and `approach_rat_b` becomes `approach`. For the behaviors of single
  animals, write `None`, list those of dyads in `LEFT_OUT`, and write another file in
  `OBSERVATIONS`. In this case, `LEFT_OUT` needs the whole names, such as `approach_rat_b`.
- `LEFT_OUT` lists the behaviors in the file that you do not import. If the script removes the
  recipient from the names, list them without it.
- `FRAMES_PER_SECOND` is the number of frames per second of the videos. All videos need the same
  number.
- `OBSERVATIONS` is the file to write.

### 3. File with the intervals (`observations.arrow`)

Run the script with `python import_boris.py`, or with `uv run import_boris.py`. If you run it
again, it replaces `observations.arrow`. It prints the sessions without events. All of their
time is background.

BORIS adds the time offset of an observation to its times, and the script subtracts it. The
times then count from the start of the video, as the frames of SLEAP and DeepLabCut do. If
an observation has several videos one after the other, the times count from the start of the
first one, and the timestamps of your tracks have to do the same.

The script multiplies the times by the frames per second and rounds them to timestamps. The
stops of BORIS are exclusive. A behavior stops at the time when the next one starts, or 0.001
seconds before it. In vassi, the timestamp `stop` is a part of the interval, and the script
subtracts one timestamp. A point event gets one timestamp. Because of the rounding, one
timestamp of background can remain between two behaviors that follow each other.

### 4. Annotated dataset (`with_annotations`)

`with_annotations` attaches the table to the tracks. The result is an `AnnotatedDataset`,
with the background between the intervals.

```python
from pathlib import Path

from vassi.containers import CategoryConfig
from vassi.containers.dataset import Dataset
from vassi.tabular_intervals import QuantizedIntervalTable

dataset = Dataset.from_file(Path("rats.arrow"), element_type="dyad")
observations = QuantizedIntervalTable.from_file(Path("observations.arrow"))
annotated = dataset.with_annotations(
    observations,
    category_config=CategoryConfig(
        ["background", "approach", "following", "attack"],  # as in ETHOGRAM
        background="background",
    ),
)
print(annotated.num_samples_by_category())
```

For the behaviors of single animals, use `element_type="individual"`, the file and the
categories that you wrote in `OBSERVATIONS` and `ETHOGRAM` for them.

Compare the numbers of timestamps with your events. If one is too small, some intervals are
outside the tracks, or their dyad is not in the dataset. `with_annotations` ignores both
without an error.

If behaviors can occur at the same time, run the script once for each set of behaviors that
exclude each other, with the others in `LEFT_OUT` and another file in `OBSERVATIONS`.
"Behaviors that can occur at the same time" in `import_annotations.md` attaches several
tables.

## Mistakes to avoid

### Wrong results without an error

- **Actor and recipient swapped.** The reverse dyad gets the labels. Compare some intervals
  with the video.
- **A wrong number of frames per second, or videos with different numbers.** The error grows
  with the time in the video. Compare an interval at the end of each video with the frames.
- **A session without events that you did not score.** It is background, and a classifier is
  trained on it. See "Decide first".
- **An independent variable with the name `Subject` or `Behavior`.** The script reads it in
  place of the subject or the behavior. Rename it in BORIS before the export.

### Errors

- **`ValueError: events without another rat as the recipient: ...`.** The message shows the
  events. The recipient has to be another animal than the actor, with a name in `RATS`. Add
  behaviors of single animals to `LEFT_OUT`, or correct the recipient in BORIS. The value
  `None` of a modifier means that none was chosen. A modifier with several animals, such as
  `rat_b,rat_c`, needs one event for each.
- **`ValueError: '...' is no category`.** The file has a session, an animal or a behavior that
  is not in `SESSIONS`, `RATS` or `ETHOGRAM`. Correct the name, or add it. Export only the
  observations of sessions with tracks.
- **`ValueError: column 'category' must have the categories of category_config ...`.** The list
  in step 4 is not that of `ETHOGRAM`.
- **`ValueError: column '...' must have the categories of the ids`.** `SESSIONS` or `RATS` has
  another order than in the tracks, or other names.
- **`ValueError: the intervals of group ... overlap within its timestamps`.** Two behaviors of
  a dyad have the same timestamp. If they can occur at the same time, see step 4. Otherwise,
  correct them in BORIS.
- **`ValueError: events without a time: ...`.** The message shows the events. Their start, stop
  or time offset is empty or not a number. Correct them in BORIS, and export the file again.
- **`ColumnNotFoundError: ...`.** The file does not contain the aggregated events, is not a
  TSV, or is from an older version of BORIS. It also occurs if `RECIPIENT` is a modifier and
  the behaviors do not have any.

## Next step

`extraction_pipeline.md` computes the features of the annotated dataset. Before it, define
them with `feature_config.md`.
