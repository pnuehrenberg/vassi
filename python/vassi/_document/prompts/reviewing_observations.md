# Reviewing observations with their videos

Check annotated or predicted intervals in the video, correct them, and use the corrected
table for training. The review interface shows the intervals as a table. The play button
of a row opens its video with the tracks and labels on top.

The guide continues with the three arena rats. It uses the tracks in `rats.arrow`, the
annotations in `observations.arrow` (`import_annotations.md`), and the cleaned
predictions `cleaned` of `refining_predictions.md`. The videos are in the folder
`videos`, one for each session, with the names `session_01.mp4` and `session_02.mp4`.
Without videos, the interface draws the tracks on a plain color.

An observation is one row of the table. It is an interval with its session, its animals
and its category. The interface is not made for scoring a video from the start, because
it does not add rows. Use software such as BORIS for that, and import the result.

<!-- agent-only -->
## Pull the reference for this prompt

Run these commands in order where vassi is installed, or put `uv run` before each. Add
`--clipboard` if the user passes the output on to you.

```bash
# the class that shows the review interface in JupyterLab, in full
vassi document vassi.review.Review

# the tables of annotations and predictions, in full
vassi document vassi.containers.dataset.AnnotatedPredictedDataset.predictions_with_true_category \
  vassi.containers.dataset.Dataset.with_annotations \
  vassi.tabular_intervals.QuantizedIntervalTable.to_file \
  vassi.tabular_intervals.QuantizedIntervalTable.from_file
```

You cannot see or operate the review interface. If the user wants to look at their data
now, start `vassi review` for them in the background, and tell them the address that it
prints. Pass the behaviors, animals or times of the request with `--filter`, and the
order with `--sort`. The interface then opens with the right rows. Tell the user what to
do on it, and continue when they have saved the table.

## The task prompt

> I have annotations and predictions for my three rats, and one video for each session. I
> want to look at the predicted attacks in the video, correct wrong starts and stops, and
> train again with the corrected annotations.
<!-- /agent-only -->

## Decide first

<!-- agent-only -->
Confirm with the user whatever the request leaves open. Ask whether timestamp 0 is the
first frame of each video.
<!-- /agent-only -->
- **Timestamps and frames.** The interface shows timestamp 0 with the first frame of the
  video, timestamp 1 with the second one, and so on. If the tracking started later or
  left out frames, all tracks are drawn on the wrong frames, without an error. Check one
  video: the keypoints have to follow the animals.
- **JupyterLab or the command.** Both show the same interface. With `Review`, the
  corrected table is available in the notebook at once. `vassi review` does not need a
  notebook, and you continue from the saved file.
- **Annotations or predictions.** Correct the annotations if you want to train with
  them. Corrected predictions are not independent annotations. Do not use them to score
  the classifier that predicted them.
- **Which intervals to check.** If you only look at the predicted attacks, you find the
  false ones, but not the attacks that were missed. For these, look at the annotated
  attacks too.

## Installation

The review interface needs more packages, which `pip install "vassi[review]"` installs. If
you installed vassi from its repository on GitHub, build the interface instead. The
[page on the build](https://vassi.readthedocs.io/en/latest/build_from_source.html#build-of-the-review-interface)
has the commands, which also install the packages.

In JupyterLab, the environment that starts JupyterLab also needs `jupyter-server-proxy`.
Install it there with `pip install jupyter-server-proxy`, and restart JupyterLab.

The videos need Chrome, Edge or another browser with the same engine. In other browsers,
the interface only shows the tracks on a plain color, because these browsers do not
report the frame that they show.

## A complete script

Run the code in a notebook of JupyterLab.

### 1. File with the predictions (`predictions_with_true_category`)

The table contains one row for each predicted interval, with its mean and maximum
probability. The column `true_category` contains the annotated category that covers most
of the interval.

```python
from pathlib import Path

predictions = cleaned.predictions_with_true_category()
predictions.to_file(Path("predictions.arrow"))
```

### 2. Table and videos (`Review`)

The last line of a cell shows the interface below it. `observations` gives a name to
each table. `videos` is a folder. A video belongs to the session whose name is in its
file name. If a session has several consecutive files, number them, such as
`session_01_1.mp4` and `session_01_2.mp4`.

```python
from vassi.review import Review

review = Review(
    tracks="rats.arrow",
    observations={
        "annotations": "observations.arrow",
        "predictions": "predictions.arrow",
    },
    videos="videos",
    table="predictions",
    filters={"category": ["attack"]},
    sort={"mean_probability": "asc"},
)
review
```

The interface opens with the table `predictions`, and shows the predicted attacks with
the least certain ones first. You can change the filters and the order in the interface.
In `filters`, a list contains the values that a column may have, such as
`{"category": ["attack", "following"]}`. A tuple contains the two limits for a column of
numbers, such as `{"mean_probability": (None, 0.6)}`, where `None` leaves a side open.

`Review()` without arguments also works. You then choose the files in the interface.

**Times in a table.** If all values in `start` and `stop` are whole numbers, they are
timestamps, as for `with_annotations`. If one of them has a fraction, all are times in
the unit of the tracks. The interface converts them to timestamps, also in the file that
you save.

### 3. Check and correction in the interface

1. To see other rows, click on the filter in the title of a column. A click on the title
   sorts the table. The field at the top left opens another table.
2. Click on the play button of a row to open its video. The keys Up and Down go to the
   previous and next row, with the same filters and order. Space plays the video, and
   Left and Right show single frames.
3. To correct an interval, go to its first or last frame and press I for the start or O
   for the stop.
4. To correct another value, such as the category, press E, click on the button with the
   three dots, or click on the video with the right mouse button. Each of them opens a
   menu with the other values that you can change. You can also click on a value in the
   table.
5. To mark rows as checked, add a column with checkboxes with the plus button. You can
   check the box in the table or in the menu.
6. With `vassi review`, save the table with the button `Save the table to a file` at the
   top right. Change the proposed name, for example to `observations_reviewed.arrow`, to
   keep the first file. In a notebook, the next step saves it.

The session and the actor of a row cannot be changed, and neither can the columns that
vassi computes: `mean_probability`, `max_probability`, `true_category` and
`predicted_category`. vassi does not compute them again after you correct the category,
start or stop of a row. Only the duration follows the start and the stop.

Every row has a history of its edits, and can go back to the state before any of them.
To delete rows, turn on `Allow deleting rows` in the table settings.

### 4. Corrected annotations (`tables`)

`tables` contains the tables with all edits, also those that are not saved, and without
the deleted rows. Save the corrected annotations to a new file. You can then compare
them with the first ones.

```python
corrected = review.tables["annotations"]
corrected.to_file(Path("observations_reviewed.arrow"))
```

Attach the table to the dataset as before. `extraction_pipeline.md` continues from here.

```python
from vassi.containers import CategoryConfig
from vassi.containers.dataset import Dataset

category_config = CategoryConfig(
    ["background", "approach", "following", "attack"], background="background"
)
dataset = Dataset.from_file(Path("rats.arrow"), element_type="dyad")
annotated = dataset.with_annotations(corrected, category_config=category_config)
```

## Review interface without a notebook

`vassi review` opens the same interface in the browser and runs until you press Ctrl+C.
Without arguments, you choose the files in the interface.

```bash
vassi review --tracks rats.arrow \
  --observations observations.arrow predictions.arrow --videos videos \
  --table predictions --filter category=attack --sort mean_probability
```

These options choose the start of the interface:

- `--table` is the table that opens, by default the first one. The name of a table is
  the name of its file without the ending.
- `--filter` shows only some of its rows. Repeat it for another column, or for another
  value of the same column. A column of numbers has a range that includes its limits,
  such as `mean_probability=..0.6`, `start=100..` or `start=100..500`. The limits of a
  time are timestamps, unless your project shows another unit.
- `--sort` sorts by a column, and `--sort start:desc` in descending order. Repeat it to
  sort the rows that are equal in the columns before it.

If the table does not contain a column or a label, the command prints an error with the
existing ones.

The button `Files` at the top right opens a dialog that also saves a project. This file
contains the paths of the tracks, tables and videos, and the settings of the interface.
Open it with `vassi review project.json` or `Review("project.json")`.

After you have saved the table in the interface, load it from its file:

```python
from vassi.tabular_intervals import QuantizedIntervalTable

saved = QuantizedIntervalTable.from_file(Path("observations_reviewed.arrow"))
```

## Individuals and several targets

**Individuals.** The column `recipient` is optional. A row without it shows the behavior of
one animal. The animal can be alone in its group. Other animals in the group are drawn in
another color. `tracks` can be the file, or a dataset that was loaded with
`element_type="individual"`.

**Several targets.** Pass one table for each behavior, and the file with the tracks. With
the files of `several_targets.md`, this is
`observations={"approach": "approach.arrow", "contact": "contact.arrow"}`. The field at the
top left changes between them. A video shows the labels of the open table only.

**Selected animals.** A dataset from `with_selection` contains only the selected animals,
and the others are not drawn. Pass the file to see all of them.

## Mistakes to avoid

### Wrong results without an error

- **A video that starts at another time than the tracks.** The overlay and the picture
  belong to different moments, and corrected bounds are wrong by the same offset. Cut
  the video, or export the tracks for all of its frames.
- **A table in which all times are whole seconds.** The interface reads them as
  timestamps and shows the wrong part of the video. Convert the table first, as in
  "Bounds in seconds" in `import_annotations.md`.
- **A table saved as a CSV file.** It does not contain the types of the columns. Save an
  Arrow file if you continue with vassi.

### Errors

- **`ValueError: the intervals of group ... overlap within its timestamps`.** A new
  start or stop in the interface does not change the row before or after it.
  `with_annotations` names the dyad and both intervals. Correct one of them in the
  interface.
- **`ValueError: column 'category' must have the categories of category_config in the
  same order`.** A category was entered in the interface that is not in
  `category_config`. Add it at the end of the list there. If you changed the rows back,
  also remove the unused category from the list of the values in the interface.
- **`TypeError: MultiTargetDataset given for tracks`.** Pass the file with the tracks, and
  one table for each behavior (see "Individuals and several targets").
- **`ImportError: libEGL.so.1: cannot open shared object file`**, or the same with
  `libGL.so.1`. A server without a screen often lacks these libraries. On Ubuntu, run
  `sudo apt install libegl1 libgl1`. Without administrator rights, run
  `conda install -c conda-forge libegl libgl` in a conda environment with vassi.
- **`ImportError: DLL load failed while importing skia`.** Some computers with Windows lack
  the C++ library of Microsoft. Download it from https://aka.ms/vc14/vc_redist.x64.exe and
  run the file.
- **`FileNotFoundError: the review interface is not built`.** vassi was installed from
  its repository without the interface. The message contains the commands that build it.
- **`The review interface cannot be loaded` in place of the table.** The kernel has
  ended, or JupyterLab does not have `jupyter-server-proxy`. Run the cell again, or
  install the package and restart JupyterLab.
- **`... has changed since it was opened`.** Another script or session wrote the file
  of the table. The interface does not overwrite it. Save the table to another file.

## Next step

- `extraction_pipeline.md` computes the features of the dataset with the corrected
  annotations.
- `refining_predictions.md` scores the predictions against the annotations.
