# Importing tracks from DeepLabCut

Load the tracks of DeepLabCut into vassi and build a dataset of dyads from them.

DeepLabCut writes a CSV with several rows of names above the coordinates. The script
`import_deeplabcut.py` reads it, for projects with one or with several animals. It writes the
tracks of all sessions to the file `rats.arrow`, from which vassi builds the dataset. The
example uses the three rats of the other guides.

<!-- agent-only -->
## Pull the reference for this prompt

Download both scripts from the addresses below "A complete script" into the folder with the
exported files, and read them. Do not write another reader if you have the scripts. Change
only the names at the top of `import_deeplabcut.py`.

If you cannot open the addresses, ask the user for the two files. Without them, write a
reader for the structure in step 1, and continue with "Numpy arrays" in
`import_external_tracks.md`.

```bash
# loading the file that the script writes, in full
vassi document vassi.containers.dataset.Dataset.from_file
```

For the next step, read `import_annotations.md`.

## The task prompt

> I tracked three rats in two sessions with DeepLabCut. Import the tracks into vassi so
> that I can build a dataset of dyads.
<!-- /agent-only -->

## Decide first

<!-- agent-only -->
Confirm with the user whatever the request leaves open. Ask for the smallest likelihood of
a detected keypoint. Do not choose it yourself.
<!-- /agent-only -->
Settle these points before you run the script. With wrong tracks or a likelihood that does
not fit your data, the script does not raise an error, and the poses are wrong.

- **Likelihood.** DeepLabCut also writes coordinates for a keypoint that it did not detect,
  with a low likelihood. `MIN_LIKELIHOOD` is the smallest likelihood of a detected
  keypoint. vassi does not have a default for it, and the 0.6 in the script is an example.
  If your value is too low, wrong positions stay in the tracks, also at times at which the
  animal is not in the video. If it is too high, you lose correct positions. Compare some
  of them with the video.
- **Animals.** In a project with several animals, an individual has to be the same animal
  in all sessions. Correct swapped tracks in DeepLabCut before the export.
- **Keypoints.** Choose the keypoints that your features need. Their names have to be the
  body parts in DeepLabCut, in the order of the `Layout` of your feature config
  (`feature_config.md`).
- **Missing keypoints.** `write_tracks.py` interpolates them over time. Before the first and
  after the last detection of a keypoint, it takes the nearest detected position. A frame in
  which an animal was not detected at all has no row in the file. vassi interpolates these
  frames when it loads the file, but a track does not get frames before its first or after its
  last row. Step 3 of `import_external_tracks.md` describes another way.

## A complete script

Open the script [`import_deeplabcut.py`](https://raw.githubusercontent.com/pnuehrenberg/vassi/main/scripts/import_deeplabcut.py),
and save it in the folder with your files.

The script imports
[`write_tracks.py`](https://raw.githubusercontent.com/pnuehrenberg/vassi/main/scripts/write_tracks.py).
Save this file in the same folder. It fills the missing keypoints and writes the file for
vassi.

### 1. Export from DeepLabCut (`save_as_csv`)

`analyze_videos` of DeepLabCut writes a CSV for each video if you pass `save_as_csv=True`.
For videos that are already analyzed, `analyze_videos_converth5_to_csv` writes the CSV.
Name the files after your sessions, such as `session_01_deeplabcut.csv`.

The CSV starts with three rows of names: the scorer, the body parts, and `x`, `y` or
`likelihood`. In a project with several animals, the second of four rows names the
individuals. Below the names is one row for each frame. The first column contains the
number of the frame, which counts from 0.

### 2. Names at the top of the script (`MIN_LIKELIHOOD`)

Change the names at the top:

- `KEYPOINTS` lists the body parts to import. Their order in the CSV does not matter.
- `RATS` lists the individuals to import. The files of a project with a single animal do not
  name it. Write a name of your choice for each animal that you recorded.
- `FILES` contains the file of each session.
- `ABSENT` lists the rats that are not in a session. Leave it empty if all sessions have the
  same animals. If each session has another single animal, list all others for each session,
  for example `{"session_01": ["rat_b"], "session_02": ["rat_a"]}`.
- `MIN_LIKELIHOOD` is the smallest likelihood of a detected keypoint.
- `STORE` is the file to write. Sessions without annotations belong in a file of their own.
  List only these sessions in `FILES`, and write another name here, such as `new_rats.arrow`.

### 3. File with the tracks (`rats.arrow`)

Run the script with `python import_deeplabcut.py`, or with `uv run import_deeplabcut.py`.
It writes `rats.arrow`. If you run it again, for example with another likelihood, it replaces
this file.

### 4. Dataset (`Dataset.from_file`)

`rats.arrow` has the structure that `import_external_tracks.md` describes. The timestamps
are the numbers of the frames. `Dataset.from_file` builds one group per session, with a dyad
for each ordered pair of rats. For single animals, use `element_type="individual"`.

```python
from pathlib import Path

from vassi.containers.dataset import Dataset

dataset = Dataset.from_file(Path("rats.arrow"), element_type="dyad")
```

## Mistakes to avoid

### Wrong results without an error

- **A likelihood that does not fit your data.** The features are computed from positions
  that are wrong, or from interpolated ones. Look at some keypoints in the video.
- **Another order of the keypoints than in the `Layout`.** The features are computed from the
  wrong keypoints.
- **A keypoint that is not detected in a whole session.** It stays NaN, and so do most features
  that use it. Leave it out of `KEYPOINTS`, or check the likelihoods of this session.
- **The same name for different animals.** In projects with a single animal, use another
  name for each animal (step 2). A later split by animal needs the names.

### Errors

- **`ValueError: ... does not have [('...', '...')]. It has ...`.** The file lacks an individual of `RATS` or
  a body part of `KEYPOINTS`. The message shows the missing pairs of both, and then all pairs in
  the file. If a rat is not in this session, add it to `ABSENT`.
- **`ValueError: ... does not have ['coords']. ...`.** The file is not a CSV with the results of
  `analyze_videos`.
- **`ComputeError: could not parse ...`.** The first column does not contain the numbers of
  the frames. The files with the names `CollectedData_...` contain manual labels of single
  images. Use the CSV of a video.
- **`ValueError: ... is not detected in ...`.** All keypoints of the rat have a likelihood
  below `MIN_LIKELIHOOD` in the whole session. Choose a lower value, or add the rat to
  `ABSENT`.
- **`ValueError: ... has several poses for a frame of ...`.** The file has two rows with the
  same number. Export the CSV from DeepLabCut again.
- **`ModuleNotFoundError: No module named 'write_tracks'`.** Save `write_tracks.py` in the
  folder of `import_deeplabcut.py`.

## Next step

`import_annotations.md` attaches behavior annotations to the dataset. If you scored the
behavior in BORIS, read `import_boris.md` first.
