# Importing tracks from SLEAP

Load the tracks of SLEAP into vassi and build a dataset of dyads from them.

SLEAP exports the tracks of a video as an HDF5 file or as a CSV. The script
`import_sleap.py` reads both. It writes the tracks of all sessions to the file `rats.arrow`,
from which vassi builds the dataset. The example uses the three rats of the other guides.

<!-- agent-only -->
## Pull the reference for this prompt

Download both scripts from the addresses below "A complete script" into the folder with the
exported files, and read them. Do not write another reader if you have the scripts. Change
only the names at the top of `import_sleap.py`.

If you cannot open the addresses, ask the user for the two files. Without them, write a
reader for the structure in step 1, and continue with "Numpy arrays" in
`import_external_tracks.md`.

```bash
# loading the file that the script writes, in full
vassi document vassi.containers.dataset.Dataset.from_file
```

For the next step, read `import_annotations.md`.

## The task prompt

> I tracked three rats in two sessions with SLEAP. Import the tracks into vassi so that I
> can build a dataset of dyads.
<!-- /agent-only -->

## Decide first

<!-- agent-only -->
Confirm with the user whatever the request leaves open. Ask whether the tracks are
corrected and named after the animals.
<!-- /agent-only -->
Settle these points before you export the files. If a track changes from one animal to
another, or if two sessions use one name for different animals, the script does not raise
an error.

- **Tracks and animals.** Every animal needs one track in each session, also if it is the
  only one, and the same name in all sessions. SLEAP names new tracks `track_0`, `track_1`
  and so on, and `track_0` can be another animal in the next session. Correct swapped
  tracks in SLEAP, and name them after the animals, before the export.
- **Keypoints.** Choose the keypoints that your features need. Their names have to be
  those of the skeleton in SLEAP, in the order of the `Layout` of your feature config
  (`feature_config.md`).
- **Missing keypoints.** `write_tracks.py` interpolates them over time. Before the first and
  after the last detection of a keypoint, it takes the nearest detected position. A frame in
  which an animal was not detected at all has no row in the file. vassi interpolates these
  frames when it loads the file, but a track does not get frames before its first or after its
  last row. Step 3 of `import_external_tracks.md` describes another way.
- **HDF5 or CSV.** Both contain the same tracks. To read an HDF5 file, install `h5py` with
  `uv add h5py` or `pip install h5py`. The CSV does not need another package.

## A complete script

Open the script [`import_sleap.py`](https://raw.githubusercontent.com/pnuehrenberg/vassi/main/scripts/import_sleap.py),
and save it in the folder with your files.

The script imports
[`write_tracks.py`](https://raw.githubusercontent.com/pnuehrenberg/vassi/main/scripts/write_tracks.py).
Save this file in the same folder. It fills the missing keypoints and writes the file for
vassi.

### 1. Export from SLEAP (`Export Analysis HDF5...`)

Open the project in SLEAP. Export each video with `File > Export Analysis HDF5...` or with
`File > Export Analysis CSV...`. Name the files after your sessions, such as
`session_01.analysis.h5` or `session_01.analysis.csv`.

The HDF5 file contains the coordinates in `tracks`, an array with the axes
`(tracks, 2, keypoints, frames)`, and the names in `track_names` and `node_names`. In a file
of a part of the video, `first_frame` can contain the number of the first frame in `tracks`.
The CSV has one row for each frame in which a track was detected, with the columns `track`,
`frame_idx`, `snout.x`, `snout.y` and so on. Frames count from 0.

### 2. Names at the top of the script (`FILES`)

Change the names at the top:

- `KEYPOINTS` lists the keypoints to import. Their order in the SLEAP file does not matter.
- `RATS` lists the tracks to import. All others are left out, for example the short ones
  that remain after the tracking. An older HDF5 file of a single animal can lack a track.
  In this case, write one name of your choice.
- `FILES` contains the file of each session. The script reads a file that ends with `.h5`
  as HDF5, and any other as CSV.
- `ABSENT` lists the rats that are not in a session. Leave it empty if all sessions have the
  same animals.
- `STORE` is the file to write. Sessions without annotations belong in a file of their own.
  List only these sessions in `FILES`, and write another name here, such as `new_rats.arrow`.

### 3. File with the tracks (`rats.arrow`)

Run the script with `python import_sleap.py`, or with `uv run import_sleap.py`. It writes
`rats.arrow`. If you run it again, it replaces this file.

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

- **The same name for different animals.** A later split by animal then treats them as one
  animal.
- **A single animal without a track.** An HDF5 file can then have the tracks `track_0`,
  `track_1` and so on for the detections in a frame, and `track_0` is not always the one
  with the highest score. Give the animal a track in SLEAP before the export.
- **Another order of the keypoints than in the `Layout`.** The features are computed from the
  wrong keypoints.
- **A keypoint that is not detected in a whole session.** It stays NaN, and so do most features
  that use it. Leave it out of `KEYPOINTS`, or check the tracks of this session.
- **An HDF5 file of a part of the video.** If the file does not contain `first_frame`, its
  first frame gets the timestamp 0, and annotations are attached to the wrong poses. Export
  the whole video with the menu of SLEAP.

### Errors

- **`ValueError: ... does not have ... It has ...`.** The file lacks a track of `RATS` or a
  keypoint of `KEYPOINTS`. The message shows the missing names, and then all names in the file.
  If a rat is not in this session, add it to `ABSENT`. If the file has only the track `None`,
  the animals do not have tracks. Give them tracks in SLEAP.
- **`ValueError: ... has several tracks with the name ...`.** Assign all detections of the
  animal to one of these tracks in SLEAP.
- **`ValueError: ... has several poses for a frame of ...`.** Two tracks in the CSV have the
  same name. Correct the tracks in SLEAP.
- **`ValueError: ... is not detected in ...`.** The track does not have a position of these
  keypoints. Compare `KEYPOINTS` with the skeleton in SLEAP, or add the rat to `ABSENT`.
- **`ValueError: ... has the axes ...`.** The file was not exported with the menu of SLEAP,
  or it does not contain tracks and `RATS` has several names.
- **`ColumnNotFoundError: ...`.** The CSV is not the analysis CSV of SLEAP.
- **`ModuleNotFoundError: No module named 'write_tracks'`.** Save `write_tracks.py` in the
  folder of `import_sleap.py`.
- **`ModuleNotFoundError: No module named 'h5py'`.** Install `h5py`, or export a CSV.

## Next step

`import_annotations.md` attaches behavior annotations to the dataset. If you scored the
behavior in BORIS, read `import_boris.md` first.
