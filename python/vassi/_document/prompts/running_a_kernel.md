# Running a feature kernel on tracking arrays

Compute the features of your config for the dyads of one group, to check them before you
process a whole dataset.

The example is one session of the three arena rats from `feature_config.md`. You need
the config of that guide, saved as `arena_config.py`, and numpy arrays with the
keypoints of the rats and the landmarks of the arena. The script loads the config as a
kernel, the object that computes the features, and puts the arrays into a
`vassi.postural_features.InputData`. It then computes the features of all six dyads, the
ordered pairs of an actor and a recipient.

If you have many groups, or want to draw training samples, use a dataset
(`extraction_pipeline.md`).

<!-- agent-only -->
## Pull the reference for this prompt

Run these commands in order where vassi is installed, or put `uv run` before each. Add
`--clipboard` if the user passes the output on to you.

```bash
# list the package and the kernel module
vassi document vassi.postural_features vassi.postural_features.kernel --index

# the input arrays and the config loader, in full
vassi document vassi.postural_features.InputData \
  vassi.postural_features.load_config

# the kernel methods this task calls, in full
vassi document vassi.postural_features.kernel.Kernel.compute \
  vassi.postural_features.kernel.Kernel.required_sources \
  vassi.postural_features.kernel.Kernel.required_static_sources \
  vassi.postural_features.kernel.Kernel.names
```

The `--index` listing shows which other symbols exist. Pull the page of a symbol in
full, as the later commands do, before you use it.

## The task prompt

> I have a compiled arena kernel (the `feature_config.md` config saved as
> `arena_config.py`): it reads temporal sources `actor` and `recipient` and
> static sources `corners`, `food`, and `shelter`. I have one tracked group (my
> first session) of three arena rats, the keypoint arrays over time for each
> rat plus the arena landmark coordinates (corners, food, shelter). I want to
> test feature extraction over all ordered dyads.
<!-- /agent-only -->

## Decide first

<!-- agent-only -->
Confirm with the user whatever the request leaves open.
<!-- /agent-only -->
Settle these points before you write code. A wrong name, shape or element type raises an
error. If the keypoints or landmarks are in the wrong order, or if you swap the actor
and the recipient, the features are wrong without an error.

- **Names of the sources.** The config sets them. They are the first arguments of
  `Point("...", ...)` for the sources that change over time (temporal sources) and of
  `StaticPoint("...", ...)` for the static ones. `kernel.required_sources` and
  `kernel.required_static_sources` list both kinds.
<!-- agent-only -->
  If you have neither the text of the config nor vassi, ask the user to print these two
  lists.
<!-- /agent-only -->
  The kernel needs all of these sources.
- **Arrays.** The array of a temporal source has the shape `(T, N, 2)`, with `T`
  timestamps, `N` keypoints, and x and y on the last axis. The array of a static source
  has the shape `(N, 2)`. The element type is float64. The keypoints need the order of
  the `Layout` in the config, and the landmarks the number and the order that the config
  assumes, here the corners in order around the arena.
- **Timestamps.** By default, the features are computed at all timestamps. Step 5 selects
  some of them.

## A complete script

The code blocks of the five steps run in order as one script.

### 1. Kernel and names of its sources (`load_config`)

`load_config` reads the config and returns a `Kernel`, or a `StaticKernel` if all
sources are static. This config has temporal sources. The `assert` tells type checkers
which of the two classes it is. The two `print` calls show which arrays the kernel
needs.

```python
from pathlib import Path

from vassi.postural_features import load_config
from vassi.postural_features.kernel import Kernel

kernel = load_config(Path("arena_config.py"))
assert isinstance(kernel, Kernel)

print(kernel.required_sources)  # ['actor', 'recipient'], sorted
print(kernel.required_static_sources)  # ['corners', 'food', 'shelter'], sorted
```

### 2. Arrays of keypoints and landmarks

The script needs one array for each rat, and one for each static source. All rats of the
session need the same number of timestamps. `load_my_pose` stands for your function. It
returns the `(T, 9, 2)` float64 array of a rat, with the keypoints in the order of the
`Layout`.

```python
rats = ["rat_a", "rat_b", "rat_c"]
pose = {name: load_my_pose(name) for name in rats}
```

The landmarks need the number and the order of points of the config. Put your
coordinates in place of `...`:

```python
import numpy as np

corners = np.asarray(..., dtype=np.float64)  # (4, 2), in order around the arena
food = np.asarray([[...]], dtype=np.float64)  # (1, 2)
shelter = np.asarray([[...]], dtype=np.float64)  # (1, 2)
```

### 3. Landmarks for all dyads (`InputData.add_static`)

An `InputData` contains the arrays under the names of the sources. `add` for temporal
and `add_static` for static sources return a new `InputData` and do not change the
original. The script can therefore add the landmarks once, in `base`, and use `base`
for every dyad.

The arrays are not copied. Adding an array makes it read-only, also for the rest of your
script. If you want to change it later, pass a copy, such as `corners.copy()`.

```python
from vassi.postural_features import InputData

base = (
    InputData()
    .add_static("corners", corners)
    .add_static("food", food)
    .add_static("shelter", shelter)
)
```

### 4. Features of every dyad (`Kernel.compute`)

For each dyad, the script adds the arrays of the two rats to `base` and computes the
features. The result has the shape `(T, 151, 1)`, for the timestamps, the features and
the values of each feature. The last axis has a length of 1, because all features of
this config are scalars, features with a single value. It has a length of 2 for a config
that computes vectors. `dyad_features["rat_a", "rat_b"][:, :, 0]` is the matrix of one
dyad, with one row per timestamp and one column per feature. `kernel.names()` returns
the names of the features in the order of the columns.

```python
dyad_features = {}
for actor in rats:
    for recipient in rats:
        if actor == recipient:
            continue  # a rat does not form a dyad with itself
        inputs = base.add("actor", pose[actor]).add("recipient", pose[recipient])
        dyad_features[(actor, recipient)] = kernel.compute(inputs)  # (T, 151, 1)

names = kernel.names()  # 151 names, one for each feature
```

### 5. Features at some of the timestamps (`at`)

Pass the positions of the timestamps as `at`, in an int64 or uint64 array. The result
has one row for each position, in the order of `at`.

```python
at = np.asarray([0, 60, 119], dtype=np.int64)
sparse = kernel.compute(
    base.add("actor", pose["rat_a"]).add("recipient", pose["rat_b"]), at=at
)  # (3, 151, 1)
```

## Mistakes to avoid

### Wrong results without an error

- **Keypoints in another order than in the `Layout`.** The kernel reads the keypoints by
  their position. The features have plausible values, but they are computed from the
  wrong keypoints. The same applies to landmarks in another order than in the config.
- **A rat paired with itself.** All distances between a keypoint and itself are 0, and
  the velocity of the snout toward itself is NaN. Leave this pair out, as in step 4.
- **A later change in an array of which you added a part.** If the array that you add is a
  part of a larger one, such as `poses[0]`, the larger array stays writable. A change in it
  also changes the features that you compute afterwards. Add a copy.

### Errors

- **`ValueError: Missing required source '...'`, or `Missing required static source
  '...'`.** The source was not added, or was added under a misspelled name. The kernel
  ignores sources that it does not need, and the message does not mention the misspelled
  one.
- **`ValueError: Shape mismatch for source '...'`.** This also happens if you add a
  landmark with `add` or keypoints with `add_static`.
- **`ValueError: Source '...' has the wrong number of points or features`, or `Source '...'
  has ... timestamps, but the sources added before it have ...`.** If the message gives
  the number of timestamps as the number of points, or the reverse, the first two axes of
  an array are swapped.
- **`ValueError: assignment destination is read-only`.** You changed an array after you
  added it. Add a copy (step 3).

## Next step

The loop in step 4 is enough for one group and for tests. For many groups, or for
training data, load the tracks as a `vassi.containers.dataset.Dataset`, built with
`element_type="dyad"`. A `KernelExtractor` then computes the features of every dyad in
every group with the same kernel, and a `Sampler` draws the samples that you need.
`extraction_pipeline.md` shows both.
