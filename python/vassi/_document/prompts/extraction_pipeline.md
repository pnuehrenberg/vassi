# Computing features for a dataset

Compute the features of your config for every dyad of a dataset, or for every animal
toward its nearest neighbors. The result is a matrix with one column per feature, and
with labels if you have annotations.

The example uses the tracks of the three arena rats in `rats.arrow`
(`import_external_tracks.md`) and the feature config `arena_config.py`
(`feature_config.md`). The script loads the tracks as a `Dataset` of dyads, the ordered
pairs of an actor and a recipient. A `KernelExtractor` contains the kernel, the compiled
form of the config, and assigns the columns of the dataset to its sources. A `Sampler`
draws samples of the dataset and computes their features with the extractor. If the
dataset has annotations, here from `observations.arrow` (`import_annotations.md`), the
sampler can also return a label for each sample.

`running_a_kernel.md` is shorter and computes the features of a single group from numpy
arrays. `sampling.md` describes all draws of the `Sampler`.

<!-- agent-only -->
## Pull the reference for this prompt

Run these commands in order where vassi is installed, or put `uv run` before each. Add
`--clipboard` if the user passes the output on to you.

```bash
# list the dataset module
vassi document vassi.containers.dataset --index

# list the group module
vassi document vassi.containers.group --index

# list the dyad module, the ordered pairs in a dataset of dyads
vassi document vassi.containers.dyad --index

# list the sampling module
vassi document vassi.containers.sampling --index

# list the scoping and kernel modules
vassi document vassi.containers.scoping.source_scope \
  vassi.postural_features.kernel --index

# the dataset pages this task always needs, in full
vassi document vassi.containers.dataset.Dataset.from_file \
  vassi.containers.dataset.Dataset.with_annotations \
  vassi.containers.dataset.Dataset.sampler \
  vassi.containers.dataset.Dataset.num_samples \
  vassi.tabular_intervals.QuantizedIntervalTable.from_file

# the extractor, in full
vassi document vassi.containers.sampling.KernelExtractor

# the kernel, in full
vassi document vassi.postural_features.kernel.Kernel

# features toward the nearest neighbors, and several extractors in one matrix, in full
vassi document vassi.containers.sampling.NeighborExtractor \
  vassi.containers.sampling.CombinedExtractor \
  vassi.containers.sampling.BaseExtractor.names

# the statistics over a window, in full
vassi document vassi.postural_features.window.WindowAggregator

# the features of the examples with several extractors and with neighbors, in full
vassi document vassi.postural_features.common.distance \
  vassi.postural_features.common.speed

# the keypoints that a feature or a distance reads, in full
vassi document vassi.postural_features.expressions.temporal.Point

# the grouping that keeps all neighbors on one side, in full
vassi document vassi.containers.scoping.grouping_scope.Group

# probabilities from another model, in full
vassi document vassi.containers.dataset.Dataset.with_predictions \
  vassi.containers.multi_target.MultiTargetDataset.with_predictions

# the scopes for arrays that are not in the trajectories, in full
vassi document vassi.containers.scoping.source_scope.Global \
  vassi.containers.scoping.source_scope.Actor \
  vassi.containers.scoping.source_scope.Recipient \
  vassi.containers.scoping.source_scope.Dyad
```

The `--index` listings show which other symbols exist. Pull the page of a symbol in
full, as the later commands do, before you use it. `sampling.md` covers the other
methods of the `Sampler`.

## The task prompt

> I have my arena rats stored as `rats.arrow` (three rats, nine keypoints, two
> sessions) and my compiled arena kernel saved as `arena_config.py` (it
> reads temporal sources `actor` and `recipient`, static sources `corners`,
> `food`, and `shelter`). I want to compute the kernel for all dyads and get one
> feature matrix. Later I will also have behavior annotations and want the matching
> labels for training a classifier.
<!-- /agent-only -->

## Decide first

<!-- agent-only -->
Confirm with the user whatever the request leaves open.
<!-- /agent-only -->
Settle these points before you write code. Some wrong choices raise an error. Others,
such as landmarks in the wrong order or a kernel without a recipient on dyads, give a
matrix of the right shape with the wrong features.

- **Dyads or individuals.** `element_type="dyad"` divides each group into ordered pairs
  of an actor and a recipient, and `element_type="individual"` into single animals. Use
  the elements that your labels belong to. A kernel that reads a `recipient` needs dyads.
  For individuals, it raises a `ValueError` unless it is inside a `NeighborExtractor`,
  which takes the nearest neighbors as recipients (see "Features toward the nearest
  neighbors"). A kernel that reads only an `actor` is made for individuals. It also works
  on dyads, but all dyads of one actor then get the same features.
- **Names of the sources.** The kernel reads its data from named sources. In the config,
  the names are the first arguments of `Point("...", ...)` and `StaticPoint("...", ...)`.
  `kernel.required_sources` lists the temporal sources, which change over time, and
  `kernel.required_static_sources` the static ones.
<!-- agent-only -->
  If you have neither the text of the config nor vassi, ask the user to print these two
  lists and to paste the output.
<!-- /agent-only -->
- **Columns of the tracks.** A mapping `{column: source}` assigns a column of the tracks
  to a source of the kernel. The key is the column in your file, here `keypoints`, and
  the value is the name of the source, here `actor`.
- **Landmarks and other arrays.** Data that is not in the tracks is passed as float64
  arrays, in `static_sources` with the shape `(N, 2)` for `N` points, or in
  `additional_sources` with the shape `(T, N, 2)` if it changes over time. `T` is the
  number of timestamps of the dyad or individual that reads the array, and the first row
  belongs to its first timestamp.
- **One array or several.** `source_scope.Global` stands for one array that all animals
  share, such as the corners of the arena. A plain array has the same effect. The scopes
  `Actor`, `Recipient` and `Dyad` have an array for each animal or pair, and `Group` for
  each group, for example if the camera has moved between two sessions.
- **Labels.** For labels, attach the annotations to the dataset before you draw
  (`import_annotations.md`).

Every source that the kernel reads needs a column or an array when you create the
extractor.

## A complete script

The code blocks of the five steps run in order as one script. The last step needs
annotations. The scripts of `sampling.md` and `training_a_classifier.md` continue this
one, with the `dataset` of step 1, the `extractor` of step 3 and the `annotated` of
step 5. `several_targets.md` uses the `extractor` too.

### 1. Dataset of dyads (`Dataset.from_file`)

`from_file` reads the tracks. The file also names the columns with the animal, the
session and the timestamp. Each session becomes a group with six dyads, because three
rats form six ordered pairs. `num_samples` counts the timestamps of all dyads.

```python
from pathlib import Path

from vassi.containers.dataset import Dataset

dataset = Dataset.from_file(Path("rats.arrow"), element_type="dyad")
print(len(dataset))  # 2, one group per session
print(dataset.num_samples)  # 1440, for 12 dyads with 120 timestamps each
```

### 2. Kernel and landmarks (`load_config`)

`load_config` returns a `Kernel`, or a `StaticKernel` if all sources are static. The
`assert` tells type checkers that this one is a `Kernel`.

```python
from vassi.postural_features import load_config
from vassi.postural_features.kernel import Kernel

kernel = load_config(Path("arena_config.py"))
assert isinstance(kernel, Kernel)
print(kernel.required_sources)  # ['actor', 'recipient']
print(kernel.required_static_sources)  # ['corners', 'food', 'shelter']
```

The landmarks are float64 arrays of the shape `(N, 2)`, with x and y on the last axis.
They need the number and the order of points that the config assumes. Put your
coordinates in place of `...`:

```python
import numpy as np

corners = np.asarray(..., dtype=np.float64)  # (4, 2), in order around the arena
food = np.asarray([[...]], dtype=np.float64)  # (1, 2)
shelter = np.asarray([[...]], dtype=np.float64)  # (1, 2)
```

### 3. Data for the kernel (`KernelExtractor`)

The coordinates of both rats of a dyad are in the column `keypoints`. The first mapping
passes those of the actor to the source `actor`, and `recipient_sources` passes those of
the recipient to the source `recipient`. The landmarks are the same for all rats. The
extractor is made in a function, because "Statistics over a window" and
`searching_for_settings.md` call it with other kernels.

`extractor.num_features` is the number of columns of the feature matrix, and
`extractor.names()` returns their names.

```python
from vassi.containers.sampling import KernelExtractor
from vassi.containers.scoping import source_scope


def build_arena_extractor(kernel=kernel):
    return KernelExtractor(
        kernel,
        {"keypoints": "actor"},
        recipient_sources={"keypoints": "recipient"},
        static_sources={
            "corners": source_scope.Global(corners),
            "food": source_scope.Global(food),
            "shelter": source_scope.Global(shelter),
        },
    )


extractor = build_arena_extractor()
print(extractor.num_features)  # 151
```

### 4. Feature matrix (`Sampler.sample`)

`sample(size, extractor)` draws samples and computes their features. A sample is one
timestamp of one dyad. The size `1.0` is a fraction and stands for all samples. An
integer is a number of samples. The matrix has one row per sample, in the order of the
dataset. For the size `1.0`, `dataset.element_ranges()` lists the first row of each dyad
and the row after its last one.

The call returns two values, the matrix and a new sampler. The new sampler excludes the
drawn samples. Neither of the two contains labels.

```python
X, _ = dataset.sampler(random_state=0).sample(1.0, extractor)
print(X.shape)  # (1440, 151), float64
```

### 5. Features and labels (`sample_by_categories`)

`with_annotations` attaches a table of annotated intervals and returns an
`AnnotatedDataset`. Timestamps outside all intervals get the category that you name as
`background`. The table is in the file `observations.arrow` from
`import_annotations.md`. It has the columns `group`, `actor`, `recipient` and
`category`.

In the example, every rat shows every behavior, each for 30 timestamps per session. This
step also works with a few intervals, but `sampling.md` and `training_a_classifier.md`
need every behavior in several rats.

```python
from vassi.containers import CategoryConfig
from vassi.tabular_intervals import QuantizedIntervalTable

observations = QuantizedIntervalTable.from_file(Path("observations.arrow"))
annotated = dataset.with_annotations(
    observations,
    category_config=CategoryConfig(
        ["background", "approach", "following", "attack"],
        background="background",
    ),
)
print(annotated.y.shape)  # (1440,), uint8 codes of the categories
print(annotated.num_samples_by_category())
# {'approach': 180, 'attack': 180, 'background': 900, 'following': 180}
```

With `gaps="unlabeled"`, timestamps outside all intervals do not get a label. `y` is
then a float32 array with NaN at these timestamps.

`sample_by_categories` is the only draw that also returns labels. It takes a size for
each category, here 30 samples of approach and 30 of background. In this way, a rare
behavior gets as many samples as a frequent one. If a category has fewer samples than
its size, all of them are returned without an error.

The extractor stays the same. The call returns `((X, y, config), new_sampler)`. `y`
contains a code for the category of each sample, and `config` is the `CategoryConfig`
for these codes. It contains the categories that you gave a size, in the order of the
config of the dataset.

```python
(X, y, cfg), _ = annotated.sampler(random_state=0).sample_by_categories(
    {"approach": 30, "background": 30},
    extractor,
    background="background",
)
print(X.shape)  # (60, 151)
print(y.shape)  # (60,), uint8
print(cfg.categories)  # ['background', 'approach']
```

## Statistics over a window (`WindowedKernel`)

A `WindowedKernel` computes statistics of each feature over a window of timestamps, for
example its mean and its maximum. Pass it to `build_arena_extractor` in place of the
kernel. The calls of `sample` and `sample_by_categories` stay the same.

`window_size` is an odd number of timestamps, centered on the timestamp of the sample.
The window contains only timestamps of the same dyad and is shorter at the start and the
end of the dyad. The statistics are `"min"`, `"max"`, `"mean"`, `"median"` and quantiles
such as `("quantile", 0.9)`.

The number of features is multiplied by the number of statistics, here from 151 to 302.
The columns of one feature are next to each other, first the mean and then the maximum.

The `WindowAggregator` has two more arguments. With `passthrough=True`, the matrix also
contains the values of the features themselves. With `slices`, each statistic is
computed for several parts of the window, which multiplies the number of features again.
A part is a pair of fractions, its start and its end. For example,
`slices=[(0.0, 1.0), (1 / 3, 2 / 3)]` stands for the whole window and its middle third.
In this way, one `WindowAggregator` gives statistics over a long and a short window. At
the start and the end of a dyad, the fractions refer to the shorter window, and its
middle third may not contain the timestamp of the sample.

```python
from vassi.postural_features.window import WindowAggregator, WindowedKernel

aggregator = WindowAggregator(window_size=7, aggregations=["mean", "max"])
windowed_extractor = build_arena_extractor(WindowedKernel(kernel, aggregator))
Xw, _ = dataset.sampler(random_state=0).sample(1.0, windowed_extractor)
print(Xw.shape)  # (1440, 302)
```

## Several extractors in one matrix (`CombinedExtractor`)

A `WindowedKernel` computes its statistics for all of its features. Use a
`CombinedExtractor` to add features without these statistics, or with others. It takes a
mapping from names to extractors and puts their columns side by side, in the order of
the mapping. The names of the columns begin with the name in the mapping. All methods
that take an `extractor` accept it.

The example adds three columns to the 151 features from step 3. For each timestamp,
`smallest_distance` is the distance between the two closest keypoints of the two rats.
The new columns contain its minimum, mean and maximum over 31 timestamps. They show
whether the rats stayed close to each other or only passed by:

```python
from vassi.postural_features.common import distance
from vassi.postural_features.expressions.temporal import Point

rat = Point("actor", 9)  # nine keypoints
other = Point("recipient", 9)
smallest_distance = distance(rat, other, cross=True).min()
aggregator = WindowAggregator(window_size=31, aggregations=["min", "mean", "max"])
distance_in_window = KernelExtractor(
    WindowedKernel(smallest_distance.compile(), aggregator),
    {"keypoints": "actor"},
    recipient_sources={"keypoints": "recipient"},
)
```

The `CombinedExtractor` joins this extractor with the one from step 3:

```python
from vassi.containers.sampling import CombinedExtractor

arena_and_distance = CombinedExtractor(
    {"arena": extractor, "distance": distance_in_window}
)
X_both, _ = dataset.sampler(random_state=0).sample(1.0, arena_and_distance)
print(X_both.shape)  # (1440, 154): 151 features and 3 statistics
print(arena_and_distance.names()[-1])  # distance: max[window=31](...)
```

## Features toward the nearest neighbors (`NeighborExtractor`)

If your labels belong to single animals, load the tracks with
`element_type="individual"`. A sample is then one timestamp of one rat, and the
annotations name an actor without a recipient (`import_annotations.md`). A
`NeighborExtractor` computes the features of this rat toward its `k` nearest neighbors
at the timestamp. It uses an extractor for dyads, with the rat as the actor and a
neighbor as the recipient. The columns of the nearest neighbor come first. A feature
with a window reads the tracks of the same neighbor in the whole window, also where
another rat is closer.

The example combines the speeds of the rat with its distances to two neighbors. The
speeds are in a separate extractor, because the `NeighborExtractor` would repeat them
for each neighbor. The code continues the script from the section on several extractors,
with its imports and its variables `rat` and `other`.

```python
from vassi.postural_features.common import speed

own = KernelExtractor(
    speed(rat, windows=[-3, -15], fill="edge", cross=True).compile(),
    {"keypoints": "actor"},
)
toward = KernelExtractor(
    distance(rat, other, cross=True).compile(),
    {"keypoints": "actor"},
    recipient_sources={"keypoints": "recipient"},
)
```

The `NeighborExtractor` calls `toward` for each of the two neighbors. In place of
`toward`, you can pass any other extractor for dyads, such as the one from step 3.

```python
from vassi.containers.sampling import NeighborExtractor

individuals = Dataset.from_file(Path("rats.arrow"), element_type="individual")
rat_extractor = CombinedExtractor(
    {"own": own, "nearest": NeighborExtractor(toward, keypoint_key="keypoints", k=2)}
)
X_rats, _ = individuals.sampler(random_state=0).sample(1.0, rat_extractor)
print(X_rats.shape)  # (720, 180): 18 speeds and 2 * 81 distances
print(rat_extractor.names()[18])
# nearest: neighbor 0: distance(<actor.0, recipient.0>)
```

`keypoint_key` names the column with the keypoints for the distances between the rats.
The distance from one rat to another is the smallest one from a keypoint of the first to
a keypoint of the second. To measure it from the snout of the rat to the whole body of
the others, select the keypoints with `Point`. Its first argument is here the name of the
column:

```python
body = Point("keypoints", 9)
nearest_to_snout = NeighborExtractor(
    toward, keypoint_key=body.select([0]), keypoint_key_other=body, k=1
)
```

The matrix contains only the features of `toward`, here all 81 distances and not the
smallest one, by which the neighbors are ranked. To get it as a column, join it with the
other expressions in the kernel of `toward`, as in
`concatenate([snout_to_body, ...]).compile()` (`feature_config.md`):

```python
snout_to_body = distance(rat.select([0]), other, cross=True).min()
```

On a dataset of dyads, the neighbors are those of the actor, without the recipient. You
can add the animals around the actor to the features of the dyad in this way. With three
rats, one is left:

```python
others = NeighborExtractor(toward, keypoint_key="keypoints", k=1)
X_around, _ = dataset.sampler(random_state=0).sample(
    1.0, CombinedExtractor({"dyad": extractor, "others": others})
)
print(X_around.shape)  # (1440, 232): 151 features of the dyad, 81 distances
```

- **Possible neighbors.** All animals with which the dataset was created can be
  neighbors. `with_selection`, `split` and `k_fold` choose the samples, and the animals
  that they leave out stay neighbors. To exclude an animal with incorrect tracks
  altogether, leave it out of `rats.arrow`.
- **Fewer than `k` neighbors.** The columns of the missing neighbors are NaN. The random
  forests of scikit-learn, XGBoost and `SharedTreesClassifier` accept NaN. Some other
  classifiers, such as `LogisticRegression`, raise an error.
- **New recordings.** An extractor does not contain any trajectories. You can use the
  one from the training for a new dataset. It does contain its arrays, such as the
  landmarks from step 2. If the landmarks of a recording are at other positions, create
  an extractor with the arrays of this recording. Do the same if the arrays are in a
  `source_scope` for other animals or groups.

### Training and test animals (`grouping_scope.Group`)

A test animal can be a neighbor in the samples of a train animal, for individuals and for
dyads. If features and labels are the same in both directions, labels leak between the
two sides, and the test score is too high. Only a grouping by whole groups prevents this.
Its mapping has to name every group of the dataset and no others. The function `by_group`
therefore makes it for a given dataset:

```python
from vassi.containers.scoping import grouping_scope


def by_group(dataset):
    return grouping_scope.Group({group: group for group, _ in dataset.actors})
```

Pass `group_by=by_group(annotated)` to `annotated.split`, and `group_by=by_group(train)`
to `k_fold` and `k_fold_predict` of the train side. The mapping gives each group a
separate block. If groups share animals, give them the same block. The rats here are in
both sessions, and a test needs further groups with other rats. The selection in step 2
of `training_a_classifier.md` leaves out samples by their recipient and not by their
neighbors.

## Probabilities from another model (`with_predictions`)

`predict` needs a model with the methods of the `Classifier` interface
(`training_a_classifier.md`). For any other model, compute the features of all samples
with `sample(1.0, extractor)` and run the model on them. The samples are in the order of
the dataset. Then attach the probabilities with
`annotated.with_predictions(probabilities, category_config=config)`. The array has the
shape `(num_samples, n_categories)` and the type float32 or float64. Its columns have
the order of the categories in `config`. For several targets, `with_predictions` takes
one matrix per target.

A wrong shape, NaN, or a negative or infinite value raises an error. Values above 1 do
not, and neither do these mistakes:

- **Samples of other actors.** A matrix does not contain the ids of the actors. If it
  comes from other actors with the same number of samples, `with_predictions` accepts
  it. Attach a matrix to the dataset from which you computed the features.
- **Matrices in another order.** `predict_proba` returns one matrix per target, in the
  order of the columns of `y`. If matrices of equal shape are in another order, each
  target gets the probabilities of another one.

## Mistakes to avoid

### Wrong results without an error

- **Groups that are smaller than those of the training.** With fewer than `k` neighbors,
  some features of a sample are NaN. A model that was trained without NaN predicts such
  samples without an error. Choose `k` by the smallest group that you want to predict.
- **`sample(1)` for all samples.** An integer is a number of samples, and `sample(1)`
  returns a single one. Use `sample(1.0)`.
- **A second draw from the same sampler.** A draw does not change the sampler, and the
  same call returns the same samples again. To get other samples, use the sampler that
  the first draw returned. `sampling.md` shows this.
- **`Global` for an array that differs between animals or sessions.** The features of
  all samples are computed with the same array. Use `Actor`, `Recipient`, `Dyad` or
  `Group` from `source_scope`.
- **Landmarks or keypoints in another order than in the config.** The kernel reads the
  points by their position. The features are then computed from the wrong points.
- **A kernel without a recipient on a dataset of dyads.** The features of all dyads of
  one actor are the same. Load the dataset with `element_type="individual"`, or add the
  recipient to the config.

### Errors

- **`KeyError: "no column 'pose'; ..."`.** A mapping of the `KernelExtractor` names a
  column that the tracks do not have. The extractor is created without an error, and
  `sample` raises it.
- **`ValueError: the extractor reads the recipient source 'recipient', but individuals
  have no recipient. ...`.** Load the dataset with `element_type="dyad"`, or put the
  extractor into a `NeighborExtractor`.
- **`AttributeError: ... object has no attribute 'y'`.** The dataset does not have
  annotations. Attach them with `with_annotations`.

## Related

- `feature_config.md` explains how to write `arena_config.py`.
- `running_a_kernel.md` computes the features for one group in a loop over its dyads, for
  example to test a config.
- `import_external_tracks.md` shows how to write `rats.arrow`.
- `import_annotations.md` shows how to build the table of annotations for step 5.
- `sampling.md` describes the sizes, filters and repeated draws of the `Sampler`.
