# Drawing training samples with the Sampler

Draw training samples from your dataset, with or without labels, from the animals and
timestamps that your question needs. You can set the number of samples for each
behavior, and draw negative examples for a classifier of dyads.

The example uses three rats in an arena, all tracked in the same two sessions. A sample
is one timestamp of one dyad, an ordered pair of an actor and a recipient. You need the
`Dataset` of dyads and the `KernelExtractor` for the arena (`extraction_pipeline.md`).
Steps 2 and 4 to 6 also need an `AnnotatedDataset` with the categories background,
approach, following and attack (`import_annotations.md`).

The guide describes all methods of the `Sampler` that draw samples, the size of a draw,
the selection of actors and timestamps, several draws without repeated samples, and
`random_state`.

<!-- agent-only -->
## Pull the reference for this prompt

Run these commands in order where vassi is installed, or put `uv run` before each. Add
`--clipboard` if the user passes the output on to you.

```bash
# list the sampling module and the two scoping modules
vassi document vassi.containers.sampling \
  vassi.containers.scoping.selection_scope \
  vassi.containers.scoping.interaction_scope --index

# the draws that return a feature matrix, in full
vassi document vassi.containers.sampling.Sampler.sample \
  vassi.containers.sampling.Sampler.sample_from \
  vassi.containers.sampling.Sampler.sample_by_categories

# the draws that return indices, in full
vassi document vassi.containers.sampling.Sampler.subsample_indices \
  vassi.containers.sampling.Sampler.subsample_indices_by_categories \
  vassi.containers.sampling.Sampler.subsample_indices_from \
  vassi.containers.sampling.Sampler.subsample_foreground_with_other

# the filter for dyads, and pinned and excluded samples, in full
vassi document vassi.containers.sampling.Sampler.where \
  vassi.containers.sampling.Sampler.with_pinned \
  vassi.containers.sampling.Sampler.with_excluded \
  vassi.containers.sampling.Sampler.pinned \
  vassi.containers.sampling.Sampler.excluded \
  vassi.containers.sampling.Sampler.reset

# the distances between animals and the scopes for actors and behaviors, in full
vassi document vassi.containers.sampling.DistanceMatrix \
  vassi.containers.scoping.selection_scope.Actor \
  vassi.containers.scoping.selection_scope.SpecificActor \
  vassi.containers.scoping.interaction_scope.ThisDyad \
  vassi.containers.scoping.interaction_scope.AnyDyad
```

The `--index` listing shows which other symbols exist. Pull the page of a symbol in
full, as the later commands do, before you use it.

## The task prompt

> I have my arena rats loaded as a dyad dataset, and a compiled arena extractor. For
> one model I only want a feature matrix, with training samples drawn from the
> dataset and no labels yet. For a second model I have behavior annotations
> (background, approach, following and attack), and I want a training set with the
> same number of samples for each behavior, however often they occur. Sometimes I
> also want to draw only from one rat, from the timestamps of one behavior, or from a
> list of samples. For the dyad classifier I also need negatives. These are
> timestamps at which the actor is active, but not toward this recipient.
<!-- /agent-only -->

## Decide first

<!-- agent-only -->
Confirm with the user whatever the request leaves open.
<!-- /agent-only -->
Settle what a draw should contain before you write code. If the balance of the
behaviors, the number of samples, the actors or the dyads do not fit your question, the
code still runs without an error, and the model is trained on the wrong samples.

- **Labels.** `sample` returns features without labels (step 1). `sample_by_categories`
  returns both (step 2).
- **Share of each behavior.** The same number of samples for each behavior, a share in
  proportion to its frequency, or a separate size for each.
- **Number of samples.** A count (`int`) or a fraction of the available samples
  (`float`).
- **Actors and timestamps.** All samples, or only those of some actors (step 3), of a
  behavior (step 4), or from a list that you made earlier (step 5).
- **Positives and negatives of a dyad classifier.** In a positive sample, the actor
  directs a behavior at this recipient (step 4). In a negative sample, the actor is
  active, but not toward this recipient. If you need negatives, settle how many to draw
  for each neighbor rank of the recipient. Rank 0 is the animal closest to the actor
  (step 6).
- **Repeatable draws.** Set `random_state` if another run has to draw the same samples.

## A complete script

The code blocks of the six steps run in order as one script. It continues the script of
`extraction_pipeline.md` and uses its `dataset` (step 1), `extractor` (step 3) and
`annotated` (step 5). The dataset has 1440 samples, from two sessions with six dyads of
120 timestamps each. The extractor computes 151 features.

Every call starts with a new sampler. `dataset.sampler(random_state=0)` creates one, and
so does `Sampler(dataset, random_state=0)` with the class from
`vassi.containers.sampling`. A draw does not change its sampler. It returns a new one
that excludes the drawn samples, as the last element of the result. The steps do not
need it and assign it to `_`. "Several draws without repeated samples" shows how to use
it.

### 1. Features without labels (`sample`)

`sample(size, extractor)` draws samples, computes their features and returns
`(X, new_sampler)`. The dataset does not need annotations. A `size` of type `int` is a
number of samples. A `float` is a fraction, and `1.0` returns all samples.

`sample` does not balance the behaviors of an annotated dataset. An interval is an
uninterrupted stretch of timestamps in one category. The draw first reserves one sample
for each interval (`min_per_stratum=1`) and splits the rest of the size among the
intervals, in proportion to the timestamps that are left in each. Behaviors with many
short intervals get a larger share if the size is small. If the size is too small for
all reservations, some intervals do not get a sample, and the call does not raise an
error. To balance the behaviors, set a size for each (step 2).

```python
X_all, _ = dataset.sampler(random_state=0).sample(1.0, extractor)  # (1440, 151)
X_count, _ = dataset.sampler(random_state=0).sample(8, extractor)  # (8, 151)
```

### 2. Balanced draw with labels (`sample_by_categories`)

`sample_by_categories` takes a size for each category. Equal sizes give the same number
of samples for each behavior, however often it occurs. When a category has fewer samples
than its size, the draw returns all of them without an error. Approach, following and
attack have 180 samples each, and a draw with a size of 200 would return these 180.
Compare the sizes with `annotated.num_samples_by_category()` first.
`annotated.num_intervals_by_category()` returns the number of intervals of each
category. If a size is at least this number, each interval of the category gets a
sample.

The call returns `((X, y, cfg), new_sampler)`. `X` is a float64 array of shape
`(n, 151)`. `y` contains the category codes of the `n` samples as uint8, and `cfg` is
the `CategoryConfig` that gives the names of these codes. `background=` sets the
background category of `cfg`, by default that of the dataset. This category needs a size
too.

```python
(X, y, cfg), _ = annotated.sampler(random_state=0).sample_by_categories(
    {"background": 40, "approach": 40, "following": 40, "attack": 40},
    extractor,
    background="background",
    random_state=0,
)
print(X.shape)  # (160, 151)
print(y.shape)  # (160,)
```

### 3. Samples of one rat (`with_selection`)

The sampler does not have an argument for actors. Select them in the dataset before you
create the sampler. `Dataset.with_selection` returns a dataset with the dyads in which
the selected rat is the actor. `selection_scope.Actor` selects it in every session, and
`selection_scope.SpecificActor` in one session.

```python
from vassi.containers.scoping import selection_scope

residents = dataset.with_selection([selection_scope.Actor("rat_a")])
X_r, _ = residents.sampler(random_state=0).sample(1.0, extractor)  # (480, 151)

one_session = dataset.with_selection(
    [selection_scope.SpecificActor("session_01", "rat_a")]
)
X_s, _ = one_session.sampler(random_state=0).sample(1.0, extractor)  # (240, 151)
```

### 4. Timestamps of a behavior (`where`)

`where` returns the samples that pass a filter, here those of one behavior. It needs
annotated dyads. `ThisDyad("approach")` selects the timestamps at which the dyad itself
is annotated with approach. `AnyDyad("approach")` selects all timestamps at which the
actor approaches any recipient. Both take one or more categories. Without a filter,
`where` returns every sample that is not excluded.

`where` does not draw. It returns `(indices, dm)` without a new sampler. `dm` contains
distances between the animals and is `None` unless you filter by neighbor rank (see
"Filters by neighbor rank"). Only this filter reads the column `keypoint_key`, but the
argument is always required. `indices` is an array of type uint64. With it,
`annotated.y[approach_idx]` returns the labels of the samples.

```python
from vassi.containers.scoping import interaction_scope

approach_idx, _ = annotated.sampler(random_state=0).where(
    category=interaction_scope.ThisDyad("approach"), keypoint_key="keypoints"
)
```

### 5. Draw from given samples (`subsample_indices_from`)

`subsample_indices_from(pool, size)` draws from the sample indices in `pool`, for
example from the result of `where`. A fraction refers to the samples in `pool`, and a
count above their number returns all of them. `pool` is a 1-D array of type uint64 or
int64, and the result is always uint64. Indices that are past the last sample or
excluded are ignored without an error. The drawn indices are in ascending order.
`sample_from(pool, size, extractor)` draws in the same way and returns the features of
the samples in this order. The example draws half of the approach samples from step 4:

```python
idx, _ = annotated.sampler(random_state=0).subsample_indices_from(
    approach_idx, 0.5, random_state=0
)
```

### 6. Negatives by neighbor rank (`subsample_foreground_with_other`)

Negatives for a dyad classifier are timestamps at which the actor shows a behavior
toward another recipient, while the dyad with this recipient is labeled as background.
`subsample_foreground_with_other(size_per_rank, ...)` draws them by the neighbor rank of
the recipient. Rank 0 is the animal closest to the actor. `size_per_rank` is a dict. A
rank as the key gets a separate size, and a tuple of ranks gets one size for all of them
together. With the same size for each rank, close and distant recipients are equally
frequent in the negatives.

The method needs annotated dyads and the name of the keypoint column for the distances
(`keypoint_key`). It returns `(indices, dm, new_sampler)`. In contrast to `where`, it
draws at random, and the new sampler excludes the drawn samples. `dm` is a dict with the
`DistanceMatrix` of each session.

The example draws 30 negatives toward the closest neighbor of the actor, and 30 toward
the second closest:

```python
neg_idx, dm, _ = annotated.sampler(random_state=0).subsample_foreground_with_other(
    {0: 30, 1: 30}, keypoint_key="keypoints", random_state=0
)
print(neg_idx.size)  # 60, or fewer if a rank does not have 30 negatives
```

The negatives belong to the background of the training set. To get their features and
labels together with those of the behaviors, pin them and call `sample_by_categories`. A
draw returns all pinned samples, and they count toward the size of their category. Pin
them on a new sampler, because the one that the draw returned excludes them. If you
excluded other samples before the draw, pin the negatives on the sampler from before the
draw. A new sampler can draw the excluded samples again.

The 60 background samples of this draw are the negatives. With a larger size for the
background, the draw keeps them and adds other background samples.

```python
sampler = annotated.sampler(random_state=0).with_pinned(neg_idx)
(X_hard, y_hard, cfg_hard), _ = sampler.sample_by_categories(
    {"approach": 40, "following": 40, "attack": 40, "background": neg_idx.size},
    extractor,
    background="background",
    random_state=0,
)
print(X_hard.shape)  # (180, 151)
```

If you want to test the model on other animals, split the dataset before you sample, and
draw from the train side only. The split assigns actors, and an actor is one individual
in one group. A rat in two sessions can end up on both sides unless `group_by` keeps it
together (step 1 of `training_a_classifier.md`). If a behavior counts for both animals,
such as huddling, step 2 of that guide shows how to leave out the samples toward a test
animal.

## Other sampling options

The script above works without them.

### Other sizes for `sample_by_categories`

The sizes can differ between the categories. An `int` is a number of samples, and a
`float` is a fraction of the samples of this category.

- **Fractions.** `{"approach": 0.5, "background": 0.5}` draws half of the samples of
  each category, and their ratio stays the same.
- **One size for several categories.** `{("approach", "following"): 300}` draws 300
  samples in total from the timestamps of both. `y` and `cfg` keep the two categories
  apart, and a model that is trained on them predicts both.
- **Fewer categories.** Categories without a size are not drawn, and `cfg` does not list
  them. You can train on two or three categories of a larger ethogram in this way, and
  choose with `background=` which of them is the background.

```python
sampler = annotated.sampler(random_state=0)
(X_pooled, y_pooled, cfg_pooled), _ = sampler.sample_by_categories(
    {("approach", "following"): 60, "background": 60},
    extractor,
    background="background",
    random_state=0,
)
print(cfg_pooled.categories)  # ['background', 'approach', 'following']
```

### One class from several categories

To train one class for approach and following, merge the labels first. Start with the
new name of each category. A category that is not in `merged` keeps its name.

```python
from vassi.columnar_store.dtype import CategoricalDType

old = annotated.category_config.categories
merged = {"approach": "social", "following": "social"}
new = [merged.get(name, name) for name in old]
new_dtype = CategoricalDType(list(dict.fromkeys(new)))
print(new_dtype.categories)  # ['background', 'social', 'attack']
```

Then give the intervals a `category` column with the new names. `merge` joins an
approach and the following after it to one interval.

```python
import numpy as np

from vassi.columnar_store.store import ColumnBuffer

dyad = ["group", "actor", "recipient"]
table = annotated.annotations
labels = np.array([new[code] for code in table.column("category")])
column = ColumnBuffer(new_dtype, (len(labels),))
column.extend(new_dtype.encode_array(labels))
relabeled = (
    table.select_metadata_columns(dyad)
    .with_column("category", column.into_column())
    .merge(group_by=dyad, condition=["category"])
)
```

Attach the new table, and draw from the result. The table does not contain unlabeled
time, which stays unlabeled with `gaps="unlabeled"`.

```python
from vassi.containers import CategoryConfig

social = dataset.with_annotations(
    relabeled,
    category_config=CategoryConfig.from_dtype(new_dtype, background="background"),
    gaps="unlabeled",
)
sampler = social.sampler(random_state=0)
(X_merged, y_merged, cfg_merged), _ = sampler.sample_by_categories(
    {"social": 60, "background": 60}, extractor, random_state=0
)
print(cfg_merged.categories)  # ['background', 'social']
```

### Indices of the drawn samples (`subsample_indices`)

`subsample_indices` draws like `sample`, and `subsample_indices_by_categories` like
`sample_by_categories`. They return the indices of the samples and do not compute
features. The first returns `(indices, new_sampler)`, the second
`(indices, cfg, new_sampler)`. Use them to look up labels, or for a computation of your
own. Each index is the position of a sample in `annotated.y`, whose codes follow
`annotated.category_config`. The returned indices are of type uint64. Methods that take
indices, such as `with_pinned`, accept uint64 and int64.

```python
idx, _ = annotated.sampler(random_state=0).subsample_indices(8, random_state=0)
labels = annotated.y[idx]  # (8,) uint8, the behaviors are not balanced
```

### Unlabeled timestamps

In a dataset annotated with `gaps="unlabeled"`, some timestamps do not have a label.
Draws by category and the negatives of step 6 leave them out, and the `y` of
`sample_by_categories` stays uint8. `where` with `ThisDyad` leaves them out as well.
With `AnyDyad`, it returns an unlabeled timestamp of a dyad if the actor shows the
behavior toward another recipient.

`sample` and `subsample_indices` draw unlabeled timestamps like any other, and
`annotated.y[idx]` is NaN there. If you pin one, `subsample_indices_by_categories`
returns it and `sample_by_categories` raises `ValueError`. To draw labeled samples only,
pass them as the `pool`:

```python
labeled_samples = np.flatnonzero(annotated.labeled)
idx, _ = annotated.sampler(random_state=0).subsample_indices_from(labeled_samples, 8)
```

### Counts and fractions (`size`)

An `int` is a number of samples. If it is larger than the number of available samples,
the draw returns all of them without an error. A `float` in `(0, 1]` is a fraction of
the available samples, and a fraction above 1 raises `ValueError`. Excluded samples are
not available. In `subsample_indices_from` and `sample_from`, only the samples in `pool`
and the pinned ones are available.

```python
sampler = dataset.sampler(random_state=0)
X_one, _ = sampler.sample(1, extractor)  # (1, 151)
X_all, _ = sampler.sample(1.0, extractor)  # (1440, 151)
X_more, _ = sampler.sample(10_000, extractor)  # (1440, 151), all samples
```

### Several draws without repeated samples (`excluded`, `pinned`, `reset`)

If you repeat a draw on the same sampler, you get the same samples again. To get other
samples, use the sampler that the draw returned. Its `excluded` array contains the
samples of all earlier draws. `with_excluded(indices)` adds samples to it, and `reset()`
returns a sampler without excluded and pinned samples.

`with_pinned(indices)` returns a sampler whose next draw includes the given samples,
also if they are outside the `pool` of `subsample_indices_from`. They count toward the
size. Repeated calls add up. After `[0, 1]` and then `[1, 2]`, the samples 0, 1 and 2
are pinned.

The `random_state` of the sampler is the seed for all its draws, and each new sampler
continues where the last draw stopped. A `random_state` in a draw applies to this draw
only and does not change the random numbers of later draws. Without a seed, each run
draws other samples.

```python
base = annotated.sampler(random_state=0)
first, after_first = base.subsample_indices(8)
again, _ = base.subsample_indices(8)  # the same samples as `first`
second, _ = after_first.subsample_indices(8)  # none of the samples in `first`
fresh = after_first.reset()  # `excluded` and `pinned` are empty
```

This draw returns the samples 0, 1 and 2, and five others:

```python
pins = np.array([0, 1, 2], dtype=np.uint64)
forced, _ = base.with_pinned(pins).subsample_indices(8, random_state=0)
```

### Filters by neighbor rank (`where`)

Besides `category=`, `where` has two more filters. `neighbor_rank` is a list of ranks,
for example `[0]` for the closest neighbor. `not_directed_at_recipient=True` keeps only
timestamps that are labeled as background in this dyad. A sample has to pass all
filters. With three rats, every actor has two neighbors. The ranks 0 and 1 have 720
samples each, together all 1440. For a rank that does not occur, `where` returns an
empty array.

`where` does not take a size. Pass its result to `subsample_indices_from`, or to
`sample_from` for the features. `subsample_foreground_with_other` does this for each key
of `size_per_rank`, with the filters below. Write the two calls yourself if you need
other filters.

The example draws the same samples as `subsample_foreground_with_other({0: 30}, ...)`
with this seed:

```python
foreground = annotated.category_config.foreground
sampler = annotated.sampler(random_state=0)
neg_r0_pool, dm0 = sampler.where(
    category=interaction_scope.AnyDyad(*foreground),
    neighbor_rank=[0],
    not_directed_at_recipient=True,
    keypoint_key="keypoints",
)
neg_r0, _ = sampler.subsample_indices_from(neg_r0_pool, 30, random_state=0)
```

With `neighbor_rank`, `where` computes the distances between the animals at every
timestamp. The time for this grows with the number of timestamps and with the square of
the number of animals. The sampler, and all samplers that its methods return, keep the
distances for later calls with the same `keypoint_key`. If you create a new sampler from
the dataset, pass the returned distances as `dm=`:

```python
idx_again, _ = annotated.sampler(random_state=0).where(
    neighbor_rank=[0], keypoint_key="keypoints", dm=dm0
)
```

## Mistakes to avoid

### Wrong results without an error

- **`X, y = sampler.sample(...)`.** The second value is the new sampler. Only
  `sample_by_categories` returns labels, as `(X, y, cfg)` in its first value.
- **`1` in place of `1.0`.** `sample(1, extractor)` draws one sample, and
  `sample(1.0, extractor)` returns all.
- **A size above the number of samples.** The draw returns fewer samples than the size,
  and the behaviors are no longer balanced (step 2).
- **A tuple key for two sizes or for one class.** `{(0, 1): 3}` draws 3 samples in total
  from ranks 0 and 1. For 3 samples from each rank, write `{0: 3, 1: 3}`. The categories
  of a tuple keep their labels. For one class, merge the labels first (see "One class
  from several categories").
- **Drawn samples as the `pool` of the returned sampler.** This sampler excludes them,
  and they are ignored. The draw raises an error only if `pool` does not have other
  samples. Use a new sampler or the one from before the draw.
- **A split of the drawn samples.**
  `sklearn.model_selection.train_test_split` on a drawn `(X, y)` puts timestamps of the
  same actor on both sides. This leakage makes the score too high. You cannot split by
  animal later, because `X` does not contain the ids of the actors. Split the dataset
  before you sample.

### Errors

- **`ValueError: background '...' must be among the categories named in
  category_sizes`.** The background needs a size too, also if you do not pass
  `background=`. Pinned negatives count toward it (step 6).
- **`ValueError: the container does not have samples to draw for the key ... of
  size_per_rank`.** Groups of two animals do not have negatives, because an actor has only
  one recipient.
- **`ValueError: index ... cannot be both pinned and excluded`.** You pinned samples on
  the sampler that their draw returned. Pin them on a new sampler or on the one from
  before the draw (step 6).
- **`TypeError: argument 'neighbor_rank'`.** `neighbor_rank` takes a list. Write
  `neighbor_rank=[0]` in place of `neighbor_rank=0`.
- **`TypeError: Dataset.with_selection: ThisDyad(...) is no actor id`.** `with_selection`
  selects actors. Pass `ThisDyad` and `AnyDyad` to `where(category=...)`.
- **`TypeError: type 'containers.Sampler' is not subscriptable`.** `Sampler` does not
  take a type in brackets, as in `Sampler[Dyad]`. Write `Sampler(dataset)`.

## Related

- `extraction_pipeline.md` builds the `KernelExtractor` and computes the features of all
  dyads.
- `import_annotations.md` builds the `AnnotatedDataset`.
- `import_external_tracks.md` loads the `Dataset` of dyads from your tracking data.
- `training_a_classifier.md` splits the animals into a train and a test side and trains a
  classifier.
- `several_targets.md` draws samples for behaviors that can occur at the same time.
