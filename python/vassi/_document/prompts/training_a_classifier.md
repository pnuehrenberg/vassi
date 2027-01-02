# Training a behavior classifier

Train a classifier on annotated behavior, and estimate its performance on animals that
are not in its training data. The guide splits the animals into a train and a test side,
draws a training batch with as many samples for rare behaviors as for frequent ones,
cross-validates the classifier on the train side, and trains a model on the whole train
side.

The example uses three rats in an arena, all tracked in the same two sessions. You need
an `AnnotatedDataset` of dyads with the categories background, approach, following and
attack (`import_annotations.md`), and the `KernelExtractor` for the arena
(`extraction_pipeline.md`). A sample is one timestamp of one dyad.

The script trains for one target, a set of categories that exclude each other. If your
behaviors can occur at the same time, use `several_targets.md`. It refers to steps 1 and
2 of this guide.

<!-- agent-only -->
## Pull the reference for this prompt

Run these commands in order where vassi is installed, or put `uv run` before each. Add
`--clipboard` if the user passes the output on to you.

```bash
# list the dataset module
vassi document vassi.containers.dataset --index

# list the scoring and sampling modules
vassi document vassi.containers.scoring vassi.containers.sampling --index

# the interfaces of classifiers, sampling and weighting functions, in full
vassi document vassi.containers.protocols.Classifier \
  vassi.containers.protocols.SamplingFn vassi.containers.protocols.WeightingFn \
  vassi.containers.protocols.per_category_weighting \
  vassi.containers.protocols.ensure_valid_classifier

# splitting and cross-prediction, in full
vassi document vassi.containers.dataset.AnnotatedDataset.split \
  vassi.containers.dataset.AnnotatedDataset.k_fold_predict

# training a model on a whole dataset, predicting and drawing samples, in full
vassi document vassi.containers.dataset.AnnotatedDataset.fit \
  vassi.containers.dataset.Dataset.predict \
  vassi.containers.sampling.Sampler.sample_by_categories

# the selection of dyads for a mutual behavior, in full
vassi document vassi.containers.dataset.Dataset.with_selection

# the groupings that keep an animal on one side, in full
vassi document vassi.containers.scoping.grouping_scope.Actor \
  vassi.containers.scoping.grouping_scope.Group
```

The `--index` listings show which other symbols exist. Pull the page of a symbol in
full, as the later commands do, before you use it.

## The task prompt

> I have my arena rats loaded as an annotated dyad dataset (behaviors background,
> approach, following and attack) and a compiled arena extractor. I want to train a
> classifier. Split off a test set with no animal on both sides, deal with the class
> imbalance in my behaviors, and give me a cross-validated estimate of how well the
> classifier does on new animals. Then train the model for my test set. For now I only
> want the estimate from the training side, because I need the test set for the final
> evaluation. The model is a scikit-learn classifier that I bring.
<!-- /agent-only -->

## Decide first

<!-- agent-only -->
Confirm with the user whatever the request leaves open. Start with the split and ask
which ids name the same animal.
<!-- /agent-only -->
If a model is validated on animals that it was trained on, the score looks excellent and
the model can still fail on new animals. Settle the split and the other points below
before you train.

- **Size of the train side.** The fraction of the animals to train on.
- **Animals in several groups.** List the ids that name the same animal. `group_by`
  needs them to keep the animal on one side (step 1).
- **Behaviors that both sides need.** Pass them to the split as `categories=`.
- **Class imbalance.** If some behaviors are much rarer than others, you can draw the
  same number of samples for each, weight the samples in the fit, or train without a
  correction. Each of them can give the best score, depending on the classifier, the
  behaviors and the metric. A search can compare numbers of background samples, with and
  without weights, together with the parameters of the model
  (`searching_for_settings.md`).
- **Mutual behaviors.** Some behaviors count for both animals, for example huddling. A
  training sample toward a test animal can leak the label of the reverse dyad, if this
  dyad is in the test set and both dyads share the same label at the same timestamp. The
  leak also requires symmetric features, such as distances. This data leakage can make
  the score far too high. Step 2 shows how to leave out these samples.
- **Number of folds.** The `k` of step 4 can be at most the number of animals on the
  train side.
- **Classifier.** Check whether its method `fit` accepts `sample_weight`, which the
  weights in steps 4 and 5 need. If it does not, pass `balance_sample_weights=False` in
  both.
- **Random seeds.** Set `random_state` for the split and in steps 2 to 5. Steps 4 and 5
  derive the seeds of their draws and models from it.

## A complete script

The code blocks of the five steps run in order as one script. It continues the script of
`extraction_pipeline.md` and uses its `extractor` (step 3) and `annotated` (step 5).
Step 2 balances the behaviors by drawing the same number of samples for each. "Weights
for the samples" shows the alternative.

### 1. Split by animal (`AnnotatedDataset.split`)

`split(size, *, categories=, group_by=, random_state=)` assigns each actor, with all of
its timestamps, to one side. An actor is one individual in one group, which makes
`rat_a` in `session_01` and `rat_a` in `session_02` two actors. Without `group_by` they
can end up on different sides, and `split` does not raise an error.
`grouping_scope.Actor` puts all actors of a rat into one block, and a block always stays
together. A plain id as the key stands for that id in every group. If one id names
different animals in different groups, use `(group, id)` as the key. The mapping has to
name every actor of the dataset and no others. The function `by_animal` therefore makes
it for a given dataset, here for `annotated` and in step 4 for the train side.

```python
from vassi.containers.scoping import grouping_scope


def by_animal(dataset):
    return grouping_scope.Actor({animal: animal for _, animal in dataset.actors})
```

`size` is the fraction of the actors for the train side, which is returned first.
`categories=` lists the behaviors that have to occur on both sides. Because of the
blocks and these behaviors, the train side can end up smaller or larger than `size`.

```python
train, test = annotated.split(
    0.67,
    categories=["background", "approach", "following", "attack"],
    group_by=by_animal(annotated),
    random_state=0,
)
```

`train` contains two rats and `test` the third one, each with both sessions. The split
assigns a dyad by its actor. The test rat is still the recipient in some dyads of the
train side, and the script also trains on the samples of these dyads. Approach,
following and attack are behaviors of the actor, which is always a train rat here.

If each animal is in only one group, you can keep whole groups on one side. Use the
function `by_group` of `extraction_pipeline.md` in place of `by_animal`, here and in the
later steps. The recipients on the train side are then train animals too. This does not
work for the rats here, which are all in both sessions and would be on both sides. If
the features come from a `NeighborExtractor`, only this grouping keeps test animals out
of the training samples.

### 2. Training batch from the train side (`sample_by_categories`)

`train.sampler()` returns a `Sampler`, and its method `sample_by_categories` draws
samples of the train side. It returns their features `X`, their labels `y` and the
config of the labels. The last element of the result is a sampler without the drawn
samples. The script does not need it and assigns it to `_`.

`sizes` sets the number of samples for each behavior. Equal numbers balance the batch,
even if some behaviors are rare. When a behavior has fewer samples than its size, the
draw returns all of them without an error. Choose sizes up to the number of samples of
the rarest behavior in the smallest training part of step 4. Here, such a part is one
rat with 60 samples of each behavior.

For a mutual behavior, draw from
`train.with_selection(train.actors, include_recipients=True)` in place of `train`, and in
step 4 from the same selection of `dataset`. The selection leaves out the samples toward
animals that are not among the actors of the dataset, here half of the train side. In
step 4, the training part of each fold then needs at least two animals of the same
session, more than in this example. You do not need the selection if whole groups stay on
one side.

```python
sizes = {"background": 60, "approach": 60, "following": 60, "attack": 60}

(X, y, cfg), _ = train.sampler(random_state=0).sample_by_categories(
    sizes, extractor, background="background"
)
print(X.shape)  # (240, 151), float64
print(y.shape)  # (240,), uint8 codes of the categories in cfg
```

### 3. Classifier (`classifier.fit`)

`X` and `y` are NumPy arrays. Train a classifier of scikit-learn with them:

```python
from sklearn.ensemble import RandomForestClassifier

classifier = RandomForestClassifier(random_state=0)
classifier.fit(X, y)
```

This classifier can predict new animals. Step 4 estimates its performance. `train.fit` in
step 5 does the draw and the training in one call.

Steps 4 and 5 accept any classifier that has the methods `fit`, `predict_proba`,
`get_params` and `set_params` and the parameter `random_state`. `ensure_valid_classifier`
from `vassi.containers.protocols` checks this. A bare `sklearn.pipeline.Pipeline` does
not have `random_state`. Wrap it in a classifier that takes `random_state` and passes it
to the random step of the pipeline.

### 4. Cross-validation on the train side (`k_fold_predict`)

The cross-validation repeats steps 2 and 3 with different train animals. It therefore
takes the draw as a function and calls it with the animals to train on. `sampling_fn`
contains the draw of step 2, with `dataset` in place of `train`:

```python
def sampling_fn(dataset, extractor, *, random_state=None):
    drawn, _ = dataset.sampler(random_state=random_state).sample_by_categories(
        sizes, extractor, background="background"
    )
    return drawn  # features, labels and config
```

`k_fold_predict(k, model, extractor, sampling_fn, *, group_by=, balance_sample_weights=,
random_state=)` divides the train actors into `k` folds. For each fold, it fits a copy
of the classifier to samples of the other folds and predicts the actors of the fold.
Each train actor is in one fold and gets its predictions from a model that was trained
without it. The call returns these out-of-fold predictions as an
`AnnotatedPredictedDataset`. Their macro-F1, the mean of the F1 scores of all
categories, is `discretize().f1_score_timestamps().mean()`.

Pass `group_by` to keep each rat in one fold, as in step 1. Each copy of the classifier gets
a new `random_state`. `classifier` itself is not changed.

`k` can be at most the number of blocks. The two train rats allow two folds, and each
model is trained on one rat only. `balance_sample_weights` is `True` by default. Each
fold then fits its model with the weights that "Weights for the samples" describes. For
the balanced batches here, all weights are 1.

Every fold has to contain every category of the dataset's config, or the call raises an
error before the first fit. If too few animals show a behavior, pass the others as
`categories`, for example `categories=["background", "approach", "following"]` if attacks
are rare. The training part of each fold still needs samples of the rare behavior. It
usually has them if at least two animals show it. If only one does, leave the behavior
out of `sizes`.

```python
cv = train.k_fold_predict(
    2,
    classifier,
    extractor,
    sampling_fn,
    group_by=by_animal(train),
    random_state=0,
)
macro_f1 = cv.discretize().f1_score_timestamps().mean()
```

The seed of each draw is derived from `random_state` and passed to `sampling_fn`. If the
draw uses this seed, the same integer gives the same estimate again.

### 5. Model for the test side (`AnnotatedDataset.fit`)

The cross-validation does not return the models of its folds. `train.fit` trains one model
on the whole train side. Like steps 2 and 3, it draws a batch and calls the method `fit`
of a classifier, here a copy of `classifier`. The result is equivalent to the classifier
of step 3. Only the random seeds differ, because `train.fit` derives one for the draw and
one for the classifier from its `random_state`. By default, `train.fit` also passes weights
to the classifier, as `k_fold_predict` does ("Weights for the samples"). For a balanced
batch, all weights are 1.

The estimate of step 4 applies only to a model that is trained in the same way. Pass the
classifier, the extractor and the sampling function of step 4, and the same
`balance_sample_weights` if you set it there.

The call returns the fitted model and the config of the drawn samples. `predict` needs
both.

```python
model, cfg = train.fit(classifier, extractor, sampling_fn, random_state=0)
```

Do not use `test` yet. It is used once, at the end of `refining_predictions.md`.

## New recordings (`Dataset.predict`)

After the final evaluation, train the final model on all animals, with the same
arguments:

```python
final_model, final_cfg = annotated.fit(
    classifier, extractor, sampling_fn, random_state=0
)
```

The model can predict a recording without annotations. Import its tracks as before
(`import_external_tracks.md`), here with `SESSIONS = ["session_03"]` and the file name
`new_rats.arrow`. Load them with the same `element_type` as for the training. The result
is a `PredictedDataset` with probabilities and without labels.

```python
from pathlib import Path

from vassi.containers.dataset import Dataset

new = Dataset.from_file(Path("new_rats.arrow"), element_type="dyad")
predicted_new = new.predict(final_model, extractor, category_config=final_cfg)
```

The steps from these probabilities to labels are those under "Final evaluation on
the test side" in `refining_predictions.md`.

## Other options

The script above works without them.

### Weights for the samples (`balance_sample_weights`)

Weights are the alternative to a balanced draw. Draw the samples in proportion to the
frequency of each behavior. By default, `k_fold_predict` and `train.fit` weight the
drawn samples, and every behavior then has the same total weight, as with the balanced
`sample_weight` of scikit-learn. Choose one of the two corrections. The weights of a
batch that is already balanced are nearly equal and change little.

The example draws all samples, with the size `1.0` for each behavior, and
cross-validates the classifier with them:

```python
all_samples = {"background": 1.0, "approach": 1.0, "following": 1.0, "attack": 1.0}


def draw_all_samples(dataset, extractor, *, random_state=None):
    drawn, _ = dataset.sampler(random_state=random_state).sample_by_categories(
        all_samples, extractor
    )
    return drawn


weighted_cv = train.k_fold_predict(
    2,
    classifier,
    extractor,
    draw_all_samples,
    group_by=by_animal(train),
    random_state=0,
)
```

To set the weights yourself, pass a function as `balance_sample_weights`. Its weights
replace the balanced ones. `per_category_weighting` creates such a function from one
weight for each behavior. Every sample gets the weight of its behavior:

```python
from vassi.containers.protocols import per_category_weighting

weights = per_category_weighting(
    {"background": 1.0, "approach": 2.0, "following": 2.0, "attack": 4.0}
)
custom_cv = train.k_fold_predict(
    2,
    classifier,
    extractor,
    draw_all_samples,
    group_by=by_animal(train),
    balance_sample_weights=weights,
    random_state=0,
)
```

For another rule, write a function that takes the category codes of the drawn samples
and the keyword argument `category_config`. It returns a float64 array with one weight
for each sample (`WeightingFn` in `vassi.containers.protocols`). With
`balance_sample_weights=False`, the samples do not get weights.

Some classifiers have a setting for weights, such as `class_weight="balanced"` in
scikit-learn. Most of them multiply these weights by those of `balance_sample_weights`,
and rare behaviors then get too much weight. If you use this setting, pass
`balance_sample_weights=False`.

If you choose one of these options, use the same sampling function and the same
`balance_sample_weights` in steps 4 and 5 and for new recordings.

## Mistakes to avoid

### Wrong results without an error

- **A split without `group_by` when an animal is in several groups.** The score is too
  high (step 1). The same applies to `k_fold_predict`.
- **A category without a size in `sampling_fn`.** The model cannot predict this
  category, and the scores leave it out.
- **Use of `test` for training or tuning.** The score of `test` then no longer shows how
  the model does on new animals. Cross-validate on the train side, and evaluate `test` once
  at the end.
- **Swapped labels after `predict`.** `predict` assigns the probability columns to the
  categories of `category_config` by position. A config with the same categories in
  another order swaps the labels. Pass the config that `train.fit` returned with the
  model. `k_fold_predict` does this for you, and `f1_score_timestamps` uses the config of
  the predictions.
- **`split(0.2)` for a test side of 20%.** `size` is the size of the train side. With
  `split(0.2)` you train on 20% of the actors.

### Errors

- **`ValueError: category '...' occurs only ...`.** Too few animals show the category for
  a split or for `k` folds. For folds, use fewer of them, or pass `categories` (step 4).
- **`ValueError: fold ...: sampling_fn did not draw samples of '...'`.** The training part
  of the fold does not have samples of this category. Only one animal shows it, for
  example. `train.fit` raises the same error without the number of a fold.
- **`TypeError: ... got an unexpected keyword argument 'sample_weight'`.** The classifier
  does not accept weights. Pass `balance_sample_weights=False` to `k_fold_predict` and
  `train.fit`.
- **`ValueError: the result of predict_proba has shape ..., expected ...`.** If the
  numbers of columns differ, the model was trained on other categories than those of the
  `category_config` passed to `predict`. Pass the config that `train.fit` returned with
  the model.

## Related

- `refining_predictions.md` tunes the postprocessing on `cv`, explains the three F1
  levels, and evaluates `test` with the fitted `model`.
- `sampling.md` explains the `Sampler` in detail (sample counts and fractions,
  restrictions, negatives for dyads).
