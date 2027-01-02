# Behaviors that can occur at the same time

Train a classifier for behaviors that can occur at the same time, evaluate each of them,
and label a new recording. The guide starts from one table of intervals per behavior and
goes on to cleaned predictions and a score for each behavior.

The example continues with the arena rats of the other guides. A rat can touch another
one with its snout or a paw while it approaches it, and both labels then belong to the
same timestamps. Approach and contact are therefore two targets, each with a list of
categories and a background. Both were scored as yes or no for the rat that approaches
or touches the other one, approach in both sessions and contact only in the first one.
You need the tracks in `rats.arrow`, a table of intervals for each target
(`import_annotations.md`), and the `KernelExtractor` for the arena
(`extraction_pipeline.md`).

The steps are those of `training_a_classifier.md` and `refining_predictions.md`. If you
already use them for one target, the table shows the differences.

| Step | One target | Several targets |
|---|---|---|
| Annotations | a table and a `CategoryConfig` | a dict of tables and a dict of configs |
| Dataset | `AnnotatedDataset` | `MultiTargetDataset` |
| Labels `y` | one code per sample | one column of codes per target |
| Draw | `Sampler.sample_by_categories` | `MultiTargetDataset.sample_by_categories` |
| Classifier | for example a random forest | `SharedTreesClassifier` or `OneClassifierPerTarget` |
| Smoothing and cleaning | methods of the predictions | the same methods within `map_targets` |
| Thresholds | by category | by target and category |
| Scores | an array | a dict with an array for each target |

<!-- agent-only -->
## Pull the reference for this prompt

Run these commands in order where vassi is installed, or put `uv run` before each. Add
`--clipboard` if the user passes the output on to you.

```bash
# list the module of the datasets with several targets
vassi document vassi.containers.multi_target --index

# attaching the tables, and the labels of all targets, in full
vassi document vassi.containers.dataset.Dataset.with_annotations \
  vassi.containers.multi_target.MultiTargetDataset.target \
  vassi.containers.multi_target.MultiTargetDataset.y

# the split, the selection of actors, the draw and predicting, in full
vassi document vassi.containers.multi_target.MultiTargetDataset.split \
  vassi.containers.multi_target.MultiTargetDataset.with_selection \
  vassi.containers.multi_target.MultiTargetDataset.sample_by_categories \
  vassi.containers.multi_target.MultiTargetDataset.predict

# cross-prediction, and training a model on a whole dataset, in full
vassi document vassi.containers.multi_target.MultiTargetDataset.k_fold_predict \
  vassi.containers.multi_target.MultiTargetDataset.fit

# the two classifiers, in full
vassi document vassi.optimization.SharedTreesClassifier \
  vassi.optimization.OneClassifierPerTarget

# the interfaces of classifiers and sampling functions, in full
vassi document vassi.containers.protocols.MultiTargetClassifier \
  vassi.containers.protocols.MultiTargetSamplingFn

# probabilities, labels and scores of each target, in full
vassi document vassi.containers.multi_target.MultiTargetDataset.with_predictions \
  vassi.containers.multi_target.PredictedMultiTargetDataset.map_targets \
  vassi.containers.multi_target.PredictedMultiTargetDataset.discretize \
  vassi.containers.multi_target.PredictedMultiTargetDataset.f1_score_annotations
```

The `--index` listing shows which other symbols exist. Pull the page of a symbol in
full, as the later commands do, before you use it.

The script calls `by_animal`, which `training_a_classifier.md` defines. Read that guide
too, and `refining_predictions.md` for smoothing and cleaning. If the user wants a search
for better settings, read `searching_for_settings.md`.

## The task prompt

> I have the tracks of my three arena rats in `rats.arrow`, and I scored approach and
> contact in them. Both can occur at the same time, and I scored contact only in the
> first session. I want one classifier for both behaviors, and a score for each of them
> on rats that the classifier has not seen. At the end, I want to label a new recording.
<!-- /agent-only -->

## Decide first

<!-- agent-only -->
Confirm with the user whatever the request leaves open. Start with the sessions in which
each behavior was scored.
<!-- /agent-only -->
If a session was not scored for a behavior and counts as background, the classifier is
trained on wrong labels, and the script does not raise an error. Settle this and the
other points before you write code. The lists in `training_a_classifier.md` and
`refining_predictions.md` apply too.

- **Targets.** Labels that exclude each other belong to one target. Put overlapping
  labels into different targets.
- **Scored sessions of each target.** If a target was scored in only some of the
  sessions, or in a part of the time, it stays unlabeled in the rest (step 1).
- **Order of the targets.** The columns of `y` and the matrices of the classifier belong
  to the targets by position. The folds can also change with the order. Use the same
  order in all scripts.
- **Number of samples.** Each category of each target has a size in the draw (step 2).
- **Classifier.** One model for all targets, or a separate one for each (step 3).
- **Settings for each target.** The smoothing window, the thresholds and the limits for
  gaps and durations. For dyads, also decide for each target whether an actor can show
  the behavior toward two recipients at once (step 4).
- **Scores.** Report the scores of each target. A mean over the targets does not show
  that one of them is predicted badly.

## A complete script

The code blocks of the seven steps run in order as one script. It uses two parts of the
earlier guides:

- `extractor`, from steps 1 to 3 of `extraction_pipeline.md`.
- The function `by_animal`, from step 1 of `training_a_classifier.md`, with its import
  of `grouping_scope`. It keeps all sessions of a rat on one side of a split. If each of
  your animals is in only one group, the same step shows how to keep whole groups
  together instead.

### 1. Dataset and test side (`MultiTargetDataset.split`)

The tables are in the files `approach.arrow` and `contact.arrow`. "Sessions scored for
only some targets" in `import_annotations.md` writes them. Its few example intervals are
not enough here, because both sides of the split need rats that show each behavior. Each
table has intervals of the behavior, and intervals of `none` where the behavior was
scored and did not occur. The configs need the categories of the tables, in the same
order. With `gaps="unlabeled"`, the time without an interval stays unlabeled. For
contact, this is the whole second session.

```python
from pathlib import Path

from vassi.containers import CategoryConfig
from vassi.containers.dataset import Dataset
from vassi.tabular_intervals import QuantizedIntervalTable

TARGETS = ["approach", "contact"]
dataset = Dataset.from_file(Path("rats.arrow"), element_type="dyad")
tables = {
    name: QuantizedIntervalTable.from_file(Path(f"{name}.arrow")) for name in TARGETS
}
configs = {name: CategoryConfig(["none", name], background="none") for name in TARGETS}
labeled = dataset.with_annotations(tables, category_config=configs, gaps="unlabeled")
```

`split` assigns each rat to one side for all targets. Both sides need every category of
every target. Here, `train` contains two rats and `test` the third one, each with both
sessions.

```python
train, test = labeled.split(0.67, group_by=by_animal(labeled), random_state=0)
```

### 2. Training samples for all targets (`sample_by_categories`)

A sample is one timestamp of one dyad, and it is the same sample in every target.
`sampling_fn` draws samples from a dataset. `k_fold_predict` in step 3 and `fit` in
steps 6 and 7 call it. `sample_by_categories` takes a size for each category of each
target. It draws the targets one after the other, computes the features of the drawn
samples once, and returns them with the labels of all targets. An integer is a number of
samples, and `1.0` stands for all samples of the category. The labels have one column
for each target, with NaN where the target is unlabeled. The last lines of the block
draw once, to check the function.

```python
SIZES = {
    "approach": {"approach": 1.0, "none": 300},
    "contact": {"contact": 1.0, "none": 300},
}


def sampling_fn(dataset, extractor, *, random_state=None):
    return dataset.sample_by_categories(SIZES, extractor, random_state=random_state)


X, y, _ = sampling_fn(train, extractor, random_state=0)
print(X.shape[1])  # 151 features
print(y.shape[1])  # 2 targets
```

A sample that is drawn for approach also has a label for contact, and counts toward the
sizes of contact. A category can also get more samples than its size.

For a behavior that counts for both animals, draw from
`dataset.with_selection(dataset.actors, include_recipients=True)` in place of `dataset`
(step 2 of `training_a_classifier.md`).

### 3. Classifier and cross-validation (`MultiTargetDataset.k_fold_predict`)

`SharedTreesClassifier` is one XGBoost model for all targets. Use it for targets that
have two categories each and depend on the same features. For other targets,
`OneClassifierPerTarget(classifier)` takes a classifier for one target, such as a random
forest, and fits a copy of it to each target. Both accept samples in which some targets
are unlabeled.

`k_fold_predict` works as for one target. In each fold, one model is trained for all
targets and predicts the held-out rats. `dataset` in `sampling_fn` contains the other
rats.

```python
from vassi.optimization import SharedTreesClassifier

classifier = SharedTreesClassifier(n_estimators=50, max_depth=3, n_jobs=1)
cv = train.k_fold_predict(
    2, classifier, extractor, sampling_fn, group_by=by_animal(train), random_state=0
)
```

- **Rare categories.** By default, every fold needs every category of every target. The
  more targets you have, the more often one of the categories is too rare. In this case,
  list the categories that every fold must have in the argument `categories`, for example
  `categories={"approach": ["none", "approach"]}`. A target that you leave out, here
  contact, is not checked. The training part of a fold still needs all categories. It
  usually has them if at least two animals show each of them. If only one rat shows a
  contact, leave this target out of the dataset.
- **Weights.** By default, the categories of a target get the same total weight, and
  unlabeled entries get the weight 0. A function passed as `balance_sample_weights` is
  called for one target at a time, with only the labeled samples of this target. Its
  weights should be about 1 on average. With much smaller ones, `SharedTreesClassifier`
  can give every sample the same probability. If the classifier in
  `OneClassifierPerTarget` has a setting for weights, see "Weights for the samples" in
  `training_a_classifier.md`.
- **Threads.** Keep `n_jobs` small. `predict` calls the model once per dyad, and each
  call takes longer with many threads.
- **Classifiers of scikit-learn.** `RandomForestClassifier` can also learn several
  targets by itself. It then needs a label for every target in every sample. Pass
  `balance_sample_weights=False` here and to `fit` in steps 6 and 7.
- **Labels from the sampling function.** It may fill in labels where the dataset is
  unlabeled, for example to count distant pairs as `none`. Fill in only labels that you
  are sure of.

### 4. Labels of each target (`map_targets`)

`refining_predictions.md` explains the smoothing, the thresholds and the cleaning.
`map_targets` applies them with separate settings. It calls a function with the name and
the predictions of each target and collects the results. `discretize` takes the
thresholds by target and assigns the most probable category in a target without an entry.

`clean` contains the limits for gaps and durations. An actor can touch two others at
once, and `priority=None` keeps these overlaps for contact.

```python
def clean(name, target):
    if name == "contact":
        return target.clean_predictions(max_gap=2, priority=None)
    return target.clean_predictions(min_duration=2, priority="mean_probability")
```

`refine` smooths, labels and cleans the predictions of every target. It is a function,
because steps 6 and 7 need the same settings for other predictions. The threshold on
`none` gives a contact wherever its smoothed probability is above 0.3.

```python
WINDOWS = {"approach": 5, "contact": 3}


def refine(predicted):
    smoothed = predicted.map_targets(
        lambda name, target: target.smooth(WINDOWS[name], "mean")
    )
    return smoothed.discretize({"contact": {"none": 1 - 0.3}}).map_targets(clean)


refined = refine(cv)
```

Overlaps are resolved within one target. An approach toward one rat does not remove a
contact with another.

### 5. Scores of each target (`f1_score_annotations`)

`f1_score_timestamps`, `f1_score_annotations` and `f1_score_predictions` return a dict
with an array for each target. An array has one score per category, in the order of the
config.

```python
scores = refined.f1_score_annotations()
f1 = {name: scores[name][1] for name in TARGETS}  # the behavior; [0] is "none"
macro_f1 = {name: scores[name].mean() for name in TARGETS}
```

Report all three levels, here and for the test side, unless one of them matters for a
stated reason ("The three F1 levels" in `refining_predictions.md`). Choose the settings
of step 4 on the train side, as "Choice of the settings on the train side" in
`refining_predictions.md` describes, or with a search (see "Search for better settings").
"Scores per fold" in `refining_predictions.md` selects the predictions of a single fold.

### 6. Final evaluation on the test side (`MultiTargetDataset.fit`)

`fit` trains one model for all targets on the whole train side, in the same way as in a
fold of step 3. Pass the classifier, the extractor and the sampling function of step 3,
and the same `balance_sample_weights` if you set it there. The call returns the fitted
model and the config of each target, and `predict` needs both. Evaluate the test side once,
after you have chosen all settings:

```python
model, model_configs = train.fit(classifier, extractor, sampling_fn, random_state=0)
predicted = test.predict(model, extractor, category_config=model_configs)
final = refine(predicted)
final_f1 = {name: scores[1] for name, scores in final.f1_score_annotations().items()}
```

### 7. Labels for a new recording (`with_annotations({}, ...)`)

Train the final model on all rats, with the arguments of step 6:

```python
final_model, final_configs = labeled.fit(
    classifier, extractor, sampling_fn, random_state=0
)
```

A new recording does not have annotations. With `{}` in place of the tables, the new
dataset gets the targets of the model and is unlabeled everywhere. `contacts` is a table
with the predicted intervals of `contact`, and those of `none` between them.

```python
new = Dataset.from_file(Path("new_rats.arrow"), element_type="dyad")
unscored = new.with_annotations({}, category_config=final_configs, gaps="unlabeled")
predicted = unscored.predict(final_model, extractor, category_config=final_configs)
new_labels = refine(predicted)
contacts = new_labels.target("contact").predictions
```

## Search for better settings (`run_optuna_hyperparameter_search`)

A search tries many combinations of settings, for example of the depth of the trees and
a smoothing window for each target. Run it on the train side, before steps 6 and 7.
"Several targets" in `searching_for_settings.md` has the settings and functions for this
example, and that guide explains the steps.

They are made for `SharedTreesClassifier`. For one model per target, write
`OneClassifierPerTarget` in its place, and `trees-forest-max_depth` in place of
`trees-max_depth` in `present`. Then replace `TreeParams` with the next class. Its field
`classifier` is the model for one target.

```python
from sklearn.ensemble import RandomForestClassifier

from vassi.optimization import ParameterSpace, Params


class TreeParams(Params):
    classifier: RandomForestClassifier

    @classmethod
    def define(cls, space: ParameterSpace) -> None:
        depth = int(space.subspace("forest").suggest_int("max_depth", 2, 12))
        space.assign("classifier", RandomForestClassifier(max_depth=depth, n_jobs=1))
```

## Mistakes to avoid

### Wrong results without an error

- **Another order of the targets for a new recording.** `predict` assigns the matrices of
  the classifier to the targets by position. If you write the configs again in another
  order, approach gets the probabilities of contact. Pass the configs that `fit` returned
  with the model.
- **Another order of the categories in a function that you wrote.** The codes in a
  sampling or weighting function have to follow the order of the config.
- **Splits and folds of a single target.** `labeled.target("contact").split(...)` and
  `k_fold_predict` of one target can divide the rats in another way than for the next
  target. Call the methods of the dataset with all targets.
- **Scores of a target without labels.** They are 0.0 by default, which looks like a poor
  model. In the example, this happens if you evaluate only the second session. Look at the
  `labeled` array of the evaluated dataset.

### Errors

- **`ValueError: category '...' of target "..." occurs only ...`.** Too few animals show
  the category for a split or for `k` folds. For folds, use fewer of them, or pass
  `categories` (step 3). For a split, two animals have to show it. Leave the target out if
  only one does.
- **`ValueError: fold ...: target "...": sampling_fn did not draw samples of ...`.** The
  training part of the fold does not have samples of the category. Only one animal shows
  it, for example. `fit` raises the same error without the number of a fold.
- **`ValueError: the classifier takes no weight per label ...`**, or
  **`... takes no unlabeled samples ...`.** Wrap the classifier in
  `OneClassifierPerTarget`.
- **`ValueError: target ... has 3 categories and SharedTreesClassifier takes two ...`.**
  Use `OneClassifierPerTarget` here too.
- **`TypeError: default_category_postprocessing takes predictions for one target ...`.**
  A search needs a postprocessing function that calls `map_targets`, as in "Several
  targets" in `searching_for_settings.md`.

## Related

- `import_annotations.md` builds the table of each target, also for sessions that were
  scored for only some of them.
- `training_a_classifier.md` explains the split by animal, the draw and the weights.
- `refining_predictions.md` explains the smoothing, the thresholds, the cleaning and the
  three F1 levels.
- `searching_for_settings.md` searches for better settings of the model and the
  postprocessing.
- `extraction_pipeline.md` shows what to check if the probabilities come from a model
  outside vassi.
