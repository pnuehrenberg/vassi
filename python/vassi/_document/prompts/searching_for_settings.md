# Searching for better settings

Search for better settings of your classifier, and compare them with the ones that you
use now. The settings can belong to the features, the training samples, the model or the
postprocessing.

A search runs many trials. Each trial takes one combination of settings, runs a
cross-validation with it, and gets a score. [Optuna](https://optuna.org), the library
behind the search, proposes new combinations from the scores of earlier trials. The
highest of many scores is partly chance. The guide therefore compares the best trials
with your present settings in new cross-validations, and decides by a rule that you
write down before the search. The final model is evaluated once, on the test side.

Check the annotations and choose the features first. A search cannot make up for
inconsistent annotations or for features that do not describe a behavior. It takes as
long as one cross-validation times the number of trials.

The example continues with the arena rats and the random forest of
`training_a_classifier.md`. The train side has two rats, enough to show the calls and
too few for a real search. "Several targets" shows what changes for behaviors that can
occur at the same time.

<!-- agent-only -->
## Pull the reference for this prompt

Run these commands in order where vassi is installed, or put `uv run` before each. Add
`--clipboard` if the user passes the output on to you.

```bash
# the search, in full
vassi document vassi.optimization.run_optuna_hyperparameter_search

# the class for the settings, in full
vassi document vassi.optimization.ParamsPipeline \
  vassi.optimization.ParameterSpace.subspace vassi.optimization.ParameterSpace.assign

# ranges, and the settings of a window, in full
vassi document vassi.optimization.ParameterSpace.suggest_int \
  vassi.optimization.ParamsFeatureAggregator vassi.optimization.with_aggregator \
  vassi.optimization.PARAM_DEFAULTS

# the postprocessing function, the scoring functions and the metrics, in full
vassi document vassi.optimization.PostprocessingFn \
  vassi.optimization.macro_f1_foreground_all_levels vassi.optimization.MetricsSpec

# reading the trials, in full
vassi document vassi.optimization.load_trials vassi.optimization.load_metrics

# the comparison of settings, in full
vassi document vassi.optimization.compare_settings \
  vassi.optimization.SettingsComparison

# only for several targets: the two classifiers, in full
vassi document vassi.optimization.SharedTreesClassifier \
  vassi.optimization.OneClassifierPerTarget
```

Pull the page of any other symbol in full before you use it. Read
`training_a_classifier.md` and `refining_predictions.md` too, and for several targets
`several_targets.md`.

## The task prompt

> I have a random forest for approach, following and attack of my arena rats. Search on
> my training rats for better settings of the forest, of a window for the features and of
> the number of background samples. Tell me whether they are better than the ones that I
> use now, at all three F1 levels. My test rat is for the final evaluation.
<!-- /agent-only -->

## Decide first

<!-- agent-only -->
Confirm with the user whatever the request leaves open. Start with the score and with the
rule for new settings. Ask how long the present cross-validation takes, and propose
numbers of trials, candidates and seeds that fit the available time.
<!-- /agent-only -->
Settle these points before the first trial. If you choose the score or the rule after you
have seen the results, you tend to choose the one that fits them.

- **Score.** The search looks for the highest value of the `scoring_function`, here the
  mean of the three F1 levels for all behaviors without the background. The score of a
  single level can prefer settings that are worse at the others ("The three F1 levels"
  in `refining_predictions.md`). A behavior with only a few intervals changes the mean
  by chance.
- **Searched and fixed settings.** Search the settings that you expect to matter. Each
  further one needs more trials. Fix the others at their present value. Separate settings
  for each behavior or target need many intervals of each. With few, they fit only the
  animals of the search.
- **Present settings.** They are the first trial and the reference. Every range has to
  contain the value that you use now.
- **Rule for new settings.** Write down which gain is worth a change of the present
  settings, and a limit for the loss at each F1 level. Step 5 has an example.
- **Animals in several groups.** Pass `group_by` (step 1 of `training_a_classifier.md`).
  Without it, an animal can be in the training part and in the test part of a fold.
- **Number of trials.** More trials find better settings, with a smaller gain for each
  further one. The part of chance in the best score grows with their number.
- **Number of candidates.** The candidates are the best trials of the search. Step 5
  compares them with the present settings on new seeds, which give other folds and
  training samples. The best trial of the search is often not the best one there.
- **Number of seeds.** Each combination of a setting and a seed takes as long as one
  trial. More seeds make the 95 % interval of a difference narrower. With many seeds, it
  is above 0 even for a gain that is too small to matter. Choose their number before the
  comparison. If you add seeds until a setting passes your rule, it can pass by chance.

## A complete script

The script continues those of two other guides. Copy these parts of them, with their
imports, and leave out the other steps:

- `dataset`, `kernel`, the landmarks, `build_arena_extractor` and `annotated`, from steps
  1, 2, 3 and 5 of `extraction_pipeline.md`.
- `by_animal`, `train` and `test`, from step 1 of `training_a_classifier.md`. The split
  needs a fixed `random_state`. Every run of the script has to get the same train side.

Then add the steps of this guide one after the other, and run the script after each. It
starts from the top every time, but it does not repeat finished trials and
cross-validations. The numbers of trials, candidates and seeds in the code are only for a
quick run.

### 1. Settings (`ParamsPipeline`)

`ForestParams` contains the arguments of the random forest. The first lines name each
setting and its type, and `define` gives it a range or a fixed value. `suggest_int`
searches an integer in a range, and `suggest_float` a decimal number. `assign` sets a
fixed value. With `n_jobs=-1`, the forest uses all CPUs. With few training samples, 1 is
faster.

```python
from vassi.optimization import ParameterSpace, Params


class ForestParams(Params):
    min_samples_leaf: int
    n_estimators: int
    n_jobs: int

    @classmethod
    def define(cls, space: ParameterSpace) -> None:
        space.suggest_int("min_samples_leaf", 1, 20)
        space.assign("n_estimators", 100)
        space.assign("n_jobs", -1)
```

`SearchParams` contains the settings of all steps. `space.subspace(name)` puts a name in
front of a setting, as in `forest-min_samples_leaf`. With `suggest_bool`, the search
tries the features with and without a window ("Statistics over a window" in
`extraction_pipeline.md`). `ParamsFeatureAggregator` contains the settings of the window.
`balance_sample_weights` is `False`, because the number of background samples sets the
balance here. To compare weights too, set it with `suggest_bool`.

```python
from vassi.optimization import ParamsFeatureAggregator, ParamsPipeline


class SearchParams(ParamsPipeline):
    background_samples: int

    @classmethod
    def define(cls, space: ParameterSpace) -> None:
        forest = ForestParams.init_from(space.subspace("forest"))
        space.assign("params_classifier", forest)
        space.suggest_int("background_samples", 30, 120)
        space.assign("balance_sample_weights", False)
        if space.suggest_bool("use_sliding_window_features"):
            window = ParamsFeatureAggregator.init_from(space.subspace("window"))
            space.assign("params_feature_aggregator", window)
```

`present` contains the value of every searched setting that you use now, here those of
`training_a_classifier.md`. Its forest has the default of scikit-learn, 1, for
`min_samples_leaf`. If you use a window now, `present` also needs
`window-aggregator_preset`, `window-window_size` and `window-num_slices_per_window`. If
one of these three is outside its range, change the range in `PARAM_DEFAULTS` of
`vassi.optimization`, for example with `PARAM_DEFAULTS.aggregator.window_size.min = 5`.

```python
present = {
    "forest-min_samples_leaf": 1,
    "background_samples": 60,
    "use_sliding_window_features": False,
}
```

### 2. Functions of a trial (`postprocessing_options`)

The search calls three functions with the settings of a trial, `params`. The first one
returns the extractor. `with_aggregator` adds the window to the kernel if the trial has
one.

```python
from vassi.optimization import with_aggregator


def build_extractor(params):
    return build_arena_extractor(with_aggregator(kernel, params))
```

The second one returns the sampling function from step 4 of `training_a_classifier.md`,
with the number of background samples of the trial. For a mutual behavior, draw from
`dataset.with_selection(dataset.actors, include_recipients=True)` in place of `dataset`
(step 2 of that guide).

```python
def build_sampling_fn(params):
    sizes = {"approach": 60, "following": 60, "attack": 60}
    sizes["background"] = params.background_samples

    def sampling_fn(dataset, extractor, *, random_state=None):
        drawn, _ = dataset.sampler(random_state=random_state).sample_by_categories(
            sizes, extractor, background="background"
        )
        return drawn

    return sampling_fn
```

The third one turns the probabilities into labels, with the steps of
`refining_predictions.md`. It assigns the background only where its probability is at
least `threshold`.

```python
def label(predicted, *, params, threshold):
    return (
        predicted.smooth(5, "mean")
        .discretize({"background": threshold})
        .clean_predictions(max_gap=2, min_duration=2, priority="mean_probability")
    )
```

Each trial labels its predictions once with every entry of `options` and keeps the best
score, without another fit. The best threshold depends on the settings of the model. With
a single one, the search would prefer models that fit this threshold. Include the one
that you use now.

```python
options = [{"threshold": 0.5}, {"threshold": 0.35}, {"threshold": 0.65}]
```

### 3. Search (`run_optuna_hyperparameter_search`)

`first_trials` runs the present settings first, as trial 0. For the first run, change
`num_trials` to 1. The search then runs only this trial. The trials are written to
`storage_path`. If the script stops early, for example at the time limit of a cluster,
run it again. `MetricsSpec` records the F1 scores of every level and behavior for step 4.

If a behavior is too rare for every fold, pass `categories` in steps 3 and 5 (step 4 of
`training_a_classifier.md`).

```python
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier

from vassi.optimization import (
    MetricsSpec,
    macro_f1_foreground_all_levels,
    run_optuna_hyperparameter_search,
)

Path("search").mkdir(exist_ok=True)
study = run_optuna_hyperparameter_search(
    SearchParams,
    train,
    build_extractor,
    RandomForestClassifier,
    num_trials=6,
    first_trials=[present],
    k=2,
    group_by=by_animal(train),
    sampling_function_factory=build_sampling_fn,
    postprocessing_function=label,
    postprocessing_options=options,
    scoring_function=macro_f1_foreground_all_levels,
    metrics_collector=MetricsSpec(per_category=True),
    storage_path="search/study.log",
    random_state=0,
)
```

Look at the score and the duration of trial 0:

```python
print(study.trials[0].value, study.trials[0].duration)
```

If the score is far from the one that you know for the same F1 levels without the
background, look for an error in the functions. The duration shows how many trials fit
into your time. Trials with a window take longer. To run several at a time, see "Several
worker processes". Then increase `num_trials`, which includes the finished trials, and
run the script again.

### 4. Scores of the trials (`load_trials`)

`load_trials` returns a table with one row for each trial. `value` is its score, and the
columns that start with `f1_foreground` contain the three F1 levels. An interrupted trial
does not have a score. The file `trials.csv` also has the settings of each trial.

```python
import polars as pl

from vassi.optimization import load_trials

trials = load_trials(study).sort("value", descending=True, nulls_last=True)
trials.write_csv("search/trials.csv")
pl.Config.set_tbl_rows(-1)  # print all rows
print(trials.select("trial", "value", "^f1_foreground.*$"))
```

- **Best score.** Do not report it. It is the highest of many scores, and too high.
- **Edge of a range.** If the best trials have values at the edge of a range, better
  ones may lie outside. Widen the range in step 1, increase `num_trials`, and run the
  script again. The search continues ("More trials or other ranges").
- **Effect of a single setting.** Compare many good trials with many bad ones. The best
  trial alone does not show it.
- **Single behaviors.** `load_metrics(study)` of `vassi.optimization` returns the F1
  scores of every behavior.

### 5. Best trials against the present settings (`compare_settings`)

`compare_settings` runs a new cross-validation for each setting and seed. A seed decides
the folds, the training samples and the random numbers of the models. For one seed, all
settings have the same folds. `from_best_trials` returns the settings of the best trials,
here of two, under names such as `trial 4`. If trial 0 is one of them, its difference
is 0.

Pass the same `k`, `group_by`, functions, options and score as in step 3. The search has
chosen the trials by scores that were computed in this way. With another `k`, for
example, the models are trained on another number of animals, and other settings can be
the best ones.

Each fold gets the postprocessing option that is best on the other folds, also with the
present settings. The scores are then not too high because of this choice.

```python
from vassi.optimization import compare_settings

settings = {  # the first one is the reference
    "present": SearchParams.init_from(present),
    **SearchParams.from_best_trials(study, 2),
}
comparison = compare_settings(
    settings,
    train,
    build_extractor,
    RandomForestClassifier,
    seeds=range(100, 104),
    k=2,
    group_by=by_animal(train),
    sampling_function_factory=build_sampling_fn,
    postprocessing_function=label,
    postprocessing_options=options,
    scoring_function=macro_f1_foreground_all_levels,
    storage_path="comparison",
)
means = pl.col("target").is_in(["score", "macro_foreground"])
print(comparison.summary.filter(means))
```

The rows with the target `score` have the value of the `scoring_function`. `difference`
is the mean difference from the present settings, and `low` and `high` are the limits of
its 95 % interval. Without the filter, `comparison.summary` also has the scores of each
behavior. A higher mean can hide a loss for one of them.

These rows come from simulated data, with ten seeds. In the search before, trial 29 had
the highest score, 0.567, and trial 21 had 0.563.

| setting | level | target | value | difference | low | high |
|---|---|---|---|---|---|---|
| trial 21 | null | score | 0.551 | 0.024 | 0.012 | 0.037 |
| | timestamp | macro_foreground | 0.436 | 0.016 | 0.006 | 0.026 |
| | annotation | macro_foreground | 0.503 | 0.003 | -0.017 | 0.023 |
| | prediction | macro_foreground | 0.713 | 0.054 | 0.022 | 0.086 |
| trial 29 | null | score | 0.546 | 0.019 | 0.007 | 0.031 |
| | timestamp | macro_foreground | 0.426 | 0.006 | -0.008 | 0.020 |
| | annotation | macro_foreground | 0.490 | -0.010 | -0.030 | 0.010 |
| | prediction | macro_foreground | 0.720 | 0.061 | 0.026 | 0.096 |

A possible rule: Take new settings if the score has a `low` above 0 and a `difference`
of at least the gain that you want. The `difference` of every level also has to be above
minus your limit. If several pass, take the one with the highest score. If none does,
keep the present ones. The 95 % interval is for one setting. The more candidates you
compare, the more likely one of them has a `low` above 0 by chance.

With a gain of 0.01, both trials pass the first part here. Trial 29 has a `difference`
of -0.010 for the annotated intervals. With a limit of 0.005, only trial 21 passes.
Report every loss, also one within the limit.

The seeds are new, but the animals are those of the search, and the candidates were
chosen for their scores on them. Expect a smaller gain on new animals. The 95 % interval
accounts only for the random variation of the folds, the samples and the models.

### 6. Final model and test side (`AnnotatedDataset.fit`)

Replace `present` with the name that your rule selected, for example `trial 4`. `fit`
trains a model with these settings on the whole train side, in the same way as in a fold.
`comparison.options` contains the postprocessing option of each setting.

```python
chosen = "present"
params, option = settings[chosen], comparison.options[chosen]
extractor = build_extractor(params)
model, cfg = train.fit(
    RandomForestClassifier(**params.params_classifier.to_dict()),
    extractor,
    build_sampling_fn(params),
    balance_sample_weights=params.balance_sample_weights,
    random_state=0,
)
```

Add the last block after all choices, because the test side is used only once. Its
animals did not take part in any choice. Report the three F1 levels too ("Final evaluation on
the test side" in `refining_predictions.md`).

```python
predicted = test.predict(model, extractor, category_config=cfg)
final = label(predicted, params=params, **option)
print(macro_f1_foreground_all_levels(final))
```

To label new recordings, train the model on all animals. Call `annotated.fit` with the
same arguments ("New recordings" in `training_a_classifier.md`).

## More trials or other ranges (`storage_path`)

A search continues with the trials in its `storage_path`. You can increase `num_trials`
and change the range of a setting. The earlier trials still guide the search. If you
narrow a range and the best trials are outside of it, most new trials can get values at
its edge. Start a new search in this case, with another folder in place of `search`.

Start a new one after any other change too. The scores of the old and the new trials are
then not comparable. The search raises an error if a fixed value, `k`, `group_by`, the
`scoring_function` or the options have changed, or if you add or remove a setting. It
does not notice other data, another classifier or changed code in your functions. Use a
new folder for the comparison too.

The comparison also computes only what is missing. If a longer search has other best
trials, it runs the cross-validations of these. Then apply your rule again. With each
further comparison, it is more likely that a setting passes the rule by chance. Do not
continue the search after you have used the test side. The script would evaluate it again
with other settings.

## Several targets (`SharedTreesClassifier`)

The steps are the same for several targets. Write another script, in another folder that
also has the data files. Copy these parts, with their imports:

- `kernel`, the landmarks and `build_arena_extractor`, from steps 2 and 3 of
  `extraction_pipeline.md`.
- `by_animal`, from step 1 of `training_a_classifier.md`.
- Step 1, `SIZES` and `sampling_fn` of step 2, and `clean` of step 4, from
  `several_targets.md`.

Put the next three blocks in place of steps 1 and 2 above, and keep `build_extractor`. In
steps 3, 5 and 6, write `SharedTreesClassifier` in place of `RandomForestClassifier`, and
import it from `vassi.optimization`.

`TreeParams` contains the arguments of the classifier:

```python
from vassi.optimization import ParameterSpace, Params


class TreeParams(Params):
    max_depth: int
    n_estimators: int
    n_jobs: int

    @classmethod
    def define(cls, space: ParameterSpace) -> None:
        space.suggest_int("max_depth", 2, 6)
        space.assign("n_estimators", 50)
        space.assign("n_jobs", 1)
```

The search also varies a smoothing window for each target. `space.subspace(name)` gives
the windows different names, such as `contact-window`.

```python
from vassi.optimization import ParamsPipeline


class SearchParams(ParamsPipeline):
    windows: dict[str, int]

    @classmethod
    def define(cls, space: ParameterSpace) -> None:
        trees = TreeParams.init_from(space.subspace("trees"))
        space.assign("params_classifier", trees)
        space.assign("balance_sample_weights", True)
        space.assign("use_sliding_window_features", False)
        windows = {
            name: int(space.subspace(name).suggest_int("window", 3, 15, step=2))
            for name in TARGETS
        }
        space.assign("windows", windows)


present = {"trees-max_depth": 3, "approach-window": 5, "contact-window": 3}
```

`as_factory` passes the same `sampling_fn` to every trial. `label` smooths each target
with the window of the trial, and assigns a contact wherever its smoothed probability is
above `contact`.

```python
from vassi.optimization import as_factory

build_sampling_fn = as_factory(sampling_fn)


def label(predicted, *, params, contact):
    smoothed = predicted.map_targets(
        lambda name, target: target.smooth(params.windows[name], "mean")
    )
    return smoothed.discretize({"contact": {"none": 1 - contact}}).map_targets(clean)


options = [{"contact": 0.3}, {"contact": 0.5}]
```

- **Score.** The scoring functions of `vassi.optimization` return the mean over the
  targets, each with the same weight. For another rule, write a function that takes the
  predictions of all targets and returns a number.
- **Scores of each target.** They are in the rows `approach/approach` and
  `contact/contact` of `load_metrics(study)` and of `comparison.summary`.
- **One model per target.** "Search for better settings" in `several_targets.md` lists
  the changes for `OneClassifierPerTarget`.

## Other options

The script above works without them.

### Choice of the postprocessing alone (`choose_postprocessing`)

If only the thresholds or the cleaning change, `choose_postprocessing` compares many
options without new models ("Choice of the settings on the train side" in
`refining_predictions.md`). It accepts the function `label` of step 2, with the settings
of the model as `params`.

### Same folds in all trials (`same_folds`)

By default, each trial divides the animals into new folds, and a long search does not
fit the settings to one division. With `same_folds=True`, the scores of two trials do not
differ because of their folds. Do not use the `random_state` of such a search as one of
the `seeds` in step 5. The settings were chosen for their scores on these folds.

### Several worker processes (`n_jobs`)

Look at the load of the computer during a trial. If many CPUs are idle, several worker
processes make the search faster. Each of them runs other trials, and its forest uses
its share of the CPUs. The script needs these changes:

- **Number of workers.** Pass `n_jobs=2`, for example, in steps 3 and 5.
- **Main block.** Each worker imports the script, but must not run steps 3 to 6. Write
  the line `if __name__ == "__main__":` above step 3, and indent these steps below it.
- **Function for the data.** Each worker has a copy of the dataset in its memory. Add
  the next function after step 2, above the main block. In steps 3 and 5, pass it as the
  second argument in place of `train`.

```python
def load_train():
    return train
```

Optuna proposes settings from the finished trials. With many workers and few trials, most
of the search is random.

### Several computers (`mpiexec`)

On a cluster with MPI and the package `mpi4py`, `mpiexec -n 4 python search.py` starts
four copies of the script `search.py`, for example one on each computer. They share the
trials and cross-validations. With `n_jobs`, each copy starts this number of workers. All
computers have to share the folder of the script. Write files, such as `trials.csv` in
step 4, only where `Environment().is_root` of `vassi.optimization` is true. Set `TMPDIR`
in the job script to a folder with enough space. If this folder is full, the processes
can end without a helpful message.

## Mistakes to avoid

### Wrong results without an error

- **A searched setting that no function reads.** Its values do not have an effect. This
  happens with a window if `build_extractor` does not call `with_aggregator`.

### Errors

- **`ValueError: trial ... no longer gives the settings that it ran with ...`.** A fixed
  value has changed since this trial, or a searched setting is now fixed ("More trials or
  other ranges").
- **`BrokenProcessPool`, and further up
  `RuntimeError: An attempt has been made to start a new process ...`.** The script
  starts worker processes without the main block ("Several worker processes").

## Related

- `training_a_classifier.md` explains the split, the draw and the cross-validation.
- `refining_predictions.md` explains the postprocessing and the three F1 levels.
