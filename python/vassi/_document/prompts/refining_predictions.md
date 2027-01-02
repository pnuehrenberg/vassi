# Refining and evaluating predictions

Turn the probabilities of a classifier into labels without flicker, and compare them
against your annotations. The guide smooths the probabilities, assigns a category to
each timestamp, fills short gaps, resolves overlapping predictions of dyads, removes
short intervals, and computes the F1 scores on three levels.

The guide continues with the three arena rats of `training_a_classifier.md`. You need the
out-of-fold predictions `cv` from its cross-validation. They cover the actors of the
train side, and each actor was predicted by a model that was trained without it.

The length of the smoothing window, the thresholds, the limits for gaps and durations,
and the priority for overlaps are settings of the postprocessing. Choose them on the
out-of-fold predictions, and do not use the test side for this choice. At the end, the
guide evaluates the test side once with the fitted model and the chosen settings.
`searching_for_settings.md` searches for settings of the model and the postprocessing
together.

For behaviors that can occur at the same time, `several_targets.md` applies the steps of
this guide to each of them.

<!-- agent-only -->
## Pull the reference for this prompt

Run these commands in order where vassi is installed, or put `uv run` before each. Add
`--clipboard` if the user passes the output on to you.

```bash
# list the dataset and scoring modules
vassi document vassi.containers.dataset vassi.containers.scoring --index

# attaching, smoothing and discretizing probabilities, in full
vassi document vassi.containers.dataset.Dataset.with_predictions \
  vassi.containers.dataset.Dataset.predict \
  vassi.containers.dataset.PredictedDataset.smooth \
  vassi.containers.dataset.PredictedDataset.smooth_with \
  vassi.containers.dataset.PredictedDataset.discretize

# cleaning the labels, in full
vassi document vassi.containers.dataset.PredictedDataset.clean_predictions \
  vassi.containers.dataset.PredictedDataset.resolve_overlapping_predictions

# the F1 scores of a dataset, in full
vassi document \
  vassi.containers.dataset.AnnotatedPredictedDataset.f1_score_timestamps \
  vassi.containers.dataset.AnnotatedPredictedDataset.f1_score_annotations \
  vassi.containers.dataset.AnnotatedPredictedDataset.f1_score_predictions

# the choice of the settings, in full
vassi document vassi.optimization.choose_postprocessing \
  vassi.optimization.PostprocessingChoice

# folds and the selection of actors, in full
vassi document vassi.containers.dataset.AnnotatedDataset.k_fold \
  vassi.containers.dataset.Dataset.with_selection
```

The `--index` listing shows which other symbols exist. Pull the page of a symbol in
full, as the later commands do, before you use it. Pull
`vassi.containers.scoring.f1_score` only if you score arrays of codes without a dataset.

`training_a_classifier.md` explains how `cv` and `model` are made.

## The task prompt

> I trained a behavior classifier on my arena rats and have the out-of-fold predictions
> of my cross-validation over the training actors. The probabilities are noisy. Approach
> starts and stops for a few timestamps at a time, and one actor is predicted to do two
> things at once. Smooth the probabilities, apply thresholds, resolve the overlaps, and
> evaluate the result. Do not choose any setting on my test set. I want to use it only
> once, in the final evaluation.
<!-- /agent-only -->

## Decide first

<!-- agent-only -->
Confirm with the user whatever the request leaves open. Start with the data on which the
settings are chosen.
<!-- /agent-only -->
If you choose the window or the thresholds by the score of the test side, that score is
too high and no longer shows how well the predictions fit new animals. The same happens
if you choose the parameters of the model in this way. Before you write code, settle
which data you use to choose the settings.

- **Data for choosing the settings.** The out-of-fold predictions of the train side (see
  "Choice of the settings on the train side").
- **F1 level.** The scores of timestamps, annotated intervals and predicted intervals
  answer different questions (see "The three F1 levels"). Report all three unless one
  matters for a stated reason.
<!-- agent-only -->
  If the user names one for such a reason, use that one. Otherwise let them weigh the
  three.
<!-- /agent-only -->
- **Smoothing window and mode.** The length of the window in timestamps, a positive odd
  number, and the value that is computed from it (`mean`, `median`, `min`, `max` or a
  quantile). Noisier probabilities need a longer window. Compare several lengths.
- **Thresholds.** Without thresholds, each timestamp gets its most probable category. A
  threshold on a behavior usually gives fewer false predictions of it and misses more of
  it. A threshold on the background has the opposite effect on the behaviors. Decide
  whether a missed or a false behavior is worse for your question.
- **Limits for gaps and durations.** The longest gap to fill within a behavior
  (`max_gap`) and the shortest interval to keep (`min_duration`), both in timestamps.
  Behaviors of different length need different limits, which you can set by category.
- **Priority for overlaps (dyads only).** If an actor has predictions toward two
  recipients at the same time, the priority decides which one is kept. It can be the
  interval with the higher mean probability, with the higher maximum, or the longer one.

## A complete script

The script smooths the out-of-fold probabilities, assigns the labels, cleans them, and
computes the scores, always in this order. `smooth` changes the probabilities and
removes labels that were assigned before, and cleaning and the evaluation need these labels.
Every method returns a new dataset.

The code blocks run in order as one script. It continues the script of
`training_a_classifier.md`. Steps 1 to 5 use its `cv` (step 4). The choice of the
settings and the final evaluation also use its `train`, `test` and `by_animal` (step 1), its
`model` and `cfg` (step 5), and the `extractor`.

### 1. Out-of-fold predictions (`cv`)

`cv` is an `AnnotatedPredictedDataset`. It contains the annotations of the train actors
and, in `y_proba`, the probability of each category at each timestamp. The array has the
shape `(num_samples, n_categories)` and the type float64. The predicted labels in
`y_pred` are `None` until step 3 assigns them.

```python
print(cv.y_proba.shape)  # (960, 4), for the 8 dyads of the train side
print(cv.y_pred)  # None
```

If you have probabilities from another model, attach them with
`cv = train.with_predictions(probabilities, category_config=config)` (see "Probabilities
from another model" in `extraction_pipeline.md`). Each animal needs predictions from a
model that was not trained on it. Take the folds from
`train.k_fold(2, group_by=by_animal(train), random_state=0)`, and train the model once
for each. "Choice of the settings on the train side" makes the same folds again. The rows
of `probabilities` have to be in the order of `train`. `element_ranges()` returns the
rows of each dyad, for `train` and for the test part of a fold.

### 2. Smoothed probabilities (`smooth`)

`smooth(window_size, mode)` replaces each probability by the mean, or another value, of
a window of `window_size` timestamps around it. Each category of each dyad is smoothed
separately. With the mean or the median, the probabilities of a short flicker get closer
to those around it before labels are assigned. The window is centered on the timestamp
and has to be a positive odd number. An even one raises `ValueError`, and a window of 1
does not change the probabilities. `mode` is `mean`, `median`, `min`, `max`, or a pair
`("quantile", q)` with `q` from 0 to 1. The result is a new dataset, still without
labels.

```python
smoothed = cv.smooth(5, "mean")
```

### 3. Labels from the probabilities (`discretize`)

`discretize()` assigns the most probable category to each timestamp and writes the codes
to `y_pred`. If two categories have the same probability, it assigns the one that comes
first in `prediction_category_config`.

You can pass a threshold for a category. The category is then assigned only where its
probability is at least as high as the threshold. The other timestamps get the most
probable of the remaining categories, or the background if none remains. The next line
assigns approach only where its smoothed probability is at least 0.4 and the highest:

```python
discretized = smoothed.discretize({"approach": 0.4})
```

A threshold on a behavior only removes predictions of that behavior. To predict the
behaviors more often, set a threshold on the background. The probabilities of all
categories sum to 1. With a background threshold of `1 - t`, for `t` below 0.5, a
timestamp gets the most probable behavior wherever the behaviors together have a
probability above `t`. Smoothing with `mean` keeps the sum of 1, and with two categories
`median` does too. In all other cases, the sum can differ from 1, and the rule does not
apply. The next line predicts a behavior wherever the smoothed probabilities of the
three behaviors sum to more than 0.3:

```python
sensitive = smoothed.discretize({"background": 1 - 0.3})
```

### 4. Cleaned labels (`clean_predictions`)

`clean_predictions(max_gap=, min_duration=, priority=)` changes the labels of predicted
intervals. An interval is an uninterrupted stretch of timestamps with the same category
in one dyad. The three steps always run in this order:

1. **Fill.** Background between two intervals of the same behavior gets this behavior if
   it is at most `max_gap` timestamps long.
2. **Resolve.** An actor can have predictions toward several recipients at the same
   time. With a `priority`, one of them is kept at each timestamp, and the others become
   background. This compares only dyads with the same actor. Approaches of `rat_a`
   toward `rat_b` and toward `rat_c` are resolved against each other. An approach of
   `rat_b` toward `rat_a` can still overlap with them.
3. **Remove.** An interval of a behavior that is shorter than `min_duration` timestamps
   becomes background.

`max_gap` and `min_duration` take one number for all behaviors, or a dict with a number
for each behavior, such as `{"approach": 2, "attack": 5}`. `priority` is
`mean_probability`, `max_probability` or `duration`. For dyads, `max_gap` without a
`priority` raises `ValueError`, because a filled gap can overlap with an interval toward
another recipient. Pass `priority=None` to keep the overlaps. In a dataset of
individuals, predictions do not overlap. Leave `priority` out there.

The next call fills gaps of one or two timestamps within a behavior. The predictions of
an actor then do not overlap, and every interval of a behavior is at least two
timestamps long.

```python
cleaned = discretized.clean_predictions(
    max_gap=2, min_duration=2, priority="mean_probability"
)
```

`cleaned.predictions` is a table with one row for each predicted interval, also for the
background. It contains the first and the last timestamp (`start` and `stop`), the
group, the actor, the recipient, the category, and its mean and maximum probability.

### 5. Scores on three levels (`f1_score_*`)

Each of the three methods returns an array with the F1 score of every category, in the
order of `prediction_category_config`. `.mean()` is the macro-F1, in which every
category has the same weight, also the background. A model can have a high score on one
level and a low one on another. Report all three unless one matters for a stated reason
(see "The three F1 levels").

```python
timestamps = cleaned.f1_score_timestamps()
annotations = cleaned.f1_score_annotations()
predictions = cleaned.f1_score_predictions()
print(cleaned.prediction_category_config.categories)
# ['background', 'approach', 'following', 'attack']

macro = {
    "timestamps": timestamps.mean(),
    "annotations": annotations.mean(),
    "predictions": predictions.mean(),
}
```

## The three F1 levels

The F1 score of a category is `2*tp / (2*tp + fp + fn)`, with the numbers of correct
(`tp`), false (`fp`) and missed (`fn`) predictions. A category that is neither annotated
nor predicted gets the value of `zero_division`, by default 0.0. The three methods use
this formula with different counts.

- **Timestamps (`f1_score_timestamps`).** The predicted label is compared with the
  annotated one at every labeled timestamp. A long interval has more weight than a short
  one, because it contains more timestamps. The macro-F1 gives the same weight to each
  category, but not to each interval. The score summarizes how well the predicted labels
  match the annotated ones over the whole time. It is higher if the boundaries and
  durations of the intervals are predicted well.
- **Annotated intervals (`f1_score_annotations`).** Each annotated interval is counted
  once and assigned the category that was predicted at the largest number of its
  timestamps. The score shows whether the annotated intervals were detected. It does not
  depend on their length, or on whether the prediction within an interval is in one
  piece or in several. A false prediction is counted only if it covers the largest part
  of an annotated interval, for example of background. A false prediction within a
  longer background interval is not counted.
- **Predicted intervals (`f1_score_predictions`).** Each predicted interval is counted
  once and assigned the category that was annotated at the largest number of its
  timestamps. The score shows whether you can trust a predicted interval. A false
  prediction in the background is counted, even if it is short. A missed interval is
  counted only if it covers the largest part of a predicted interval, for example of
  background. A missed interval within a longer predicted background interval is not
  counted. Unlabeled timestamps do not count for the assignment, and a predicted
  interval that contains only such timestamps is left out.

The score of the annotated intervals is similar to recall, because it goes through
everything that was annotated. The score of the predicted intervals is similar to
precision, because it goes through everything that was predicted. Neither is the same as
recall or precision. On every level, the F1 score of a category contains both false and
missed predictions.

All three methods use labeled time only. By default, `with_annotations` labels every
timestamp without an annotation as background, and a prediction there is compared with
this label. With `gaps="unlabeled"`, this time stays unlabeled, and a false prediction
there is not counted. If a target does not have labels in the evaluated data, all its
categories get the value of `zero_division`. Check the `labeled` array first.

`ignore=[...]` leaves out time that has a certain label, such as an annotated category
`unclear`. Unlabeled time is always left out, and `ignore=["unlabeled"]` raises
`ValueError`.

The use of the predictions decides which level matters. If you search for all intervals
of a behavior and check them afterwards, the score of the annotated intervals matters
most. If you use the predictions without a check, that of the predicted intervals does.
<!-- agent-only -->
Let the user decide.
<!-- /agent-only -->

## Choice of the settings on the train side (`choose_postprocessing`)

`choose_postprocessing` compares combinations of settings on `cv` and does not fit a
model. It calls a function that makes the labels with one combination, here `label`. The
settings are keyword arguments of this function. The function also needs the argument
`params`, which contains the settings of the model in a search.

```python
def label(predicted, *, params=None, window, threshold, min_duration=2):
    return (
        predicted.smooth(window, "mean")
        .discretize({"approach": threshold})
        .clean_predictions(
            max_gap=2, min_duration=min_duration, priority="mean_probability"
        )
    )
```

The highest of several scores is partly chance, more so with few animals and many
combinations. `choose_postprocessing` therefore also evaluates the choice on animals that
did not take part in it. It divides the train animals into the folds of the
cross-validation. The animals of a fold get the combination with the best score on the
other folds. The function makes the folds again from the `random_state`, `k`, `group_by`
and `categories` of `k_fold_predict` or `k_fold`. Pass the same values.

The first argument contains each `random_state` of `k_fold_predict` with its result. The
first of the `postprocessing_options` is the reference for the comparison, for example
the settings that you use now. Here, it has the settings of steps 2 to 4.
`macro_f1_all_levels` is the mean of the three F1 levels.

```python
import polars as pl

from vassi.optimization import choose_postprocessing, macro_f1_all_levels

choice = choose_postprocessing(
    {0: cv},
    label,
    postprocessing_options=[
        {"window": 5, "threshold": 0.4},
        {"window": 5, "threshold": 0.5},
        {"window": 3, "threshold": 0.4, "min_duration": 1},
        {"window": 3, "threshold": 0.5, "min_duration": 1},
    ],
    k=2,
    scoring_function=macro_f1_all_levels,
    group_by=by_animal(train),
)
print(choice.option)
pl.Config.set_tbl_rows(-1)  # print all rows
print(choice.summary)
```

`choice.option` is the best combination on all train animals, for the final evaluation.
`choice.summary` has the scores of the choice on animals that did not take part in it.

`difference` in the summary is the gain over the first combination, for the
`scoring_function`, for each level and for each category. If it is not above 0, keep the
first one. A gain in the mean can hide a loss at one level.

`cv` shows one division into folds and one draw of the training samples. To see how much
the gain changes with them, repeat the cross-validation with other seeds, and pass all
results, as in `{0: cv, 1: cv_1, 2: cv_2}`. The summary then also has the 95 % interval of
the gain, from `low` to `high`.

## Final evaluation on the test side

Do this once, after all settings are chosen. `model` was trained on the whole train side
in step 5 of `training_a_classifier.md`, and `cfg` is the config of its training
samples. `predict` adds the probabilities, and `label` applies the chosen settings. If
the probabilities come from a model outside vassi, use `test.with_predictions(...)` in
place of `test.predict(...)`. Report the other two F1 levels too.

```python
final = label(test.predict(model, extractor, category_config=cfg), **choice.option)
final_macro_f1 = final.f1_score_timestamps().mean()
```

If you change a value because of this score, you have used the test side for tuning. Its
next score no longer shows how the model does on new animals.

To label new recordings, train the final model on all animals ("New recordings" in
`training_a_classifier.md`).

## Other options

The script above works without them.

### Scores per fold (`with_selection`)

`k_fold` returns the folds of a `k_fold_predict` call if `k`, `group_by`, `categories`
and `random_state` are the same. Pass the `actors` of a test part to `with_selection` of
the refined predictions, and evaluate the result. The `random_state` has to be an integer.
With `None`, or with one `Generator` passed twice, the folds differ and the scores are
wrong without an error.

### Smoothing with a function (`smooth_with`)

If the modes of `smooth` do not fit your data, pass a function of your own to
`smooth_with`. It is called once for each category of each dyad. It receives the
probabilities as a float64 array and returns an array of the same length. A window in
your function therefore does not extend into another dyad. The example passes one
function for all categories. You can also pass a dict from the name of a category to its
function. Categories that are not in the dict keep their probabilities. Like `smooth`,
the method removes the labels. Call it before `discretize`.

```python
def half(probabilities):
    return probabilities * 0.5


custom_smoothed = cv.smooth_with(half)
```

### Overlaps without the other cleaning steps (`resolve_overlapping_predictions`)

`resolve_overlapping_predictions` does only the second step of `clean_predictions`, with
more options. It can resolve whole bouts, which are sequences of intervals with short
gaps (`max_bout_gap`), remove an interval completely if it loses a part
(`drop_partial`), and use a function of your own as the priority. Its reference page
explains them. The function receives a table of the intervals, in which
`column("category")` contains codes. They are positions in the `categories` of
`dtype_for("category")`, a `CategoricalDType`.

### Labels without thresholds (`discretize`)

If no category needs a threshold, call `discretize` without an argument:

```python
argmax = smoothed.discretize()
```

## Mistakes to avoid

### Wrong results without an error

- **Settings that were chosen on the test side.** The score of the test side is too
  high. Choose the settings on the train side (see "Choice of the settings on the train
  side").
- **The score of the best combination as a result.** `choice.option_scores` contains the
  scores of all combinations, and the highest one is too high. Report `choice.summary`.
- **A background threshold after smoothing with `median`, `min`, `max` or a quantile.**
  The probabilities may not sum to 1, and the behaviors are then predicted at other
  timestamps than the threshold suggests (step 3).

### Errors

- **`ValueError: predicted category labels are unset; call discretize() first`.** The
  scores, the `predictions` table, `clean_predictions` and
  `resolve_overlapping_predictions` need the labels. `smooth` and `smooth_with` remove
  them. Call `discretize` again after these methods.

## Related

- `training_a_classifier.md` splits the animals, trains the model, and returns the
  out-of-fold predictions `cv`.
- `reviewing_observations.md` shows the predictions in the video, and corrects intervals.
- `several_targets.md` smooths, cleans and evaluates the predictions of several behaviors
  that can occur at the same time.
- `searching_for_settings.md` searches for settings of the model, the training samples
  and the postprocessing.
