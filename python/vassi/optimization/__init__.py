"""Search the settings of a behavior classification with cross-validation.

A classification has many settings that you cannot know in advance, for
example the size of the time window for the features, the number of training
:term:`samples <Sample>` for each behavior, the parameters of the classifier,
and the smoothing of its predictions. A sample is one timestamp of one animal or
of one pair of animals. This package tries many combinations and compares their
scores. One combination is a trial, and all trials of a search are a study. Each
trial is evaluated by cross-validation. The :term:`actors <Actor>`, the
individuals whose behavior is labeled, are divided into ``k`` parts. Each part
is predicted by a model that was trained on the others. The library
`Optuna <https://optuna.org>`__ chooses the settings of each trial, the first
ones at random and the later ones from the scores of the earlier trials. You can
also pass settings that are tried first.

A search needs an annotated dataset, or a function that loads it. You also write the
parts that depend on your data:

- a subclass of :class:`~vassi.optimization.ParamsPipeline`, which defines the
  settings and their bounds.
- a function that builds the :term:`extractor <Extractor>` for a trial, the
  object that computes the features of a dataset
  (:class:`~vassi.optimization.ExtractorFactory`).
- a :term:`sampling function <Sampling function>`, which draws the training
  samples of a model. If it depends on the settings, write a function that builds
  it for a trial (:class:`~vassi.optimization.SamplingFnFactory`). Otherwise,
  pass it to :func:`~vassi.optimization.as_factory`.

:func:`~vassi.optimization.run_optuna_hyperparameter_search` takes these parts,
the class of a classifier, a scoring function, and the number of trials and
folds. It runs the trials and returns the study. The trials can run in several
processes of one computer. With MPI, which starts the same script several times,
they can also run on several computers.
An :class:`~vassi.optimization.Environment` in the script contains the number of
the copy, its rank. :class:`~vassi.optimization.KFoldExperiment` runs a single
trial and returns a :class:`~vassi.optimization.RunResult`.

Your subclass can use these classes for settings that occur in many projects:

- :class:`~vassi.optimization.ParamsFeatureAggregator`: the sliding window for
  the features.
- :class:`~vassi.optimization.ParamsCategorySampling`: the fraction of the
  samples of a category that is drawn.
- :class:`~vassi.optimization.ParamsWeighting`: the strength of the weights that
  balance frequent and rare categories in the training.
- :class:`~vassi.optimization.ParamsCategoryOutput`: the postprocessing of the
  probabilities of a category, with
  :class:`~vassi.optimization.ParamsQuantileRangeFilter`,
  :class:`~vassi.optimization.ParamsSmoothing` and a threshold.

These classes only contain settings. To apply the window, call
:func:`~vassi.optimization.with_aggregator` in your function for the extractor.
To apply the postprocessing, pass
:func:`~vassi.optimization.default_category_postprocessing` to the search as
``postprocessing_function``. If your postprocessing has few variants, pass them as
``postprocessing_options``. Each trial then compares all of them without training
its models again.

The search maximizes the value of a scoring function. The package contains eight
of them, which return a macro F1, the mean of the F1 scores of the categories.
F1 can be computed for timestamps, for annotated intervals and for predicted
intervals. :data:`~vassi.optimization.macro_f1_all_levels` is the mean of these
three levels. The other functions use only one level, only the foreground
categories, or both.
:func:`~vassi.optimization.make_scorer` builds such a function under a name of
your choice. If you pass a :class:`~vassi.optimization.MetricsSpec` as
``metrics_collector``, the search also records metrics of each trial. These are
F1 scores for each level and, if you ask for them, for each stage of the
postprocessing, fold and category. They do not influence the choice of the
settings. To record other scores, write a
:class:`~vassi.optimization.MetricsCollector`.

After a search, :func:`~vassi.optimization.load_trials` returns a table of all trials
with their scores and parameters, and :func:`~vassi.optimization.load_metrics` one
with a row for each recorded score. :func:`~vassi.optimization.summarize_study`
writes the table of the trials and a summary of the best one to two files. Pass a
``storage_path`` to write the trials to a journal, the file in which Optuna stores a
study. Call the search again with this path to continue it.
:func:`~vassi.optimization.load_study` opens the study again. By default, the search
also copies the source code of the search space next to the journal
(:func:`~vassi.optimization.snapshot_search_space`). The copy contains the code of
the latest run only.

The value of the best trial is the highest of many and therefore too high. To find
out whether its settings are better than the ones that you use now, pass both, and
some other good trials, to :func:`~vassi.optimization.compare_settings`. It runs new
cross-validations with several seeds and returns the differences between the
settings with a 95 % confidence interval, as a
:class:`~vassi.optimization.SettingsComparison`. The method
:meth:`~vassi.optimization.Params.from_best_trials` of your parameter class returns
the settings of the best trials for this comparison. If you only want to choose a
threshold or another step of the postprocessing, call
:func:`~vassi.optimization.choose_postprocessing`. It compares many options on the
predictions of cross-validations that you have already, does not fit models, and
returns a :class:`~vassi.optimization.PostprocessingChoice`. Both functions evaluate
the chosen postprocessing on actors that did not take part in the choice.

The package also contains two classifiers for several
:term:`targets <Target>`, sets of exclusive categories with separate labels:
:class:`~vassi.optimization.SharedTreesClassifier` and
:class:`~vassi.optimization.OneClassifierPerTarget`. Both accept
:term:`unlabeled <Unlabeled>` timestamps, at which the category of a target is
unknown. Pass an unfitted instance to
:meth:`~vassi.containers.multi_target.MultiTargetDataset.k_fold_predict`, which
takes any :class:`~vassi.containers.protocols.MultiTargetClassifier`. A search on
a dataset with several targets takes a class and creates an instance of it for
each trial. Pass one of these two classes itself.
:class:`~vassi.optimization.OneClassifierPerTarget` needs its argument
``classifier`` in ``params_classifier`` of the trial. The guide
:doc:`searching_for_settings </guides/searching_for_settings>` shows a search with
the first class, and the guide :doc:`several_targets </guides/several_targets>` lists
the changes for the second one.

If you have not trained a classifier with vassi yet, read the guide
:doc:`training_a_classifier </guides/training_a_classifier>` first. It runs a
single cross-validation with an annotated dataset, an extractor and a sampling
function. For a search, continue with the guide
:doc:`searching_for_settings </guides/searching_for_settings>`. It has a complete
script, from the search space to the final model and its score on the test side. In
the reference, start with :class:`~vassi.optimization.ParamsPipeline`, which shows
how to define a search space. Continue with
:class:`~vassi.optimization.KFoldExperiment`, which explains how a trial uses your
functions. Then read :func:`~vassi.optimization.run_optuna_hyperparameter_search`,
the function that a script calls to run a search.

Import the names of this package directly, for example with
``from vassi.optimization import ParamsPipeline``. They are defined in these
modules:

- ``vassi.optimization.params``: the base class ``Params`` and the types of a
  search space.
- ``vassi.optimization.pipeline``: :class:`~vassi.optimization.ParamsPipeline`,
  the classes for single steps, ``PARAM_DEFAULTS`` and the presets of the
  aggregator.
- ``vassi.optimization.experiment``:
  :class:`~vassi.optimization.KFoldExperiment`,
  :class:`~vassi.optimization.RunResult`, and the interfaces and helpers for the
  extractor and the sampling function.
- ``vassi.optimization.helpers``: functions for the postprocessing and for the
  number of samples per category.
- ``vassi.optimization.scoring``: the scoring functions,
  :func:`~vassi.optimization.make_scorer` and ``ScoringFn``.
- ``vassi.optimization.metrics``: the collectors of metrics and functions that
  convert metrics.
- ``vassi.optimization.search``: the functions that run, open and summarize a
  study.
- ``vassi.optimization.comparison``:
  :func:`~vassi.optimization.compare_settings`,
  :func:`~vassi.optimization.choose_postprocessing` and the classes of their
  results.
- ``vassi.optimization.snapshot``:
  :func:`~vassi.optimization.snapshot_search_space`.
- ``vassi.optimization.classifiers``: the two classifiers for several targets.
- :mod:`vassi.optimization.distributed`: processes, threads and seeds. This
  package contains only :class:`~vassi.optimization.Environment` from it. Import
  the functions from the module, for example
  :func:`~vassi.optimization.distributed.limited_process_pool`, which starts
  worker processes in a script of your own.
- :mod:`vassi.containers.protocols`: :class:`~vassi.optimization.Classifier`.

Note:
    The cross-validations of this package need ``scikit-learn``, which is part of
    the extra ``classifiers`` of vassi. Install it with
    ``pip install "vassi[classifiers]"``. Every classifier is copied with
    ``scikit-learn``, even one from another package.
"""

from __future__ import annotations

from vassi.containers.protocols import Classifier as Classifier
from vassi.optimization.classifiers import (
    OneClassifierPerTarget as OneClassifierPerTarget,
)
from vassi.optimization.classifiers import (
    SharedTreesClassifier as SharedTreesClassifier,
)
from vassi.optimization.comparison import (
    PostprocessingChoice as PostprocessingChoice,
)
from vassi.optimization.comparison import (
    SettingsComparison as SettingsComparison,
)
from vassi.optimization.comparison import (
    choose_postprocessing as choose_postprocessing,
)
from vassi.optimization.comparison import (
    compare_settings as compare_settings,
)
from vassi.optimization.distributed import (
    Environment as Environment,
)
from vassi.optimization.experiment import (
    ExtractorFactory as ExtractorFactory,
)
from vassi.optimization.experiment import (
    KFoldExperiment as KFoldExperiment,
)
from vassi.optimization.experiment import (
    RunResult as RunResult,
)
from vassi.optimization.experiment import (
    SamplingFn as SamplingFn,
)
from vassi.optimization.experiment import (
    SamplingFnFactory as SamplingFnFactory,
)
from vassi.optimization.experiment import (
    as_factory as as_factory,
)
from vassi.optimization.experiment import (
    with_aggregator as with_aggregator,
)
from vassi.optimization.helpers import (
    PostprocessingFn as PostprocessingFn,
)
from vassi.optimization.helpers import (
    category_sampling_counts as category_sampling_counts,
)
from vassi.optimization.helpers import (
    category_sampling_fractions as category_sampling_fractions,
)
from vassi.optimization.helpers import (
    default_category_postprocessing as default_category_postprocessing,
)
from vassi.optimization.helpers import (
    make_category_smoother as make_category_smoother,
)
from vassi.optimization.helpers import (
    without_postprocessing as without_postprocessing,
)
from vassi.optimization.metrics import (
    LEVELS as LEVELS,
)
from vassi.optimization.metrics import (
    STAGES as STAGES,
)
from vassi.optimization.metrics import (
    Level as Level,
)
from vassi.optimization.metrics import (
    LevelMetrics as LevelMetrics,
)
from vassi.optimization.metrics import (
    MetricsCollector as MetricsCollector,
)
from vassi.optimization.metrics import (
    MetricsSpec as MetricsSpec,
)
from vassi.optimization.metrics import (
    MetricsTree as MetricsTree,
)
from vassi.optimization.metrics import (
    RawMetricsTree as RawMetricsTree,
)
from vassi.optimization.metrics import (
    Scores as Scores,
)
from vassi.optimization.metrics import (
    Stage as Stage,
)
from vassi.optimization.metrics import (
    StageCallback as StageCallback,
)
from vassi.optimization.metrics import (
    metrics_from_user_attr as metrics_from_user_attr,
)
from vassi.optimization.metrics import (
    metrics_to_long_rows as metrics_to_long_rows,
)
from vassi.optimization.metrics import (
    metrics_to_user_attr as metrics_to_user_attr,
)
from vassi.optimization.params import (
    BooleanSuggestion as BooleanSuggestion,
)
from vassi.optimization.params import (
    Condition as Condition,
)
from vassi.optimization.params import (
    Configurator as Configurator,
)
from vassi.optimization.params import (
    ParameterSpace as ParameterSpace,
)
from vassi.optimization.params import (
    Params as Params,
)
from vassi.optimization.params import (
    Suggestion as Suggestion,
)
from vassi.optimization.pipeline import (
    AGGREGATOR_PRESETS as AGGREGATOR_PRESETS,
)
from vassi.optimization.pipeline import (
    PARAM_DEFAULTS as PARAM_DEFAULTS,
)
from vassi.optimization.pipeline import (
    AggregatorPreset as AggregatorPreset,
)
from vassi.optimization.pipeline import (
    ParamsCategoryOutput as ParamsCategoryOutput,
)
from vassi.optimization.pipeline import (
    ParamsCategorySampling as ParamsCategorySampling,
)
from vassi.optimization.pipeline import (
    ParamsFeatureAggregator as ParamsFeatureAggregator,
)
from vassi.optimization.pipeline import (
    ParamsPipeline as ParamsPipeline,
)
from vassi.optimization.pipeline import (
    ParamsQuantileRangeFilter as ParamsQuantileRangeFilter,
)
from vassi.optimization.pipeline import (
    ParamsSmoothing as ParamsSmoothing,
)
from vassi.optimization.pipeline import (
    ParamsWeighting as ParamsWeighting,
)
from vassi.optimization.scoring import (
    ScoringFn as ScoringFn,
)
from vassi.optimization.scoring import (
    macro_f1_all_levels as macro_f1_all_levels,
)
from vassi.optimization.scoring import (
    macro_f1_annotations as macro_f1_annotations,
)
from vassi.optimization.scoring import (
    macro_f1_foreground_all_levels as macro_f1_foreground_all_levels,
)
from vassi.optimization.scoring import (
    macro_f1_foreground_annotations as macro_f1_foreground_annotations,
)
from vassi.optimization.scoring import (
    macro_f1_foreground_predictions as macro_f1_foreground_predictions,
)
from vassi.optimization.scoring import (
    macro_f1_foreground_timestamp as macro_f1_foreground_timestamp,
)
from vassi.optimization.scoring import (
    macro_f1_predictions as macro_f1_predictions,
)
from vassi.optimization.scoring import (
    macro_f1_timestamp as macro_f1_timestamp,
)
from vassi.optimization.scoring import (
    make_scorer as make_scorer,
)
from vassi.optimization.search import (
    load_metrics as load_metrics,
)
from vassi.optimization.search import (
    load_study as load_study,
)
from vassi.optimization.search import (
    load_trials as load_trials,
)
from vassi.optimization.search import (
    run_optuna_hyperparameter_search as run_optuna_hyperparameter_search,
)
from vassi.optimization.search import (
    summarize_study as summarize_study,
)
from vassi.optimization.snapshot import (
    snapshot_search_space as snapshot_search_space,
)

__all__: list[str] = [
    "AGGREGATOR_PRESETS",
    "AggregatorPreset",
    "BooleanSuggestion",
    "Classifier",
    "Condition",
    "Configurator",
    "Environment",
    "ExtractorFactory",
    "KFoldExperiment",
    "LEVELS",
    "Level",
    "LevelMetrics",
    "MetricsCollector",
    "MetricsSpec",
    "MetricsTree",
    "OneClassifierPerTarget",
    "PARAM_DEFAULTS",
    "ParameterSpace",
    "Params",
    "ParamsCategoryOutput",
    "ParamsCategorySampling",
    "ParamsFeatureAggregator",
    "ParamsPipeline",
    "ParamsQuantileRangeFilter",
    "ParamsSmoothing",
    "ParamsWeighting",
    "PostprocessingChoice",
    "PostprocessingFn",
    "RawMetricsTree",
    "RunResult",
    "STAGES",
    "SamplingFn",
    "SamplingFnFactory",
    "Scores",
    "ScoringFn",
    "SettingsComparison",
    "SharedTreesClassifier",
    "Stage",
    "StageCallback",
    "Suggestion",
    "as_factory",
    "category_sampling_counts",
    "category_sampling_fractions",
    "choose_postprocessing",
    "compare_settings",
    "default_category_postprocessing",
    "load_metrics",
    "load_study",
    "load_trials",
    "macro_f1_all_levels",
    "macro_f1_annotations",
    "macro_f1_foreground_all_levels",
    "macro_f1_foreground_annotations",
    "macro_f1_foreground_predictions",
    "macro_f1_foreground_timestamp",
    "macro_f1_predictions",
    "macro_f1_timestamp",
    "make_category_smoother",
    "make_scorer",
    "metrics_from_user_attr",
    "metrics_to_long_rows",
    "metrics_to_user_attr",
    "run_optuna_hyperparameter_search",
    "snapshot_search_space",
    "summarize_study",
    "with_aggregator",
    "without_postprocessing",
]
