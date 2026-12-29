"""Self-tests for the vassi.doc_fixtures.optimization fixtures.

The shared contract (naming, docstrings, freshness) is checked for every
fixture module in ``test_doc_fixtures_contract.py``. Three things are
checked here: the property each optimization fixture promises in its
``Returns:`` block, the mechanism a fixture's own prose claims (the
extractor factory reading its parameters, the per-fold seed deciding the
draw), and the literal values the docstring examples print. A change that
breaks any of them fails in the suite rather than in the rendered docs.
"""

from __future__ import annotations

import dataclasses

from vassi.containers.dataset import AnnotatedDataset
from vassi.doc_fixtures.containers import (
    annotated_dataset_two_cages,
    annotated_predicted_dataset_two_cages,
)
from vassi.doc_fixtures.optimization import (
    extractor_factory_keypoints,
    k_fold_experiment_two_cages,
    params_pipeline_one_trial,
    sampling_function_by_categories,
)
from vassi.optimization import (
    KFoldExperiment,
    ParamsPipeline,
    default_category_postprocessing,
)


def test_params_carry_every_parameter_group() -> None:
    """Every parameter group is populated, as the examples rely on."""
    params = params_pipeline_one_trial()
    assert params.balance_sample_weights
    assert params.use_sliding_window_features
    assert params.params_feature_aggregator is not None
    assert params.params_classifier is not None
    assert params.params_category_output is not None
    assert "approach" in params.params_category_output


def test_params_are_deterministic() -> None:
    """Two calls agree field by field, so a doctest output cannot drift."""
    assert params_pipeline_one_trial() == params_pipeline_one_trial()


def test_classifier_params_are_the_classifier_keyword_arguments() -> None:
    """``params_classifier`` converts to the keywords a trial's model takes."""
    params_classifier = params_pipeline_one_trial().params_classifier
    assert params_classifier is not None
    assert params_classifier.to_dict() == {"strategy": "stratified"}


def test_extractor_factory_windows_the_kernel_when_the_params_ask() -> None:
    """The factory reads its argument rather than returning a fixed extractor.

    Six features under the fixture's own parameters (two coordinates under
    three aggregations) and two once the sliding-window switch is cleared.
    A factory that ignored ``params`` would report six in both cases.
    """
    params = params_pipeline_one_trial()
    factory = extractor_factory_keypoints()
    assert factory(params).num_features == 6
    unwindowed: ParamsPipeline = dataclasses.replace(
        params, use_sliding_window_features=False
    )
    assert factory(unwindowed).num_features == 2


def test_sampling_function_draws_both_categories() -> None:
    """Four samples of each category, extracted through the trial's features."""
    dataset: AnnotatedDataset = annotated_dataset_two_cages()
    extractor = extractor_factory_keypoints()(params_pipeline_one_trial())
    features, labels, config = sampling_function_by_categories()(
        dataset, extractor, random_state=0
    )
    assert features.shape == (8, 6)
    assert labels.shape == (8,)
    assert set(config.categories) == {"background", "approach"}


def test_sampling_function_draw_turns_on_the_per_call_seed() -> None:
    """The per-fold seed is what decides the draw, and it decides it alone.

    Two runs under one seed agree, and two runs under different seeds do
    not. The second half is what pins the mechanism: the seed reaches
    ``sample_by_categories`` as a one-shot override, and a sampling
    function that dropped it would still pass the first half by falling
    back to the sampler's own stream.
    """
    dataset: AnnotatedDataset = annotated_dataset_two_cages()
    extractor = extractor_factory_keypoints()(params_pipeline_one_trial())
    sampling_function = sampling_function_by_categories()
    first, _, _ = sampling_function(dataset, extractor, random_state=0)
    second, _, _ = sampling_function(dataset, extractor, random_state=0)
    assert (first == second).all()
    other_seed, _, _ = sampling_function(dataset, extractor, random_state=7)
    assert not (first == other_seed).all()


def test_experiment_scores_the_same_value_every_run() -> None:
    """The seeded experiment reports one value, the one its example prints."""
    experiment: KFoldExperiment = k_fold_experiment_two_cages()
    assert round(experiment.run().score, 4) == 0.5608
    assert round(k_fold_experiment_two_cages().run().score, 4) == 0.5608


def test_experiment_collects_no_metrics() -> None:
    """No collector is configured, so the diagnostics come back empty."""
    assert k_fold_experiment_two_cages().run().metrics == {}


def test_params_drive_the_default_postprocessing() -> None:
    """The per-category settings reach the postprocessing helper.

    The smoother and the ``0.6`` threshold cut the discretized intervals from
    sixteen to eight, which is the contrast the two helper examples show.
    """
    result = default_category_postprocessing(
        annotated_predicted_dataset_two_cages(), params=params_pipeline_one_trial()
    )
    assert len(result.predictions) == 8
