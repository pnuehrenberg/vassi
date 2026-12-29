"""The metrics tree, its constants, and its serialization boundary."""

from __future__ import annotations

import dataclasses
import json
import math
import pickle
import re
from collections.abc import Mapping
from types import MappingProxyType
from typing import assert_type, get_args
from unittest.mock import MagicMock

import numpy as np
import numpy.typing as npt
import pytest

from tests._optimization_fixtures import (
    SeedRecordingCollector,
    StubClassifier,
    by_animal,
    contact_annotations,
    direct_scores,
    seeded_sample,
    sparsely_labeled_result,
    three_category_annotated_dataset,
    tiny_annotated_dataset,
    tiny_kernel_extractor,
    two_target_result,
)
from vassi.containers import CategoryConfig
from vassi.containers.dataset import AnnotatedDataset, AnnotatedPredictedDataset
from vassi.containers.sampling import KernelExtractor, Sampler
from vassi.containers.scoping import grouping_scope
from vassi.optimization.metrics import (
    LEVELS,
    STAGES,
    Level,
    LevelMetrics,
    MetricsCollector,
    MetricsSpec,
    MetricsTree,
    Scores,
    Stage,
    metrics_from_user_attr,
    metrics_to_long_rows,
    metrics_to_user_attr,
)


def test_constants_derive_from_the_literals() -> None:
    """One source of truth per vocabulary; get_args needs __value__."""
    assert STAGES == get_args(Stage.__value__)
    assert LEVELS == get_args(Level.__value__)
    assert STAGES == ("raw", "smoothed", "thresholded")
    assert LEVELS == ("timestamp", "annotation", "prediction")


def test_scores_is_frozen_and_defaults_to_no_categories() -> None:
    scores = Scores(macro_all=0.5, macro_foreground=0.25)
    assert scores.per_category == {}
    with pytest.raises(dataclasses.FrozenInstanceError):
        scores.macro_all = 0.1  # pyright: ignore[reportAttributeAccessIssue]


def test_level_metrics_defaults_to_no_folds() -> None:
    metrics = LevelMetrics(overall=Scores(macro_all=0.5, macro_foreground=0.5))
    assert metrics.per_fold == ()


def test_round_trip_preserves_the_tree() -> None:
    tree: MetricsTree[Stage] = {
        "thresholded": {
            "timestamp": LevelMetrics(
                overall=Scores(
                    macro_all=0.5,
                    macro_foreground=0.25,
                    per_category={"groom": 0.25, "background": 0.75},
                ),
                per_fold=(
                    Scores(macro_all=0.4, macro_foreground=0.2),
                    Scores(macro_all=0.6, macro_foreground=0.3),
                ),
            )
        }
    }
    restored = metrics_from_user_attr(metrics_to_user_attr(tree))
    assert restored == tree


def test_serialized_form_is_json_encodable() -> None:
    """Optuna persists user_attrs as JSON."""
    tree: MetricsTree[Stage] = {
        "raw": {
            "timestamp": LevelMetrics(
                overall=Scores(macro_all=0.5, macro_foreground=0.25)
            )
        }
    }
    encoded = metrics_to_user_attr(tree)
    assert json.loads(json.dumps(encoded)) == encoded


def test_numpy_scalars_are_normalized_to_builtin_floats() -> None:
    """np.float64 subclasses float and encodes, but np.float32 does not.

    The cast makes the JSON property hold by construction rather than by
    the accident of which numpy dtype the F1 arrays happen to carry.
    """
    tree: MetricsTree[Stage] = {
        "raw": {
            "timestamp": LevelMetrics(
                overall=Scores(
                    macro_all=np.float32(0.5),  # pyright: ignore[reportArgumentType]
                    macro_foreground=np.float64(0.25),
                    per_category={"a": np.float32(0.75)},  # pyright: ignore[reportArgumentType]
                )
            )
        }
    }
    encoded = metrics_to_user_attr(tree)
    _ = json.dumps(encoded)  # np.float32 would raise here if it survived
    level = encoded["raw"]["timestamp"]  # pyright: ignore[reportIndexIssue]
    assert type(level["overall"]["macro_all"]) is float
    assert type(level["overall"]["per_category"]["a"]) is float


def test_an_unrecognized_stage_survives_the_round_trip() -> None:
    """A journal written by a fork must read back, not silently lose data."""
    raw = {
        "my_stage": {
            "my_level": {
                "overall": {
                    "macro_all": 0.5,
                    "macro_foreground": 0.25,
                    "per_category": {},
                },
                "per_fold": [],
            }
        }
    }
    restored = metrics_from_user_attr(raw)
    assert "my_stage" in restored
    assert restored["my_stage"]["my_level"].overall.macro_all == 0.5


def test_a_self_named_stage_tree_reaches_the_journal_writer() -> None:
    """The write boundary takes the tree a caller's own stage names produced."""
    tree: MetricsTree[str] = {
        "fg-0.3": {
            "timestamp": LevelMetrics(
                overall=Scores(macro_all=0.5, macro_foreground=0.25)
            )
        }
    }
    encoded = metrics_to_user_attr(tree)
    assert list(encoded) == ["fg-0.3"]


def test_reading_an_absent_attribute_yields_an_empty_tree() -> None:
    """Cycle-1 journals have no metrics attribute."""
    assert metrics_from_user_attr(None) == {}


def test_a_non_mapping_attribute_raises_and_names_what_it_got() -> None:
    """Every rejection is one exception type, whatever the shape of the input.

    A caller reading a whole study catches one thing to report the trial
    whose metrics would not decode.
    """
    with pytest.raises(ValueError, match="got str"):
        _ = metrics_from_user_attr("not a metrics mapping")


def test_a_malformed_stage_payload_raises_and_names_the_stage() -> None:
    """Openness covers unknown key names, not a wrong shape.

    Skipping it would hand back a partial tree indistinguishable from a
    complete one.
    """
    with pytest.raises(ValueError, match="stage 'raw'"):
        _ = metrics_from_user_attr({"raw": "not a mapping of levels"})


def test_a_malformed_level_payload_raises_and_names_stage_and_level() -> None:
    with pytest.raises(ValueError, match="stage 'raw', level 'timestamp'"):
        _ = metrics_from_user_attr({"raw": {"timestamp": 0.5}})


def test_a_level_payload_without_overall_scores_raises() -> None:
    with pytest.raises(ValueError, match="omits 'overall'"):
        _ = metrics_from_user_attr({"raw": {"timestamp": {"per_fold": []}}})


def _one_level_journal(overall: dict[str, object]) -> dict[str, object]:
    """A minimal journal holding one stage, one level and the given scores."""
    return {"raw": {"timestamp": {"overall": overall}}}


@pytest.mark.parametrize("value", [None, [], "abc", {}])
def test_a_non_numeric_macro_raises_and_names_the_key(value: object) -> None:
    """Guarding the leaves, not only the containers around them.

    Left to ``float()`` these escape as a bare builtin error, in two
    different types, naming neither the key nor where in the tree it sat.
    """
    journal = _one_level_journal({"macro_all": value, "macro_foreground": 0.5})
    with pytest.raises(ValueError, match="'macro_all' is not a number"):
        _ = metrics_from_user_attr(journal)


def test_a_non_numeric_per_category_leaf_raises_and_names_the_category() -> None:
    """A separate call site from the macros, so it needs its own cover."""
    journal = _one_level_journal(
        {"macro_all": 0.5, "macro_foreground": 0.5, "per_category": {"a": None}}
    )
    with pytest.raises(ValueError, match="per_category: 'a' is not a number"):
        _ = metrics_from_user_attr(journal)


def test_a_boolean_macro_is_rejected_rather_than_read_as_one() -> None:
    """bool subclasses int, so an unguarded check would decode True to 1.0.

    That is a perfect score, and the value a reader is least likely to
    question. JSON keeps true and 1 apart, so a boolean here is a corrupt
    journal.
    """
    journal = _one_level_journal({"macro_all": True, "macro_foreground": 0.5})
    with pytest.raises(ValueError, match="got bool"):
        _ = metrics_from_user_attr(journal)


def test_an_integer_macro_decodes_to_a_float() -> None:
    """A whole-numbered score is legitimate; only bool is turned away."""
    journal = _one_level_journal({"macro_all": 1, "macro_foreground": 0})
    scores = metrics_from_user_attr(journal)["raw"]["timestamp"].overall
    assert scores.macro_all == 1.0
    assert type(scores.macro_all) is float


def test_a_scores_payload_missing_a_macro_raises_and_names_the_fold() -> None:
    """The path narrows to the individual fold that failed to decode."""
    raw = {
        "raw": {
            "timestamp": {
                "overall": {"macro_all": 0.5, "macro_foreground": 0.25},
                "per_fold": [{"macro_all": 0.5}],
            }
        }
    }
    with pytest.raises(ValueError, match="fold 0: scores mapping omits"):
        _ = metrics_from_user_attr(raw)


def test_any_mapping_and_any_sequence_decode_not_only_dict_and_list() -> None:
    """The shape checks accept what the annotations promise.

    A read-only view over a payload is as legitimate a mapping as the
    dict it wraps, and a tuple of folds as legitimate a sequence as a
    list; turning either away would report a sound journal as corrupt.
    """
    raw = MappingProxyType(
        {
            "raw": MappingProxyType(
                {
                    "timestamp": MappingProxyType(
                        {
                            "overall": MappingProxyType(
                                {
                                    "macro_all": 0.5,
                                    "macro_foreground": 0.25,
                                    "per_category": MappingProxyType({"groom": 0.75}),
                                }
                            ),
                            "per_fold": ({"macro_all": 0.4, "macro_foreground": 0.2},),
                        }
                    )
                }
            )
        }
    )
    level = metrics_from_user_attr(raw)["raw"]["timestamp"]
    assert level.overall.macro_all == 0.5
    assert level.overall.per_category == {"groom": 0.75}
    assert [s.macro_all for s in level.per_fold] == [0.4]


def test_a_string_per_fold_is_rejected_rather_than_walked_as_a_sequence() -> None:
    """A string is a sequence, but a scalar where folds belong.

    If accepted, each of its characters would be decoded as a fold and
    fail one level down, naming a fold index rather than the payload
    that was never a sequence of folds at all.
    """
    journal = {
        "raw": {
            "timestamp": {
                "overall": {"macro_all": 0.5, "macro_foreground": 0.25},
                "per_fold": "not folds",
            }
        }
    }
    with pytest.raises(ValueError, match="expected 'per_fold' to be a sequence"):
        _ = metrics_from_user_attr(journal)


def _stages() -> dict[Stage, AnnotatedPredictedDataset]:
    """One k-fold prediction discretized once per stage key.

    The three values are numerically identical; only the keys differ.
    Postprocessing is what makes real stages diverge, and none runs here,
    so these fix the stage vocabulary without pinning any relationship
    between the stages.
    """
    dataset = tiny_annotated_dataset(seed=0)
    raw = dataset.k_fold_predict(
        3, StubClassifier(), tiny_kernel_extractor(), seeded_sample, random_state=0
    )
    return {
        "raw": raw.discretize(),
        "smoothed": raw.discretize(),
        "thresholded": raw.discretize(),
    }


def _subset_sampling_fn(
    dataset: AnnotatedDataset,
    extractor: KernelExtractor,
    *,
    random_state: int | None = None,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.uint8], CategoryConfig]:
    """Draw only ``"a"`` and the background, leaving ``"b"`` out."""
    (features, labels, config), _ = Sampler(
        dataset, random_state=random_state
    ).sample_by_categories(
        {"a": 20, "background": 20},
        extractor,
        background="background",
        random_state=random_state,
    )
    return features, labels, config


def _subset_stages() -> dict[Stage, AnnotatedPredictedDataset]:
    """One stage whose prediction configuration is a proper subset.

    Three categories are annotated and two are sampled, so the annotation
    configuration carries one category the prediction configuration does
    not, and the two disagree on length. That divergence is what lets a
    test tell the two configurations apart; on a dataset where they match,
    reading the wrong one is invisible.
    """
    dataset = three_category_annotated_dataset(seed=0)
    raw = dataset.k_fold_predict(
        3,
        StubClassifier(),
        tiny_kernel_extractor(),
        _subset_sampling_fn,
        random_state=0,
    )
    return {"thresholded": raw.discretize()}


def test_default_spec_records_one_stage_and_no_detail() -> None:
    tree = MetricsSpec()(_stages())
    assert list(tree) == ["thresholded"]
    level = tree["thresholded"]["timestamp"]
    assert level.per_fold == ()
    assert level.overall.per_category == {}
    assert isinstance(level.overall.macro_all, float)


def test_stages_flag_records_every_stage_fired() -> None:
    tree = MetricsSpec(stages=True)(_stages())
    assert set(tree) == {"raw", "smoothed", "thresholded"}


def test_a_caller_names_its_own_stages() -> None:
    """Stage keys a sweep chose for itself are scored and kept."""
    staged = _stages()["thresholded"]
    own: dict[str, AnnotatedPredictedDataset] = {"fg-0.3": staged, "fg-0.6": staged}
    tree = MetricsSpec(stages=True)(own)
    _ = assert_type(tree, MetricsTree[str])
    assert list(tree) == ["fg-0.3", "fg-0.6"]


def test_a_fixed_stage_collector_and_the_spec_are_both_collectors() -> None:
    """A collector names the three pipeline stages; the spec is open-keyed.

    A custom collector is written against the protocol, and one that
    returns a stage key it picked itself has no parametric key to return.
    """
    collectors: list[MetricsCollector] = [SeedRecordingCollector(), MetricsSpec.full()]
    trees = [collector(_stages(), k=3, random_state=0) for collector in collectors]
    assert all(list(tree) for tree in trees)


def test_per_category_flag_names_categories_in_prediction_config_order() -> None:
    """The names come from the prediction configuration, not the annotation one.

    The fixture makes the two disagree, so scoring against the annotation
    configuration pairs three names with two values and fails outright
    rather than passing under a mislabeling.
    """
    stages = _subset_stages()
    result = stages["thresholded"]
    annotated = list(result.category_config.categories)
    predicted = list(result.prediction_category_config.categories)
    assert set(predicted) < set(annotated), "fixture no longer diverges"

    tree = MetricsSpec(per_category=True)(stages)
    assert list(tree["thresholded"]["timestamp"].overall.per_category) == predicted


def test_per_fold_flag_produces_one_entry_per_fold() -> None:
    tree = MetricsSpec(per_fold=True)(_stages(), k=3, random_state=0)
    assert len(tree["thresholded"]["timestamp"].per_fold) == 3


def test_per_fold_without_a_seed_raises() -> None:
    """The split is unrecoverable without an integer seed."""
    with pytest.raises(ValueError, match="random_state is None, but metrics per fold"):
        _ = MetricsSpec(per_fold=True)(_stages(), k=3)


def test_per_fold_without_k_raises() -> None:
    with pytest.raises(ValueError, match="k"):
        _ = MetricsSpec(per_fold=True)(_stages(), random_state=0)


def test_macro_all_is_the_mean_over_the_categories() -> None:
    stages = _stages()
    tree = MetricsSpec(per_category=True)(stages)
    scores = tree["thresholded"]["timestamp"].overall
    assert scores.macro_all == pytest.approx(
        float(np.mean(list(scores.per_category.values())))
    )


def test_each_level_scores_through_its_own_accessor() -> None:
    """A level bound to the wrong accessor computes a real number, silently.

    That is the shape of defect this module exists to catch elsewhere, so
    the binding itself is pinned rather than assumed. The three accessors
    disagree on this fixture, which is what gives the check its force; the
    assertion on that guards against a fixture that stops discriminating.
    """
    stages = _stages()
    result = stages["thresholded"]
    expected = {
        level: float(np.mean(scores)) for level, scores in direct_scores(result).items()
    }
    assert len(set(expected.values())) == len(LEVELS), "accessors no longer differ"

    tree = MetricsSpec()(stages)
    for level in LEVELS:
        assert tree["thresholded"][level].overall.macro_all == pytest.approx(
            expected[level]
        ), level


def test_macro_foreground_is_the_mean_over_foreground_categories_only() -> None:
    """Restricted to the foreground, and demonstrably not a second macro_all."""
    stages = _stages()
    tree = MetricsSpec(per_category=True)(stages)
    scores = tree["thresholded"]["timestamp"].overall
    foreground = set(stages["thresholded"].prediction_category_config.foreground)
    assert scores.macro_foreground == pytest.approx(
        float(
            np.mean(
                [v for name, v in scores.per_category.items() if name in foreground]
            )
        )
    )
    assert scores.macro_foreground != pytest.approx(scores.macro_all)


def test_macro_foreground_is_nan_without_any_foreground_category() -> None:
    """The branch Scores documents for a background-only configuration."""
    result = MagicMock(spec=AnnotatedPredictedDataset)
    result.prediction_category_config.categories = ["background"]
    result.prediction_category_config.foreground = []
    result.f1_score_timestamps.return_value = np.array([0.5], dtype=np.float64)
    stages: Mapping[Stage, AnnotatedPredictedDataset] = {"thresholded": result}

    scores = MetricsSpec(levels=("timestamp",))(stages)["thresholded"][
        "timestamp"
    ].overall
    assert math.isnan(scores.macro_foreground)
    assert scores.macro_all == pytest.approx(0.5)


def test_full_enables_every_axis() -> None:
    spec = MetricsSpec.full()
    assert spec.stages and spec.per_fold and spec.per_category


def test_levels_restricts_what_is_collected() -> None:
    tree = MetricsSpec(levels=("timestamp",))(_stages())
    assert list(tree["thresholded"]) == ["timestamp"]


def test_the_spec_pickles_by_value() -> None:
    """It is sent to spawned workers in an ExperimentSpec."""
    restored = pickle.loads(pickle.dumps(MetricsSpec.full()))
    assert restored == MetricsSpec.full()


def test_per_fold_scores_match_scoring_each_fold_directly() -> None:
    """Per-fold values are read off the whole-dataset stage; prove they agree.

    The two arms derive their folds independently: the collector splits
    once inside the call, this test splits again through ``k_fold`` and
    scores each partition on its own.
    """
    stages = _stages()
    tree = MetricsSpec(per_fold=True)(stages, k=3, random_state=0)
    result = stages["thresholded"]

    one_level = MetricsSpec(levels=("timestamp",))
    direct: list[float] = []
    for _, test in result.k_fold(3, random_state=0):
        fold_only: Mapping[Stage, AnnotatedPredictedDataset] = {"thresholded": test}
        direct.append(
            one_level(fold_only)["thresholded"]["timestamp"].overall.macro_all
        )

    collected = [s.macro_all for s in tree["thresholded"]["timestamp"].per_fold]
    assert collected == pytest.approx(direct)


def _small_tree() -> MetricsTree[Stage]:
    """One stage, one level, two categories and two folds.

    Written out rather than collected, so the row shaping is checked
    against values chosen here rather than against whatever the fixture
    dataset happens to score. All eight of them differ, so a row that
    carries a neighbor's value is visible rather than masked by a
    coincidence.

    The leaves are :class:`np.float64 <numpy.float64>`, the type the
    scoring arrays carry. It subclasses :class:`float` and so passes
    through anything that only tests for a number; a row that skipped
    the cast would report the numpy scalar unchanged.
    """
    return {
        "thresholded": {
            "timestamp": LevelMetrics(
                overall=Scores(
                    macro_all=np.float64(0.5),
                    macro_foreground=np.float64(0.25),
                    per_category={
                        "groom": np.float64(0.3),
                        "background": np.float64(0.75),
                    },
                ),
                per_fold=(
                    Scores(macro_all=np.float64(0.4), macro_foreground=np.float64(0.2)),
                    Scores(
                        macro_all=np.float64(0.6), macro_foreground=np.float64(0.35)
                    ),
                ),
            )
        }
    }


def test_each_row_pairs_its_target_with_its_value() -> None:
    """Every label, value and position at once, against a written-out tree.

    A label checked apart from its value is the weaker assertion by far:
    it holds just as well when the rows carry a neighbor's number, which
    is the shape a row-shaping defect actually takes.
    """
    assert metrics_to_long_rows(_small_tree()) == [
        {
            "stage": "thresholded",
            "fold": None,
            "level": "timestamp",
            "target": "macro_all",
            "value": 0.5,
        },
        {
            "stage": "thresholded",
            "fold": None,
            "level": "timestamp",
            "target": "macro_foreground",
            "value": 0.25,
        },
        {
            "stage": "thresholded",
            "fold": None,
            "level": "timestamp",
            "target": "groom",
            "value": 0.3,
        },
        {
            "stage": "thresholded",
            "fold": None,
            "level": "timestamp",
            "target": "background",
            "value": 0.75,
        },
        {
            "stage": "thresholded",
            "fold": 0,
            "level": "timestamp",
            "target": "macro_all",
            "value": 0.4,
        },
        {
            "stage": "thresholded",
            "fold": 0,
            "level": "timestamp",
            "target": "macro_foreground",
            "value": 0.2,
        },
        {
            "stage": "thresholded",
            "fold": 1,
            "level": "timestamp",
            "target": "macro_all",
            "value": 0.6,
        },
        {
            "stage": "thresholded",
            "fold": 1,
            "level": "timestamp",
            "target": "macro_foreground",
            "value": 0.35,
        },
    ]


def test_values_are_plain_floats() -> None:
    """The cast is what makes that hold; the fixture leaves are numpy scalars.

    Equality would not catch its removal, since a
    :class:`np.float64 <numpy.float64>` compares equal to the builtin it
    was cast from. The type is the only thing that separates them.
    """
    rows = metrics_to_long_rows(_small_tree())
    assert rows
    assert all(type(r["value"]) is float for r in rows)


def test_an_empty_tree_produces_no_rows() -> None:
    empty: MetricsTree[Stage] = {}
    assert metrics_to_long_rows(empty) == []


def test_it_accepts_both_tree_key_types() -> None:
    """A journal read produces str keys; a collector produces Literal ones."""
    closed = _small_tree()
    raw = metrics_from_user_attr(metrics_to_user_attr(closed))
    assert metrics_to_long_rows(raw) == metrics_to_long_rows(closed)


def test_ignore_leaves_an_unlabeled_category_out_of_every_score() -> None:
    stages = {"raw": sparsely_labeled_result()}
    counted = MetricsSpec(per_category=True)(stages)["raw"]
    ignored = MetricsSpec(per_category=True, ignore=["undefined"])(stages)["raw"]
    for level in ("timestamp", "annotation"):
        assert counted[level].overall.per_category == pytest.approx(
            {"none": 2 / 3, "approach": 0.8}
        )
    assert counted["prediction"].overall.per_category == {"none": 1.0, "approach": 1.0}
    for level in LEVELS:
        assert ignored[level].overall == Scores(
            1.0, 1.0, {"none": 1.0, "approach": 1.0}
        )


def test_a_spec_passes_ignore_to_the_dataset_and_to_every_fold() -> None:
    result = _stages()["raw"]
    ignore = ["background"]
    tree = MetricsSpec(per_fold=True, per_category=True, ignore=ignore)(
        {"raw": result}, k=3, random_state=0
    )["raw"]
    folds = [test for _, test in result.k_fold(3, random_state=0)]
    names = list(result.prediction_category_config.categories)

    def direct(scored: AnnotatedPredictedDataset) -> dict[Level, dict[str, float]]:
        return {
            level: dict(zip(names, scores.tolist(), strict=True))
            for level, scores in direct_scores(scored, ignore=ignore).items()
        }

    assert direct(result)["timestamp"]["a"] != result.f1_score_timestamps()[1]
    for level in LEVELS:
        assert tree[level].overall.per_category == direct(result)[level]
        assert [fold.per_category for fold in tree[level].per_fold] == [
            direct(fold)[level] for fold in folds
        ]


def test_a_spec_reads_the_ignored_names_once() -> None:
    stages = {"raw": sparsely_labeled_result()}
    spec = MetricsSpec(ignore=(name for name in ["undefined"]))
    for _ in range(2):
        assert spec(stages)["raw"]["timestamp"].overall.macro_all == 1.0


def test_specs_with_equal_settings_are_equal_after_pickling() -> None:
    spec = MetricsSpec(ignore=["undefined"])
    restored = pickle.loads(pickle.dumps(spec))
    assert restored == spec
    assert hash(restored) == hash(spec)
    assert spec != MetricsSpec()
    assert MetricsSpec(ignore=[]) == MetricsSpec()
    assert hash(MetricsSpec(ignore=[])) == hash(MetricsSpec())


def test_a_spec_refuses_a_bare_string_to_ignore() -> None:
    with pytest.raises(TypeError, match="pass a list of names"):
        _ = MetricsSpec(ignore="undefined")


def test_a_spec_raises_for_an_unknown_ignored_name_when_it_scores() -> None:
    spec = MetricsSpec(ignore=["missing"])
    with pytest.raises(ValueError, match="missing"):
        _ = spec({"raw": sparsely_labeled_result()})


def test_a_spec_refuses_unknown_levels() -> None:
    levels = ("timestamp", "bogus")
    message = f"unknown level 'bogus' in levels={levels!r}; the levels are 'timestamp'"
    with pytest.raises(ValueError, match=re.escape(message)):
        _ = MetricsSpec(levels=levels)  # pyright: ignore[reportArgumentType]


@pytest.mark.parametrize(
    ("levels", "example"),
    [("annotation", "('annotation',)"), ("bogus", "('timestamp',)")],
)
def test_a_spec_refuses_a_bare_string_as_levels(levels: str, example: str) -> None:
    """The example in the message keeps the level that was passed."""
    message = f"levels={levels!r} is a single string; pass a tuple such as {example}."
    with pytest.raises(ValueError, match=re.escape(message)):
        _ = MetricsSpec(levels=levels)  # pyright: ignore[reportArgumentType]


@pytest.mark.parametrize("ignore", [None, {"contact": ["apart"]}])
def test_a_spec_averages_the_macro_scores_over_the_targets(
    ignore: Mapping[str, list[str]] | None,
) -> None:
    result = two_target_result()
    recorded = MetricsSpec(per_category=True, ignore=ignore)({"raw": result})["raw"]
    by_level: dict[Level, dict[str, npt.NDArray[np.float64]]] = {
        "timestamp": result.f1_score_timestamps(ignore=ignore),
        "annotation": result.f1_score_annotations(ignore=ignore),
        "prediction": result.f1_score_predictions(ignore=ignore),
    }
    for level, by_target in by_level.items():
        background, a, b = by_target["state"].tolist()
        touch, apart = by_target["contact"].tolist()
        scores = recorded[level].overall
        assert scores.per_category == {
            "state/background": background,
            "state/a": a,
            "state/b": b,
            "contact/near/touch": touch,
            "contact/apart": apart,
        }
        every = ((background + a + b) / 3 + (touch + apart) / 2) / 2
        assert scores.macro_all == pytest.approx(every)
        assert scores.macro_foreground == pytest.approx(((a + b) / 2 + touch) / 2)


def test_a_category_with_a_slash_is_the_text_after_the_target() -> None:
    tree = MetricsSpec(per_category=True, levels=("timestamp",))(
        {"raw": two_target_result()}
    )
    stored = json.loads(json.dumps(metrics_to_user_attr(tree)))
    rows = metrics_to_long_rows(metrics_from_user_attr(stored))
    names = [str(row["target"]) for row in rows]
    assert names[:2] == ["macro_all", "macro_foreground"]
    assert [tuple(name.split("/", 1)) for name in names[2:]] == [
        ("state", "background"),
        ("state", "a"),
        ("state", "b"),
        ("contact", "near/touch"),
        ("contact", "apart"),
    ]


def test_categories_of_two_targets_cannot_have_the_same_name() -> None:
    dataset = three_category_annotated_dataset().with_annotations(
        {
            "contact": contact_annotations("near/touch"),
            "contact/near": contact_annotations("touch"),
        },
        category_config={
            "contact": CategoryConfig(["apart", "near/touch"], "apart"),
            "contact/near": CategoryConfig(["apart", "touch"], "apart"),
        },
    )
    y_proba = np.eye(2)[np.arange(dataset.num_samples) % 2]
    result = dataset.with_predictions(
        dict.fromkeys(dataset.category_configs, y_proba),
        category_config=dataset.category_configs,
    ).discretize()
    message = (
        "'near/touch' of the target 'contact' and 'touch' of the target"
        " 'contact/near' would both be recorded as 'contact/near/touch'"
    )
    with pytest.raises(ValueError, match=message):
        _ = MetricsSpec(per_category=True)({"raw": result})
    macro_scores = MetricsSpec()({"raw": result})["raw"]
    assert list(macro_scores) == list(LEVELS)


@pytest.mark.parametrize("group_by", [None, by_animal()], ids=["actors", "animals"])
def test_the_folds_of_several_targets_are_those_of_the_dataset(
    group_by: grouping_scope.Actor | None,
) -> None:
    result = two_target_result()
    spec = MetricsSpec(per_fold=True, per_category=True)
    recorded = spec({"raw": result}, k=3, random_state=1, group_by=group_by)["raw"]
    folds = result.k_fold(3, group_by=group_by, random_state=1)
    of_folds = [
        MetricsSpec(per_category=True)({"raw": result.with_selection(test.actors)})
        for _, test in folds
    ]
    for level, metrics in recorded.items():
        assert metrics.per_fold == tuple(
            fold["raw"][level].overall for fold in of_folds
        )
