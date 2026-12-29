"""Smoke tests: all types importable from their sub-packages."""

from __future__ import annotations


def test_root_exports_category_config() -> None:
    from vassi.containers import CategoryConfig

    assert callable(CategoryConfig)


def test_individual_types() -> None:
    from vassi.containers.individual import (
        AnnotatedIndividual,
        AnnotatedPredictedIndividual,
        Individual,
        PredictedIndividual,
    )

    assert all(
        callable(t)
        for t in [
            Individual,
            AnnotatedIndividual,
            PredictedIndividual,
            AnnotatedPredictedIndividual,
        ]
    )


def test_dyad_types() -> None:
    from vassi.containers.dyad import (
        AnnotatedDyad,
        AnnotatedPredictedDyad,
        Dyad,
        PredictedDyad,
    )

    assert all(
        callable(t)
        for t in [
            Dyad,
            AnnotatedDyad,
            PredictedDyad,
            AnnotatedPredictedDyad,
        ]
    )


def test_group_types() -> None:
    from vassi.containers.group import (
        AnnotatedGroup,
        AnnotatedPredictedGroup,
        Group,
        GroupIterator,
        PredictedGroup,
    )

    assert all(
        callable(t)
        for t in [
            Group,
            AnnotatedGroup,
            PredictedGroup,
            AnnotatedPredictedGroup,
            GroupIterator,
        ]
    )


def test_dataset_types() -> None:
    from vassi.containers.dataset import (
        AnnotatedDataset,
        AnnotatedPredictedDataset,
        Dataset,
        DatasetIterator,
        PredictedDataset,
    )

    assert all(
        callable(t)
        for t in [
            Dataset,
            AnnotatedDataset,
            PredictedDataset,
            AnnotatedPredictedDataset,
            DatasetIterator,
        ]
    )


def test_multi_target_types() -> None:
    from vassi.containers.multi_target import (
        MultiTargetDataset,
        PredictedMultiTargetDataset,
    )

    assert callable(MultiTargetDataset)
    assert callable(PredictedMultiTargetDataset)


def test_sampling_types() -> None:
    from vassi.containers.sampling import DistanceMatrix, KernelExtractor, Sampler

    assert all(callable(t) for t in [Sampler, KernelExtractor, DistanceMatrix])


def test_scoring_functions() -> None:
    from vassi.containers.scoring import compute_balanced_weights, f1_score

    assert callable(compute_balanced_weights)
    assert callable(f1_score)


def test_scoping_types() -> None:
    from vassi.containers.scoping.interaction_scope import AnyDyad, ThisDyad
    from vassi.containers.scoping.selection_scope import (
        Actor as SelectionActor,
    )
    from vassi.containers.scoping.selection_scope import (
        SpecificActor,
    )
    from vassi.containers.scoping.source_scope import (
        Actor,
        Dyad,
        Global,
        Group,
        Recipient,
    )

    assert all(callable(t) for t in [Actor, Dyad, Global, Group, Recipient])
    assert all(callable(t) for t in [AnyDyad, ThisDyad])
    assert all(callable(t) for t in [SelectionActor, SpecificActor])
