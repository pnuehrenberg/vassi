from __future__ import annotations


def test_dependency_subpackages() -> None:
    from vassi import (
        columnar_store,
        containers,
        postural_features,
        tabular_intervals,
        trajectory,
    )

    assert columnar_store is not None
    assert trajectory is not None
    assert tabular_intervals is not None
    assert postural_features is not None
    assert containers is not None


def test_columnar_store_types() -> None:
    from vassi.columnar_store import Schema
    from vassi.columnar_store.dtype import CategoricalDType
    from vassi.columnar_store.store import DataStore
    from vassi.columnar_store.view import CollectionView

    assert all(
        callable(t) for t in [Schema, CategoricalDType, DataStore, CollectionView]
    )


def test_trajectory_types() -> None:
    from vassi.trajectory.trajectory import TrajectoryView
    from vassi.trajectory.view import TimestampedView

    assert all(callable(t) for t in [TrajectoryView, TimestampedView])


def test_tabular_intervals_types() -> None:
    from vassi.tabular_intervals import IntervalTable, QuantizedIntervalTable

    assert all(callable(t) for t in [IntervalTable, QuantizedIntervalTable])


def test_postural_features_types() -> None:
    from vassi.postural_features.expressions.static import (
        StaticPoint,
        StaticScalar,
        StaticVector,
    )
    from vassi.postural_features.expressions.temporal import Point, Scalar, Vector
    from vassi.postural_features.kernel import Kernel, StaticKernel

    assert all(
        callable(t)
        for t in [
            Kernel,
            StaticKernel,
            Point,
            Vector,
            Scalar,
            StaticPoint,
            StaticVector,
            StaticScalar,
        ]
    )


def test_containers_multi_target_protocols() -> None:
    from vassi.containers.protocols import MultiTargetClassifier, MultiTargetSamplingFn

    assert all(callable(t) for t in [MultiTargetClassifier, MultiTargetSamplingFn])


def test_optimization_classifiers() -> None:
    from vassi.optimization import OneClassifierPerTarget, SharedTreesClassifier

    assert all(callable(t) for t in [OneClassifierPerTarget, SharedTreesClassifier])
