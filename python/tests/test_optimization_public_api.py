"""Smoke test for the ``vassi.optimization`` public API surface.

Verifies that every name listed in ``__all__`` is importable from the
top-level ``vassi.optimization`` package, and that callable / class
re-exports refer to the same objects as the underlying modules.
"""

from __future__ import annotations

import importlib
import pkgutil

import vassi.optimization as opt


def test_all_names_importable() -> None:
    """Every name in __all__ resolves to a real attribute."""
    for name in opt.__all__:
        assert hasattr(opt, name), f"vassi.optimization has no public export {name!r}"


def test_re_exports_are_identity() -> None:
    """Re-exports are the SAME object (not copies) as the underlying module symbol."""
    from vassi.containers.protocols import Classifier as _Classifier
    from vassi.optimization.experiment import (
        ExtractorFactory as _ExtractorFactory,
    )
    from vassi.optimization.experiment import (
        KFoldExperiment as _KFoldExperiment,
    )
    from vassi.optimization.params import ParameterSpace as _ParameterSpace
    from vassi.optimization.params import Params as _Params
    from vassi.optimization.pipeline import ParamsPipeline as _ParamsPipeline
    from vassi.optimization.search import (
        run_optuna_hyperparameter_search as _run,
    )

    assert opt.Classifier is _Classifier
    assert opt.ExtractorFactory is _ExtractorFactory
    assert opt.KFoldExperiment is _KFoldExperiment
    assert opt.Params is _Params
    assert opt.ParameterSpace is _ParameterSpace
    assert opt.ParamsPipeline is _ParamsPipeline
    assert opt.run_optuna_hyperparameter_search is _run


def test_all_is_sorted_and_unique() -> None:
    """``__all__`` is sorted and has no duplicates (catches merge mistakes)."""
    assert opt.__all__ == sorted(opt.__all__), (
        "vassi.optimization.__all__ is not sorted"
    )
    assert len(opt.__all__) == len(set(opt.__all__)), (
        "vassi.optimization.__all__ has duplicates"
    )


def test_no_internal_helpers_leaked() -> None:
    """No single-underscore name from any optimization submodule is in __all__.

    The private names are read from the submodules.
    """
    private: set[str] = set()
    for info in pkgutil.iter_modules(opt.__path__):
        mod = importlib.import_module(f"{opt.__name__}.{info.name}")
        private.update(
            name
            for name in vars(mod)
            if name.startswith("_") and not name.startswith("__")
        )

    leaked = private & set(opt.__all__)
    assert not leaked, f"private helpers leaked into __all__: {sorted(leaked)}"
