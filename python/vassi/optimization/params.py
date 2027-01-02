"""Declare the parameters that a search can vary, and their possible values.

A hyperparameter search tries many sets of parameters, for example different
depths of the trees of a classifier, and evaluates each of them. One such set is
called a trial. The search space lists the parameters and the values that each
of them can take. `Optuna <https://optuna.org>`__, the library that runs the
search, suggests the values of each trial.

To declare a search space, write a subclass of
:class:`~vassi.optimization.Params` with one field per parameter. Its method
:meth:`~vassi.optimization.Params.define` gets a
:class:`~vassi.optimization.ParameterSpace` and calls one of the ``suggest_*``
methods for each field, with the name of the field and the choices or the range
of its values. :meth:`~vassi.optimization.Params.init_from` then builds an
instance. It takes the values from a running ``optuna.trial.Trial``. An
``optuna.trial.FrozenTrial`` or a flat :class:`dict` provides stored values, for
example those of the best trial.

To run the search, write a function that takes a trial, calls
:meth:`~vassi.optimization.Params.init_from` with it, runs your analysis with
these parameters and returns a score. Pass this function to the ``optimize``
method of an Optuna study, as in the example of
:meth:`~vassi.optimization.Params.from_study`. Optuna looks for the lowest
score, unless you create the study with ``direction="maximize"``. For a behavior
classification, use
:func:`~vassi.optimization.run_optuna_hyperparameter_search` instead.

Some parameters are needed only if another one has a certain value. The size of
a smoothing window, for example, does not matter if smoothing is turned off.
Declare such a parameter in a branch, which is opened with a
:class:`~vassi.optimization.Condition`. Its name in the search then starts with
the name and the value of the parameter that it depends on, as in
``use_smoothing-True-window_size``. The same field name in two branches gives
two separate parameters of the search. To store the value from a branch in a
field, call :meth:`~vassi.optimization.ParameterSpace.assign`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from types import TracebackType
from typing import Self, cast, dataclass_transform, final, override

import optuna
import yaml
from optuna.study import StudyDirection
from optuna.trial import FrozenTrial, TrialState

from vassi.optimization._given_settings import GivenSettings
from vassi.optimization._messages import noted
from vassi.optimization._paths import file_path

# A running Trial suggests new values. A FrozenTrial and a plain dict provide
# stored ones, for example those of the best trial or of a YAML summary.
# GivenSettings provide values that are checked against the space.
type _Source = (
    optuna.trial.Trial | optuna.trial.FrozenTrial | dict[str, object] | GivenSettings
)


@dataclass_transform(kw_only_default=True, frozen_default=True)
@dataclass(kw_only=True, frozen=True)
class Params(ABC):
    """Abstract base class for a set of parameters that a search can vary.

    Write a subclass with one field per parameter, and implement
    :meth:`~vassi.optimization.Params.define`, which declares the choices or the
    range of each field. The subclass becomes a dataclass without a decorator.
    Its constructor takes the fields as keyword arguments, and type checkers
    recognize it. The fields of an instance cannot be changed.

    :meth:`~vassi.optimization.Params.init_from` builds an instance with the
    values of a running trial, of a frozen trial or of a flat dict.

    Example:
        >>> from vassi.optimization import ParameterSpace, Params
        >>> class SmoothingParams(Params):
        ...     window_size: int
        ...     metric: str
        ...     @classmethod
        ...     def define(cls, space: ParameterSpace) -> None:
        ...         _ = space.suggest_int("window_size", 3, 31, step=2)
        ...         _ = space.suggest_categorical("metric", ["mean", "median"])
        >>> params = SmoothingParams.init_from(
        ...     {"window_size": 11, "metric": "mean"}
        ... )
        >>> params.window_size
        11
    """

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        _ = dataclass(kw_only=True, frozen=True)(cls)

    @classmethod
    @abstractmethod
    def define(cls, space: ParameterSpace) -> None:
        """Declare how each field of this class gets its value.

        :meth:`~vassi.optimization.Params.init_from` calls this method with a
        space that records the values. Call one ``suggest_*`` method for each
        field, with the name of the field as the parameter name. For a field
        that is computed and not suggested, call
        :meth:`~vassi.optimization.ParameterSpace.assign`.

        Each ``suggest_*`` call also returns the value, as a
        :class:`~vassi.optimization.Suggestion`. You need it to open a branch or
        to compute another field. The examples assign it to ``_`` if they do not
        use it.

        Args:
            space: The space to declare the fields on. It records one value per
                suggested field.

        Example:
            >>> from vassi.optimization import ParameterSpace, Params
            >>> class SmoothingParams(Params):
            ...     window_size: int
            ...     @classmethod
            ...     def define(cls, space: ParameterSpace) -> None:
            ...         _ = space.suggest_int("window_size", 3, 31, step=2)
            >>> SmoothingParams.init_from({"window_size": 7}).window_size
            7
        """

    @classmethod
    def init_from(cls, source: ParameterSpace | _Source) -> Self:
        """Build an instance with the values from ``source``.

        Args:
            source: Where the values come from. An ``optuna.trial.Trial``
                suggests new values. An ``optuna.trial.FrozenTrial`` or a flat
                ``{parameter_name: value}`` :class:`dict` provides stored
                values, which are not checked against the choices or the range
                of the space. To build a nested parameter set in the
                :meth:`~vassi.optimization.Params.define` of another class, pass
                a :class:`~vassi.optimization.ParameterSpace`.

        Returns:
            An instance of this class with the values as its fields.

        Raises:
            KeyError: If ``source`` provides stored values and does not have a
                parameter that the space asks for. This happens if the search
                space was changed after the run.
            TypeError: If ``source`` is not a trial, a frozen trial, a flat dict
                or a parameter space.
            TypeError: If a value was recorded under a name that is not a field
                of this class, or if a field without a default did not get a
                value. An inactive :class:`~vassi.optimization.ParameterSpace`
                as ``source`` does not provide any values.

        Example:
            >>> from vassi.optimization import ParameterSpace, Params
            >>> class SmoothingParams(Params):
            ...     window_size: int
            ...     @classmethod
            ...     def define(cls, space: ParameterSpace) -> None:
            ...         _ = space.suggest_int("window_size", 3, 31, step=2)
            >>> SmoothingParams.init_from({"window_size": 7}).window_size
            7
        """
        space = (
            source
            if isinstance(source, ParameterSpace)
            else ParameterSpace(source=source)
        )
        configurator = space.configure(cls)
        with configurator as sp:
            cls.define(sp)
        return configurator.instance

    @classmethod
    def from_study(cls, study: optuna.Study) -> Self:
        """Build an instance from the best trial of an Optuna study.

        The result is the same as that of
        :meth:`~vassi.optimization.Params.init_from` with the best trial of the
        study. Pass the study object of the search, or load a stored study with
        ``optuna.load_study``.

        Args:
            study: A study with a single objective and at least one completed
                trial.

        Returns:
            An instance of this class with the parameters of the best trial.

        Raises:
            ValueError: If the study does not have a completed trial.
            RuntimeError: If the study optimizes several objectives. Such a
                study does not have a single best trial.
            KeyError: If the best trial does not have a parameter that the space
                of this class asks for. This happens if the search space was
                changed after the run.

        Example:
            >>> import optuna
            >>> from vassi.optimization import ParameterSpace, Params
            >>> class SmoothingParams(Params):
            ...     window_size: int
            ...     @classmethod
            ...     def define(cls, space: ParameterSpace) -> None:
            ...         _ = space.suggest_int("window_size", 3, 31, step=2)
            >>> def objective(trial):
            ...     return float(SmoothingParams.init_from(trial).window_size)
            >>> study = optuna.create_study()
            >>> study.optimize(objective, n_trials=3)
            >>> 3 <= SmoothingParams.from_study(study).window_size <= 31
            True
        """
        return cls.init_from(study.best_trial)

    @classmethod
    def from_best_trials(cls, study: optuna.Study, num_trials: int) -> dict[str, Self]:
        """Build an instance from each of the best trials of an Optuna study.

        The names in the result, such as ``"trial 29"``, contain the number of the
        trial. After a search, pass the result to
        :func:`~vassi.optimization.compare_settings` together with the parameters
        that you use now, as in ``{"present": present, **best}``.

        Args:
            study: A study with a single objective and at least one completed
                trial.
            num_trials: Number of trials to return. Of several trials with the same
                parameters, only the best one counts.

        Returns:
            The parameters of the best completed trials by name, the best trial
            first. Of trials with the same value, the earlier one comes first. The
            result is shorter than ``num_trials`` if the study does not have as many
            completed trials with different parameters.

        Raises:
            ValueError: If ``num_trials`` is below 1.
            ValueError: If the study does not have a completed trial.
            RuntimeError: If the study optimizes several objectives.
            KeyError: If one of the trials to return does not have a parameter that
                the space of this class asks for. This happens if the search space
                was changed after the run.

        Example:
            >>> import optuna
            >>> from vassi.optimization import ParamsSmoothing
            >>> study = optuna.create_study(direction="maximize")
            >>> for window_size in (7, 11, 9):
            ...     study.enqueue_trial({"window_size": window_size})
            >>> def objective(trial):
            ...     return ParamsSmoothing.init_from(trial).window_size
            >>> study.optimize(objective, n_trials=3)
            >>> best = ParamsSmoothing.from_best_trials(study, 2)
            >>> {name: params.window_size for name, params in best.items()}
            {'trial 1': 11, 'trial 2': 9}
        """
        if num_trials < 1:
            msg = f"num_trials is {num_trials}. Pass a number of at least 1."
            raise ValueError(msg)
        maximize = study.direction == StudyDirection.MAXIMIZE
        completed = study.get_trials(deepcopy=False, states=[TrialState.COMPLETE])
        if not completed:
            msg = f"study {study.study_name!r} does not have a completed trial."
            raise ValueError(msg)
        # The sort keeps the order of trials with the same value.
        ranked = sorted(
            completed, key=lambda trial: cast(float, trial.value), reverse=maximize
        )
        best: list[FrozenTrial] = []
        for trial in ranked:
            if len(best) < num_trials and trial.params not in [t.params for t in best]:
                best.append(trial)
        settings: dict[str, Self] = {}
        for trial in best:
            name = f"trial {trial.number}"
            with noted(f"raised for {name}"):
                settings[name] = cls.init_from(trial)
        return settings

    @classmethod
    def from_summary(cls, path: Path | str) -> Self:
        """Build an instance from the YAML summary of a finished search.

        :func:`~vassi.optimization.summarize_study` writes this file. It
        contains one flat mapping with the number of the best trial under
        ``trial``, its value under ``value``, each parameter of this trial under
        its name, and the user attributes of the study.
        :meth:`~vassi.optimization.Params.init_from` takes the parameters of
        this class from the mapping and ignores the other entries. The study
        itself is not needed.

        Args:
            path: Path to the YAML summary file.

        Returns:
            An instance of this class with the parameters of the best trial.

        Raises:
            FileNotFoundError: If ``path`` is an empty string or does not exist.
            OSError: If ``path`` cannot be opened.
            yaml.YAMLError: If the file is not valid YAML.
            KeyError: If the summary does not have a parameter that the space of
                this class asks for. This happens if the summary comes from
                another search space, or from a study without a completed trial.

        Example:
            >>> from pathlib import Path
            >>> from tempfile import TemporaryDirectory
            >>> from vassi.optimization import ParameterSpace, Params
            >>> class SmoothingParams(Params):
            ...     window_size: int
            ...     @classmethod
            ...     def define(cls, space: ParameterSpace) -> None:
            ...         _ = space.suggest_int("window_size", 3, 31, step=2)
            >>> with TemporaryDirectory() as directory:
            ...     summary = Path(directory) / "summary.yaml"
            ...     _ = summary.write_text("trial: 7\\nvalue: 0.81\\nwindow_size: 11")
            ...     SmoothingParams.from_summary(summary).window_size
            11
        """
        with file_path("path", path).open(encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        return cls.init_from(data)

    def to_dict(self) -> dict[str, object]:
        """Return the values of the fields as a plain dict.

        A field that is itself a :class:`~vassi.optimization.Params` is
        converted to a dict too. Parameter sets in a container are returned
        unchanged, for example those in the mapping by category of
        :class:`~vassi.optimization.ParamsPipeline`.

        Returns:
            One entry per field, with the field name as the key.

        Example:
            >>> from vassi.optimization import ParameterSpace, Params
            >>> class SmoothingParams(Params):
            ...     window_size: int
            ...     @classmethod
            ...     def define(cls, space: ParameterSpace) -> None:
            ...         _ = space.suggest_int("window_size", 3, 31, step=2)
            >>> SmoothingParams.init_from({"window_size": 7}).to_dict()
            {'window_size': 7}
        """
        out: dict[str, object] = {}
        for f in fields(self):
            value = getattr(self, f.name)
            out[f.name] = value.to_dict() if isinstance(value, Params) else value
        return out


@final
class Condition:
    """Branch of a search space that depends on a suggested value.

    :meth:`~vassi.optimization.Suggestion.matches` and
    :meth:`~vassi.optimization.Suggestion.choice` return a condition. Use it in
    a ``with`` statement to open a sub-space for the parameters of the branch.
    The name of the sub-space contains the compared value, and the same field
    name gives a different parameter in each branch.

    A condition from :meth:`~vassi.optimization.Suggestion.matches` is true if
    the two values are equal, and one from
    :meth:`~vassi.optimization.Suggestion.choice` is always true. The sub-space
    is active if the condition is true and the space around it is active. On an
    inactive sub-space, every suggestion has the value ``None``, and the trial
    does not get a parameter for it. The body of the ``with`` block runs in both
    cases. To run code only in the branch, test the condition in an ``if``
    statement, or the boolean suggestion as in the example.

    Example:
        >>> from vassi.optimization import ParameterSpace, Params
        >>> class Outer(Params):
        ...     use_smoothing: bool
        ...     window_size: int | None = None
        ...     @classmethod
        ...     def define(cls, space: ParameterSpace) -> None:
        ...         use_smoothing = space.suggest_bool("use_smoothing")
        ...         with use_smoothing.matches(True) as branch:
        ...             if use_smoothing:
        ...                 space.assign(
        ...                     "window_size",
        ...                     branch.suggest_int("window_size", 3, 31, step=2).value,
        ...                 )
        >>> Outer.init_from({"use_smoothing": False}).window_size is None
        True
    """

    def __init__(
        self,
        is_match: bool,
        parent_space: ParameterSpace,
        name: str,
        value_suffix: str,
    ):
        self._is_match: bool = is_match
        self._parent_space: ParameterSpace = parent_space
        self._name: str = name
        self._value_suffix: str = str(value_suffix)

    def __bool__(self) -> bool:
        return self._is_match

    def __enter__(self) -> ParameterSpace:
        active = self._parent_space.is_active and self._is_match
        child_name = f"{self._name}{self._parent_space.delimiter}{self._value_suffix}"
        return self._parent_space.register_subspace(child_name, active=active)

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        return None


class Suggestion:
    """One suggested value, with the space and the parameter name it belongs to.

    The ``suggest_*`` methods of :class:`~vassi.optimization.ParameterSpace`
    return it. A suggestion is equal to its value and has the same hash.
    :class:`str`, :class:`int`, :class:`float` and :class:`bool` return the
    value in that type.

    :class:`int` and :class:`float` raise :exc:`TypeError` if the value has a
    different type, usually because the field was declared with the wrong
    ``suggest_*`` method. :class:`float` also accepts an integer, and a stored
    ``0`` becomes ``0.0``. Neither of them accepts a :class:`bool`.

    On an inactive sub-space the value is ``None``. The suggestion is then false
    in an ``if`` statement, every condition from
    :meth:`~vassi.optimization.Suggestion.matches` is false, and :class:`int`
    and :class:`float` raise :exc:`TypeError`.

    Example:
        >>> from vassi.optimization import ParameterSpace
        >>> space = ParameterSpace(source={"window_size": 11})
        >>> window_size = space.suggest_int("window_size", 3, 31, step=2)
        >>> int(window_size)
        11
        >>> window_size == 11
        True
    """

    def __init__(self, value: object, space: ParameterSpace, name: str):
        self._value: object = value
        self._space: ParameterSpace = space
        self._name: str = name

    @property
    def value(self) -> object:
        """The suggested value, or ``None`` on an inactive sub-space."""
        return self._value

    def matches(self, other: object) -> Condition:
        """Open a branch for the case that the suggested value equals ``other``.

        Args:
            other: Value to compare the suggested value with.

        Returns:
            A :class:`~vassi.optimization.Condition` that is true if the two
            values are equal. In a ``with`` statement, it opens a sub-space
            named after ``other``. On an inactive sub-space, the condition is
            always false, also if ``other`` is ``None``.

        Example:
            >>> from vassi.optimization import ParameterSpace
            >>> space = ParameterSpace(source={"metric": "median"})
            >>> metric = space.suggest_categorical("metric", ["mean", "median"])
            >>> bool(metric.matches("mean"))
            False
        """
        # On an inactive space, the value is None without a suggestion.
        is_match = self._space.is_active and bool(self._value == other)
        return Condition(is_match, self._space, self._name, value_suffix=str(other))

    def choice(self) -> Condition:
        """Open a branch named after the suggested value.

        The condition from :meth:`~vassi.optimization.Suggestion.matches` is
        true for one value only. This one is true for every value, and the name
        of the sub-space changes with the value. Each choice then has separate
        parameters in the search.

        Returns:
            A :class:`~vassi.optimization.Condition` that is always true. In a
            ``with`` statement, it opens a sub-space named after the suggested
            value.

        Example:
            >>> from vassi.optimization import ParameterSpace
            >>> space = ParameterSpace(
            ...     source={"metric": "median", "metric-median-window_size": 7}
            ... )
            >>> metric = space.suggest_categorical("metric", ["mean", "median"])
            >>> with metric.choice() as branch:
            ...     int(branch.suggest_int("window_size", 3, 31, step=2))
            7
        """
        return Condition(True, self._space, self._name, value_suffix=str(self._value))

    @override
    def __eq__(self, other: object) -> bool:
        return self._value == other

    @override
    def __ne__(self, other: object) -> bool:
        return self._value != other

    @override
    def __hash__(self) -> int:
        return hash(self._value)

    @override
    def __str__(self) -> str:
        return str(self._value)

    def __int__(self) -> int:
        value = self._value
        if isinstance(value, bool) or not isinstance(value, int):
            type_name = type(value).__name__
            msg = (
                f"Suggestion value for {self._name!r} is {type_name},"
                f" not int (value={value!r})"
            )
            raise TypeError(msg)
        return int(value)

    def __float__(self) -> float:
        value = self._value
        if isinstance(value, bool) or not isinstance(value, int | float):
            type_name = type(value).__name__
            msg = (
                f"Suggestion value for {self._name!r} is {type_name},"
                f" not float (value={value!r})"
            )
            raise TypeError(msg)
        return float(value)

    def __bool__(self) -> bool:
        return bool(self._value)


@final
class BooleanSuggestion(Suggestion):
    """Suggested boolean that you can use directly in a ``with`` statement.

    ``with suggestion as branch:`` is short for
    ``with suggestion.matches(True) as branch:``. The sub-space is active only
    if the suggested value is ``True``, and the parameters in it are chosen only
    in that case.

    Example:
        >>> from vassi.optimization import ParameterSpace
        >>> space = ParameterSpace(
        ...     source={"use_smoothing": True, "use_smoothing-True-window_size": 7}
        ... )
        >>> use_smoothing = space.suggest_bool("use_smoothing")
        >>> with use_smoothing as branch:
        ...     int(branch.suggest_int("window_size", 3, 31, step=2))
        7
    """

    def __enter__(self) -> ParameterSpace:
        return self.matches(True).__enter__()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        return None


def _record_field(recorded: dict[str, object], name: str, value: object) -> None:
    """Record the value of a field, unless it already has a different one.

    Raises:
        ValueError: If the field already has a different value.
    """
    if name in recorded:
        existing = recorded[name]
        try:
            agrees = existing is value or bool(existing == value)
        except (TypeError, ValueError):
            # Two arrays are compared element by element, and the result
            # cannot be converted to one bool. They count as different.
            agrees = False
        if not agrees:
            msg = (
                f"Conflicting values for {name!r}: {existing!r} is already"
                f" recorded, and {value!r} cannot replace it"
            )
            raise ValueError(msg)
    recorded[name] = value


@final
class Configurator[T]:
    """Context manager that records suggested values and builds an object from them.

    :meth:`~vassi.optimization.ParameterSpace.configure` returns it. In a
    ``with`` statement, it provides a space that records the value of every
    ``suggest_*`` call. At the end of the block, the target class is called with
    the recorded values, unless the block raised an exception.
    :attr:`~vassi.optimization.Configurator.instance` is the result. Reading it
    before the end of the block, or after an exception in the block, raises
    :exc:`ValueError`.

    If the recorded names do not match the fields of the target class, the end
    of the block raises :exc:`TypeError`.

    Example:
        >>> from vassi.optimization import ParameterSpace, Params
        >>> class SmoothingParams(Params):
        ...     window_size: int
        ...     @classmethod
        ...     def define(cls, space: ParameterSpace) -> None:
        ...         _ = space.suggest_int("window_size", 3, 31, step=2)
        >>> configurator = ParameterSpace(
        ...     source={"window_size": 7}
        ... ).configure(SmoothingParams)
        >>> with configurator as space:
        ...     SmoothingParams.define(space)
        >>> configurator.instance.window_size
        7
    """

    def __init__(self, space: ParameterSpace, output_type: type[T]):
        self._space: ParameterSpace = space
        self._output_type: type[T] = output_type
        self._buffer: dict[str, object] = {}
        self._instance: T | None = None

    def __enter__(self) -> ParameterSpace:
        return self._space.clone_with_buffer(self._buffer)

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if exc_type is not None:
            return
        try:
            self._instance = self._output_type(**self._buffer)
        except TypeError as e:
            raise TypeError(
                f"Failed to instantiate {self._output_type.__name__}: {e}"
            ) from e

    @property
    def instance(self) -> T:
        """The object that was built, available after the end of the ``with`` block."""
        if self._instance is None:
            target = self._output_type.__name__
            msg = (
                f"there is no instance of {target} yet. The block"
                " 'with configurator as space: ...' builds it at its end, unless it"
                " raises an exception. Read instance after the block."
            )
            raise ValueError(msg)
        return self._instance


@final
class ParameterSpace:
    """The object on which the parameters of a search space are declared.

    A space takes its values from one source. An ``optuna.trial.Trial`` suggests
    new values, and an ``optuna.trial.FrozenTrial`` or a flat :class:`dict`
    provides stored ones. A sub-space has the same source and adds a prefix to
    its parameter names. The same field name can therefore occur in several
    branches.

    A sub-space can be inactive. Every ``suggest_*`` call on an inactive space
    returns a suggestion with the value ``None``. The call does not read a
    parameter from the source and does not record one.

    Example:
        >>> from vassi.optimization import ParameterSpace
        >>> space = ParameterSpace(source={"smoothing-window_size": 7})
        >>> branch = space.subspace("smoothing")
        >>> int(branch.suggest_int("window_size", 3, 31, step=2))
        7
    """

    def __init__(
        self,
        *,
        source: _Source,
        prefix: str = "",
        delimiter: str = "-",
        active: bool = True,
        params_buffer: dict[str, object] | None = None,
        _records_suggestions: bool = True,
    ):
        """Create a space that takes its values from ``source``.

        Args:
            source: Where the values come from. An ``optuna.trial.Trial``
                suggests new values. An ``optuna.trial.FrozenTrial`` or a flat
                ``{parameter_name: value}`` dict provides stored values.
            prefix: Start of all parameter names of this space. Defaults to
                ``""``, which leaves the field names unchanged.
            delimiter: Text between the prefix, the name of a sub-space and the
                field name in a parameter name. Defaults to ``"-"``.
            active: When ``False``, every ``suggest_*`` call returns a
                suggestion with the value ``None`` and does not record it.
                Defaults to ``True``.
            params_buffer: Mapping in which a
                :class:`~vassi.optimization.Configurator` collects the values of
                the fields. All sub-spaces of this space use the same mapping,
                and an assignment on any of them sets a field of the same
                parameter set. Defaults to ``None``. Suggested values are then
                not recorded, and
                :meth:`~vassi.optimization.ParameterSpace.assign` raises
                :exc:`ValueError`.
        """
        self._source: _Source = source
        self._prefix: str = prefix
        self._delimiter: str = delimiter
        self._active: bool = active
        self._params_buffer: dict[str, object] | None = params_buffer
        self._records_suggestions: bool = _records_suggestions

        self._sampled_params: dict[str, object] | None = None
        if isinstance(source, dict):
            self._sampled_params = source
        elif isinstance(source, optuna.trial.FrozenTrial):
            self._sampled_params = source.params

    @property
    def is_active(self) -> bool:
        """Whether a suggestion on this space gets a value from the source."""
        return self._active

    @property
    def delimiter(self) -> str:
        """Text between the prefix, the name of a sub-space and the field name."""
        return self._delimiter

    def configure[T](self, output_type: type[T]) -> Configurator[T]:
        """Return a configurator that builds an ``output_type`` from this space.

        Args:
            output_type: Class to build, usually a subclass of
                :class:`~vassi.optimization.Params`.

        Returns:
            A :class:`~vassi.optimization.Configurator`. In a ``with``
            statement, it provides a copy of this space that records the
            suggested values.

        Example:
            >>> from vassi.optimization import ParameterSpace, Params
            >>> class SmoothingParams(Params):
            ...     window_size: int
            ...     @classmethod
            ...     def define(cls, space: ParameterSpace) -> None:
            ...         _ = space.suggest_int("window_size", 3, 31, step=2)
            >>> configurator = ParameterSpace(
            ...     source={"window_size": 7}
            ... ).configure(SmoothingParams)
            >>> with configurator as space:
            ...     SmoothingParams.define(space)
            >>> configurator.instance.window_size
            7
        """
        return Configurator(self, output_type)

    def assign(self, name: str, value: object) -> None:
        """Set the field ``name`` to ``value`` without a suggestion.

        Use this method for a computed field, such as a nested parameter set
        from :meth:`~vassi.optimization.Params.init_from` or a mapping by
        category, and for a value that is fixed in this run.

        You can call it on the space that
        :meth:`~vassi.optimization.Params.define` gets and on every sub-space
        from :meth:`~vassi.optimization.ParameterSpace.subspace` or from a
        :class:`~vassi.optimization.Condition`. The call sets a field of the
        same parameter set in all cases. This is different for suggestions. A
        ``suggest_*`` call on a sub-space gives a value to a parameter with a
        prefix, which is not a field. Assign the value to a field if the
        parameter set needs it.

        Args:
            name: Name of the field in the parameter class.
            value: Value for the field.

        Raises:
            ValueError: If this space does not build a parameter set. This
                happens if you create a space and call
                :meth:`~vassi.optimization.Params.define` on it yourself. Call
                :meth:`~vassi.optimization.Params.init_from` instead.
            ValueError: If the field already has a different value, from an
                earlier assignment or from a ``suggest_*`` call on the same
                space. The same value can be assigned again. An array with
                several elements counts as the same value only if it is the same
                object. Use a separate field for a value that is derived from
                another field.

        Example:
            >>> from vassi.optimization import ParameterSpace, Params
            >>> class Outer(Params):
            ...     window_size: int
            ...     label: str
            ...     @classmethod
            ...     def define(cls, space: ParameterSpace) -> None:
            ...         _ = space.suggest_int("window_size", 3, 31, step=2)
            ...         space.assign("label", "fixed")
            >>> Outer.init_from({"window_size": 7}).label
            'fixed'

        Warning:
            An assignment on an inactive sub-space is ignored, and neither of
            the errors above is raised. The body of a ``with`` block also runs
            if its branch is not taken. Inside a branch, assign only values that
            belong to it. A field that does not get a value keeps its default.
            Without a default, building the parameter set raises
            :exc:`TypeError`.
        """
        if not self._active:
            return
        if self._params_buffer is None:
            msg = (
                f"cannot set the field {name!r}, because this space does not build"
                " a parameter set. Call init_from of your Params class, which calls"
                " define with a space that does."
            )
            raise ValueError(msg)
        _record_field(self._params_buffer, name, value)

    def subspace(self, name: str, *, active: bool = True) -> ParameterSpace:
        """Open a sub-space with a name.

        The sub-space is active only if this space is active too.

        Args:
            name: Text that is added to the prefix of this space.
            active: When ``False``, the sub-space is inactive even if this space
                is active. Defaults to ``True``.

        Returns:
            A sub-space. Its parameter names start with the prefix of this space
            and ``name``.

        Example:
            >>> from vassi.optimization import ParameterSpace
            >>> space = ParameterSpace(source={"smoothing-window_size": 7})
            >>> branch = space.subspace("smoothing")
            >>> int(branch.suggest_int("window_size", 3, 31, step=2))
            7
        """
        return self.register_subspace(name, active=self.is_active and active)

    def register_subspace(self, name: str, *, active: bool) -> ParameterSpace:
        """Open a sub-space with a name and set whether it is active.

        :meth:`~vassi.optimization.ParameterSpace.subspace` also takes into
        account whether this space is active. This method uses only ``active``.
        Call it if your code has already determined whether the branch is taken.

        Args:
            name: Text that is added to the prefix of this space.
            active: Whether the sub-space is active.

        Returns:
            A sub-space. Its parameter names start with the prefix of this space
            and ``name``.

        Example:
            >>> from vassi.optimization import ParameterSpace
            >>> space = ParameterSpace(source={"a-x": 1}, active=False)
            >>> space.subspace("a").is_active
            False
            >>> space.register_subspace("a", active=True).is_active
            True
        """
        full_prefix = f"{self._prefix}{self._delimiter}{name}" if self._prefix else name
        return ParameterSpace(
            source=self._source,
            prefix=full_prefix,
            delimiter=self._delimiter,
            active=active,
            params_buffer=self._params_buffer,
            # The parameter names of a sub-space have a prefix and are not
            # fields of the set that is being built. A sub-space therefore does
            # not record its suggestions. assign() sets a field to such a value.
            _records_suggestions=False,
        )

    def clone_with_buffer(self, buffer: dict[str, object]) -> ParameterSpace:
        """Copy this space and record the suggested values in ``buffer``.

        Args:
            buffer: Mapping that gets one entry per suggested field. The key is
                the field name without the prefix. Pass a new mapping for each
                trial. A suggestion raises :exc:`ValueError` if the mapping
                already has a different value for its field.

        Returns:
            A copy of this space with the same source and prefix, which is
            active if this space is. Its ``suggest_*`` calls also write the
            value to ``buffer``.

        Example:
            >>> from vassi.optimization import ParameterSpace
            >>> buffer = {}
            >>> space = ParameterSpace(source={"window_size": 7})
            >>> _ = space.clone_with_buffer(buffer).suggest_int(
            ...     "window_size", 3, 31, step=2
            ... )
            >>> buffer
            {'window_size': 7}
        """
        return ParameterSpace(
            source=self._source,
            prefix=self._prefix,
            delimiter=self._delimiter,
            active=self._active,
            params_buffer=buffer,
        )

    def _qualified_name(self, name: str) -> str:
        return f"{self._prefix}{self._delimiter}{name}" if self._prefix else name

    def _stored_or_suggested(
        self,
        full_name: str,
        suggest: Callable[[optuna.trial.Trial | GivenSettings], object],
    ) -> object:
        """Return the stored value of a parameter, or a new one from the trial."""
        if self._sampled_params is not None:
            if full_name not in self._sampled_params:
                raise KeyError(f"Missing parameter in source: {full_name}")
            return self._sampled_params[full_name]
        if not isinstance(self._source, optuna.trial.Trial | GivenSettings):
            msg = (
                "source must be an optuna.trial.Trial, an optuna.trial.FrozenTrial"
                f" or a dict, got {type(self._source).__name__}"
            )
            raise TypeError(msg)
        return suggest(self._source)

    def _suggest_generic(
        self, method: str, name: str, *args: object, **kwargs: object
    ) -> Suggestion:
        full_name = self._qualified_name(name)
        if not self._active:
            return Suggestion(None, self, name)

        value = self._stored_or_suggested(
            full_name, lambda trial: getattr(trial, method)(full_name, *args, **kwargs)
        )

        if self._params_buffer is not None and self._records_suggestions:
            _record_field(self._params_buffer, name, value)
        return Suggestion(value, self, name)

    def suggest_categorical(self, name: str, choices: Sequence[object]) -> Suggestion:
        """Suggest one of the values in ``choices``.

        Args:
            name: Name of the field. If this space has a prefix, the parameter
                name starts with it.
            choices: The values to choose from.

        Returns:
            A :class:`~vassi.optimization.Suggestion` with the chosen value, or
            with ``None`` on an inactive space.

        Raises:
            ValueError: If :meth:`~vassi.optimization.ParameterSpace.assign`
                already set the field to a different value.
            KeyError: If this space provides stored values and does not have one
                for this parameter name.
            TypeError: If the source of this space is not a trial, a frozen
                trial or a dict.

        Example:
            >>> from vassi.optimization import ParameterSpace
            >>> space = ParameterSpace(source={"metric": "median"})
            >>> str(space.suggest_categorical("metric", ["mean", "median"]))
            'median'
        """
        return self._suggest_generic("suggest_categorical", name, choices)

    def suggest_int(self, name: str, low: int, high: int, step: int = 1) -> Suggestion:
        """Suggest an integer in ``[low, high]``.

        Args:
            name: Name of the field. If this space has a prefix, the parameter
                name starts with it.
            low: Smallest value that can be suggested.
            high: Upper end of the range. It can be suggested if a whole number
                of steps leads from ``low`` to it. Otherwise the last step below
                it is the largest value, and Optuna gives a warning.
            step: Distance between two neighboring values. Defaults to ``1``.
                For a window size, which has to be odd, use an odd ``low`` and a
                step of ``2``.

        Returns:
            A :class:`~vassi.optimization.Suggestion` with the suggested
            integer, or with ``None`` on an inactive space.

        Raises:
            ValueError: If the source is a running trial and ``low`` is above
                ``high``, or ``step`` is not above 0.
            ValueError: If :meth:`~vassi.optimization.ParameterSpace.assign`
                already set the field to a different value.
            KeyError: If this space provides stored values and does not have one
                for this parameter name.
            TypeError: If the source of this space is not a trial, a frozen
                trial or a dict.

        Example:
            >>> from vassi.optimization import ParameterSpace
            >>> space = ParameterSpace(source={"window_size": 7})
            >>> int(space.suggest_int("window_size", 3, 31, step=2))
            7
        """
        return self._suggest_generic("suggest_int", name, low, high, step=step)

    def suggest_float(
        self,
        name: str,
        low: float,
        high: float,
        step: float | None = None,
        *,
        log: bool = False,
    ) -> Suggestion:
        """Suggest a float in ``[low, high]``.

        Args:
            name: Name of the field. If this space has a prefix, the parameter
                name starts with it.
            low: Lower end of the range.
            high: Upper end of the range. With a ``step``, it can be suggested
                if a whole number of steps leads from ``low`` to it. Otherwise
                the last step below it is the largest value, and Optuna gives a
                warning.
            step: Distance between two neighboring values. Defaults to ``None``,
                which allows every value in the range. Cannot be combined with
                ``log``.
            log: When ``True``, choose the value on a logarithmic scale. Use it
                for a range that covers several orders of magnitude, for example for
                a learning rate. ``low`` has to be above 0. Defaults to ``False``.
                Cannot be combined with ``step``.

        Returns:
            A :class:`~vassi.optimization.Suggestion` with the suggested float,
            or with ``None`` on an inactive space.

        Raises:
            ValueError: If the source is a running trial and ``low`` is above
                ``high``, ``step`` is not above 0, ``step`` and ``log`` are both
                set, or ``log`` is set and ``low`` is not above 0.
            ValueError: If :meth:`~vassi.optimization.ParameterSpace.assign`
                already set the field to a different value.
            KeyError: If this space provides stored values and does not have one
                for this parameter name.
            TypeError: If the source of this space is not a trial, a frozen
                trial or a dict.

        Example:
            >>> from vassi.optimization import ParameterSpace
            >>> space = ParameterSpace(source={"threshold": 0.75})
            >>> float(space.suggest_float("threshold", 0.0, 1.0))
            0.75
        """
        # Optuna raises the error if both step and log are set.
        return self._suggest_generic(
            "suggest_float", name, low, high, step=step, log=log
        )

    def suggest_bool(self, name: str) -> BooleanSuggestion:
        """Suggest ``True`` or ``False``.

        Args:
            name: Name of the field. If this space has a prefix, the parameter
                name starts with it.

        Returns:
            A :class:`~vassi.optimization.BooleanSuggestion` with the chosen
            value, or with ``None`` on an inactive space. In a ``with``
            statement, it opens the branch for the value ``True``.

        Raises:
            ValueError: If :meth:`~vassi.optimization.ParameterSpace.assign`
                already set the field to a different value.
            KeyError: If this space provides stored values and does not have one
                for this parameter name.
            TypeError: If the source of this space is not a trial, a frozen
                trial or a dict.

        Example:
            >>> from vassi.optimization import ParameterSpace
            >>> space = ParameterSpace(source={"use_smoothing": True})
            >>> bool(space.suggest_bool("use_smoothing"))
            True
        """
        full_name = self._qualified_name(name)
        if not self._active:
            return BooleanSuggestion(None, self, name)

        value = self._stored_or_suggested(
            full_name,
            lambda trial: trial.suggest_categorical(full_name, [True, False]),
        )

        if (
            self._params_buffer is not None
            and self._records_suggestions
            and value is not None
        ):
            _record_field(self._params_buffer, name, value)
        return BooleanSuggestion(value, self, name)


def draws_from_ranges(space: ParameterSpace) -> bool:
    """Whether the values of ``space`` come from the ranges that are declared on it.

    An inactive space does not have values, and stored values can be outside the
    ranges.
    """
    stored = space._sampled_params  # pyright: ignore[reportPrivateUsage]
    return space.is_active and stored is None
