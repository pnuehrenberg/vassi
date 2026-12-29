"""Settings of a trial that a caller chose, as a source of parameters."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from optuna.distributions import (
    BaseDistribution,
    CategoricalDistribution,
    FloatDistribution,
    IntDistribution,
)
from optuna.trial import create_trial


class GivenSettings:
    """A source of parameters that checks each value against its range.

    It has the ``suggest_*`` methods of an ``optuna.trial.Trial``.

    Attributes:
        given: Name of the settings, the first words of an error message.
        advice: Last sentences of an error message.
        used: The checked values of the parameters that the space asked for.
    """

    def __init__(
        self, settings: Mapping[str, object], *, given: str, advice: str
    ) -> None:
        self._settings: Mapping[str, object] = settings
        self.given: str = given
        self.advice: str = advice
        self.used: dict[str, object] = {}

    def unused(self) -> list[str]:
        """Return the names that the space did not ask for."""
        return [name for name in self._settings if name not in self.used]

    def suggest_categorical(self, name: str, choices: Sequence[object]) -> object:
        return self._checked(
            name,
            CategoricalDistribution(
                choices  # pyright: ignore[reportArgumentType]
            ),
        )

    def suggest_int(
        self, name: str, low: int, high: int, *, step: int = 1, log: bool = False
    ) -> object:
        high = self._highest(low, high)
        return self._checked(name, IntDistribution(low, high, log=log, step=step))

    def suggest_float(
        self,
        name: str,
        low: float,
        high: float,
        *,
        step: float | None = None,
        log: bool = False,
    ) -> object:
        high = self._highest(low, high)
        return self._checked(name, FloatDistribution(low, high, log=log, step=step))

    def _highest[N: (int, float)](self, low: N, high: N) -> N:
        """Return the upper end of a range. ``high`` can be below ``low``."""
        del low
        return high

    def _checked(self, name: str, distribution: BaseDistribution) -> object:
        """Return the value of a parameter in the type that a trial records.

        Raises:
            ValueError: If the settings do not have the parameter, or if its
                value is not in ``distribution``.
        """
        if name not in self._settings:
            msg = f"{self.given} does not have the parameter {name!r}. {self.advice}"
            raise ValueError(msg)
        value = self._settings[name]
        try:
            # Raises an error for a value outside the distribution.
            _ = create_trial(
                params={name: value}, distributions={name: distribution}, value=0.0
            )
        except ValueError as error:
            msg = (
                f"{self.given} has the value {value!r} for {name!r}, which the search "
                f"cannot propose from {distribution}. {self.advice}"
            )
            raise ValueError(msg) from error
        self.used[name] = distribution.to_external_repr(
            distribution.to_internal_repr(value)
        )
        return self.used[name]
