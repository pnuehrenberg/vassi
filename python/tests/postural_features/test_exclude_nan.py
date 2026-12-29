"""Tests for the exclude_nan flag on min and max."""

import numpy as np
import pytest

from vassi.postural_features import InputData, load_config_str
from vassi.postural_features.expressions.static import StaticScalar
from vassi.postural_features.expressions.temporal import Scalar

# One timestamp, two features: the first NaN, the second finite.
A = np.array([[np.nan, 3.0]])
B = np.array([[1.0, 5.0]])


def _inputs() -> InputData:
    return InputData().add_scalar("a", A).add_scalar("b", B)


class TestBindingSemantics:
    """What the PyO3 methods do with a NaN operand."""

    @pytest.mark.parametrize("method", ["min", "max"])
    def test_excludes_nan_by_default(self, method: str) -> None:
        """The default drops a NaN operand in favor of the other value."""
        expr = getattr(Scalar("a", 2), method)(Scalar("b", 2), cross=False)
        result = expr.compile().compute(_inputs())
        assert result[0, 0, 0] == 1.0

    @pytest.mark.parametrize("method", ["min", "max"])
    def test_propagates_nan_when_asked(self, method: str) -> None:
        """exclude_nan=False keeps a NaN operand."""
        expr = getattr(Scalar("a", 2), method)(
            Scalar("b", 2), cross=False, exclude_nan=False
        )
        result = expr.compile().compute(_inputs())
        assert np.isnan(result[0, 0, 0])

    def test_reduction_over_features_follows_the_flag(self) -> None:
        """The unary form is np.nanmin by default and np.min otherwise."""
        inputs = InputData().add_scalar("a", A)

        excluded = Scalar("a", 2).min().compile().compute(inputs)
        assert excluded[0, 0, 0] == 3.0

        propagated = Scalar("a", 2).min(exclude_nan=False).compile().compute(inputs)
        assert np.isnan(propagated[0, 0, 0])

    def test_a_float_operand_takes_the_flag(self) -> None:
        """The constant overload accepts exclude_nan without cross."""
        inputs = InputData().add_scalar("a", A)
        result = Scalar("a", 2).min(0.0, exclude_nan=False).compile().compute(inputs)
        assert np.isnan(result[0, 0, 0])

    def test_static_scalars_take_the_flag(self) -> None:
        """The static leaf exposes it too."""
        expr = StaticScalar.constant([np.nan, 3.0]).min(exclude_nan=False)
        assert isinstance(expr, StaticScalar)

    def test_the_two_forms_keep_distinct_names(self) -> None:
        """A shared subexpression under both flags stays two features."""
        excluded = Scalar("a", 2).min(Scalar("b", 2), cross=False)
        propagated = Scalar("a", 2).min(Scalar("b", 2), cross=False, exclude_nan=False)
        assert excluded.names() != propagated.names()


class TestConfigSurface:
    """The same flag through the config file interpreter."""

    def test_config_defaults_to_excluding_nan(self) -> None:
        src = """\
from vassi.postural_features.expressions.temporal import Scalar
a = Scalar("a", 2)
b = Scalar("b", 2)
a.min(b, cross=False).compile()
"""
        result = load_config_str(src).compute(_inputs())
        assert result[0, 0, 0] == 1.0

    @pytest.mark.parametrize("method", ["min", "max"])
    def test_config_propagates_nan_when_asked(self, method: str) -> None:
        src = f"""\
from vassi.postural_features.expressions.temporal import Scalar
a = Scalar("a", 2)
b = Scalar("b", 2)
a.{method}(b, cross=False, exclude_nan=False).compile()
"""
        result = load_config_str(src).compute(_inputs())
        assert np.isnan(result[0, 0, 0])

    def test_config_reduction_takes_the_flag(self) -> None:
        src = """\
from vassi.postural_features.expressions.temporal import Scalar
Scalar("a", 2).min(exclude_nan=False).compile()
"""
        result = load_config_str(src).compute(InputData().add_scalar("a", A))
        assert np.isnan(result[0, 0, 0])

    def test_config_rejects_the_flag_on_mean(self) -> None:
        """mean has no NaN rule to set, so the keyword is unknown there."""
        src = """\
from vassi.postural_features.expressions.temporal import Scalar
Scalar("a", 2).mean(exclude_nan=False).compile()
"""
        with pytest.raises(ValueError, match="exclude_nan"):
            _ = load_config_str(src)
