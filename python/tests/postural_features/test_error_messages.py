"""The errors name the argument and the value, and say what is allowed."""

import ast
import re
from collections.abc import Callable
from typing import cast

import numpy as np
import pytest

from vassi.postural_features import (
    InputData,
    concatenate,
    load_config_str,
    validate_config_str,
)
from vassi.postural_features.common import (
    angular_velocity,
    distance,
    gradient,
    segment,
    target_angles,
    velocity,
)
from vassi.postural_features.expressions.static import StaticPoint
from vassi.postural_features.expressions.temporal import (
    Point,
    Scalar,
    Vector,
    cached_scalar,
)
from vassi.postural_features.kernel import Kernel
from vassi.postural_features.window import (
    WindowAggregator,
    WindowedKernel,
    sliding_metric,
)

POINT = Point("pose", 4)
VECTOR = Vector("vector", 4)
SCALAR = Scalar("scalar", 4)
SHIFTED_POINT = POINT.shift([-1], cross=False)
SHIFTED_VECTOR = VECTOR.shift([-1], cross=False)
SHIFTED_SCALAR = SCALAR.shift([-1], cross=False)


class TestPairing:
    """Operands with different numbers of features, with ``cross=False``."""

    def test_functions_and_methods_give_the_same_text(self) -> None:
        text = "4 features and 3 features cannot be paired one by one"
        with pytest.raises(ValueError, match=text):
            _ = distance(POINT, Point("other", 3), cross=False)
        with pytest.raises(ValueError, match=text):
            _ = segment(POINT, Point("other", 3), cross=False)
        with pytest.raises(ValueError, match=text):
            _ = SCALAR.add(Scalar("other", 3), cross=False)
        with pytest.raises(ValueError, match=text):
            _ = SCALAR.min(Scalar("other", 3), cross=False)
        with pytest.raises(ValueError, match="3 features and 4 features"):
            _ = target_angles(
                segment(Point("a", 3), Point("b", 3), cross=False), POINT, cross=False
            )

    def test_the_error_says_what_is_allowed_and_what_to_do(self) -> None:
        with pytest.raises(ValueError) as raised:
            _ = VECTOR.multiply(Scalar("other", 3), cross=False)
        assert "both numbers must be the same, or one of them 1" in str(raised.value)
        assert "Use cross=True" in str(raised.value)

    def test_shifts_and_windows_are_counted_as_shifts(self) -> None:
        text = re.escape("4 features and 2 shifts cannot be paired one by one")
        with pytest.raises(ValueError, match=text):
            _ = POINT.shift([1, 2], cross=False)
        with pytest.raises(ValueError, match=text):
            _ = velocity(POINT, windows=[3, 5], fill="edge", cross=False)


class TestOperandClasses:
    """An operand of a class that a method does not accept."""

    @pytest.mark.parametrize(
        ("call", "text"),
        [
            (
                lambda: POINT.to(SHIFTED_POINT, cross=False),  # pyright: ignore[reportArgumentType]
                "argument 'target': expected Point or StaticPoint, got ShiftedPoint. "
                + "Call .finalize_shift(fill=...) on it first",
            ),
            (
                lambda: VECTOR.angle(SHIFTED_VECTOR, cross=False),  # pyright: ignore[reportArgumentType]
                "argument 'other': expected Vector or StaticVector, got ShiftedVector. "
                + "Call .finalize_shift(fill=...) on it first",
            ),
            (
                lambda: VECTOR.multiply(SHIFTED_SCALAR, cross=False),  # pyright: ignore[reportArgumentType]
                "argument 'scalar': expected Scalar, StaticScalar or float, got "
                + "ShiftedScalar. Call .finalize_shift(fill=...) on it first",
            ),
            (
                lambda: SCALAR.concatenate(SHIFTED_SCALAR),  # pyright: ignore[reportArgumentType, reportCallIssue]
                "argument 'other': expected Scalar, StaticScalar or float, got "
                + "ShiftedScalar. Call .finalize_shift(fill=...) on it first",
            ),
            (
                lambda: StaticPoint("static", 4).to(SHIFTED_POINT, cross=False),  # pyright: ignore[reportArgumentType, reportCallIssue]
                "argument 'target': expected Point or StaticPoint, got ShiftedPoint. "
                + "Call .finalize_shift(fill=...) on it first",
            ),
        ],
    )
    def test_a_shifted_operand_needs_a_fill(
        self, call: Callable[[], object], text: str
    ) -> None:
        with pytest.raises(TypeError) as raised:
            _ = call()
        assert str(raised.value) == text

    def test_a_shift_is_not_mentioned_where_the_geometry_is_wrong(self) -> None:
        with pytest.raises(TypeError) as raised:
            _ = VECTOR.add(SHIFTED_SCALAR, cross=False)  # pyright: ignore[reportArgumentType]
        assert str(raised.value) == (
            "argument 'other': expected Vector or StaticVector, got ShiftedScalar"
        )

    @pytest.mark.parametrize(
        ("call", "text"),
        [
            (
                lambda: angular_velocity(
                    SHIFTED_VECTOR,  # pyright: ignore[reportArgumentType]
                    windows=[3],
                    fill="edge",
                    cross=False,
                ),
                "angular_velocity needs a temporal Vector or Segment without a shift, "
                + "got ShiftedVector",
            ),
            (
                lambda: gradient(SHIFTED_POINT, "displacement", windows=[3], fill=0.0),  # pyright: ignore[reportArgumentType, reportCallIssue]
                "gradient with metric='displacement' needs a temporal Point without a "
                + "shift, got ShiftedPoint",
            ),
            (
                lambda: gradient(SHIFTED_SCALAR, "diff", windows=[3], fill=0.0),  # pyright: ignore[reportArgumentType, reportCallIssue]
                "gradient with metric='diff' needs a temporal Vector or Scalar without "
                + "a shift, got ShiftedScalar",
            ),
        ],
    )
    def test_a_change_over_time_needs_an_unshifted_expression(
        self, call: Callable[[], object], text: str
    ) -> None:
        with pytest.raises(TypeError) as raised:
            _ = call()
        assert str(raised.value) == text


class TestCross:
    """The keyword ``cross`` of arithmetic and of reductions."""

    def test_an_expression_needs_it(self) -> None:
        with pytest.raises(TypeError, match="missing the keyword argument 'cross'"):
            _ = SCALAR.add(SCALAR)  # pyright: ignore[reportArgumentType]

    def test_a_number_ignores_it(self) -> None:
        with pytest.warns(UserWarning, match="cross has no effect with a number"):
            _ = SCALAR.add(1.0, cross=True)  # pyright: ignore[reportArgumentType]


KERNEL = SCALAR.compile()
AGGREGATOR = WindowAggregator(window_size=5, aggregations=["mean"])


class TestNegativeNumbers:
    """A number below the smallest allowed one is a ``ValueError``."""

    @pytest.mark.parametrize(
        ("call", "text"),
        [
            (lambda: Point("p", -1), "cardinality must be >= 1, got -1"),
            (lambda: StaticPoint("p", 0), "cardinality must be >= 1, got 0"),
            (lambda: cached_scalar("p", -1), "cardinality must be >= 1, got -1"),
            (lambda: SCALAR.names(depth=-1), "depth must not be negative, got -1"),
            (
                lambda: KERNEL.names(max_args=-2),
                "max_args must not be negative, got -2",
            ),
            (
                lambda: WindowedKernel(KERNEL, AGGREGATOR).names(max_reduce_args=-3),
                "max_reduce_args must not be negative, got -3",
            ),
            (lambda: VECTOR.absolute(dim=-1), "dim must not be negative, got -1"),
            (lambda: KERNEL.output_shape(-1), "t_len must not be negative, got -1"),
            (
                lambda: WindowedKernel(KERNEL, AGGREGATOR).output_shape(-1),
                "t_len must not be negative, got -1",
            ),
            (
                lambda: AGGREGATOR.num_output_features(-1),
                "num_input_features must not be negative, got -1",
            ),
            (
                lambda: WindowAggregator(window_size=-5, aggregations=["mean"]),
                "window_size must be >= 1, got -5",
            ),
            (
                lambda: sliding_metric(np.zeros(9), window_size=-5, aggregation="mean"),
                "window_size must be >= 1, got -5",
            ),
            (
                lambda: gradient(SCALAR, "diff", windows=[3], fill="edge", order=-1),
                "order must be >= 1, got -1",
            ),
        ],
    )
    def test_the_error_names_the_argument(
        self, call: Callable[[], object], text: str
    ) -> None:
        with pytest.raises(ValueError) as raised:
            _ = call()
        assert str(raised.value) == text

    def test_a_shift_near_the_integer_limit_is_refused(self) -> None:
        text = "a shift by 2147483647 timestamps is too large"
        with pytest.raises(ValueError, match=text):
            _ = SCALAR.shift([2**31 - 1], cross=False)


def pose_input(name: str = "pose", points: int = 4) -> InputData:
    """Return an input with one temporal source of 100 timestamps."""
    return InputData().add(name, np.zeros((100, points, 2)))


class TestBuildingAKernel:
    """Expressions that cannot be compiled. Every error has the same first words."""

    def test_divide_dt_needs_a_time(self) -> None:
        same_time = SCALAR.shift([0], cross=False)
        with pytest.raises(RuntimeError) as raised:
            _ = same_time.divide_dt().compile()
        assert str(raised.value).startswith(
            "Compilation failed: divide_dt() cannot divide by a time of zero"
        )

    def test_the_advice_for_a_reduction_before_divide_dt_works(self) -> None:
        unshifted = SCALAR.shift([0], cross=False)
        with pytest.raises(RuntimeError) as raised:
            _ = unshifted.min(SHIFTED_SCALAR, cross=False).divide_dt().compile()
        assert "divide_dt() needs one time to divide by" in str(raised.value)
        assert "shifted.min(unshifted, cross=False)" in str(raised.value)
        _ = SHIFTED_SCALAR.min(SCALAR, cross=False).divide_dt().compile()

    def test_a_shift_after_a_reduction_can_make_the_times_differ(self) -> None:
        reduced = SCALAR.shift([-1, 1], cross=True).sum()
        _ = reduced.divide_dt().compile()
        with pytest.raises(RuntimeError, match="alone or together with a later shift"):
            _ = reduced.shift([1], cross=False).divide_dt().compile()

    def test_a_circle_of_caches_is_shown(self) -> None:
        first = SCALAR.add(cached_scalar("b", 4), cross=False).cache("a")
        second = SCALAR.add(cached_scalar("a", 4), cross=False).cache("b")
        circle = "'a' -> 'b' -> 'a'|'b' -> 'a' -> 'b'"
        with pytest.raises(RuntimeError, match=f"in a circle: ({circle})\\. "):
            _ = concatenate([first, second]).compile()


class TestComputing:
    """Arrays and indices that do not fit a kernel."""

    @pytest.mark.parametrize("windowed", [False, True])
    def test_a_windowed_kernel_gives_the_errors_of_its_kernel(
        self, windowed: bool
    ) -> None:
        kernel = POINT.compile()
        compute = (
            WindowedKernel(kernel, AGGREGATOR).compute if windowed else kernel.compute
        )
        with pytest.raises(ValueError) as raised:
            _ = compute(pose_input(points=2))
        assert str(raised.value) == (
            "Source 'pose' has the wrong number of points or features: the array has "
            "2, and the expression declares 4"
        )
        with pytest.raises(ValueError) as raised:
            _ = compute(pose_input(), at=np.array([3, 100]))
        assert str(raised.value) == (
            "index 100 in 'at' is out of range for an input with 100 timestamps"
        )

    @pytest.mark.parametrize(
        ("add", "text"),
        [
            (
                lambda: InputData().add("pose", np.zeros((100, 4))),
                "expected (T, N, 2), got (100, 4). T is the number of timestamps and N "
                + "the number of points or vectors",
            ),
            (
                lambda: InputData().add_static_scalar("size", np.zeros((3, 2))),
                "expected (N,), got (3, 2). N is the number of features",
            ),
        ],
    )
    def test_the_letters_of_a_shape_are_explained(
        self, add: Callable[[], object], text: str
    ) -> None:
        with pytest.raises(ValueError, match=re.escape(text)):
            _ = add()


def test_an_index_of_a_component_is_x_or_y() -> None:
    text = "absolute index 7 is out of bounds for dim=1, where 0 is x and 1 is y"
    with pytest.raises(ValueError, match=text):
        _ = VECTOR.absolute([7], dim=1)


CONFIG_IMPORTS = """\
from vassi.postural_features.common import distance, gradient, segment
from vassi.postural_features.common import velocity
from vassi.postural_features.expressions.temporal import Point, Scalar, Vector
"""


def config_error(*lines: str) -> str:
    """Return the error of a config with these lines after the imports."""
    source = CONFIG_IMPORTS + "\n".join([*lines, ""])
    with pytest.raises(ValueError) as raised:
        _ = validate_config_str(source, name="features.py")
    return str(raised.value)


class TestConfigArguments:
    """The arguments of the functions and methods of a config."""

    @pytest.mark.parametrize(
        ("call", "text"),
        [
            ('Point("p", -4)', "cardinality must be >= 1, got -4"),
            ('Point("p", 1.5)', "cardinality must be an integer or Layout, got float"),
            ("Point(1, 4)", "name must be a string, got int"),
            (
                'gradient(Scalar("s", 4), "diff", windows=[3], fill=0, order=-1)',
                "order must be >= 1, got -1",
            ),
            (
                'gradient(Scalar("s", 4), "diff", windows=[3], fill=0, order=1.5)',
                "order must be an integer, got float",
            ),
            ('Point("p", 4).absolute(dim=-1)', "dim must not be negative, got -1"),
            (
                'Point("p", 4).shift([1], cross=1)',
                "cross must be True or False, written directly in the call",
            ),
        ],
    )
    def test_the_error_names_the_argument(self, call: str, text: str) -> None:
        assert config_error(call) == f'ConfigError in "features.py" at line 4: {text}'

    @pytest.mark.parametrize(
        ("call", "name", "keyword"),
        [
            ("distance(p, p)", "distance", "cross"),
            ("velocity(p, windows=[3], fill=0)", "velocity", "cross"),
            ("velocity(p, windows=[3], cross=False)", "velocity", "fill"),
            ("velocity(p, fill=0, cross=False)", "velocity", "windows"),
            ("angular_speed(v, windows=[3], fill=0)", "angular_speed", "cross"),
            (
                "projected_velocity(p, v, windows=[3], fill=0)",
                "projected_velocity",
                "cross",
            ),
            ("segment_distance(p, segment(p, p))", "segment_distance", "cross"),
            ("target_angles(segment(p, p), p)", "target_angles", "cross"),
            ("p.shift([1])", "shift", "cross"),
            ("p.to(p)", "to", "cross"),
            ("v.project(v)", "project", "cross"),
            ("s.add(s)", "add", "cross"),
            ("s.min(s)", "min", "cross"),
        ],
    )
    def test_a_missing_keyword_names_the_call(
        self, call: str, name: str, keyword: str
    ) -> None:
        message = config_error(
            "from vassi.postural_features.common import angular_speed",
            "from vassi.postural_features.common import projected_velocity",
            "from vassi.postural_features.common import segment_distance",
            "from vassi.postural_features.common import target_angles",
            'p = Point("p", 4)',
            'v = Vector("v", 4)',
            's = Scalar("s", 4)',
            call,
        )
        assert message == (
            f'ConfigError in "features.py" at line 11: {name}() requires '
            f"'{keyword}' keyword argument"
        )

    @pytest.mark.parametrize("window", [1, -1, 2, -2])
    def test_a_window_that_is_too_short(self, window: int) -> None:
        text = f"window must be at least 3, or at most -3, got {window}"
        call = f'velocity(Point("p", 4), windows=[3, {window}], fill=0, cross=False)'
        assert config_error(call) == f'ConfigError in "features.py" at line 4: {text}'
        with pytest.raises(ValueError) as raised:
            _ = velocity(POINT, windows=[3, window], fill=0.0, cross=False)
        assert str(raised.value) == text


def test_a_flag_in_a_variable_is_refused_with_the_way_out() -> None:
    message = config_error("flag = True", 'Point("p", 4).shift([1], cross=flag)')
    assert message == (
        'ConfigError in "features.py" at line 5: cross must be True or False, '
        "written directly in the call"
    )


def test_the_order_of_a_gradient_can_be_a_variable() -> None:
    source = (
        "from vassi.postural_features.common import gradient\n"
        "from vassi.postural_features.expressions.temporal import Scalar\n"
        "n = 2\n"
        'gradient(Scalar("s", 4), "diff", windows=[3], fill=0.0, order=n).compile()\n'
    )
    assert validate_config_str(source).num_features == 4


class TestConfigSyntax:
    """Python syntax that a config cannot contain."""

    @pytest.mark.parametrize(
        ("line", "text"),
        [
            ("x = (1, 2)", "tuples are not supported in config files; use a list"),
            ("x = [i for i in range(3)]", "comprehensions are not supported"),
            ('x = f"{1}"', "f-strings are not supported"),
            ('Point("p", 4).define(f"{1}")', "f-strings are not supported"),
            (
                "x = [1][0]",
                "indexing with [...] is not supported in config files; write out the "
                + "value, or select features with .select([...])",
            ),
            ("x = {1: 2}", "dictionaries are not supported"),
            ("x = lambda: 1", "lambda functions are not supported"),
            ("x = 1 if 1 else 2", "'if' expressions are not supported"),
            ("distance(*[1, 2], cross=True)", "unpacking with * is not supported"),
            ("x = b'a'", "bytes literals are not supported in config files"),
            ("x = 1j", "complex numbers are not supported in config files"),
            ("x = +1", "the operator '+' is not supported in config files"),
            ("x = not 1", "the operator 'not' is not supported in config files"),
            ("pass", "'pass' statements are not allowed in config files"),
            ("del x", "'del' statements are not allowed in config files"),
        ],
    )
    def test_the_error_names_the_construct(self, line: str, text: str) -> None:
        message = config_error(line)
        assert message.startswith(f'ConfigError in "features.py" at line 4: {text}')

    @pytest.mark.parametrize(
        ("lines", "number"),
        [
            (["x = 1", "x = (1"], 5),
            (["x = = 2", "y = 1"], 4),
            (["x = 1 +"], 4),
            (["x = 'a", "y = 1"], 4),
            (["x = [", "  *a b", "]"], 5),
        ],
    )
    def test_invalid_python_is_reported_with_its_line(
        self, lines: list[str], number: int
    ) -> None:
        message = config_error(*lines)
        assert message.startswith(f'ConfigError in "features.py" at line {number}: ')
        assert "byte offset" not in message

    @pytest.mark.parametrize(
        ("lines", "number"),
        [
            (["x = (", '  Point("p", 4)', "  .flatten()", "  .bogus()", ")"], 7),
            (["x = (", '  Point("p", 4)', "  .flatten()", "  .bogus", ")"], 7),
            (
                [
                    'p = Point("p", 4)',
                    "x = (",
                    "  p.flatten()",
                    "  .add(1.0)",
                    '  .add(Scalar("s", 3), cross=False)',
                    ")",
                ],
                8,
            ),
            (["x = velocity(", '  Point("p", 4),', "  windows=(3, 5),", ")"], 6),
        ],
    )
    def test_a_construct_over_several_lines_is_reported_with_its_line(
        self, lines: list[str], number: int
    ) -> None:
        message = config_error(*lines)
        assert message.startswith(f'ConfigError in "features.py" at line {number}: ')

    def test_several_kernels_are_reported_with_the_lines_of_compile(self) -> None:
        lines = ['p = Point("p", 4)', "(", "  p", "  .compile()", ")", "p.compile()"]
        assert "(lines 7, 9)" in config_error(*lines)


class TestConfigNames:
    """Names that are not defined, not imported or taken."""

    @pytest.mark.parametrize(
        ("source", "text"),
        [
            (
                "from vassi.postural_features.common import Point",
                "'Point' is not in vassi.postural_features.common; import it from "
                + "vassi.postural_features.expressions.temporal",
            ),
            (
                "from vassi.postural_features.common import distnce",
                "a config cannot import 'distnce' from vassi.postural_features.common "
                + "(did you mean 'distance'?)",
            ),
            (
                "from vassi.postural_features.common import Segment",
                "a config cannot import 'Segment' from vassi.postural_features.common "
                + "(did you mean 'segment'?)",
            ),
            (
                "from vassi.postural_features import InputData",
                "a config cannot import 'InputData' from vassi.postural_features; it "
                + "can import Layout, concatenate",
            ),
            (
                "import numpy as np",
                "'import numpy' is not allowed; a config can only import functions and "
                + "classes of vassi.postural_features, for example with "
                + "'from vassi.postural_features.expressions.temporal import Point'",
            ),
            (
                "from numpy import nan",
                "unknown module 'numpy'; allowed modules: vassi.postural_features, "
                + "vassi.postural_features.common, "
                + "vassi.postural_features.expressions.static, "
                + "vassi.postural_features.expressions.temporal",
            ),
        ],
    )
    def test_an_import(self, source: str, text: str) -> None:
        with pytest.raises(ValueError) as raised:
            _ = validate_config_str(source, name="features.py")
        assert str(raised.value) == f'ConfigError in "features.py" at line 1: {text}'

    @pytest.mark.parametrize(
        ("line", "text"),
        [
            (
                "x = angle(1, 2)",
                "undefined variable 'angle' (add 'from vassi.postural_features.common "
                + "import angle' to the imports)",
            ),
            (
                "x = StaticScalar.constant([1])",
                "undefined variable 'StaticScalar' (add 'from "
                + "vassi.postural_features.expressions.static import StaticScalar' to "
                + "the imports)",
            ),
            (
                "print(1)",
                "undefined variable 'print' (the Python builtins that a config can use "
                + "are float, range, slice)",
            ),
            ("x = Pont", "undefined variable 'Pont' (did you mean 'Point'?)"),
            (
                "angle = 1",
                "'angle' is the name of a function or class that a config can use; "
                + "choose another name for the variable",
            ),
        ],
    )
    def test_a_name(self, line: str, text: str) -> None:
        assert config_error(line) == f'ConfigError in "features.py" at line 4: {text}'

    def test_a_property_and_a_method(self) -> None:
        lines = ['p = Point("p", 4)', "s = segment(p, p)"]
        assert config_error(*lines, "s.origin()").endswith(
            "Segment.origin is a property; write .origin without parentheses"
        )
        assert config_error(*lines, "s.magnitude").endswith(
            "Segment.magnitude is a method; write .magnitude() with parentheses"
        )

    @pytest.mark.parametrize(
        "argument", ["True", '"1_0"', '" 1_000.5 "', '"1__0"', '"_1"', '"1_"', '"1_.5"']
    )
    def test_float_reads_a_value_as_python_does(self, argument: str) -> None:
        source = (
            "from vassi.postural_features.expressions.temporal import Scalar\n"
            + f'Scalar("s", 1).add(float({argument})).compile()\n'
        )
        value = cast("bool | str", ast.literal_eval(argument))
        try:
            expected = float(value)
        except ValueError:
            with pytest.raises(ValueError, match="could not parse"):
                _ = validate_config_str(source)
            return
        kernel = cast("Kernel", load_config_str(source))
        inputs = InputData().add_scalar("s", np.zeros((1, 1)))
        assert kernel.compute(inputs)[0, 0, 0] == expected


class TestConfigShifts:
    """Shifted expressions where a config needs unshifted ones, and the reverse."""

    LINES: list[str] = [
        's = Scalar("s", 4)',
        'v = Vector("v", 4)',
        'p = Point("p", 4)',
        "s_shifted = s.shift([-1], cross=False)",
    ]

    @pytest.mark.parametrize(
        ("call", "text"),
        [
            (
                "s.subtract(s_shifted, cross=False)",
                "subtract() on an unshifted Scalar does not accept a shifted Scalar as "
                + "'other'. Finalize the shift of 'other' with "
                + ".finalize_shift(fill=...), or shift the unshifted Scalar too, with "
                + ".shift([0], cross=False)",
            ),
            (
                "s.min(s_shifted, cross=False)",
                "min() on an unshifted Scalar does not accept a shifted Scalar as "
                + "'other'. Finalize the shift of 'other' with "
                + ".finalize_shift(fill=...), or call min() on the shifted Scalar, "
                + "with the unshifted Scalar as 'other'",
            ),
            (
                "v.divide(s_shifted, cross=False)",
                "divide() on an unshifted Vector does not accept a shifted Scalar as "
                + "'scalar'. Finalize the shift of 'scalar' with "
                + ".finalize_shift(fill=...), or shift the unshifted Vector too, with "
                + ".shift([0], cross=False)",
            ),
            (
                "p.to(p.shift([-1], cross=False), cross=False)",
                "to() on an unshifted Point does not accept a shifted Point as "
                + "'target'. Finalize the shift of 'target' with "
                + ".finalize_shift(fill=...), or shift the unshifted Point too, with "
                + ".shift([0], cross=False)",
            ),
            (
                's_shifted.cache("c")',
                "cache() requires an expression without a shift. Finalize "
                + "the shift with .finalize_shift(fill=...) first",
            ),
            (
                's.finalize_shift("edge")',
                "finalize_shift() requires a shifted expression. Call .shift([...], "
                + "cross=...) first",
            ),
            (
                "velocity(p.shift([1], cross=False), windows=[3], fill=0, cross=False)",
                "velocity() requires a point without a shift. Finalize "
                + "the shift with .finalize_shift(fill=...) first",
            ),
            (
                'gradient(s_shifted, "diff", windows=[3], fill=0)',
                "gradient() with 'diff' requires a scalar without a shift. Finalize "
                + "the shift with .finalize_shift(fill=...) first",
            ),
            (
                'velocity(p, windows=[3], fill="nan", cross=False)',
                "fill must be \"edge\" or a float, got 'nan'",
            ),
        ],
    )
    def test_the_error_says_how_to_go_on(self, call: str, text: str) -> None:
        message = config_error(*self.LINES, call)
        assert message == f'ConfigError in "features.py" at line 8: {text}'

    def test_a_static_expression_has_no_shift_to_finalize(self) -> None:
        source = (
            "from vassi.postural_features.expressions.static import StaticPoint\n"
            + 'StaticPoint("s", 4).finalize_shift("edge").compile()\n'
        )
        with pytest.raises(ValueError) as raised:
            _ = validate_config_str(source)
        assert str(raised.value).endswith(
            "finalize_shift() is not available on static expressions"
        )

    def test_a_static_point_cannot_be_shifted_too(self) -> None:
        source = (
            "from vassi.postural_features.expressions.static import StaticPoint\n"
            + "from vassi.postural_features.expressions.temporal import Point\n"
            + 'p = Point("p", 4).shift([1], cross=False)\n'
            + 'StaticPoint("s", 4).to(p, cross=False).compile()\n'
        )
        with pytest.raises(ValueError) as raised:
            _ = validate_config_str(source)
        assert str(raised.value).endswith(
            "to() on a static Point does not accept a shifted Point as 'target'. "
            + "Finalize the shift of 'target' with .finalize_shift(fill=...)"
        )

    def test_the_advice_for_a_reduction_before_divide_dt_works(self) -> None:
        source = "\n".join(
            [
                "from vassi.postural_features.expressions.temporal import Scalar",
                *self.LINES[:1],
                self.LINES[3],
                "s_shifted.min(s, cross=False).divide_dt().compile()",
            ]
        )
        _ = load_config_str(source)


class TestConfigArgumentNames:
    """A config names an argument as the Python method does."""

    @pytest.mark.parametrize("method", ["multiply", "divide"])
    def test_a_vector_is_scaled_by_scalar(self, method: str) -> None:
        source = (
            "from vassi.postural_features.expressions.temporal import Scalar, Vector\n"
            + f'Vector("v", 4).{method}(scalar=Scalar("s", 4), cross=False).compile()\n'
        )
        assert validate_config_str(source).num_features == 4
        by_position = validate_config_str(source.replace("scalar=", ""))
        assert validate_config_str(source).names == by_position.names

    @pytest.mark.parametrize(
        ("call", "text"),
        [
            (
                'Vector("v", 4).multiply(other=2.0)',
                "multiply() got an unexpected keyword argument 'other'; for a Vector "
                + "the argument is 'scalar'",
            ),
            (
                'Scalar("s", 4).divide(scalar=2.0)',
                "divide() got an unexpected keyword argument 'scalar'; for a Scalar "
                + "the argument is 'other'",
            ),
        ],
    )
    def test_the_name_of_another_class_is_refused(self, call: str, text: str) -> None:
        assert config_error(call).endswith(text)
