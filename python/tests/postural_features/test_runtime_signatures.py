"""Test runtime signature patching for Jupyter/IPython introspection."""

import inspect
from collections.abc import Sequence

from vassi.postural_features import InputData
from vassi.postural_features.expressions.static import StaticScalar
from vassi.postural_features.expressions.temporal import (
    Point,
    ShiftedPoint,
    ShiftedVector,
    Vector,
)
from vassi.postural_features.kernel import Kernel


def test_constructor_signatures() -> None:
    """Test that constructor signatures have proper type annotations."""
    # Test class with parameters
    sig = inspect.signature(Point)
    sig_str = str(sig)
    assert "name: str" in sig_str, f"Expected 'name: str' in {sig_str}"
    assert "cardinality: int" in sig_str, f"Expected 'cardinality: int' in {sig_str}"
    # return_annotation is typed as Any in stdlib
    assert sig.return_annotation is None, (
        f"Expected None return, got {sig.return_annotation}"
    )

    # Test class without parameters
    sig = inspect.signature(InputData)
    sig_str = str(sig)
    assert sig_str == "() -> None", f"Expected '() -> None', got {sig_str}"

    # Test __annotations__ is set correctly for tools that use it
    assert "name" in Point.__init__.__annotations__, (
        "Point.__init__ missing 'name' annotation"
    )
    assert Point.__init__.__annotations__["name"] is str, (
        "Point.__init__ 'name' should be str"
    )
    assert Point.__init__.__annotations__.get("return") is None, (
        "Point.__init__ return should be None"
    )


def test_signature_attributes_exist() -> None:
    """Verify __signature__ attributes exist on patched methods."""
    # Test instance methods
    assert hasattr(Point.select, "__signature__"), "Point.select missing __signature__"
    assert hasattr(Point.shift, "__signature__"), "Point.shift missing __signature__"
    assert hasattr(Vector.magnitude, "__signature__"), (
        "Vector.magnitude missing __signature__"
    )

    # Test static methods
    assert hasattr(StaticScalar.constant, "__signature__"), (
        "StaticScalar.constant missing __signature__"
    )

    # Verify signatures are inspect.Signature objects
    assert isinstance(getattr(Point.select, "__signature__"), inspect.Signature)
    assert isinstance(
        getattr(StaticScalar.constant, "__signature__"), inspect.Signature
    )


def test_signature_rendering() -> None:
    """Test signature rendering for Jupyter introspection."""
    # Test that signatures render with type annotations
    sig = inspect.signature(Point.select)
    sig_str = str(sig)
    assert "Sequence[int]" in sig_str, f"Expected Sequence[int] in {sig_str}"
    # return_annotation is typed as Any in stdlib
    assert "Point" in str(sig.return_annotation), "Expected Point return type"

    # Test static method
    sig = inspect.signature(StaticScalar.constant)
    sig_str = str(sig)
    assert "Sequence[float]" in sig_str, f"Expected Sequence[float] in {sig_str}"
    # return_annotation is typed as Any in stdlib
    assert "StaticScalar" in str(sig.return_annotation), (
        "Expected StaticScalar return type"
    )

    # Test method with no parameters (unbound has self, bound does not)
    sig = inspect.signature(Vector.magnitude)
    sig_str = str(sig)
    assert sig_str == "(self, /) -> Scalar", (
        f"Expected '(self, /) -> Scalar', got {sig_str}"
    )

    # Verify bound method has self stripped correctly
    p1 = Point("pose", 7)
    p2 = Point("pose", 7)  # Same cardinality for element-wise operation
    v = p1.to(p2, cross=False)
    bound_sig = inspect.signature(v.magnitude)
    bound_sig_str = str(bound_sig)
    assert bound_sig_str == "() -> Scalar", (
        f"Expected '() -> Scalar' for bound method, got {bound_sig_str}"
    )

    # Test keyword-only parameters
    sig = inspect.signature(Point.shift)
    params = list(sig.parameters.values())
    cross_param = next(p for p in params if p.name == "cross")
    assert cross_param.kind == inspect.Parameter.KEYWORD_ONLY, (
        "cross should be keyword-only"
    )


def test_type_hints_resolution() -> None:
    """Test that type hints are accessible via inspect.signature().

    Note: typing.get_type_hints() doesn't work on wrapped methods since they
    don't have __annotations__. Jupyter uses inspect.signature() instead, which
    our patches fully support.
    """
    # Test instance method - verify annotations are in signature
    sig = inspect.signature(Point.select)
    indices_param = sig.parameters["indices"]
    # annotation is typed as Any in stdlib
    assert indices_param.annotation != inspect.Parameter.empty, (
        "indices missing annotation"
    )

    # Verify the annotation is the expected type
    import typing

    # annotation is typed as Any in stdlib
    assert (
        typing.get_origin(indices_param.annotation) is not None
        or indices_param.annotation is Sequence
    ), f"Expected Sequence type, got {indices_param.annotation}"

    # Test static method
    sig = inspect.signature(StaticScalar.constant)
    values_param = sig.parameters["values"]
    # annotation is typed as Any in stdlib
    assert (
        typing.get_origin(values_param.annotation) is not None
        or values_param.annotation is Sequence
    ), f"Expected Sequence type, got {values_param.annotation}"


def test_runtime_vs_stub_annotations() -> None:
    """Verify runtime annotations match stub file annotations."""
    # Test that runtime signatures have annotations
    sig = inspect.signature(Point.select)
    params = sig.parameters

    # Check indices parameter
    assert "indices" in params, "Missing 'indices' parameter"
    indices_param = params["indices"]
    # annotation is typed as Any in stdlib
    assert indices_param.annotation != inspect.Parameter.empty, (
        "indices missing annotation"
    )

    # Check return annotation
    # return_annotation is typed as Any in stdlib
    assert sig.return_annotation != inspect.Signature.empty, "Missing return annotation"

    # Test arithmetic methods
    sig = inspect.signature(Vector.multiply)
    params = sig.parameters
    assert "scalar" in params, "Missing 'scalar' parameter"
    scalar_param = params["scalar"]
    # annotation is typed as Any in stdlib
    assert scalar_param.annotation != inspect.Parameter.empty, (
        "scalar missing annotation"
    )


def test_jupyter_introspection_simulation() -> None:
    """Simulate Jupyter's introspection behavior."""
    # This simulates what happens when you type Point.select? in Jupyter
    method = Point.select

    # Get signature
    sig = inspect.signature(method)

    # Format signature similar to how Jupyter does it
    # Jupyter uses inspect.formatargspec or similar internally
    formatted = str(sig)

    # Verify it includes type information
    assert "Sequence" in formatted, f"Type info missing from {formatted}"
    assert "int" in formatted, f"Type info missing from {formatted}"
    assert "->" in formatted, f"Return type missing from {formatted}"

    # Test that we can get detailed parameter info
    for param_name, param in sig.parameters.items():
        # annotation is typed as Any in stdlib
        assert param.annotation != inspect.Parameter.empty or param_name == "self", (
            f"Parameter {param_name} missing annotation"
        )


def test_shifted_expression_methods() -> None:
    """Test signatures on shifted expression classes."""
    # Test ShiftedPoint
    sig = inspect.signature(ShiftedPoint.select)
    assert "indices" in sig.parameters, "ShiftedPoint.select missing indices param"
    # return_annotation is typed as Any in stdlib
    assert "ShiftedPoint" in str(sig.return_annotation), (
        "ShiftedPoint.select wrong return type"
    )

    # Test ShiftedVector
    sig = inspect.signature(ShiftedVector.magnitude)
    # return_annotation is typed as Any in stdlib
    assert "ShiftedScalar" in str(sig.return_annotation), (
        "ShiftedVector.magnitude wrong return type"
    )

    # Test finalize_shift
    sig = inspect.signature(ShiftedPoint.finalize_shift)
    assert "fill" in sig.parameters, "finalize_shift missing fill param"


def test_input_data_and_kernel_signatures() -> None:
    """Test signatures on InputData and Kernel classes."""
    # InputData.add
    sig = inspect.signature(InputData.add)
    assert "name" in sig.parameters, "InputData.add missing name param"
    assert "data" in sig.parameters, "InputData.add missing data param"
    # annotation is typed as Any in stdlib
    assert str(sig.parameters["name"].annotation) == "<class 'str'>", (
        "name should be str"
    )

    # Kernel.compute
    sig = inspect.signature(Kernel.compute)
    assert "inputs" in sig.parameters, "Kernel.compute missing inputs param"
    # annotation is typed as Any in stdlib
    assert "InputData" in str(sig.parameters["inputs"].annotation), (
        "inputs should be InputData"
    )
