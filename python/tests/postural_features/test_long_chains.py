"""Chains of many operations on one expression.

Python ends if a chain needs more stack than the thread has. Each test therefore runs in
a separate process, in a thread with 512 kB, the size of the stacks on macOS.
"""

import subprocess
import sys
import textwrap

SETUP = """
import threading

import numpy as np

from vassi.postural_features import (
    InputData,
    concatenate,
    load_config_str,
    validate_config_str,
)
from vassi.postural_features.expressions.temporal import (
    Scalar,
    cached_scalar,
)

HEADER = "from vassi.postural_features.expressions.temporal import Scalar"
scalar = Scalar("a", 1)
inputs = InputData().add_scalar("a", np.array([[1.0], [2.0]]))


def values(kernel):
    return kernel.compute(inputs)[:, :, 0].tolist()


def message(function, *arguments):
    try:
        function(*arguments)
    except ValueError as error:
        return str(error)
    return "no error"
"""


def printed(body: str) -> list[str]:
    """Run ``body`` after ``SETUP`` and return the printed lines."""
    code = f"""{SETUP}

def main():
{textwrap.indent(textwrap.dedent(body), "    ")}

threading.stack_size(512 * 1024)
thread = threading.Thread(target=main)
thread.start()
thread.join()
"""
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr
    assert done.stderr == ""
    return done.stdout.splitlines()


def test_a_chain_of_sums_has_names_and_values() -> None:
    lines = printed("""
        chain = scalar
        for _ in range(2000):
            chain = chain.add(1.0)
        print(chain.names() == ["a.0" + " + 1" * 2000])
        print(values(chain.compile()))
    """)
    assert lines == ["True", "[[2001.0], [2002.0]]"]


def test_a_chain_of_concatenations_equals_one_list() -> None:
    lines = printed("""
        items = [scalar.multiply(float(i)) for i in range(300)]
        chain = items[0]
        for item in items[1:]:
            chain = chain.concatenate(item)
        print(chain.names() == concatenate(items).names())
        print(values(chain.compile()) == values(concatenate(items).compile()))
    """)
    assert lines == ["True", "True"]


def test_the_limit_counts_the_operations_of_the_user() -> None:
    """The compiler caches each concatenation, which makes its graph deeper."""
    lines = printed("""
        chain = scalar
        for _ in range(1250):
            chain = chain.concatenate(scalar).sum()
        print(values(chain.compile()))
    """)
    assert lines == ["[[1251.0], [2502.0]]"]


def test_a_chain_through_caches_compiles() -> None:
    """Each cache reads the one before it, and an edge fill computes all of them."""
    lines = printed("""
        caches = [scalar.cache("0")]
        for i in range(200):
            previous = cached_scalar(str(i), 1)
            caches.append(previous.add(1.0).cache(str(i + 1)))
        last = cached_scalar("200", 1).shift([-1], cross=False).finalize_shift("edge")
        kernel = concatenate([last, *caches]).compile()
        print([row[0] for row in values(kernel)])
    """)
    assert lines == ["[201.0, 201.0]"]


def test_a_longer_chain_raises_an_error_that_names_a_way_out() -> None:
    lines = printed("""
        # The compiler caches the sum, and rewrites the whole chain for it.
        shared = scalar.multiply(2.0).add(1.0)
        chain = shared.add(shared, cross=False)
        for _ in range(2_500):
            chain = chain.add(1.0)
        for function in (chain.compile, chain.names):
            error = message(function)
            print("more than 2500 operations" in error, "concatenate([" in error)
    """)
    assert lines == ["True True", "True True"]


def test_a_chain_in_a_config_compiles() -> None:
    lines = printed("""
        steps = ["x = x.add(1.0)"] * 1000
        config = "\\n".join([HEADER, "x = Scalar('a', 1)", *steps, "x.compile()"])
        print(values(load_config_str(config)))
        print(validate_config_str(config).num_features)
    """)
    assert lines == ["[[1001.0], [1002.0]]", "1"]


def test_a_longer_chain_in_a_config_raises_an_error() -> None:
    lines = printed("""
        steps = ["x = x.add(1.0)"] * 2_501
        config = "\\n".join([HEADER, "x = Scalar('a', 1)", *steps, "x.compile()"])
        for function in (load_config_str, validate_config_str):
            print("more than 2500 operations" in message(function, config))
    """)
    assert lines == ["True", "True"]
