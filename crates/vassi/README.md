# vassi

Builds `vassi.core`, the compiled module of the Python package in
[`python/vassi`](../../python/vassi). It registers the Python classes of `containers` and
of the crates that `containers` uses, and adds the clipboard for
`vassi document --clipboard`.

This crate uses `containers`. It does not have an interface for Rust.

The tests of the module are in Python, in [`python/tests`](../../python/tests):
`uv run pytest`
