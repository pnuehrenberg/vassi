# py_backed_ndarray

Shares arrays between numpy and Rust without a copy. `PyBackedArray` wraps an array of
numpy for Rust, and `rust_backed_numpy_array` shows an array of Rust to Python as a numpy
array. `read_array` accepts any memory layout and copies the array only if it has to.

The Python bindings of `columnar_store`, `trajectory`, `tabular_intervals`,
`postural_features` and `containers` use this crate. It does not use another crate of
vassi. It is a part of vassi and does not have a stable interface of its own.

The tests need Python and numpy. Run them by the name of their file in `tests/`:
`just test-rust --test test_view`
