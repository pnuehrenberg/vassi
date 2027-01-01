# Rust

## Errors

- Library code returns a `Result` or an `Option`. It does not call `unwrap()`.
- If earlier code makes an error impossible, write `expect("<reason>")` or `panic!` with a
  message that names the broken assumption.
- Tests can call `unwrap()`. The code that builds LLVM instructions, in
  `crates/postural_features/src/kernel/jit/`, also does.
- `impl From<...> for PyErr` in `src/python/` maps the errors of a crate to Python exceptions.
  Give a new error the Python class there.

## Tests

- Tests of private functions are in the same file, in `#[cfg(test)] mod tests`, or in a file
  `tests.rs` beside a large module.
- Tests of the public functions are in `crates/<crate>/tests/`. Their shared functions are in
  `tests/common/mod.rs`.
- Tests of the Python interface are in `python/tests/<crate>/`.

A crate also has to work without Python. Run its tests with `cargo test -p <crate>`, for
example `cargo test -p trajectory --test workflow`.

## Bindings

- Each crate except `py_backed_ndarray` has a feature `python`, which compiles
  `src/python/`. Without it, the crate does not depend on PyO3.
- Only `crates/vassi` has the feature `pymodule` and builds a Python module. maturin turns the
  feature on. Rust tests do not link with it.
- Add a new class or function to `register_classes` in `src/python/mod.rs` of its crate.
  `containers` calls `register_classes` of the crates below it, and `vassi` that of
  `containers`. Then export the name in the `__init__.py` of its Python package.
- Above each documented binding are two comments. The first one names the symbol and the
  stub with its docstring. The second one is a summary in one line.

  ```rust
  //  @pyi-doc:DataStore.column:python/vassi/columnar_store/store/__init__.pyi
  /// Return a column as a read-only numpy array.
  fn column<'py>(&self, py: Python<'py>, key: &str) -> PyResult<Bound<'py, PyAny>> {
  ```

  `python/tests/test_pyi_doc_comments.py` compares the first comment with the stubs. No test
  compares the summary. Change it together with the docstring.
- Raise the versions of `ndarray`, `numpy` and `pyo3` together. A version of the crate
  `numpy` works only with some versions of the other two.

## Design of the crates

- **`py_backed_ndarray`** is only for the bindings. `PyBackedArray` makes the numpy array
  read-only, because Rust reads its memory without a copy. Code outside of `src/python/` gets
  an `ArrayView`.
- **`columnar_store`**: a `DataStore` does not change after its creation, and its methods
  return a new one. A `CollectionView` names the rows with a `Selector` and does not copy
  columns. Threads can share both.
- **`trajectory`**: the type of a view says what is known about its rows, for example
  `TimestampedView<Sorted>` or `TrajectoryView<Complete>`. A method that needs sorted or
  complete rows exists only for these types. Import the types of the storage from
  `columnar_store`.
- **`tabular_intervals`**: `IntervalTable<Float>` and `IntervalTable<Integer>` have different
  methods. `quantize` and `dequantize` convert between them. Name the type in
  `IntervalTable::<Integer>::new(...)`, because the compiler cannot infer it.
- **`containers`**: a container does not change either. A `Sampler` returns a new `Sampler`
  after a draw. Annotated and predicted containers are separate types, as for the views
  above. An `Extractor` gets an element, the row numbers and the output array. It does not
  know the sampling.
- **`postural_features`**: an `ExprBuilder` builds a tree of `LogicalNode`s, which becomes
  `OpNode`s, `ByteCode` and then machine code from LLVM. The machine code computes one
  timestamp. `physical/section.rs` divides the features into sections that run the same
  instructions. Each section has small functions, which compute several features at once.
  Only caches store intermediate results in arrays. Points, vectors and scalars are
  different types, and so are static and shifted expressions.
- LLVM compiles the kernels when a script runs. It uses only instructions that every x86-64
  processor has. Keep it this way. In measurements, kernels with AVX-512 were slower, and
  kernels with AVX2 were about as fast.

## Functions in config files

A config file has the functions, methods and properties of `vassi.postural_features`. If you
add one to the Python package, add it to the config files as well:

1. Implement it in `crates/postural_features/src/config/functions/` with `config_function!`,
   or in `config/methods/` with `config_method!` or `config_property!`. Functions with the
   same arguments share their code in `config/dispatch.rs`.
2. Add it to `FUNCTIONS`, `METHODS` or `PROPERTIES` in `config/registry.rs`.
3. Test it in `crates/postural_features/tests/config.rs` and in
   `python/tests/postural_features/test_config.py`.

`python/tests/postural_features/test_config_registry_parity.py` compares both lists of names.
It also lists the names that config files do not have, with the reasons.
