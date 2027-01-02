# Work on vassi

vassi is a Python package that labels the behavior of tracked animals. It computes features
from their tracks, trains a classifier with annotated intervals, and evaluates its
predictions. Most of the package is written in Rust.

This file is for changes to vassi itself. If you write a script that uses vassi, run
`vassi document` and follow its output.

## Rules

Open the file for your task before the first change. The links do not load the files.

| File | Read it before you change |
|---|---|
| [rules/rust.md](rules/rust.md) | code in `crates/` |
| [rules/python.md](rules/python.md) | Python code or Python tests |
| [rules/docstrings.md](rules/docstrings.md) | a stub or a docstring |
| [rules/review.md](rules/review.md) | `python/vassi/review/` or `frontend/` |
| [rules/guides.md](rules/guides.md) | a guide, a script in `scripts/`, a page in `docs/`, a notebook in `examples/` or a README |

## Layout

| Folder | Contents |
|---|---|
| `crates/` | the Rust code |
| `python/vassi/` | the Python package |
| `frontend/` | the page of `vassi.review` |
| `python/tests/` | the Python tests, with a folder for each crate that has bindings |
| `docs/` | the documentation. `docs/guides` is a link to `python/vassi/_document/prompts` |
| `examples/` | notebooks with public datasets. `docs/examples` is a link to this folder |
| `scripts/` | scripts that convert the files of other tools for vassi. The package does not contain them |
| `tooling/stubs_to_runtime/` | the generator of the signatures and docstrings |

| Crate | Contents | Uses |
|---|---|---|
| `py_backed_ndarray` | numpy arrays in Rust without a copy | |
| `columnar_store` | tables of typed columns, and their files | |
| `trajectory` | tracks | `columnar_store` |
| `tabular_intervals` | tables of intervals | `columnar_store` |
| `postural_features` | features of movement and posture | |
| `containers` | datasets, sampling, training and evaluation | `columnar_store`, `trajectory`, `tabular_intervals`, `postural_features` |
| `vassi` | the compiled module `vassi.core` | `containers` |

The Python bindings of a crate are in its folder `src/python/` and use `py_backed_ndarray`.

## Commands

You need Rust and LLVM 22 ([docs/build_from_source.rst](docs/build_from_source.rst)), and also `uv`,
`just` and `ffmpeg`.

```bash
uv sync                                               # environment in .venv, with vassi
just hooks                                            # checks before each push
just ci                                               # everything that has to pass
just test-rust -p containers --test test_sampling     # one file of Rust tests
just test-python python/tests/containers/test_split.py
just signatures                                       # generated files from the stubs
just docs                                             # pages in docs/_build
just examples                                         # stores the output of the notebooks
```

`just ci` runs `signatures`, `fmt`, `lint` and `test` in this order. The first two change
files. Commit these changes too.

## Steps of a change

1. If the behavior changes, write a test first and see it fail.
2. Change the code. If users see the change in Python, change the stub in
   `python/vassi/**/__init__.pyi` too. The stubs are the source of all signatures and
   docstrings of the compiled classes and functions.
3. Run `just signatures`. It writes `_signatures.py` and `_docstrings.py` beside each stub.
   Do not edit these files.
4. Run `just ci`.
5. Commit one change at a time. The message is a plain English sentence in the present
   tense, without a prefix such as `fix:`. Example: "Declare scipy as a dependency".

Run `just hooks` once in each clone. Git then runs `just lint` before each push, and stops the
push if it fails (`.githooks/pre-push`).

GitHub runs the tests of `just test` on Linux, macOS and Windows for each pull request and for
`main` (`.github/workflows/tests.yml`). On Linux, it also runs `just lint`, `just review` and
the tests with MPI.

To release a version, set it in `pyproject.toml` and `Cargo.toml`, run `just ci`, commit the
two lock files too, and push. Then publish a release on GitHub with the tag `v<version>`.
`.github/workflows/publish.yml` builds the source package and the wheels, and runs the same
tests. Then the owner approves the upload to PyPI. The page of the run has the files. If
GitHub cancels a job because it lacks a free machine, run `gh run rerun <id> --failed`. It
repeats the failed and cancelled jobs, with the files of the other jobs.

## Traps

- Run Rust tests of the bindings with `just test-rust`. `cargo test --features python` does
  not find the library of the Python interpreter.
- `py_backed_ndarray` does not have the feature `python`, and `just test-rust -p` rejects it.
  Name one of its test files without `-p`: `just test-rust --test test_view`.
- Start Python with `uv run`. After a change in Rust, it compiles `vassi.core` again, and
  `.venv/bin/python` does not.
- The recipes compile `vassi.core` without optimization. `uv run` and `uv sync` outside of a
  recipe compile it with optimization, which takes longer after a change in Rust. Run tests
  with `just test-python`, and measure speed with `uv run`.
- An old clone can still have a compiled module for only one version of Python,
  `python/vassi/core.cpython-*.so` (`core.cp3*.pyd` on Windows). Python loads it instead of
  the new module. Delete it.
- `uv build`, and `uv sync --no-dev` in a new environment, fail because uv builds vassi with
  the maturin in `.venv`, which the groups `dev` and `docs` install.
- A newer version of Rust can report more in `just lint`. Correct the code in a commit of its
  own.

## Terms and language

[docs/GLOSSARY.rst](docs/GLOSSARY.rst) defines the terms. Use them with this meaning in names,
messages, comments and documentation:

- An **interval** is one stretch of timestamps in one category. A **bout** is a sequence of
  intervals with short gaps.
- To **score** behavior is to assign it, by a person or by a classifier. To **evaluate**
  predictions is to compare them with annotations, for example with F1 scores.
- A **target** is a set of categories that exclude each other.
- **Unlabeled** time has an unknown behavior. Background is a category.
- A **group** is a set of animals that were observed together. Do not call it a recording.
- A **timestamp** is one point in time. Do not call it a frame. The data can come from any
  source, also without a video.
- A **sample** is one timestamp of one individual or dyad, with its features and, if it is
  annotated, its label. Write "row" only for a row of an array or a table.
- A dyad has an **actor** and a **recipient**. A **neighbor** is any other animal of the group.

Write American English in short sentences with everyday words. Do not put a dash between
two parts of a sentence, and leave out words of praise such as easy or powerful.
Address readers as "you", without "we". Describe the present behavior, without earlier
versions, fixed errors or plans. Write a comment only for something that the code cannot say.
