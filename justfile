# The recipes build the compiled module without optimization, which takes less time.
# `uv run`, `uv sync` and `pip install` outside of a recipe build it with optimization.
export MATURIN_PEP517_ARGS := "--profile dev"

# The documentation cuts off longer lines of code in a notebook.
notebook_width := "77"

# Everything that has to pass before a commit. The generated files come first, because
# the next steps format and check them.
ci: signatures fmt lint test

# Generate the signatures and docstrings of the package from its stubs
signatures:
    uv run python -m stubs_to_runtime python/vassi

# Format the code and fix what the linter can fix
fmt:
    cargo fmt --all
    uv run ruff format
    uv run ruff format --line-length {{notebook_width}} examples/*.ipynb
    uv run ruff check --fix

# Run `just lint` before each push. This recipe is needed once in each clone.
hooks:
    git config core.hooksPath .githooks

# Check the format, the code and the types. The crates also have to compile without
# their Python bindings.
lint:
    cargo fmt --all --check
    uv run cargo clippy --all-targets -- -D warnings
    uv run cargo clippy --all-targets --all-features -- -D warnings
    uv run ruff format --check
    uv run ruff format --check --line-length {{notebook_width}} examples/*.ipynb
    uv run ruff check
    uv run basedpyright

# Run the tests in Rust and in Python. `just review` and `rules/python.md` have the others.
test: test-rust test-python

# Run the Rust tests, which load the library of the Python interpreter
test-rust *args:
    LD_LIBRARY_PATH="$(uv run python -c 'import sysconfig; print(sysconfig.get_config_var("LIBDIR"))')" \
        uv run cargo test --features python {{args}}

# Run the tests of the package and of the generator
test-python *args:
    uv run pytest {{args}}

# Run the notebooks in examples/ again and store their output. The first run downloads
# the data.
examples:
    uv run --with ipykernel --with ipywidgets --with nbconvert \
        jupyter nbconvert --to notebook --execute --inplace \
        --ExecutePreprocessor.record_timing=False examples/*.ipynb

# Build the page of vassi.review
frontend:
    uv run npm --prefix frontend ci
    uv run npm --prefix frontend run build

# Check the page of vassi.review and test it in Google Chrome
review: frontend
    uv run npm --prefix frontend run format:check
    uv run npm --prefix frontend run check
    uv run npm --prefix frontend test
    VASSI_RUN_BROWSER_TESTS=1 uv run pytest python/tests/review/test_browser.py

# Build the documentation in docs/_build. `-E` reads every docstring again. The live
# example is only on the page if `just frontend` has run before.
docs: signatures
    if [ -f python/vassi/review/static/review.js ]; then uv run python docs/review_example.py; fi
    uv run sphinx-build -E -b html docs docs/_build
