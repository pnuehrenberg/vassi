# Python

## Checks

`just fmt` formats the code with ruff. `just lint` runs ruff and the type checker basedpyright,
which has all of its checks on. `pyproject.toml` lists the exceptions.

- Write types for all arguments and returned values.
- Do not use `Any`. Write `object`, a type variable or a `Protocol`.

## Dependencies between modules

- Modules do not import each other in a circle. The order of the packages is
  `columnar_store`, then `trajectory` and `tabular_intervals`, then `containers`, then
  `optimization` and `review`. `postural_features` comes before `containers`. A package
  imports only from those before it.
- Low modules contain functions that depend only on their arguments and do not change
  anything outside. Higher modules combine them.
- If several modules or tests need the same code, write it once as a function and import it.
- `vassi` does not import `stubs_to_runtime`, which users do not have. The generator
  reads the stubs as text and does not import `vassi`.
- Declare every package that `vassi` imports in `pyproject.toml`. scikit-learn, xgboost and
  mpi4py are optional. In `vassi.optimization`, import them in the function that needs them.
  `vassi.review` needs the packages of the extra `review`. If one is missing, its import
  fails with the command that installs them.
  `python/tests/test_dependencies.py` checks both.

## Packages with a stub

The `__init__.py` imports the names from `vassi.core`, lists them in `__all__` and calls
`apply_patches`. This function adds the signatures and docstrings of the stub.

If an annotation in the stub contains a name that is not in `NAMESPACE` of
`python/vassi/_signature_patches.py`, add the name in the `__init__.py`, as
`python/vassi/containers/__init__.py` does. Add it before the import of a package that needs
it.

`python/tests/test_signatures.py` compares the stubs with the compiled code, with the
generated files and with the signatures that users see.

## Pure Python

`vassi.optimization`, `vassi.review`, `vassi.doc_fixtures` and `vassi.containers.protocols`
do not have a stub. Their types and docstrings are in the `.py` files.

## Tests

- Tests of a compiled package are in `python/tests/<crate>/`, and those of `vassi.review` in
  `python/tests/review/`. Tests of `vassi.optimization`, the documentation and the whole
  package are in `python/tests/`.
- Shared fixtures are in the `conftest.py` of a folder. Other shared code is in modules
  whose names start with `_`, such as `python/tests/_rats_fixtures.py`.
- Tests that start several processes with MPI run only on request:
  `VASSI_RUN_MPI_TESTS=1 just test-python -k test_mpi`. Run them after a change in
  `vassi.optimization`. `mpiexec` and the MPI library come from the package `openmpi` in
  the group `dev`.
- In a SLURM job, run the MPI tests in one task with several CPUs, because `mpiexec` starts
  the processes itself. Set `PRTE_MCA_rmaps_default_mapping_policy=:OVERSUBSCRIBE`, which
  allows more processes than tasks.
