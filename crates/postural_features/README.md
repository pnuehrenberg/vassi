# postural_features

Computes features of movement and posture, such as distances, speeds and angles, from the
coordinates of keypoints. An `ExprBuilder` describes the features. `compile()` turns the
description into a `Kernel`, a function that LLVM compiles while the script runs, and
`Kernel::compute` applies it to `InputData`. The module `config` reads the description
from a file.

`containers` uses this crate. Its Python bindings use `py_backed_ndarray`. It needs LLVM
22, see [Build from source](../../docs/build_from_source.rst). It is a part of vassi and does not
have a stable interface of its own.

Tests: `cargo test -p postural_features`
