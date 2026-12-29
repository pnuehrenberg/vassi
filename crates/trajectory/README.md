# trajectory

Adds timestamps, individuals and groups to the tables of `columnar_store`. `Schema` names
the columns that contain them, and sets the time between two rows. A `TimestampedView` is
a selection of rows, and a `TrajectoryView` contains the sorted rows of one individual. It
interpolates gaps and converts timestamps to integers.

This crate uses `columnar_store`, and `containers` uses this crate. Its Python bindings
use `py_backed_ndarray`. It is a part of vassi and does not have a stable interface of its
own.

Tests: `cargo test -p trajectory`
