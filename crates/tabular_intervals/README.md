# tabular_intervals

Tables of intervals, each with a start, a stop and further columns such as the behavior
and the actor. `IntervalTable<Float>` has bounds in seconds, for example, and
`quantize` converts them to the timestamps of an `IntervalTable<Integer>`. Both sort,
merge and clip intervals, and read and write CSV and Arrow files. The table of integers
also resolves overlaps and fills gaps.

This crate uses `columnar_store`, and `containers` uses this crate. Its Python bindings
use `py_backed_ndarray`. It is a part of vassi and does not have a stable interface of its
own.

Tests: `cargo test -p tabular_intervals`
