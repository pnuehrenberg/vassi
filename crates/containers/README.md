# containers

Combines tracks, annotations, features and predictions of groups of animals. A `Dataset`
contains `Group`s, and a group contains `Individual`s or `Dyad`s. An `Extractor` computes
features for them, and a `Sampler` draws the timestamps for the training. A classifier
implements the trait `Model`.

This crate uses `columnar_store`, `trajectory`, `tabular_intervals` and
`postural_features`, and its Python bindings use `py_backed_ndarray`. `vassi` uses this
crate. It is a part of vassi and does not have a stable interface of its own.

Tests: `cargo test -p containers`
