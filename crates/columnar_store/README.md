# columnar_store

Stores tables whose cells can be arrays, for example the coordinates of all keypoints at
one timestamp. A `Schema` describes the columns, and a `DataStore` contains the data and
reads and writes Arrow files. A store does not change after it was created. A
`CollectionView` is a selection of its rows, without a copy of the data.

`trajectory`, `tabular_intervals` and `containers` use this crate. Its Python bindings use
`py_backed_ndarray`. It is a part of vassi and does not have a stable interface of its own.

Tests: `cargo test -p columnar_store`
