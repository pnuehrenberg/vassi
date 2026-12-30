//! Text files for the Python modules of vassi, which import the function from `vassi.core`.

use std::io::Write;
use std::path::PathBuf;

use pyo3::prelude::*;

use crate::Result;
use crate::storage::replace_file;

/// Create or replace a text file in UTF-8, as [`replace_file`] does.
#[pyfunction]
pub fn write_text(py: Python<'_>, path: PathBuf, text: &str) -> Result<()> {
    // The methods that write tables do not release the GIL. A table can share its memory
    // with a numpy array, which another thread could change.
    py.detach(|| replace_file(&path, None, |mut file| Ok(file.write_all(text.as_bytes())?)))
        .map_err(|err| err.of_writing(&path))
}
