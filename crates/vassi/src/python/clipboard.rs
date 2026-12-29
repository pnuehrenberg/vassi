//! In-process clipboard binding backed by `arboard`.
//!
//! X11 and Wayland make the originating process responsible for serving the
//! clipboard, on a background thread owned by the `Clipboard`. The REPL keeps a
//! process-global `Clipboard` alive (`clipboard_set`) and serves passively for
//! as long as it runs. A short-lived CLI cannot do that, so it forks a detached
//! helper that calls `clipboard_serve`, which serves the content until the
//! clipboard is replaced and then exits, so the foreground returns at once.

use std::sync::{Mutex, OnceLock};

use arboard::Clipboard;
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;

static CLIPBOARD: OnceLock<Mutex<Clipboard>> = OnceLock::new();

fn global_clipboard() -> PyResult<&'static Mutex<Clipboard>> {
    if let Some(existing) = CLIPBOARD.get() {
        return Ok(existing);
    }
    let clipboard = Clipboard::new()
        .map_err(|err| PyRuntimeError::new_err(format!("clipboard unavailable: {err}")))?;
    // A lost race just drops the redundant Clipboard; the GIL serializes calls.
    let _ = CLIPBOARD.set(Mutex::new(clipboard));
    CLIPBOARD
        .get()
        .ok_or_else(|| PyRuntimeError::new_err("clipboard initialization failed"))
}

/// Copy text using the process-global clipboard, returning immediately.
#[pyfunction]
fn clipboard_set(text: String) -> PyResult<()> {
    let clipboard = global_clipboard()?;
    let mut guard = clipboard
        .lock()
        .map_err(|_| PyRuntimeError::new_err("clipboard lock poisoned"))?;
    guard
        .set_text(text)
        .map_err(|err| PyRuntimeError::new_err(format!("clipboard set failed: {err}")))
}

/// Report whether a clipboard backend is available, leaving no state behind.
///
/// Opens and immediately drops a connection, so the caller can fall back to
/// another channel (and skip forking a helper) when there is no display.
#[pyfunction]
fn clipboard_available() -> bool {
    Clipboard::new().is_ok()
}

/// Copy text and serve it until the clipboard is replaced, then return.
///
/// Blocks, so it is meant for a detached background process (the CLI helper),
/// never the foreground. On macOS and Windows the OS owns the data after the
/// copy, so it returns at once.
#[pyfunction]
fn clipboard_serve(py: Python<'_>, text: String) -> PyResult<()> {
    py.detach(move || {
        let mut clipboard = Clipboard::new()
            .map_err(|err| PyRuntimeError::new_err(format!("clipboard unavailable: {err}")))?;
        #[cfg(target_os = "linux")]
        {
            use arboard::SetExtLinux;
            clipboard
                .set()
                .wait()
                .text(text)
                .map_err(|err| PyRuntimeError::new_err(format!("clipboard set failed: {err}")))
        }
        #[cfg(not(target_os = "linux"))]
        {
            clipboard
                .set_text(text)
                .map_err(|err| PyRuntimeError::new_err(format!("clipboard set failed: {err}")))
        }
    })
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(clipboard_set, module)?)?;
    module.add_function(wrap_pyfunction!(clipboard_serve, module)?)?;
    module.add_function(wrap_pyfunction!(clipboard_available, module)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    // arboard requires a display server, absent in CI; assert the module
    // compiles and the registration symbol exists rather than touching a
    // real clipboard.
    #[test]
    fn register_symbol_exists() {
        let _ = super::register;
    }
}
