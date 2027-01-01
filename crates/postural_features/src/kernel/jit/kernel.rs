//! Compiled native code and the function to call it.

use inkwell::context::Context;

use super::JitContext;

/// All caches and all features of the main expression: fn(ctx, output).
///
/// The function stores the tables and the batches of each section in the context.
pub(super) type ExecuteAllFn = unsafe extern "C" fn(*mut JitContext, *mut f64);

/// Compiled native code.
pub(crate) struct JitKernel {
    /// The compiled code is valid as long as its context lives.
    pub(super) _context: Box<Context>,
    pub(super) execute_all: ExecuteAllFn,
    /// Instructions times lanes, over all batches of a timestamp.
    #[cfg(test)]
    pub(crate) evaluated_values: usize,
}

// SAFETY: the function pointer addresses code that nothing changes after compiling.
unsafe impl Send for JitKernel {}
unsafe impl Sync for JitKernel {}

impl JitKernel {
    /// Compute all features of a timestamp.
    ///
    /// # Safety
    /// - The context contains valid pointers to the sources and their strides.
    /// - `output` has a place for each value of the main expression.
    #[inline]
    pub(crate) unsafe fn execute_all(&self, ctx: &mut JitContext, output: *mut f64) {
        // SAFETY: the caller guarantees both.
        unsafe { (self.execute_all)(ctx, output) }
    }
}
