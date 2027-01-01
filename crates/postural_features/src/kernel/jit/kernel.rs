//! Compiled native code and the function to call it.

use inkwell::context::Context;

use super::JitContext;
use crate::physical::Section;

/// All caches and all features of the main expression: fn(ctx, output).
///
/// The function stores the batches of each section in the context.
pub(super) type ExecuteAllFn = unsafe extern "C" fn(*mut JitContext, *mut f64);

/// Compiled native code.
pub(crate) struct JitKernel {
    /// The compiled code is valid as long as its context lives.
    pub(super) _context: Box<Context>,
    /// The sections of all programs, whose tables the compiled code reads.
    pub(super) _programs: Vec<Vec<Section>>,
    pub(super) execute_all: ExecuteAllFn,
    /// Number of values that all caches have together.
    pub(super) num_cache_values: usize,
    /// Instructions times lanes, over all batches of a timestamp.
    #[cfg(test)]
    pub(crate) evaluated_values: usize,
}

// SAFETY: the function pointer addresses code that nothing changes after compiling. The code
// reads the tables of `_programs`. Nothing changes them either, and they have the same
// addresses until the kernel is dropped, also if it is moved. `execute_all` is private, and
// the code cannot run after that.
unsafe impl Send for JitKernel {}
unsafe impl Sync for JitKernel {}

impl JitKernel {
    /// A buffer for the values of all caches. It is on the heap, because its size grows
    /// with the kernel. A kernel without a cache has an empty one.
    pub(crate) fn cache_buffer(&self) -> Vec<f64> {
        vec![0.0; self.num_cache_values]
    }

    /// Compute all features of a timestamp.
    ///
    /// # Safety
    /// - The context contains valid pointers to the sources and their strides.
    /// - `cache_values` comes from [`cache_buffer`](Self::cache_buffer) of this kernel.
    /// - `output` has a place for each value of the main expression.
    #[inline]
    pub(crate) unsafe fn execute_all(
        &self,
        ctx: &mut JitContext,
        cache_values: &mut [f64],
        output: *mut f64,
    ) {
        ctx.cache_values = cache_values.as_mut_ptr();
        // SAFETY: the caller guarantees all of them.
        unsafe { (self.execute_all)(ctx, output) }
    }
}
