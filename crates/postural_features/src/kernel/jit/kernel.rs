//! Compiled native code and the functions to call it.

use inkwell::context::Context;

use super::JitContext;

/// One batch of a vector expression: fn(ctx, out_xs, out_ys)
pub(super) type VectorFn = unsafe extern "C" fn(*const JitContext, *mut f64, *mut f64);

/// One batch of a scalar expression: fn(ctx, out)
pub(super) type ScalarFn = unsafe extern "C" fn(*const JitContext, *mut f64);

/// All caches and all features of the main expression: fn(ctx, output).
///
/// The function stores the tables and the batch of each section in the context.
pub(super) type ExecuteAllFn = unsafe extern "C" fn(*mut JitContext, *mut f64);

/// Compiled native code.
///
/// A kernel without caches has a function for a full batch, and one for the last
/// batch that checks each lane against the number of features. A kernel with
/// caches has `execute_all` alone.
pub struct JitKernel {
    /// The compiled code is valid as long as its context lives.
    pub(super) _context: Box<Context>,
    pub(super) vector_fn_full: Option<VectorFn>,
    pub(super) vector_fn_partial: Option<VectorFn>,
    pub(super) scalar_fn_full: Option<ScalarFn>,
    pub(super) scalar_fn_partial: Option<ScalarFn>,
    /// Whether output is scalar
    pub(super) is_scalar: bool,
    /// Number of SIMD lanes (2 for SSE4/NEON, 4 for AVX2)
    pub(super) lanes: usize,
    /// Set for a kernel with caches.
    pub(super) execute_all: Option<ExecuteAllFn>,
}

// SAFETY: the function pointers address code that nothing changes after compiling.
unsafe impl Send for JitKernel {}
unsafe impl Sync for JitKernel {}

impl JitKernel {
    #[inline]
    unsafe fn execute_inner(
        &self,
        ctx: &JitContext,
        out_xs: &mut [f64; 4],
        out_ys: &mut [f64; 4],
        use_partial: bool,
    ) {
        let ctx_ptr = ctx as *const JitContext;
        if self.is_scalar {
            let f = if use_partial {
                self.scalar_fn_partial
            } else {
                self.scalar_fn_full
            };
            if let Some(f) = f {
                unsafe { f(ctx_ptr, out_xs.as_mut_ptr()) };
            }
        } else {
            let f = if use_partial {
                self.vector_fn_partial
            } else {
                self.vector_fn_full
            };
            if let Some(f) = f {
                unsafe { f(ctx_ptr, out_xs.as_mut_ptr(), out_ys.as_mut_ptr()) };
            }
        }
    }

    /// Compute a full batch.
    ///
    /// # Safety
    /// - The context must be valid and all pointers must be properly initialized.
    /// - `k_base + lanes <= num_features` must hold.
    #[inline]
    pub unsafe fn execute_full(
        &self,
        ctx: &JitContext,
        out_xs: &mut [f64; 4],
        out_ys: &mut [f64; 4],
    ) {
        unsafe { self.execute_inner(ctx, out_xs, out_ys, false) }
    }

    /// Compute the last batch, which has fewer features than lanes.
    ///
    /// # Safety
    /// The context must be valid and all pointers must be properly initialized.
    #[inline]
    pub unsafe fn execute_partial(
        &self,
        ctx: &JitContext,
        out_xs: &mut [f64; 4],
        out_ys: &mut [f64; 4],
    ) {
        unsafe { self.execute_inner(ctx, out_xs, out_ys, true) }
    }

    /// Check if output is scalar.
    #[inline]
    pub fn is_scalar(&self) -> bool {
        self.is_scalar
    }

    /// Get the number of SIMD lanes (2 for SSE4/NEON, 4 for AVX2).
    #[inline]
    pub fn lanes(&self) -> usize {
        self.lanes
    }

    /// The function that computes all features of a kernel with caches.
    #[inline]
    pub fn execute_all(&self) -> Option<ExecuteAllFn> {
        self.execute_all
    }
}
