//! Generates native code from bytecode with LLVM.
//!
//! The code computes the features of a section in batches with a lane for each. A full
//! batch has the lanes of `simd::SimdConfig`.

mod compiler;
mod emit_ops;
mod kernel;
mod loads;
mod rows;
mod select;
pub(crate) mod simd;
mod tables;
pub(crate) mod utils;

pub(crate) use compiler::JitCompiler;
pub use compiler::JitError;
pub(crate) use kernel::JitKernel;

/// Byte offsets of the fields of JitContext, for the generated code.
mod ctx_offsets {
    pub const T: usize = 0;
    pub const K_BASE: usize = 8;
    pub const SOURCES: usize = 16;
    pub const T_LEN: usize = 24;
    pub const SOURCE_STRIDES: usize = 32;
    pub const STATIC_SOURCES: usize = 40;
    pub const STATIC_SOURCE_STRIDES: usize = 48;
    pub const CACHE_VALUES: usize = 56;
}

/// Sizes and field offsets of the other structs the generated code reads.
mod struct_layout {
    pub const SOURCE_STRIDES_SIZE: usize = 16;
    pub const SOURCE_STRIDES_N_STRIDE_OFFSET: usize = 8;
    pub const COORD_Y_OFFSET: usize = 8;
}

/// What the generated code gets for a timestamp.
///
/// `execute_all` stores the batch and the buffer of the caches in it.
#[repr(C)]
pub(crate) struct JitContext {
    /// Timestamp to compute
    pub t: usize,
    /// First feature of the batch, counted in its section
    pub k_base: usize,
    /// Address of each source. A source has the shape T×N×2, or T×N×1 for scalars
    pub sources: *const *const f64,
    /// Number of timestamps of the input
    pub t_len: usize,
    /// `source_strides[source_idx]`
    pub source_strides: *const SourceStrides,
    /// Address of each static source. A source has the shape N×2, or N×1 for scalars
    pub static_sources: *const *const f64,
    /// `static_source_strides[source_idx]`: stride of the point axis, in bytes
    pub static_source_strides: *const usize,
    /// The values of all caches, see [`CachePlace`](loads::CachePlace)
    pub cache_values: *mut f64,
}

/// Strides of a source, in bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct SourceStrides {
    /// Stride of the time axis
    pub t_stride: usize,
    /// Stride of the point axis
    pub n_stride: usize,
}

impl JitContext {
    /// The context of the first timestamp, with the sources.
    ///
    /// # Safety
    /// All pointers must be valid and remain valid for the lifetime of the context.
    pub(crate) unsafe fn new(
        sources: *const *const f64,
        t_len: usize,
        source_strides: *const SourceStrides,
        static_sources: *const *const f64,
        static_source_strides: *const usize,
    ) -> Self {
        Self {
            t: 0,
            k_base: 0,
            sources,
            t_len,
            source_strides,
            static_sources,
            static_source_strides,
            cache_values: std::ptr::null_mut(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::offset_of;

    #[test]
    fn test_jit_context_size() {
        assert_eq!(std::mem::size_of::<JitContext>(), 8 * 8);
    }

    #[test]
    fn test_source_strides_size() {
        assert_eq!(std::mem::size_of::<SourceStrides>(), 16); // 2 x usize
    }

    #[test]
    fn test_ctx_offsets_match_struct() {
        assert_eq!(ctx_offsets::T, offset_of!(JitContext, t));
        assert_eq!(ctx_offsets::K_BASE, offset_of!(JitContext, k_base));
        assert_eq!(ctx_offsets::SOURCES, offset_of!(JitContext, sources));
        assert_eq!(ctx_offsets::T_LEN, offset_of!(JitContext, t_len));
        assert_eq!(
            ctx_offsets::SOURCE_STRIDES,
            offset_of!(JitContext, source_strides)
        );
        assert_eq!(
            ctx_offsets::STATIC_SOURCES,
            offset_of!(JitContext, static_sources)
        );
        assert_eq!(
            ctx_offsets::STATIC_SOURCE_STRIDES,
            offset_of!(JitContext, static_source_strides)
        );
        assert_eq!(
            ctx_offsets::CACHE_VALUES,
            offset_of!(JitContext, cache_values)
        );
    }

    #[test]
    fn test_struct_layout_constants() {
        assert_eq!(
            struct_layout::SOURCE_STRIDES_SIZE,
            std::mem::size_of::<SourceStrides>()
        );
        assert_eq!(
            struct_layout::SOURCE_STRIDES_N_STRIDE_OFFSET,
            offset_of!(SourceStrides, n_stride)
        );
        // COORD_Y_OFFSET is 8 bytes (size of f64 for x coordinate)
        assert_eq!(struct_layout::COORD_Y_OFFSET, std::mem::size_of::<f64>());
    }
}
