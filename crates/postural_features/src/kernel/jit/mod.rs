//! Generates native code from bytecode with LLVM.
//!
//! The code computes as many features at once as a vector has lanes, see
//! `simd::SimdConfig`.

mod compiler;
mod emit_ops;
mod kernel;
mod loads;
mod rows;
mod select;
pub(crate) mod simd;
pub(crate) mod utils;

pub use compiler::{JitCompiler, JitError};
pub use kernel::JitKernel;

/// Byte offsets of the fields of JitContext, for the generated code.
pub mod ctx_offsets {
    pub const T: usize = 0;
    pub const K_BASE: usize = 8;
    pub const SOURCES: usize = 16;
    pub const T_LEN: usize = 24;
    pub const LOAD_RESOLVED: usize = 32;
    pub const SHIFT_RESOLVED: usize = 40;
    pub const NUM_FEATURES: usize = 48;
    pub const SOURCE_STRIDES: usize = 56;
    pub const STATIC_SOURCES: usize = 64;
    pub const STATIC_LOAD_RESOLVED: usize = 72;
    pub const STATIC_SOURCE_STRIDES: usize = 80;
    pub const CONCAT_SELECT_RESOLVED: usize = 88;
    pub const FLATTEN_SELECT_RESOLVED: usize = 96;
    pub const ABS_SELECT_RESOLVED: usize = 104;
    pub const CACHE_PTRS: usize = 112;
}

/// Sizes and field offsets of the other structs the generated code reads.
pub mod struct_layout {
    pub const LOAD_RESOLVED_SIZE: usize = 16;
    pub const LOAD_RESOLVED_SHIFT_OFFSET: usize = 8;
    pub const SOURCE_STRIDES_SIZE: usize = 16;
    pub const SOURCE_STRIDES_N_STRIDE_OFFSET: usize = 8;
    pub const COORD_Y_OFFSET: usize = 8;
}

/// What the generated code gets for each batch of features of a timestamp.
///
/// All pointers must remain valid for the duration of the call.
#[repr(C)]
pub struct JitContext {
    /// Timestamp to compute
    pub t: usize,
    /// First feature of the batch
    pub k_base: usize,
    /// Address of each source. A source has the shape T×N×2, or T×N×1 for scalars
    pub sources: *const *const f64,
    /// Number of timestamps of the input
    pub t_len: usize,
    /// `load_resolved[load_idx][k]`: the point the feature k reads and its time shift
    pub load_resolved: *const *const LoadResolved,
    /// `shift_resolved[shift_idx][k]`: the time span the feature k is divided by
    pub shift_resolved: *const *const f64,
    /// Number of features, which bounds the last batch
    pub num_features: usize,
    /// `source_strides[source_idx]`
    pub source_strides: *const SourceStrides,
    /// Address of each static source. A source has the shape N×2, or N×1 for scalars
    pub static_sources: *const *const f64,
    /// `static_load_resolved[load_idx][k]`: the point the feature k reads
    pub static_load_resolved: *const *const usize,
    /// `static_source_strides[source_idx]`: stride of the point axis, in bytes
    pub static_source_strides: *const usize,
    /// `concat_select_resolved[select_idx][k]`: 1 where the feature k comes from the left operand
    pub concat_select_resolved: *const *const u8,
    /// `flatten_select_resolved[select_idx][k]`: 1 for x, 0 for y
    pub flatten_select_resolved: *const *const u8,
    /// `abs_select_resolved[select_idx][k]`: 1 where the absolute value is taken
    pub abs_select_resolved: *const *const u8,
    /// Cache buffers: [xs0, ys0, xs1, ys1, ...]. The y pointer of a scalar cache is
    /// null, and so is the whole field without caches.
    pub cache_ptrs: *const *const f64,
}

/// What a load reads for one feature.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct LoadResolved {
    /// Point of the source
    pub n_idx: usize,
    /// Time shift
    pub shift: i32,
}

/// Strides of a source, in bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SourceStrides {
    /// Stride of the time axis
    pub t_stride: usize,
    /// Stride of the point axis
    pub n_stride: usize,
}

impl JitContext {
    /// Create a new JIT context.
    ///
    /// # Safety
    /// All pointers must be valid and remain valid for the lifetime of the context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn new(
        t: usize,
        k_base: usize,
        sources: *const *const f64,
        t_len: usize,
        load_resolved: *const *const LoadResolved,
        shift_resolved: *const *const f64,
        num_features: usize,
        source_strides: *const SourceStrides,
        static_sources: *const *const f64,
        static_load_resolved: *const *const usize,
        static_source_strides: *const usize,
        concat_select_resolved: *const *const u8,
        flatten_select_resolved: *const *const u8,
        abs_select_resolved: *const *const u8,
        cache_ptrs: *const *const f64,
    ) -> Self {
        Self {
            t,
            k_base,
            sources,
            t_len,
            load_resolved,
            shift_resolved,
            num_features,
            source_strides,
            static_sources,
            static_load_resolved,
            static_source_strides,
            concat_select_resolved,
            flatten_select_resolved,
            abs_select_resolved,
            cache_ptrs,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::offset_of;

    #[test]
    fn test_jit_context_size() {
        assert_eq!(std::mem::size_of::<JitContext>(), 8 * 15);
    }

    #[test]
    fn test_load_resolved_size() {
        // usize + i32, but padded to alignment
        assert_eq!(std::mem::size_of::<LoadResolved>(), 16); // usize(8) + i32(4) + padding(4)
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
            ctx_offsets::LOAD_RESOLVED,
            offset_of!(JitContext, load_resolved)
        );
        assert_eq!(
            ctx_offsets::SHIFT_RESOLVED,
            offset_of!(JitContext, shift_resolved)
        );
        assert_eq!(
            ctx_offsets::NUM_FEATURES,
            offset_of!(JitContext, num_features)
        );
        assert_eq!(
            ctx_offsets::SOURCE_STRIDES,
            offset_of!(JitContext, source_strides)
        );
        assert_eq!(
            ctx_offsets::STATIC_SOURCES,
            offset_of!(JitContext, static_sources)
        );
        assert_eq!(
            ctx_offsets::STATIC_LOAD_RESOLVED,
            offset_of!(JitContext, static_load_resolved)
        );
        assert_eq!(
            ctx_offsets::STATIC_SOURCE_STRIDES,
            offset_of!(JitContext, static_source_strides)
        );
        assert_eq!(
            ctx_offsets::CONCAT_SELECT_RESOLVED,
            offset_of!(JitContext, concat_select_resolved)
        );
        assert_eq!(
            ctx_offsets::FLATTEN_SELECT_RESOLVED,
            offset_of!(JitContext, flatten_select_resolved)
        );
        assert_eq!(
            ctx_offsets::ABS_SELECT_RESOLVED,
            offset_of!(JitContext, abs_select_resolved)
        );
        assert_eq!(ctx_offsets::CACHE_PTRS, offset_of!(JitContext, cache_ptrs));
    }

    #[test]
    fn test_struct_layout_constants() {
        assert_eq!(
            struct_layout::LOAD_RESOLVED_SIZE,
            std::mem::size_of::<LoadResolved>()
        );
        assert_eq!(
            struct_layout::LOAD_RESOLVED_SHIFT_OFFSET,
            offset_of!(LoadResolved, shift)
        );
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
