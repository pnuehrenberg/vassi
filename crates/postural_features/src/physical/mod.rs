//! The lowered graph, its bytecode and the mapping of features.

pub mod bytecode;
mod index_mapper;
mod op_node;
mod section;

pub use bytecode::{
    ByteCode, BytecodeError, Instruction, ResolvedRowMask, ShiftArityMismatch, SlotCounts,
    SlotKind, SlotOverflow, SourceDeclarationConflict, SourceRequirement,
    UnmaterializedCacheOffset, compile_bytecode, compile_bytecode_with_sources,
    count_bytecode_slots,
};
pub(crate) use bytecode::{CacheProgram, Program, emit_program, finalize_bytecode, finalize_cache};
pub use index_mapper::IndexMapper;
pub use op_node::{CacheSlot, OpNode};
pub(crate) use section::{Section, divide_kernel};
