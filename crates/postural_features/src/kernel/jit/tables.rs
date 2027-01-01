//! Reads the tables of a section in the compiled code.
//!
//! The code reads a table where its [`Section`](crate::physical::Section) has it in memory.
//! [`JitKernel`](super::JitKernel) keeps the sections.
//!
//! In the module, a table is a symbol with its address as the name. The code could also
//! contain the address as a number. LLVM then computes one address from another, and a
//! reduction over 900 values of a cache takes twice as long to compile.

use inkwell::GlobalVisibility;
use inkwell::execution_engine::ExecutionEngine;
use inkwell::module::Module;
use inkwell::types::BasicType;
use inkwell::values::{BasicValueEnum, IntValue};

use super::loads::LlvmEnv;

/// Load a value from the entry of the feature `k` in a `table` of a section. The value is
/// `offset` bytes behind the start of the entry.
pub(super) fn emit_table_entry<'ctx, T>(
    env: &LlvmEnv<'_, 'ctx>,
    table: &[T],
    offset: usize,
    k: IntValue<'ctx>,
    value_type: impl BasicType<'ctx>,
    name: &str,
) -> BasicValueEnum<'ctx> {
    let LlvmEnv {
        context,
        module,
        builder,
    } = *env;
    let i8_type = context.i8_type();
    let index = |index: usize| context.i64_type().const_int(index as u64, false);

    let address = table.as_ptr().expose_provenance().to_string();
    let symbol = module.get_global(&address).unwrap_or_else(|| {
        let symbol = module.add_global(i8_type, None, &address);
        // Without this, the code for Linux on ARM looks up the address in an array that has to
        // be within 4 GB, and nothing ensures that. On x86-64, this makes the code slower.
        if cfg!(all(target_os = "linux", target_arch = "aarch64")) {
            symbol.set_visibility(GlobalVisibility::Hidden);
        }
        symbol
    });
    let start = builder.build_int_mul(k, index(size_of::<T>()), "entry");
    let place = builder.build_int_add(start.unwrap(), index(offset), "value_place");
    // SAFETY: the table has an entry for each feature of the section.
    let value = unsafe {
        builder.build_gep(
            i8_type,
            symbol.as_pointer_value(),
            &[place.unwrap()],
            "value_address",
        )
    };
    builder
        .build_load(value_type, value.unwrap(), name)
        .unwrap()
}

/// Tell the engine of `module` the address of each table.
pub(super) fn locate_tables<'ctx>(module: &Module<'ctx>, engine: &ExecutionEngine<'ctx>) {
    for symbol in module.get_globals() {
        let address = symbol.get_name().to_str().ok();
        let address = address.and_then(|address| address.parse().ok());
        engine.add_global_mapping(&symbol, address.expect("each global is a table"));
    }
}
