//! Makes the kernel, or its description, of an interpreted config.

use std::sync::Arc;

use crate::kernel::CompileContext;
use crate::kernel::build::{KernelBuildError, build_kernel, lower};
use crate::kernel::slots::{SlotCountError, slot_counts_of};
use crate::logical::LogicalNode;
use crate::physical::SlotCounts;

use super::ConfigInfo;
use super::error::{ConfigError, ConfigErrorKind};
use super::interpreter::ConfigInterpreter;
use super::types::*;

impl ConfigInterpreter {
    /// The one `.compile()` call, or an error for none or several.
    fn ensure_single_compile(&self) -> Result<&(usize, ExprValue), ConfigError> {
        match self.compile_calls.len() {
            0 => Err(ConfigError::new(
                ConfigErrorKind::MissingCompile,
                &self.source_name,
            )),
            1 => Ok(&self.compile_calls[0]),
            _ => {
                let lines: Vec<usize> = self.compile_calls.iter().map(|(l, _)| *l).collect();
                Err(ConfigError::new(
                    ConfigErrorKind::MultipleCompile { lines },
                    &self.source_name,
                ))
            }
        }
    }

    pub fn into_kernel(self) -> Result<super::ConfigKernel, ConfigError> {
        let (_, expr_val) = self.ensure_single_compile()?;
        self.do_compile(expr_val)
    }

    /// Describe the config without generating native code.
    ///
    /// The names, the sources and the cardinality come from the graph as it was
    /// written. The counts come from the graph that is compiled.
    pub fn into_config_info(self) -> Result<ConfigInfo, ConfigError> {
        let (_, expr_val) = self.ensure_single_compile()?;
        // First, because it refuses a graph that is too deep for the other steps.
        let counts = self.count_slots(&expr_val.node)?;
        let ctx = CompileContext::from_ast(&expr_val.node);
        let dimensionality = expr_val.ty.geom.dimensionality();
        let names = crate::logical::names::derive_names(&expr_val.node, 4, 4).unwrap_or_default();
        Ok(ConfigInfo {
            num_features: expr_val.node.cardinality(),
            dimensionality,
            required_sources: ctx.required_sources(),
            required_static_sources: ctx.required_static_sources(),
            is_static: expr_val.ty.dim == DimKind::Static,
            names,
            num_instructions: counts.instructions,
            num_loads: counts.loads + counts.static_loads,
            num_cache_loads: counts.cache_loads,
            num_selects: counts.selects,
        })
    }

    /// Count what the graph compiles to after the elimination pass.
    fn count_slots(&self, node: &Arc<LogicalNode>) -> Result<SlotCounts, ConfigError> {
        lower(node, |node| {
            slot_counts_of(node, &CompileContext::from_ast(node)).map_err(|err| match err {
                SlotCountError::Compile(e) => e.to_string(),
                SlotCountError::Overflow(e) => e.to_string(),
            })
        })
        .unwrap_or_else(|err| Err(err.to_string()))
        .map_err(|message| {
            ConfigError::new(ConfigErrorKind::Compilation(message), &self.source_name)
        })
    }

    pub(crate) fn do_compile(
        &self,
        expr_val: &ExprValue,
    ) -> Result<super::ConfigKernel, ConfigError> {
        let ast = Arc::clone(&expr_val.node);
        let as_config_error = |err: KernelBuildError| {
            ConfigError::new(
                ConfigErrorKind::Compilation(err.to_string()),
                &self.source_name,
            )
        };

        match expr_val.ty.dim {
            DimKind::Temporal => Ok(super::ConfigKernel::Temporal(
                build_kernel(ast).map_err(as_config_error)?,
            )),
            DimKind::Static => Ok(super::ConfigKernel::Static(
                build_kernel(ast).map_err(as_config_error)?,
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::jit::JitError;
    use crate::physical::{ShiftArityMismatch, SlotKind, SlotOverflow};

    /// The message contains the explanation of the error, not its Rust fields.
    #[test]
    fn jit_error_reports_its_explanation_not_its_debug_form() {
        let err = JitError::TooManySlots(SlotOverflow {
            kind: SlotKind::Load,
        });

        let message = KernelBuildError::Jit(err).to_string();

        assert!(
            message.contains("too many loads"),
            "expected the explanation, got: {message}"
        );
        assert!(
            !message.contains("TooManySlots"),
            "expected no Rust variant name, got: {message}"
        );
    }

    #[test]
    fn shift_arity_mismatch_reports_its_explanation_not_its_debug_form() {
        let err = JitError::UnresolvableShift(ShiftArityMismatch {
            source: "pose".to_string(),
            offsets: vec![-1, -2, -3],
            available: 1,
            requested: 1,
        });

        let message = KernelBuildError::Jit(err).to_string();

        assert!(
            message.contains("read of 'pose'") && message.contains("shift by [-1, -2, -3]"),
            "expected the read and the offsets, got: {message}"
        );
        assert!(
            !message.contains("ShiftArityMismatch"),
            "expected no Rust variant name, got: {message}"
        );
    }

    #[test]
    fn unsupported_platform_reports_its_explanation() {
        let message = KernelBuildError::Jit(JitError::UnsupportedPlatform).to_string();

        assert!(
            message.contains("No supported SIMD instruction set"),
            "expected the explanation, got: {message}"
        );
    }
}
