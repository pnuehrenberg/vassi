//! Building a kernel from a logical graph.
//!
//! Every entry point that makes a kernel calls [`build_kernel`]: the two
//! `ExprBuilder::compile` methods, the two Python helpers and
//! `ConfigInterpreter::do_compile`. They differ in the kernel type, a parameter
//! with the impl [`BuildableKernel`], and in the error they make of a
//! [`KernelBuildError`].

use std::sync::Arc;

use crate::builder::has_cache_nodes;
use crate::kernel::cse::eliminate_common_subexpressions;
use crate::kernel::jit::JitError;
use crate::kernel::{
    CompileContext, CompileError, CompiledExpression, CompiledNode, Kernel, StaticKernel, compile,
    compile_with_caches,
};
use crate::logical::LogicalNode;
use crate::logical::depth::{checked_depth, depth, with_stack_of};

/// A failure while building a kernel.
#[derive(Debug)]
pub(crate) enum KernelBuildError {
    /// The logical graph is too deep.
    Depth(String),
    /// Lowering the logical graph to an `OpNode` tree failed.
    Compile(CompileError),
    /// Generating native code from the lowered tree failed.
    Jit(JitError),
}

impl std::fmt::Display for KernelBuildError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            KernelBuildError::Depth(message) => f.write_str(message),
            KernelBuildError::Compile(err) => err.fmt(f),
            KernelBuildError::Jit(err) => err.fmt(f),
        }
    }
}

impl From<KernelBuildError> for CompileError {
    fn from(err: KernelBuildError) -> Self {
        match err {
            KernelBuildError::Depth(message) => CompileError::Jit(message),
            KernelBuildError::Compile(err) => err,
            KernelBuildError::Jit(err) => CompileError::from(err),
        }
    }
}

/// A kernel type that [`build_kernel`] can make, with or without caches.
pub(crate) trait BuildableKernel: Sized + Send {
    /// Build from a graph with caches, lowered by `compile_with_caches`.
    fn cached(
        compiled: CompiledExpression,
        ctx: &CompileContext,
        ast: Arc<LogicalNode>,
    ) -> Result<Self, JitError>;

    /// Build from a graph with no caches, lowered by `compile`.
    fn uncached(
        compiled: CompiledNode,
        ctx: &CompileContext,
        ast: Arc<LogicalNode>,
    ) -> Result<Self, JitError>;
}

impl BuildableKernel for Kernel {
    fn cached(
        compiled: CompiledExpression,
        ctx: &CompileContext,
        ast: Arc<LogicalNode>,
    ) -> Result<Self, JitError> {
        Kernel::with_caches_and_ast(
            compiled,
            ctx.required_sources(),
            ctx.required_static_sources(),
            ast,
        )
    }

    fn uncached(
        compiled: CompiledNode,
        ctx: &CompileContext,
        ast: Arc<LogicalNode>,
    ) -> Result<Self, JitError> {
        Kernel::new_with_ast(
            compiled.op_node,
            compiled.cardinality,
            compiled.dimensionality,
            ctx.required_sources(),
            ctx.required_static_sources(),
            ast,
        )
    }
}

impl BuildableKernel for StaticKernel {
    fn cached(
        compiled: CompiledExpression,
        ctx: &CompileContext,
        ast: Arc<LogicalNode>,
    ) -> Result<Self, JitError> {
        StaticKernel::with_caches_and_ast(compiled, ctx.required_static_sources(), ast)
    }

    fn uncached(
        compiled: CompiledNode,
        ctx: &CompileContext,
        ast: Arc<LogicalNode>,
    ) -> Result<Self, JitError> {
        StaticKernel::new_with_ast(
            compiled.op_node,
            compiled.cardinality,
            compiled.dimensionality,
            ctx.required_static_sources(),
            ast,
        )
    }
}

/// Compile `ast` into a kernel of type `K`.
///
/// The elimination pass runs first: the sources and `has_cache_nodes` have to
/// come from the graph with its caches. The kernel keeps `ast` as it was handed
/// in, for the names.
pub(crate) fn build_kernel<K: BuildableKernel>(
    ast: Arc<LogicalNode>,
) -> Result<K, KernelBuildError> {
    lower(&ast, |node| {
        let ctx = CompileContext::from_ast(node);

        if has_cache_nodes(node) {
            let compiled = compile_with_caches(node, &ctx).map_err(KernelBuildError::Compile)?;
            K::cached(compiled, &ctx, Arc::clone(&ast)).map_err(KernelBuildError::Jit)
        } else {
            let compiled = compile(node, &ctx).map_err(KernelBuildError::Compile)?;
            K::uncached(compiled, &ctx, Arc::clone(&ast)).map_err(KernelBuildError::Jit)
        }
    })?
}

/// Run `walk` on `ast` after the elimination pass, on a stack that fits the graph.
pub(crate) fn lower<R: Send>(
    ast: &Arc<LogicalNode>,
    walk: impl FnOnce(&Arc<LogicalNode>) -> R + Send,
) -> Result<R, KernelBuildError> {
    let _ = checked_depth(ast).map_err(KernelBuildError::Depth)?;
    let node = eliminate_common_subexpressions(ast);
    // `walk` owns the new graph, because its deletion needs the same stack.
    with_stack_of(depth(&node), move || walk(&node))
        .map_err(|message| KernelBuildError::Compile(CompileError::Jit(message)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::cse::testing;

    /// The pass rewrites `graph`. A graph it declines would be the same `Arc` as the
    /// rewritten one.
    fn assert_rewritten(graph: &Arc<LogicalNode>) {
        assert!(
            !Arc::ptr_eq(&eliminate_common_subexpressions(graph), graph),
            "the graph under test must be one the pass rewrites",
        );
    }

    /// The kernel keeps the graph that was handed in. The names of the rewritten one
    /// are the same, and the pointer alone tells them apart.
    #[test]
    fn the_kernel_keeps_the_graph_it_was_given() {
        let (graph, _) = testing::diamond_graph();
        assert_rewritten(&graph);

        let kernel: Kernel = build_kernel(Arc::clone(&graph)).expect("build");

        let kept = kernel.ast().expect("the kernel was built with an ast");
        assert!(
            Arc::ptr_eq(kept, &graph),
            "the kernel must keep the graph it was handed",
        );
    }

    /// The static kernel has a [`BuildableKernel`] impl of its own.
    #[test]
    fn the_static_kernel_keeps_the_graph_it_was_given() {
        let graph = testing::static_graph();
        assert_rewritten(&graph);

        let kernel: StaticKernel = build_kernel(Arc::clone(&graph)).expect("build");

        let kept = kernel.ast().expect("the kernel was built with an ast");
        assert!(
            Arc::ptr_eq(kept, &graph),
            "the static kernel must keep the graph it was handed",
        );
    }
}
