//! A kernel made from lowered nodes refuses what its compiled code cannot check.

use ndarray::Array3;
use postural_features::kernel::{
    CompileContext, CompiledExpression, JitError, compile_with_caches,
};
use postural_features::logical::LogicalNode;
use postural_features::physical::{IndexMapper, OpNode};
use postural_features::prelude::*;

const POINTS: usize = 4;

fn lowered(node: &LogicalNode) -> CompiledExpression {
    compile_with_caches(node, &CompileContext::from_ast(node)).unwrap()
}

fn with_caches(compiled: CompiledExpression, sources: &[&str]) -> Result<Kernel, JitError> {
    let sources = sources.iter().map(|name| name.to_string()).collect();
    Kernel::with_caches(compiled, sources, vec![])
}

fn assert_refused<K>(case: &str, kernel: Result<K, JitError>, reason: &str) {
    let error = kernel.err().unwrap_or_else(|| panic!("{case} is accepted"));
    assert!(error.to_string().contains(reason), "{case}: {error}");
}

/// The compiled code writes the values of the expression and does not know the given width.
#[test]
fn a_width_that_the_expression_does_not_have_is_refused() {
    let pose = ExprBuilder::<Point>::new("pose", POINTS);
    let reason = "values per feature";
    for (case, compiled, width) in [
        ("a vector as a scalar", lowered(pose.node()), 1),
        ("a scalar as a vector", lowered(pose.flatten().node()), 2),
        ("no value", lowered(pose.node()), 0),
    ] {
        let sources = || vec!["pose".to_string()];
        let (root, n) = (compiled.main.op_node.clone(), compiled.main.cardinality);
        assert_refused(case, Kernel::new(root, n, width, sources(), vec![]), reason);

        let mut compiled = compiled;
        compiled.main.dimensionality = width;
        assert_refused(case, with_caches(compiled, &["pose"]), reason);
    }

    let corners = StaticPoint::new("corners", POINTS);
    let root = lowered(corners.node()).main.op_node;
    let kernel = StaticKernel::new(root, POINTS, 1, vec!["corners".to_string()]);
    assert_refused("a static vector as a scalar", kernel, reason);
}

#[test]
fn a_point_that_the_source_does_not_have_is_refused() {
    let load = |point| OpNode::Load {
        source_name: "pose".to_string(),
        source_indices: vec![point],
        shifts: vec![0],
        mapper: IndexMapper::Identity,
        dimensionality: 2,
        declared_cardinality: POINTS,
    };
    let kernel = |point| Kernel::new(load(point), 1, 2, vec!["pose".to_string()], vec![]);

    assert!(kernel(POINTS - 1).is_ok());
    assert_refused(
        "a point too many",
        kernel(POINTS),
        "entry 4 of a source with 4",
    );

    let corner = OpNode::LoadStatic {
        source_name: "corners".to_string(),
        source_indices: vec![POINTS],
        mapper: IndexMapper::Identity,
        dimensionality: 2,
        declared_cardinality: POINTS,
    };
    assert_refused(
        "a static point too many",
        StaticKernel::new(corner, 1, 2, vec!["corners".to_string()]),
        "entry 4 of a source with 4",
    );
}

/// A static kernel computes without a time axis.
#[test]
fn a_static_kernel_refuses_a_temporal_source() {
    let pose = ExprBuilder::<Point>::new("pose", POINTS);
    let compiled = lowered(pose.node());
    let kernel = StaticKernel::new(compiled.main.op_node.clone(), POINTS, 2, vec![]);
    assert_refused("a temporal source", kernel, "temporal source");
    let kernel = StaticKernel::with_caches(compiled, vec![]);
    assert_refused("a temporal source beside caches", kernel, "temporal source");
}

#[test]
fn a_cache_that_does_not_fit_its_readers_is_refused() {
    let pose = ExprBuilder::<Point>::new("pose", POINTS);
    let first = pose.cache("first");
    let second = first.absolute(None, None).unwrap().cache("second");
    let compiled = lowered(second.flatten().node());
    assert!(with_caches(compiled.clone(), &["pose"]).is_ok());

    assert_refused(
        "a source that only a cache reads",
        with_caches(compiled.clone(), &[]),
        "names of the sources lack",
    );
    let corners = StaticPoint::new("corners", POINTS).cache("corners");
    assert_refused(
        "a static source that only a cache reads",
        StaticKernel::with_caches(lowered(corners.flatten().node()), vec![]),
        "names of the sources lack",
    );

    // The cache "second" reads the cache 0, which it then is itself.
    let mut reversed = compiled.clone();
    reversed.cache_kernels.reverse();
    assert_refused(
        "caches in the wrong order",
        with_caches(reversed, &["pose"]),
        "computed after its reader",
    );

    let main = compiled.main.clone();
    assert_refused(
        "a cache that the kernel does not get",
        Kernel::new(main.op_node, main.cardinality, 1, vec![], vec![]),
        "computed after its reader",
    );

    let mut short = compiled.clone();
    short.cache_kernels[0].compiled.cardinality = POINTS - 1;
    assert_refused(
        "a cache with too few features",
        with_caches(short, &["pose"]),
        "entry 3 of a cache with 3",
    );

    let mut scalars = compiled;
    scalars.cache_kernels[0].compiled = lowered(pose.flatten().node()).main;
    assert_refused(
        "vectors of a scalar cache",
        with_caches(scalars, &["pose"]),
        "number of values per feature",
    );
}

/// The compiled code finds the array of a source by its place among the names.
#[test]
fn a_source_can_be_named_twice() {
    let pose = ExprBuilder::<Point>::new("pose", POINTS);
    let compiled = lowered(pose.cache("points").node());
    let kernel = with_caches(compiled, &["other", "pose", "other", "pose"]).unwrap();

    let points = Array3::from_shape_fn((3, POINTS, 2), |(t, p, c)| (100 * t + 10 * p + c) as f64);
    let others = -&points;
    let inputs = InputData::new()
        .add("pose", points.view())
        .and_then(|inputs| inputs.add("other", others.view()))
        .unwrap();
    assert_eq!(kernel.compute(&inputs, None).unwrap(), points);
}
