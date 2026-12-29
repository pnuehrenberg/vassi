mod common;

use std::collections::BTreeMap;
use std::sync::Arc;

use columnar_store::DiscreteDType;
use containers::{
    AnyExtractor, CombinedExtractor, ComputeKernel, Dyad, Element, ElementIterable, Extractor,
    Group, Id, Individual, KernelExtractor, SourceScope,
};
use ndarray::{Array2, ArrayD, Axis, IxDyn, ShapeBuilder, concatenate};
use postural_features::prelude::{ExprBuilder, Scalar};

const ROWS: [usize; 4] = [0, 3, 4, 9];

fn combined<const N: usize>(parts: [(&str, AnyExtractor); N]) -> CombinedExtractor {
    let parts = parts.map(|(name, extractor)| (name.to_string(), extractor));
    CombinedExtractor::new(parts.into())
}

/// One of [`common::point_extractors`].
fn points(position: usize) -> AnyExtractor {
    AnyExtractor::Kernel(common::point_extractors(10).swap_remove(position).1)
}

fn individual() -> Individual {
    Individual::new(common::make_trajectory(0, 9))
}

fn dyad() -> Dyad {
    Dyad::new(common::make_trajectory(0, 9), common::make_trajectory(0, 9))
}

fn side_by_side(parts: &[Array2<f64>]) -> Array2<f64> {
    let views: Vec<_> = parts.iter().map(|part| part.view()).collect();
    concatenate(Axis(1), &views).expect("parts of equal length")
}

/// Check every ordered pair of the point extractors, with parts of both memory
/// orders in both places.
fn assert_pairs_are_side_by_side<E: Element>(element: &E)
where
    KernelExtractor: Extractor<E>,
{
    let names: Vec<_> = common::point_extractors(10)
        .into_iter()
        .map(|(name, _)| name)
        .collect();
    for (i, first) in names.iter().enumerate() {
        for (j, second) in names.iter().enumerate() {
            let name = format!("{first} and {second}");
            let parts = [points(i), points(j)];
            let expected = parts
                .each_ref()
                .map(|part| common::features(part, element, &ROWS));
            let fortran = parts.iter().any(Extractor::<E>::fortran_output);

            let [first, second] = parts;
            let both = combined([("first", first), ("second", second)]);
            assert_eq!(
                common::features(&both, element, &ROWS),
                side_by_side(&expected),
                "{name}"
            );
            assert_eq!(Extractor::<E>::fortran_output(&both), fortran, "{name}");
            common::assert_writes_into_any_view(&name, &both, element, &ROWS);
        }
    }
}

#[test]
fn features_of_an_individual_are_those_of_the_parts() {
    assert_pairs_are_side_by_side(&individual());
}

#[test]
fn features_of_a_dyad_are_those_of_the_parts() {
    assert_pairs_are_side_by_side(&dyad());
}

#[test]
fn a_part_can_be_combined_itself() {
    let inner = combined([("windowed", points(2)), ("raw", points(0))]);
    let outer = combined([
        ("vectors", points(1)),
        ("inner", AnyExtractor::Combined(inner)),
        ("windowed C", points(4)),
    ]);
    let element = individual();
    let expected = [1, 2, 0, 4].map(|part| common::features(&points(part), &element, &ROWS));
    assert_eq!(
        common::features(&outer, &element, &ROWS),
        side_by_side(&expected)
    );
    common::assert_writes_into_any_view("nested", &outer, &element, &ROWS);
}

/// Reads a source with the id of the actor in every row, for the given actors.
fn actor_ids(actors: &[i64]) -> AnyExtractor {
    let kernel = ExprBuilder::<Scalar>::new("id", 1).compile();
    let ids = actors.iter().map(|&actor| {
        let array = ArrayD::from_elem(IxDyn(&[10, 1]), actor as f64);
        (Id::I64(actor), Arc::new(array))
    });
    let sources = BTreeMap::from([("id".to_string(), SourceScope::PerActor(ids.collect()))]);
    let extractor = KernelExtractor::with_scoped_sources(
        ComputeKernel::Raw(Arc::new(kernel.expect("kernel"))),
        BTreeMap::new(),
        BTreeMap::new(),
        Some(sources),
        None,
        None,
    );
    AnyExtractor::Kernel(extractor.expect("extractor"))
}

fn trajectories() -> BTreeMap<Id, trajectory::TrajectoryView<trajectory::Quantized>> {
    [1, 2]
        .map(|id| (Id::I64(id), common::make_trajectory(0, 9)))
        .into()
}

fn assert_parts_get_the_actor<E: Element>(
    container: &impl ElementIterable<E>,
    actor: impl Fn(&E::Key) -> f64,
) where
    KernelExtractor: Extractor<E>,
{
    let extractor = combined([("points", points(0)), ("id", actor_ids(&[1, 2]))]);
    let elements = container.keyed_elements();
    assert_eq!(elements.len(), 2);
    extractor.validate_keyed(&elements).expect("fits");
    let width = Extractor::<E>::num_features(&extractor);
    for (group, key, element) in elements {
        let mut out = Array2::zeros((ROWS.len(), width).f());
        extractor.extract_keyed(element, key, group, &ROWS, &mut out.view_mut());
        let ids = Array2::from_elem((ROWS.len(), 1), actor(key));
        let expected = [common::features(&points(0), element, &ROWS), ids];
        assert_eq!(out, side_by_side(&expected));
    }
}

fn number(id: &Id) -> f64 {
    match id {
        Id::I64(id) => *id as f64,
        _ => panic!("an integer id"),
    }
}

#[test]
fn a_part_reads_the_array_of_each_actor() {
    let group = Group::<Individual>::from_trajectories(trajectories(), DiscreteDType::I64);
    assert_parts_get_the_actor(&group.expect("group"), number);
    let group = Group::<Dyad>::from_trajectories(trajectories(), DiscreteDType::I64);
    assert_parts_get_the_actor(&group.expect("group"), |(actor, _)| number(actor));
}

#[test]
fn an_error_names_the_part() {
    let group = Group::<Individual>::from_trajectories(trajectories(), DiscreteDType::I64);
    let group = group.expect("group");
    let elements = group.keyed_elements();
    let message = |extractor: &dyn Extractor<Individual>| {
        let error = extractor.validate_keyed(&elements).expect_err("actor 2");
        error.to_string()
    };

    let cause = message(&actor_ids(&[1]));
    let inner = combined([("points", points(0)), ("id", actor_ids(&[1]))]);
    assert_eq!(message(&inner), format!("extractor 'id': {cause}"));
    let outer = combined([("own", AnyExtractor::Combined(inner))]);
    assert_eq!(
        message(&outer),
        format!("extractor 'own': extractor 'id': {cause}")
    );
}

#[test]
fn a_single_element_is_checked_by_every_part() {
    let short = common::point_extractors(5).swap_remove(0).1;
    let short = AnyExtractor::Kernel(short);
    let element = individual();
    let cause = short.validate_element(&element).expect_err("5 rows");
    let both = combined([("fits", points(0)), ("short", short)]);
    let error = both.validate_element(&element).expect_err("5 rows");
    assert_eq!(error.to_string(), format!("extractor 'short': {cause}"));
}
