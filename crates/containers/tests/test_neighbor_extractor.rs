mod common;

use std::collections::BTreeMap;
use std::sync::Arc;

use columnar_store::{ColumnKey, DiscreteDType};
use common::make_keypoint_track;
use containers::{
    AnyExtractor, CombinedExtractor, ComputeKernel, Dataset, Describable, Dyad, Element,
    ElementIterable, Error, Extractor, Group, Id, Individual, KernelExtractor, KeypointSource,
    NeighborExtractor, Proportion, Sampler,
};
use ndarray::{Array1, Array2, Array3, Axis, concatenate, s};
use postural_features::prelude::{
    Aggregation, ExprBuilder, Kernel, MemoryLayout, Point, WindowAggregator, WindowedKernel,
};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use trajectory::{Quantized, TrajectoryView};

const POINTS: usize = 2;

type Tracks = BTreeMap<Id, TrajectoryView<Quantized>>;

/// A walk over whole numbers, which gives equal distances often. Some keypoints and
/// some whole rows are NaN.
fn walk(rng: &mut StdRng, start: i64, n: usize) -> TrajectoryView<Quantized> {
    let mut center = [0; 2].map(|_| rng.gen_range(-2..3));
    let mut points = Array3::zeros((n, POINTS, 2));
    for mut row in points.outer_iter_mut() {
        let missing = rng.gen_bool(0.1);
        for (axis, center) in center.iter_mut().enumerate() {
            *center += rng.gen_range(-1..2);
            row.column_mut(axis)
                .mapv_inplace(|_| f64::from(*center + rng.gen_range(0..2)));
        }
        for mut point in row.outer_iter_mut() {
            if missing || rng.gen_bool(0.1) {
                point.fill(f64::NAN);
            }
        }
    }
    make_keypoint_track(start, points)
}

/// Tracks of `n` individuals with different spans. The third one is empty.
fn walks(rng: &mut StdRng, n: i64) -> Tracks {
    let mut track = |id| {
        let (start, rows) = (rng.gen_range(0..15), rng.gen_range(15..30));
        (
            Id::I64(id),
            walk(rng, start, if id == 2 { 0 } else { rows }),
        )
    };
    (0..n).map(&mut track).collect()
}

/// The coordinates of the actor and of the recipient. They differ for two neighbors at
/// the same distance.
fn coordinates() -> Arc<Kernel> {
    let points = |name| ExprBuilder::<Point>::new(name, POINTS).flatten();
    let both = postural_features::concatenate!(&points("actor"), &points("recipient"));
    Arc::new(both.compile().expect("kernel"))
}

fn pair_of(kernel: ComputeKernel, layout: Option<MemoryLayout>) -> KernelExtractor {
    let column = |source: &str| BTreeMap::from([("kp".to_string(), source.to_string())]);
    KernelExtractor::for_dyad(
        kernel,
        column("actor"),
        column("recipient"),
        None,
        None,
        layout,
    )
    .expect("extractor")
}

fn raw() -> KernelExtractor {
    pair_of(ComputeKernel::Raw(coordinates()), None)
}

fn windowed(layout: MemoryLayout) -> KernelExtractor {
    let aggregations = vec![Aggregation::Mean, Aggregation::Max];
    let aggregator = WindowAggregator::new(5, aggregations, None).expect("aggregator");
    let kernel = WindowedKernel::new(coordinates(), Arc::new(aggregator));
    pair_of(ComputeKernel::Windowed(Arc::new(kernel)), Some(layout))
}

fn pairs() -> [(&'static str, KernelExtractor); 3] {
    [
        ("raw", raw()),
        ("windowed", windowed(MemoryLayout::Fortran)),
        ("windowed C", windowed(MemoryLayout::C)),
    ]
}

fn neighbors(pair: KernelExtractor, k: usize) -> NeighborExtractor {
    let keypoints = KeypointSource::from(ColumnKey::new("kp"));
    NeighborExtractor::new(AnyExtractor::Kernel(pair), keypoints, None, k)
}

/// The smallest distance between any of the points of the two rows.
fn distance(row: &TrajectoryView<Quantized>, other: &TrajectoryView<Quantized>, t: i64) -> f64 {
    let points = [row, other].map(|track| {
        let key = columnar_store::TypedKey::<columnar_store::F64>::new("kp");
        let column = track.column(&key).expect("kp");
        let row = (t - track.start_timestamp()) as usize;
        column.to_array().index_axis(Axis(0), row).to_owned()
    });
    let distances = (0..POINTS * POINTS).map(|pair| {
        let (from, to) = (pair / POINTS, pair % POINTS);
        let axis = |axis| points[0][[from, axis]] - points[1][[to, axis]];
        axis(0).hypot(axis(1))
    });
    distances.fold(f64::NAN, f64::min)
}

/// The features of the actor at a timestamp toward the `k` nearest of `others`.
fn expected_row(
    pair: &KernelExtractor,
    actor: &TrajectoryView<Quantized>,
    others: &[&TrajectoryView<Quantized>],
    t: i64,
    k: usize,
) -> Array1<f64> {
    let mut found = Vec::new();
    for other in others {
        if other.is_empty() || t < other.start_timestamp() || t > other.end_timestamp() {
            continue;
        }
        let distance = distance(actor, other, t);
        if distance.is_nan() {
            continue;
        }
        let dyad = Dyad::new(actor.clone(), (*other).clone());
        let index = (t - dyad.trajectory().start_timestamp()) as usize;
        found.push((distance, common::features(pair, &dyad, &[index])));
    }
    found.sort_by(|(left, _), (right, _)| left.total_cmp(right));
    let missing = Array2::from_elem((1, Extractor::<Dyad>::num_features(pair)), f64::NAN);
    let places = (0..k).map(|place| found.get(place).map_or(&missing, |(_, row)| row).view());
    let row = concatenate(Axis(1), &places.collect::<Vec<_>>()).expect("one row each");
    row.remove_axis(Axis(0))
}

/// The features of all rows with a pool of `threads`.
fn all_rows<E: Element<Key: Sync> + Sync, C: ElementIterable<E> + Describable + Sync>(
    container: &C,
    extractor: &NeighborExtractor,
    threads: usize,
) -> Array2<f64> {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build();
    let sampler = Sampler::new(container, StdRng::seed_from_u64(0));
    let sample = || {
        sampler.sample(
            &Proportion::Fraction(1.0),
            1,
            extractor,
            None::<&mut StdRng>,
        )
    };
    let (features, _) = pool.expect("pool").install(sample).expect("features");
    features
}

fn assert_same(got: &Array2<f64>, expected: &Array2<f64>, name: &str) {
    assert_eq!(got.dim(), expected.dim(), "{name}");
    let same = |(a, b): (&f64, &f64)| a == b || (a.is_nan() && b.is_nan());
    for (row, (got, expected)) in got.outer_iter().zip(expected.outer_iter()).enumerate() {
        assert!(
            got.iter().zip(expected).all(same),
            "{name}, row {row}: {got} instead of {expected}"
        );
    }
}

/// Compare every row with a search over all individuals of the group.
fn assert_nearest<E: Element<Key: Sync> + Sync>(
    groups: &BTreeMap<Id, Tracks>,
    dataset: &Dataset<E>,
    left_out: impl Fn(&E::Key) -> Vec<Id>,
) {
    let k = 3;
    for (name, pair) in pairs() {
        let mut rows = Vec::new();
        for (group_id, key, element) in dataset.keyed_elements() {
            let left_out = left_out(key);
            let tracks = &groups[group_id.expect("a group id")];
            let others = tracks.iter().filter(|(id, _)| !left_out.contains(id));
            let others: Vec<_> = others.map(|(_, track)| track).collect();
            let start = element.trajectory().start_timestamp();
            for t in start..start + element.num_samples() as i64 {
                rows.push(expected_row(&pair, &tracks[&left_out[0]], &others, t, k));
            }
        }
        let views: Vec<_> = rows.iter().map(|row| row.view()).collect();
        let expected = ndarray::stack(Axis(0), &views).expect("rows");
        let width = expected.ncols() / k;
        let filled = |place| {
            let first = expected.column(place * width);
            first.iter().filter(|value| !value.is_nan()).count()
        };
        assert!(filled(0) > filled(1) && filled(1) > filled(2) && filled(2) > 0);

        let extractor = neighbors(pair, k);
        for threads in [1, 20] {
            let name = format!("{name}, {threads} threads");
            assert_same(&all_rows(dataset, &extractor, threads), &expected, &name);
        }
    }
}

#[test]
fn features_are_those_of_the_dyads_with_the_nearest_individuals() {
    let mut rng = StdRng::seed_from_u64(0);
    for _ in 0..3 {
        let groups: BTreeMap<_, _> = [(0, 7), (1, 2), (2, 1), (3, 5)]
            .map(|(group, n)| (Id::I64(group), walks(&mut rng, n)))
            .into();
        let dtypes = (DiscreteDType::I64, DiscreteDType::I64);
        let individuals = Dataset::<Individual>::from_trajectories(
            groups.clone(),
            dtypes.0.clone(),
            dtypes.1.clone(),
        );
        let individuals = individuals.expect("individuals");
        assert_nearest(&groups, &individuals, |id| vec![id.clone()]);

        let mut groups = groups;
        groups.remove(&Id::I64(2));
        let dyads = Dataset::<Dyad>::from_trajectories(groups.clone(), dtypes.0, dtypes.1);
        let dyads = dyads.expect("dyads");
        assert_nearest(&groups, &dyads, |(actor, recipient)| {
            vec![actor.clone(), recipient.clone()]
        });
    }
}

/// Four individuals on a line, at 0, 1, 3 and 7.
fn line() -> Group<Individual> {
    let tracks = [0, 1, 3, 7].map(|x| {
        let points = Array3::from_shape_fn((10, POINTS, 2), |(_, point, axis)| {
            if axis == 0 { x as f64 } else { point as f64 }
        });
        (Id::I64(x), make_keypoint_track(0, points))
    });
    Group::<Individual>::from_trajectories(tracks.into(), DiscreteDType::I64).expect("group")
}

#[test]
fn distances_go_from_the_keypoints_of_the_actor_to_those_of_the_others() {
    // The positions of two keypoints on a line. The first one of 0 is closest to the
    // second one of 1, and the second one of 0 to the first one of 2.
    let tracks = [[0.0, 10.0], [100.0, 1.0], [11.0, 50.0]];
    let tracks = (0..).zip(tracks).map(|(id, [first, second])| {
        let points = vec![first, 0.0, second, 0.0];
        (Id::I64(id), common::make_kp_trajectory(0, 0, points))
    });
    let group = Group::<Individual>::from_trajectories(tracks.collect(), DiscreteDType::I64);
    let group = group.expect("group");
    let individual = group.get(&Id::I64(0)).expect("individual");
    for (from, to, position) in [(0, 1, 100.0), (1, 0, 11.0)] {
        let [from, to] = [from, to].map(|point| common::selection(POINTS, &[point]));
        let pair = AnyExtractor::Kernel(raw());
        let extractor = NeighborExtractor::new(pair, from, Some(to), 1);
        let features = common::features(&extractor, individual, &[0]);
        assert_eq!(features[[0, 2 * POINTS]], position);
    }
}

#[test]
fn features_are_written_into_any_view() {
    let group = line();
    let individual = group.get(&Id::I64(3)).expect("individual");
    for (name, pair) in pairs() {
        common::assert_writes_into_any_view(name, &neighbors(pair, 2), individual, &[0, 4, 5, 9]);
    }
}

#[test]
fn a_neighbor_extractor_can_be_combined() {
    let group = line();
    let individual = group.get(&Id::I64(3)).expect("individual");
    let parts = || pairs().map(|(name, pair)| (name.to_string(), neighbors(pair, 2)));
    let expected = parts().map(|(_, part)| common::features(&part, individual, &[1, 8]));
    let expected = expected.each_ref().map(|part| part.view());
    let parts = parts().map(|(name, part)| (name, AnyExtractor::Neighbors(part)));
    let combined = CombinedExtractor::new(parts.into());
    assert_eq!(
        common::features(&combined, individual, &[1, 8]),
        concatenate(Axis(1), &expected).expect("equal rows")
    );
}

#[test]
fn a_neighbor_extractor_can_compute_the_features_of_a_dyad() {
    let group = line();
    let outer = NeighborExtractor::new(
        AnyExtractor::Neighbors(neighbors(raw(), 1)),
        ColumnKey::new("kp").into(),
        None,
        2,
    );
    let individual = group.get(&Id::I64(0)).expect("individual");
    let features = common::features(&outer, individual, &[0]);
    // The first column of the recipient has its position. The nearest one to 0 without
    // 1 is at 3, and without 3 at 1.
    let (first, step) = (2 * POINTS, 4 * POINTS);
    assert_eq!(features.slice(s![0, first..;step]).to_vec(), [3.0, 1.0]);
}

#[test]
fn an_element_without_a_group_is_refused() {
    let extractor = neighbors(raw(), 1);
    let track = || common::make_kp_trajectory(0, 9, vec![0.0; 2 * POINTS]);
    let individual = Individual::new(track());
    let result = extractor.validate_element(&individual);
    assert!(matches!(result, Err(Error::NoGroup)));
    let result = extractor.validate_element(&Dyad::new(track(), track()));
    assert!(matches!(result, Err(Error::NoGroup)));
}
