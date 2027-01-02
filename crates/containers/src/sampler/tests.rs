use super::*;
use crate::annotation::{Annotated, HasAnnotations, categorical_column_from_labels, i64_column};
use crate::category_config::CategoryConfig;
use crate::element::{Individual, make_trajectory};
use crate::extractor::MockExtractor;
use crate::group::Group;
use crate::sample_description::Describable;
use crate::split::Proportion;
use columnar_store::DiscreteDType;
use rand::SeedableRng;
use rand::rngs::StdRng;
use std::collections::BTreeMap;
use std::sync::Arc;
use tabular_intervals::{Integer, IntervalTable};

/// `None` with a type for the generic RNG parameter.
const NO_RNG: Option<&mut StdRng> = None;

fn sample_group() -> Group<Individual> {
    let mut trajs = BTreeMap::new();
    trajs.insert(crate::Id::I64(1), make_trajectory(0, 9));
    trajs.insert(crate::Id::I64(2), make_trajectory(0, 4));
    Group::<Individual>::from_trajectories(trajs, DiscreteDType::I64).expect("non-empty group")
}

fn sample_annotated_group() -> Group<Individual<Annotated>, Annotated> {
    let config = Arc::new(
        CategoryConfig::new(
            vec!["approach".into(), "background".into(), "groom".into()],
            "background",
        )
        .unwrap(),
    );
    let mut trajs = BTreeMap::new();
    trajs.insert(crate::Id::I64(1), make_trajectory(0, 9));
    trajs.insert(crate::Id::I64(2), make_trajectory(0, 4));
    let group = Group::<Individual>::from_trajectories(trajs, DiscreteDType::I64).unwrap();

    let obs = IntervalTable::<Integer>::new(vec![2, 0], vec![4, 3])
        .unwrap()
        .with_column(
            "category",
            categorical_column_from_labels(config.dtype(), &["approach", "groom"]),
        )
        .unwrap()
        .with_column("actor", i64_column(vec![1, 2]))
        .unwrap();
    group.with_annotations(&obs, config).unwrap()
}

#[test]
fn sample_by_categories_y_matches_indices() {
    let ag = sample_annotated_group();
    let sampler = ag.sampler(Some(42));
    let extractor = MockExtractor { n_features: 2 };
    let mut sizes = BTreeMap::new();
    sizes.insert(
        CategorySpec::Single("approach".into()),
        Proportion::Count(2),
    );
    let (_, y, subset_cfg, _) = sampler
        .sample_by_categories(&sizes, 0, &extractor, Some("approach"), NO_RNG)
        .unwrap();
    let approach_code = subset_cfg.encode("approach").unwrap();
    assert!(y.iter().all(|&code| code == approach_code));
}

#[test]
fn sample_by_categories_y_has_correct_length() {
    let ag = sample_annotated_group();
    let sampler = ag.sampler(Some(42));
    let extractor = MockExtractor { n_features: 2 };
    let mut sizes = BTreeMap::new();
    sizes.insert(
        CategorySpec::Single("approach".into()),
        Proportion::Count(1),
    );
    sizes.insert(CategorySpec::Single("groom".into()), Proportion::Count(1));
    let (x, y, _subset_cfg, _) = sampler
        .sample_by_categories(&sizes, 0, &extractor, Some("approach"), NO_RNG)
        .unwrap();
    assert_eq!(y.len(), x.nrows());
    assert_eq!(y.len(), 2);
}

#[test]
fn sample_by_categories_y_matches_sampled_categories() {
    let ag = sample_annotated_group();
    let sampler = ag.sampler(Some(42));
    let extractor = MockExtractor { n_features: 2 };

    let mut sizes = BTreeMap::new();
    sizes.insert(
        CategorySpec::Single("approach".into()),
        Proportion::Count(2),
    );
    sizes.insert(CategorySpec::Single("groom".into()), Proportion::Count(2));
    let (_, y, subset_cfg, _) = sampler
        .sample_by_categories(&sizes, 0, &extractor, Some("approach"), NO_RNG)
        .unwrap();

    let approach_code = subset_cfg.encode("approach").unwrap();
    let groom_code = subset_cfg.encode("groom").unwrap();
    assert_eq!(subset_cfg.categories().len(), 2);
    let approach_count = y.iter().filter(|&&c| c == approach_code).count();
    let groom_count = y.iter().filter(|&&c| c == groom_code).count();
    assert_eq!(approach_count, 2);
    assert_eq!(groom_count, 2);
}

#[test]
fn sample_by_categories_returns_subset_config() {
    let ag = sample_annotated_group();
    let sampler = ag.sampler(Some(42));
    let extractor = MockExtractor { n_features: 2 };
    let mut sizes = BTreeMap::new();
    sizes.insert(
        CategorySpec::Single("approach".into()),
        Proportion::Count(2),
    );
    let (_, y, subset_cfg, _) = sampler
        .sample_by_categories(&sizes, 0, &extractor, Some("approach"), NO_RNG)
        .unwrap();
    assert_eq!(subset_cfg.categories().len(), 1);
    assert!(subset_cfg.encode("approach").is_ok());
    assert!(subset_cfg.encode("groom").is_err());
    for &code in y.iter() {
        assert!(subset_cfg.decode(code).is_ok());
    }
    assert!(
        y.iter()
            .all(|&code| subset_cfg.decode(code).unwrap() == "approach")
    );
}

#[test]
fn sample_by_categories_background_not_in_selection_errors() {
    let ag = sample_annotated_group();
    let sampler = ag.sampler(Some(42));
    let extractor = MockExtractor { n_features: 2 };
    let mut sizes = BTreeMap::new();
    sizes.insert(
        CategorySpec::Single("approach".into()),
        Proportion::Count(2),
    );
    let result = sampler.sample_by_categories(&sizes, 0, &extractor, Some("background"), NO_RNG);
    assert!(result.is_err());
}

#[test]
fn a_size_without_a_row_names_its_categories() {
    let ag = sample_annotated_group();
    // The first timestamps of the second element show "groom", four in all.
    let sampler = ag.sampler(Some(42)).with_excluded(vec![10]).unwrap();
    let approach = CategorySpec::Single("approach".into());
    let groom = CategorySpec::Single("groom".into());
    let both = CategorySpec::Multiple(vec!["approach".into(), "groom".into()]);
    for (spec, size, expected) in [
        (
            &groom,
            Proportion::Count(0),
            "samples of 'groom' cannot be drawn with the size 0. 3 samples are available",
        ),
        (
            &both,
            Proportion::Fraction(0.01),
            "samples of 'approach' or 'groom' cannot be drawn with the size 0.01. 6 samples are \
             available",
        ),
        (
            &groom,
            Proportion::Fraction(2.0),
            "the fraction 2.0 of the samples of 'groom' is above 1",
        ),
    ] {
        let sizes = BTreeMap::from([
            (approach.clone(), Proportion::Count(1)),
            (spec.clone(), size),
        ]);
        let drawn = sampler.subsample_indices_by_categories(&sizes, 0, Some("approach"), NO_RNG);
        assert_eq!(drawn.err().unwrap().to_string(), expected);
    }
}

#[test]
fn sample_by_categories_auto_background() {
    let ag = sample_annotated_group();
    let sampler = ag.sampler(Some(42));
    let extractor = MockExtractor { n_features: 2 };
    let mut sizes = BTreeMap::new();
    sizes.insert(
        CategorySpec::Single("approach".into()),
        Proportion::Count(1),
    );
    sizes.insert(
        CategorySpec::Single("background".into()),
        Proportion::Count(1),
    );
    let (_, y, subset_cfg, _) = sampler
        .sample_by_categories(&sizes, 0, &extractor, None, NO_RNG)
        .unwrap();
    assert_eq!(subset_cfg.background(), "background");
    for &code in y.iter() {
        assert!(subset_cfg.decode(code).is_ok());
    }
}

#[test]
fn sample_by_categories_explicit_background() {
    let ag = sample_annotated_group();
    let sampler = ag.sampler(Some(42));
    let extractor = MockExtractor { n_features: 2 };
    let mut sizes = BTreeMap::new();
    sizes.insert(
        CategorySpec::Single("approach".into()),
        Proportion::Count(2),
    );
    sizes.insert(CategorySpec::Single("groom".into()), Proportion::Count(2));
    let (_, y, subset_cfg, _) = sampler
        .sample_by_categories(&sizes, 0, &extractor, Some("approach"), NO_RNG)
        .unwrap();
    assert_eq!(subset_cfg.background(), "approach");
    assert_eq!(subset_cfg.categories().len(), 2); // approach + groom
    let approach_code = subset_cfg.encode("approach").unwrap();
    let groom_code = subset_cfg.encode("groom").unwrap();
    let approach_count = y.iter().filter(|&&c| c == approach_code).count();
    let groom_count = y.iter().filter(|&&c| c == groom_code).count();
    assert_eq!(approach_count, 2);
    assert_eq!(groom_count, 2);
}

#[test]
fn sample_by_categories_no_background_errors() {
    let ag = sample_annotated_group();
    let sampler = ag.sampler(Some(42));
    let extractor = MockExtractor { n_features: 2 };
    let mut sizes = BTreeMap::new();
    sizes.insert(
        CategorySpec::Single("approach".into()),
        Proportion::Count(2),
    );
    let result = sampler.sample_by_categories(&sizes, 0, &extractor, None, NO_RNG);
    assert!(result.is_err());
}

#[test]
fn sample_by_categories_pinned_out_of_subset_errors() {
    let ag = sample_annotated_group();
    let sampler = ag.sampler(Some(42));
    let extractor = MockExtractor { n_features: 2 };

    let desc = ag.describe();
    let intervals_by_cat = desc.intervals_by_category().unwrap();
    let groom_code = ag.category_config().encode("groom").unwrap();
    let groom_intervals = &intervals_by_cat[&groom_code];
    let groom_idx = groom_intervals[0].1.global_start;

    let sampler = sampler.with_pinned(vec![groom_idx]).unwrap();

    let mut sizes = BTreeMap::new();
    sizes.insert(
        CategorySpec::Single("approach".into()),
        Proportion::Count(2),
    );
    let result = sampler.sample_by_categories(&sizes, 0, &extractor, Some("approach"), NO_RNG);
    assert!(
        result.is_err(),
        "should error when mandatory index has out-of-subset category"
    );
}

#[test]
fn subsample_indices_by_categories_returns_subset_config() {
    let ag = sample_annotated_group();
    let sampler = ag.sampler(Some(42));
    let mut sizes = BTreeMap::new();
    sizes.insert(
        CategorySpec::Single("approach".into()),
        Proportion::Count(2),
    );
    let (indices, subset_cfg, _) = sampler
        .subsample_indices_by_categories(&sizes, 0, Some("approach"), NO_RNG)
        .unwrap();
    assert!(!indices.is_empty());
    assert_eq!(subset_cfg.categories().len(), 1);
    assert!(subset_cfg.encode("approach").is_ok());
}

#[test]
fn sample_returns_x() {
    let group = sample_group();
    let sampler = group.sampler(Some(42));
    let extractor = MockExtractor { n_features: 4 };
    let (x, s) = sampler
        .sample(&Proportion::Count(5), 0, &extractor, NO_RNG)
        .unwrap();
    assert_eq!(x.shape(), &[5, 4]);
    assert_eq!(s.excluded().len(), 5);
}

#[test]
fn sample_x_filled_by_extractor() {
    let group = sample_group();
    let sampler = group.sampler(Some(42));
    let extractor = MockExtractor { n_features: 3 };
    let (x, _) = sampler
        .sample(&Proportion::Count(5), 0, &extractor, NO_RNG)
        .unwrap();
    assert!(x.iter().all(|&v| v == 0.0));
}

#[test]
fn sample_chains_with_exclusion() {
    let group = sample_group();
    let s = group.sampler(Some(42));
    let extractor = MockExtractor { n_features: 2 };
    let (_, s) = s
        .sample(&Proportion::Count(5), 0, &extractor, NO_RNG)
        .unwrap();
    let (_, s) = s
        .sample(&Proportion::Count(5), 0, &extractor, NO_RNG)
        .unwrap();
    assert_eq!(s.excluded().len(), 10);
}

#[test]
fn from_parts_into_parts_round_trip() {
    let group = sample_annotated_group();
    let desc = Arc::new(group.describe());
    let excluded = Arc::new(vec![0, 1, 2]);
    let pinned = Arc::new(vec![5]);
    let rng = StdRng::seed_from_u64(42);

    let sampler = Sampler::from_parts(&group, desc.clone(), excluded.clone(), pinned.clone(), rng);
    assert_eq!(sampler.excluded(), &[0, 1, 2]);
    assert_eq!(sampler.pinned(), &[5]);

    let (desc2, excl2, pinned2, _rng2) = sampler.into_parts();
    assert_eq!(*excl2, vec![0, 1, 2]);
    assert!(Arc::ptr_eq(&desc, &desc2));
    assert_eq!(*pinned2, vec![5]);
}

#[test]
fn with_pinned_is_additive_and_dedups() {
    let group = sample_group();
    let s = group.sampler(Some(42));
    let s = s.with_pinned(vec![0, 1]).expect("valid");
    let s = s.with_pinned(vec![1, 2]).expect("valid");
    assert_eq!(s.pinned(), &[0, 1, 2]);
}

#[test]
fn with_pinned_rejects_already_excluded() {
    let group = sample_group();
    let s = group.sampler(Some(42));
    let (_, s) = s
        .subsample_indices(&Proportion::Count(5), 0, NO_RNG)
        .expect("subsample succeeds");
    let excluded_idx = s.excluded()[0];
    let result = s.with_pinned(vec![excluded_idx]);
    assert!(result.is_err(), "pinning an excluded index must error");
}

#[test]
fn with_excluded_is_additive() {
    let group = sample_group();
    let s = group.sampler(Some(42));
    let s = s.with_excluded(vec![0, 1]).expect("valid");
    let s = s.with_excluded(vec![1, 2]).expect("valid");
    assert_eq!(s.excluded(), &[0, 1, 2]);
}

#[test]
fn with_excluded_is_standing_across_a_draw() {
    let group = sample_group();
    let s = group.sampler(Some(42));
    let s = s.with_excluded(vec![0, 1, 2, 3, 4]).expect("valid");
    let (indices, _) = s
        .subsample_indices(&Proportion::Count(10), 0, NO_RNG)
        .expect("subsample succeeds");
    for forced in [0usize, 1, 2, 3, 4] {
        assert!(
            !indices.contains(&forced),
            "force-excluded index {forced} must not be drawn"
        );
    }
}

#[test]
fn with_excluded_rejects_out_of_range() {
    let group = sample_group();
    let s = group.sampler(Some(42));
    let result = s.with_excluded(vec![0, 999]);
    assert!(result.is_err(), "out-of-range exclude must error");
}

#[test]
fn with_excluded_rejects_already_pinned() {
    let group = sample_group();
    let s = group.sampler(Some(42));
    let s = s.with_pinned(vec![3]).expect("valid");
    let result = s.with_excluded(vec![3]);
    assert!(
        result.is_err(),
        "excluding a pinned index must error (PinExcludeConflict)"
    );
}

#[test]
fn sample_from_matches_subsample_indices_from_then_extract() {
    let group = sample_group();
    let extractor = MockExtractor { n_features: 3 };
    let pool: Vec<usize> = (0..10).collect();

    let sa = group.sampler(Some(42));
    let (x_from, after_from) = sa
        .sample_from(&pool, &Proportion::Count(4), 0, &extractor, NO_RNG)
        .expect("sample_from succeeds");

    let sb = group.sampler(Some(42));
    let (indices, _) = sb
        .subsample_indices_from(&pool, &Proportion::Count(4), 0, NO_RNG)
        .expect("subsample_indices_from succeeds");
    assert_eq!(x_from.shape(), &[4, 3]);
    // The rows that the sampler excludes after a draw are the drawn ones.
    assert_eq!(
        after_from.excluded(),
        indices.as_slice(),
        "sample_from and subsample_indices_from must pick identical indices under the same seed"
    );
}

#[test]
fn sample_from_the_whole_pool_draws_all_of_it() {
    let group = sample_group();
    let extractor = MockExtractor { n_features: 2 };
    let order: Vec<usize> = vec![2, 5, 7, 9];

    let s = group.sampler(Some(42));
    let (x, after) = s
        .sample_from(
            &order,
            &Proportion::Count(order.len()),
            0,
            &extractor,
            NO_RNG,
        )
        .expect("sample_from succeeds");
    assert_eq!(x.shape(), &[order.len(), 2]);
    let mut expected = order.clone();
    expected.sort();
    assert_eq!(
        after.excluded(),
        expected.as_slice(),
        "sample_from(idx, len(idx)) must extract exactly the rows of idx"
    );
}

#[test]
fn sample_repeats_with_the_same_seed() {
    let group = sample_group();
    let extractor = MockExtractor { n_features: 4 };

    let s1 = group.sampler(Some(42));
    let (x1, after1) = s1
        .sample(&Proportion::Count(5), 0, &extractor, NO_RNG)
        .expect("sample succeeds");

    let s2 = group.sampler(Some(42));
    let (x2, after2) = s2
        .sample(&Proportion::Count(5), 0, &extractor, NO_RNG)
        .expect("sample succeeds");

    assert_eq!(
        x1, x2,
        "same seed must produce byte-identical feature matrix"
    );
    assert_eq!(after1.excluded(), after2.excluded());
}

#[cfg(test)]
mod dispatch_rng_tests {
    use crate::error::{Error, Result};
    use crate::sampler::dispatch_rng;
    use rand::rngs::StdRng;
    use rand::{RngCore, SeedableRng};

    /// The one field of a sampler that the macro reads.
    struct FakeSampler {
        rng: StdRng,
    }

    #[test]
    fn override_path_leaves_owned_rng_unchanged() {
        let s = FakeSampler {
            rng: StdRng::seed_from_u64(1),
        };
        let mut override_rng = StdRng::seed_from_u64(99);
        let (val, returned_rng) =
            dispatch_rng!(s, Some(&mut override_rng), |active| { active.next_u32() });
        let expected_next = StdRng::seed_from_u64(1).next_u32();
        let mut returned_check = returned_rng;
        assert_eq!(returned_check.next_u32(), expected_next);
        let expected_val = StdRng::seed_from_u64(99).next_u32();
        assert_eq!(val, expected_val);
    }

    #[test]
    fn none_path_advances_owned_rng() {
        let s = FakeSampler {
            rng: StdRng::seed_from_u64(42),
        };
        let rng_opt: Option<&mut StdRng> = None;
        let (val, returned_rng) = dispatch_rng!(s, rng_opt, |active| { active.next_u32() });
        let mut expected_rng = StdRng::seed_from_u64(42);
        let expected_val = expected_rng.next_u32();
        assert_eq!(val, expected_val);
        let next_expected = expected_rng.next_u32();
        let mut returned_check = returned_rng;
        assert_eq!(returned_check.next_u32(), next_expected);
    }

    #[test]
    fn dispatch_rng_body_propagates_error() {
        fn fallible(
            s: &FakeSampler,
            rng: Option<&mut StdRng>,
            should_fail: bool,
        ) -> Result<(u32, StdRng)> {
            let (val, new_rng) = dispatch_rng!(s, rng, |active| {
                let raw = active.next_u32();
                if should_fail {
                    return Err(Error::NoSharedTimestamp);
                }
                raw
            });
            Ok((val, new_rng))
        }

        let s = FakeSampler {
            rng: StdRng::seed_from_u64(7),
        };
        let result = fallible(&s, None, true);
        assert!(matches!(result, Err(Error::NoSharedTimestamp)));

        let ok_result = fallible(&s, None, false).expect("must succeed");
        assert_eq!(ok_result.0, StdRng::seed_from_u64(7).next_u32());
    }

    #[test]
    fn dispatch_rng_chained_subsample_advances_rng() {
        use crate::sample_description::Describable;
        use crate::split::Proportion;

        let group = super::sample_group();
        let s = group.sampler(Some(42));
        let no_rng: Option<&mut StdRng> = None;
        let (first, s1) = s
            .subsample_indices(&Proportion::Count(5), 0, no_rng)
            .expect("first draw");
        let (second, _s2) = s1
            .subsample_indices(&Proportion::Count(5), 0, None::<&mut StdRng>)
            .expect("second draw");
        assert!(!first.is_empty());
        assert!(!second.is_empty());
        assert_ne!(
            first, second,
            "chained subsample_indices under the macro must advance RNG"
        );
    }
}
