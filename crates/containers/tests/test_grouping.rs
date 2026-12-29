//! Caller-supplied block groupings for splitting and k-fold assignment.

mod common;

use std::collections::{BTreeMap, BTreeSet};

use containers::{
    Annotated, CoverageUnit, Dataset, Error, HasAnnotations, HasMetadata, HasPredictions, Id,
    Individual, Proportion, SampleWeighting, UnitGrouping,
};
use rand::SeedableRng;
use rand::rngs::StdRng;
use std::cell::RefCell;
use std::rc::Rc;

/// Six actors over two groups, every actor annotated with all three
/// categories.
fn six_actors() -> Dataset<Individual<Annotated>, Annotated> {
    common::annotated_individual_dataset(&[(100, &[1, 2, 3]), (200, &[4, 5, 6])], |_, _| {
        ["approach", "background", "groom"]
    })
}

/// The six actors as three blocks of two, as `(group, actor, block)`.
const BLOCK_ASSIGNMENT: [(i64, i64, usize); 6] = [
    (100, 1, 0),
    (100, 2, 0),
    (100, 3, 1),
    (200, 4, 1),
    (200, 5, 2),
    (200, 6, 2),
];

/// Group the six actors into three named blocks of two.
fn three_blocks() -> UnitGrouping {
    let mut block_of = BTreeMap::new();
    for (group, actor, block) in BLOCK_ASSIGNMENT {
        block_of.insert(unit(group, actor), block);
    }
    UnitGrouping::new(
        "Actor",
        block_of,
        vec!["cage_a".into(), "cage_b".into(), "cage_c".into()],
    )
}

/// The blocks of `three_blocks`, as unit sets.
fn block_members() -> Vec<BTreeSet<(Id, Id)>> {
    let mut members = vec![BTreeSet::new(), BTreeSet::new(), BTreeSet::new()];
    for (group, actor, block) in BLOCK_ASSIGNMENT {
        members[block].insert(unit(group, actor));
    }
    members
}

/// The six actors as one block, too coarse for any partitioning.
fn one_block() -> UnitGrouping {
    let mut block_of = BTreeMap::new();
    for (group, actor, _) in BLOCK_ASSIGNMENT {
        block_of.insert(unit(group, actor), 0usize);
    }
    UnitGrouping::new("Actor", block_of, vec!["everyone".into()])
}

/// Four actors of which only 1 and 2 are annotated with "groom", and a
/// grouping that holds those two together. Two carriers fill two folds on
/// their own, so the grouping is what makes the category unreachable.
fn scarce_groom_case() -> (Dataset<Individual<Annotated>, Annotated>, UnitGrouping) {
    let dataset =
        common::annotated_individual_dataset(&[(100, &[1, 2]), (200, &[3, 4])], |_, actor| {
            match actor {
                1 | 2 => ["approach", "background", "groom"],
                _ => ["approach", "background", "background"],
            }
        });
    let mut block_of = BTreeMap::new();
    block_of.insert(unit(100, 1), 0usize);
    block_of.insert(unit(100, 2), 0);
    block_of.insert(unit(200, 3), 1);
    block_of.insert(unit(200, 4), 1);
    let grouping = UnitGrouping::new("Actor", block_of, vec!["cage_a".into(), "cage_b".into()]);
    (dataset, grouping)
}

fn unit(group: i64, actor: i64) -> (Id, Id) {
    (Id::I64(group), Id::I64(actor))
}

#[test]
fn ungrouped_k_fold_partition_is_pinned() {
    let dataset = six_actors();
    let mut rng = StdRng::seed_from_u64(42);
    let folds = dataset.k_fold_validated(3, None, None, &mut rng).unwrap();

    let test_sides: Vec<BTreeSet<(Id, Id)>> = folds.iter().map(|(_, test)| test.actors()).collect();
    assert_eq!(
        test_sides,
        vec![
            BTreeSet::from([unit(100, 1), unit(100, 2)]),
            BTreeSet::from([unit(200, 4), unit(200, 5)]),
            BTreeSet::from([unit(100, 3), unit(200, 6)]),
        ],
        "the ungrouped partition for this seed is fixed"
    );
}

#[test]
fn grouped_k_fold_keeps_every_block_whole() {
    let dataset = six_actors();
    let grouping = three_blocks();
    let mut rng = StdRng::seed_from_u64(42);
    let folds = dataset
        .k_fold_validated(3, None, Some(&grouping), &mut rng)
        .unwrap();

    for block in block_members() {
        let holders: Vec<usize> = folds
            .iter()
            .enumerate()
            .filter(|(_, (_, test))| !test.actors().is_disjoint(&block))
            .map(|(index, _)| index)
            .collect();
        assert_eq!(holders.len(), 1, "block {block:?} reached several folds");
        let (_, test) = &folds[holders[0]];
        assert!(
            block.is_subset(&test.actors()),
            "fold {} holds only part of block {block:?}",
            holders[0]
        );
    }
}

#[test]
fn grouped_k_fold_leaves_every_category_on_both_sides() {
    let dataset = six_actors();
    let grouping = three_blocks();
    let mut rng = StdRng::seed_from_u64(7);
    let folds = dataset
        .k_fold_validated(3, None, Some(&grouping), &mut rng)
        .unwrap();

    for (train, test) in &folds {
        for side in [train, test] {
            let y = side.y();
            let codes: BTreeSet<u8> = y.codes().flatten().collect();
            assert_eq!(
                codes,
                BTreeSet::from([0, 1, 2]),
                "a fold side is short a category"
            );
        }
    }
}

#[test]
fn grouped_k_fold_reports_the_category_and_the_blocks_carrying_it() {
    let (dataset, grouping) = scarce_groom_case();

    let mut rng = StdRng::seed_from_u64(1);
    assert!(
        dataset.k_fold_validated(2, None, None, &mut rng).is_ok(),
        "ungrouped, the two groom actors fill both folds"
    );

    let mut rng = StdRng::seed_from_u64(1);
    match dataset.k_fold_validated(2, None, Some(&grouping), &mut rng) {
        Err(Error::InsufficientCategoryCoverage {
            category,
            unit,
            carriers,
            required,
        }) => {
            assert_eq!(category, "'groom'");
            assert_eq!(unit, CoverageUnit::Block);
            assert_eq!(carriers, vec!["cage_a".to_string()]);
            assert_eq!(required, 2);
        }
        other => panic!("expected InsufficientCategoryCoverage, got {other:?}"),
    }
}

#[test]
fn grouped_k_fold_rejects_an_actor_the_grouping_leaves_out() {
    let dataset = six_actors();
    let mut block_of = BTreeMap::new();
    block_of.insert(unit(100, 1), 0usize);
    let grouping = UnitGrouping::new("Actor", block_of, vec!["cage_a".into()]);

    let mut rng = StdRng::seed_from_u64(3);
    match dataset.k_fold_validated(3, None, Some(&grouping), &mut rng) {
        Err(Error::UngroupedUnit { scope, subject, .. }) => {
            assert_eq!(scope, "Actor");
            assert!(
                subject.starts_with("actor "),
                "the error names the actor it found unmapped, got {subject}"
            );
        }
        other => panic!("expected UngroupedUnit, got {other:?}"),
    }
}

#[test]
fn grouped_split_keeps_every_block_whole() {
    let dataset = six_actors();
    let grouping = three_blocks();
    let mut rng = StdRng::seed_from_u64(11);
    let (train, test) = dataset
        .split_validated(&Proportion::Count(2), None, Some(&grouping), &mut rng)
        .unwrap();

    let train_actors = train.actors();
    let test_actors = test.actors();
    for block in block_members() {
        assert!(
            block.is_subset(&train_actors) || block.is_subset(&test_actors),
            "block {block:?} was split across the two sides"
        );
    }
    assert_eq!(
        train_actors.len(),
        2,
        "the train side takes one whole block"
    );
}

#[test]
fn grouped_k_fold_refuses_a_grouping_with_fewer_blocks_than_folds() {
    let dataset = six_actors();
    let grouping = one_block();

    let mut rng = StdRng::seed_from_u64(5);
    match dataset.k_fold_validated(3, None, Some(&grouping), &mut rng) {
        Err(Error::TooFewBlocks {
            blocks,
            required,
            partitions,
        }) => {
            assert_eq!(blocks, 1);
            assert_eq!(required, 3);
            assert_eq!(partitions, "folds");
        }
        other => panic!("expected TooFewBlocks, got {other:?}"),
    }
}

#[test]
fn grouped_split_refuses_a_single_block() {
    let dataset = six_actors();
    let grouping = one_block();

    let mut rng = StdRng::seed_from_u64(5);
    match dataset.split_validated(&Proportion::Count(2), None, Some(&grouping), &mut rng) {
        Err(Error::TooFewBlocks {
            blocks, partitions, ..
        }) => {
            assert_eq!(blocks, 1);
            assert_eq!(partitions, "sides of a split");
        }
        other => panic!("expected TooFewBlocks, got {other:?}"),
    }
}

#[test]
fn grouped_split_refuses_a_size_no_block_fits_under() {
    let dataset = six_actors();
    let grouping = three_blocks();
    let mut rng = StdRng::seed_from_u64(5);
    // Every block holds two actors, so a one-actor train side is unreachable.
    match dataset.split_validated(&Proportion::Count(1), None, Some(&grouping), &mut rng) {
        Err(Error::NoBlockFitsSplitSize {
            smallest_block,
            size,
        }) => {
            assert_eq!(smallest_block, 2);
            assert_eq!(size, 1);
        }
        other => panic!("expected NoBlockFitsSplitSize, got {other:?}"),
    }
}

#[test]
fn grouped_split_meets_the_size_only_as_closely_as_blocks_allow() {
    let dataset = six_actors();
    let grouping = three_blocks();
    let mut rng = StdRng::seed_from_u64(11);
    let (train, _) = dataset
        .split_validated(&Proportion::Count(3), None, Some(&grouping), &mut rng)
        .unwrap();

    assert_eq!(
        train.actors().len(),
        2,
        "three actors are asked for, and two-actor blocks reach two"
    );
}

#[test]
fn grouped_k_fold_predict_scores_every_actor() {
    let dataset = six_actors();
    let grouping = three_blocks();
    let model = common::UniformModel { n_classes: None };
    let extractor = common::OnesExtractor { n_features: 3 };
    let mut rng = StdRng::seed_from_u64(42);

    let predicted = dataset
        .k_fold_predict(
            3,
            None,
            Some(&grouping),
            &model,
            &extractor,
            &common::FullSampler,
            SampleWeighting::Unweighted,
            &mut rng,
        )
        .unwrap();

    assert_eq!(predicted.num_samples(), dataset.num_samples());
    assert_eq!(predicted.y_proba().to_array().shape()[1], 3);
}

#[test]
fn a_coverage_failure_precedes_every_fit() {
    let (dataset, grouping) = scarce_groom_case();

    let recorded = Rc::new(RefCell::new(Vec::new()));
    let model = common::RecordingModel {
        weights: Rc::clone(&recorded),
        fitted: false,
    };
    let extractor = common::OnesExtractor { n_features: 3 };
    let mut rng = StdRng::seed_from_u64(1);

    let result = dataset.k_fold_predict(
        2,
        None,
        Some(&grouping),
        &model,
        &extractor,
        &common::FullSampler,
        SampleWeighting::Unweighted,
        &mut rng,
    );
    assert!(
        matches!(&result, Err(Error::InsufficientCategoryCoverage { category, .. })
            if category == "'groom'")
    );
    assert!(recorded.borrow().is_empty(), "no fold was fitted");
}

#[test]
fn the_coverage_message_matches_the_failure_shape() {
    let carriers =
        |n: usize| -> Vec<String> { (1..=n).map(|i| format!("actor {i} of group 1")).collect() };
    let message = |carriers: Vec<String>| -> String {
        containers::Error::InsufficientCategoryCoverage {
            category: "'groom'".into(),
            unit: CoverageUnit::Actor,
            carriers,
            required: 2,
        }
        .to_string()
    };

    // Pre-check shape: fewer carriers than partitions, so the demand is unmet.
    assert_eq!(
        message(carriers(1)),
        "category 'groom' occurs only for 1 actor (actor 1 of group 1), \
         but each of the 2 parts needs it. \
         Pass the other categories as the argument categories of split, k_fold or \
         k_fold_predict, or annotate the dataset without this category"
    );

    // Exhaustion shape: carriers enough to go round, and no assignment of them
    // does. The list is capped at what the partitioning needs.
    assert_eq!(
        message(carriers(7)),
        "category 'groom' occurs for 7 actors \
         (actor 1 of group 1, actor 2 of group 1, and 5 more), \
         but no division gives each of the 2 parts every required category. \
         Pass the other categories as the argument categories of split, k_fold or \
         k_fold_predict, or annotate the dataset without this category"
    );
    assert!(
        message(carriers(0))
            .starts_with("category 'groom' does not occur, but each of the 2 parts needs it. ")
    );
}
