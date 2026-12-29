mod common;

use containers::*;
use ndarray::Array2;
use rand::SeedableRng;
use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;

/// 4 actors across 2 groups, 10 samples each, all 3 categories represented.
fn make_annotated_dataset() -> Dataset<Individual<Annotated>, Annotated> {
    common::annotated_individual_dataset(&[(100, &[1, 2]), (200, &[3, 4])], |_, _| {
        ["approach", "background", "groom"]
    })
}

/// The error in fold number `fold`.
fn in_fold(fold: usize, error: Error) -> Error {
    match error {
        Error::InFold { fold: got, source } if got == fold => *source,
        other => panic!("expected an error in fold {fold}, got {other:?}"),
    }
}

#[test]
fn k_fold_predict_basic() {
    let ds = make_annotated_dataset();
    let model = common::UniformModel { n_classes: None };
    let ext = common::OnesExtractor { n_features: 3 };
    let sampler = common::FullSampler;
    let mut rng = rand::rngs::StdRng::seed_from_u64(42);

    let predicted = ds
        .k_fold_predict(
            2,
            None,
            None,
            &model,
            &ext,
            &sampler,
            SampleWeighting::Unweighted,
            &mut rng,
        )
        .unwrap();
    assert_eq!(predicted.num_samples(), ds.num_samples());
    assert_eq!(predicted.y_proba().to_array().shape()[1], 3);
}

#[test]
fn k_fold_predict_with_balanced_weights() {
    let ds = make_annotated_dataset();
    let model = common::UniformModel { n_classes: None };
    let ext = common::OnesExtractor { n_features: 3 };
    let sampler = common::FullSampler;
    let mut rng = rand::rngs::StdRng::seed_from_u64(42);

    let predicted = ds
        .k_fold_predict(
            2,
            None,
            None,
            &model,
            &ext,
            &sampler,
            SampleWeighting::Balanced,
            &mut rng,
        )
        .unwrap();
    assert_eq!(predicted.num_samples(), ds.num_samples());
}

#[test]
fn k_fold_predict_rejects_a_draw_that_skips_the_top_declared_code() {
    // The asymmetric half of the coverage rule, and the one a reader is most
    // likely to assume is covered by the middle-gap test below. A draw whose
    // labels stop one code short of the declared space is the case no
    // classifier rejects on its own: every one measured fits the narrower
    // space and returns a probability matrix one column short, which then
    // fails to fill the buffer sized for the declared space. Only this guard
    // catches it, and it must catch it before any model is fit.
    struct TopCategoryAbsentSampler;

    impl<E, A, P> SamplingFunction<Dataset<E, A, P>, E> for TopCategoryAbsentSampler
    where
        E: Element,
        Dataset<E, A, P>: HasAnnotations + HasMetadata,
        A: AnnotationState,
        P: PredictionState,
    {
        fn sample(
            &self,
            container: &Dataset<E, A, P>,
            _extractor: &dyn Extractor<E>,
            _random_state: u32,
        ) -> Result<(Array2<f64>, Vec<u8>, Arc<CategoryConfig>)> {
            let n = container.num_samples();
            let x = Array2::<f64>::zeros((n, 1));
            let mut y = vec![1u8; n];
            y[0] = 0;
            Ok((x, y, container.category_config().clone()))
        }
    }

    let ds = make_annotated_dataset();
    let recorded = Rc::new(RefCell::new(Vec::new()));
    let model = common::RecordingModel {
        weights: Rc::clone(&recorded),
        fitted: false,
    };
    let ext = common::OnesExtractor { n_features: 1 };
    let mut rng = rand::rngs::StdRng::seed_from_u64(42);

    let err = ds
        .k_fold_predict(
            2,
            None,
            None,
            &model,
            &ext,
            &TopCategoryAbsentSampler,
            SampleWeighting::Balanced,
            &mut rng,
        )
        .unwrap_err();
    match in_fold(1, err) {
        Error::DrawnRowsLack { categories } => assert_eq!(categories, ["groom"]),
        other => panic!("expected DrawnRowsLack, got {other:?}"),
    }
    assert!(
        recorded.borrow().is_empty(),
        "the draw was refused before any model was fit"
    );
}

#[test]
fn k_fold_predict_fits_each_fold_with_what_the_weighting_scheme_returned() {
    /// Records the labels and configuration each fold hands the scheme, then
    /// weights as `common::DoubleTheCode` does.
    struct RecordingWeighting {
        seen: RefCell<Vec<(Vec<u8>, Arc<CategoryConfig>)>>,
    }

    impl WeightingFunction for RecordingWeighting {
        fn weigh(&self, labels: &[u8], category_config: &Arc<CategoryConfig>) -> Result<Vec<f64>> {
            self.seen
                .borrow_mut()
                .push((labels.to_vec(), Arc::clone(category_config)));
            common::DoubleTheCode.weigh(labels, category_config)
        }
    }

    let ds = make_annotated_dataset();
    let recorded = Rc::new(RefCell::new(Vec::new()));
    let model = common::RecordingModel {
        weights: Rc::clone(&recorded),
        fitted: false,
    };
    let ext = common::OnesExtractor { n_features: 3 };
    let weighting = RecordingWeighting {
        seen: RefCell::new(vec![]),
    };
    let mut rng = rand::rngs::StdRng::seed_from_u64(42);

    ds.k_fold_predict(
        2,
        None,
        None,
        &model,
        &ext,
        &common::FullSampler,
        SampleWeighting::Custom(&weighting),
        &mut rng,
    )
    .unwrap();

    let seen = weighting.seen.borrow();
    assert_eq!(seen.len(), 2, "one call per fold");
    let recorded = recorded.borrow();
    assert_eq!(recorded.len(), 2, "one fit per fold");
    for ((labels, config), weights) in seen.iter().zip(recorded.iter()) {
        assert_eq!(**config, *ds.category_config().as_ref());
        let expected: Vec<f64> = labels.iter().map(|&c| (c as f64 + 1.0) * 2.0).collect();
        assert_eq!(weights.as_deref(), Some(expected.as_slice()));
    }
}

#[test]
fn k_fold_predict_rejects_a_weight_count_the_labels_do_not_match() {
    /// Returns one weight fewer than it was given labels.
    struct OneWeightShort;

    impl WeightingFunction for OneWeightShort {
        fn weigh(&self, labels: &[u8], _category_config: &Arc<CategoryConfig>) -> Result<Vec<f64>> {
            Ok(vec![1.0; labels.len() - 1])
        }
    }

    let ds = make_annotated_dataset();
    let model = common::UniformModel { n_classes: None };
    let ext = common::OnesExtractor { n_features: 3 };
    let mut rng = rand::rngs::StdRng::seed_from_u64(42);

    let err = ds
        .k_fold_predict(
            2,
            None,
            None,
            &model,
            &ext,
            &common::FullSampler,
            SampleWeighting::Custom(&OneWeightShort),
            &mut rng,
        )
        .unwrap_err();
    match in_fold(1, err) {
        Error::WeightCountMismatch { labels, weights } => assert_eq!(weights, labels - 1),
        other => panic!("expected WeightCountMismatch, got {other:?}"),
    }
}

#[test]
fn k_fold_predict_rejects_a_draw_carrying_an_undeclared_code() {
    // The third way a draw can disagree with the fold's category space, and
    // the one the coverage check cannot see: a code at or above the declared
    // count leaves the declared codes all present, so only the range check
    // catches it. The balanced path would catch it inside
    // compute_balanced_weights; these two paths have no such second line.
    struct UndeclaredCodeSampler;

    impl<E, A, P> SamplingFunction<Dataset<E, A, P>, E> for UndeclaredCodeSampler
    where
        E: Element,
        Dataset<E, A, P>: HasAnnotations + HasMetadata,
        A: AnnotationState,
        P: PredictionState,
    {
        fn sample(
            &self,
            container: &Dataset<E, A, P>,
            _extractor: &dyn Extractor<E>,
            _random_state: u32,
        ) -> Result<(Array2<f64>, Vec<u8>, Arc<CategoryConfig>)> {
            let n = container.num_samples();
            let x = Array2::<f64>::zeros((n, 1));
            // Every declared code is drawn, plus code 7, which is not.
            let mut y = vec![0u8; n];
            y[1] = 1;
            y[2] = 2;
            y[3] = 7;
            Ok((x, y, container.category_config().clone()))
        }
    }

    let ds = make_annotated_dataset();
    let model = common::UniformModel { n_classes: None };
    let ext = common::OnesExtractor { n_features: 1 };

    for weighting in [
        SampleWeighting::Unweighted,
        SampleWeighting::Custom(&common::DoubleTheCode),
    ] {
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);
        let err = ds
            .k_fold_predict(
                2,
                None,
                None,
                &model,
                &ext,
                &UndeclaredCodeSampler,
                weighting,
                &mut rng,
            )
            .unwrap_err();
        match in_fold(1, err) {
            Error::CategoryCodeOutOfRange {
                argument,
                code,
                n_categories,
            } => {
                assert_eq!(argument, "y");
                assert_eq!(code, 7);
                assert_eq!(n_categories, 3);
            }
            other => panic!("expected CategoryCodeOutOfRange, got {other:?}"),
        }
    }
}

#[test]
fn k_fold_predict_rejects_a_draw_that_skips_a_code_below_its_maximum() {
    // The symmetric half of the test above, and the only half one classifier
    // catches on its own. Both halves are refused here for the same reason:
    // every downstream per-category array is indexed by code, so a fold that
    // trains on a label set the category config does not describe never
    // reaches a model.
    struct GappedLabelSampler;

    impl<E, A, P> SamplingFunction<Dataset<E, A, P>, E> for GappedLabelSampler
    where
        E: Element,
        Dataset<E, A, P>: HasAnnotations + HasMetadata,
        A: AnnotationState,
        P: PredictionState,
    {
        fn sample(
            &self,
            container: &Dataset<E, A, P>,
            _extractor: &dyn Extractor<E>,
            _random_state: u32,
        ) -> Result<(Array2<f64>, Vec<u8>, Arc<CategoryConfig>)> {
            let n = container.num_samples();
            let x = Array2::<f64>::zeros((n, 1));
            // Codes 0 and 2 only: code 1 is the gap.
            let mut y = vec![2u8; n];
            y[0] = 0;
            Ok((x, y, container.category_config().clone()))
        }
    }

    let ds = make_annotated_dataset();
    let model = common::UniformModel { n_classes: None };
    let ext = common::OnesExtractor { n_features: 1 };
    let mut rng = rand::rngs::StdRng::seed_from_u64(42);

    // Sample weights are off, so the only check that can fire is the one
    // k_fold_predict runs itself.
    let err = ds
        .k_fold_predict(
            2,
            None,
            None,
            &model,
            &ext,
            &GappedLabelSampler,
            SampleWeighting::Unweighted,
            &mut rng,
        )
        .unwrap_err();
    match in_fold(1, err) {
        Error::DrawnRowsLack { categories } => assert_eq!(categories, ["background"]),
        other => panic!("expected DrawnRowsLack, got {other:?}"),
    }
}

#[test]
fn k_fold_predict_inconsistent_categories_errors() {
    struct FlippingSampler {
        call_count: std::cell::Cell<usize>,
    }

    impl<E: Element, A: AnnotationState, P: PredictionState> SamplingFunction<Dataset<E, A, P>, E>
        for FlippingSampler
    where
        Dataset<E, A, P>: HasAnnotations + HasMetadata,
    {
        fn sample(
            &self,
            container: &Dataset<E, A, P>,
            _extractor: &dyn Extractor<E>,
            _random_state: u32,
        ) -> Result<(Array2<f64>, Vec<u8>, Arc<CategoryConfig>)> {
            let count = self.call_count.get();
            self.call_count.set(count + 1);
            let n = container.num_samples();
            let x = Array2::<f64>::zeros((n, 1));
            let config = if count == 0 {
                Arc::new(CategoryConfig::new(vec!["a".into(), "b".into()], "b").unwrap())
            } else {
                Arc::new(CategoryConfig::new(vec!["x".into(), "y".into()], "y").unwrap())
            };
            let mut full_y = vec![1u8; n];
            full_y[0] = 0;
            Ok((x, full_y, config))
        }
    }

    let ds = make_annotated_dataset();
    let model = common::UniformModel { n_classes: None };
    let ext = common::OnesExtractor { n_features: 1 };
    let sampler = FlippingSampler {
        call_count: std::cell::Cell::new(0),
    };
    let mut rng = rand::rngs::StdRng::seed_from_u64(42);

    let err = ds
        .k_fold_predict(
            2,
            None,
            None,
            &model,
            &ext,
            &sampler,
            SampleWeighting::Unweighted,
            &mut rng,
        )
        .unwrap_err();
    assert!(matches!(in_fold(2, err), Error::InconsistentFoldCategories));
}

#[test]
fn k_fold_predict_threads_deterministic_per_fold_seed() {
    use std::cell::RefCell;

    // Records the random_state it receives each fold, then delegates the
    // extraction to FullSampler so the run still produces predictions.
    struct RecordingSampler {
        seeds: RefCell<Vec<u32>>,
    }

    impl<E, A, P> SamplingFunction<Dataset<E, A, P>, E> for RecordingSampler
    where
        E: Element,
        Dataset<E, A, P>: HasAnnotations + HasMetadata,
        A: AnnotationState,
        P: PredictionState,
    {
        fn sample(
            &self,
            container: &Dataset<E, A, P>,
            extractor: &dyn Extractor<E>,
            random_state: u32,
        ) -> Result<(Array2<f64>, Vec<u8>, Arc<CategoryConfig>)> {
            self.seeds.borrow_mut().push(random_state);
            common::FullSampler.sample(container, extractor, random_state)
        }
    }

    let ds = make_annotated_dataset();
    let model = common::UniformModel { n_classes: None };
    let ext = common::OnesExtractor { n_features: 3 };

    let run = |top_seed: u64| -> Vec<u32> {
        let sampler = RecordingSampler {
            seeds: RefCell::new(vec![]),
        };
        let mut rng = rand::rngs::StdRng::seed_from_u64(top_seed);
        ds.k_fold_predict(
            2,
            None,
            None,
            &model,
            &ext,
            &sampler,
            SampleWeighting::Unweighted,
            &mut rng,
        )
        .unwrap();
        sampler.seeds.into_inner()
    };

    let seeds_a = run(7);
    let seeds_b = run(7);
    assert_eq!(seeds_a.len(), 2, "one sampling seed per fold");
    assert_eq!(seeds_a, seeds_b, "same top seed -> same per-fold seeds");
    assert_ne!(seeds_a[0], seeds_a[1], "per-fold seeds are distinct");
    assert_ne!(
        run(8),
        seeds_a,
        "different top seed -> different per-fold seeds"
    );
}
