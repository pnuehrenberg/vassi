mod common;

use columnar_store::DiscreteDType;
use containers::*;
use ndarray::ArrayViewMut2;
use std::collections::BTreeMap;
use std::sync::Arc;

#[test]
fn predict_individual_raw() {
    let ind = Individual::new(common::make_trajectory(0, 9));
    let config = Arc::new(CategoryConfig::new(vec!["a".into(), "b".into()], "b").unwrap());
    let model = common::FixedModel {
        proba_row: vec![0.7, 0.3],
        fitted: true,
    };
    let ext = common::OnesExtractor { n_features: 3 };

    let predicted = ind.predict(&model, &ext, config).unwrap();
    assert_eq!(predicted.num_samples(), 10);
    assert_eq!(predicted.y_proba().to_array().shape(), &[10, 2]);
}

#[test]
fn predict_unfitted_model_errors() {
    let ind = Individual::new(common::make_trajectory(0, 9));
    let config = Arc::new(CategoryConfig::new(vec!["a".into(), "b".into()], "b").unwrap());
    let model = common::FixedModel {
        proba_row: vec![0.7, 0.3],
        fitted: false,
    };
    let ext = common::OnesExtractor { n_features: 3 };

    let err = ind.predict(&model, &ext, config).unwrap_err();
    assert!(matches!(err, Error::NotFitted));
}

/// Refuses every element, and fails the test if it is asked to extract one.
struct RefusingExtractor;

impl Extractor<Individual> for RefusingExtractor {
    fn num_features(&self) -> usize {
        1
    }

    fn validate_element(&self, element: &Individual) -> Result<()> {
        Err(Error::UnknownIndividual(format!(
            "row_{}",
            element.num_samples()
        )))
    }

    fn extract(&self, _: &Individual, _: &[usize], _: &mut ArrayViewMut2<'_, f64>) {
        unreachable!("a refused element is not extracted");
    }
}

#[test]
fn predict_validates_an_element_without_a_key() {
    let ind = Individual::new(common::make_trajectory(0, 9));
    let config = Arc::new(CategoryConfig::new(vec!["a".into(), "b".into()], "b").unwrap());
    let model = common::FixedModel {
        proba_row: vec![0.7, 0.3],
        fitted: true,
    };

    let err = ind.predict(&model, &RefusingExtractor, config).unwrap_err();
    assert!(matches!(err, Error::UnknownIndividual(id) if id == "row_10"));
}

#[test]
fn predict_group() {
    let mut trajs = BTreeMap::new();
    trajs.insert(Id::I64(1), common::make_trajectory(0, 9));
    trajs.insert(Id::I64(2), common::make_trajectory(0, 4));
    let group = Group::<Individual>::from_trajectories(trajs, DiscreteDType::I64).unwrap();

    let config = Arc::new(CategoryConfig::new(vec!["a".into(), "b".into()], "b").unwrap());
    let model = common::FixedModel {
        proba_row: vec![0.6, 0.4],
        fitted: true,
    };
    let ext = common::OnesExtractor { n_features: 2 };

    let predicted = group.predict(&model, &ext, config).unwrap();
    assert_eq!(predicted.num_samples(), 15);
    assert_eq!(predicted.y_proba().to_array().shape(), &[15, 2]);
}

#[test]
fn predict_dataset() {
    let mut groups = BTreeMap::new();
    let mut g1 = BTreeMap::new();
    g1.insert(Id::I64(1), common::make_trajectory(0, 9));
    groups.insert(Id::I64(100), g1);
    let mut g2 = BTreeMap::new();
    g2.insert(Id::I64(2), common::make_trajectory(0, 4));
    groups.insert(Id::I64(200), g2);
    let ds =
        Dataset::<Individual>::from_trajectories(groups, DiscreteDType::I64, DiscreteDType::I64)
            .unwrap();

    let config = Arc::new(CategoryConfig::new(vec!["a".into(), "b".into()], "b").unwrap());
    let model = common::FixedModel {
        proba_row: vec![0.6, 0.4],
        fitted: true,
    };
    let ext = common::OnesExtractor { n_features: 2 };

    let predicted = ds.predict(&model, &ext, config).unwrap();
    assert_eq!(predicted.num_samples(), 15);
    assert_eq!(predicted.y_proba().to_array().shape(), &[15, 2]);
}

/// Extractor that reads both actor and recipient trajectories.
/// Outputs 2 features per sample: actor trajectory length, 2× recipient trajectory length.
/// The 2× factor proves the values come from different trajectories.
struct DyadExtractor;

impl<A: AnnotationState, P: PredictionState> Extractor<Dyad<A, P>> for DyadExtractor {
    fn num_features(&self) -> usize {
        2
    }

    fn extract(&self, element: &Dyad<A, P>, indices: &[usize], out: &mut ArrayViewMut2<'_, f64>) {
        let actor_value = element.trajectory().len() as f64;
        let recip_value = element.trajectory_other().len() as f64 * 2.0;
        for (row, _) in indices.iter().enumerate() {
            out[[row, 0]] = actor_value;
            out[[row, 1]] = recip_value;
        }
    }
}

/// Model that passes through the first two features as probabilities (normalized).
#[derive(Clone)]
struct PassthroughModel {
    fitted: bool,
}

impl Model for PassthroughModel {
    fn with_random_state(&self, _seed: u32) -> Result<Self> {
        Ok(Self { fitted: false })
    }
    fn fit(&self, _x: ndarray::ArrayView2<f64>, _y: &[u8], _w: Option<&[f64]>) -> Result<Self> {
        Ok(Self { fitted: true })
    }
    fn predict_proba(&self, x: ndarray::ArrayView2<f64>) -> Result<ndarray::Array2<f64>> {
        if !self.fitted {
            return Err(Error::NotFitted);
        }
        // Normalize each row's two features into probabilities
        let n = x.nrows();
        Ok(ndarray::Array2::from_shape_fn((n, 2), |(i, j)| {
            let sum = x[[i, 0]] + x[[i, 1]];
            x[[i, j]] / sum
        }))
    }
    fn is_fitted(&self) -> bool {
        self.fitted
    }
}

#[test]
fn predict_dyad_group() {
    // 3 actors → 6 directed dyads, all with 10 samples
    let mut trajs = BTreeMap::new();
    trajs.insert(Id::I64(1), common::make_trajectory(0, 9));
    trajs.insert(Id::I64(2), common::make_trajectory(0, 9));
    trajs.insert(Id::I64(3), common::make_trajectory(0, 9));
    let group = Group::<Dyad>::from_trajectories(trajs, DiscreteDType::I64).unwrap();

    let config = Arc::new(CategoryConfig::new(vec!["a".into(), "b".into()], "b").unwrap());
    let model = PassthroughModel { fitted: true };
    let ext = DyadExtractor;

    let predicted = group.predict(&model, &ext, config).unwrap();
    // 6 dyads × 10 samples each = 60 total
    assert_eq!(predicted.num_samples(), 60);
    assert_eq!(predicted.y_proba().to_array().shape(), &[60, 2]);

    // DyadExtractor outputs [actor_len, recip_len * 2] = [10.0, 20.0]
    // PassthroughModel normalizes to [10/30, 20/30] = [1/3, 2/3]
    // This proves both trajectories were read and the values differ.
    let proba = predicted.y_proba().to_array();
    for i in 0..60 {
        assert!((proba[[i, 0]] - 1.0 / 3.0).abs() < 1e-12, "row {i} col 0");
        assert!((proba[[i, 1]] - 2.0 / 3.0).abs() < 1e-12, "row {i} col 1");
    }
}

#[test]
fn predict_on_already_predicted() {
    let ind = Individual::new(common::make_trajectory(0, 9));
    let config = Arc::new(CategoryConfig::new(vec!["a".into(), "b".into()], "b").unwrap());
    let model = common::FixedModel {
        proba_row: vec![0.7, 0.3],
        fitted: true,
    };
    let ext = common::OnesExtractor { n_features: 2 };

    let predicted = ind.predict(&model, &ext, config.clone()).unwrap();
    let model2 = common::FixedModel {
        proba_row: vec![0.2, 0.8],
        fitted: true,
    };
    let repredicted = predicted.predict(&model2, &ext, config).unwrap();
    let proba = repredicted.y_proba().to_array();
    assert!((proba[[0, 0]] - 0.2).abs() < 1e-12);
    assert!((proba[[0, 1]] - 0.8).abs() < 1e-12);
}
