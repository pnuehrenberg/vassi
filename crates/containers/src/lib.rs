pub mod extractor;
pub use extractor::Extractor;

pub(crate) mod annotation;
pub(crate) mod any_extractor;
pub(crate) mod category_config;
pub(crate) mod combined_extractor;
pub(crate) mod dataset;
pub(crate) mod element;
pub(crate) mod error;
pub(crate) mod from_view;
pub(crate) mod group;
pub(crate) mod group_metrics;
pub(crate) mod group_tracks;
pub(crate) mod kernel_extractor;
pub(crate) mod model;
pub(crate) mod multi_target;
pub(crate) mod neighbor_extractor;
pub(crate) mod observations;
pub(crate) mod prediction;
pub(crate) mod sample_description;
pub(crate) mod sample_timestamps;
pub(crate) mod sampler;
pub(crate) mod sampling;
pub(crate) mod scoring;
pub(crate) mod segments;
pub(crate) mod shared_grid;
pub(crate) mod split;
pub(crate) mod split_indices;
pub(crate) mod stratification;
pub(crate) mod training;

pub use annotation::{Annotated, AnnotationState, Gaps, HasAnnotations, Labels, Raw};
pub use any_extractor::AnyExtractor;
pub use category_config::CategoryConfig;
pub use combined_extractor::CombinedExtractor;
pub use dataset::Dataset;
pub use element::{Dyad, Element, ElementIterable, HasMetadata, Individual, KeyedElement};
pub use error::{Error, Result};
pub use group::Group;
pub use group_metrics::{
    DistanceMatrix, KeypointSource, group_distance_matrix, nearest_neighbors, neighbor_rank,
    neighbor_rank_matrix,
};
pub use kernel_extractor::{
    ComputeKernel, KernelExtractor, ScopedSources, ScopedStaticSources, SourceScope,
};
pub use model::{Model, compute_balanced_weights};
pub use multi_target::fit::{MultiTargetModel, MultiTargetSamplingFunction};
pub use multi_target::label_weights::compute_balanced_label_weights;
pub use multi_target::sampling::TargetSample;
pub use multi_target::{ByTarget, MultiTarget, TargetCodes};
pub use neighbor_extractor::NeighborExtractor;
pub use observations::Observations;
pub use postural_features::window::Aggregation;
pub use prediction::{
    HasPredictions, Predicted, PredictionPriority, PredictionState, PriorityInput, PriorityLevel,
    PriorityScorer, TimestampLimit,
};
pub use sample_description::{Describable, SampleDescription};
pub use sampler::{CategorySpec, InteractionScope, Sampler};
pub use sampling::{SampleWeighting, SamplingFunction, WeightingFunction};
pub use scoring::{ConfusionCounts, f1_score};
pub use segments::Segment;
pub use split::{CoverageUnit, Proportion, SelectionMode, SelectionSet, UnitGrouping};
pub use split_indices::split_indices;

/// The id of an actor, recipient or group.
pub type Id = columnar_store::DiscreteScalar;

pub use columnar_store::MmapPolicy;

/// Columns above this number of bytes go to memory-mapped temporary files.
pub const DEFAULT_MMAP_THRESHOLD: usize = 100_000_000;

pub fn default_mmap_policy() -> MmapPolicy {
    MmapPolicy {
        threshold_bytes: DEFAULT_MMAP_THRESHOLD,
        scratch_dir: None,
    }
}

#[cfg(feature = "python")]
pub mod python;
