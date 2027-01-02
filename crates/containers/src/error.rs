use crate::Id;
use crate::split::{CoverageUnit, Proportion, SelectionMode};
use std::fmt;
use std::sync::Arc;

use columnar_store::{
    ColumnKey, DType, DiscreteDType, MissingColumn, fmt_names, fmt_shape, fmt_unknown_category,
};

/// All errors produced by this crate.
#[derive(Debug)]
pub enum Error {
    Data(columnar_store::Error),
    Trajectory(trajectory::Error),
    /// The dict of trajectories for a container is empty.
    NoIndividuals,
    /// A selection by recipients of a container of individuals.
    SelectionNotDyadic,
    /// `with_selection` removes every element. `example` is one of the given ids.
    EmptySelection {
        mode: SelectionMode,
        example: Option<String>,
    },
    /// A draw from a container without rows, or from a sampler that excludes all of
    /// its `rows`.
    NoRowsLeft {
        rows: usize,
    },
    /// `pool` has no row that can be drawn. `rows` is its length.
    NoRowsInPool {
        rows: usize,
    },
    /// No row that can be drawn has one of these neighbor ranks.
    NoRowsAtRanks {
        ranks: Vec<i32>,
    },
    /// No two individuals of a group are tracked at the same timestamp.
    NoSharedTimestamp,
    /// A group has too few individuals for a dyad.
    TooFewIndividuals {
        individuals: usize,
    },
    /// Two individuals of a group, or the two of a dyad, have trajectories on
    /// different integer time grids.
    DifferentTimestampGrids {
        first: String,
        second: String,
    },
    /// Filling the gaps at the declared timestep does not use this row.
    DeclaredTimestepLeavesOutRow {
        individual: String,
        timestep: f64,
        /// The stored timestamp of the row.
        timestamp: f64,
    },
    /// An error in the trajectory of one individual.
    InIndividual {
        individual: String,
        source: Box<Error>,
    },
    /// An error in the data of one group.
    InGroup {
        group: String,
        source: Box<Error>,
    },
    /// A size that leaves one part of a split without actors.
    InvalidSplitSize {
        size: Proportion,
        actors: usize,
    },
    /// A size that gives no row, or a fraction above 1.
    InvalidSampleSize {
        size: Proportion,
        rows: usize,
    },
    /// A size for a category that gives no row, or a fraction above 1.
    InvalidCategorySize {
        category: String,
        size: Proportion,
        rows: usize,
    },
    UnannotatedContainer,
    InvalidFoldCount {
        k: usize,
        actors: usize,
    },
    /// A table or view of the caller lacks a column that is needed.
    MissingColumn(MissingColumn),
    Intervals(tabular_intervals::Error),
    /// Two intervals of one element overlap. Each has its start and stop, cut to the
    /// timestamps of the element.
    OverlappingIntervals {
        element: String,
        intervals: [(String, String); 2],
    },
    /// A label in `argument` that is not one of the `categories`.
    InvalidCategory {
        argument: &'static str,
        label: String,
        categories: Vec<String>,
    },
    /// The background of a draw by category has no size.
    BackgroundNotSampled {
        background: String,
    },
    /// A threshold of `discretize` is NaN or an infinity.
    NonFiniteThreshold {
        label: String,
        value: f64,
    },
    /// The `y_proba` of the caller has a value that is negative, infinite or NaN.
    InvalidProbability {
        value: f64,
        row: usize,
        category: String,
    },
    /// The result of a classifier or a filter contains NaN. `row` counts the rows of
    /// the container.
    NanProbability {
        row: usize,
        category: String,
    },
    /// An integer argument is negative. `argument` names it for the message.
    NegativeArgument {
        argument: String,
        value: String,
    },
    /// A limit on a number of timestamps names the background category.
    BackgroundTimestampLimit {
        argument: &'static str,
        label: String,
    },
    /// An observation table has columns that annotating does not use.
    UnusedColumns {
        unused: Vec<ColumnKey>,
        used: Vec<ColumnKey>,
    },
    /// A priority function returned another number of values than the table has rows.
    PriorityCount {
        rows: usize,
        got: usize,
    },
    /// A priority function returned NaN.
    NanPriority {
        row: usize,
    },
    LengthMismatch {
        expected: usize,
        got: usize,
    },
    InvalidColumnShape {
        column: ColumnKey,
        expected: String,
        got: String,
    },
    /// A source array supplied to a feature extractor has a shape the kernel
    /// reading it cannot take.
    InvalidSourceShape {
        source: String,
        expected: String,
        got: String,
    },
    /// A temporal source array spans a different number of timestamps than the
    /// element it is extracted over.
    SourceTemporalMismatch {
        source: String,
        expected: usize,
        got: usize,
    },
    /// Two individuals have different numbers of keypoints in a column.
    InconsistentKeypoints {
        column: ColumnKey,
        expected_k: usize,
        got_k: usize,
        individual: String,
    },
    /// An empty selection from a keypoint column.
    NoKeypointsSelected {
        column: ColumnKey,
    },
    /// The cardinality of a Point is not the number of keypoints in its column.
    KeypointCountMismatch {
        column: ColumnKey,
        expected: usize,
        got: usize,
    },
    /// An individual that the distance matrix does not hold.
    UnknownIndividual(String),
    /// The individuals in the distances of a caller have ids of another type than those
    /// of the container, or another list of labels. A code can then stand for another id.
    DistanceIdsMismatch {
        expected: DiscreteDType,
        got: DiscreteDType,
    },
    /// The distances of a caller do not cover the timestamps of a dyad.
    TemporalOutOfBounds {
        /// The ids of the actor and the recipient.
        dyad: [String; 2],
        /// The first and last timestamp of the dyad, and those of the distances.
        requested: (i64, i64),
        available: (i64, i64),
    },
    /// A row index beyond the rows of the container.
    IndexOutOfRange {
        index: usize,
        total: usize,
    },
    /// An index is both pinned and excluded.
    PinExcludeConflict {
        index: usize,
    },
    /// A pinned index has a category that is not drawn.
    MandatoryIndexNotInSubset {
        index: usize,
        category: String,
    },
    /// Unlabeled gaps next to so many categories that no code is left for them.
    TooManyCategoriesForUnlabeled {
        count: usize,
    },
    /// The targets have more categories together than there are codes.
    TooManyCategoriesInFolds {
        count: usize,
    },
    /// The labels a sampling function returned do not have one row per sample
    /// and one column per target.
    LabelShapeMismatch {
        expected: (usize, usize),
        got: (usize, usize),
    },
    /// The number of category counts is not the number of targets.
    CategoryCountMismatch {
        counts: usize,
        /// The columns of the label matrix.
        columns: usize,
    },
    /// An error in one column of a label matrix.
    InColumn {
        column: usize,
        source: Box<Error>,
    },
    /// A label is neither a category code nor NaN.
    InvalidLabel {
        label: f32,
    },
    /// A sampling function returned configurations of other targets, or in
    /// another order.
    SampledTargetsDiffer {
        expected: Vec<String>,
        got: Vec<String>,
    },
    /// The configurations for a prediction have the targets in another order than
    /// the dataset.
    TargetOrderDiffers {
        expected: Vec<String>,
        got: Vec<String>,
    },
    /// A sampling function returned a different number of labels than rows of
    /// features.
    LabelCountMismatch {
        rows: usize,
        labels: usize,
    },
    /// The classifier takes no unlabeled samples.
    UnlabeledUnsupported,
    /// The classifier takes no weight per label.
    LabelWeightsUnsupported,
    NoCategoryLeft {
        column: String,
    },
    /// A pinned sample is unlabeled, in a draw that returns the category of
    /// every sample.
    UnlabeledSample {
        index: usize,
    },
    ActorNotFound {
        group: String,
        actor: String,
    },
    /// The kernel reads a source that is not supplied. `advice` says where to
    /// supply it.
    UnresolvedSource {
        source: String,
        advice: String,
    },
    /// A `NeighborExtractor` was applied to an element that was created without a
    /// group.
    NoGroup,
    /// An error in the features of one dyad.
    InDyad {
        /// The ids of the actor and the recipient.
        dyad: [String; 2],
        source: Box<Error>,
    },
    /// An error of one part of a `CombinedExtractor`.
    InExtractor {
        extractor: String,
        source: Box<Error>,
    },
    /// The arrays of a source leave out an element. `source` names it, and
    /// `lacking` the arrays that it has or does not have.
    MissingSourceArray {
        source: String,
        lacking: String,
    },
    /// A kernel source is supplied more than once.
    DuplicateSource {
        source: String,
    },
    /// A feature extractor that needs a recipient source was applied to a
    /// container of individual elements, which supply no recipient trajectory.
    ExtractorContainerMismatch {
        source: String,
    },
    /// Fortran order was requested for a raw kernel.
    IncompatibleLayout,
    NestedPerGroup,
    /// A column has another element type than the one that is read from it.
    ColumnTypeMismatch {
        column: String,
        expected: &'static str,
        got: &'static str,
    },
    /// A column with other categories than what `owner` names.
    CategoriesMismatch {
        column: ColumnKey,
        owner: &'static str,
        expected: Vec<String>,
        got: Vec<String>,
    },
    /// A probability matrix, named `matrix` in the message, of another shape than one
    /// row per timestamp and one column per category.
    PredictionShapeMismatch {
        matrix: &'static str,
        expected_rows: usize,
        expected_cols: usize,
        got_shape: Vec<usize>,
    },
    /// A classifier for several targets returned another number of matrices.
    PredictionCountMismatch {
        targets: usize,
        matrices: usize,
    },
    NotFitted,
    /// A category code lies outside the declared category space.
    /// `argument` names the offending parameter for the message.
    CategoryCodeOutOfRange {
        argument: &'static str,
        code: u8,
        n_categories: usize,
    },
    InconsistentFoldCategories,
    /// A sample-weighting function returned a different number of weights than
    /// the labels it was given.
    WeightCountMismatch {
        labels: usize,
        weights: usize,
    },
    /// Too few actors, or blocks of actors, hold a required category.
    InsufficientCategoryCoverage {
        /// The category in quotes, with the target if there are several.
        category: String,
        /// What `carriers` lists.
        unit: CoverageUnit,
        carriers: Vec<String>,
        required: usize,
    },
    /// The search for parts that have the required categories gave up. Names the
    /// one with the fewest carriers.
    NoCoverageFound {
        /// Written as in `InsufficientCategoryCoverage`.
        category: String,
        unit: CoverageUnit,
        carriers: usize,
    },
    /// `group_by` has fewer blocks than the partitioning needs.
    TooFewBlocks {
        blocks: usize,
        required: usize,
        partitions: &'static str,
    },
    /// Every block of `group_by` is larger than the requested split size.
    NoBlockFitsSplitSize {
        smallest_block: usize,
        size: usize,
    },
    /// `group_by` leaves out a part of the dataset.
    UngroupedUnit {
        scope: &'static str,
        /// What has no block, for example `actor 3 of group 1`.
        subject: String,
        /// What needs a block, for example `actor`.
        role: &'static str,
    },
    /// A grouping by recipient or dyad for a dataset of individuals.
    GroupingScopeNotDyadic {
        scope: &'static str,
    },
    /// A grouping key names an identifier the dataset does not contain.
    UnknownGroupingKey {
        scope: &'static str,
        key: String,
    },
    /// `group_by` assigns the elements of one actor to several blocks.
    ConflictingUnitBlocks {
        group: String,
        actor: String,
        blocks: Vec<String>,
    },
    /// `discretize` has not run.
    NotDiscretized,
    Smoothing(postural_features::window::WindowError),
    #[cfg(feature = "python")]
    PythonError(pyo3::PyErr),
    /// The schema of a view lacks a group key or an identity key.
    MissingSchemaKey {
        key: &'static str,
    },
    /// The rows of an individual are not adjacent. `columns` are the keys of the view
    /// that tell the individuals apart.
    ScatteredRows {
        individual: String,
        columns: Vec<String>,
    },
    /// The schema declares no timestep, and no individual has an inferred timestep
    /// that fits the timestamps of all others.
    InconsistentTimestep,
    /// The schema declares no timestep, and every individual has a single row.
    SingleRowsWithoutTimestep,
    /// The first timestamp of an individual is not a whole number of timesteps after
    /// `earliest`, the first one of its group. `inferred` is the timestep of the stored
    /// timestamps, before the transform of the view, if the schema declares none.
    OffsetsNotOnSharedGrid {
        first: f64,
        earliest: f64,
        timestep: f64,
        inferred: Option<f64>,
    },
    /// The group key of a view for a `Group` has more than one value.
    MultipleGroups {
        column: String,
    },
    /// A dataset for several targets was asked for without any.
    NoTargets,
    DuplicateTarget {
        target: String,
    },
    UnknownTarget {
        name: String,
        targets: Vec<String>,
    },
    /// The names in `argument` are not those of the targets.
    TargetMismatch {
        argument: &'static str,
        /// Targets that `argument` leaves out and has to name.
        missing: Vec<String>,
        /// Names in `argument` that are no target.
        unknown: Vec<String>,
        targets: Vec<String>,
    },
    /// The dataset of one target has other elements than those of the others.
    TargetElementsDiffer {
        target: String,
    },
    /// An error in the data or the arguments of one target.
    InTarget {
        target: String,
        source: Box<Error>,
    },
    /// `fit` returned nothing that is fitted.
    NoFittedClassifier,
    /// An error in one fold of a cross-prediction, counted from 1.
    InFold {
        fold: usize,
        source: Box<Error>,
    },
    /// The rows drawn for training leave out categories.
    DrawnRowsLack {
        categories: Vec<String>,
    },
}

impl Error {
    /// This error as one of the target `name`. The error of a target with other
    /// elements has the name already.
    pub(crate) fn in_target(self, name: &str) -> Self {
        if let Self::TargetElementsDiffer { .. } = self {
            return self;
        }
        Self::InTarget {
            target: name.to_string(),
            source: Box::new(self),
        }
    }

    /// This error as one of the target `name`, or as it is without a name.
    pub(crate) fn in_optional_target(self, name: Option<&str>) -> Self {
        match name {
            Some(name) => self.in_target(name),
            None => self,
        }
    }

    /// This error as one of the individual that is written as `individual`.
    pub(crate) fn in_individual(self, individual: String) -> Self {
        Self::InIndividual {
            individual,
            source: Box::new(self),
        }
    }

    /// This error as one of the group that is written as `group`.
    pub(crate) fn in_group(self, group: String) -> Self {
        Self::InGroup {
            group,
            source: Box::new(self),
        }
    }

    /// This error as one of a dyad, with the ids of the actor and the recipient as they
    /// are written.
    pub(crate) fn in_dyad(self, dyad: [String; 2]) -> Self {
        Self::InDyad {
            dyad,
            source: Box::new(self),
        }
    }

    pub(crate) fn in_extractor(self, name: &str) -> Self {
        Self::InExtractor {
            extractor: name.to_string(),
            source: Box::new(self),
        }
    }

    pub(crate) fn in_column(self, column: usize) -> Self {
        Self::InColumn {
            column,
            source: Box::new(self),
        }
    }

    pub(crate) fn in_fold(self, fold: usize) -> Self {
        Self::InFold {
            fold,
            source: Box::new(self),
        }
    }

    /// Whether this is an exception raised in Python.
    #[cfg(feature = "python")]
    pub(crate) fn is_raised_in_python(&self) -> bool {
        match self {
            Self::PythonError(_) => true,
            Self::InTarget { source, .. }
            | Self::InColumn { source, .. }
            | Self::InFold { source, .. }
            | Self::InExtractor { source, .. }
            | Self::InDyad { source, .. }
            | Self::InGroup { source, .. }
            | Self::InIndividual { source, .. } => source.is_raised_in_python(),
            _ => false,
        }
    }
}

/// `id` as an error names it: an integer, or a label in quotes.
pub(crate) fn written_id(id: &Id, dtype: &DiscreteDType) -> String {
    as_dtype(dtype).describe_value(id)
}

/// `dtype` as the type of a column.
pub(crate) fn as_dtype(dtype: &DiscreteDType) -> DType {
    match dtype {
        DiscreteDType::I64 => DType::I64,
        DiscreteDType::Categorical(labels) => DType::Categorical(Arc::clone(labels)),
    }
}

/// The types of the group and actor ids of a container, for the labels in errors.
#[derive(Clone, Debug)]
pub(crate) struct IdDtypes {
    pub group: DiscreteDType,
    pub actor: DiscreteDType,
}

impl IdDtypes {
    pub(crate) const INTEGERS: Self = Self {
        group: DiscreteDType::I64,
        actor: DiscreteDType::I64,
    };
}

/// The ids of a type as a message lists them.
pub(crate) fn fmt_ids(dtype: &DiscreteDType) -> String {
    match dtype {
        DiscreteDType::I64 => "integers".to_string(),
        DiscreteDType::Categorical(labels) => fmt_names(labels.categories()),
    }
}

/// Two lists of names that are not equal, and where they differ first. A long list is
/// cut, and its first names can be equal.
fn fmt_different_names(expected: &[String], got: &[String]) -> String {
    let equal = expected.iter().zip(got).take_while(|(a, b)| a == b);
    let index = equal.count();
    let name = |names: &[String]| match names.get(index) {
        Some(name) => format!("'{name}'"),
        None => "nothing".to_string(),
    };
    format!(
        "expected {}, got {}. The first difference is at index {index}: expected {}, got {}",
        fmt_names(expected),
        fmt_names(got),
        name(expected),
        name(got)
    )
}

/// `count` of what `noun` names.
fn counted(count: usize, noun: &str) -> String {
    let s = if count == 1 { "" } else { "s" };
    format!("{count} {noun}{s}")
}

/// The sentence of an error that states how many samples a draw can choose from.
fn available_samples(count: usize) -> String {
    let verb = if count == 1 { "is" } else { "are" };
    format!("{} {verb} available", counted(count, "sample"))
}

/// Where a category occurs, as an error states it.
fn occurrences(unit: CoverageUnit, count: usize) -> String {
    match unit {
        CoverageUnit::Actor => format!("for {}", counted(count, "actor")),
        CoverageUnit::Block => format!("in {} of group_by", counted(count, "block")),
    }
}

/// The error of a lookup in a table or view of the caller. The lookup is not one that
/// the caller asked for by name, which makes a missing column a `ValueError`.
pub(crate) fn needed_column(error: impl Into<Error>) -> Error {
    match error.into() {
        Error::Data(columnar_store::Error::MissingKey(missing))
        | Error::Intervals(tabular_intervals::Error::Data(columnar_store::Error::MissingKey(
            missing,
        ))) => Error::MissingColumn(missing),
        other => other,
    }
}

/// How errors name the matrix that a classifier returns.
pub(crate) const PREDICT_PROBA_RESULT: &str = "the result of predict_proba";

/// The meaning of the axes of a probability matrix.
pub(crate) const PROBABILITY_AXES: &str =
    "one row per timestamp and one column per category of category_config";

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Data(e) => write!(f, "{e}"),
            Error::Trajectory(e) => write!(f, "{e}"),
            Error::NoIndividuals => write!(f, "trajectories contains no individual"),
            Error::EmptySelection {
                mode: SelectionMode::Select,
                example,
            } => {
                write!(f, "none of the given actors is the actor of an element")?;
                if let Some(id) = example {
                    write!(f, ", for example {id}")?;
                }
                write!(f, ". The property actors has the ids that can be selected")
            }
            Error::EmptySelection {
                mode: SelectionMode::Discard,
                ..
            } => write!(
                f,
                "actors has the actor of every element, and discard=True removes all of them. \
                 Leave out at least one"
            ),
            Error::EmptySelection {
                mode: SelectionMode::SelectDyads,
                ..
            } => write!(
                f,
                "the given actors do not include both the actor and the recipient of any dyad"
            ),
            Error::EmptySelection {
                mode: SelectionMode::DiscardDyads,
                ..
            } => write!(
                f,
                "every dyad has one of the given actors as its actor or its recipient, and \
                 discard=True removes all of them"
            ),
            Error::SelectionNotDyadic => write!(
                f,
                "include_recipients=True reads recipients, which a dataset of individuals does \
                 not have"
            ),
            Error::NoRowsLeft { rows: 0 } => {
                write!(f, "the container does not have samples to draw")
            }
            Error::NoRowsLeft { rows } => write!(
                f,
                "the sampler excludes all samples of the container, {rows} in total. \
                 Sampler.reset() removes the exclusions"
            ),
            Error::NoRowsInPool { rows: 0 } => write!(f, "pool is empty"),
            Error::NoRowsInPool { rows } => write!(
                f,
                "every index in pool, {rows} in total, is excluded or past the last sample of \
                 the container"
            ),
            Error::NoRowsAtRanks { ranks } => {
                let (key, its_rank) = match ranks.as_slice() {
                    [rank] => (rank.to_string(), "this neighbor rank"),
                    ranks => {
                        let ranks: Vec<String> = ranks.iter().map(i32::to_string).collect();
                        (
                            format!("({})", ranks.join(", ")),
                            "one of these neighbor ranks",
                        )
                    }
                };
                write!(
                    f,
                    "the container does not have samples to draw for the key {key} of \
                     size_per_rank. In such a sample, the recipient has {its_rank}, the dyad is \
                     background, and the actor is active toward another recipient. Excluded \
                     samples do not count"
                )
            }
            Error::NoSharedTimestamp => {
                write!(f, "no two individuals of the group share a timestamp")
            }
            Error::TooFewIndividuals { individuals } => write!(
                f,
                "a dyad needs two individuals, got {individuals}. Leave out groups with fewer \
                 than two, or use element_type=\"individual\""
            ),
            Error::DifferentTimestampGrids { first, second } => write!(
                f,
                "the trajectories of {first} and {second} are on different time grids: the same \
                 timestamp has another position in each. Map both with the same timestamp transform"
            ),
            Error::DeclaredTimestepLeavesOutRow {
                individual,
                timestep,
                timestamp,
            } => write!(
                f,
                "the declared timestep {timestep} leaves out the row of individual {individual} \
                 at the stored timestamp {timestamp}. Declare the spacing of the rows with \
                 Schema.with_timestep, or load without the rows that are not a whole number of \
                 timesteps after the first row of the individual"
            ),
            Error::InIndividual { individual, source } => {
                write!(f, "individual {individual}: {source}")
            }
            Error::InGroup { group, source } => write!(f, "group {group}: {source}"),
            Error::InvalidProbability {
                value,
                row,
                category,
            } => write!(
                f,
                "y_proba contains {value:?}, first in row {row} for the category '{category}'. \
                 Pass finite values that are at least 0"
            ),
            Error::NanProbability { row, category } => write!(
                f,
                "the new y_proba contains NaN, first in row {row} for the category '{category}'. \
                 Correct the result of predict_proba, or of the function for smooth_with"
            ),
            Error::UnusedColumns { unused, used } => {
                let quoted = |keys: &[ColumnKey]| {
                    let names: Vec<String> = keys.iter().map(|key| format!("'{key}'")).collect();
                    names.join(", ")
                };
                write!(
                    f,
                    "observations have columns that are not used here: {}. Keep the others with \
                     select_metadata_columns([{}])",
                    quoted(unused),
                    quoted(used)
                )
            }
            Error::InvalidSplitSize {
                size: Proportion::Fraction(size),
                ..
            } if *size <= 0.0 || *size >= 1.0 => {
                write!(
                    f,
                    "the fraction {size:?} for a split is not between 0 and 1"
                )
            }
            Error::InvalidSplitSize { size, actors } => write!(
                f,
                "the size {size} leaves one part of the split without actors. There are {actors} \
                 actors, and each part needs at least one"
            ),
            Error::InvalidSampleSize {
                size: Proportion::Fraction(size),
                ..
            } if *size > 1.0 => write!(f, "the fraction {size:?} of the samples is above 1"),
            Error::InvalidSampleSize { size, rows } => write!(
                f,
                "samples cannot be drawn with the size {size}. {}",
                available_samples(*rows)
            ),
            Error::InvalidCategorySize {
                category,
                size,
                rows,
            } => match size {
                Proportion::Fraction(size) if *size > 1.0 => {
                    write!(
                        f,
                        "the fraction {size:?} of the samples of '{category}' is above 1"
                    )
                }
                size => write!(
                    f,
                    "samples of '{category}' cannot be drawn with the size {size}. {}",
                    available_samples(*rows)
                ),
            },
            Error::UnannotatedContainer => write!(
                f,
                "the container has no annotations. Add them with with_annotations"
            ),
            Error::InvalidFoldCount { k, actors } => {
                write!(
                    f,
                    "k={k} is invalid for {actors} actors (need 2 <= k <= actors)"
                )
            }
            Error::MissingColumn(missing) => write!(f, "{missing}"),
            Error::Intervals(e) => write!(f, "{e}"),
            Error::OverlappingIntervals {
                element,
                intervals: [(start, stop), (next_start, next_stop)],
            } => write!(
                f,
                "the intervals of {element} overlap within its timestamps: {start} to {stop} \
                 and {next_start} to {next_stop}. An interval includes its stop. Each one has to \
                 stop before the next one starts"
            ),
            Error::InvalidCategory {
                argument,
                label,
                categories,
            } => write!(f, "{argument}: {}", fmt_unknown_category(label, categories)),
            Error::BackgroundNotSampled { background } => write!(
                f,
                "background '{background}' must be among the categories named in category_sizes"
            ),
            Error::NonFiniteThreshold { label, value } => {
                write!(
                    f,
                    "threshold for category label {label} must be finite, got {value}"
                )
            }
            Error::NegativeArgument { argument, value } => {
                write!(f, "{argument} must not be negative, got {value}")
            }
            Error::BackgroundTimestampLimit { argument, label } => write!(
                f,
                "{argument} has the background '{label}', but applies to the other categories \
                 only. Leave '{label}' out"
            ),
            Error::PriorityCount { rows, got } => write!(
                f,
                "priority returned {got} values for a table with {rows} rows. It must return one \
                 value per row"
            ),
            Error::NanPriority { row } => write!(
                f,
                "priority returned NaN for row {row} of the table. Every row needs a number"
            ),
            Error::LengthMismatch { expected, got } => {
                write!(f, "length mismatch: expected {expected}, got {got}")
            }
            Error::InvalidColumnShape {
                column,
                expected,
                got,
            } => {
                write!(f, "column '{column}' has shape {got}, expected {expected}")
            }
            Error::InvalidSourceShape {
                source,
                expected,
                got,
            } => {
                write!(f, "source '{source}' has shape {got}, expected {expected}")
            }
            Error::SourceTemporalMismatch {
                source,
                expected,
                got,
            } => {
                write!(
                    f,
                    "source '{source}' spans {got} timestamp(s), but the element spans {expected}"
                )
            }
            Error::InconsistentKeypoints {
                column,
                expected_k,
                got_k,
                individual,
            } => {
                write!(
                    f,
                    "individual {individual} has {got_k} keypoints in column '{column}', \
                     expected {expected_k}"
                )
            }
            Error::NoKeypointsSelected { column } => {
                write!(f, "the Point of column '{column}' has an empty selection")
            }
            Error::KeypointCountMismatch {
                column,
                expected,
                got,
            } => {
                write!(
                    f,
                    "column '{column}' has {got} keypoints, but the Point has a \
                     cardinality of {expected}"
                )
            }
            Error::UnknownIndividual(id) => {
                write!(f, "individual {id} not found in distance matrix")
            }
            Error::DistanceIdsMismatch { expected, got } => {
                let difference = match (expected, got) {
                    (DiscreteDType::Categorical(expected), DiscreteDType::Categorical(got)) => {
                        fmt_different_names(expected.categories(), got.categories())
                    }
                    _ => format!("expected {}, got {}", fmt_ids(expected), fmt_ids(got)),
                };
                write!(
                    f,
                    "dm has another list of individual ids than the container: {difference}. \
                     Compute dm for the same container, or leave it out"
                )
            }
            Error::TemporalOutOfBounds {
                dyad: [actor, recipient],
                requested: (start, stop),
                available: (first, last),
            } => {
                write!(
                    f,
                    "dm covers the timestamps {first} to {last}, but the dyad ({actor}, \
                     {recipient}) has {start} to {stop}. Compute dm for the same container, or \
                     leave it out"
                )
            }
            Error::IndexOutOfRange { index, total } => {
                write!(f, "index {index} out of range (total samples: {total})")
            }
            Error::PinExcludeConflict { index } => {
                write!(f, "index {index} cannot be both pinned and excluded")
            }
            Error::MandatoryIndexNotInSubset { index, category } => {
                write!(
                    f,
                    "pinned index {index} belongs to category '{category}' which is not in the sampled subset"
                )
            }
            Error::TooManyCategoriesForUnlabeled { count } => {
                write!(
                    f,
                    "unlabeled gaps allow at most 255 categories, got {count}"
                )
            }
            Error::TooManyCategoriesInFolds { count } => {
                write!(
                    f,
                    "splits and folds take at most 256 categories in all targets together, \
                     got {count}"
                )
            }
            Error::LabelShapeMismatch { expected, got } => write!(
                f,
                "the labels of a sampling function must have one row per sample and one column \
                 per target: expected {expected:?}, got {got:?}"
            ),
            Error::CategoryCountMismatch { counts, columns } => {
                let columns_of_y = counted(*columns, "column");
                write!(
                    f,
                    "n_categories has the length {counts}, but y has {columns_of_y}: "
                )?;
                if counts < columns {
                    write!(f, "column {counts} of y has no entry")
                } else {
                    write!(f, "y has no column {columns}")
                }
            }
            Error::InColumn { column, source } => write!(f, "column {column}: {source}"),
            Error::InvalidLabel { label } => write!(
                f,
                "the label {label} is no category code: a label is a whole number from 0 to \
                 255, or NaN where the target is unlabeled"
            ),
            Error::SampledTargetsDiffer { expected, got } => write!(
                f,
                "a sampling function must return the category configurations of the targets \
                 {expected:?} in this order, got {got:?}"
            ),
            Error::TargetOrderDiffers { expected, got } => write!(
                f,
                "category_config must have the targets in the order of the dataset, {expected:?}, got \
                 {got:?}. The matrices of the classifier are assigned to the targets by position"
            ),
            Error::LabelCountMismatch { rows, labels } => write!(
                f,
                "sampling_fn returned {} of features and {}. It must return one label per row",
                counted(*rows, "row"),
                counted(*labels, "label")
            ),
            Error::UnlabeledUnsupported => write!(
                f,
                "the classifier takes no unlabeled samples: use OneClassifierPerTarget or \
                 SharedTreesClassifier"
            ),
            Error::LabelWeightsUnsupported => write!(
                f,
                "the classifier takes no weight per label: pass balance_sample_weights=False, \
                 or use OneClassifierPerTarget or SharedTreesClassifier"
            ),
            Error::NoCategoryLeft { column } => {
                write!(f, "exclude names every category of column '{column}'")
            }
            Error::UnlabeledSample { index } => {
                write!(
                    f,
                    "the pinned index {index} is unlabeled and has no category to return as its label: pin labeled indices only"
                )
            }
            Error::ActorNotFound { group, actor } => {
                write!(f, "actor {actor} not found in group {group}")
            }
            Error::UnresolvedSource { source, advice } => write!(
                f,
                "the kernel reads the source '{source}', which is not supplied. {advice}"
            ),
            Error::MissingSourceArray { source, lacking } => write!(f, "{source} has {lacking}"),
            Error::DuplicateSource { source } => write!(
                f,
                "the source '{source}' is supplied more than once. Each source needs one column \
                 or one array"
            ),
            Error::ExtractorContainerMismatch { source } => {
                write!(
                    f,
                    "the extractor reads the recipient source '{source}', but individuals have \
                     no recipient. Use it on dyads or in a NeighborExtractor, or use a kernel \
                     without this source"
                )
            }
            Error::IncompatibleLayout => {
                write!(
                    f,
                    "order=\"F\" needs a WindowedKernel, a Kernel writes C order only. \
                     Use order=\"C\" or \"auto\""
                )
            }
            Error::NestedPerGroup => {
                write!(f, "nested PerGroup in SourceScope is not allowed")
            }
            Error::ColumnTypeMismatch {
                column,
                expected,
                got,
            } => {
                write!(f, "column '{column}' has dtype {got}, expected {expected}")
            }
            Error::PredictionCountMismatch { targets, matrices } => write!(
                f,
                "predict_proba must return one matrix per target: expected {targets}, got {matrices}"
            ),
            Error::CategoriesMismatch {
                column,
                owner,
                expected,
                got,
            } => write!(
                f,
                "column '{column}' must have the categories of {owner}: {}",
                fmt_different_names(expected, got)
            ),
            Error::PredictionShapeMismatch {
                matrix,
                expected_rows,
                expected_cols,
                got_shape,
            } => write!(
                f,
                "{matrix} has shape {}, expected ({expected_rows}, {expected_cols}): \
                 {PROBABILITY_AXES}",
                fmt_shape(got_shape)
            ),
            Error::NotFitted => write!(
                f,
                "model is not fitted: it has no attribute classes_, which fit sets. Call fit first"
            ),
            Error::CategoryCodeOutOfRange {
                argument,
                code,
                n_categories,
            } => {
                write!(
                    f,
                    "{argument} contains category code {code}, which is out of range for \
                     {n_categories} categories (valid codes are in [0, {n_categories}))"
                )
            }
            Error::InconsistentFoldCategories => {
                write!(
                    f,
                    "sampling_fn returned a different category_config than for another fold. It \
                     must return the same one in every fold"
                )
            }
            Error::WeightCountMismatch { labels, weights } => {
                write!(
                    f,
                    "balance_sample_weights returned {weights} weights for {labels} \
                     labels. It must return one weight per label."
                )
            }
            Error::InsufficientCategoryCoverage {
                category,
                unit,
                carriers,
                required,
            } => {
                let too_few = carriers.len() < *required;
                write!(f, "category {category} ")?;
                if carriers.is_empty() {
                    write!(f, "does not occur")?;
                } else {
                    // A large dataset can have thousands of carriers.
                    let (named, others) = carriers.split_at(carriers.len().min(*required));
                    let only = if too_few { "only " } else { "" };
                    let occurrences = occurrences(*unit, carriers.len());
                    write!(f, "occurs {only}{occurrences} ({}", named.join(", "))?;
                    if !others.is_empty() {
                        write!(f, ", and {} more", others.len())?;
                    }
                    write!(f, ")")?;
                }
                if too_few {
                    write!(f, ", but each of the {required} parts needs it")?;
                } else {
                    write!(
                        f,
                        ", but no division gives each of the {required} parts every required \
                         category"
                    )?;
                }
                write!(
                    f,
                    ". Pass the other categories as the argument categories of split, k_fold or \
                     k_fold_predict, or annotate the dataset without this category"
                )
            }
            Error::NoCoverageFound {
                category,
                unit,
                carriers,
            } => write!(
                f,
                "the search found no parts that all have every required category. The rarest is \
                 {category}, which occurs {}. Another random_state can succeed",
                occurrences(*unit, *carriers)
            ),
            Error::TooFewBlocks {
                blocks,
                required,
                partitions,
            } => write!(
                f,
                "group_by has {}, fewer than the {required} {partitions}. The actors of a block \
                 stay together",
                counted(*blocks, "block")
            ),
            Error::NoBlockFitsSplitSize {
                smallest_block,
                size,
            } => write!(
                f,
                "size gives the first part {}, but the smallest block of group_by has {}. The \
                 actors of a block stay together",
                counted(*size, "actor"),
                counted(*smallest_block, "actor")
            ),
            Error::UngroupedUnit {
                scope,
                subject,
                role,
            } => write!(
                f,
                "group_by scope grouping_scope.{scope} has no block for {subject}. Every {role} \
                 of the dataset needs one"
            ),
            Error::GroupingScopeNotDyadic { scope } => {
                write!(
                    f,
                    "group_by scope grouping_scope.{scope} reads recipients, \
                     which a dataset of individuals does not have"
                )
            }
            Error::UnknownGroupingKey { scope, key } => {
                write!(
                    f,
                    "group_by scope grouping_scope.{scope} maps {key}, \
                     which the dataset does not contain"
                )
            }
            Error::ConflictingUnitBlocks {
                group,
                actor,
                blocks,
            } => {
                write!(
                    f,
                    "group_by gives the dyads of actor {actor} of group {group} different \
                     blocks ({}). A split does not divide the dyads of an actor",
                    blocks.join(", ")
                )
            }
            Error::NotDiscretized => write!(
                f,
                "predicted category labels are unset; call discretize() first"
            ),
            Error::Smoothing(e) => write!(f, "{e}"),
            #[cfg(feature = "python")]
            Error::PythonError(e) => write!(f, "Python error: {e}"),
            Error::MissingSchemaKey { key } => {
                write!(
                    f,
                    "the schema has no {key} key; call with_{key}_key(...) on it first"
                )
            }
            Error::ScatteredRows {
                individual,
                columns,
            } => write!(
                f,
                "the rows of {individual} are not next to each other. Sort the rows by {} first",
                fmt_names(columns)
            ),
            Error::InconsistentTimestep => {
                write!(
                    f,
                    "the timestamps do not fit one inferred timestep; \
                     declare it with Schema.with_timestep"
                )
            }
            Error::SingleRowsWithoutTimestep => {
                write!(
                    f,
                    "no timestep can be inferred if every individual has a single row; \
                     declare it with Schema.with_timestep"
                )
            }
            Error::OffsetsNotOnSharedGrid {
                first,
                earliest,
                timestep,
                inferred,
            } => {
                write!(
                    f,
                    "the first timestamp {first:?} is not a whole number of timesteps of \
                     {timestep} after {earliest:?}, the earliest timestamp of the group"
                )?;
                if let Some(stored) = inferred {
                    write!(
                        f,
                        ". Declare the timestep of the stored timestamps with \
                         Schema.with_timestep if it is not {stored}"
                    )?;
                }
                Ok(())
            }
            Error::MultipleGroups { column } => write!(
                f,
                "the column '{column}' has more than one group, and a Group takes one. Use \
                 Dataset.from_view or Dataset.from_file"
            ),
            Error::NoTargets => write!(f, "category_config names no target"),
            Error::DuplicateTarget { target } => {
                write!(f, "target {target:?} is given more than once")
            }
            Error::UnknownTarget { name, targets } => {
                write!(
                    f,
                    "no target has the name {name:?}, the targets are {targets:?}"
                )
            }
            Error::TargetMismatch {
                argument,
                missing,
                unknown,
                targets,
            } => {
                write!(f, "the names in {argument} do not match the targets:")?;
                if !missing.is_empty() {
                    write!(f, " it leaves out {missing:?}")?;
                }
                if !missing.is_empty() && !unknown.is_empty() {
                    write!(f, " and")?;
                }
                if !unknown.is_empty() {
                    write!(f, " it names {unknown:?}, which are not targets")?;
                }
                write!(f, ". The targets are {targets:?}.")
            }
            Error::TargetElementsDiffer { target } => {
                write!(
                    f,
                    "target {target:?} has other elements than the other targets: select actors \
                     on the dataset with all targets"
                )
            }
            Error::InTarget { target, source } => write!(f, "target {target:?}: {source}"),
            Error::NoFittedClassifier => {
                write!(f, "fit must return the fitted classifier with `classes_`")
            }
            Error::InFold { fold, source } => write!(f, "fold {fold}: {source}"),
            Error::NoGroup => write!(
                f,
                "a NeighborExtractor needs the other individuals of the group, but the Individual \
                 or Dyad was created without a group. Use one of a Group, or the Group itself"
            ),
            Error::InDyad {
                dyad: [actor, recipient],
                source,
            } => write!(f, "dyad ({actor}, {recipient}): {source}"),
            Error::InExtractor { extractor, source } => {
                write!(f, "extractor '{extractor}': {source}")
            }
            Error::DrawnRowsLack { categories } => write!(
                f,
                "sampling_fn did not draw samples of '{}'. Every draw needs samples of all \
                 categories in the category_config that it returns. If the training data lack \
                 samples of a category, return labels and a category_config without it. In a \
                 cross-validation, do this in every fold",
                categories.join("' or '")
            ),
        }
    }
}

impl std::error::Error for Error {}

fn non_scalar_column(column: ColumnKey, shape: &[usize]) -> Error {
    Error::InvalidColumnShape {
        column,
        expected: "scalar".into(),
        got: fmt_shape(shape),
    }
}

impl From<columnar_store::Error> for Error {
    fn from(e: columnar_store::Error) -> Self {
        match e {
            columnar_store::Error::NonScalarSlice {
                key: Some(column),
                ref shape,
            } => non_scalar_column(column, shape),
            other => Error::Data(other),
        }
    }
}

impl From<trajectory::Error> for Error {
    fn from(e: trajectory::Error) -> Self {
        Error::Trajectory(e)
    }
}

impl From<tabular_intervals::Error> for Error {
    fn from(e: tabular_intervals::Error) -> Self {
        match e {
            tabular_intervals::Error::ColumnNotScalar { column, ref shape } => {
                non_scalar_column(column, shape)
            }
            other => Error::Intervals(other),
        }
    }
}

impl From<postural_features::window::WindowError> for Error {
    fn from(e: postural_features::window::WindowError) -> Self {
        Error::Smoothing(e)
    }
}

/// Crate-level result alias.
pub type Result<T> = std::result::Result<T, Error>;

#[cfg(test)]
mod tests {
    use super::*;
    use columnar_store::CategoricalDtype;

    #[test]
    fn error_from_columnar_store_names_a_non_scalar_column() {
        let err: Error = columnar_store::Error::NonScalarSlice {
            key: Some(ColumnKey::new("keypoints")),
            shape: vec![4, 3],
        }
        .into();
        let msg = err.to_string();
        assert!(matches!(err, Error::InvalidColumnShape { .. }), "{msg}");
        assert!(msg.contains("keypoints"), "{msg}");
        assert!(msg.contains("(4, 3)"), "{msg}");
    }

    #[test]
    fn error_from_intervals_names_a_non_scalar_column() {
        let err: Error = tabular_intervals::Error::ColumnNotScalar {
            column: ColumnKey::new("actor"),
            shape: vec![2, 2],
        }
        .into();
        let msg = err.to_string();
        assert!(matches!(err, Error::InvalidColumnShape { .. }), "{msg}");
        assert!(msg.contains("actor"), "{msg}");
        assert!(msg.contains("(2, 2)"), "{msg}");
    }

    #[test]
    fn distances_with_a_long_list_of_other_ids() {
        let labels = |last: &[&str]| {
            let shared = (0..11).map(|i| format!("rat_{i}"));
            let names = shared.chain(last.iter().map(ToString::to_string));
            let dtype = CategoricalDtype::new(names.collect()).unwrap();
            DiscreteDType::Categorical(Arc::new(dtype))
        };
        let listed = "'rat_0', 'rat_1', 'rat_2', 'rat_3', 'rat_4', 'rat_5', 'rat_6', 'rat_7', \
                      'rat_8', 'rat_9'";
        for (last, others, id) in [
            (&["vole"][..], "2 others", "'vole'"),
            (&[][..], "1 other", "nothing"),
        ] {
            let error = Error::DistanceIdsMismatch {
                expected: labels(&["mouse"]),
                got: labels(last),
            };
            assert_eq!(
                error.to_string(),
                format!(
                    "dm has another list of individual ids than the container: expected {listed} \
                     and 2 others, got {listed} and {others}. The first difference is at index \
                     11: expected 'mouse', got {id}. Compute dm for the same container, or leave \
                     it out"
                )
            );
        }
    }

    #[test]
    fn error_from_columnar_store() {
        let data_err = columnar_store::Error::Empty;
        let err: Error = data_err.into();
        assert!(err.to_string().contains("empty"));
    }

    #[test]
    fn error_from_trajectory() {
        let traj_err = trajectory::Error::NotSorted;
        let err: Error = traj_err.into();
        assert!(err.to_string().contains("not sorted"));
    }

    #[test]
    fn a_draw_without_samples_is_shown_with_the_reason() {
        for (error, expected) in [
            (
                Error::NoRowsLeft { rows: 0 },
                "the container does not have samples to draw",
            ),
            (
                Error::NoRowsLeft { rows: 60 },
                "the sampler excludes all samples of the container, 60 in total. \
                 Sampler.reset() removes the exclusions",
            ),
            (Error::NoRowsInPool { rows: 0 }, "pool is empty"),
            (
                Error::NoRowsInPool { rows: 2 },
                "every index in pool, 2 in total, is excluded or past the last sample of the \
                 container",
            ),
            (
                Error::NoRowsAtRanks { ranks: vec![5] },
                "the container does not have samples to draw for the key 5 of size_per_rank. In \
                 such a sample, the recipient has this neighbor rank, the dyad is background, \
                 and the actor is active toward another recipient. Excluded samples do not count",
            ),
            (
                Error::NoRowsAtRanks { ranks: vec![5, 7] },
                "the container does not have samples to draw for the key (5, 7) of \
                 size_per_rank. In such a sample, the recipient has one of these neighbor ranks, \
                 the dyad is background, and the actor is active toward another recipient. \
                 Excluded samples do not count",
            ),
        ] {
            assert_eq!(error.to_string(), expected);
        }
    }

    #[test]
    fn a_draw_with_another_number_of_labels_is_shown_with_both_numbers() {
        for (rows, labels, expected) in [
            (9, 10, "9 rows of features and 10 labels"),
            (1, 0, "1 row of features and 0 labels"),
            (0, 1, "0 rows of features and 1 label"),
        ] {
            assert_eq!(
                Error::LabelCountMismatch { rows, labels }.to_string(),
                format!("sampling_fn returned {expected}. It must return one label per row")
            );
        }
    }

    #[test]
    fn a_draw_without_a_category_is_shown_with_its_name() {
        for (categories, named) in [
            (vec!["a".to_string()], "'a'"),
            (vec!["a".to_string(), "b".to_string()], "'a' or 'b'"),
        ] {
            assert_eq!(
                Error::DrawnRowsLack { categories }.to_string(),
                format!(
                    "sampling_fn did not draw samples of {named}. Every draw needs samples of \
                     all categories in the category_config that it returns. If the training data \
                     lack samples of a category, return labels and a category_config without it. \
                     In a cross-validation, do this in every fold"
                )
            );
        }
    }

    #[test]
    fn a_split_size_is_shown_with_the_reason_that_it_fails() {
        let written = |size, actors| Error::InvalidSplitSize { size, actors }.to_string();
        for size in [0.0, 1.0, 1.5, -0.2] {
            assert_eq!(
                written(Proportion::Fraction(size), 6),
                format!("the fraction {size:?} for a split is not between 0 and 1")
            );
        }
        for (size, shown) in [
            (Proportion::Count(99), "99"),
            (Proportion::Fraction(0.01), "0.01"),
        ] {
            assert_eq!(
                written(size, 6),
                format!(
                    "the size {shown} leaves one part of the split without actors. There are 6 \
                     actors, and each part needs at least one"
                )
            );
        }
    }

    #[test]
    fn a_sample_size_is_shown_with_the_reason_that_it_fails() {
        for (size, rows, expected) in [
            (
                Proportion::Fraction(1.5),
                40,
                "the fraction 1.5 of the samples is above 1",
            ),
            (
                Proportion::Fraction(0.0),
                40,
                "samples cannot be drawn with the size 0.0. 40 samples are available",
            ),
            (
                Proportion::Count(0),
                1,
                "samples cannot be drawn with the size 0. 1 sample is available",
            ),
        ] {
            assert_eq!(
                Error::InvalidSampleSize { size, rows }.to_string(),
                expected
            );
        }
    }

    #[test]
    fn error_display_unannotated_container() {
        let err = Error::UnannotatedContainer;
        assert!(err.to_string().contains("no annotations"));
    }

    #[test]
    fn error_display_invalid_fold_count() {
        let err = Error::InvalidFoldCount { k: 10, actors: 3 };
        assert!(err.to_string().contains("k=10"));
        assert!(err.to_string().contains("3 actors"));
    }

    #[test]
    fn error_display_intervals() {
        let inner = tabular_intervals::Error::LengthMismatch {
            start_len: 3,
            stop_len: 5,
        };
        let err: Error = inner.into();
        assert!(err.to_string().contains("3"));
    }

    #[test]
    fn error_display_length_mismatch() {
        let err = Error::LengthMismatch {
            expected: 10,
            got: 7,
        };
        let msg = err.to_string();
        assert!(msg.contains("10"));
        assert!(msg.contains("7"));
    }

    #[test]
    fn error_display_invalid_column_shape() {
        let err = Error::InvalidColumnShape {
            column: ColumnKey::new("keypoints"),
            expected: "(*, K, 2)".into(),
            got: "(100, 3)".into(),
        };
        let msg = err.to_string();
        assert!(msg.contains("keypoints"));
        assert!(msg.contains("(*, K, 2)"));
    }

    #[test]
    fn error_display_inconsistent_keypoints() {
        let err = Error::InconsistentKeypoints {
            column: ColumnKey::new("kp"),
            expected_k: 3,
            got_k: 4,
            individual: "'c'".into(),
        };
        assert_eq!(
            err.to_string(),
            "individual 'c' has 4 keypoints in column 'kp', expected 3"
        );
    }

    #[test]
    fn error_display_unknown_individual() {
        let err = Error::UnknownIndividual("99".into());
        let msg = err.to_string();
        assert!(msg.contains("99"));
    }

    #[test]
    fn error_display_temporal_out_of_bounds() {
        let err = Error::TemporalOutOfBounds {
            dyad: ["'a'".into(), "'b'".into()],
            requested: (5, 15),
            available: (0, 10),
        };
        assert_eq!(
            err.to_string(),
            "dm covers the timestamps 0 to 10, but the dyad ('a', 'b') has 5 to 15. \
             Compute dm for the same container, or leave it out"
        );
    }

    #[test]
    fn error_display_index_out_of_range() {
        let err = Error::IndexOutOfRange {
            index: 42,
            total: 30,
        };
        let msg = err.to_string();
        assert!(msg.contains("42"));
        assert!(msg.contains("30"));
    }

    #[test]
    fn error_display_pin_exclude_conflict() {
        let err = Error::PinExcludeConflict { index: 7 };
        let msg = err.to_string();
        assert!(msg.contains("7"));
        assert!(msg.contains("pinned"));
        assert!(msg.contains("excluded"));
    }

    #[test]
    fn error_display_actor_not_found() {
        let err = Error::ActorNotFound {
            group: "100".into(),
            actor: "42".into(),
        };
        let msg = err.to_string();
        assert!(msg.contains("42"));
        assert!(msg.contains("100"));
    }

    #[test]
    fn error_display_unresolved_source() {
        let err = Error::UnresolvedSource {
            source: "velocity".into(),
            advice: "Pass an array in static_sources".into(),
        };
        assert_eq!(
            err.to_string(),
            "the kernel reads the source 'velocity', which is not supplied. \
             Pass an array in static_sources"
        );
    }

    #[test]
    fn error_display_duplicate_source() {
        let err = Error::DuplicateSource {
            source: "speed".into(),
        };
        assert_eq!(
            err.to_string(),
            "the source 'speed' is supplied more than once. Each source needs one column or one \
             array"
        );
    }

    #[test]
    fn error_display_extractor_container_mismatch() {
        let err = Error::ExtractorContainerMismatch {
            source: "recipient".into(),
        };
        let msg = err.to_string();
        assert!(msg.contains("recipient"));
        assert!(msg.contains("individuals have no recipient"));
    }

    #[test]
    fn error_display_incompatible_layout() {
        let err = Error::IncompatibleLayout;
        assert!(err.to_string().contains("order=\"F\""));
    }

    #[test]
    fn error_display_nested_per_group() {
        let err = Error::NestedPerGroup;
        let msg = err.to_string();
        assert!(msg.contains("PerGroup"));
        assert!(msg.contains("not allowed"));
    }

    #[test]
    fn error_display_prediction_shape_mismatch() {
        let err = Error::PredictionShapeMismatch {
            matrix: "y_proba",
            expected_rows: 100,
            expected_cols: 3,
            got_shape: vec![100, 5],
        };
        assert_eq!(
            err.to_string(),
            "y_proba has shape (100, 5), expected (100, 3): \
             one row per timestamp and one column per category of category_config"
        );
    }

    #[test]
    fn error_display_not_discretized() {
        let err = Error::NotDiscretized;
        assert!(err.to_string().contains("discretize"));
    }

    #[test]
    fn a_missing_timestep_names_the_method_that_declares_it() {
        for error in [
            Error::InconsistentTimestep,
            Error::SingleRowsWithoutTimestep,
        ] {
            assert!(
                error.to_string().contains("Schema.with_timestep"),
                "{error}"
            );
        }
    }
}
