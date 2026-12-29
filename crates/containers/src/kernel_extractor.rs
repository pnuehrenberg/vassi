use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use columnar_store::{DiscreteDType, F64, TypedKey, fmt_shape};
use ndarray::{ArrayD, ArrayViewD, ArrayViewMut2, ArrayViewMut3, CowArray, IxDyn, ShapeBuilder};
use postural_features::input::SourceShape;
use postural_features::physical::SourceRequirement;
use postural_features::prelude::{InputData, Kernel, MemoryLayout, WindowedKernel};
use trajectory::{Quantized, TrajectoryView};

use crate::Id;
use crate::annotation::AnnotationState;
use crate::element::{Dyad, Element, Individual};
use crate::error::{Error, IdDtypes, Result, written_id};
use crate::extractor::Extractor;
use crate::prediction::PredictionState;

// ---------------------------------------------------------------------------
// ComputeKernel
// ---------------------------------------------------------------------------

/// A raw or a windowed kernel.
#[derive(Clone)]
pub enum ComputeKernel {
    /// Computes C-contiguous output only.
    Raw(Arc<Kernel>),
    Windowed(Arc<WindowedKernel>),
}

/// Reborrow a 2-D `(n, k*d)` view as `(n, k, d)`.
///
/// Column `j` is `k_idx * d + d_idx` under `C` and `k_idx + d_idx * k` under
/// `Fortran`. `into_shape_with_order` refuses the views of some rows or columns.
fn reborrow_3d<'a>(
    out: &'a mut ArrayViewMut2<'_, f64>,
    (n, k, d): (usize, usize, usize),
    layout: MemoryLayout,
) -> ArrayViewMut3<'a, f64> {
    assert_eq!(out.dim(), (n, k * d));
    let stride = |axis: usize| {
        usize::try_from(out.strides()[axis]).expect("the axes of `out` are not reversed")
    };
    let (rows, columns) = (stride(0), stride(1));
    let (k_stride, d_stride) = match layout {
        MemoryLayout::C => (d * columns, columns),
        MemoryLayout::Fortran => (columns, k * columns),
    };
    let ptr = out.as_mut_ptr();
    // SAFETY: the strides map each `(i, k_idx, d_idx)` to its own element of the
    // 2-D view, and `'a` keeps `out` mutably borrowed while the result lives.
    unsafe { ArrayViewMut3::from_shape_ptr((n, k, d).strides((rows, k_stride, d_stride)), ptr) }
}

impl ComputeKernel {
    pub fn required_sources(&self) -> &[String] {
        match self {
            Self::Raw(k) => k.required_sources(),
            Self::Windowed(wk) => wk.required_sources(),
        }
    }

    pub fn required_static_sources(&self) -> &[String] {
        match self {
            Self::Raw(k) => k.required_static_sources(),
            Self::Windowed(wk) => wk.required_static_sources(),
        }
    }

    /// Number of named features (K).
    pub fn num_features(&self) -> usize {
        match self {
            Self::Raw(k) => k.num_features(),
            Self::Windowed(wk) => wk.num_features(),
        }
    }

    /// Values per feature (D).
    pub fn dimensionality(&self) -> usize {
        match self {
            Self::Raw(k) => k.dimensionality(),
            Self::Windowed(wk) => wk.dimensionality(),
        }
    }

    /// Columns of the feature matrix, one for each value of each feature.
    pub(crate) fn num_columns(&self) -> usize {
        self.num_features() * self.dimensionality()
    }

    /// The names of the features, from the method `names` of the kernel.
    pub fn names(
        &self,
        depth: Option<usize>,
        max_args: usize,
        max_reduce_args: usize,
    ) -> std::result::Result<Vec<String>, String> {
        match self {
            Self::Raw(kernel) => kernel.names(depth, max_args, max_reduce_args),
            Self::Windowed(windowed) => windowed.names(depth, max_args, max_reduce_args),
        }
    }

    fn kernel(&self) -> &Kernel {
        match self {
            Self::Raw(kernel) => kernel,
            Self::Windowed(windowed) => windowed.kernel(),
        }
    }

    /// How many points the kernel reads from the named source, and how many
    /// values of each. `None` for a source that the kernel does not read.
    pub(crate) fn source_requirement(
        &self,
        name: &str,
        position: SourcePosition,
    ) -> Option<SourceRequirement> {
        let bytecode = self.kernel().bytecode();
        let (names, requirements) = match position {
            SourcePosition::Temporal => (bytecode.source_names(), bytecode.source_requirements()),
            SourcePosition::Static => (
                bytecode.static_source_names(),
                bytecode.static_source_requirements(),
            ),
        };
        let index = names.iter().position(|candidate| candidate == name)?;
        requirements.get(index).copied().flatten()
    }

    /// Compute the features at `indices` into `out` of shape `(n, k*d)`.
    fn extract_into(
        &self,
        inputs: &InputData,
        indices: &[usize],
        layout: MemoryLayout,
        out: &mut ArrayViewMut2<'_, f64>,
    ) {
        let shape = (indices.len(), self.num_features(), self.dimensionality());
        match self {
            Self::Raw(kernel) if out.is_standard_layout() => kernel
                .compute_into(inputs, Some(indices), &mut reborrow_3d(out, shape, layout))
                .expect("kernel compute: sources and indices validated"),
            Self::Raw(kernel) => {
                let features = kernel
                    .compute(inputs, Some(indices))
                    .expect("kernel compute: sources and indices validated");
                reborrow_3d(out, shape, layout).assign(&features);
            }
            Self::Windowed(windowed) => windowed
                .compute_into(inputs, Some(indices), &mut reborrow_3d(out, shape, layout))
                .expect("windowed compute: sources and indices validated"),
        }
    }
}

// ---------------------------------------------------------------------------
// Source shapes
// ---------------------------------------------------------------------------

/// A kernel source array of any accepted shape, shared between extractor clones.
pub type SourceArray = Arc<ArrayD<f64>>;

/// Where a source sits among the inputs of a kernel. Each position takes points
/// or vectors in one array shape and scalars in another.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SourcePosition {
    /// Read per timestamp: `(T, N, 2)` points or vectors, `(T, N)` scalars.
    Temporal,
    /// Broadcast across timestamps: `(N, 2)` points or vectors, `(N,)` scalars.
    Static,
}

impl SourcePosition {
    fn shapes(self) -> [SourceShape; 2] {
        match self {
            Self::Temporal => [SourceShape::Temporal, SourceShape::TemporalScalar],
            Self::Static => [SourceShape::Static, SourceShape::StaticScalar],
        }
    }

    /// The shapes this position accepts for a source read as `requirement`
    /// describes: the one with as many values per point, or both for a source
    /// that the kernel does not read.
    fn accepted(self, requirement: Option<SourceRequirement>) -> Vec<SourceShape> {
        let shapes = self.shapes();
        let Some(requirement) = requirement else {
            return shapes.to_vec();
        };
        let narrowed: Vec<SourceShape> = shapes
            .into_iter()
            .filter(|shape| source_width(*shape) == requirement.dimensionality)
            .collect();
        // Every expression reads one or two values per point.
        debug_assert!(
            !narrowed.is_empty(),
            "no source shape carries {} values per point",
            requirement.dimensionality
        );
        narrowed
    }

    /// Which of the two shapes `dims` is. They differ in rank.
    pub(crate) fn door(self, dims: &[usize]) -> Option<SourceShape> {
        self.shapes().into_iter().find(|shape| shape.accepts(dims))
    }
}

/// Values per point.
fn source_width(shape: SourceShape) -> usize {
    match shape {
        SourceShape::Temporal | SourceShape::Static => 2,
        SourceShape::TemporalScalar | SourceShape::StaticScalar => 1,
    }
}

fn points_carried(shape: SourceShape, dims: &[usize]) -> usize {
    match shape {
        SourceShape::Temporal | SourceShape::TemporalScalar => dims[1],
        SourceShape::Static | SourceShape::StaticScalar => dims[0],
    }
}

/// `shape` as an error states it, with its number of points if that is fixed.
pub(crate) fn describe_shape(shape: SourceShape, points: Option<usize>) -> String {
    let n = points.map_or("N".to_string(), |points| points.to_string());
    let s = if points == Some(1) { "" } else { "s" };
    match shape {
        SourceShape::Temporal => {
            format!("(T, {n}, 2): x and y of {n} point{s} at each of T timestamps")
        }
        SourceShape::TemporalScalar => {
            format!("(T, {n}): {n} value{s} at each of T timestamps")
        }
        SourceShape::Static => format!("({n}, 2): x and y of {n} point{s}"),
        SourceShape::StaticScalar => format!("({n},): {n} value{s}"),
    }
}

/// The shape expected instead of `dims`, `None` if `dims` is accepted.
pub(crate) fn source_shape_rejection(
    dims: &[usize],
    position: SourcePosition,
    requirement: Option<SourceRequirement>,
) -> Option<String> {
    let accepted = position.accepted(requirement);
    let points = requirement.map(|requirement| requirement.cardinality);
    let fits = |shape: &SourceShape| {
        shape.accepts(dims) && points.is_none_or(|points| points == points_carried(*shape, dims))
    };
    if accepted.iter().any(fits) {
        return None;
    }
    let described: Vec<String> = accepted
        .into_iter()
        .map(|shape| describe_shape(shape, points))
        .collect();
    Some(described.join(", or "))
}

pub(crate) fn check_source_shape(
    kernel: &ComputeKernel,
    name: &str,
    dims: &[usize],
    position: SourcePosition,
) -> Result<()> {
    let requirement = kernel.source_requirement(name, position);
    match source_shape_rejection(dims, position, requirement) {
        None => Ok(()),
        Some(expected) => Err(Error::InvalidSourceShape {
            source: name.to_string(),
            expected,
            got: fmt_shape(dims),
        }),
    }
}

// ---------------------------------------------------------------------------
// SourceScope
// ---------------------------------------------------------------------------

/// Which elements read which value of a source.
pub enum SourceScope<T> {
    Global(T),
    /// By group. The values are scopes themselves, but no `PerGroup`.
    PerGroup(BTreeMap<Id, SourceScope<T>>),
    /// By actor id, in every group.
    PerActor(BTreeMap<Id, T>),
    /// By recipient id, in every group. For dyads only.
    PerRecipient(BTreeMap<Id, T>),
    /// By actor and recipient id, in every group. For dyads only.
    PerDyad(BTreeMap<(Id, Id), T>),
}

impl<T> SourceScope<T> {
    /// Refuse a `PerGroup` inside a `PerGroup`.
    pub fn validate(&self) -> Result<()> {
        if let Self::PerGroup(map) = self {
            for inner in map.values() {
                if matches!(inner, Self::PerGroup(_)) {
                    return Err(Error::NestedPerGroup);
                }
            }
        }
        Ok(())
    }

    /// The value for one element, of a scope that passed [`validate`](Self::validate).
    ///
    /// The error says what the scope lacks and writes ids by `id_dtypes`.
    fn resolve_validated(
        &self,
        group_id: Option<&Id>,
        actor_id: &Id,
        recipient_id: Option<&Id>,
        id_dtypes: &IdDtypes,
    ) -> std::result::Result<&T, String> {
        let written = |id| written_id(id, &id_dtypes.actor);
        match self {
            Self::Global(v) => Ok(v),
            Self::PerActor(map) => map
                .get(actor_id)
                .ok_or_else(|| format!("no array for actor {}", written(actor_id))),
            Self::PerRecipient(map) => {
                let rid = recipient_id
                    .ok_or("an array per recipient, but the elements are individuals")?;
                map.get(rid)
                    .ok_or_else(|| format!("no array for recipient {}", written(rid)))
            }
            Self::PerDyad(map) => {
                let rid =
                    recipient_id.ok_or("an array per dyad, but the elements are individuals")?;
                let key = (actor_id.clone(), rid.clone());
                map.get(&key).ok_or_else(|| {
                    format!(
                        "no array for dyad ({}, {})",
                        written(actor_id),
                        written(rid)
                    )
                })
            }
            Self::PerGroup(map) => {
                let gid = group_id.ok_or("an array per group, but the container has no groups")?;
                let group = || format!("group {}", written_id(gid, &id_dtypes.group));
                let inner = map
                    .get(gid)
                    .ok_or_else(|| format!("no array for {}", group()))?;
                inner
                    .resolve_validated(None, actor_id, recipient_id, id_dtypes)
                    .map_err(|lacking| format!("{lacking} in {}", group()))
            }
        }
    }

    pub fn resolve(
        &self,
        group_id: Option<&Id>,
        actor_id: &Id,
        recipient_id: Option<&Id>,
    ) -> Result<&T> {
        self.validate()?;
        self.resolve_validated(group_id, actor_id, recipient_id, &IdDtypes::INTEGERS)
            .map_err(|lacking| Error::MissingSourceArray {
                source: "the scope".to_string(),
                lacking,
            })
    }

    /// Every value this scope can resolve to, in key order.
    pub(crate) fn values(&self) -> Vec<&T> {
        match self {
            Self::Global(value) => vec![value],
            Self::PerActor(map) | Self::PerRecipient(map) => map.values().collect(),
            Self::PerDyad(map) => map.values().collect(),
            Self::PerGroup(map) => map.values().flat_map(|inner| inner.values()).collect(),
        }
    }
}

/// Scoped temporal source arrays, each `(T, N, 2)` or `(T, N)`.
pub type ScopedSources = BTreeMap<String, SourceScope<SourceArray>>;

/// Scoped static source arrays, each `(N, 2)` or `(N,)`.
pub type ScopedStaticSources = BTreeMap<String, SourceScope<SourceArray>>;

/// The sources of one element, from scopes that passed `SourceScope::validate`.
pub(crate) fn resolve_sources_validated<T: Clone>(
    scoped: &BTreeMap<String, SourceScope<T>>,
    group_id: Option<&Id>,
    actor_id: &Id,
    recipient_id: Option<&Id>,
    id_dtypes: &IdDtypes,
) -> Result<BTreeMap<String, T>> {
    scoped
        .iter()
        .map(|(name, scope)| {
            let value = scope
                .resolve_validated(group_id, actor_id, recipient_id, id_dtypes)
                .map_err(|lacking| Error::MissingSourceArray {
                    source: format!("source '{name}'"),
                    lacking,
                })?;
            Ok((name.clone(), value.clone()))
        })
        .collect()
}

// ---------------------------------------------------------------------------
// KernelExtractor
// ---------------------------------------------------------------------------

/// A kernel with the columns and arrays that its sources are read from.
///
/// The two source maps go from column name to kernel source name.
pub struct KernelExtractor {
    kernel: ComputeKernel,
    layout: MemoryLayout,
    actor_sources: BTreeMap<String, String>,
    recipient_sources: BTreeMap<String, String>,
    additional_sources: Option<BTreeMap<String, SourceArray>>,
    static_sources: Option<BTreeMap<String, SourceArray>>,
    // An extractor has either flat or scoped sources.
    scoped_additional: Option<ScopedSources>,
    scoped_static: Option<ScopedStaticSources>,
    /// The types of the keys of the scopes.
    id_dtypes: IdDtypes,
}

impl KernelExtractor {
    /// An extractor for individuals.
    ///
    /// `additional_sources` and `static_sources` hold arrays by kernel source
    /// name, in the shapes of `SourcePosition`.
    pub fn new(
        kernel: ComputeKernel,
        actor_sources: BTreeMap<String, String>,
        additional_sources: Option<BTreeMap<String, SourceArray>>,
        static_sources: Option<BTreeMap<String, SourceArray>>,
        layout: Option<MemoryLayout>,
    ) -> Result<Self> {
        let recipient_sources = BTreeMap::new();
        let layout = resolve_layout(&kernel, layout)?;
        validate_source_coverage(
            &kernel,
            &actor_sources,
            &recipient_sources,
            &additional_sources,
            &static_sources,
        )?;
        validate_flat_source_shapes(&kernel, &additional_sources, &static_sources)?;
        Ok(Self {
            kernel,
            layout,
            actor_sources,
            recipient_sources,
            additional_sources,
            static_sources,
            scoped_additional: None,
            scoped_static: None,
            id_dtypes: IdDtypes::INTEGERS,
        })
    }

    /// An extractor for dyads.
    pub fn for_dyad(
        kernel: ComputeKernel,
        actor_sources: BTreeMap<String, String>,
        recipient_sources: BTreeMap<String, String>,
        additional_sources: Option<BTreeMap<String, SourceArray>>,
        static_sources: Option<BTreeMap<String, SourceArray>>,
        layout: Option<MemoryLayout>,
    ) -> Result<Self> {
        let layout = resolve_layout(&kernel, layout)?;
        validate_source_coverage(
            &kernel,
            &actor_sources,
            &recipient_sources,
            &additional_sources,
            &static_sources,
        )?;
        validate_flat_source_shapes(&kernel, &additional_sources, &static_sources)?;
        Ok(Self {
            kernel,
            layout,
            actor_sources,
            recipient_sources,
            additional_sources,
            static_sources,
            scoped_additional: None,
            scoped_static: None,
            id_dtypes: IdDtypes::INTEGERS,
        })
    }

    /// An extractor whose arrays differ between elements.
    pub fn with_scoped_sources(
        kernel: ComputeKernel,
        actor_sources: BTreeMap<String, String>,
        recipient_sources: BTreeMap<String, String>,
        scoped_additional: Option<ScopedSources>,
        scoped_static: Option<ScopedStaticSources>,
        layout: Option<MemoryLayout>,
    ) -> Result<Self> {
        let layout = resolve_layout(&kernel, layout)?;

        if let Some(ref sa) = scoped_additional {
            for scope in sa.values() {
                scope.validate()?;
            }
        }
        if let Some(ref ss) = scoped_static {
            for scope in ss.values() {
                scope.validate()?;
            }
        }

        validate_scoped_source_shapes(&kernel, &scoped_additional, SourcePosition::Temporal)?;
        validate_scoped_source_shapes(&kernel, &scoped_static, SourcePosition::Static)?;

        validate_source_coverage(
            &kernel,
            &actor_sources,
            &recipient_sources,
            &scoped_additional,
            &scoped_static,
        )?;

        Ok(Self {
            kernel,
            layout,
            actor_sources,
            recipient_sources,
            additional_sources: None,
            static_sources: None,
            scoped_additional,
            scoped_static,
            id_dtypes: IdDtypes::INTEGERS,
        })
    }

    /// Write the ids in errors by these types. Without them an id of a categorical
    /// type is written as its code.
    pub fn with_id_dtypes(self, group: DiscreteDType, actor: DiscreteDType) -> Self {
        Self {
            id_dtypes: IdDtypes { group, actor },
            ..self
        }
    }

    /// Refuse individuals if the kernel reads a source that only
    /// `recipient_sources` supplies.
    fn validate_individual_container_compatibility(&self) -> Result<()> {
        if self.recipient_sources.is_empty() {
            return Ok(());
        }
        let no_recipient = BTreeMap::new();
        let covered = if self.scoped_additional.is_some() || self.scoped_static.is_some() {
            validate_source_coverage(
                &self.kernel,
                &self.actor_sources,
                &no_recipient,
                &self.scoped_additional,
                &self.scoped_static,
            )
        } else {
            validate_source_coverage(
                &self.kernel,
                &self.actor_sources,
                &no_recipient,
                &self.additional_sources,
                &self.static_sources,
            )
        };
        match covered {
            Ok(()) => Ok(()),
            Err(Error::UnresolvedSource { source, .. }) => {
                Err(Error::ExtractorContainerMismatch { source })
            }
            Err(other) => Err(other),
        }
    }

    #[track_caller]
    fn extract_with_resolved(
        &self,
        trajectory_arrays: Vec<(String, CowArray<'_, f64, IxDyn>)>,
        additional: &Option<BTreeMap<String, SourceArray>>,
        static_: &Option<BTreeMap<String, SourceArray>>,
        indices: &[usize],
        out: &mut ArrayViewMut2<'_, f64>,
    ) {
        let inputs = build_inputs(&trajectory_arrays, additional, static_);
        self.kernel.extract_into(&inputs, indices, self.layout, out);
    }

    #[track_caller]
    fn extract_individual(
        &self,
        trajectory: &TrajectoryView<Quantized>,
        indices: &[usize],
        out: &mut ArrayViewMut2<'_, f64>,
    ) {
        let arrays = collect_trajectory_arrays(trajectory, &self.actor_sources).expect(
            "Extractor::validate_keyed must be called before extract; see Extractor trait docs",
        );
        self.extract_with_resolved(
            arrays,
            &self.additional_sources,
            &self.static_sources,
            indices,
            out,
        );
    }

    #[track_caller]
    fn extract_dyad(
        &self,
        actor_trajectory: &TrajectoryView<Quantized>,
        recipient_trajectory: &TrajectoryView<Quantized>,
        indices: &[usize],
        out: &mut ArrayViewMut2<'_, f64>,
    ) {
        let mut arrays = collect_trajectory_arrays(actor_trajectory, &self.actor_sources).expect(
            "Extractor::validate_keyed must be called before extract; see Extractor trait docs",
        );
        arrays.extend(
            collect_trajectory_arrays(recipient_trajectory, &self.recipient_sources).expect(
                "Extractor::validate_keyed must be called before extract; see Extractor trait docs",
            ),
        );
        self.extract_with_resolved(
            arrays,
            &self.additional_sources,
            &self.static_sources,
            indices,
            out,
        );
    }

    /// Check that the scoped sources have an entry for every element, and that
    /// temporal sources span the timestamps of their element.
    fn validate_element_sources<E: Element>(
        &self,
        keyed: &[crate::element::KeyedElement<'_, E>],
    ) -> Result<()> {
        if self.scoped_additional.is_none()
            && self.scoped_static.is_none()
            && self.additional_sources.is_none()
        {
            return Ok(());
        }
        for (group_id, key, elem) in keyed {
            let actor_id = E::actor_id(key);
            let recipient_id = E::recipient_id(key);
            let resolve = |scoped| {
                resolve_sources_validated(
                    scoped,
                    *group_id,
                    actor_id,
                    recipient_id,
                    &self.id_dtypes,
                )
            };
            let resolved_additional;
            let additional = match &self.scoped_additional {
                Some(scoped) => {
                    resolved_additional = resolve(scoped)?;
                    Some(&resolved_additional)
                }
                None => self.additional_sources.as_ref(),
            };
            if let Some(scoped) = &self.scoped_static {
                resolve(scoped)?;
            }
            check_temporal_span(elem.trajectory().len(), additional)?;
        }
        Ok(())
    }

    /// Resolve scoped sources for an element's identity, then extract.
    ///
    /// `recipient_trajectory` is `None` for an individual.
    #[track_caller]
    pub(crate) fn resolve_and_extract<E: Element>(
        &self,
        element: &E,
        recipient_trajectory: Option<&TrajectoryView<Quantized>>,
        key: &E::Key,
        group_id: Option<&Id>,
        indices: &[usize],
        out: &mut ArrayViewMut2<'_, f64>,
    ) {
        let actor_id = E::actor_id(key);
        let recipient_id = E::recipient_id(key);

        let resolve = |scoped| {
            resolve_sources_validated(scoped, group_id, actor_id, recipient_id, &self.id_dtypes)
                .expect("identity coverage validated by Extractor::validate_keyed")
        };

        let resolved_additional = match &self.scoped_additional {
            Some(scoped) => Some(resolve(scoped)),
            None => self.additional_sources.clone(),
        };

        let resolved_static = match &self.scoped_static {
            Some(scoped) => Some(resolve(scoped)),
            None => self.static_sources.clone(),
        };

        let mut arrays = collect_trajectory_arrays(element.trajectory(), &self.actor_sources)
            .expect(
                "Extractor::validate_keyed must be called before extract; see Extractor trait docs",
            );
        if let Some(recip_traj) = recipient_trajectory {
            arrays.extend(
                collect_trajectory_arrays(recip_traj, &self.recipient_sources)
                    .expect("Extractor::validate_keyed must be called before extract; see Extractor trait docs"),
            );
        }
        self.extract_with_resolved(arrays, &resolved_additional, &resolved_static, indices, out);
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// The memory layout of the output: C for a raw kernel, which has no other, and
/// Fortran by default for a windowed one.
fn resolve_layout(kernel: &ComputeKernel, layout: Option<MemoryLayout>) -> Result<MemoryLayout> {
    match (kernel, layout) {
        (ComputeKernel::Raw(_), Some(MemoryLayout::Fortran)) => Err(Error::IncompatibleLayout),
        (ComputeKernel::Raw(_), _) => Ok(MemoryLayout::C),
        (ComputeKernel::Windowed(_), Some(l)) => Ok(l),
        (ComputeKernel::Windowed(_), None) => Ok(MemoryLayout::Fortran),
    }
}

/// Check that every source the kernel reads is supplied, and no source twice. Of
/// the arrays only the source names are read.
pub(crate) fn validate_source_coverage<T>(
    kernel: &ComputeKernel,
    actor_sources: &BTreeMap<String, String>,
    recipient_sources: &BTreeMap<String, String>,
    additional_sources: &Option<BTreeMap<String, T>>,
    static_sources: &Option<BTreeMap<String, T>>,
) -> Result<()> {
    let additional = || additional_sources.iter().flat_map(BTreeMap::keys);
    let statics = || static_sources.iter().flat_map(BTreeMap::keys);
    let columns = || actor_sources.values().chain(recipient_sources.values());

    let supplied: BTreeSet<&String> = columns().chain(additional()).collect();
    let required = kernel.required_sources();
    let missing = || required.iter().filter(|source| !supplied.contains(source));
    let unresolved = |source: &String, advice: String| Error::UnresolvedSource {
        source: source.clone(),
        advice,
    };

    // Two mappings in the wrong direction can also supply a source twice, which would
    // hide the direction.
    let maps = [
        ("actor_sources", actor_sources),
        ("recipient_sources", recipient_sources),
    ];
    for source in missing() {
        if let Some(advice) = reversed_mapping(kernel, source, maps) {
            return Err(unresolved(source, advice));
        }
    }

    let mut seen = BTreeSet::new();
    for source in columns().chain(additional()).chain(statics()) {
        if !seen.insert(source) {
            return Err(Error::DuplicateSource {
                source: source.clone(),
            });
        }
    }

    if let Some(source) = missing().next() {
        let advice = "Map a column to it in actor_sources or recipient_sources, or pass an array \
                      in additional_sources";
        return Err(unresolved(source, advice.to_string()));
    }
    let supplied: BTreeSet<&String> = statics().collect();
    let mut required = kernel.required_static_sources().iter();
    if let Some(source) = required.find(|source| !supplied.contains(source)) {
        return Err(unresolved(
            source,
            "Pass an array in static_sources".to_string(),
        ));
    }
    Ok(())
}

/// The advice for a mapping that has the missing `source` in place of a column.
fn reversed_mapping(
    kernel: &ComputeKernel,
    source: &str,
    maps: [(&str, &BTreeMap<String, String>); 2],
) -> Option<String> {
    let (argument, column) = maps
        .into_iter()
        .find_map(|(argument, map)| Some((argument, map.get(source)?)))?;
    (!kernel.required_sources().contains(column)).then(|| {
        format!(
            "{argument} maps columns to sources: {{'{column}': '{source}'}}, \
             not {{'{source}': '{column}'}}"
        )
    })
}

fn validate_flat_source_shapes(
    kernel: &ComputeKernel,
    additional_sources: &Option<BTreeMap<String, SourceArray>>,
    static_sources: &Option<BTreeMap<String, SourceArray>>,
) -> Result<()> {
    for (name, array) in additional_sources.iter().flatten() {
        check_source_shape(kernel, name, array.shape(), SourcePosition::Temporal)?;
    }
    for (name, array) in static_sources.iter().flatten() {
        check_source_shape(kernel, name, array.shape(), SourcePosition::Static)?;
    }
    Ok(())
}

fn validate_scoped_source_shapes(
    kernel: &ComputeKernel,
    scoped: &Option<BTreeMap<String, SourceScope<SourceArray>>>,
    position: SourcePosition,
) -> Result<()> {
    for (name, scope) in scoped.iter().flatten() {
        for array in scope.values() {
            check_source_shape(kernel, name, array.shape(), position)?;
        }
    }
    Ok(())
}

/// Refuse a temporal source that does not span the element's timestamps.
fn check_temporal_span(
    trajectory_len: usize,
    additional: Option<&BTreeMap<String, SourceArray>>,
) -> Result<()> {
    for (name, array) in additional.into_iter().flatten() {
        let got = array.shape()[0];
        if got != trajectory_len {
            return Err(Error::SourceTemporalMismatch {
                source: name.clone(),
                expected: trajectory_len,
                got,
            });
        }
    }
    Ok(())
}

/// Check that every mapped column exists, holds floats and has a shape that the
/// kernel reads. In Python a missing column is a `KeyError`, another element type
/// a `TypeError` and a wrong shape a `ValueError`.
fn validate_trajectory_columns(
    kernel: &ComputeKernel,
    trajectory: &TrajectoryView<Quantized>,
    sources_map: &BTreeMap<String, String>,
) -> Result<()> {
    for (column_name, source_name) in sources_map {
        let key = TypedKey::<F64>::new(column_name.as_str());
        let slice = trajectory.column(&key)?;
        let dims = slice.shape();
        let requirement = kernel.source_requirement(source_name, SourcePosition::Temporal);
        let rejection =
            source_shape_rejection(dims.as_slice(), SourcePosition::Temporal, requirement);
        if let Some(mut expected) = rejection {
            let one_value = |source: SourceRequirement| (source.dimensionality, source.cardinality);
            if dims.len() == 1 && requirement.map(one_value) == Some((1, 1)) {
                expected += ". Declare the column with the shape (1,)";
            }
            return Err(Error::InvalidColumnShape {
                column: columnar_store::ColumnKey::new(column_name.as_str()),
                expected,
                got: fmt_shape(dims.as_slice()),
            });
        }
    }
    Ok(())
}

/// The mapped columns as arrays by kernel source name. [`build_inputs`] borrows
/// them.
fn collect_trajectory_arrays<'a>(
    trajectory: &'a TrajectoryView<Quantized>,
    source_map: &BTreeMap<String, String>,
) -> Result<Vec<(String, CowArray<'a, f64, IxDyn>)>> {
    source_map
        .iter()
        .map(|(column_name, source_name)| {
            let key = TypedKey::<F64>::new(column_name.as_str());
            let col = trajectory.column(&key)?;
            Ok((source_name.clone(), col.to_array()))
        })
        .collect()
}

/// Add one source array by the method for its shape.
#[track_caller]
fn add_source<'a>(
    inputs: InputData<'a>,
    name: &str,
    array: ArrayViewD<'a, f64>,
    position: SourcePosition,
) -> InputData<'a> {
    const RANK: &str = "rank matches the shape just named";
    let shape = position
        .door(array.shape())
        .expect("source shape validated before extraction");
    match shape {
        SourceShape::Temporal => inputs.add(name, array.into_dimensionality().expect(RANK)),
        SourceShape::TemporalScalar => {
            inputs.add_scalar(name, array.into_dimensionality().expect(RANK))
        }
        SourceShape::Static => inputs.add_static(name, array.into_dimensionality().expect(RANK)),
        SourceShape::StaticScalar => {
            inputs.add_static_scalar(name, array.into_dimensionality().expect(RANK))
        }
    }
    .expect("source names, shapes and spans validated by Extractor::validate_keyed")
}

#[track_caller]
fn build_inputs<'a>(
    trajectory_arrays: &'a [(String, CowArray<'a, f64, IxDyn>)],
    additional_sources: &'a Option<BTreeMap<String, SourceArray>>,
    static_sources: &'a Option<BTreeMap<String, SourceArray>>,
) -> InputData<'a> {
    let mut inputs = InputData::new();
    for (name, array) in trajectory_arrays {
        inputs = add_source(inputs, name, array.view(), SourcePosition::Temporal);
    }
    for (name, array) in additional_sources.iter().flatten() {
        inputs = add_source(inputs, name, array.view(), SourcePosition::Temporal);
    }
    for (name, array) in static_sources.iter().flatten() {
        inputs = add_source(inputs, name, array.view(), SourcePosition::Static);
    }
    inputs
}

// ---------------------------------------------------------------------------
// Extractor impls
// ---------------------------------------------------------------------------

impl<A: AnnotationState, P: PredictionState> Extractor<Individual<A, P>> for KernelExtractor {
    fn num_features(&self) -> usize {
        self.kernel.num_columns()
    }

    fn fortran_output(&self) -> bool {
        matches!(self.layout, MemoryLayout::Fortran)
    }

    fn validate_keyed(
        &self,
        keyed: &[crate::element::KeyedElement<'_, Individual<A, P>>],
    ) -> Result<()> {
        self.validate_individual_container_compatibility()?;
        self.validate_element_sources(keyed)?;
        for (_group_id, _key, elem) in keyed {
            validate_trajectory_columns(&self.kernel, elem.trajectory(), &self.actor_sources)?;
        }
        Ok(())
    }

    fn validate_element(&self, element: &Individual<A, P>) -> Result<()> {
        let trajectory = element.trajectory();
        check_temporal_span(trajectory.len(), self.additional_sources.as_ref())?;
        validate_trajectory_columns(&self.kernel, trajectory, &self.actor_sources)
    }

    fn extract(
        &self,
        element: &Individual<A, P>,
        indices: &[usize],
        out: &mut ArrayViewMut2<'_, f64>,
    ) {
        self.extract_individual(element.trajectory(), indices, out);
    }

    fn extract_keyed(
        &self,
        element: &Individual<A, P>,
        key: &Id,
        group_id: Option<&Id>,
        indices: &[usize],
        out: &mut ArrayViewMut2<'_, f64>,
    ) {
        self.resolve_and_extract::<Individual<A, P>>(element, None, key, group_id, indices, out);
    }
}

impl<A: AnnotationState, P: PredictionState> Extractor<Dyad<A, P>> for KernelExtractor {
    fn num_features(&self) -> usize {
        self.kernel.num_columns()
    }

    fn fortran_output(&self) -> bool {
        matches!(self.layout, MemoryLayout::Fortran)
    }

    fn validate_keyed(&self, keyed: &[crate::element::KeyedElement<'_, Dyad<A, P>>]) -> Result<()> {
        use std::collections::HashSet;
        self.validate_element_sources(keyed)?;

        // N actors make N*(N-1) dyads. Check each trajectory once.
        let mut seen_actor: HashSet<(Option<Id>, Id)> = HashSet::new();
        let mut seen_recipient: HashSet<(Option<Id>, Id)> = HashSet::new();

        for (group_id, key, elem) in keyed {
            let actor_id = <Dyad<A, P> as Element>::actor_id(key).clone();
            let recipient_id = <Dyad<A, P> as Element>::recipient_id(key).cloned();
            let gid = group_id.cloned();

            if seen_actor.insert((gid.clone(), actor_id)) {
                validate_trajectory_columns(&self.kernel, elem.trajectory(), &self.actor_sources)?;
            }
            if let Some(rid) = recipient_id
                && seen_recipient.insert((gid, rid))
            {
                validate_trajectory_columns(
                    &self.kernel,
                    elem.trajectory_other(),
                    &self.recipient_sources,
                )?;
            }
        }
        Ok(())
    }

    fn validate_element(&self, element: &Dyad<A, P>) -> Result<()> {
        let actor = element.trajectory();
        check_temporal_span(actor.len(), self.additional_sources.as_ref())?;
        validate_trajectory_columns(&self.kernel, actor, &self.actor_sources)?;
        validate_trajectory_columns(
            &self.kernel,
            element.trajectory_other(),
            &self.recipient_sources,
        )
    }

    fn extract(&self, element: &Dyad<A, P>, indices: &[usize], out: &mut ArrayViewMut2<'_, f64>) {
        self.extract_dyad(
            element.trajectory(),
            element.trajectory_other(),
            indices,
            out,
        );
    }

    fn extract_keyed(
        &self,
        element: &Dyad<A, P>,
        key: &(Id, Id),
        group_id: Option<&Id>,
        indices: &[usize],
        out: &mut ArrayViewMut2<'_, f64>,
    ) {
        self.resolve_and_extract::<Dyad<A, P>>(
            element,
            Some(element.trajectory_other()),
            key,
            group_id,
            indices,
            out,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A `(T, N, 2)` source array where `arr[t, k]` is `(k, base + t)`.
    fn make_known_array3(t_len: usize, n_kp: usize, base: f64) -> SourceArray {
        let mut arr = ndarray::Array3::<f64>::zeros((t_len, n_kp, 2));
        for t in 0..t_len {
            for k in 0..n_kp {
                arr[[t, k, 0]] = k as f64;
                arr[[t, k, 1]] = base + t as f64;
            }
        }
        Arc::new(arr.into_dyn())
    }

    #[test]
    fn resolve_and_extract_dyad_per_dyad() {
        use crate::element::{Dyad, make_keypoint_trajectory};

        let n_kp: usize = 2;
        let actor_pose =
            postural_features::prelude::ExprBuilder::<postural_features::prelude::Point>::new(
                "actor_pose",
                n_kp,
            );
        let recip_pose =
            postural_features::prelude::ExprBuilder::<postural_features::prelude::Point>::new(
                "recip_pose",
                n_kp,
            );
        let extra =
            postural_features::prelude::ExprBuilder::<postural_features::prelude::Point>::new(
                "extra", n_kp,
            );
        let kernel = Arc::new(
            postural_features::concatenate!(
                &actor_pose.flatten(),
                &recip_pose.flatten(),
                &extra.flatten()
            )
            .compile()
            .unwrap(),
        );

        let mut per_dyad = BTreeMap::new();
        per_dyad.insert((Id::I64(1), Id::I64(2)), make_known_array3(10, n_kp, 500.0));
        let mut scoped: ScopedSources = BTreeMap::new();
        scoped.insert("extra".to_string(), SourceScope::PerDyad(per_dyad));

        let mut actor_sources = BTreeMap::new();
        actor_sources.insert("keypoints".to_string(), "actor_pose".to_string());
        let mut recipient_sources = BTreeMap::new();
        recipient_sources.insert("keypoints".to_string(), "recip_pose".to_string());

        let extractor = KernelExtractor::with_scoped_sources(
            ComputeKernel::Raw(Arc::clone(&kernel)),
            actor_sources,
            recipient_sources,
            Some(scoped),
            None,
            None,
        )
        .unwrap();

        let traj_a = make_keypoint_trajectory(0, 9, n_kp);
        let traj_b = make_keypoint_trajectory(0, 9, n_kp);
        let dyad = Dyad::new(traj_a, traj_b);
        let nf = Extractor::<Dyad>::num_features(&extractor);
        let indices = vec![0usize, 5];
        let key = (Id::I64(1), Id::I64(2));

        let mut out = ndarray::Array2::zeros((indices.len(), nf));
        extractor.resolve_and_extract::<Dyad>(
            &dyad,
            Some(dyad.trajectory_other()),
            &key,
            None,
            &indices,
            &mut out.view_mut(),
        );

        let extra_offset = n_kp * 2 * 2; // behind the actor and the recipient
        for (row, &idx) in indices.iter().enumerate() {
            let t = idx as f64;
            for k in 0..n_kp {
                assert!(
                    (out[[row, extra_offset + k * 2 + 1]] - (500.0 + t)).abs() < 1e-10,
                    "dyad extra y: row={row}, k={k}"
                );
            }
        }
    }

    #[test]
    fn source_scope_validate_rejects_nested_per_group() {
        let mut inner_group = BTreeMap::new();
        inner_group.insert(Id::I64(200), SourceScope::Global(1));
        let mut outer_group = BTreeMap::new();
        outer_group.insert(Id::I64(100), SourceScope::PerGroup(inner_group));
        let scope: SourceScope<i32> = SourceScope::PerGroup(outer_group);

        let result = scope.validate();
        assert!(result.is_err());
        assert!(matches!(result.unwrap_err(), Error::NestedPerGroup));
    }

    #[test]
    fn resolve_and_extract_per_actor() {
        use crate::element::{Individual, make_keypoint_trajectory};

        let n_kp: usize = 3;
        let pose =
            postural_features::prelude::ExprBuilder::<postural_features::prelude::Point>::new(
                "pose", n_kp,
            );
        let extra =
            postural_features::prelude::ExprBuilder::<postural_features::prelude::Point>::new(
                "extra", n_kp,
            );
        let kernel = Arc::new(
            postural_features::concatenate!(&pose.flatten(), &extra.flatten())
                .compile()
                .unwrap(),
        );

        let mut per_actor = BTreeMap::new();
        per_actor.insert(Id::I64(1), make_known_array3(10, n_kp, 100.0));
        per_actor.insert(Id::I64(2), make_known_array3(10, n_kp, 200.0));
        let mut scoped: ScopedSources = BTreeMap::new();
        scoped.insert("extra".to_string(), SourceScope::PerActor(per_actor));

        let mut actor_sources = BTreeMap::new();
        actor_sources.insert("keypoints".to_string(), "pose".to_string());

        let extractor = KernelExtractor::with_scoped_sources(
            ComputeKernel::Raw(Arc::clone(&kernel)),
            actor_sources,
            BTreeMap::new(),
            Some(scoped),
            None,
            None,
        )
        .unwrap();

        let traj = make_keypoint_trajectory(0, 9, n_kp);
        let ind = Individual::new(traj);
        let nf = Extractor::<Individual>::num_features(&extractor);
        let half = 2 * n_kp;
        let indices = vec![0usize, 5];

        let key1 = Id::I64(1);
        let mut out1 = ndarray::Array2::zeros((indices.len(), nf));
        extractor.resolve_and_extract::<Individual>(
            &ind,
            None,
            &key1,
            None,
            &indices,
            &mut out1.view_mut(),
        );
        for (row, &idx) in indices.iter().enumerate() {
            let t = idx as f64;
            for k in 0..n_kp {
                assert!(
                    (out1[[row, half + k * 2 + 1]] - (100.0 + t)).abs() < 1e-10,
                    "actor1 extra y: row={row}, k={k}"
                );
            }
        }

        let key2 = Id::I64(2);
        let mut out2 = ndarray::Array2::zeros((indices.len(), nf));
        extractor.resolve_and_extract::<Individual>(
            &ind,
            None,
            &key2,
            None,
            &indices,
            &mut out2.view_mut(),
        );
        for (row, &idx) in indices.iter().enumerate() {
            let t = idx as f64;
            for k in 0..n_kp {
                assert!(
                    (out2[[row, half + k * 2 + 1]] - (200.0 + t)).abs() < 1e-10,
                    "actor2 extra y: row={row}, k={k}"
                );
            }
        }
    }

    #[test]
    fn source_scope_validate_accepts_per_group_per_actor() {
        let mut inner = BTreeMap::new();
        inner.insert(Id::I64(1), 10);
        let mut map = BTreeMap::new();
        map.insert(Id::I64(100), SourceScope::PerActor(inner));
        let scope: SourceScope<i32> = SourceScope::PerGroup(map);

        assert!(scope.validate().is_ok());
    }

    #[test]
    fn validate_keyed_individual_rejects_dyad_kernel() {
        use crate::element::{Individual, make_keypoint_trajectory};
        let n_kp = 2usize;
        let actor =
            postural_features::prelude::ExprBuilder::<postural_features::prelude::Point>::new(
                "actor", n_kp,
            );
        let recip =
            postural_features::prelude::ExprBuilder::<postural_features::prelude::Point>::new(
                "recipient",
                n_kp,
            );
        let kernel = Arc::new(
            postural_features::concatenate!(&actor.flatten(), &recip.flatten())
                .compile()
                .unwrap(),
        );
        let mut actor_sources = BTreeMap::new();
        actor_sources.insert("keypoints".to_string(), "actor".to_string());
        let mut recipient_sources = BTreeMap::new();
        recipient_sources.insert("keypoints".to_string(), "recipient".to_string());
        let extractor = KernelExtractor::for_dyad(
            ComputeKernel::Raw(Arc::clone(&kernel)),
            actor_sources,
            recipient_sources,
            None,
            None,
            None,
        )
        .unwrap();

        let traj = make_keypoint_trajectory(0, 9, n_kp);
        let ind = Individual::new(traj);
        let key = Id::I64(1);
        let keyed = vec![(None, &key, &ind)];
        let result = Extractor::<Individual>::validate_keyed(&extractor, &keyed);
        assert!(matches!(
            result,
            Err(Error::ExtractorContainerMismatch { ref source }) if source == "recipient"
        ));
    }

    #[test]
    fn validate_keyed_individual_accepts_unused_recipient_mapping() {
        use crate::element::{Individual, make_keypoint_trajectory};
        let n_kp = 2usize;
        let pose =
            postural_features::prelude::ExprBuilder::<postural_features::prelude::Point>::new(
                "pose", n_kp,
            );
        let kernel = Arc::new(
            postural_features::concatenate!(&pose.flatten())
                .compile()
                .unwrap(),
        );
        let mut actor_sources = BTreeMap::new();
        actor_sources.insert("keypoints".to_string(), "pose".to_string());
        let mut recipient_sources = BTreeMap::new();
        recipient_sources.insert("keypoints".to_string(), "unused_recip".to_string());
        let extractor = KernelExtractor::for_dyad(
            ComputeKernel::Raw(Arc::clone(&kernel)),
            actor_sources,
            recipient_sources,
            None,
            None,
            None,
        )
        .unwrap();
        let traj = make_keypoint_trajectory(0, 9, n_kp);
        let ind = Individual::new(traj);
        let key = Id::I64(1);
        let keyed = vec![(None, &key, &ind)];
        assert!(Extractor::<Individual>::validate_keyed(&extractor, &keyed).is_ok());
    }
}
