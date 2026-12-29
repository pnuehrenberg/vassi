//! The time span each feature of a shifted expression covers.
//!
//! `divide_dt` divides every feature by its own span, and the name of the
//! feature shows it. The span follows from the timestamps the feature reads,
//! so one walk carries those per feature and re-orders them the way each node
//! re-orders the features themselves.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::node::LogicalNode;
use crate::primitives::{BroadcastMode, OpType, broadcast_expand};

/// The time one feature covers, in timestamps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Span {
    /// No open shift reaches the feature.
    Unshifted,
    /// The signed step between two samples, `to - from`. A sample that is not
    /// part of a difference steps to the unshifted timestamp.
    Step(i32),
    /// The common size of the different steps behind a reduction, which have
    /// no direction together.
    Reduced(i32),
    /// The steps behind a reduction differ in size.
    Mixed,
}

/// The timestamps one feature reads, relative to the row it is computed for.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum Reads {
    /// None: a constant, a static source or a time delta.
    Nothing,
    /// One timestamp without an open shift: the row, or the one a finalized
    /// sample was shifted to.
    Unshifted(i32),
    /// One timestamp `at`, shifted there from `origin`.
    Sample { at: i32, origin: i32 },
    /// Several operands, across all the timestamps they read.
    Step { from: i32, to: i32 },
    /// The different reads of the features behind a reduction, in order.
    Several(Vec<Reads>),
}

impl Reads {
    fn shifted_by(&self, offset: i32) -> Self {
        match self {
            Self::Nothing => Self::Sample {
                at: offset,
                origin: 0,
            },
            Self::Unshifted(at) => Self::Sample {
                at: at.saturating_add(offset),
                origin: *at,
            },
            Self::Sample { at, origin } => Self::Sample {
                at: at.saturating_add(offset),
                origin: *origin,
            },
            Self::Step { from, to } => Self::Step {
                from: from.saturating_add(offset),
                to: to.saturating_add(offset),
            },
            Self::Several(reads) => Self::reduced(reads.iter().map(|read| read.shifted_by(offset))),
        }
    }

    /// A finalized sample keeps its timestamp. Anything across several
    /// timestamps becomes a value of the row.
    fn finalized(&self) -> Self {
        match self.ends() {
            Some((from, to)) if from == to => Self::Unshifted(from),
            _ => Self::Unshifted(0),
        }
    }

    /// The reads of a binary operation that runs from this feature to another.
    ///
    /// The step runs towards the end of the other feature. `a - b` runs from
    /// `b` to `a`, and `(a - b) - (b - a)` runs to `a` as well. An end between
    /// the outermost timestamps is compared with the start of this feature.
    fn joined_to(&self, other: &Self) -> Self {
        if let (Self::Nothing, reads) | (reads, Self::Nothing) = (self, other) {
            return reads.clone();
        }
        let (Some((from, from_end)), Some((to_start, to))) = (self.ends(), other.ends()) else {
            return Self::reduced(
                self.members()
                    .iter()
                    .flat_map(|from| other.members().iter().map(move |to| from.joined_to(to))),
            );
        };
        let first = from.min(from_end).min(to_start).min(to);
        let last = from.max(from_end).max(to_start).max(to);
        let (from, to) = if to == first || to < from {
            (last, first)
        } else {
            (first, last)
        };
        let step = Self::Step { from, to };
        match (self, other) {
            (Self::Unshifted(_), Self::Unshifted(_)) => step.finalized(),
            _ => step,
        }
    }

    /// The reads of a reduction, without repeats. An unshifted input covers no
    /// time and stays all the same: a shift or an operand after the reduction
    /// counts it.
    fn reduced(inputs: impl IntoIterator<Item = Self>) -> Self {
        let mut seen = HashSet::new();
        let mut reads: Vec<Self> = inputs
            .into_iter()
            .flat_map(|input| input.members().to_vec())
            .filter(|read| *read != Self::Nothing && seen.insert(read.clone()))
            .collect();
        match reads.len() {
            0 => Self::Nothing,
            1 => reads.remove(0),
            _ => Self::Several(reads),
        }
    }

    fn members(&self) -> &[Self] {
        match self {
            Self::Several(reads) => reads,
            _ => std::slice::from_ref(self),
        }
    }

    fn ends(&self) -> Option<(i32, i32)> {
        match self {
            Self::Unshifted(at) | Self::Sample { at, .. } => Some((*at, *at)),
            Self::Step { from, to } => Some((*from, *to)),
            Self::Nothing | Self::Several(_) => None,
        }
    }

    fn step(&self) -> Option<i32> {
        match self {
            Self::Sample { at, origin } => Some(origin.saturating_sub(*at)),
            Self::Step { from, to } => Some(to.saturating_sub(*from)),
            Self::Nothing | Self::Unshifted(_) | Self::Several(_) => None,
        }
    }

    /// An input of a reduction without an open shift, such as a bound, covers
    /// no time and has no say in the size.
    fn span(&self) -> Span {
        let steps: Vec<i32> = self.members().iter().filter_map(Self::step).collect();
        match steps.as_slice() {
            [] => Span::Unshifted,
            [step] => match self.members() {
                // A sample beside an unshifted one runs from the first of the
                // two to the second. A difference keeps its own direction.
                [
                    Self::Unshifted(from) | Self::Sample { at: from, .. },
                    Self::Unshifted(to) | Self::Sample { at: to, .. },
                ] if to.saturating_sub(*from).signum() == -step.signum() => {
                    Span::Step(step.saturating_neg())
                }
                _ => Span::Step(*step),
            },
            [step, others @ ..] => {
                let size = step.saturating_abs();
                if others.iter().all(|other| other.saturating_abs() == size) {
                    Span::Reduced(size)
                } else {
                    Span::Mixed
                }
            }
        }
    }
}

/// The time span of every feature of `node`.
///
/// `cache_bodies` holds the definition behind each cache name a `CacheLoad`
/// may refer to.
pub(crate) fn feature_spans(
    node: &LogicalNode,
    cache_bodies: &HashMap<String, Arc<LogicalNode>>,
) -> Vec<Span> {
    feature_reads(node, cache_bodies, &[])
        .iter()
        .map(Reads::span)
        .collect()
}

/// `open_caches` names the caches whose bodies contain `node`. A cache that
/// refers to itself is refused by the compiler, but has names before that.
fn feature_reads(
    node: &LogicalNode,
    cache_bodies: &HashMap<String, Arc<LogicalNode>>,
    open_caches: &[&str],
) -> Vec<Reads> {
    let reads = |child: &LogicalNode| feature_reads(child, cache_bodies, open_caches);
    // A subtraction is the step from its right operand to its left one.
    let joined = |left: &LogicalNode, right: &LogicalNode, mode: BroadcastMode| {
        broadcast_expand(
            &reads(left),
            &reads(right),
            mode,
            node.cardinality(),
            |l, r| match node {
                LogicalNode::BinaryOp {
                    op: OpType::Sub, ..
                } => r.joined_to(l),
                _ => l.joined_to(r),
            },
        )
    };

    match node {
        LogicalNode::InputSource { .. } => vec![Reads::Unshifted(0); node.cardinality()],
        LogicalNode::FinalizeShift { parent, .. } => {
            reads(parent).iter().map(Reads::finalized).collect()
        }
        LogicalNode::StaticInputSource { .. }
        | LogicalNode::Constant(_)
        | LogicalNode::TimeDelta { .. } => vec![Reads::Nothing; node.cardinality()],
        LogicalNode::CacheLoad { name, .. } => match cache_bodies.get(name) {
            Some(body) if !open_caches.contains(&name.as_str()) => {
                let open_caches = [open_caches, &[name.as_str()]].concat();
                feature_reads(body, cache_bodies, &open_caches)
            }
            _ => vec![Reads::Unshifted(0); node.cardinality()],
        },

        LogicalNode::Shift {
            parent,
            shifts,
            mode,
            cardinality,
        } => broadcast_expand(
            &reads(parent),
            shifts,
            *mode,
            *cardinality,
            |read, shift| read.shifted_by(*shift),
        ),
        LogicalNode::Select { parent, indices } => {
            let parent = reads(parent);
            indices.iter().map(|&index| parent[index].clone()).collect()
        }
        LogicalNode::Flatten { parent, .. } => reads(parent)
            .into_iter()
            .flat_map(|read| [read.clone(), read])
            .collect(),
        LogicalNode::Concatenate { left, right, .. } => {
            let mut features = reads(left);
            features.extend(reads(right));
            features
        }

        LogicalNode::Reduce { parent, .. } => vec![Reads::reduced(reads(parent))],
        LogicalNode::BinaryReduce {
            left,
            right,
            mode,
            cardinality,
            ..
        } => broadcast_expand(&reads(left), &reads(right), *mode, *cardinality, |l, r| {
            Reads::reduced([l.clone(), r.clone()])
        }),

        LogicalNode::Magnitude(parent)
        | LogicalNode::WrapAngle(parent)
        | LogicalNode::Absolute { parent, .. }
        | LogicalNode::FillNonFinite { parent, .. }
        | LogicalNode::Cache { parent, .. }
        | LogicalNode::Named { parent, .. } => reads(parent),

        LogicalNode::Displacement { from, to, mode, .. }
        | LogicalNode::Angle { from, to, mode, .. } => joined(from, to, *mode),
        LogicalNode::Project {
            target, onto, mode, ..
        }
        | LogicalNode::ProjectScalar {
            target, onto, mode, ..
        }
        | LogicalNode::ProjectComponents {
            target, onto, mode, ..
        }
        | LogicalNode::Reject {
            target, onto, mode, ..
        } => joined(target, onto, *mode),
        LogicalNode::Alignment {
            left, right, mode, ..
        }
        | LogicalNode::BinaryOp {
            left, right, mode, ..
        } => joined(left, right, *mode),
    }
}
