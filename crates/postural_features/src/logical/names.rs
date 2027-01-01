//! Derives the names of the features of a graph, one per output feature and in
//! their order.
//!
//! - `derive_names()` stops at the outermost defined name
//! - `derive_names_at_depth()` expands a number of defined names
//! - `derive_expanded_names()` expands all of them
//!
//! `derive_arguments()` gives the inputs behind a feature, which a defined name
//! shows in parentheses: `distance(<pose.0, pose.1>)`.

use std::borrow::Cow;
use std::collections::{BTreeSet, HashMap};
use std::fmt;
use std::sync::Arc;

use super::depth::{checked_depth, with_stack_of};
use super::node::{LogicalNode, ReduceOp};
use super::time_span::{Span, feature_spans};
use crate::layout::Layout;
use crate::primitives::{BroadcastMode, OpType, broadcast_expand};

// =========================================================================
// Arguments
// =========================================================================

/// A time operation on a point. An argument has them in the order they were applied.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TimeToken {
    Shift(i32),
    /// A difference between two shifts of the point, divided by the time between
    /// them. The value is `shift(to) - shift(from)`.
    Divided(i32),
}

impl TimeToken {
    /// The suffix in the name, such as `.t(-1)` or `.dt(2)`.
    fn format(&self) -> String {
        match self {
            TimeToken::Shift(k) => format!(".t({k:+})"),
            TimeToken::Divided(k) => format!(".dt({k})"),
        }
    }
}

/// An input of a feature.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Arg {
    /// A point or value of a source, with its time operations.
    Point {
        source: String,
        index: String,
        tokens: Vec<TimeToken>,
    },
    /// A displacement between two different points. Arithmetic splits it into its
    /// points, and geometric operations keep it.
    Vector { from: Box<Arg>, to: Box<Arg> },
    /// The name of a feature behind a reduction.
    Named(String),
}

impl Arg {
    pub fn format(&self) -> String {
        match self {
            Arg::Point {
                source,
                index,
                tokens,
            } => {
                let mut out = format!("{source}.{index}");
                for token in tokens {
                    out.push_str(&token.format());
                }
                out
            }
            Arg::Vector { from, to } => format!("<{}, {}>", from.format(), to.format()),
            Arg::Named(s) => s.clone(),
        }
    }

    /// The points of a vector, or the argument itself.
    fn flatten_to_points(self) -> Vec<Arg> {
        match self {
            Arg::Vector { from, to } => {
                let mut result = from.flatten_to_points();
                result.extend(to.flatten_to_points());
                result
            }
            other => vec![other],
        }
    }
}

/// The arguments of a feature, with the suffix that `flatten` adds.
#[derive(Clone, Debug)]
pub struct FeatureArgs {
    pub args: Vec<Arg>,
    pub suffix: Option<&'static str>,
}

/// How tightly the outermost operation of a name binds, from loose to tight.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Precedence {
    Sum,
    Product,
    /// A source, a constant, a function call or any other name without an operator.
    Atom,
}

/// The name of a feature, as an operand of further operations.
#[derive(Clone, Debug)]
struct Term {
    text: String,
    precedence: Precedence,
}

impl Term {
    fn atom(text: String) -> Self {
        Term {
            text,
            precedence: Precedence::Atom,
        }
    }

    /// The name, in parentheses if it binds less tightly than `required`.
    fn operand(&self, required: Precedence) -> Cow<'_, str> {
        if self.precedence < required {
            Cow::Owned(format!("({})", self.text))
        } else {
            Cow::Borrowed(&self.text)
        }
    }

    /// The name with a suffix such as `.t(-1)` or `.dx`, which applies to all of it.
    fn with_suffix(&self, suffix: &str) -> Self {
        Term::atom(format!("{}{suffix}", self.operand(Precedence::Atom)))
    }
}

impl fmt::Display for Term {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.text)
    }
}

/// The caches of the graph and the limits on the length of a name.
pub struct DerivationContext {
    pub cache_args_map: HashMap<String, Vec<FeatureArgs>>,
    cache_name_map: HashMap<String, Vec<Term>>,
    /// The definition behind each cache name.
    pub cache_bodies: HashMap<String, Arc<LogicalNode>>,
    pub max_args: usize,
    pub max_reduce_args: usize,
}

// =========================================================================
// Public entry points
// =========================================================================

/// The names, down to the outermost defined name.
pub fn derive_names(
    node: &LogicalNode,
    max_args: usize,
    max_reduce_args: usize,
) -> Result<Vec<String>, String> {
    derive_with_budget(node, Some(0), max_args, max_reduce_args)
}

/// The names with every defined name expanded.
pub fn derive_expanded_names(
    node: &LogicalNode,
    max_args: usize,
    max_reduce_args: usize,
) -> Result<Vec<String>, String> {
    derive_with_budget(node, None, max_args, max_reduce_args)
}

/// The names with `depth` levels of defined names expanded. 0 is the same as
/// `derive_names()`.
pub fn derive_names_at_depth(
    node: &LogicalNode,
    depth: usize,
    max_args: usize,
    max_reduce_args: usize,
) -> Result<Vec<String>, String> {
    derive_with_budget(node, Some(depth), max_args, max_reduce_args)
}

fn derive_with_budget(
    node: &LogicalNode,
    budget: Option<usize>,
    max_args: usize,
    max_reduce_args: usize,
) -> Result<Vec<String>, String> {
    with_stack_of(checked_depth(node)?, || {
        let ctx = build_context(node, budget, max_args, max_reduce_args)?;
        let terms = derive_inner(node, &ctx, budget)?;
        Ok(terms.into_iter().map(|term| term.text).collect())
    })?
}

// =========================================================================
// Caches
// =========================================================================

fn build_context(
    root: &LogicalNode,
    budget: Option<usize>,
    max_args: usize,
    max_reduce_args: usize,
) -> Result<DerivationContext, String> {
    let mut defs: HashMap<String, Arc<LogicalNode>> = HashMap::new();
    collect_cache_defs(root, &mut defs);

    // Only a defined name shows arguments.
    let has_named = has_named_nodes(root);

    let mut cache_name_map = HashMap::new();
    let mut cache_args_map = HashMap::new();

    for name in resolution_order(&defs) {
        let parent = &defs[name];
        let tmp_ctx = DerivationContext {
            cache_args_map: cache_args_map.clone(),
            cache_name_map: cache_name_map.clone(),
            cache_bodies: defs.clone(),
            max_args,
            max_reduce_args,
        };
        let names = derive_inner(parent, &tmp_ctx, budget)?;
        cache_name_map.insert(name.to_string(), names);

        if has_named {
            let args = derive_arguments(parent, &tmp_ctx)?;
            cache_args_map.insert(name.to_string(), args);
        }
    }

    Ok(DerivationContext {
        cache_args_map,
        cache_name_map,
        cache_bodies: defs,
        max_args,
        max_reduce_args,
    })
}

/// Collect the expression of each cache by name.
fn collect_cache_defs(node: &LogicalNode, defs: &mut HashMap<String, Arc<LogicalNode>>) {
    if let LogicalNode::Cache { parent, name } = node {
        defs.entry(name.clone())
            .or_insert_with(|| Arc::clone(parent));
    }
    for child in node.children().iter() {
        collect_cache_defs(child, defs);
    }
}

/// The caches, each one after those that its expression reads. Caches that read
/// each other in a circle have no such order, and compiling refuses them.
fn resolution_order(defs: &HashMap<String, Arc<LogicalNode>>) -> Vec<&str> {
    fn visit<'a>(
        node: &LogicalNode,
        defs: &'a HashMap<String, Arc<LogicalNode>>,
        waiting: &mut BTreeSet<&'a str>,
        order: &mut Vec<&'a str>,
    ) {
        if let LogicalNode::CacheLoad { name, .. } = node
            && let Some(name) = waiting.take(name.as_str())
        {
            visit(&defs[name], defs, waiting, order);
            order.push(name);
        }
        for child in node.children().iter() {
            visit(child, defs, waiting, order);
        }
    }

    let mut waiting: BTreeSet<&str> = defs.keys().map(String::as_str).collect();
    let mut order = Vec::new();
    while let Some(name) = waiting.pop_first() {
        visit(&defs[name], defs, &mut waiting, &mut order);
        order.push(name);
    }
    order
}

fn has_named_nodes(node: &LogicalNode) -> bool {
    match node {
        LogicalNode::Named { .. } => true,
        _ => node.children().iter().any(|c| has_named_nodes(c)),
    }
}

// =========================================================================
// Argument derivation
// =========================================================================

/// The features of a `Shift`: one offset changes each parent feature in place, and
/// several offsets expand in the order of `broadcast_expand`, as in the compiler.
fn shift_layout<T: Clone>(
    parent: &[T],
    shifts: &[i32],
    mode: BroadcastMode,
    cardinality: usize,
    combine: impl Fn(&T, i32) -> T,
) -> Vec<T> {
    if shifts.len() == 1 {
        let offset = shifts[0];
        return parent.iter().map(|item| combine(item, offset)).collect();
    }
    broadcast_expand(parent, shifts, mode, cardinality, |item, &offset| {
        combine(item, offset)
    })
}

/// The features of a `Flatten`: x and y of the first parent feature, then of the next.
fn flatten_layout<T>(parent: &[T], mut component: impl FnMut(&T, bool) -> T) -> Vec<T> {
    let mut out = Vec::with_capacity(parent.len() * 2);
    for item in parent {
        out.push(component(item, false));
        out.push(component(item, true));
    }
    out
}

/// The suffix of a component of a point or of a vector.
fn component_suffix(is_vector: bool, is_y: bool) -> &'static str {
    match (is_vector, is_y) {
        (true, false) => ".dx",
        (true, true) => ".dy",
        (false, false) => ".x",
        (false, true) => ".y",
    }
}

/// The arguments of each output feature.
pub fn derive_arguments(
    node: &LogicalNode,
    ctx: &DerivationContext,
) -> Result<Vec<FeatureArgs>, String> {
    match node {
        LogicalNode::InputSource {
            name,
            cardinality,
            layout,
            ..
        }
        | LogicalNode::StaticInputSource {
            name,
            cardinality,
            layout,
            ..
        } => Ok((0..*cardinality)
            .map(|i| FeatureArgs {
                args: vec![Arg::Point {
                    source: name.clone(),
                    index: resolve_index_name(layout, i),
                    tokens: Vec::new(),
                }],
                suffix: None,
            })
            .collect()),

        LogicalNode::Constant(_) => Ok(vec![FeatureArgs {
            args: vec![],
            suffix: None,
        }]),
        LogicalNode::Select { parent, indices } => {
            let parent_args = derive_arguments(parent, ctx)?;
            Ok(indices.iter().map(|&i| parent_args[i].clone()).collect())
        }
        LogicalNode::Shift {
            parent,
            shifts,
            mode,
            cardinality,
        } => {
            let parent_args = derive_arguments(parent, ctx)?;
            Ok(shift_layout(
                &parent_args,
                shifts,
                *mode,
                *cardinality,
                |fa, shift| FeatureArgs {
                    args: fa
                        .args
                        .iter()
                        .cloned()
                        .map(|a| append_token(a, TimeToken::Shift(shift)))
                        .collect(),
                    suffix: fa.suffix,
                },
            ))
        }
        LogicalNode::TimeDelta { parent } => {
            let parent_args = derive_arguments(parent, ctx)?;
            Ok(parent_args
                .into_iter()
                .zip(feature_spans(parent, &ctx.cache_bodies))
                .map(|(fa, span)| match (span, series_of_a_pair(&fa.args)) {
                    (Span::Step(step), Some(series)) => FeatureArgs {
                        args: vec![append_token(series, TimeToken::Divided(step))],
                        suffix: fa.suffix,
                    },
                    _ => fa,
                })
                .collect())
        }
        LogicalNode::Magnitude(parent)
        | LogicalNode::WrapAngle(parent)
        | LogicalNode::FinalizeShift { parent, .. }
        | LogicalNode::Cache { parent, .. }
        | LogicalNode::Absolute { parent, .. }
        | LogicalNode::FillNonFinite { parent, .. }
        | LogicalNode::Named { parent, .. } => derive_arguments(parent, ctx),
        LogicalNode::Displacement {
            from,
            to,
            mode,
            cardinality,
        } => {
            let from_args = derive_arguments(from, ctx)?;
            let to_args = derive_arguments(to, ctx)?;

            Ok(broadcast_expand(
                &from_args,
                &to_args,
                *mode,
                *cardinality,
                |l, r| FeatureArgs {
                    args: displacement_merge(l, r),
                    suffix: None,
                },
            ))
        }
        LogicalNode::Angle {
            from: left,
            to: right,
            mode,
            cardinality,
        }
        | LogicalNode::Alignment {
            left,
            right,
            mode,
            cardinality,
        }
        | LogicalNode::Project {
            target: left,
            onto: right,
            mode,
            cardinality,
        }
        | LogicalNode::ProjectScalar {
            target: left,
            onto: right,
            mode,
            cardinality,
        }
        | LogicalNode::ProjectComponents {
            target: left,
            onto: right,
            mode,
            cardinality,
        }
        | LogicalNode::Reject {
            target: left,
            onto: right,
            mode,
            cardinality,
        } => {
            let left_args = derive_arguments(left, ctx)?;
            let right_args = derive_arguments(right, ctx)?;
            Ok(broadcast_expand(
                &left_args,
                &right_args,
                *mode,
                *cardinality,
                |l, r| FeatureArgs {
                    args: merge_dedup(&l.args, &r.args),
                    suffix: None,
                },
            ))
        }

        // `divide_dt`. The arguments of the divisor are those of the numerator,
        // with a pair of shifts merged into one span.
        LogicalNode::BinaryOp { right, .. }
            if matches!(right.as_ref(), LogicalNode::TimeDelta { .. }) =>
        {
            derive_arguments(right, ctx)
        }

        // A vector divided by its own length reads nothing else, and keeps its
        // pairs. Sameness is `Arc` identity.
        LogicalNode::BinaryOp {
            op: OpType::Div,
            left,
            right,
            ..
        } if matches!(
            right.as_ref(),
            LogicalNode::Magnitude(inner) if Arc::ptr_eq(inner, left)
        ) =>
        {
            derive_arguments(left, ctx)
        }

        // Arithmetic splits a pair into its points.
        LogicalNode::BinaryOp {
            left,
            right,
            mode,
            cardinality,
            ..
        }
        | LogicalNode::BinaryReduce {
            left,
            right,
            mode,
            cardinality,
            ..
        } => {
            let left_args = derive_arguments(left, ctx)?;
            let right_args = derive_arguments(right, ctx)?;
            Ok(broadcast_expand(
                &left_args,
                &right_args,
                *mode,
                *cardinality,
                |l, r| {
                    let flat_left: Vec<Arg> = l
                        .args
                        .iter()
                        .cloned()
                        .flat_map(|a| a.flatten_to_points())
                        .collect();
                    let flat_right: Vec<Arg> = r
                        .args
                        .iter()
                        .cloned()
                        .flat_map(|a| a.flatten_to_points())
                        .collect();
                    FeatureArgs {
                        args: merge_dedup(&flat_left, &flat_right),
                        suffix: None,
                    }
                },
            ))
        }
        LogicalNode::Reduce { parent, .. } => {
            let parent_names = derive_inner(parent, ctx, Some(0))?;
            let mut all_args: Vec<Arg> = Vec::new();
            for name in parent_names {
                let arg = Arg::Named(name.text);
                if !all_args.contains(&arg) {
                    all_args.push(arg);
                }
            }
            Ok(vec![FeatureArgs {
                args: all_args,
                suffix: None,
            }])
        }
        LogicalNode::Concatenate { left, right, .. } => {
            let mut args = derive_arguments(left, ctx)?;
            args.extend(derive_arguments(right, ctx)?);
            Ok(args)
        }
        LogicalNode::Flatten {
            parent, is_vector, ..
        } => {
            let parent_args = derive_arguments(parent, ctx)?;
            Ok(flatten_layout(&parent_args, |fa, is_y| FeatureArgs {
                args: fa.args.clone(),
                suffix: Some(component_suffix(*is_vector, is_y)),
            }))
        }
        LogicalNode::CacheLoad {
            name, cardinality, ..
        } => {
            if let Some(cached_args) = ctx.cache_args_map.get(name) {
                Ok(cached_args.clone())
            } else {
                // The cache is defined elsewhere or not at all.
                Ok((0..*cardinality)
                    .map(|i| FeatureArgs {
                        args: vec![Arg::Point {
                            source: name.clone(),
                            index: i.to_string(),
                            tokens: Vec::new(),
                        }],
                        suffix: None,
                    })
                    .collect())
            }
        }
    }
}

/// The name of the entry in the layout, or the index without a layout.
fn resolve_index_name(layout: &Option<Arc<Layout>>, i: usize) -> String {
    if let Some(l) = layout
        && let Ok(entry_name) = l.name_at(i)
    {
        return entry_name.to_string();
    }
    i.to_string()
}

fn append_token(arg: Arg, token: TimeToken) -> Arg {
    match arg {
        Arg::Point {
            source,
            index,
            mut tokens,
        } => {
            tokens.push(token);
            Arg::Point {
                source,
                index,
                tokens,
            }
        }
        Arg::Vector { from, to } => Arg::Vector {
            from: Box::new(append_token(*from, token)),
            to: Box::new(append_token(*to, token)),
        },
        other => other,
    }
}

/// Split an arg into the series it is a sample of and the offset of the
/// sample: its trailing shift, or zero without one.
///
/// `None` for a vector whose ends moved apart, and for a name.
fn split_sample(arg: &Arg) -> Option<(Arg, i32)> {
    match arg {
        Arg::Point {
            source,
            index,
            tokens,
        } => {
            let (leading, offset) = match tokens.split_last() {
                Some((TimeToken::Shift(offset), leading)) => (leading, *offset),
                _ => (tokens.as_slice(), 0),
            };
            let series = Arg::Point {
                source: source.clone(),
                index: index.clone(),
                tokens: leading.to_vec(),
            };
            Some((series, offset))
        }
        Arg::Vector { from, to } => {
            let (from, from_offset) = split_sample(from)?;
            let (to, to_offset) = split_sample(to)?;
            let series = Arg::Vector {
                from: Box::new(from),
                to: Box::new(to),
            };
            (from_offset == to_offset).then_some((series, from_offset))
        }
        Arg::Named(_) => None,
    }
}

/// The series both args are a sample of, for a feature with two args.
fn series_of_a_pair(args: &[Arg]) -> Option<Arg> {
    let [first, second] = args else {
        return None;
    };
    let (series, _) = split_sample(first)?;
    (split_sample(second)?.0 == series).then_some(series)
}

/// Whether a feature reads two samples of one series, or a single shifted
/// one. Its divisor prints as a number. Any other divisor repeats the
/// numerator, which says what the time runs between.
fn reads_one_series(args: &[Arg]) -> bool {
    match args {
        [only] => split_sample(only).is_some_and(|(series, _)| series != *only),
        _ => series_of_a_pair(args).is_some(),
    }
}

/// Whether two args read the same source entry, whatever time operations
/// each carries.
fn same_location(left: &Arg, right: &Arg) -> bool {
    matches!(
        (left, right),
        (
            Arg::Point {
                source: left_source,
                index: left_index,
                ..
            },
            Arg::Point {
                source: right_source,
                index: right_index,
                ..
            },
        ) if left_source == right_source && left_index == right_index
    )
}

/// The arguments of a displacement: a pair for two different points, otherwise all
/// arguments of both ends.
fn displacement_merge(from_fa: &FeatureArgs, to_fa: &FeatureArgs) -> Vec<Arg> {
    let from_point = from_fa.args.iter().find(|a| matches!(a, Arg::Point { .. }));
    let to_point = to_fa.args.iter().find(|a| matches!(a, Arg::Point { .. }));
    let (Some(from_point), Some(to_point)) = (from_point, to_point) else {
        return merge_dedup(&from_fa.args, &to_fa.args);
    };
    if same_location(from_point, to_point) {
        return merge_dedup(&from_fa.args, &to_fa.args);
    }

    let mut result = vec![Arg::Vector {
        from: Box::new(from_point.clone()),
        to: Box::new(to_point.clone()),
    }];
    for arg in from_fa.args.iter().chain(to_fa.args.iter()) {
        if !matches!(arg, Arg::Point { .. }) && !result.contains(arg) {
            result.push(arg.clone());
        }
    }
    result
}

/// Both lists in order, without duplicates.
fn merge_dedup(left: &[Arg], right: &[Arg]) -> Vec<Arg> {
    let mut result = Vec::new();
    for arg in left.iter().chain(right.iter()) {
        if !result.contains(arg) {
            result.push(arg.clone());
        }
    }
    result
}

// =========================================================================
// Formatting
// =========================================================================

/// The defined name with all its arguments.
pub fn format_name(name: &str, feature: &FeatureArgs) -> String {
    let args_str: Vec<String> = feature.args.iter().map(|a| a.format()).collect();
    let suffix = feature.suffix.unwrap_or("");
    format!("{name}({}){suffix}", args_str.join(", "))
}

/// The defined name with at most `max_args` arguments:
/// - `0`: the name alone
/// - `1`: a single argument, or the number of several, as in `name(5 inputs)`
/// - `2` or more: all arguments, or the first `max_args - 1` and the number of the
///   others
pub fn format_name_display(name: &str, feature: &FeatureArgs, max_args: usize) -> String {
    let suffix = feature.suffix.unwrap_or("");
    if max_args == 0 {
        return format!("{name}{suffix}");
    }
    if feature.args.len() <= max_args {
        return format_name(name, feature);
    }
    if max_args == 1 {
        return format!("{name}({} inputs){suffix}", feature.args.len());
    }
    let show = max_args - 1;
    let shown: Vec<String> = feature.args[..show].iter().map(|a| a.format()).collect();
    let remaining = feature.args.len() - show;
    format!("{name}({}, +{remaining} more){suffix}", shown.join(", "))
}

// =========================================================================
// Core name derivation
// =========================================================================

/// The names with `budget` levels of defined names expanded, or all with `None`.
fn derive_inner(
    node: &LogicalNode,
    ctx: &DerivationContext,
    budget: Option<usize>,
) -> Result<Vec<Term>, String> {
    match node {
        LogicalNode::Named { parent, name } => match budget {
            Some(0) => {
                let args = derive_arguments(parent, ctx)?;
                Ok(args
                    .iter()
                    .map(|fa| Term::atom(format_name_display(name, fa, ctx.max_args)))
                    .collect())
            }
            Some(n) => derive_inner(parent, ctx, Some(n - 1)),
            None => derive_inner(parent, ctx, None),
        },
        LogicalNode::InputSource {
            name,
            cardinality,
            layout,
            ..
        }
        | LogicalNode::StaticInputSource {
            name,
            cardinality,
            layout,
            ..
        } => Ok((0..*cardinality)
            .map(|i| {
                let index_name = resolve_index_name(layout, i);
                Term::atom(format!("{name}.{index_name}"))
            })
            .collect()),

        LogicalNode::Constant(v) => Ok(vec![Term::atom(format_constant(*v))]),
        LogicalNode::Select { parent, indices } => {
            let parent_names = derive_inner(parent, ctx, budget)?;
            Ok(indices.iter().map(|&i| parent_names[i].clone()).collect())
        }
        LogicalNode::Shift {
            parent,
            shifts,
            mode,
            cardinality,
        } => {
            let parent_names = derive_inner(parent, ctx, budget)?;
            Ok(shift_layout(
                &parent_names,
                shifts,
                *mode,
                *cardinality,
                |n, s| n.with_suffix(&TimeToken::Shift(s).format()),
            ))
        }
        LogicalNode::TimeDelta { parent } => {
            let parent_args = derive_arguments(parent, ctx)?;
            let parent_names = derive_inner(parent, ctx, budget)?;
            Ok(parent_args
                .iter()
                .zip(parent_names)
                .zip(feature_spans(parent, &ctx.cache_bodies))
                .map(|((fa, parent_name), span)| {
                    Term::atom(match span {
                        Span::Step(step) if reads_one_series(&fa.args) => format!("dt({step})"),
                        _ => format!("dt({parent_name})"),
                    })
                })
                .collect())
        }
        LogicalNode::FinalizeShift { parent, .. }
        | LogicalNode::Cache { parent, .. }
        | LogicalNode::Absolute { parent, .. }
        | LogicalNode::FillNonFinite { parent, .. }
        | LogicalNode::WrapAngle(parent) => derive_inner(parent, ctx, budget),

        LogicalNode::Magnitude(parent) => {
            let parent_names = derive_inner(parent, ctx, budget)?;
            Ok(parent_names
                .iter()
                .map(|n| Term::atom(format!("magnitude({n})")))
                .collect())
        }
        LogicalNode::Displacement {
            from,
            to,
            mode,
            cardinality,
        } => expand_binary(from, to, *mode, *cardinality, ctx, budget, |l, r| {
            Term::atom(format!("displacement({l}, {r})"))
        }),

        LogicalNode::Angle {
            from,
            to,
            mode,
            cardinality,
        } => expand_binary(from, to, *mode, *cardinality, ctx, budget, |l, r| {
            Term::atom(format!("angle({l}, {r})"))
        }),

        LogicalNode::Alignment {
            left,
            right,
            mode,
            cardinality,
        } => expand_binary(left, right, *mode, *cardinality, ctx, budget, |l, r| {
            Term::atom(format!("alignment({l}, {r})"))
        }),

        LogicalNode::Project {
            target,
            onto,
            mode,
            cardinality,
        }
        | LogicalNode::ProjectScalar {
            target,
            onto,
            mode,
            cardinality,
        } => expand_binary(target, onto, *mode, *cardinality, ctx, budget, |l, r| {
            Term::atom(format!("project({l}, {r})"))
        }),

        LogicalNode::ProjectComponents {
            target,
            onto,
            mode,
            cardinality,
        } => expand_binary(target, onto, *mode, *cardinality, ctx, budget, |l, r| {
            Term::atom(format!("project_components({l}, {r})"))
        }),

        LogicalNode::Reject {
            target,
            onto,
            mode,
            cardinality,
        } => expand_binary(target, onto, *mode, *cardinality, ctx, budget, |l, r| {
            Term::atom(format!("reject({l}, {r})"))
        }),
        LogicalNode::BinaryOp {
            op,
            left,
            right,
            mode,
            cardinality,
        } => expand_binary(left, right, *mode, *cardinality, ctx, budget, infix(*op)),
        LogicalNode::BinaryReduce {
            op,
            left,
            right,
            mode,
            cardinality,
        } => {
            let op_name = reduce_op_label(*op);
            expand_binary(left, right, *mode, *cardinality, ctx, budget, |l, r| {
                Term::atom(format!("{op_name}({l}, {r})"))
            })
        }

        LogicalNode::Reduce { parent, op } => {
            let parent_names = derive_inner(parent, ctx, budget)?;
            let op_name = reduce_op_label(*op);
            let max = ctx.max_reduce_args;
            let join = |names: &[Term]| {
                let texts: Vec<&str> = names.iter().map(|n| n.text.as_str()).collect();
                texts.join(", ")
            };
            let text = if max == 0 {
                op_name.to_string()
            } else if parent_names.len() <= max {
                format!("{op_name}({})", join(&parent_names))
            } else if max == 1 {
                format!("{op_name}({} inputs)", parent_names.len())
            } else {
                let show = max - 1;
                let shown = join(&parent_names[..show]);
                let remaining = parent_names.len() - show;
                format!("{op_name}({shown}, +{remaining} more)")
            };
            Ok(vec![Term::atom(text)])
        }
        LogicalNode::Concatenate { left, right, .. } => {
            let mut names = derive_inner(left, ctx, budget)?;
            names.extend(derive_inner(right, ctx, budget)?);
            Ok(names)
        }
        LogicalNode::Flatten {
            parent, is_vector, ..
        } => {
            let parent_names = derive_inner(parent, ctx, budget)?;
            Ok(flatten_layout(&parent_names, |n, is_y| {
                n.with_suffix(component_suffix(*is_vector, is_y))
            }))
        }
        LogicalNode::CacheLoad {
            name, cardinality, ..
        } => {
            if let Some(cached_names) = ctx.cache_name_map.get(name) {
                Ok(cached_names.clone())
            } else {
                // The cache is defined elsewhere or not at all.
                Ok((0..*cardinality)
                    .map(|i| Term::atom(format!("{name}.{i}")))
                    .collect())
            }
        }
    }
}

// =========================================================================
// Helpers
// =========================================================================

/// Names of the features of a binary operation.
fn expand_binary(
    left: &LogicalNode,
    right: &LogicalNode,
    mode: BroadcastMode,
    cardinality: usize,
    ctx: &DerivationContext,
    budget: Option<usize>,
    combine: impl Fn(&Term, &Term) -> Term,
) -> Result<Vec<Term>, String> {
    let left_names = derive_inner(left, ctx, budget)?;
    let right_names = derive_inner(right, ctx, budget)?;
    Ok(broadcast_expand(
        &left_names,
        &right_names,
        mode,
        cardinality,
        combine,
    ))
}

/// Writes an arithmetic operation between its operands. At equal precedence, only
/// the right side of `-` and `/` needs parentheses.
fn infix(op: OpType) -> impl Fn(&Term, &Term) -> Term {
    use Precedence::{Atom, Product, Sum};
    let (symbol, precedence, right) = match op {
        OpType::Add => ("+", Sum, Sum),
        OpType::Sub => ("-", Sum, Product),
        OpType::Mul => ("*", Product, Product),
        OpType::Div => ("/", Product, Atom),
    };
    move |l, r| Term {
        text: format!("{} {symbol} {}", l.operand(precedence), r.operand(right)),
        precedence,
    }
}

/// Without ".0" for a whole number.
fn format_constant(v: f64) -> String {
    if v.fract() == 0.0 && v.abs() < 1e15 {
        format!("{}", v as i64)
    } else {
        format!("{v}")
    }
}

/// The name of a reduction. A min or max that keeps NaN has another one.
fn reduce_op_label(op: ReduceOp) -> &'static str {
    match op {
        ReduceOp::Min { exclude_nan: true } => "min",
        ReduceOp::Min { exclude_nan: false } => "min_with_nan",
        ReduceOp::Max { exclude_nan: true } => "max",
        ReduceOp::Max { exclude_nan: false } => "max_with_nan",
        ReduceOp::Sum => "sum",
        ReduceOp::Mean => "mean",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::Layout;
    use crate::logical::node::{CacheReferencer, LogicalNodeExt};
    use std::sync::Arc;

    fn names(node: &LogicalNode) -> Vec<String> {
        derive_names(node, 4, 4).unwrap()
    }

    fn expanded(node: &LogicalNode) -> Vec<String> {
        derive_expanded_names(node, 4, 4).unwrap()
    }

    // =====================================================================
    // Source nodes
    // =====================================================================

    #[test]
    fn test_input_source_no_layout() {
        let node = LogicalNode::input("pose", 3, 2, None).unwrap();
        assert_eq!(names(&node), vec!["pose.0", "pose.1", "pose.2"]);
    }

    #[test]
    fn test_input_source_with_layout() {
        let layout = Layout::new()
            .entry("nose")
            .unwrap()
            .entry("left_eye")
            .unwrap();
        let node = LogicalNode::input("pose", 2, 2, Some(Arc::new(layout))).unwrap();
        assert_eq!(names(&node), vec!["pose.nose", "pose.left_eye"]);
    }

    #[test]
    fn test_static_input_source() {
        let node = LogicalNode::static_input("ref", 2, 2, None).unwrap();
        assert_eq!(names(&node), vec!["ref.0", "ref.1"]);
    }

    #[test]
    fn test_constant() {
        let node = LogicalNode::constant(42.0);
        assert_eq!(names(&node), vec!["42"]);

        let node = LogicalNode::constant(std::f64::consts::PI);
        assert_eq!(names(&node), vec!["3.141592653589793"]);

        let node = LogicalNode::constant(-1.0);
        assert_eq!(names(&node), vec!["-1"]);
    }

    // =====================================================================
    // Select
    // =====================================================================

    #[test]
    fn test_select() {
        let input = Arc::new(LogicalNode::input("pose", 5, 2, None).unwrap());
        let sel = LogicalNode::select(input, vec![1, 3]).unwrap();
        assert_eq!(names(&sel), vec!["pose.1", "pose.3"]);
    }

    #[test]
    fn test_select_with_layout() {
        let layout = Layout::new()
            .entry("a")
            .unwrap()
            .entry("b")
            .unwrap()
            .entry("c")
            .unwrap();
        let input = Arc::new(LogicalNode::input("pose", 3, 2, Some(Arc::new(layout))).unwrap());
        let sel = LogicalNode::select(input, vec![0, 2]).unwrap();
        assert_eq!(names(&sel), vec!["pose.a", "pose.c"]);
    }

    // =====================================================================
    // Shift
    // =====================================================================

    #[test]
    fn test_shift_single() {
        let input = Arc::new(LogicalNode::input("pose", 2, 2, None).unwrap());
        let shifted = LogicalNode::shift(input, vec![-1], BroadcastMode::ElementWise).unwrap();
        assert_eq!(names(&shifted), vec!["pose.0.t(-1)", "pose.1.t(-1)"]);
    }

    #[test]
    fn test_shift_cross() {
        let input = Arc::new(LogicalNode::input("pose", 2, 2, None).unwrap());
        let shifted = LogicalNode::shift(input, vec![-1, -2], BroadcastMode::Cross).unwrap();
        assert_eq!(
            names(&shifted),
            vec![
                "pose.0.t(-1)",
                "pose.0.t(-2)",
                "pose.1.t(-1)",
                "pose.1.t(-2)",
            ]
        );
    }

    #[test]
    fn test_shift_elementwise() {
        let input = Arc::new(LogicalNode::input("pose", 2, 2, None).unwrap());
        let shifted = LogicalNode::shift(input, vec![-1, -3], BroadcastMode::ElementWise).unwrap();
        assert_eq!(names(&shifted), vec!["pose.0.t(-1)", "pose.1.t(-3)"]);
    }

    // =====================================================================
    // Geometric operations
    // =====================================================================

    #[test]
    fn test_displacement_elementwise() {
        let a = Arc::new(LogicalNode::input("a", 2, 2, None).unwrap());
        let b = Arc::new(LogicalNode::input("b", 2, 2, None).unwrap());
        let disp = LogicalNode::displacement(a, b, BroadcastMode::ElementWise).unwrap();
        assert_eq!(
            names(&disp),
            vec!["displacement(a.0, b.0)", "displacement(a.1, b.1)",]
        );
    }

    #[test]
    fn test_displacement_cross() {
        let a = Arc::new(LogicalNode::input("a", 2, 2, None).unwrap());
        let b = Arc::new(LogicalNode::input("b", 3, 2, None).unwrap());
        let disp = LogicalNode::displacement(a, b, BroadcastMode::Cross).unwrap();
        let n = names(&disp);
        assert_eq!(n.len(), 6);
        assert_eq!(n[0], "displacement(a.0, b.0)");
        assert_eq!(n[1], "displacement(a.0, b.1)");
        assert_eq!(n[2], "displacement(a.0, b.2)");
        assert_eq!(n[3], "displacement(a.1, b.0)");
        assert_eq!(n[4], "displacement(a.1, b.1)");
        assert_eq!(n[5], "displacement(a.1, b.2)");
    }

    #[test]
    fn test_magnitude() {
        let input = Arc::new(LogicalNode::input("pose", 2, 2, None).unwrap());
        let mag = LogicalNode::magnitude(input);
        assert_eq!(names(&mag), vec!["magnitude(pose.0)", "magnitude(pose.1)"]);
    }

    #[test]
    fn test_angle() {
        let a = Arc::new(LogicalNode::input("a", 1, 2, None).unwrap());
        let b = Arc::new(LogicalNode::input("b", 1, 2, None).unwrap());
        let angle = LogicalNode::angle(a, b, BroadcastMode::ElementWise).unwrap();
        assert_eq!(names(&angle), vec!["angle(a.0, b.0)"]);
    }

    #[test]
    fn test_project() {
        let a = Arc::new(LogicalNode::input("a", 1, 2, None).unwrap());
        let b = Arc::new(LogicalNode::input("b", 1, 2, None).unwrap());
        let proj = LogicalNode::project(a, b, BroadcastMode::ElementWise).unwrap();
        assert_eq!(names(&proj), vec!["project(a.0, b.0)"]);
    }

    // =====================================================================
    // Arithmetic
    // =====================================================================

    #[test]
    fn test_binary_op() {
        let a = Arc::new(LogicalNode::input("a", 2, 2, None).unwrap());
        let b = Arc::new(LogicalNode::input("b", 2, 2, None).unwrap());
        let mag_a = Arc::new(LogicalNode::magnitude(a));
        let mag_b = Arc::new(LogicalNode::magnitude(b));
        let add =
            LogicalNode::binary_op(OpType::Add, mag_a, mag_b, BroadcastMode::ElementWise).unwrap();
        assert_eq!(
            names(&add),
            vec![
                "magnitude(a.0) + magnitude(b.0)",
                "magnitude(a.1) + magnitude(b.1)",
            ]
        );
    }

    #[test]
    fn test_binary_op_scalar_broadcast() {
        let a = Arc::new(LogicalNode::input("a", 3, 2, None).unwrap());
        let mag = Arc::new(LogicalNode::magnitude(a));
        let c = Arc::new(LogicalNode::constant(2.0));
        let mul = LogicalNode::binary_op(OpType::Mul, mag, c, BroadcastMode::ElementWise).unwrap();
        assert_eq!(
            names(&mul),
            vec![
                "magnitude(a.0) * 2",
                "magnitude(a.1) * 2",
                "magnitude(a.2) * 2",
            ]
        );
    }

    // =====================================================================
    // Reductions
    // =====================================================================

    #[test]
    fn test_reduce() {
        let input = Arc::new(LogicalNode::input("a", 3, 2, None).unwrap());
        let mag = Arc::new(LogicalNode::magnitude(input));
        let red = LogicalNode::reduce(mag, ReduceOp::Min { exclude_nan: true });
        assert_eq!(
            names(&red),
            vec!["min(magnitude(a.0), magnitude(a.1), magnitude(a.2))"]
        );
    }

    #[test]
    fn test_reduce_truncation() {
        let input = Arc::new(LogicalNode::input("a", 5, 2, None).unwrap());
        let mag = Arc::new(LogicalNode::magnitude(input));
        let red = LogicalNode::reduce(mag, ReduceOp::Min { exclude_nan: true });
        assert_eq!(
            names(&red),
            vec!["min(magnitude(a.0), magnitude(a.1), magnitude(a.2), +2 more)"]
        );
    }

    #[test]
    fn test_binary_reduce() {
        let a = Arc::new(LogicalNode::input("a", 1, 2, None).unwrap());
        let b = Arc::new(LogicalNode::input("b", 1, 2, None).unwrap());
        let mag_a = Arc::new(LogicalNode::magnitude(a));
        let mag_b = Arc::new(LogicalNode::magnitude(b));
        let red = LogicalNode::binary_reduce(
            ReduceOp::Max { exclude_nan: true },
            mag_a,
            mag_b,
            BroadcastMode::ElementWise,
        )
        .unwrap();
        assert_eq!(names(&red), vec!["max(magnitude(a.0), magnitude(b.0))"]);
    }

    // =====================================================================
    // Concatenate
    // =====================================================================

    #[test]
    fn test_concatenate() {
        let a = Arc::new(LogicalNode::input("a", 2, 2, None).unwrap());
        let b = Arc::new(LogicalNode::input("b", 1, 2, None).unwrap());
        let mag_a = Arc::new(LogicalNode::magnitude(a));
        let mag_b = Arc::new(LogicalNode::magnitude(b));
        let concat = LogicalNode::concatenate(mag_a, mag_b);
        assert_eq!(
            names(&concat),
            vec!["magnitude(a.0)", "magnitude(a.1)", "magnitude(b.0)",]
        );
    }

    // =====================================================================
    // Flatten
    // =====================================================================

    #[test]
    fn test_flatten_point() {
        let input = Arc::new(LogicalNode::input("pose", 2, 2, None).unwrap());
        let flat = LogicalNode::flatten(input, false);
        assert_eq!(
            names(&flat),
            vec!["pose.0.x", "pose.0.y", "pose.1.x", "pose.1.y"]
        );
    }

    #[test]
    fn test_flatten_vector() {
        let input = Arc::new(LogicalNode::input("v", 2, 2, None).unwrap());
        let flat = LogicalNode::flatten(input, true);
        assert_eq!(names(&flat), vec!["v.0.dx", "v.0.dy", "v.1.dx", "v.1.dy"]);
    }

    // =====================================================================
    // Pass-through nodes
    // =====================================================================

    #[test]
    fn test_finalize_shift_passthrough() {
        let input = Arc::new(LogicalNode::input("pose", 2, 2, None).unwrap());
        let shifted =
            Arc::new(LogicalNode::shift(input, vec![-1], BroadcastMode::ElementWise).unwrap());
        let fin = LogicalNode::finalize_shift(shifted, crate::primitives::FillMode::Edge);
        assert_eq!(names(&fin), vec!["pose.0.t(-1)", "pose.1.t(-1)"]);
    }

    #[test]
    fn test_cache_passthrough() {
        let input = Arc::new(LogicalNode::input("pose", 2, 2, None).unwrap());
        let mag = Arc::new(LogicalNode::magnitude(input));
        let cache = LogicalNode::Cache {
            parent: mag,
            name: "speed".to_string(),
        };
        assert_eq!(
            names(&cache),
            vec!["magnitude(pose.0)", "magnitude(pose.1)"]
        );
    }

    #[test]
    fn test_absolute_passthrough() {
        let input = Arc::new(LogicalNode::input("pose", 2, 2, None).unwrap());
        let mag = input.magnitude();
        let abs = LogicalNode::absolute(mag, None, 0).unwrap();
        assert_eq!(names(&abs), vec!["magnitude(pose.0)", "magnitude(pose.1)"]);
    }

    // =====================================================================
    // TimeDelta
    // =====================================================================

    #[test]
    fn test_time_delta_over_a_bare_shift_names_the_span_to_the_unshifted_sample() {
        let input = Arc::new(LogicalNode::input("pose", 2, 2, None).unwrap());
        let back = Arc::new(
            LogicalNode::shift(Arc::clone(&input), vec![-1], BroadcastMode::ElementWise).unwrap(),
        );
        assert_eq!(
            names(&LogicalNode::time_delta(back)),
            vec!["dt(1)", "dt(1)"]
        );

        let forward =
            Arc::new(LogicalNode::shift(input, vec![2], BroadcastMode::ElementWise).unwrap());
        assert_eq!(
            names(&LogicalNode::time_delta(forward)),
            vec!["dt(-2)", "dt(-2)"]
        );
    }

    #[test]
    fn test_time_delta_over_bare_shifts_names_one_span_per_offset() {
        let input = Arc::new(LogicalNode::input("pose", 2, 2, None).unwrap());
        let shifted =
            Arc::new(LogicalNode::shift(input, vec![-3, -7], BroadcastMode::ElementWise).unwrap());
        let td = LogicalNode::time_delta(shifted);
        assert_eq!(names(&td), vec!["dt(3)", "dt(7)"]);
    }

    #[test]
    fn test_time_delta_with_no_span_to_read_names_its_numerator() {
        let input = LogicalNode::input("pose", 2, 2, None).unwrap();
        let td = LogicalNode::time_delta(Arc::new(input));
        assert_eq!(names(&td), vec!["dt(pose.0)", "dt(pose.1)"]);
    }

    #[test]
    fn test_time_delta_over_a_differenced_pair_names_its_span() {
        let input = Arc::new(LogicalNode::input("pose", 2, 2, None).unwrap());
        let from = Arc::new(
            LogicalNode::shift(Arc::clone(&input), vec![-1], BroadcastMode::ElementWise).unwrap(),
        );
        let to = Arc::new(
            LogicalNode::shift(Arc::clone(&input), vec![2], BroadcastMode::ElementWise).unwrap(),
        );
        let disp =
            Arc::new(LogicalNode::displacement(from, to, BroadcastMode::ElementWise).unwrap());
        let td = LogicalNode::time_delta(disp);
        assert_eq!(names(&td), vec!["dt(3)", "dt(3)"]);
    }

    // =====================================================================
    // CacheLoad resolution
    // =====================================================================

    #[test]
    fn test_cache_load_resolved() {
        let input = Arc::new(LogicalNode::input("pose", 2, 2, None).unwrap());
        let mag = Arc::new(LogicalNode::magnitude(input));
        let cache = Arc::new(LogicalNode::Cache {
            parent: mag,
            name: "speed".to_string(),
        });
        let load = Arc::new(LogicalNode::CacheLoad {
            name: "speed".to_string(),
            cardinality: 2,
            referencer: CacheReferencer::Scalar,
        });
        let concat = LogicalNode::concatenate(cache, load);
        assert_eq!(
            names(&concat),
            vec![
                "magnitude(pose.0)",
                "magnitude(pose.1)",
                "magnitude(pose.0)",
                "magnitude(pose.1)",
            ]
        );
    }

    #[test]
    fn caches_that_read_each_other_have_the_names_of_their_expressions() {
        let load = |name: &str| {
            Arc::new(LogicalNode::CacheLoad {
                name: name.to_string(),
                cardinality: 1,
                referencer: CacheReferencer::Scalar,
            })
        };
        // Each cache reads the one before it.
        let mut expression = Arc::new(LogicalNode::input("s", 1, 1, None).unwrap());
        let mut graph = Arc::clone(&expression);
        for name in ["a", "b", "c", "d", "e"] {
            let one = Arc::new(LogicalNode::Constant(1.0));
            let sum = LogicalNode::binary_op(OpType::Add, expression, one, BroadcastMode::Cross);
            let cache = Arc::new(LogicalNode::Cache {
                parent: Arc::new(sum.unwrap()),
                name: name.to_string(),
            });
            graph = Arc::new(LogicalNode::concatenate(graph, cache));
            expression = load(name);
        }
        let graph = LogicalNode::concatenate(graph, expression);
        let last = "s.0 + 1 + 1 + 1 + 1 + 1";
        for _ in 0..20 {
            assert_eq!(names(&graph)[5..], [last, last]);
        }
    }

    #[test]
    fn test_cache_load_fallback() {
        let load = LogicalNode::CacheLoad {
            name: "mystery".to_string(),
            cardinality: 3,
            referencer: CacheReferencer::Scalar,
        };
        assert_eq!(names(&load), vec!["mystery.0", "mystery.1", "mystery.2"]);
    }

    // =====================================================================
    // Cross-product expansion ordering
    // =====================================================================

    #[test]
    fn test_cross_product_ordering_matches_index_mapper() {
        let a = Arc::new(LogicalNode::input("a", 2, 2, None).unwrap());
        let b = Arc::new(LogicalNode::input("b", 3, 2, None).unwrap());
        let disp = LogicalNode::displacement(a, b, BroadcastMode::Cross).unwrap();
        let n = names(&disp);
        assert_eq!(n[0], "displacement(a.0, b.0)");
        assert_eq!(n[1], "displacement(a.0, b.1)");
        assert_eq!(n[2], "displacement(a.0, b.2)");
        assert_eq!(n[3], "displacement(a.1, b.0)");
        assert_eq!(n[4], "displacement(a.1, b.1)");
        assert_eq!(n[5], "displacement(a.1, b.2)");
    }

    // =====================================================================
    // Nested operations
    // =====================================================================

    #[test]
    fn test_nested_operations() {
        let a = Arc::new(LogicalNode::input("a", 2, 2, None).unwrap());
        let b = Arc::new(LogicalNode::input("b", 2, 2, None).unwrap());
        let disp = Arc::new(LogicalNode::displacement(a, b, BroadcastMode::ElementWise).unwrap());
        let mag = LogicalNode::magnitude(disp);
        assert_eq!(
            names(&mag),
            vec![
                "magnitude(displacement(a.0, b.0))",
                "magnitude(displacement(a.1, b.1))",
            ]
        );
    }

    // =====================================================================
    // Cardinality invariant
    // =====================================================================

    #[test]
    fn test_names_len_equals_cardinality() {
        let input = Arc::new(LogicalNode::input("pose", 4, 2, None).unwrap());
        let sel = Arc::new(LogicalNode::select(Arc::clone(&input), vec![0, 1, 2]).unwrap());
        let shifted =
            Arc::new(LogicalNode::shift(sel, vec![-1, -2], BroadcastMode::Cross).unwrap());
        let disp = Arc::new(
            LogicalNode::displacement(shifted.clone(), shifted, BroadcastMode::ElementWise)
                .unwrap(),
        );
        let mag = Arc::new(LogicalNode::magnitude(disp));
        let red = LogicalNode::reduce(mag, ReduceOp::Min { exclude_nan: true });

        let n = names(&red);
        assert_eq!(n.len(), red.cardinality());
    }

    // =====================================================================
    // derive_expanded_names (without Named, identical to derive_names)
    // =====================================================================

    #[test]
    fn test_expanded_names_same_as_names_without_named() {
        let a = Arc::new(LogicalNode::input("a", 2, 2, None).unwrap());
        let b = Arc::new(LogicalNode::input("b", 2, 2, None).unwrap());
        let disp = Arc::new(LogicalNode::displacement(a, b, BroadcastMode::ElementWise).unwrap());
        let mag = LogicalNode::magnitude(disp);

        assert_eq!(names(&mag), expanded(&mag));
    }

    // =====================================================================
    // Named (define)
    // =====================================================================

    #[test]
    fn test_named_auto_aliases() {
        let a = Arc::new(LogicalNode::input("a", 2, 2, None).unwrap());
        let b = Arc::new(LogicalNode::input("b", 2, 2, None).unwrap());
        let disp = Arc::new(LogicalNode::displacement(a, b, BroadcastMode::ElementWise).unwrap());
        let mag = Arc::new(LogicalNode::magnitude(disp));
        let named = LogicalNode::Named {
            parent: mag,
            name: "distance".to_string(),
        };

        assert_eq!(
            names(&named),
            vec!["distance(<a.0, b.0>)", "distance(<a.1, b.1>)"]
        );
    }

    #[test]
    fn test_named_expanded_names() {
        let a = Arc::new(LogicalNode::input("a", 2, 2, None).unwrap());
        let b = Arc::new(LogicalNode::input("b", 2, 2, None).unwrap());
        let disp = Arc::new(LogicalNode::displacement(a, b, BroadcastMode::ElementWise).unwrap());
        let mag = Arc::new(LogicalNode::magnitude(disp));
        let named = LogicalNode::Named {
            parent: mag,
            name: "distance".to_string(),
        };

        assert_eq!(
            expanded(&named),
            vec![
                "magnitude(displacement(a.0, b.0))",
                "magnitude(displacement(a.1, b.1))",
            ]
        );
    }

    #[test]
    fn test_named_nested_in_concat() {
        let a = Arc::new(LogicalNode::input("a", 2, 2, None).unwrap());
        let b = Arc::new(LogicalNode::input("b", 2, 2, None).unwrap());
        let disp = Arc::new(LogicalNode::displacement(a, b, BroadcastMode::ElementWise).unwrap());
        let mag = Arc::new(LogicalNode::magnitude(disp));
        let named = Arc::new(LogicalNode::Named {
            parent: mag,
            name: "dist".to_string(),
        });
        let constant = Arc::new(LogicalNode::constant(1.0));
        let concat = LogicalNode::concatenate(named, constant);

        assert_eq!(
            names(&concat),
            vec!["dist(<a.0, b.0>)", "dist(<a.1, b.1>)", "1"]
        );
        assert_eq!(
            expanded(&concat),
            vec![
                "magnitude(displacement(a.0, b.0))",
                "magnitude(displacement(a.1, b.1))",
                "1"
            ]
        );
    }

    #[test]
    fn test_named_cardinality() {
        let input = Arc::new(LogicalNode::input("pose", 3, 2, None).unwrap());
        let named = LogicalNode::Named {
            parent: input,
            name: "feat".to_string(),
        };
        assert_eq!(named.cardinality(), 3);
    }

    #[test]
    fn test_named_passthrough_further_ops() {
        let a = Arc::new(LogicalNode::input("a", 2, 2, None).unwrap());
        let b = Arc::new(LogicalNode::input("b", 2, 2, None).unwrap());
        let disp = Arc::new(LogicalNode::displacement(a, b, BroadcastMode::ElementWise).unwrap());
        let mag = Arc::new(LogicalNode::magnitude(disp));
        let named = Arc::new(LogicalNode::Named {
            parent: mag,
            name: "dist".to_string(),
        });
        let reduce = LogicalNode::reduce(named, ReduceOp::Min { exclude_nan: true });

        assert_eq!(
            names(&reduce),
            vec!["min(dist(<a.0, b.0>), dist(<a.1, b.1>))"]
        );
        assert_eq!(
            expanded(&reduce),
            vec!["min(magnitude(displacement(a.0, b.0)), magnitude(displacement(a.1, b.1)))"]
        );
    }

    // =====================================================================
    // derive_arguments
    // =====================================================================

    fn args(node: &LogicalNode) -> Vec<FeatureArgs> {
        let ctx = build_context(node, Some(0), 4, 4).unwrap();
        derive_arguments(node, &ctx).unwrap()
    }

    #[test]
    fn test_arg_format_point_no_dt() {
        let arg = Arg::Point {
            source: "pose".into(),
            index: "0".into(),
            tokens: Vec::new(),
        };
        assert_eq!(arg.format(), "pose.0");
    }

    #[test]
    fn test_arg_format_point_with_a_token_chain() {
        let arg = Arg::Point {
            source: "pose".into(),
            index: "nose".into(),
            tokens: vec![TimeToken::Divided(2), TimeToken::Shift(-1)],
        };
        assert_eq!(arg.format(), "pose.nose.dt(2).t(-1)");
    }

    #[test]
    fn test_arg_format_vector() {
        let arg = Arg::Vector {
            from: Box::new(Arg::Point {
                source: "pose".into(),
                index: "0".into(),
                tokens: Vec::new(),
            }),
            to: Box::new(Arg::Point {
                source: "pose".into(),
                index: "1".into(),
                tokens: Vec::new(),
            }),
        };
        assert_eq!(arg.format(), "<pose.0, pose.1>");
    }

    #[test]
    fn test_args_input_source() {
        let node = LogicalNode::input("pose", 2, 2, None).unwrap();
        let a = args(&node);
        assert_eq!(a.len(), 2);
        assert_eq!(a[0].args.len(), 1);
        assert_eq!(
            a[0].args[0],
            Arg::Point {
                source: "pose".into(),
                index: "0".into(),
                tokens: Vec::new()
            }
        );
    }

    #[test]
    fn test_args_displacement_different_points() {
        let a = Arc::new(LogicalNode::input("a", 2, 2, None).unwrap());
        let b = Arc::new(LogicalNode::input("b", 2, 2, None).unwrap());
        let disp = LogicalNode::displacement(a, b, BroadcastMode::ElementWise).unwrap();
        let fa = args(&disp);
        assert_eq!(fa.len(), 2);
        assert_eq!(
            fa[0].args[0],
            Arg::Vector {
                from: Box::new(Arg::Point {
                    source: "a".into(),
                    index: "0".into(),
                    tokens: Vec::new()
                }),
                to: Box::new(Arg::Point {
                    source: "b".into(),
                    index: "0".into(),
                    tokens: Vec::new()
                }),
            }
        );
    }

    #[test]
    fn test_args_displacement_same_point_with_shift() {
        let input = Arc::new(LogicalNode::input("pose", 1, 2, None).unwrap());
        let shifted = Arc::new(
            LogicalNode::shift(Arc::clone(&input), vec![-1], BroadcastMode::ElementWise).unwrap(),
        );
        let disp = LogicalNode::displacement(shifted, input, BroadcastMode::ElementWise).unwrap();
        let fa = args(&disp);
        assert_eq!(fa.len(), 1);
        assert_eq!(
            fa[0].args,
            vec![
                Arg::Point {
                    source: "pose".into(),
                    index: "0".into(),
                    tokens: vec![TimeToken::Shift(-1)]
                },
                Arg::Point {
                    source: "pose".into(),
                    index: "0".into(),
                    tokens: Vec::new()
                },
            ]
        );
    }

    #[test]
    fn test_args_arithmetic_flattens_vectors() {
        let a = Arc::new(LogicalNode::input("a", 1, 2, None).unwrap());
        let b = Arc::new(LogicalNode::input("b", 1, 2, None).unwrap());
        let disp = Arc::new(LogicalNode::displacement(a, b, BroadcastMode::ElementWise).unwrap());
        let c = Arc::new(LogicalNode::constant(5.0));
        let mul = LogicalNode::binary_op(OpType::Mul, disp, c, BroadcastMode::ElementWise).unwrap();
        let fa = args(&mul);
        assert_eq!(fa.len(), 1);
        assert_eq!(fa[0].args.len(), 2);
        assert!(matches!(fa[0].args[0], Arg::Point { .. }));
        assert!(matches!(fa[0].args[1], Arg::Point { .. }));
    }

    #[test]
    fn test_args_angle_preserves_vectors() {
        let a = Arc::new(LogicalNode::input("a", 1, 2, None).unwrap());
        let b = Arc::new(LogicalNode::input("b", 1, 2, None).unwrap());
        let c = Arc::new(LogicalNode::input("c", 1, 2, None).unwrap());
        let d1 =
            Arc::new(LogicalNode::displacement(a.clone(), b, BroadcastMode::ElementWise).unwrap());
        let d2 = Arc::new(LogicalNode::displacement(a, c, BroadcastMode::ElementWise).unwrap());
        let angle = LogicalNode::angle(d1, d2, BroadcastMode::ElementWise).unwrap();
        let fa = args(&angle);
        assert_eq!(fa.len(), 1);
        assert!(matches!(fa[0].args[0], Arg::Vector { .. }));
        assert!(matches!(fa[0].args[1], Arg::Vector { .. }));
    }

    #[test]
    fn test_args_flatten_suffix() {
        let input = Arc::new(LogicalNode::input("pose", 1, 2, None).unwrap());
        let flat = LogicalNode::flatten(input, false);
        let fa = args(&flat);
        assert_eq!(fa.len(), 2);
        assert_eq!(fa[0].suffix, Some(".x"));
        assert_eq!(fa[1].suffix, Some(".y"));
    }

    #[test]
    fn test_format_name_basic() {
        let fa = FeatureArgs {
            args: vec![Arg::Vector {
                from: Box::new(Arg::Point {
                    source: "pose".into(),
                    index: "0".into(),
                    tokens: Vec::new(),
                }),
                to: Box::new(Arg::Point {
                    source: "pose".into(),
                    index: "1".into(),
                    tokens: Vec::new(),
                }),
            }],
            suffix: None,
        };
        assert_eq!(format_name("distance", &fa), "distance(<pose.0, pose.1>)");
    }

    #[test]
    fn test_format_name_with_suffix() {
        let fa = FeatureArgs {
            args: vec![Arg::Vector {
                from: Box::new(Arg::Point {
                    source: "a".into(),
                    index: "0".into(),
                    tokens: Vec::new(),
                }),
                to: Box::new(Arg::Point {
                    source: "b".into(),
                    index: "0".into(),
                    tokens: Vec::new(),
                }),
            }],
            suffix: Some(".dx"),
        };
        assert_eq!(format_name("vel", &fa), "vel(<a.0, b.0>).dx");
    }

    #[test]
    fn test_format_name_display_truncation() {
        let fa = FeatureArgs {
            args: vec![
                Arg::Point {
                    source: "a".into(),
                    index: "0".into(),
                    tokens: Vec::new(),
                },
                Arg::Point {
                    source: "a".into(),
                    index: "1".into(),
                    tokens: Vec::new(),
                },
                Arg::Point {
                    source: "a".into(),
                    index: "2".into(),
                    tokens: Vec::new(),
                },
                Arg::Point {
                    source: "a".into(),
                    index: "3".into(),
                    tokens: Vec::new(),
                },
                Arg::Point {
                    source: "a".into(),
                    index: "4".into(),
                    tokens: Vec::new(),
                },
            ],
            suffix: None,
        };
        assert_eq!(
            format_name_display("name", &fa, 4),
            "name(a.0, a.1, a.2, +2 more)"
        );
        assert_eq!(
            format_name_display("name", &fa, 5),
            "name(a.0, a.1, a.2, a.3, a.4)"
        );
    }

    #[test]
    fn test_named_velocity_pattern() {
        let input = Arc::new(LogicalNode::input("pose", 2, 2, None).unwrap());
        let shifted = Arc::new(
            LogicalNode::shift(Arc::clone(&input), vec![-1], BroadcastMode::ElementWise).unwrap(),
        );
        let disp = Arc::new(
            LogicalNode::displacement(shifted, input, BroadcastMode::ElementWise).unwrap(),
        );
        let td = Arc::new(LogicalNode::time_delta(Arc::clone(&disp)));
        let divided = Arc::new(
            LogicalNode::binary_op(OpType::Div, disp, td, BroadcastMode::ElementWise).unwrap(),
        );
        let finalized = Arc::new(LogicalNode::finalize_shift(
            divided,
            crate::primitives::FillMode::Edge,
        ));
        let named = LogicalNode::Named {
            parent: finalized,
            name: "velocity".to_string(),
        };

        assert_eq!(
            names(&named),
            vec!["velocity(pose.0.dt(1))", "velocity(pose.1.dt(1))"]
        );
    }

    #[test]
    fn test_named_speed_transparent_through_velocity() {
        let input = Arc::new(LogicalNode::input("pose", 1, 2, None).unwrap());
        let shifted = Arc::new(
            LogicalNode::shift(Arc::clone(&input), vec![-1], BroadcastMode::ElementWise).unwrap(),
        );
        let disp = Arc::new(
            LogicalNode::displacement(shifted, input, BroadcastMode::ElementWise).unwrap(),
        );
        let td = Arc::new(LogicalNode::time_delta(Arc::clone(&disp)));
        let divided = Arc::new(
            LogicalNode::binary_op(OpType::Div, disp, td, BroadcastMode::ElementWise).unwrap(),
        );
        let finalized = Arc::new(LogicalNode::finalize_shift(
            divided,
            crate::primitives::FillMode::Edge,
        ));
        let velocity = Arc::new(LogicalNode::Named {
            parent: finalized,
            name: "velocity".to_string(),
        });
        let mag = Arc::new(LogicalNode::magnitude(velocity));
        let speed = LogicalNode::Named {
            parent: mag,
            name: "speed".to_string(),
        };

        assert_eq!(names(&speed), vec!["speed(pose.0.dt(1))"]);
    }

    // =====================================================================
    // format_name_display edge cases
    // =====================================================================

    fn make_feature_args(n: usize) -> FeatureArgs {
        FeatureArgs {
            args: (0..n)
                .map(|i| Arg::Point {
                    source: "a".into(),
                    index: i.to_string(),
                    tokens: Vec::new(),
                })
                .collect(),
            suffix: None,
        }
    }

    #[test]
    fn test_format_name_display_max_args_zero() {
        let fa = make_feature_args(3);
        assert_eq!(format_name_display("name", &fa, 0), "name");
    }

    #[test]
    fn test_format_name_display_max_args_zero_with_suffix() {
        let fa = FeatureArgs {
            args: vec![Arg::Point {
                source: "a".into(),
                index: "0".into(),
                tokens: Vec::new(),
            }],
            suffix: Some(".x"),
        };
        assert_eq!(format_name_display("name", &fa, 0), "name.x");
    }

    #[test]
    fn test_format_name_display_max_args_one_single_arg() {
        let fa = make_feature_args(1);
        assert_eq!(format_name_display("name", &fa, 1), "name(a.0)");
    }

    #[test]
    fn test_format_name_display_max_args_one_multiple_args() {
        let fa = make_feature_args(5);
        assert_eq!(format_name_display("name", &fa, 1), "name(5 inputs)");
    }

    #[test]
    fn test_format_name_display_max_args_two_fits() {
        let fa = make_feature_args(2);
        assert_eq!(format_name_display("name", &fa, 2), "name(a.0, a.1)");
    }

    #[test]
    fn test_format_name_display_max_args_two_overflows() {
        let fa = make_feature_args(5);
        assert_eq!(format_name_display("name", &fa, 2), "name(a.0, +4 more)");
    }

    // =====================================================================
    // Reduce display edge cases
    // =====================================================================

    #[test]
    fn test_reduce_max_reduce_args_zero() {
        let input = Arc::new(LogicalNode::input("a", 3, 2, None).unwrap());
        let mag = Arc::new(LogicalNode::magnitude(input));
        let red = LogicalNode::reduce(mag, ReduceOp::Mean);
        let result = derive_names(&red, 4, 0).unwrap();
        assert_eq!(result, vec!["mean"]);
    }

    #[test]
    fn test_reduce_max_reduce_args_one_single_parent() {
        let input = Arc::new(LogicalNode::input("a", 1, 2, None).unwrap());
        let mag = Arc::new(LogicalNode::magnitude(input));
        let red = LogicalNode::reduce(mag, ReduceOp::Mean);
        let result = derive_names(&red, 4, 1).unwrap();
        assert_eq!(result, vec!["mean(magnitude(a.0))"]);
    }

    #[test]
    fn test_reduce_max_reduce_args_one_multiple_parents() {
        let input = Arc::new(LogicalNode::input("a", 5, 2, None).unwrap());
        let mag = Arc::new(LogicalNode::magnitude(input));
        let red = LogicalNode::reduce(mag, ReduceOp::Mean);
        let result = derive_names(&red, 4, 1).unwrap();
        assert_eq!(result, vec!["mean(5 inputs)"]);
    }

    #[test]
    fn test_reduce_max_reduce_args_two_overflows() {
        let input = Arc::new(LogicalNode::input("a", 5, 2, None).unwrap());
        let mag = Arc::new(LogicalNode::magnitude(input));
        let red = LogicalNode::reduce(mag, ReduceOp::Mean);
        let result = derive_names(&red, 4, 2).unwrap();
        assert_eq!(result, vec!["mean(magnitude(a.0), +4 more)"]);
    }

    // =====================================================================
    // Geometric ops between an expression and a shift of itself
    // =====================================================================

    #[test]
    fn test_angle_between_a_vector_and_its_shift_keeps_both_operands() {
        let input = Arc::new(LogicalNode::input("pose", 2, 2, None).unwrap());
        let from = Arc::new(LogicalNode::select(input.clone(), vec![0]).unwrap());
        let to = Arc::new(LogicalNode::select(input.clone(), vec![1]).unwrap());
        let direction =
            Arc::new(LogicalNode::displacement(from, to, BroadcastMode::ElementWise).unwrap());
        let shifted = Arc::new(
            LogicalNode::shift(direction.clone(), vec![-5], BroadcastMode::ElementWise).unwrap(),
        );
        let angle =
            Arc::new(LogicalNode::angle(shifted, direction, BroadcastMode::ElementWise).unwrap());
        let named = Arc::new(LogicalNode::Named {
            parent: Arc::new(LogicalNode::finalize_shift(
                angle,
                crate::primitives::FillMode::Edge,
            )),
            name: "angular_change".to_string(),
        });

        let result = names(&named);
        assert_eq!(
            result,
            vec!["angular_change(<pose.0.t(-5), pose.1.t(-5)>, <pose.0, pose.1>)"]
        );
    }

    #[test]
    fn test_divide_dt_preserves_vector_args() {
        let input = Arc::new(LogicalNode::input("pose", 2, 2, None).unwrap());
        let from = Arc::new(LogicalNode::select(input.clone(), vec![0]).unwrap());
        let to = Arc::new(LogicalNode::select(input.clone(), vec![1]).unwrap());
        let direction =
            Arc::new(LogicalNode::displacement(from, to, BroadcastMode::ElementWise).unwrap());
        let shifted = Arc::new(
            LogicalNode::shift(direction.clone(), vec![-5], BroadcastMode::ElementWise).unwrap(),
        );
        let angle =
            Arc::new(LogicalNode::angle(shifted, direction, BroadcastMode::ElementWise).unwrap());
        let td = Arc::new(LogicalNode::time_delta(Arc::clone(&angle)));
        let divided = Arc::new(
            LogicalNode::binary_op(OpType::Div, angle, td, BroadcastMode::ElementWise).unwrap(),
        );
        let named = Arc::new(LogicalNode::Named {
            parent: Arc::new(LogicalNode::finalize_shift(
                divided,
                crate::primitives::FillMode::Edge,
            )),
            name: "angular_velocity".to_string(),
        });

        let result = names(&named);
        assert_eq!(
            result,
            vec!["angular_velocity(<pose.0.dt(5), pose.1.dt(5)>)"]
        );
    }

    #[test]
    fn test_angle_different_vectors_falls_back() {
        let input = Arc::new(LogicalNode::input("pose", 4, 2, None).unwrap());
        let a_from = Arc::new(LogicalNode::select(input.clone(), vec![0]).unwrap());
        let a_to = Arc::new(LogicalNode::select(input.clone(), vec![1]).unwrap());
        let b_from = Arc::new(LogicalNode::select(input.clone(), vec![2]).unwrap());
        let b_to = Arc::new(LogicalNode::select(input.clone(), vec![3]).unwrap());
        let vec_a =
            Arc::new(LogicalNode::displacement(a_from, a_to, BroadcastMode::ElementWise).unwrap());
        let vec_b =
            Arc::new(LogicalNode::displacement(b_from, b_to, BroadcastMode::ElementWise).unwrap());
        let angle = LogicalNode::angle(vec_a, vec_b, BroadcastMode::ElementWise).unwrap();

        let fa = args(&angle);
        assert!(fa[0].args.len() > 1);
    }

    #[test]
    fn both_name_walks_agree_on_feature_count_for_every_layout_node() {
        use crate::logical::ReduceOp;
        use crate::primitives::BroadcastMode;
        use std::collections::HashMap;
        use std::sync::Arc;

        let pose = Arc::new(LogicalNode::input("pose", 3, 2, None).unwrap());
        let q = Arc::new(LogicalNode::input("q", 3, 2, None).unwrap());
        let flat = Arc::new(LogicalNode::flatten(Arc::clone(&pose), false));

        let cases: Vec<Arc<LogicalNode>> = vec![
            Arc::new(
                LogicalNode::shift(Arc::clone(&pose), vec![-1, -2], BroadcastMode::Cross).unwrap(),
            ),
            Arc::new(
                LogicalNode::shift(
                    Arc::clone(&pose),
                    vec![-1, -2, -3],
                    BroadcastMode::ElementWise,
                )
                .unwrap(),
            ),
            Arc::new(
                LogicalNode::shift(Arc::clone(&pose), vec![-4], BroadcastMode::Cross).unwrap(),
            ),
            Arc::new(LogicalNode::select(Arc::clone(&pose), vec![2, 0]).unwrap()),
            Arc::clone(&flat),
            Arc::new(LogicalNode::reduce(Arc::clone(&flat), ReduceOp::Sum)),
            Arc::new(LogicalNode::displacement(pose, q, BroadcastMode::Cross).unwrap()),
        ];

        let ctx = DerivationContext {
            cache_args_map: HashMap::new(),
            cache_name_map: HashMap::new(),
            cache_bodies: HashMap::new(),
            max_args: 8,
            max_reduce_args: 8,
        };
        for node in cases {
            let args = derive_arguments(&node, &ctx).expect("arguments");
            let names = derive_inner(&node, &ctx, Some(0)).expect("names");
            assert_eq!(
                args.len(),
                names.len(),
                "the two walks disagree on how many features {node:?} has",
            );
            assert_eq!(
                args.len(),
                node.cardinality(),
                "both walks must agree with cardinality() for {node:?}",
            );
        }
    }
}
