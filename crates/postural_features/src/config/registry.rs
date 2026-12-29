//! The functions, methods and properties a config file can use.

use std::collections::HashMap;
use std::sync::LazyLock;

use super::builtins::Builtin;
use super::callable::{ConfigFunction, ConfigMethod, ConfigModule, ConfigProperty, ReceiverKind};
use super::functions;
use super::methods;

static FUNCTIONS: LazyLock<HashMap<&'static str, &'static dyn ConfigFunction>> =
    LazyLock::new(|| {
        let entries: &[&dyn ConfigFunction] = &[
            // source constructors
            &functions::ConstructPoint,
            &functions::ConstructVector,
            &functions::ConstructScalar,
            &functions::ConstructStaticPoint,
            &functions::ConstructStaticVector,
            &functions::ConstructStaticScalar,
            // cache referencers, one per source constructor
            &functions::CachedPoint,
            &functions::CachedVector,
            &functions::CachedScalar,
            &functions::CachedStaticPoint,
            &functions::CachedStaticVector,
            &functions::CachedStaticScalar,
            // other constructors
            &functions::ConstructLayout,
            &functions::Concatenate,
            // spatial
            &functions::Distance,
            &functions::Segment,
            &functions::SegmentDistance,
            // temporal
            &functions::Velocity,
            &functions::Speed,
            // angular
            &functions::Angle,
            &functions::Alignment,
            &functions::AngularChange,
            &functions::AngularVelocity,
            &functions::AngularSpeed,
            // gradient
            &functions::Gradient,
            // projection
            &functions::ClampedProjection,
            &functions::ProjectedVelocity,
            &functions::TargetAngles,
        ];
        entries.iter().map(|f| (f.name(), *f)).collect()
    });

static METHODS: LazyLock<HashMap<(ReceiverKind, &'static str), &'static dyn ConfigMethod>> =
    LazyLock::new(|| {
        let entries: &[&dyn ConfigMethod] = &[
            // universal (Expr)
            &methods::Define,
            &methods::Cache,
            &methods::Compile,
            // point (Expr)
            &methods::Select,
            &methods::Shift,
            &methods::To,
            &methods::Flatten,
            &methods::FinalizeShift,
            // vector (Expr)
            &methods::Magnitude,
            &methods::MethodAngle,
            &methods::MethodAlignment,
            &methods::Project,
            &methods::ProjectScalar,
            &methods::ProjectComponents,
            &methods::Reject,
            // arithmetic (Expr)
            &methods::Add,
            &methods::Subtract,
            &methods::Multiply,
            &methods::Divide,
            &methods::Absolute,
            &methods::FillNonFinite,
            &methods::DivideDt,
            // reduction (Expr)
            &methods::Min,
            &methods::Max,
            &methods::Mean,
            &methods::Sum,
            &methods::ConcatenateBinary,
            // segment
            &methods::SegDirection,
            &methods::SegMagnitude,
            &methods::SegDefine,
            &methods::SegCompile,
            // layout
            &methods::LayoutEntry,
            &methods::LayoutGet,
        ];
        entries
            .iter()
            .map(|m| ((m.receiver_kind(), m.name()), *m))
            .collect()
    });

static PROPERTIES: LazyLock<HashMap<(ReceiverKind, &'static str), &'static dyn ConfigProperty>> =
    LazyLock::new(|| {
        let entries: &[&dyn ConfigProperty] = &[
            // universal (Expr)
            &methods::ExprCardinality,
            // segment
            &methods::SegOrigin,
            &methods::SegTarget,
            &methods::SegCardinality,
            // layout
            &methods::LayoutCardinality,
            &methods::LayoutEntryNames,
        ];
        entries
            .iter()
            .map(|p| ((p.receiver_kind(), p.name()), *p))
            .collect()
    });

pub(crate) fn lookup_function(name: &str) -> Option<&'static dyn ConfigFunction> {
    FUNCTIONS.get(name).copied()
}

pub(crate) fn lookup_method(kind: ReceiverKind, name: &str) -> Option<&'static dyn ConfigMethod> {
    METHODS.get(&(kind, name)).copied()
}

pub(crate) fn lookup_property(
    kind: ReceiverKind,
    name: &str,
) -> Option<&'static dyn ConfigProperty> {
    PROPERTIES.get(&(kind, name)).copied()
}

/// The modules a config can import from, with their names.
pub(crate) fn allowed_imports() -> Vec<(String, Vec<&'static str>)> {
    let mut by_module: HashMap<ConfigModule, Vec<&'static str>> = HashMap::new();

    for func in FUNCTIONS.values() {
        by_module
            .entry(func.module())
            .or_default()
            .push(func.name());
    }

    let mut imports: Vec<(String, Vec<&'static str>)> = by_module
        .into_iter()
        .map(|(module, mut names)| {
            names.sort_unstable();
            (module.path(), names)
        })
        .collect();
    imports.sort_unstable();
    imports
}

/// Whether a name is reserved: a name to import or a builtin.
pub(crate) fn is_builtin_name(name: &str) -> bool {
    FUNCTIONS.contains_key(name) || Builtin::from_name(name).is_some()
}

/// Functions as (name, module_path).
#[cfg(feature = "python")]
pub(crate) fn iter_function_names() -> Vec<(&'static str, String)> {
    FUNCTIONS
        .values()
        .map(|f| (f.name(), f.module().path()))
        .collect()
}

/// Methods as (receiver_kind, method_name).
#[cfg(feature = "python")]
pub(crate) fn iter_method_names() -> Vec<(&'static str, &'static str)> {
    METHODS
        .keys()
        .map(|(kind, name)| (kind.as_str(), *name))
        .collect()
}

/// Properties as (receiver_kind, property_name).
#[cfg(feature = "python")]
pub(crate) fn iter_property_names() -> Vec<(&'static str, &'static str)> {
    PROPERTIES
        .keys()
        .map(|(kind, name)| (kind.as_str(), *name))
        .collect()
}

/// Functions as (name, module_path, positional_params).
#[cfg(feature = "python")]
pub(crate) fn iter_function_params() -> Vec<(&'static str, String, Vec<&'static str>)> {
    FUNCTIONS
        .values()
        .map(|f| (f.name(), f.module().path(), f.positional_params().to_vec()))
        .collect()
}

/// Methods as (receiver_kind, method_name, positional_params).
#[cfg(feature = "python")]
pub(crate) fn iter_method_params() -> Vec<(&'static str, &'static str, Vec<&'static str>)> {
    METHODS
        .values()
        .map(|m| {
            (
                m.receiver_kind().as_str(),
                m.name(),
                m.positional_params().to_vec(),
            )
        })
        .collect()
}

/// Functions as (name, module_path, keyword_only_params).
#[cfg(feature = "python")]
pub(crate) fn iter_function_keywords() -> Vec<(&'static str, String, Vec<&'static str>)> {
    FUNCTIONS
        .values()
        .map(|f| {
            (
                f.name(),
                f.module().path(),
                f.keyword_only_params().to_vec(),
            )
        })
        .collect()
}

/// Methods as (receiver_kind, method_name, keyword_only_params).
#[cfg(feature = "python")]
pub(crate) fn iter_method_keywords() -> Vec<(&'static str, &'static str, Vec<&'static str>)> {
    METHODS
        .values()
        .map(|m| {
            (
                m.receiver_kind().as_str(),
                m.name(),
                m.keyword_only_params().to_vec(),
            )
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn methods_and_properties_have_no_key_overlap() {
        // A name registered as both would hide one of the two.
        let overlap: Vec<(ReceiverKind, &str)> = METHODS
            .keys()
            .filter(|key| PROPERTIES.contains_key(key))
            .copied()
            .collect();
        assert!(
            overlap.is_empty(),
            "(kind, name) registered as both method and property: {overlap:?}"
        );
    }

    #[test]
    fn allowed_imports_lists_the_four_modules() {
        let modules: Vec<String> = allowed_imports().into_iter().map(|(m, _)| m).collect();
        assert_eq!(
            modules,
            [
                "vassi.postural_features",
                "vassi.postural_features.common",
                "vassi.postural_features.expressions.static",
                "vassi.postural_features.expressions.temporal",
            ]
        );
    }
}
