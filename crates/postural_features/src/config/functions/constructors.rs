//! Constructor functions: the source constructors, Layout, concatenate, cached_*.

use crate::config::callable::{ConfigModule, config_function};
use crate::config::types::*;
use crate::logical::CacheReferencer;

// =========================================================================
// Source constructors
// =========================================================================

config_function!(
    ConstructPoint,
    "Point",
    ConfigModule::Temporal,
    params = ["name", "cardinality"],
    |interp, call| interp.construct_source(call, "Point", GeomKind::Point, DimKind::Temporal)
);

config_function!(
    ConstructVector,
    "Vector",
    ConfigModule::Temporal,
    params = ["name", "cardinality"],
    |interp, call| interp.construct_source(call, "Vector", GeomKind::Vector, DimKind::Temporal)
);

config_function!(
    ConstructScalar,
    "Scalar",
    ConfigModule::Temporal,
    params = ["name", "cardinality"],
    |interp, call| interp.construct_source(call, "Scalar", GeomKind::Scalar, DimKind::Temporal)
);

config_function!(
    ConstructStaticPoint,
    "StaticPoint",
    ConfigModule::Static,
    params = ["name", "cardinality"],
    |interp, call| interp.construct_source(call, "StaticPoint", GeomKind::Point, DimKind::Static)
);

config_function!(
    ConstructStaticVector,
    "StaticVector",
    ConfigModule::Static,
    params = ["name", "cardinality"],
    |interp, call| interp.construct_source(call, "StaticVector", GeomKind::Vector, DimKind::Static)
);

config_function!(
    ConstructStaticScalar,
    "StaticScalar",
    ConfigModule::Static,
    params = ["name", "cardinality"],
    |interp, call| interp.construct_source(call, "StaticScalar", GeomKind::Scalar, DimKind::Static)
);

// =========================================================================
// Layout constructor
// =========================================================================

config_function!(
    ConstructLayout,
    "Layout",
    ConfigModule::Root,
    |interp, call| interp.construct_layout(call)
);

// =========================================================================
// concatenate
// =========================================================================

config_function!(
    Concatenate,
    "concatenate",
    ConfigModule::Root,
    params = ["items"],
    |interp, call| interp.call_concatenate(call)
);

// =========================================================================
// Cache referencers
// =========================================================================

config_function!(
    CachedPoint,
    "cached_point",
    ConfigModule::Temporal,
    params = ["name", "cardinality"],
    |interp, call| interp.call_cached(call, CacheReferencer::Point)
);

config_function!(
    CachedVector,
    "cached_vector",
    ConfigModule::Temporal,
    params = ["name", "cardinality"],
    |interp, call| interp.call_cached(call, CacheReferencer::Vector)
);

config_function!(
    CachedScalar,
    "cached_scalar",
    ConfigModule::Temporal,
    params = ["name", "cardinality"],
    |interp, call| interp.call_cached(call, CacheReferencer::Scalar)
);

config_function!(
    CachedStaticPoint,
    "cached_static_point",
    ConfigModule::Static,
    params = ["name", "cardinality"],
    |interp, call| interp.call_cached(call, CacheReferencer::StaticPoint)
);

config_function!(
    CachedStaticVector,
    "cached_static_vector",
    ConfigModule::Static,
    params = ["name", "cardinality"],
    |interp, call| interp.call_cached(call, CacheReferencer::StaticVector)
);

config_function!(
    CachedStaticScalar,
    "cached_static_scalar",
    ConfigModule::Static,
    params = ["name", "cardinality"],
    |interp, call| interp.call_cached(call, CacheReferencer::StaticScalar)
);
