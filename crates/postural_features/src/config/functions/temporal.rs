//! Temporal functions: velocity, speed.

use crate::common;
use crate::config::callable::{ConfigModule, config_function};
use crate::config::types::*;

// =========================================================================
// velocity
// =========================================================================

config_function!(
    Velocity,
    "velocity",
    ConfigModule::Common,
    params = ["point"],
    keyword_only = ["windows", "fill", "cross"],
    |interp, call| {
        interp.call_temporal_point_fn(call, "velocity()", GeomKind::Vector, |p, s, f, m| {
            common::velocity(p, s, f, m).map(|r| r.n())
        })
    }
);

// =========================================================================
// speed
// =========================================================================

config_function!(
    Speed,
    "speed",
    ConfigModule::Common,
    params = ["point"],
    keyword_only = ["windows", "fill", "cross"],
    |interp, call| {
        interp.call_temporal_point_fn(call, "speed()", GeomKind::Scalar, |p, s, f, m| {
            common::speed(p, s, f, m).map(|r| r.n())
        })
    }
);
