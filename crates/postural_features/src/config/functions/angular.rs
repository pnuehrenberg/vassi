//! Angular functions: angle, alignment, angular_change, angular_velocity, angular_speed.

use crate::common;
use crate::config::callable::{ConfigModule, config_function};
use crate::config::dispatch::PairwiseFn;

// =========================================================================
// angle
// =========================================================================

config_function!(
    Angle,
    "angle",
    ConfigModule::Common,
    params = ["left", "right"],
    keyword_only = ["cross"],
    |interp, call| interp.call_pairwise_fn(
        call,
        "angle()",
        &["left", "right"],
        PairwiseFn::Direction(common::angle),
    )
);

// =========================================================================
// alignment
// =========================================================================

config_function!(
    Alignment,
    "alignment",
    ConfigModule::Common,
    params = ["left", "right"],
    keyword_only = ["cross"],
    |interp, call| interp.call_pairwise_fn(
        call,
        "alignment()",
        &["left", "right"],
        PairwiseFn::Direction(common::alignment),
    )
);

// =========================================================================
// angular_change
// =========================================================================

config_function!(
    AngularChange,
    "angular_change",
    ConfigModule::Common,
    params = ["direction"],
    keyword_only = ["windows", "fill", "cross"],
    |interp, call| interp.call_angular_fn(call, "angular_change()", common::angular_change)
);

// =========================================================================
// angular_velocity
// =========================================================================

config_function!(
    AngularVelocity,
    "angular_velocity",
    ConfigModule::Common,
    params = ["direction"],
    keyword_only = ["windows", "fill", "cross"],
    |interp, call| interp.call_angular_fn(call, "angular_velocity()", common::angular_velocity)
);

// =========================================================================
// angular_speed
// =========================================================================

config_function!(
    AngularSpeed,
    "angular_speed",
    ConfigModule::Common,
    params = ["direction"],
    keyword_only = ["windows", "fill", "cross"],
    |interp, call| interp.call_angular_fn(call, "angular_speed()", common::angular_speed)
);
