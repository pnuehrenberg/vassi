use crate::error::{Error, Result};
use crate::utils;

// ---------------------------------------------------------------------------
// TimestampTransform
// ---------------------------------------------------------------------------

/// A linear timestamp transformation: new_t = (old_t - offset) * scale
///
/// This is used to lazily transform timestamps without allocating new arrays.
/// Common use case: mapping timestamps from `[start, start+step, ...]` to `[0, 1, 2, ...]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TimestampTransform {
    pub offset: f64,
    pub scale: f64,
}

impl TimestampTransform {
    /// Create a new transform with explicit offset and scale.
    pub fn new(offset: f64, scale: f64) -> Self {
        Self { offset, scale }
    }

    /// Create the identity transform (no change to values).
    pub fn identity() -> Self {
        Self {
            offset: 0.0,
            scale: 1.0,
        }
    }

    /// Create a grid transform: `(t - start) / timestep`.
    ///
    /// Maps timestamps from `[start, start+step, start+2*step, ...]` to `[0, 1, 2, ...]`.
    pub fn grid(start: f64, timestep: f64) -> Self {
        Self {
            offset: start,
            scale: 1.0 / timestep,
        }
    }

    /// Apply the transform to a timestamp: `(t - offset) * scale`.
    pub fn apply(&self, t: f64) -> f64 {
        (t - self.offset) * self.scale
    }

    /// Apply the inverse transform: `t' / scale + offset`.
    pub fn apply_inverse(&self, t: f64) -> f64 {
        t / self.scale + self.offset
    }

    /// Compose transforms: `self.then(other)` applies self first, then other.
    ///
    /// For T1: `(t - o1) * s1` then T2: `(t' - o2) * s2`:
    /// - Combined: `((t - o1) * s1 - o2) * s2 = (t - o1 - o2/s1) * (s1 * s2)`
    /// - new_offset = o1 + o2 / s1
    /// - new_scale = s1 * s2
    pub fn then(&self, other: &TimestampTransform) -> TimestampTransform {
        TimestampTransform {
            offset: self.offset + other.offset / self.scale,
            scale: self.scale * other.scale,
        }
    }
}

// ---------------------------------------------------------------------------
// Timestep
// ---------------------------------------------------------------------------

/// Timestep value, either integer or floating-point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Timestep {
    Integer(i64),
    Float(f64),
}

impl Timestep {
    /// Convert to f64 regardless of variant.
    pub fn as_f64(&self) -> f64 {
        match self {
            Timestep::Integer(v) => *v as f64,
            Timestep::Float(v) => *v,
        }
    }

    /// The timestep, with a whole `Float` as an `Integer`, or
    /// [`Error::TimestepNotPositive`] where it is not positive and finite.
    pub(crate) fn validated(self) -> Result<Timestep> {
        let timestep = self.as_f64();
        if !utils::is_positive_and_finite(timestep) {
            return Err(Error::TimestepNotPositive { timestep });
        }
        Ok(match self {
            Timestep::Integer(_) => self,
            Timestep::Float(value) => Timestep::from_f64(value, 0.0),
        })
    }

    /// An `Integer` for a value within `tolerance` of a non-zero whole number in its
    /// range, a `Float` otherwise.
    fn from_f64(value: f64, tolerance: f64) -> Timestep {
        let rounded = value.round();
        let is_in_range = rounded != 0.0 && rounded.abs() < i64::MAX as f64;
        if is_in_range && utils::is_whole(value, tolerance) {
            Timestep::Integer(rounded as i64)
        } else {
            Timestep::Float(value)
        }
    }

    /// The timestep after a [`TimestampTransform`] with `scale`: the product, as an
    /// `Integer` where it is whole within 1e-9.
    ///
    /// The tolerance is tighter than for grid positions: an error in the
    /// spacing grows with the row index.
    pub fn scaled(&self, scale: f64) -> Timestep {
        Timestep::from_f64(self.as_f64() * scale, 1e-9)
    }

    /// The timestep before a [`TimestampTransform`] with `scale`: the quotient, as an
    /// `Integer` where only float rounding keeps it from a whole number. Rows are placed
    /// at multiples of the result.
    pub fn unscaled(&self, scale: f64) -> Timestep {
        let value = self.as_f64() * (1.0 / scale);
        Timestep::from_f64(value, utils::float_rounding(value))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timestamp_transform_identity() {
        let t = TimestampTransform::identity();
        assert_eq!(t.apply(5.0), 5.0);
    }

    #[test]
    fn timestamp_transform_grid() {
        let t = TimestampTransform::grid(10.0, 2.0);
        assert!((t.apply(10.0) - 0.0).abs() < 1e-10);
        assert!((t.apply(12.0) - 1.0).abs() < 1e-10);
        assert!((t.apply(14.0) - 2.0).abs() < 1e-10);
    }

    #[test]
    fn timestamp_transform_inverse() {
        let t = TimestampTransform::new(1.0, 2.0);
        let val = 5.0;
        let transformed = t.apply(val);
        let recovered = t.apply_inverse(transformed);
        assert!((recovered - val).abs() < 1e-10);
    }

    #[test]
    fn timestamp_transform_compose() {
        let t1 = TimestampTransform::new(1.0, 2.0);
        let t2 = TimestampTransform::new(0.0, 0.5);
        let composed = t1.then(&t2);
        let val = 5.0;
        let expected = t2.apply(t1.apply(val));
        assert!((composed.apply(val) - expected).abs() < 1e-10);
    }

    #[test]
    fn timestep_as_f64() {
        assert_eq!(Timestep::Integer(3).as_f64(), 3.0);
        assert_eq!(Timestep::Float(0.5).as_f64(), 0.5);
    }

    #[test]
    fn a_validated_whole_float_is_an_integer() {
        for (value, expected) in [
            (Timestep::Float(1.0), Timestep::Integer(1)),
            (Timestep::Float(40.0), Timestep::Integer(40)),
            (Timestep::Integer(2), Timestep::Integer(2)),
            (Timestep::Float(0.5), Timestep::Float(0.5)),
            (Timestep::Float(1.0 + 1e-9), Timestep::Float(1.0 + 1e-9)),
            (Timestep::Float(1e20), Timestep::Float(1e20)),
            // Rounding this integer to a float changes it.
            (
                Timestep::Integer((1 << 53) + 1),
                Timestep::Integer((1 << 53) + 1),
            ),
        ] {
            assert_eq!(value.validated(), Ok(expected));
        }
    }

    #[test]
    fn timestep_scaled_normalizes_whole_numbers() {
        assert_eq!(Timestep::Float(0.5).scaled(2.0), Timestep::Integer(1));
        assert_eq!(
            Timestep::Integer(49).scaled(1.0 / 49.0),
            Timestep::Integer(1)
        );
        assert_eq!(Timestep::Integer(1).scaled(0.5), Timestep::Float(0.5));
        assert_eq!(Timestep::Integer(1).scaled(1e-10), Timestep::Float(1e-10));
    }

    #[test]
    fn timestep_unscaled_removes_float_rounding_only() {
        for step in 1..10_000 {
            let scale = 1.0 / step as f64;
            assert_eq!(
                Timestep::Integer(1).unscaled(scale),
                Timestep::Integer(step)
            );
        }
        let close = 1.0 + 5e-10;
        let Timestep::Float(unscaled) = Timestep::Integer(1).unscaled(1.0 / close) else {
            panic!("rounded to a whole number");
        };
        assert!((unscaled - close).abs() < 1e-15);
    }
}
