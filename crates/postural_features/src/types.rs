//! The type parameters of an expression: geometry, shift state and dimensionality.

pub trait GeometricType: Clone + Copy + std::fmt::Debug {}

/// Coordinates, two values per feature.
#[derive(Clone, Copy, Debug, Default)]
pub struct Point;

/// A direction with a length, two values per feature.
#[derive(Clone, Copy, Debug, Default)]
pub struct Vector;

/// One value per feature.
#[derive(Clone, Copy, Debug, Default)]
pub struct Scalar;

impl GeometricType for Point {}
impl GeometricType for Vector {}
impl GeometricType for Scalar {}

// ============================================================================
// Shift State Types
// ============================================================================

/// Whether an expression reads other timestamps, which `divide_dt()` needs.
pub trait ShiftState: Clone + Copy + std::fmt::Debug {}

/// No shift, or none that `finalize_shift()` has not closed.
#[derive(Clone, Copy, Debug, Default)]
pub struct Unshifted;

/// At least one shift that is not closed.
#[derive(Clone, Copy, Debug, Default)]
pub struct HasShift;

impl ShiftState for Unshifted {}
impl ShiftState for HasShift {}

/// The shift state of two operands: shifted if one of them is.
pub trait CombineShift<Other: ShiftState>: ShiftState {
    type Output: ShiftState;
}

impl CombineShift<Unshifted> for Unshifted {
    type Output = Unshifted;
}
impl CombineShift<HasShift> for Unshifted {
    type Output = HasShift;
}
impl CombineShift<Unshifted> for HasShift {
    type Output = HasShift;
}
impl CombineShift<HasShift> for HasShift {
    type Output = HasShift;
}

// ============================================================================
// Dimensionality Types
// ============================================================================

/// Whether an expression varies over time.
pub trait Dimensionality: Clone + Copy + std::fmt::Debug + Default {}

/// It varies over time.
#[derive(Clone, Copy, Debug, Default)]
pub struct Temporal;

/// It has the same value at every timestamp.
#[derive(Clone, Copy, Debug, Default)]
pub struct Static;

impl Dimensionality for Temporal {}
impl Dimensionality for Static {}

/// The dimensionality of two operands: static if both are.
pub trait CombineDim<Other: Dimensionality>: Dimensionality {
    type Output: Dimensionality;
}

impl CombineDim<Static> for Static {
    type Output = Static;
}

impl CombineDim<Temporal> for Static {
    type Output = Temporal;
}

impl CombineDim<Static> for Temporal {
    type Output = Temporal;
}

impl CombineDim<Temporal> for Temporal {
    type Output = Temporal;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_point_is_geometric_type() {
        fn assert_geometric<T: GeometricType>() {}
        assert_geometric::<Point>();
    }

    #[test]
    fn test_vector_is_geometric_type() {
        fn assert_geometric<T: GeometricType>() {}
        assert_geometric::<Vector>();
    }

    #[test]
    fn test_scalar_is_geometric_type() {
        fn assert_geometric<T: GeometricType>() {}
        assert_geometric::<Scalar>();
    }

    #[test]
    fn test_types_are_zst() {
        assert_eq!(std::mem::size_of::<Point>(), 0);
        assert_eq!(std::mem::size_of::<Vector>(), 0);
        assert_eq!(std::mem::size_of::<Scalar>(), 0);
    }

    #[test]
    fn test_unshifted_is_shift_state() {
        fn assert_shift_state<T: ShiftState>() {}
        assert_shift_state::<Unshifted>();
    }

    #[test]
    fn test_has_shift_is_shift_state() {
        fn assert_shift_state<T: ShiftState>() {}
        assert_shift_state::<HasShift>();
    }

    #[test]
    fn test_shift_state_types_are_zst() {
        assert_eq!(std::mem::size_of::<Unshifted>(), 0);
        assert_eq!(std::mem::size_of::<HasShift>(), 0);
    }

    #[test]
    fn test_combine_shift_logic() {
        fn assert_output<S1: CombineShift<S2>, S2: ShiftState>() {}
        assert_output::<Unshifted, Unshifted>();
        assert_output::<Unshifted, HasShift>();
        assert_output::<HasShift, Unshifted>();
        assert_output::<HasShift, HasShift>();
    }

    #[test]
    fn test_temporal_is_dimensionality() {
        fn assert_dimensionality<T: Dimensionality>() {}
        assert_dimensionality::<Temporal>();
    }

    #[test]
    fn test_static_is_dimensionality() {
        fn assert_dimensionality<T: Dimensionality>() {}
        assert_dimensionality::<Static>();
    }

    #[test]
    fn test_dimensionality_types_are_zst() {
        assert_eq!(std::mem::size_of::<Temporal>(), 0);
        assert_eq!(std::mem::size_of::<Static>(), 0);
    }

    #[test]
    fn test_combine_dim_logic() {
        fn assert_output<D1: CombineDim<D2>, D2: Dimensionality>() {}
        assert_output::<Static, Static>();
        assert_output::<Static, Temporal>();
        assert_output::<Temporal, Static>();
        assert_output::<Temporal, Temporal>();
    }

    #[test]
    fn test_combine_dim_static_static_is_static() {
        fn check_static_output<D>()
        where
            D: CombineDim<Static, Output = Static>,
        {
        }
        check_static_output::<Static>();
    }

    #[test]
    fn test_combine_dim_with_temporal_is_temporal() {
        fn check_temporal_output<D>()
        where
            D: CombineDim<Temporal, Output = Temporal>,
        {
        }
        check_temporal_output::<Static>();
        check_temporal_output::<Temporal>();
    }
}
