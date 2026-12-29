//! Pairing of operands, fills, time offsets and arithmetic.

/// The message for an integer argument below its smallest value.
pub(crate) fn below_minimum(name: &str, minimum: u32, value: impl std::fmt::Display) -> String {
    match minimum {
        0 => format!("{name} must not be negative, got {value}"),
        _ => format!("{name} must be >= {minimum}, got {value}"),
    }
}

/// How the features of two operands are paired.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BroadcastMode {
    /// One feature of each. An operand with one feature broadcasts.
    ElementWise,
    /// Every pair, with the right operand as the fast one.
    Cross,
}

impl From<bool> for BroadcastMode {
    /// `true` is `Cross`.
    fn from(cross: bool) -> Self {
        if cross {
            BroadcastMode::Cross
        } else {
            BroadcastMode::ElementWise
        }
    }
}

/// What `finalize_shift()` writes into the boundary rows.
///
/// A boundary row is one whose reads do not all fall inside the time axis, see
/// [`Reach`]. Every other row is computed from real samples.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FillMode {
    /// This value, in every component.
    Constant(f64),
    /// A copy of the nearest row that is no boundary row, or NaN if all are.
    Edge,
}

/// The time offsets an expression reads, relative to the row it computes.
///
/// Row `t` is computed from real samples when `t + lo >= 0` and `t + hi < T`,
/// and is a boundary row otherwise. An expression below a `finalize_shift` has no
/// boundary rows and counts as read at the offset zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Reach {
    pub lo: i32,
    pub hi: i32,
}

impl Reach {
    /// The reach of an expression that reads the row it computes.
    pub const ROW: Reach = Reach { lo: 0, hi: 0 };

    /// The reach of an expression that reads one offset and the row it computes.
    pub fn at(offset: i32) -> Reach {
        Reach::ROW.union(Reach {
            lo: offset,
            hi: offset,
        })
    }

    /// The reach of an expression that reads both.
    pub fn union(self, other: Reach) -> Reach {
        Reach {
            lo: self.lo.min(other.lo),
            hi: self.hi.max(other.hi),
        }
    }

    /// The reach of this expression below a shift by `offsets`, whose offsets add:
    /// `shift([3])` then `shift([-1])` reads offset 2 alone.
    pub fn shifted_by(self, offsets: &[i32]) -> Reach {
        let earliest = offsets.iter().copied().min().unwrap_or(0);
        let latest = offsets.iter().copied().max().unwrap_or(0);
        Reach {
            lo: self.lo.saturating_add(earliest),
            hi: self.hi.saturating_add(latest),
        }
    }

    /// This reach with the row it computes, which a mask needs: `lo <= 0 <= hi`.
    pub fn spanning_the_row(self) -> Reach {
        Reach::ROW.union(self)
    }

    /// Whether no row is a boundary row.
    pub fn covers_every_row(self) -> bool {
        self.spanning_the_row() == Reach::ROW
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpType {
    Add,
    Sub,
    Mul,
    Div,
}

impl OpType {
    #[inline]
    pub fn apply(&self, left: f64, right: f64) -> f64 {
        match self {
            OpType::Add => left + right,
            OpType::Sub => left - right,
            OpType::Mul => left * right,
            OpType::Div => left / right,
        }
    }
}

/// Whether a gradient is divided by the time span.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GradientMode {
    /// Divided by the time span.
    Derivative,
    /// The change alone.
    Change,
}

/// Combine the features of two operands.
///
/// Cross: every pair, where index `i * right.len() + j` is `left[i]` with
/// `right[j]`. ElementWise: one of each, and a side of length 1 repeats.
///
/// Feature names and the offsets of a shift both come from this function and have
/// the same order.
pub(crate) fn broadcast_expand<L, R, T>(
    left: &[L],
    right: &[R],
    mode: BroadcastMode,
    cardinality: usize,
    combine: impl Fn(&L, &R) -> T,
) -> Vec<T> {
    match mode {
        BroadcastMode::Cross => {
            let mut result = Vec::with_capacity(cardinality);
            for l in left {
                for r in right {
                    result.push(combine(l, r));
                }
            }
            result
        }
        BroadcastMode::ElementWise => {
            if left.len() == right.len() {
                left.iter()
                    .zip(right.iter())
                    .map(|(l, r)| combine(l, r))
                    .collect()
            } else if right.len() == 1 {
                left.iter().map(|l| combine(l, &right[0])).collect()
            } else if left.len() == 1 {
                right.iter().map(|r| combine(&left[0], r)).collect()
            } else {
                // `compute_output_cardinality` refuses such lengths before a node is
                // made. `zip` would drop the rest of the longer side.
                debug_assert!(
                    false,
                    "element-wise expansion of {} against {} has no pairing",
                    left.len(),
                    right.len()
                );
                left.iter()
                    .zip(right.iter())
                    .map(|(l, r)| combine(l, r))
                    .collect()
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_broadcast_mode_from_bool() {
        assert_eq!(BroadcastMode::from(true), BroadcastMode::Cross);
        assert_eq!(BroadcastMode::from(false), BroadcastMode::ElementWise);
    }

    #[test]
    fn test_op_type_add() {
        assert_eq!(OpType::Add.apply(2.0, 3.0), 5.0);
    }

    #[test]
    fn test_op_type_sub() {
        assert_eq!(OpType::Sub.apply(5.0, 3.0), 2.0);
    }

    #[test]
    fn test_op_type_mul() {
        assert_eq!(OpType::Mul.apply(2.0, 3.0), 6.0);
    }

    #[test]
    fn test_op_type_div() {
        assert_eq!(OpType::Div.apply(6.0, 2.0), 3.0);
        assert!(OpType::Div.apply(1.0, 0.0).is_infinite());
    }

    /// The exact order, which names and shift offsets share.
    #[test]
    fn broadcast_expand_cross_is_left_slow_right_fast() {
        let left = [10, 20, 30];
        let right = [1, 2];
        let out = broadcast_expand(&left, &right, BroadcastMode::Cross, 6, |l, r| (*l, *r));
        assert_eq!(
            out,
            vec![(10, 1), (10, 2), (20, 1), (20, 2), (30, 1), (30, 2)]
        );
        assert_eq!(out.len(), left.len() * right.len());

        for (k, entry) in out.iter().enumerate() {
            assert_eq!(*entry, (left[k / right.len()], right[k % right.len()]));
        }
    }

    /// The transposed order has the same pairs in another sequence.
    #[test]
    fn broadcast_expand_cross_is_not_right_slow() {
        let left = [10, 20];
        let right = [1, 2];
        let out = broadcast_expand(&left, &right, BroadcastMode::Cross, 4, |l, r| (*l, *r));
        let transposed = vec![(10, 1), (20, 1), (10, 2), (20, 2)];
        assert_ne!(out, transposed);
        let mut sorted_out = out.clone();
        let mut sorted_transposed = transposed;
        sorted_out.sort();
        sorted_transposed.sort();
        assert_eq!(sorted_out, sorted_transposed);
    }

    #[test]
    fn broadcast_expand_element_wise_zips_equal_lengths() {
        let left = [10, 20, 30];
        let right = [1, 2, 3];
        let out = broadcast_expand(&left, &right, BroadcastMode::ElementWise, 3, |l, r| {
            (*l, *r)
        });
        assert_eq!(out, vec![(10, 1), (20, 2), (30, 3)]);
        assert_eq!(out.len(), 3);
    }

    #[test]
    fn broadcast_expand_element_wise_broadcasts_a_single_right() {
        let left = [10, 20, 30];
        let right = [7];
        let out = broadcast_expand(&left, &right, BroadcastMode::ElementWise, 3, |l, r| {
            (*l, *r)
        });
        assert_eq!(out, vec![(10, 7), (20, 7), (30, 7)]);
        assert_eq!(out.len(), left.len());
    }

    #[test]
    fn broadcast_expand_element_wise_broadcasts_a_single_left() {
        let left = [10];
        let right = [1, 2, 3];
        let out = broadcast_expand(&left, &right, BroadcastMode::ElementWise, 3, |l, r| {
            (*l, *r)
        });
        assert_eq!(out, vec![(10, 1), (10, 2), (10, 3)]);
        assert_eq!(out.len(), right.len());
    }

    /// Both modes agree on one element per side.
    #[test]
    fn broadcast_expand_single_by_single_agrees_across_modes() {
        let left = [10];
        let right = [1];
        for mode in [BroadcastMode::Cross, BroadcastMode::ElementWise] {
            let out = broadcast_expand(&left, &right, mode, 1, |l, r| (*l, *r));
            assert_eq!(out, vec![(10, 1)], "mode={mode:?}");
        }
    }
}
