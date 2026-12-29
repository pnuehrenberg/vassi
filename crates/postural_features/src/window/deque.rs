//! The minimum or maximum of a window.

use std::collections::VecDeque;

/// The candidates for the minimum or maximum of a window, with their indices.
///
/// A value leaves when a better one enters after it. The values are sorted, and
/// the first one is the result.
pub(crate) struct MonotonicDeque {
    buf: VecDeque<(usize, f64)>,
    is_min: bool,
}

impl MonotonicDeque {
    /// A deque for the minimum if `is_min` is true, and for the maximum otherwise.
    pub fn new(is_min: bool) -> Self {
        Self {
            buf: VecDeque::new(),
            is_min,
        }
    }

    /// Add a value with its timestamp. NaN is skipped.
    #[inline]
    pub fn push(&mut self, index: usize, value: f64) {
        if value.is_nan() {
            return;
        }
        if self.is_min {
            while let Some(&(_, back_val)) = self.buf.back() {
                if back_val >= value {
                    self.buf.pop_back();
                } else {
                    break;
                }
            }
        } else {
            while let Some(&(_, back_val)) = self.buf.back() {
                if back_val <= value {
                    self.buf.pop_back();
                } else {
                    break;
                }
            }
        }
        self.buf.push_back((index, value));
    }

    /// Remove the entries before `start`.
    #[inline]
    pub fn pop_expired(&mut self, start: usize) {
        while let Some(&(idx, _)) = self.buf.front() {
            if idx < start {
                self.buf.pop_front();
            } else {
                break;
            }
        }
    }

    /// The minimum or maximum, or NaN for an empty deque.
    #[inline]
    pub fn current(&self) -> f64 {
        match self.buf.front() {
            Some(&(_, val)) => val,
            None => f64::NAN,
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.buf.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_min_basic() {
        let mut d = MonotonicDeque::new(true);
        d.push(0, 5.0);
        d.push(1, 3.0);
        d.push(2, 7.0);
        assert_eq!(d.current(), 3.0);
    }

    #[test]
    fn test_max_basic() {
        let mut d = MonotonicDeque::new(false);
        d.push(0, 5.0);
        d.push(1, 3.0);
        d.push(2, 7.0);
        assert_eq!(d.current(), 7.0);
    }

    #[test]
    fn test_pop_expired_min() {
        let mut d = MonotonicDeque::new(true);
        d.push(0, 1.0);
        d.push(1, 3.0);
        d.push(2, 2.0);
        assert_eq!(d.current(), 1.0);
        d.pop_expired(1);
        // 3.0 at index 1 left when 2.0 entered.
        assert_eq!(d.current(), 2.0);
    }

    #[test]
    fn test_pop_expired_max() {
        let mut d = MonotonicDeque::new(false);
        d.push(0, 10.0);
        d.push(1, 3.0);
        d.push(2, 5.0);
        assert_eq!(d.current(), 10.0);
        d.pop_expired(1);
        assert_eq!(d.current(), 5.0);
    }

    #[test]
    fn test_nan_skipped() {
        let mut d = MonotonicDeque::new(true);
        d.push(0, f64::NAN);
        d.push(1, 5.0);
        d.push(2, f64::NAN);
        assert_eq!(d.current(), 5.0);
    }

    #[test]
    fn test_all_nan() {
        let mut d = MonotonicDeque::new(true);
        d.push(0, f64::NAN);
        d.push(1, f64::NAN);
        assert!(d.current().is_nan());
    }

    #[test]
    fn test_clear() {
        let mut d = MonotonicDeque::new(true);
        d.push(0, 5.0);
        d.push(1, 3.0);
        d.clear();
        assert!(d.current().is_nan());
        d.push(2, 10.0);
        assert_eq!(d.current(), 10.0);
    }

    #[test]
    fn test_sliding_window_min_vs_brute_force() {
        let values: Vec<f64> = (0..100).map(|i| ((i * 7 + 3) % 37) as f64).collect();
        let w = 11;
        let half = w / 2;

        for t in 0usize..100 {
            let start = t.saturating_sub(half);
            let end = (t + half + 1).min(100);

            let expected = values[start..end]
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min);

            let mut d = MonotonicDeque::new(true);
            for (i, &v) in values.iter().enumerate().take(end).skip(start) {
                d.push(i, v);
            }
            assert_eq!(d.current(), expected, "mismatch at t={t}");
        }
    }

    #[test]
    fn test_sliding_window_max_vs_brute_force() {
        let values: Vec<f64> = (0..100).map(|i| ((i * 7 + 3) % 37) as f64).collect();
        let w = 11;
        let half = w / 2;

        for t in 0usize..100 {
            let start = t.saturating_sub(half);
            let end = (t + half + 1).min(100);

            let expected = values[start..end]
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);

            let mut d = MonotonicDeque::new(false);
            for (i, &v) in values.iter().enumerate().take(end).skip(start) {
                d.push(i, v);
            }
            assert_eq!(d.current(), expected, "mismatch at t={t}");
        }
    }
}
