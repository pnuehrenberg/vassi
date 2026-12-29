//! The mean of a window.

/// The sum and the number of the values in a window, without NaN.
///
/// The sum keeps the rounding error of every value that was added and removed.
pub(crate) struct RunningSum {
    sum: f64,
    count: usize,
}

impl RunningSum {
    pub fn new() -> Self {
        Self { sum: 0.0, count: 0 }
    }

    /// Add a value. NaN is skipped.
    #[inline]
    pub fn add(&mut self, value: f64) {
        if value.is_nan() {
            return;
        }
        self.sum += value;
        self.count += 1;
    }

    /// Remove a value. NaN is skipped.
    #[inline]
    pub fn remove(&mut self, value: f64) {
        if value.is_nan() {
            return;
        }
        self.sum -= value;
        self.count -= 1;
    }

    /// Whether the sum no longer follows from the values that were added.
    ///
    /// Removing an infinity from a sum that contains it leaves NaN behind,
    /// whatever the remaining values are. Infinities of both signs give NaN as
    /// well. NaN values never enter the sum.
    #[inline]
    pub fn is_lost(&self) -> bool {
        self.sum.is_nan()
    }

    /// The mean, or NaN without values.
    #[inline]
    pub fn mean(&self) -> f64 {
        if self.count == 0 {
            f64::NAN
        } else {
            self.sum / self.count as f64
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.sum = 0.0;
        self.count = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_basic() {
        let mut rs = RunningSum::new();
        rs.add(1.0);
        rs.add(2.0);
        rs.add(3.0);
        assert!((rs.mean() - 2.0).abs() < 1e-15);
    }

    #[test]
    fn test_add_remove() {
        let mut rs = RunningSum::new();
        rs.add(1.0);
        rs.add(2.0);
        rs.add(3.0);
        rs.remove(1.0);
        assert!((rs.mean() - 2.5).abs() < 1e-15);
    }

    #[test]
    fn test_nan_skipped() {
        let mut rs = RunningSum::new();
        rs.add(f64::NAN);
        rs.add(2.0);
        rs.add(f64::NAN);
        rs.add(4.0);
        assert!((rs.mean() - 3.0).abs() < 1e-15);
    }

    #[test]
    fn test_remove_nan_skipped() {
        let mut rs = RunningSum::new();
        rs.add(2.0);
        rs.add(4.0);
        rs.remove(f64::NAN);
        assert!((rs.mean() - 3.0).abs() < 1e-15);
    }

    #[test]
    fn test_all_nan() {
        let mut rs = RunningSum::new();
        rs.add(f64::NAN);
        rs.add(f64::NAN);
        assert!(rs.mean().is_nan());
    }

    #[test]
    fn test_empty() {
        let rs = RunningSum::new();
        assert!(rs.mean().is_nan());
    }

    #[test]
    fn test_clear() {
        let mut rs = RunningSum::new();
        rs.add(10.0);
        rs.add(20.0);
        rs.clear();
        assert!(rs.mean().is_nan());
        rs.add(5.0);
        assert!((rs.mean() - 5.0).abs() < 1e-15);
    }

    #[test]
    fn test_sliding_window_vs_brute_force() {
        let values: Vec<f64> = (0..100).map(|i| ((i * 7 + 3) % 37) as f64).collect();
        let w = 11;
        let half = w / 2;

        for t in 0usize..100 {
            let start = t.saturating_sub(half);
            let end = (t + half + 1).min(100);

            let sum: f64 = values[start..end].iter().sum();
            let count = end - start;
            let expected = sum / count as f64;

            let mut rs = RunningSum::new();
            for &v in &values[start..end] {
                rs.add(v);
            }
            assert!(
                (rs.mean() - expected).abs() < 1e-10,
                "mismatch at t={t}: {} vs {}",
                rs.mean(),
                expected
            );
        }
    }
}
