//! The quantiles of a window.

/// The sorted values of a window without NaN.
pub(crate) struct SortedWindow {
    sorted: Vec<f64>,
}

impl SortedWindow {
    pub fn new() -> Self {
        Self { sorted: Vec::new() }
    }

    /// Insert a value. NaN is skipped.
    #[inline]
    pub fn insert(&mut self, value: f64) {
        if value.is_nan() {
            return;
        }
        let pos = self
            .sorted
            .binary_search_by(|x| x.partial_cmp(&value).expect("no value is NaN"))
            .unwrap_or_else(|i| i);
        self.sorted.insert(pos, value);
    }

    /// Remove a value. NaN is skipped.
    ///
    /// # Panics
    /// Panics if the value is not in the window.
    #[inline]
    pub fn remove(&mut self, value: f64) {
        if value.is_nan() {
            return;
        }
        let pos = self
            .sorted
            .binary_search_by(|x| x.partial_cmp(&value).expect("no value is NaN"))
            .expect("value not found in sorted window");
        self.sorted.remove(pos);
    }

    /// Compute the quantile value with linear interpolation.
    ///
    /// Returns `NaN` if the buffer is empty.
    ///
    /// Formula:
    /// ```text
    /// pos = q * (count - 1)
    /// lower = floor(pos)
    /// upper = min(lower + 1, count - 1)
    /// frac = pos - lower
    /// result = sorted[lower] + (sorted[upper] - sorted[lower]) * frac
    /// ```
    ///
    /// Next to an infinity the difference is not finite. The result is then
    /// `sorted[lower]` where `frac` is 0, and the weighted sum of both values
    /// otherwise.
    #[inline]
    pub fn quantile(&self, q: f64) -> f64 {
        let count = self.sorted.len();
        if count == 0 {
            return f64::NAN;
        }
        let pos = q * (count - 1) as f64;
        let lower = pos.floor() as usize;
        let upper = (lower + 1).min(count - 1);
        let frac = pos - lower as f64;
        let (low, high) = (self.sorted[lower], self.sorted[upper]);
        let difference = high - low;
        if difference.is_finite() {
            low + difference * frac
        } else if frac == 0.0 {
            low
        } else {
            low * (1.0 - frac) + high * frac
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.sorted.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_basic_median_odd() {
        let mut sw = SortedWindow::new();
        sw.insert(5.0);
        sw.insert(1.0);
        sw.insert(3.0);
        assert_eq!(sw.quantile(0.5), 3.0);
    }

    #[test]
    fn test_basic_median_even() {
        let mut sw = SortedWindow::new();
        sw.insert(1.0);
        sw.insert(2.0);
        sw.insert(3.0);
        sw.insert(4.0);
        // median of [1,2,3,4]: pos = 0.5 * 3 = 1.5, lower=1, upper=2, frac=0.5
        // result = 2 + (3 - 2) * 0.5 = 2.5
        assert_eq!(sw.quantile(0.5), 2.5);
    }

    #[test]
    fn test_interpolation() {
        let mut sw = SortedWindow::new();
        sw.insert(10.0);
        sw.insert(20.0);
        sw.insert(30.0);
        sw.insert(40.0);
        // q=0.25: pos = 0.25 * 3 = 0.75, lower=0, upper=1, frac=0.75
        // result = 10 + (20 - 10) * 0.75 = 17.5
        assert!((sw.quantile(0.25) - 17.5).abs() < 1e-15);
        // q=0.75: pos = 0.75 * 3 = 2.25, lower=2, upper=3, frac=0.25
        // result = 30 + (40 - 30) * 0.25 = 32.5
        assert!((sw.quantile(0.75) - 32.5).abs() < 1e-15);
    }

    #[test]
    fn test_remove() {
        let mut sw = SortedWindow::new();
        sw.insert(1.0);
        sw.insert(2.0);
        sw.insert(3.0);
        sw.remove(1.0);
        assert_eq!(sw.quantile(0.5), 2.5);
    }

    #[test]
    fn test_nan_skipped() {
        let mut sw = SortedWindow::new();
        sw.insert(f64::NAN);
        sw.insert(2.0);
        sw.insert(f64::NAN);
        sw.insert(4.0);
        assert_eq!(sw.quantile(0.5), 3.0);
    }

    #[test]
    fn test_remove_nan_skipped() {
        let mut sw = SortedWindow::new();
        sw.insert(2.0);
        sw.insert(4.0);
        sw.remove(f64::NAN);
        assert_eq!(sw.quantile(0.5), 3.0);
    }

    #[test]
    fn test_empty_nan() {
        let sw = SortedWindow::new();
        assert!(sw.quantile(0.5).is_nan());
    }

    #[test]
    fn test_q_zero() {
        let mut sw = SortedWindow::new();
        sw.insert(5.0);
        sw.insert(1.0);
        sw.insert(3.0);
        assert_eq!(sw.quantile(0.0), 1.0);
    }

    #[test]
    fn test_q_one() {
        let mut sw = SortedWindow::new();
        sw.insert(5.0);
        sw.insert(1.0);
        sw.insert(3.0);
        assert_eq!(sw.quantile(1.0), 5.0);
    }

    #[test]
    fn test_clear() {
        let mut sw = SortedWindow::new();
        sw.insert(1.0);
        sw.insert(2.0);
        sw.clear();
        assert!(sw.quantile(0.5).is_nan());
        sw.insert(10.0);
        assert_eq!(sw.quantile(0.5), 10.0);
    }

    #[test]
    fn test_sliding_window_vs_brute_force_sort() {
        let values: Vec<f64> = (0..50).map(|i| ((i * 7 + 3) % 37) as f64).collect();
        let w = 7;
        let half = w / 2;

        for t in 0usize..50 {
            let start = t.saturating_sub(half);
            let end = (t + half + 1).min(50);

            let mut window: Vec<f64> = values[start..end].to_vec();
            window.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let count = window.len();
            let pos: f64 = 0.5 * (count - 1) as f64;
            let lower = pos.floor() as usize;
            let upper = (lower + 1).min(count - 1);
            let frac = pos - lower as f64;
            let expected = window[lower] + (window[upper] - window[lower]) * frac;

            let mut sw = SortedWindow::new();
            for &v in &values[start..end] {
                sw.insert(v);
            }
            assert!(
                (sw.quantile(0.5) - expected).abs() < 1e-10,
                "mismatch at t={t}: {} vs {}",
                sw.quantile(0.5),
                expected
            );
        }
    }
}
