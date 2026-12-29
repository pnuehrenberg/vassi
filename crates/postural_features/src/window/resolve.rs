//! Bounds of windows and slices, and the timestamps a set of windows reads.

/// The window around the timestamp `t`, cut to `[0, t_len)`, as a half-open range.
#[inline]
pub fn clip_window(t: usize, half_window: usize, t_len: usize) -> (usize, usize) {
    let w_start = t.saturating_sub(half_window);
    let w_end = (t + half_window + 1).min(t_len);
    (w_start, w_end)
}

/// The part `start` to `end` of a window with `w_len` timestamps, as a half-open
/// range. The start is rounded down, the end up, and at least one timestamp stays.
#[inline]
pub fn resolve_slice(frac_start: f64, frac_end: f64, w_len: usize) -> (usize, usize) {
    let raw_start = (frac_start * w_len as f64).floor() as usize;
    let raw_end = (frac_end * w_len as f64).ceil() as usize;
    let end = raw_start.max(raw_end.saturating_sub(1)) + 1;
    let end = end.min(w_len);
    (raw_start, end)
}

/// The timestamps that the windows around `at` read, sorted and without duplicates.
///
/// The window of `t` is `[t - half_window, t + half_window]`, cut to `[0, t_len)`.
pub fn expand_sparse_indices(at: &[usize], t_len: usize, half_window: usize) -> Vec<usize> {
    let mut centers = at.to_vec();
    centers.sort_unstable();

    let mut expanded = Vec::new();
    let mut covered = 0;
    for t in centers {
        let (start, end) = clip_window(t, half_window, t_len);
        expanded.extend(start.max(covered)..end);
        covered = end;
    }
    expanded
}

#[cfg(test)]
mod tests {
    use super::*;

    // ====================================================================
    // clip_window
    // ====================================================================

    #[test]
    fn test_clip_window_interior() {
        assert_eq!(clip_window(50, 5, 100), (45, 56));
    }

    #[test]
    fn test_clip_window_left_boundary() {
        assert_eq!(clip_window(2, 5, 100), (0, 8));
    }

    #[test]
    fn test_clip_window_right_boundary() {
        assert_eq!(clip_window(98, 5, 100), (93, 100));
    }

    #[test]
    fn test_clip_window_zero() {
        assert_eq!(clip_window(0, 5, 100), (0, 6));
    }

    #[test]
    fn test_clip_window_last() {
        assert_eq!(clip_window(99, 5, 100), (94, 100));
    }

    #[test]
    fn test_clip_window_size_one() {
        assert_eq!(clip_window(50, 0, 100), (50, 51));
    }

    // ====================================================================
    // resolve_slice
    // ====================================================================

    #[test]
    fn test_resolve_slice_full_window() {
        assert_eq!(resolve_slice(0.0, 1.0, 11), (0, 11));
    }

    #[test]
    fn test_resolve_slice_first_tenth() {
        // (0.0, 0.1) with w_len=11: raw_start=0, raw_end=ceil(1.1)=2
        assert_eq!(resolve_slice(0.0, 0.1, 11), (0, 2));
    }

    #[test]
    fn test_resolve_slice_last_tenth() {
        // (0.9, 1.0) with w_len=11: raw_start=floor(9.9)=9, raw_end=ceil(11)=11
        assert_eq!(resolve_slice(0.9, 1.0, 11), (9, 11));
    }

    #[test]
    fn test_resolve_slice_minimum_size_one() {
        assert_eq!(resolve_slice(0.0, 0.01, 3), (0, 1));
    }

    #[test]
    fn test_resolve_slice_half_half() {
        // (0.0, 0.5) with w_len=10: raw_start=0, raw_end=ceil(5.0)=5
        assert_eq!(resolve_slice(0.0, 0.5, 10), (0, 5));
        // (0.5, 1.0) with w_len=10: raw_start=floor(5.0)=5, raw_end=ceil(10.0)=10
        assert_eq!(resolve_slice(0.5, 1.0, 10), (5, 10));
    }

    #[test]
    fn test_resolve_slice_window_size_one() {
        assert_eq!(resolve_slice(0.0, 1.0, 1), (0, 1));
    }

    // ====================================================================
    // expand_sparse_indices
    // ====================================================================

    #[test]
    fn test_expand_sparse_basic() {
        let expanded = expand_sparse_indices(&[5, 10], 20, 2);
        // Window for 5: [3,4,5,6,7], for 10: [8,9,10,11,12]
        assert_eq!(expanded, vec![3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
    }

    #[test]
    fn test_expand_sparse_overlapping() {
        let expanded = expand_sparse_indices(&[7, 5, 7], 20, 2);
        // Window for 5: [3,4,5,6,7], for 7: [5,6,7,8,9]
        // Union: [3,4,5,6,7,8,9]
        assert_eq!(expanded, vec![3, 4, 5, 6, 7, 8, 9]);
    }

    #[test]
    fn test_expand_sparse_boundary() {
        let expanded = expand_sparse_indices(&[0, 9], 10, 2);
        // Window for 0: [0,1,2], for 9: [7,8,9]
        assert_eq!(expanded, vec![0, 1, 2, 7, 8, 9]);
    }

    #[test]
    fn test_expand_sparse_empty() {
        assert!(expand_sparse_indices(&[], 100, 5).is_empty());
    }

    #[test]
    fn test_expand_sparse_single_element() {
        let expanded = expand_sparse_indices(&[50], 100, 3);
        assert_eq!(expanded, vec![47, 48, 49, 50, 51, 52, 53]);
    }

    #[test]
    fn test_expand_sparse_window_zero() {
        let expanded = expand_sparse_indices(&[5, 10], 20, 0);
        assert_eq!(expanded, vec![5, 10]);
    }
}
