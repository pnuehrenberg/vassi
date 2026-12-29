//! Checks windows and turns them into shifts.

/// Check that every window is odd with an absolute value of at least 3.
///
/// # Errors
/// Returns a message that names the first invalid window.
pub fn validate_windows(windows: &[i32]) -> Result<(), String> {
    if windows.is_empty() {
        return Err("windows must not be empty".to_string());
    }
    for &w in windows {
        if w == 0 {
            return Err("window must not be zero".to_string());
        }
        if w.abs() < 3 {
            return Err(format!("window must be at least 3, or at most -3, got {w}"));
        }
        if w % 2 == 0 {
            return Err(format!("window must be odd, got {w}"));
        }
    }
    Ok(())
}

/// Turn windows into (from_shifts, to_shifts) for `to - from`.
///
/// - `from_shift = sign(w) * (|w| / 2)`
/// - `to_shift = -sign(w) * (|w| / 2)`
///
/// A negative window takes the later sample as `to`, and forward motion gives a
/// positive result. A positive window swaps the two. The name of a feature shows
/// the direction: `dt(2)` for a window of -3 and `dt(-2)` for 3.
pub fn window_to_shifts(windows: &[i32]) -> (Vec<i32>, Vec<i32>) {
    let from = windows
        .iter()
        .map(|&w| w.signum() * (w.abs() / 2))
        .collect();
    let to = windows
        .iter()
        .map(|&w| -w.signum() * (w.abs() / 2))
        .collect();
    (from, to)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_valid_windows() {
        assert!(validate_windows(&[-3]).is_ok());
        assert!(validate_windows(&[3]).is_ok());
        assert!(validate_windows(&[-5, -7]).is_ok());
        assert!(validate_windows(&[5, 3]).is_ok());
        assert!(validate_windows(&[-3, 5]).is_ok());
    }

    #[test]
    fn test_zero_rejected() {
        assert!(validate_windows(&[0]).is_err());
    }

    #[test]
    fn test_even_rejected() {
        assert!(validate_windows(&[4]).is_err());
        assert!(validate_windows(&[-4]).is_err());
    }

    #[test]
    fn test_too_small_rejected() {
        assert!(validate_windows(&[1]).is_err());
        assert!(validate_windows(&[-1]).is_err());
        assert!(validate_windows(&[2]).is_err());
        assert!(validate_windows(&[-2]).is_err());
    }

    #[test]
    fn test_empty_rejected() {
        assert!(validate_windows(&[]).is_err());
    }

    #[test]
    fn test_mixed_valid_invalid() {
        assert!(validate_windows(&[-3, 0]).is_err());
        assert!(validate_windows(&[-3, 2]).is_err());
        assert!(validate_windows(&[-3, 4]).is_err());
    }

    #[test]
    fn test_window_to_shifts_negative() {
        let (from, to) = window_to_shifts(&[-3]);
        assert_eq!(from, vec![-1]);
        assert_eq!(to, vec![1]);
    }

    #[test]
    fn test_window_to_shifts_positive() {
        let (from, to) = window_to_shifts(&[3]);
        assert_eq!(from, vec![1]);
        assert_eq!(to, vec![-1]);
    }

    #[test]
    fn test_window_to_shifts_multi() {
        let (from, to) = window_to_shifts(&[-3, -5]);
        assert_eq!(from, vec![-1, -2]);
        assert_eq!(to, vec![1, 2]);
    }
}
