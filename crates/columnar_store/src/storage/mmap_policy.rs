use std::path::PathBuf;

/// Policy for automatic memory-mapping of large numeric columns.
/// Opt-in: without a policy, all columns are kept in memory.
#[derive(Clone, Debug)]
pub struct MmapPolicy {
    /// Columns with raw byte size above this threshold are mmap-backed.
    pub threshold_bytes: usize,
    /// Scratch directory for mmap temp files created during derivation
    /// operations. `None` = system temp directory.
    pub scratch_dir: Option<PathBuf>,
}

impl MmapPolicy {
    /// Returns true if a buffer of `byte_size` should be mmap-backed.
    pub fn should_mmap(&self, byte_size: usize) -> bool {
        byte_size > self.threshold_bytes
    }

    /// Compute the most conservative policy (lowest threshold) from an iterator of policies.
    /// Returns `None` if the iterator is empty.
    pub fn most_conservative<'a>(
        policies: impl Iterator<Item = &'a MmapPolicy>,
    ) -> Option<MmapPolicy> {
        policies.fold(None, |acc, p| {
            Some(match acc {
                None => p.clone(),
                Some(prev) => MmapPolicy {
                    threshold_bytes: prev.threshold_bytes.min(p.threshold_bytes),
                    scratch_dir: prev.scratch_dir.or(p.scratch_dir.clone()),
                },
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mmap_policy_clone_and_debug() {
        let policy = MmapPolicy {
            threshold_bytes: 100_000_000,
            scratch_dir: None,
        };
        let cloned = policy.clone();
        assert_eq!(cloned.threshold_bytes, 100_000_000);
        assert!(cloned.scratch_dir.is_none());
        let _ = format!("{policy:?}");
    }

    #[test]
    fn mmap_policy_with_scratch_dir() {
        let policy = MmapPolicy {
            threshold_bytes: 50_000,
            scratch_dir: Some(PathBuf::from("/tmp/test")),
        };
        assert_eq!(
            policy.scratch_dir.as_ref().unwrap(),
            &PathBuf::from("/tmp/test")
        );
    }

    #[test]
    fn most_conservative_picks_lowest_threshold() {
        let p1 = MmapPolicy {
            threshold_bytes: 1000,
            scratch_dir: None,
        };
        let p2 = MmapPolicy {
            threshold_bytes: 500,
            scratch_dir: None,
        };
        let p3 = MmapPolicy {
            threshold_bytes: 2000,
            scratch_dir: Some(PathBuf::from("/tmp")),
        };
        let result = MmapPolicy::most_conservative([&p1, &p2, &p3].into_iter()).unwrap();
        assert_eq!(result.threshold_bytes, 500);
        // scratch_dir comes from first non-None
        assert_eq!(result.scratch_dir, Some(PathBuf::from("/tmp")));
    }

    #[test]
    fn most_conservative_empty_returns_none() {
        let result = MmapPolicy::most_conservative(std::iter::empty());
        assert!(result.is_none());
    }

    #[test]
    fn most_conservative_single_policy() {
        let p = MmapPolicy {
            threshold_bytes: 100,
            scratch_dir: None,
        };
        let result = MmapPolicy::most_conservative(std::iter::once(&p)).unwrap();
        assert_eq!(result.threshold_bytes, 100);
    }

    #[test]
    fn should_mmap_above_threshold() {
        let policy = MmapPolicy {
            threshold_bytes: 1000,
            scratch_dir: None,
        };
        assert!(policy.should_mmap(1001));
        assert!(!policy.should_mmap(1000));
        assert!(!policy.should_mmap(999));
    }
}
