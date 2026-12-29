//! The timestamps to compute and the output row of each.

#[derive(Clone, Copy, Debug)]
pub(crate) struct WriteTarget {
    /// Timestamp in the source.
    pub t: usize,
    /// Row in the output array.
    pub out_row: usize,
}

/// Every timestamp in its own row.
pub(crate) fn dense_targets(t_len: usize) -> Vec<WriteTarget> {
    (0..t_len).map(|t| WriteTarget { t, out_row: t }).collect()
}

/// The timestamps in `at`, sorted by time. Equal timestamps keep their order.
pub(crate) fn sparse_targets(at: &[usize]) -> Vec<WriteTarget> {
    let mut targets: Vec<WriteTarget> = at
        .iter()
        .enumerate()
        .map(|(out_row, &t)| WriteTarget { t, out_row })
        .collect();
    targets.sort_by_key(|wt| wt.t);
    targets
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dense_targets() {
        let targets = dense_targets(5);
        assert_eq!(targets.len(), 5);
        for (i, wt) in targets.iter().enumerate() {
            assert_eq!(wt.t, i);
            assert_eq!(wt.out_row, i);
        }
    }

    #[test]
    fn test_sparse_sorted_input() {
        let targets = sparse_targets(&[2, 5, 10]);
        assert_eq!(targets.len(), 3);
        assert_eq!(targets[0].t, 2);
        assert_eq!(targets[0].out_row, 0);
        assert_eq!(targets[1].t, 5);
        assert_eq!(targets[1].out_row, 1);
        assert_eq!(targets[2].t, 10);
        assert_eq!(targets[2].out_row, 2);
    }

    #[test]
    fn test_sparse_unsorted_input() {
        let targets = sparse_targets(&[10, 5, 15, 0]);
        assert_eq!(targets.len(), 4);
        assert_eq!(targets[0].t, 0);
        assert_eq!(targets[0].out_row, 3);
        assert_eq!(targets[1].t, 5);
        assert_eq!(targets[1].out_row, 1);
        assert_eq!(targets[2].t, 10);
        assert_eq!(targets[2].out_row, 0);
        assert_eq!(targets[3].t, 15);
        assert_eq!(targets[3].out_row, 2);
    }

    #[test]
    fn test_sparse_duplicates() {
        let targets = sparse_targets(&[10, 5, 10]);
        assert_eq!(targets.len(), 3);
        assert_eq!(targets[0].t, 5);
        assert_eq!(targets[0].out_row, 1);
        assert_eq!(targets[1].t, 10);
        assert_eq!(targets[1].out_row, 0);
        assert_eq!(targets[2].t, 10);
        assert_eq!(targets[2].out_row, 2);
    }

    #[test]
    fn test_sparse_empty() {
        let targets = sparse_targets(&[]);
        assert!(targets.is_empty());
    }
}
