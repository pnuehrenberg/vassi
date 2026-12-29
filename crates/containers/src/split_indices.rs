/// `[0, s0, s0 + s1, ...]`.
pub(crate) fn cumulative_offsets(sizes: &[usize]) -> Vec<usize> {
    let mut offsets = Vec::with_capacity(sizes.len() + 1);
    offsets.push(0);
    for &size in sizes {
        offsets.push(offsets.last().expect("non-empty") + size);
    }
    offsets
}

/// The element that holds the sample `global_index`.
pub(crate) fn owning_element(offsets: &[usize], global_index: usize) -> usize {
    offsets
        .partition_point(|&b| b <= global_index)
        .saturating_sub(1)
}

/// The sorted sample indices of a container as indices within each element.
pub fn split_indices(element_sizes: &[usize], global_indices: &[usize]) -> Vec<Vec<usize>> {
    if element_sizes.is_empty() {
        return Vec::new();
    }

    let bounds = cumulative_offsets(element_sizes);

    let mut result: Vec<Vec<usize>> = vec![Vec::new(); element_sizes.len()];

    for &idx in global_indices {
        let elem = bounds.partition_point(|&b| b <= idx).saturating_sub(1);
        if elem < element_sizes.len() && idx < bounds[elem + 1] {
            result[elem].push(idx - bounds[elem]);
        }
    }

    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn basic_split() {
        let sizes = [5, 3, 2];
        let globals = [1, 3, 5, 7, 9];
        let result = split_indices(&sizes, &globals);
        assert_eq!(result.len(), 3);
        assert_eq!(result[0], vec![1, 3]);
        assert_eq!(result[1], vec![0, 2]);
        assert_eq!(result[2], vec![1]);
    }

    #[test]
    fn empty_indices() {
        let sizes = [5, 3];
        let globals: [usize; 0] = [];
        let result = split_indices(&sizes, &globals);
        assert_eq!(result.len(), 2);
        assert!(result[0].is_empty());
        assert!(result[1].is_empty());
    }

    #[test]
    fn empty_elements() {
        let sizes: [usize; 0] = [];
        let globals = [1, 2, 3];
        let result = split_indices(&sizes, &globals);
        assert!(result.is_empty());
    }

    #[test]
    fn all_in_first_element() {
        let sizes = [10, 5];
        let globals = [0, 3, 7, 9];
        let result = split_indices(&sizes, &globals);
        assert_eq!(result[0], vec![0, 3, 7, 9]);
        assert!(result[1].is_empty());
    }

    #[test]
    fn all_in_last_element() {
        let sizes = [5, 5];
        let globals = [5, 6, 7, 8, 9];
        let result = split_indices(&sizes, &globals);
        assert!(result[0].is_empty());
        assert_eq!(result[1], vec![0, 1, 2, 3, 4]);
    }

    #[test]
    fn single_element() {
        let sizes = [10];
        let globals = [2, 5, 8];
        let result = split_indices(&sizes, &globals);
        assert_eq!(result[0], vec![2, 5, 8]);
    }

    #[test]
    fn cumulative_offsets_basic() {
        assert_eq!(cumulative_offsets(&[5, 10, 3]), vec![0, 5, 15, 18]);
    }

    #[test]
    fn cumulative_offsets_empty() {
        assert_eq!(cumulative_offsets(&[]), vec![0]);
    }

    #[test]
    fn owning_element_basic() {
        let offsets = cumulative_offsets(&[5, 10, 3]);
        assert_eq!(owning_element(&offsets, 0), 0);
        assert_eq!(owning_element(&offsets, 4), 0);
        assert_eq!(owning_element(&offsets, 5), 1);
        assert_eq!(owning_element(&offsets, 14), 1);
        assert_eq!(owning_element(&offsets, 15), 2);
    }
}
