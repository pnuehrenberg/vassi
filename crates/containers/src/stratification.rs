use rand::Rng;

use crate::split::largest_remainder_allocation;

/// How many of `size` samples each stratum gives.
///
/// Every stratum first gives `min_per_stratum` samples, or all if it has fewer.
/// The largest remainder method splits the rest in proportion to what is left in
/// each stratum, or cuts the reserved samples if they exceed `size`.
pub(crate) fn biased_stratified_subsample(
    strata_counts: &[usize],
    size: usize,
    min_per_stratum: usize,
    rng: &mut impl Rng,
) -> Vec<usize> {
    let population: usize = strata_counts.iter().sum();
    if population == 0 || size == 0 {
        return vec![0; strata_counts.len()];
    }
    let size = size.min(population);

    let guaranteed: Vec<usize> = strata_counts
        .iter()
        .map(|&c| min_per_stratum.min(c))
        .collect();
    let total_guaranteed: usize = guaranteed.iter().sum();

    if total_guaranteed > size {
        return largest_remainder_allocation(&guaranteed, size, rng);
    }

    let remaining_budget = size - total_guaranteed;
    let remaining_counts: Vec<usize> = strata_counts
        .iter()
        .zip(guaranteed.iter())
        .map(|(&total, &g)| total - g)
        .collect();
    let fill = largest_remainder_allocation(&remaining_counts, remaining_budget, rng);

    guaranteed
        .iter()
        .zip(fill.iter())
        .map(|(&g, &f)| g + f)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    #[test]
    fn empty_strata() {
        let mut rng = StdRng::seed_from_u64(42);
        let alloc = biased_stratified_subsample(&[], 0, 0, &mut rng);
        assert!(alloc.is_empty());
    }

    #[test]
    fn single_stratum_exact() {
        let mut rng = StdRng::seed_from_u64(42);
        let alloc = biased_stratified_subsample(&[10], 5, 0, &mut rng);
        assert_eq!(alloc, vec![5]);
    }

    #[test]
    fn proportional_two_strata() {
        let mut rng = StdRng::seed_from_u64(42);
        let alloc = biased_stratified_subsample(&[60, 40], 10, 0, &mut rng);
        assert_eq!(alloc.iter().sum::<usize>(), 10);
        assert_eq!(alloc[0], 6);
        assert_eq!(alloc[1], 4);
    }

    #[test]
    fn min_per_stratum_zero_is_plain_lrm() {
        let mut rng1 = StdRng::seed_from_u64(42);
        let mut rng2 = StdRng::seed_from_u64(42);
        let a = biased_stratified_subsample(&[30, 20, 10], 12, 0, &mut rng1);
        let b = biased_stratified_subsample(&[30, 20, 10], 12, 0, &mut rng2);
        assert_eq!(a, b);
        assert_eq!(a.iter().sum::<usize>(), 12);
    }

    #[test]
    fn min_per_stratum_guarantees_minimum() {
        let mut rng = StdRng::seed_from_u64(42);
        let alloc = biased_stratified_subsample(&[100, 5, 3], 20, 3, &mut rng);
        assert_eq!(alloc.iter().sum::<usize>(), 20);
        assert!(
            alloc[2] >= 3,
            "stratum 2 should get at least 3, got {}",
            alloc[2]
        );
        assert!(
            alloc[1] >= 3,
            "stratum 1 should get at least 3, got {}",
            alloc[1]
        );
    }

    #[test]
    fn min_per_stratum_exceeds_count_uses_full_stratum() {
        let mut rng = StdRng::seed_from_u64(42);
        let alloc = biased_stratified_subsample(&[50, 2], 15, 10, &mut rng);
        assert_eq!(alloc.iter().sum::<usize>(), 15);
        assert_eq!(alloc[1], 2);
    }

    #[test]
    fn case_a_oversubscribed_guarantees() {
        let mut rng = StdRng::seed_from_u64(42);
        let alloc = biased_stratified_subsample(&[10, 10, 10], 10, 8, &mut rng);
        assert_eq!(alloc.iter().sum::<usize>(), 10);
        for &a in &alloc {
            assert!((3..=4).contains(&a), "allocation {a} out of expected range");
        }
    }

    #[test]
    fn size_exceeds_population_clamped() {
        let mut rng = StdRng::seed_from_u64(42);
        let alloc = biased_stratified_subsample(&[5, 3], 100, 0, &mut rng);
        assert_eq!(alloc, vec![5, 3]);
    }

    #[test]
    fn deterministic_with_same_seed() {
        let mut rng1 = StdRng::seed_from_u64(99);
        let mut rng2 = StdRng::seed_from_u64(99);
        let a = biased_stratified_subsample(&[100, 50, 30], 25, 3, &mut rng1);
        let b = biased_stratified_subsample(&[100, 50, 30], 25, 3, &mut rng2);
        assert_eq!(a, b);
    }

    #[test]
    fn fully_consumed_strata_excluded_from_remainder() {
        let mut rng = StdRng::seed_from_u64(42);
        let alloc = biased_stratified_subsample(&[2, 100], 10, 2, &mut rng);
        assert_eq!(alloc[0], 2);
        assert_eq!(alloc[1], 8);
        assert_eq!(alloc.iter().sum::<usize>(), 10);
    }

    #[test]
    fn all_strata_zero() {
        let mut rng = StdRng::seed_from_u64(42);
        let alloc = biased_stratified_subsample(&[0, 0, 0], 5, 0, &mut rng);
        assert_eq!(alloc, vec![0, 0, 0]);
    }
}
