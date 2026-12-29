//! Which features of the operands an output feature is computed from.

/// Maps an output feature k to the features of the operands.
#[derive(Clone, Debug)]
pub enum IndexMapper {
    /// k -> k
    Identity,

    /// `k -> indices[k]`
    Gather(Vec<usize>),

    /// k -> 0, for an operand with one feature
    BroadcastZero,

    /// k -> (k / right_cardinality, k % right_cardinality), and then through the
    /// two mappers
    Cross {
        left: Box<IndexMapper>,
        right: Box<IndexMapper>,
        right_cardinality: usize,
    },
}

impl IndexMapper {
    /// The features of the left and the right operand.
    #[inline(always)]
    pub fn resolve(&self, k: usize) -> (usize, usize) {
        match self {
            Self::Identity => (k, k),
            Self::Gather(indices) => {
                let idx = indices[k];
                (idx, idx)
            }
            Self::BroadcastZero => (0, 0),
            Self::Cross {
                left,
                right,
                right_cardinality,
            } => {
                let l_k = k / right_cardinality;
                let r_k = k % right_cardinality;
                (left.resolve_unary(l_k), right.resolve_unary(r_k))
            }
        }
    }

    /// The feature of the one operand.
    #[inline(always)]
    pub fn resolve_unary(&self, k: usize) -> usize {
        self.resolve(k).0
    }

    /// The number of output features.
    pub fn cardinality(&self, input_card: usize) -> usize {
        match self {
            Self::Identity => input_card,
            Self::Gather(indices) => indices.len(),
            Self::BroadcastZero => 1,
            Self::Cross {
                left,
                right,
                right_cardinality,
            } => {
                let left_card = left.cardinality(input_card);
                let right_card = right.cardinality(*right_cardinality);
                left_card * right_card
            }
        }
    }

    pub fn identity() -> Self {
        IndexMapper::Identity
    }

    pub fn gather(indices: Vec<usize>) -> Self {
        IndexMapper::Gather(indices)
    }

    pub fn broadcast_zero() -> Self {
        IndexMapper::BroadcastZero
    }

    pub fn cross(left: IndexMapper, right: IndexMapper, right_cardinality: usize) -> Self {
        IndexMapper::Cross {
            left: Box::new(left),
            right: Box::new(right),
            right_cardinality,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_identity_resolve() {
        let mapper = IndexMapper::identity();
        assert_eq!(mapper.resolve(0), (0, 0));
        assert_eq!(mapper.resolve(5), (5, 5));
        assert_eq!(mapper.resolve(99), (99, 99));
    }

    #[test]
    fn test_identity_resolve_unary() {
        let mapper = IndexMapper::identity();
        assert_eq!(mapper.resolve_unary(0), 0);
        assert_eq!(mapper.resolve_unary(5), 5);
    }

    #[test]
    fn test_gather_resolve() {
        let mapper = IndexMapper::gather(vec![2, 5, 1, 8]);
        assert_eq!(mapper.resolve(0), (2, 2));
        assert_eq!(mapper.resolve(1), (5, 5));
        assert_eq!(mapper.resolve(2), (1, 1));
        assert_eq!(mapper.resolve(3), (8, 8));
    }

    #[test]
    fn test_gather_resolve_unary() {
        let mapper = IndexMapper::gather(vec![10, 20, 30]);
        assert_eq!(mapper.resolve_unary(0), 10);
        assert_eq!(mapper.resolve_unary(1), 20);
        assert_eq!(mapper.resolve_unary(2), 30);
    }

    #[test]
    fn test_broadcast_zero_resolve() {
        let mapper = IndexMapper::broadcast_zero();
        assert_eq!(mapper.resolve(0), (0, 0));
        assert_eq!(mapper.resolve(100), (0, 0));
        assert_eq!(mapper.resolve(999), (0, 0));
    }

    #[test]
    fn test_cross_resolve_basic() {
        // 3x3 cross product: output indices 0-8 map to (0,0), (0,1), (0,2), (1,0), ...
        let mapper = IndexMapper::cross(IndexMapper::identity(), IndexMapper::identity(), 3);

        // k=0 -> (0/3, 0%3) = (0, 0)
        assert_eq!(mapper.resolve(0), (0, 0));
        // k=1 -> (1/3, 1%3) = (0, 1)
        assert_eq!(mapper.resolve(1), (0, 1));
        // k=2 -> (2/3, 2%3) = (0, 2)
        assert_eq!(mapper.resolve(2), (0, 2));
        // k=3 -> (3/3, 3%3) = (1, 0)
        assert_eq!(mapper.resolve(3), (1, 0));
        // k=4 -> (4/3, 4%3) = (1, 1)
        assert_eq!(mapper.resolve(4), (1, 1));
        // k=8 -> (8/3, 8%3) = (2, 2)
        assert_eq!(mapper.resolve(8), (2, 2));
    }

    #[test]
    fn test_cross_with_gather() {
        // Left: gather [1, 2], Right: gather [3, 4, 5]
        // Output cardinality: 2 * 3 = 6
        let left = IndexMapper::gather(vec![1, 2]);
        let right = IndexMapper::gather(vec![3, 4, 5]);
        let mapper = IndexMapper::cross(left, right, 3);

        // k=0 -> left[0/3]=left[0]=1, right[0%3]=right[0]=3
        assert_eq!(mapper.resolve(0), (1, 3));
        // k=1 -> left[1/3]=left[0]=1, right[1%3]=right[1]=4
        assert_eq!(mapper.resolve(1), (1, 4));
        // k=2 -> left[2/3]=left[0]=1, right[2%3]=right[2]=5
        assert_eq!(mapper.resolve(2), (1, 5));
        // k=3 -> left[3/3]=left[1]=2, right[3%3]=right[0]=3
        assert_eq!(mapper.resolve(3), (2, 3));
        // k=5 -> left[5/3]=left[1]=2, right[5%3]=right[2]=5
        assert_eq!(mapper.resolve(5), (2, 5));
    }

    #[test]
    fn test_cross_resolve_unary() {
        let mapper = IndexMapper::cross(IndexMapper::identity(), IndexMapper::identity(), 4);
        assert_eq!(mapper.resolve_unary(0), 0); // 0/4 = 0
        assert_eq!(mapper.resolve_unary(3), 0); // 3/4 = 0
        assert_eq!(mapper.resolve_unary(4), 1); // 4/4 = 1
        assert_eq!(mapper.resolve_unary(7), 1); // 7/4 = 1
    }

    #[test]
    fn test_nested_cross() {
        // Nested cross: (2x2) x 2 = 8 outputs
        let inner = IndexMapper::cross(IndexMapper::identity(), IndexMapper::identity(), 2);
        let outer = IndexMapper::cross(inner, IndexMapper::identity(), 2);

        // This creates a 2x2x2 structure
        // k=0 -> outer splits: (0/2, 0%2) = (inner[0], right[0])
        //        inner[0] -> (0/2, 0%2) = (0, 0)
        // Result: left uses inner's left = 0
        assert_eq!(outer.resolve(0), (0, 0));
    }

    #[test]
    fn test_cardinality_identity() {
        let mapper = IndexMapper::identity();
        assert_eq!(mapper.cardinality(10), 10);
        assert_eq!(mapper.cardinality(1), 1);
    }

    #[test]
    fn test_cardinality_gather() {
        let mapper = IndexMapper::gather(vec![1, 2, 3, 4, 5]);
        assert_eq!(mapper.cardinality(100), 5); // Gather output is indices.len()
    }

    #[test]
    fn test_cardinality_broadcast_zero() {
        let mapper = IndexMapper::broadcast_zero();
        assert_eq!(mapper.cardinality(100), 1);
    }
}
