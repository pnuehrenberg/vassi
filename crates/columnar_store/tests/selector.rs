use columnar_store::Selector;

#[test]
fn all_len() {
    assert_eq!(Selector::all().len(10), 10);
}

#[test]
fn range_len() {
    assert_eq!(Selector::range(2..5, 10).expect("valid").len(10), 3);
}

#[test]
fn indices_len() {
    let sel = Selector::indices(vec![0, 3, 7], 10).expect("valid");
    assert_eq!(sel.len(10), 3);
}

#[test]
fn is_empty() {
    assert!(Selector::range(0..0, 10).expect("valid").is_empty(10));
    assert!(!Selector::all().is_empty(10));
    assert!(Selector::all().is_empty(0));
}

// --- Composition ---

#[test]
fn compose_all_all() {
    let result = Selector::all().compose(&Selector::all(), 100).unwrap();
    assert!(result.is_all());
}

#[test]
fn compose_all_range() {
    let result = Selector::all()
        .compose(&Selector::range(2..5, 100).expect("valid"), 100)
        .unwrap();
    assert_eq!(result.as_range(), Some(&(2..5)));
}

#[test]
fn compose_range_all() {
    let result = Selector::range(2..8, 100)
        .expect("valid")
        .compose(&Selector::all(), 100)
        .unwrap();
    assert_eq!(result.as_range(), Some(&(2..8)));
}

#[test]
fn compose_range_range() {
    // outer: [2..8), inner: [1..3) => absolute [3..5)
    let result = Selector::range(2..8, 100)
        .expect("valid")
        .compose(&Selector::range(1..3, 100).expect("valid"), 100)
        .unwrap();
    assert_eq!(result.as_range(), Some(&(3..5)));
}

#[test]
fn compose_range_indices() {
    // outer: [2..8), inner indices: [0, 2, 4] => absolute [2, 4, 6]
    let outer = Selector::range(2..8, 100).expect("valid");
    let inner = Selector::indices(vec![0, 2, 4], 100).expect("valid");
    let result = outer.compose(&inner, 100).unwrap();
    let idx = result.as_indices().expect("expected Indices");
    assert_eq!(&**idx, &[2, 4, 6]);
}

#[test]
fn compose_indices_range() {
    // outer: [10, 20, 30, 40, 50], inner range: [1..3) => [20, 30]
    let outer = Selector::indices(vec![10, 20, 30, 40, 50], 100).expect("valid");
    let inner = Selector::range(1..3, 100).expect("valid");
    let result = outer.compose(&inner, 100).unwrap();
    let idx = result.as_indices().expect("expected Indices");
    assert_eq!(&**idx, &[20, 30]);
}

#[test]
fn compose_indices_indices() {
    // outer: [10, 20, 30, 40], inner: [0, 3] => [10, 40]
    let outer = Selector::indices(vec![10, 20, 30, 40], 100).expect("valid");
    let inner = Selector::indices(vec![0, 3], 100).expect("valid");
    let result = outer.compose(&inner, 100).unwrap();
    let idx = result.as_indices().expect("expected Indices");
    assert_eq!(&**idx, &[10, 40]);
}

// --- Slice ---

#[test]
fn slice_all() {
    let result = Selector::all().slice(2..5, 100).unwrap();
    assert_eq!(result.as_range(), Some(&(2..5)));
}

#[test]
fn slice_range() {
    let result = Selector::range(3..10, 100)
        .expect("valid")
        .slice(1..4, 100)
        .unwrap();
    assert_eq!(result.as_range(), Some(&(4..7)));
}

// --- Iteration ---

#[test]
fn iter_all() {
    let indices: Vec<usize> = Selector::all().iter_indices(4).collect();
    assert_eq!(indices, vec![0, 1, 2, 3]);
}

#[test]
fn iter_range() {
    let indices: Vec<usize> = Selector::range(2..5, 10)
        .expect("valid")
        .iter_indices(10)
        .collect();
    assert_eq!(indices, vec![2, 3, 4]);
}

#[test]
fn iter_indices() {
    let sel = Selector::indices(vec![1, 3, 5], 10).expect("valid");
    let indices: Vec<usize> = sel.iter_indices(10).collect();
    assert_eq!(indices, vec![1, 3, 5]);
}

// --- Absolute index ---

#[test]
fn absolute_index_all() {
    assert_eq!(Selector::all().absolute_index(3, 10), Some(3));
    assert_eq!(Selector::all().absolute_index(10, 10), None);
}

#[test]
fn absolute_index_range() {
    let sel = Selector::range(5..10, 20).expect("valid");
    assert_eq!(sel.absolute_index(0, 20), Some(5));
    assert_eq!(sel.absolute_index(4, 20), Some(9));
    assert_eq!(sel.absolute_index(5, 20), None); // out of range
}

#[test]
fn absolute_index_indices() {
    let sel = Selector::indices(vec![10, 20, 30], 100).expect("valid");
    assert_eq!(sel.absolute_index(0, 100), Some(10));
    assert_eq!(sel.absolute_index(2, 100), Some(30));
    assert_eq!(sel.absolute_index(3, 100), None);
}

// --- Ranges ---

#[test]
fn ranges_len() {
    let sel = Selector::ranges(vec![0..3, 5..8, 10..12], 100).expect("valid");
    assert_eq!(sel.len(100), 8); // 3 + 3 + 2
}

#[test]
fn ranges_len_empty() {
    let sel = Selector::ranges(Vec::<std::ops::Range<usize>>::new(), 100).expect("valid");
    assert_eq!(sel.len(100), 0);
}

#[test]
fn ranges_is_empty() {
    assert!(
        Selector::ranges(Vec::<std::ops::Range<usize>>::new(), 100)
            .expect("valid")
            .is_empty(100)
    );
    let single: Vec<std::ops::Range<usize>> = std::iter::once(0..3).collect();
    assert!(!Selector::ranges(single, 100).expect("valid").is_empty(100));
}

#[test]
fn ranges_iter_indices() {
    let sel = Selector::ranges(vec![0..3, 5..7], 100).expect("valid");
    let indices: Vec<usize> = sel.iter_indices(100).collect();
    assert_eq!(indices, vec![0, 1, 2, 5, 6]);
}

#[test]
fn ranges_iter_indices_empty() {
    let sel = Selector::ranges(Vec::<std::ops::Range<usize>>::new(), 100).expect("valid");
    let indices: Vec<usize> = sel.iter_indices(100).collect();
    assert!(indices.is_empty());
}

#[test]
fn ranges_absolute_index() {
    let sel = Selector::ranges(vec![0..3, 5..8, 10..12], 100).expect("valid");
    // Virtual positions: [0,1,2, 5,6,7, 10,11]
    assert_eq!(sel.absolute_index(0, 100), Some(0));
    assert_eq!(sel.absolute_index(2, 100), Some(2));
    assert_eq!(sel.absolute_index(3, 100), Some(5));
    assert_eq!(sel.absolute_index(5, 100), Some(7));
    assert_eq!(sel.absolute_index(6, 100), Some(10));
    assert_eq!(sel.absolute_index(7, 100), Some(11));
    assert_eq!(sel.absolute_index(8, 100), None);
}

#[test]
fn ranges_absolute_index_empty() {
    let sel = Selector::ranges(Vec::<std::ops::Range<usize>>::new(), 100).expect("valid");
    assert_eq!(sel.absolute_index(0, 100), None);
}

// --- Compose with Ranges ---

#[test]
fn compose_all_ranges() {
    let ranges = Selector::ranges(vec![0..3, 5..7], 100).expect("valid");
    let result = Selector::all().compose(&ranges, 100).unwrap();
    let r = result.as_ranges().expect("expected Ranges");
    assert_eq!(r.len(), 2);
    assert_eq!(r[0], 0..3);
    assert_eq!(r[1], 5..7);
}

#[test]
fn compose_ranges_all() {
    let ranges = Selector::ranges(vec![0..3, 5..7], 100).expect("valid");
    let result = ranges.compose(&Selector::all(), 100).unwrap();
    let r = result.as_ranges().expect("expected Ranges");
    assert_eq!(r.len(), 2);
    assert_eq!(r[0], 0..3);
    assert_eq!(r[1], 5..7);
}

#[test]
fn compose_range_ranges() {
    // outer: [2..8), inner Ranges: [0..2, 4..5]
    // Offset each inner range by outer.start=2 → [2..4, 6..7]
    let outer = Selector::range(2..8, 100).expect("valid");
    let inner = Selector::ranges(vec![0..2, 4..5], 100).expect("valid");
    let result = outer.compose(&inner, 100).unwrap();
    let r = result.as_ranges().expect("expected Ranges");
    assert_eq!(r.len(), 2);
    assert_eq!(r[0], 2..4);
    assert_eq!(r[1], 6..7);
}

#[test]
fn compose_ranges_range() {
    // outer: Ranges([0..3, 5..8, 10..12]), virtual [0,1,2, 5,6,7, 10,11]
    // inner: Range(2..6) → virtual positions 2..6 → absolute [2, 5,6,7]
    // Result: Ranges([2..3, 5..8])
    let outer = Selector::ranges(vec![0..3, 5..8, 10..12], 100).expect("valid");
    let inner = Selector::range(2..6, 100).expect("valid");
    let result = outer.compose(&inner, 100).unwrap();
    let r = result.as_ranges().expect("expected Ranges");
    assert_eq!(r.len(), 2);
    assert_eq!(r[0], 2..3);
    assert_eq!(r[1], 5..8);
}

#[test]
fn compose_ranges_range_full_overlap() {
    // outer: Ranges([0..3, 5..8]), inner: Range(0..6) → take all
    let outer = Selector::ranges(vec![0..3, 5..8], 100).expect("valid");
    let inner = Selector::range(0..6, 100).expect("valid");
    let result = outer.compose(&inner, 100).unwrap();
    let r = result.as_ranges().expect("expected Ranges");
    assert_eq!(r.len(), 2);
    assert_eq!(r[0], 0..3);
    assert_eq!(r[1], 5..8);
}

#[test]
fn compose_ranges_range_within_single() {
    // outer: Ranges([0..10, 20..30]), inner: Range(1..3)
    // Virtual 1..3 falls within first range → Range(1..3)
    let outer = Selector::ranges(vec![0..10, 20..30], 100).expect("valid");
    let inner = Selector::range(1..3, 100).expect("valid");
    let result = outer.compose(&inner, 100).unwrap();
    assert_eq!(result.as_range(), Some(&(1..3)));
}

#[test]
fn compose_ranges_indices() {
    // outer: Ranges([0..3, 5..8]), virtual [0,1,2, 5,6,7]
    // inner: Indices([0, 3, 5]) → absolute [0, 5, 7]
    let outer = Selector::ranges(vec![0..3, 5..8], 100).expect("valid");
    let inner = Selector::indices(vec![0, 3, 5], 100).expect("valid");
    let result = outer.compose(&inner, 100).unwrap();
    let idx = result.as_indices().expect("expected Indices");
    assert_eq!(&**idx, &[0, 5, 7]);
}

#[test]
fn compose_indices_ranges() {
    // outer: Indices([10, 20, 30, 40, 50])
    // inner: Ranges([0..2, 3..5]) → flatten [0,1, 3,4] → [10,20, 40,50]
    let outer = Selector::indices(vec![10, 20, 30, 40, 50], 100).expect("valid");
    let inner = Selector::ranges(vec![0..2, 3..5], 100).expect("valid");
    let result = outer.compose(&inner, 100).unwrap();
    let idx = result.as_indices().expect("expected Indices");
    assert_eq!(&**idx, &[10, 20, 40, 50]);
}

#[test]
fn compose_ranges_ranges() {
    // outer: Ranges([0..3, 10..13]), virtual [0,1,2, 10,11,12]
    // inner: Ranges([1..2, 4..6])
    //   1..2 → slice outer → 1..2
    //   4..6 → slice outer → 11..13
    // Result: Ranges([1..2, 11..13])
    let outer = Selector::ranges(vec![0..3, 10..13], 100).expect("valid");
    let inner = Selector::ranges(vec![1..2, 4..6], 100).expect("valid");
    let result = outer.compose(&inner, 100).unwrap();
    let ranges = result.as_ranges().expect("expected Ranges");
    assert_eq!(ranges.len(), 2);
    assert_eq!(ranges[0], 1..2);
    assert_eq!(ranges[1], 11..13);
}

#[test]
fn slice_ranges() {
    let sel = Selector::ranges(vec![0..3, 5..8], 100).expect("valid");
    let result = sel.slice(1..4, 100).unwrap();
    // Virtual [0,1,2, 5,6,7], slice [1..4) → [1,2, 5]
    // Result: Ranges([1..3, 5..6])
    let r = result.as_ranges().expect("expected Ranges");
    assert_eq!(r.len(), 2);
    assert_eq!(r[0], 1..3);
    assert_eq!(r[1], 5..6);
}

#[test]
fn compose_ranges_range_empty() {
    let outer = Selector::ranges(vec![0..3, 5..8], 100).expect("valid");
    let inner = Selector::range(0..0, 100).expect("valid");
    let result = outer.compose(&inner, 100).unwrap();
    assert_eq!(result.len(100), 0);
}

// --- Edge cases ---

#[test]
fn empty_range() {
    let sel = Selector::range(5..5, 10).expect("valid");
    assert_eq!(sel.len(10), 0);
    assert!(sel.is_empty(10));
    let indices: Vec<usize> = sel.iter_indices(10).collect();
    assert!(indices.is_empty());
}

#[test]
fn empty_indices() {
    let sel = Selector::indices(Vec::<usize>::new(), 10).expect("valid");
    assert_eq!(sel.len(10), 0);
    assert!(sel.is_empty(10));
}
