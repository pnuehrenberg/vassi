//! Thread safety integration tests.
//!
//! These tests verify that views can be safely shared across threads.

use columnar_store::{CollectionView, F64, Selector, TypedKey};
use trajectory::{
    Complete, MaybeIncomplete, MaybeUnsorted, Sorted, TimestampedView, TrajectoryView,
};

mod common;

/// Thread safety integration test - verifies data can be sent to another thread.
#[test]
fn can_send_to_thread() {
    let (store, _schema) = common::simple_store();
    let view = CollectionView::new(store);

    // Send to another thread and verify we can read data
    let handle = std::thread::spawn(move || {
        let x_key = TypedKey::<F64>::new("x");
        view.column_values(&x_key).expect("column")
    });

    let result = handle.join().expect("thread join");
    assert_eq!(result, vec![10.0, 20.0, 30.0]);
}

/// Compile-time assertion that all view types are Send + Sync
#[test]
fn views_are_send_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<CollectionView>();
    assert_send_sync::<TimestampedView<MaybeUnsorted>>();
    assert_send_sync::<TimestampedView<Sorted>>();
    assert_send_sync::<TrajectoryView<MaybeIncomplete>>();
    assert_send_sync::<TrajectoryView<Complete>>();
}

/// Compile-time assertion that Selector is Send + Sync
#[test]
fn selector_is_send_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Selector>();
}
