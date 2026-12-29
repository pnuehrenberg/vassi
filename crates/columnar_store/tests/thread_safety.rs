//! Thread safety integration tests.
//!
//! These tests verify that DataStore and views can be safely shared across threads.

use columnar_store::{CollectionView, DataStore, F64, Selector, TypedKey};
use std::sync::Arc;

mod common;

/// Thread safety integration test - verifies data can be sent to another thread.
#[test]
fn can_send_to_thread() {
    let store = common::simple_store();
    let view = CollectionView::new(Arc::clone(&store));

    // Send to another thread and verify we can read data
    let handle = std::thread::spawn(move || {
        let x_key = TypedKey::<F64>::new("x");
        view.column_values(&x_key).unwrap()
    });

    let result = handle.join().unwrap();
    assert_eq!(result, vec![10.0, 20.0, 30.0]);
}

/// Compile-time assertion that Arc<DataStore> is Send + Sync
#[test]
fn datastore_is_send_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<DataStore>();
    assert_send_sync::<Arc<DataStore>>();
}

/// Compile-time assertion that CollectionView is Send + Sync
#[test]
fn views_are_send_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<CollectionView>();
}

/// Compile-time assertion that Selector is Send + Sync
#[test]
fn selector_is_send_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Selector>();
}
