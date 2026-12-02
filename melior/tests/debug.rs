//! Tests for the global debug state, which run apart from other tests using
//! MLIR.

use melior::utility;
use std::sync::Mutex;

static STATE: Mutex<()> = Mutex::new(());

#[test]
fn enable_global_debug() {
    let _guard = STATE.lock().unwrap();

    // SAFETY: Tests in this binary access the global debug state only while
    // they hold its lock.
    unsafe {
        utility::enable_global_debug(true);
        assert!(utility::is_global_debug_enabled());

        utility::enable_global_debug(false);
        assert!(!utility::is_global_debug_enabled());
    }
}

#[test]
fn set_global_debug_type() {
    let _guard = STATE.lock().unwrap();

    // SAFETY: Tests in this binary access the global debug state only while
    // they hold its lock.
    unsafe { utility::set_global_debug_type(c"foo") };

    assert!(!utility::is_current_debug_type(c"bar"));
}

#[test]
fn set_global_debug_types() {
    let _guard = STATE.lock().unwrap();

    // SAFETY: Tests in this binary access the global debug state only while
    // they hold its lock.
    unsafe {
        utility::set_global_debug_types(&[]);
        utility::set_global_debug_types(&[c"foo", c"bar"]);
    }

    assert!(!utility::is_current_debug_type(c"baz"));
}
