//! Clock and ID seam for every write path.
//!
//! Production reads the real clock and generates random UUID v7s. `loci eval` pins
//! both for the current thread, so a fixture run is reproducible: timestamps come from
//! the fixture and IDs are UUID v7s built from the pinned time plus a counter (still
//! time-ordered). Crate-internal; nothing here is reachable through MCP.

use chrono::{DateTime, Utc};
use std::cell::RefCell;

struct Pinned {
    now: DateTime<Utc>,
    seq: u64,
}

thread_local! {
    static PINNED: RefCell<Option<Pinned>> = const { RefCell::new(None) };
}

/// The current time: the pinned time if this thread has one, else the real clock.
pub(crate) fn now() -> DateTime<Utc> {
    PINNED
        .with(|p| p.borrow().as_ref().map(|p| p.now))
        .unwrap_or_else(Utc::now)
}

/// A new UUID v7, as a string. Pinned: built from the pinned time and a per-thread
/// counter, so IDs are deterministic and still sort in creation order.
pub(crate) fn new_id() -> String {
    PINNED
        .with(|p| {
            p.borrow_mut().as_mut().map(|p| {
                p.seq += 1;
                let ms = u64::try_from(p.now.timestamp_millis()).unwrap_or(0);
                let mut rand = [0u8; 10];
                rand[2..].copy_from_slice(&p.seq.to_be_bytes());
                uuid::Builder::from_unix_timestamp_millis(ms, &rand)
                    .into_uuid()
                    .to_string()
            })
        })
        .unwrap_or_else(|| uuid::Uuid::now_v7().to_string())
}

/// Pins the clock for this thread until dropped, restoring the previous state.
pub(crate) struct PinGuard {
    previous: Option<Pinned>,
    /// `!Send`: the guard must be dropped on the thread it pinned.
    _not_send: std::marker::PhantomData<*const ()>,
}

/// Pin this thread's clock at `now`, with the ID counter at zero.
pub(crate) fn pin(now: DateTime<Utc>) -> PinGuard {
    let previous = PINNED.with(|p| p.borrow_mut().replace(Pinned { now, seq: 0 }));
    PinGuard {
        previous,
        _not_send: std::marker::PhantomData,
    }
}

/// Move a pinned clock to `now`, keeping the ID counter. No-op if not pinned.
pub(crate) fn set(now: DateTime<Utc>) {
    PINNED.with(|p| {
        if let Some(p) = p.borrow_mut().as_mut() {
            p.now = now;
        }
    });
}

impl Drop for PinGuard {
    fn drop(&mut self) {
        let previous = self.previous.take();
        PINNED.with(|p| *p.borrow_mut() = previous);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t(s: &str) -> DateTime<Utc> {
        DateTime::parse_from_rfc3339(s).unwrap().with_timezone(&Utc)
    }

    #[test]
    fn pinned_time_and_ids_are_deterministic_and_ordered() {
        let run = || {
            let _g = pin(t("2026-01-01T00:00:00Z"));
            let a = (now(), new_id(), new_id());
            set(t("2026-01-02T00:00:00Z"));
            (a, now(), new_id())
        };
        let (first, second) = (run(), run());
        assert_eq!(first, second);
        let ((n0, id1, id2), n1, id3) = first;
        assert_eq!(n0, t("2026-01-01T00:00:00Z"));
        assert_eq!(n1, t("2026-01-02T00:00:00Z"));
        assert!(id1 < id2 && id2 < id3, "{id1} {id2} {id3}");
        assert_eq!(uuid::Uuid::parse_str(&id1).unwrap().get_version_num(), 7);
    }

    #[test]
    fn unpinned_uses_the_real_clock_and_the_guard_restores() {
        let before = Utc::now();
        assert!(now() >= before);
        {
            let _g = pin(t("2000-01-01T00:00:00Z"));
            assert_eq!(now(), t("2000-01-01T00:00:00Z"));
        }
        assert!(now() >= before);
    }
}
