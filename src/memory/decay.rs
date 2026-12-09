//! Wall-clock confidence decay.
//!
//! Stored `confidence` is a *base* value. It changes only through explicit actions
//! (the value set at creation, dedup boosts); decay never writes it. Effective
//! confidence is computed when read:
//!
//! ```text
//! effective = base * 0.5 ^ (age_days / half_life_days)
//! age       = now - max(coalesce(last_accessed, created_at), decay_epoch)
//! ```
//!
//! `last_accessed` is the last *local* touch: a recall, a dedup hit on `store_memory`,
//! or the memory's arrival on this machine through import or sync. `decay_epoch` is a local `schema_meta` value written
//! when a database that already held memories was upgraded to schema v5: their stored
//! confidences already include the per-run decay applied before then, so age is not
//! charged twice. Nothing here is replicated.

use chrono::{DateTime, Utc};
use rusqlite::Connection;

/// Per-type half-lives, in days. Defaults match the old weekly per-run factors
/// (0.95 / 0.99 per week ≈ 95 / 483 days).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HalfLives {
    /// Episodic memories.
    pub episodic_days: f64,
    /// Semantic, procedural and entity memories.
    pub semantic_days: f64,
}

impl Default for HalfLives {
    fn default() -> Self {
        Self {
            episodic_days: 95.0,
            semantic_days: 480.0,
        }
    }
}

impl From<&crate::config::MaintenanceConfig> for HalfLives {
    fn from(c: &crate::config::MaintenanceConfig) -> Self {
        Self {
            episodic_days: c.episodic_half_life_days,
            semantic_days: c.semantic_half_life_days,
        }
    }
}

impl HalfLives {
    /// Half-life for a memory type string (`"episodic"`, `"semantic"`, ...).
    pub fn for_type(&self, memory_type: &str) -> f64 {
        if memory_type == "episodic" {
            self.episodic_days
        } else {
            self.semantic_days
        }
    }
}

/// Everything needed to evaluate decay for one operation: the half-lives, this
/// database's decay epoch, and a single `now` captured once per operation.
#[derive(Debug, Clone, Copy)]
pub struct DecayClock {
    pub half_lives: HalfLives,
    pub epoch: Option<DateTime<Utc>>,
    pub now: DateTime<Utc>,
}

impl DecayClock {
    /// Read the epoch from `conn` and capture `now`.
    pub fn load(conn: &Connection, half_lives: HalfLives, now: DateTime<Utc>) -> Self {
        Self {
            half_lives,
            epoch: decay_epoch(conn),
            now,
        }
    }

    /// Effective confidence for a stored row.
    pub fn effective(
        &self,
        memory_type: &str,
        base: f64,
        last_accessed: Option<&str>,
        created_at: &str,
    ) -> Effective {
        effective(
            base,
            last_accessed,
            created_at,
            self.now,
            self.half_lives.for_type(memory_type),
            self.epoch,
        )
    }
}

/// Result of a decay evaluation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Effective {
    /// Effective confidence in `[0, base]`.
    pub value: f64,
    /// `false` if the row's timestamps could not be parsed. The value is then the base
    /// (age 0) for ranking, and callers that delete must skip the row.
    pub timestamps_valid: bool,
}

/// Parse an RFC 3339 timestamp (any offset) to UTC.
pub fn parse_ts(ts: &str) -> Option<DateTime<Utc>> {
    DateTime::parse_from_rfc3339(ts)
        .ok()
        .map(|t| t.with_timezone(&Utc))
}

/// The pure decay function. `half_life_days` must be finite and positive (config
/// validation guarantees this); anything else is treated as "no decay".
pub fn effective(
    base: f64,
    last_accessed: Option<&str>,
    created_at: &str,
    now: DateTime<Utc>,
    half_life_days: f64,
    epoch: Option<DateTime<Utc>>,
) -> Effective {
    let touch = match last_accessed {
        Some(ts) => parse_ts(ts),
        None => parse_ts(created_at),
    };
    let Some(touch) = touch else {
        return Effective {
            value: base,
            timestamps_valid: false,
        };
    };
    let touch = match epoch {
        Some(e) if e > touch => e,
        _ => touch,
    };
    if !(half_life_days.is_finite() && half_life_days > 0.0) {
        return Effective {
            value: base,
            timestamps_valid: true,
        };
    }
    // Clamp: a future timestamp (clock skew) never raises confidence above base.
    let age_ms = (now - touch).num_milliseconds().max(0) as f64;
    let age_days = age_ms / 86_400_000.0;
    Effective {
        value: base * 0.5f64.powf(age_days / half_life_days),
        timestamps_valid: true,
    }
}

/// This database's decay epoch, if any. `"0"` or a missing key means none.
pub fn decay_epoch(conn: &Connection) -> Option<DateTime<Utc>> {
    let raw: String = conn
        .query_row(
            "SELECT value FROM schema_meta WHERE key = 'decay_epoch'",
            [],
            |r| r.get(0),
        )
        .ok()?;
    if raw == "0" { None } else { parse_ts(&raw) }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(s: &str) -> DateTime<Utc> {
        parse_ts(s).unwrap()
    }

    const T0: &str = "2026-01-01T00:00:00+00:00";

    fn eff_after_days(days: f64, half_life: f64) -> f64 {
        let now = at(T0) + chrono::Duration::milliseconds((days * 86_400_000.0) as i64);
        effective(1.0, None, T0, now, half_life, None).value
    }

    #[test]
    fn halves_every_half_life() {
        for hl in [95.0, 480.0] {
            assert!((eff_after_days(0.0, hl) - 1.0).abs() < 1e-12);
            assert!((eff_after_days(hl, hl) - 0.5).abs() < 1e-9);
            assert!((eff_after_days(10.0 * hl, hl) - 0.5f64.powi(10)).abs() < 1e-9);
        }
    }

    #[test]
    fn sub_day_and_extreme_ages() {
        let half_day = eff_after_days(0.5, 95.0);
        assert!(half_day < 1.0 && half_day > 0.99);
        let ancient = eff_after_days(1.0e6, 1.0);
        assert_eq!(ancient, 0.0, "underflows cleanly to zero");
    }

    #[test]
    fn future_timestamp_never_raises_confidence() {
        let e = effective(0.7, None, "2030-01-01T00:00:00Z", at(T0), 95.0, None);
        assert_eq!(e.value, 0.7);
        assert!(e.timestamps_valid);
    }

    #[test]
    fn malformed_or_empty_timestamps_mean_no_decay_and_invalid() {
        for bad in ["", "yesterday", "2026-13-45"] {
            let e = effective(0.3, None, bad, at(T0), 95.0, None);
            assert_eq!(e.value, 0.3);
            assert!(!e.timestamps_valid, "{bad:?}");
            let e = effective(0.3, Some(bad), T0, at(T0), 95.0, None);
            assert!(!e.timestamps_valid, "last_accessed {bad:?}");
        }
    }

    #[test]
    fn timezone_offsets_are_respected() {
        // 2026-01-01T05:00+05:00 is T0 in UTC: age 0.
        let e = effective(1.0, None, "2026-01-01T05:00:00+05:00", at(T0), 95.0, None);
        assert!((e.value - 1.0).abs() < 1e-12);
    }

    #[test]
    fn last_accessed_takes_precedence_over_created_at() {
        let now = at("2026-04-06T00:00:00Z"); // 95 days after T0
        let never = effective(1.0, None, T0, now, 95.0, None).value;
        let recent = effective(1.0, Some("2026-04-06T00:00:00Z"), T0, now, 95.0, None).value;
        assert!((never - 0.5).abs() < 1e-9);
        assert!((recent - 1.0).abs() < 1e-12);
    }

    #[test]
    fn epoch_caps_age() {
        let now = at("2026-04-06T00:00:00Z");
        let epoch = Some(now);
        let e = effective(0.4, None, "2020-01-01T00:00:00Z", now, 95.0, epoch);
        assert_eq!(e.value, 0.4);
    }

    #[test]
    fn zero_base_stays_zero() {
        assert_eq!(effective(0.0, None, T0, at(T0), 95.0, None).value, 0.0);
    }

    #[test]
    fn non_positive_half_life_means_no_decay() {
        for hl in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let now = at("2027-01-01T00:00:00Z");
            assert_eq!(effective(0.8, None, T0, now, hl, None).value, 0.8);
        }
    }
}
