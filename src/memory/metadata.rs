//! Caller-authored metadata conventions: `source`, `event_at`, `tags`, `aliases`.
//!
//! These keys live in the ordinary `metadata` JSON and replicate in `memory.put` like
//! any other metadata; they are set at creation and changed only by superseding the
//! memory. They are validated only where they are *authored locally* (the MCP store
//! handler). Import and remote apply accept any legacy metadata shape, so a stricter
//! rule here can never stall sync; values that don't parse are simply not used.

use serde_json::Value;

/// Maximum length of `metadata.source`, in characters.
pub const SOURCE_MAX_CHARS: usize = 512;

/// Validate the conventional keys of locally authored metadata. Other keys, and
/// non-object metadata, are left alone.
pub fn validate_caller_metadata(meta: &Value) -> Result<(), String> {
    let Some(obj) = meta.as_object() else {
        return Ok(());
    };
    if obj.contains_key("derived_from") {
        return Err(
            "metadata.derived_from is set only by consolidate_memories, which checks the sources; don't supply it"
                .into(),
        );
    }
    if let Some(v) = obj.get("source") {
        let s = v
            .as_str()
            .ok_or("metadata.source must be a string (a file path, URL, ticket or commit)")?;
        if s.chars().count() > SOURCE_MAX_CHARS {
            return Err(format!(
                "metadata.source must be at most {SOURCE_MAX_CHARS} characters"
            ));
        }
        if looks_like_credential(s) {
            return Err(
                "metadata.source looks like it contains a credential; store a locator without secrets"
                    .into(),
            );
        }
    }
    if let Some(v) = obj.get("event_at") {
        let s = v
            .as_str()
            .ok_or("metadata.event_at must be an ISO 8601 string")?;
        if parse_iso8601(s).is_none() {
            return Err(format!(
                "metadata.event_at must be ISO 8601 (e.g. 2026-03-01 or 2026-03-01T12:00:00Z), got {s:?}"
            ));
        }
    }
    for key in ["tags", "aliases"] {
        if let Some(v) = obj.get(key) {
            let ok = v.as_array().is_some_and(|a| a.iter().all(Value::is_string));
            if !ok {
                return Err(format!("metadata.{key} must be an array of strings"));
            }
        }
    }
    Ok(())
}

/// `metadata.source`, if it is a string.
pub fn source_of(meta: Option<&Value>) -> Option<String> {
    meta?.get("source")?.as_str().map(str::to_string)
}

/// Parse an ISO 8601 date or date-time to UTC: a date (`2026-03-01`, midnight UTC),
/// or a date-time with minutes or seconds (optional fraction), with `Z`, `±HH:MM` or
/// no offset (taken as UTC). Fields must be zero-padded and the year four
/// digits; surrounding whitespace is rejected.
pub fn parse_iso8601(s: &str) -> Option<chrono::DateTime<chrono::Utc>> {
    use chrono::{DateTime, NaiveDate, NaiveDateTime, TimeZone, Utc};
    let b = s.as_bytes();
    let digits =
        |r: std::ops::Range<usize>| r.clone().all(|i| b.get(i).is_some_and(u8::is_ascii_digit));
    if !(b.len() >= 10
        && digits(0..4)
        && b[4] == b'-'
        && digits(5..7)
        && b[7] == b'-'
        && digits(8..10))
    {
        return None;
    }
    if b.len() == 10 {
        return NaiveDate::parse_from_str(s, "%Y-%m-%d")
            .ok()
            .and_then(|d| d.and_hms_opt(0, 0, 0))
            .map(|t| Utc.from_utc_datetime(&t));
    }
    if b[10] != b'T' || !(digits(11..13) && b.get(13) == Some(&b':') && digits(14..16)) {
        return None;
    }
    // With an offset: normalize `Z` to `+00:00` and try both offset spellings.
    let z = s.strip_suffix('Z').map(|r| format!("{r}+00:00"));
    let with_offset = z.as_deref().unwrap_or(s);
    // Offsets must be `±HH:MM` (or `Z`): that is what SQLite's date functions, which
    // derive the filter keys, understand. (chrono's `%:z` would also take `±HHMM`.)
    if let Some(i) = s[16..].rfind(['+', '-']).map(|i| i + 16) {
        let off = &b[i..];
        let ok = off.len() == 6
            && off[1..3].iter().all(u8::is_ascii_digit)
            && off[3] == b':'
            && off[4..6].iter().all(u8::is_ascii_digit);
        if !ok {
            return None;
        }
    }
    for fmt in ["%Y-%m-%dT%H:%M:%S%.f%:z", "%Y-%m-%dT%H:%M%:z"] {
        if let Ok(t) = DateTime::parse_from_str(with_offset, fmt) {
            return Some(t.with_timezone(&Utc));
        }
    }
    for fmt in ["%Y-%m-%dT%H:%M:%S%.f", "%Y-%m-%dT%H:%M"] {
        if let Ok(t) = NaiveDateTime::parse_from_str(s, fmt) {
            return Some(Utc.from_utc_datetime(&t));
        }
    }
    None
}

/// A conservative credential check: URL userinfo with a password, `key=value` pairs
/// for common secret names, auth headers, private-key blocks, and well-known token
/// prefixes.
pub fn looks_like_credential(s: &str) -> bool {
    let lower = s.to_ascii_lowercase();
    if ["authorization:", "-----begin", "x-api-key"]
        .iter()
        .any(|p| lower.contains(p))
    {
        return true;
    }
    // `bearer <token-shaped word>`
    if let Some(i) = lower.find("bearer ") {
        let next = s[i + 7..].split_whitespace().next().unwrap_or("");
        if next.len() >= 8
            && next
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || "-._~+/=".contains(c))
        {
            return true;
        }
    }
    // Secret-named parameters, as whole names: `password=x`, `api-key: x`, `?sig=x`.
    const NAMES: [&str; 14] = [
        "password",
        "passwd",
        "pwd",
        "token",
        "access_token",
        "secret",
        "client_secret",
        "api_key",
        "api-key",
        "apikey",
        "access_key",
        "sig",
        "key",
        "private_key",
    ];
    let bytes = lower.as_bytes();
    for name in NAMES {
        let mut from = 0;
        while let Some(off) = lower[from..].find(name) {
            let start = from + off;
            let end = start + name.len();
            let boundary_before = start == 0
                || matches!(
                    bytes[start - 1],
                    b'?' | b'&' | b';' | b' ' | b'\t' | b'"' | b'\'' | b','
                );
            let sep = bytes.get(end).copied();
            let value_follows = match sep {
                Some(b'=') => bytes
                    .get(end + 1)
                    .is_some_and(|c| !c.is_ascii_whitespace() && *c != b'&'),
                Some(b':') => lower[end + 1..]
                    .trim_start()
                    .chars()
                    .next()
                    .is_some_and(|c| !c.is_whitespace()),
                _ => false,
            };
            if boundary_before && value_follows {
                return true;
            }
            from = start + 1;
        }
    }
    // scheme://user:password@host (the password may contain '/').
    let mut rest = s;
    while let Some(i) = rest.find("://") {
        let after = &rest[i + 3..];
        let end = after
            .find(|c: char| c.is_whitespace())
            .unwrap_or(after.len());
        let candidate = &after[..end];
        if let Some(at) = candidate.find('@') {
            let userinfo = &candidate[..at];
            if userinfo.contains(':') && !userinfo.contains('?') && !userinfo.contains('#') {
                return true;
            }
        }
        rest = after;
    }
    s.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '-' || c == '.'))
        .any(is_token_like)
}

fn is_token_like(w: &str) -> bool {
    let body = |t: &str, min: usize| {
        t.len() >= min
            && t.chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
    };
    const PREFIXES: [(&str, usize); 16] = [
        ("ghp_", 20),
        ("gho_", 20),
        ("ghs_", 20),
        ("ghu_", 20),
        ("ghr_", 20),
        ("github_pat_", 20),
        ("glpat-", 20),
        ("xoxa-", 10),
        ("xoxb-", 10),
        ("xoxp-", 10),
        ("xoxr-", 10),
        ("sk-", 20),
        ("sk_live_", 16),
        ("sk_test_", 16),
        ("rk_live_", 16),
        ("AIza", 30),
    ];
    if PREFIXES
        .iter()
        .any(|(p, min)| w.strip_prefix(p).is_some_and(|t| body(t, *min)))
    {
        return true;
    }
    if w.len() == 20
        && (w.starts_with("AKIA") || w.starts_with("ASIA"))
        && w[4..]
            .chars()
            .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit())
    {
        return true;
    }
    // JWT: base64url header starting {"  ->  eyJ..., with at least two dots.
    w.starts_with("eyJ") && w.matches('.').count() >= 2 && w.len() >= 30
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn accepts_locators_and_conventional_shapes() {
        for source in [
            "src/memory/search.rs:120",
            "https://github.com/org/repo/pull/12",
            "PROJ-123",
            "commit 4a389f2",
            "https://user@example.com/path",
            "https://www.googleapis.com/drive/v3/files?pageToken=abc",
            "https://api.example.com/items?continuation_token=xyz",
            "docs/notes on Bearer auth.md",
            "src/auth/token.rs:42",
            "monkey=banana",
            "https://example.com/keys/list",
        ] {
            assert_eq!(
                validate_caller_metadata(&json!({ "source": source })),
                Ok(()),
                "{source}"
            );
        }
        assert!(
            validate_caller_metadata(&json!({
                "event_at": "2026-03-01",
                "tags": ["a", "b"],
                "aliases": [],
                "other": {"anything": 1}
            }))
            .is_ok()
        );
        assert!(validate_caller_metadata(&json!("not an object")).is_ok());
    }

    #[test]
    fn rejects_credentials_bad_lengths_and_shapes() {
        // Token-shaped fixtures are assembled at runtime so secret scanners don't flag
        // the source file.
        let samples = [
            "https://alice:hunter2@example.com/repo".to_string(),
            "config with password=abc".to_string(),
            "Authorization: Bearer abcdef".to_string(),
            format!("ghp_{}", "abcdefghijklmnopqrstuvwxyz0123"),
            format!("AKIA{}", "ABCDEFGHIJKLMNOP"),
            format!("xoxb-{}", "1234567890-abcdef"),
            format!("-----BEGIN {} PRIVATE KEY-----", "OPENSSH"),
            "password: hunter2".to_string(),
            "api-key=abc123".to_string(),
            "x-api-key: abc".to_string(),
            "https://acct.blob.core.windows.net/c/f?sv=2020&sig=abcDEF123".to_string(),
            "https://maps.example.com/api?key=abc123".to_string(),
            format!("eyJhbGciOiJIUzI1NiJ9.{}.sig", "eyJzdWIiOiIxMjM0NTY3ODkwIn0"),
            format!("sk_live_{}", "abcdefghijklmnop1234"),
            format!("ghu_{}", "abcdefghijklmnopqrstuvwxyz"),
            format!("AIza{}", "SyAabcdefghijklmnopqrstuvwxyz0123"),
            format!("xoxa-{}", "1234567890-abc"),
            format!("https://u:p/{}@host.example/repo", "ss"),
            format!("Bearer {}", "abcdefgh12345678"),
        ];
        for bad in &samples {
            let err = validate_caller_metadata(&json!({ "source": bad })).unwrap_err();
            assert!(err.contains("credential"), "{bad}: {err}");
        }
        let long = "x".repeat(SOURCE_MAX_CHARS + 1);
        assert!(validate_caller_metadata(&json!({ "source": long })).is_err());
        assert!(validate_caller_metadata(&json!({ "source": 5 })).is_err());
        assert!(validate_caller_metadata(&json!({ "event_at": "last week" })).is_err());
        assert!(validate_caller_metadata(&json!({ "tags": "a,b" })).is_err());
        assert!(validate_caller_metadata(&json!({ "aliases": [1] })).is_err());
    }

    #[test]
    fn iso8601_forms() {
        for ok in [
            "2026-03-01T12:00:00+02:00",
            "2026-03-01T12:00:00.5Z",
            "2026-03-01T12:00Z",
            "2026-03-01T12:00+02:00",
            "2026-03-01T12:00:00",
            "2026-03-01T12:00",
            "2026-03-01",
        ] {
            assert!(parse_iso8601(ok).is_some(), "{ok}");
        }
        for bad in [
            "03/01/2026",
            "2026-3-1",
            "1-03-01",
            " 2026-03-01",
            "2026-03-01 ",
            "+12026-03-01",
            "2026-03-01T1:00",
            "2026-03-01T12:00:00+0200",
            "2026-02-30",
            "last week",
        ] {
            assert!(parse_iso8601(bad).is_none(), "{bad}");
        }
        assert_eq!(
            parse_iso8601("2026-03-01T12:00+02:00"),
            parse_iso8601("2026-03-01T10:00:00Z")
        );
    }
}
