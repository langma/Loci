//! Date and metadata filters shared by `list_memories` and `recall_memory`.
//!
//! Dates compare on the derived UTC keys of schema v6 (`created_utc`, `event_utc`), so
//! offsets never matter and stored timestamps are never rewritten. `*_after` is
//! inclusive, `*_before` exclusive. `tags` / `aliases` match if the memory's array holds
//! any of the given strings; `source` matches exactly. Memories whose metadata doesn't
//! have the conventional shape simply don't match a filter on that key.

use serde::Serialize;
use serde_json::Value;

/// Optional date and metadata constraints. The default matches everything.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct MetaFilter {
    /// Normalized UTC key (`YYYY-MM-DDTHH:MM:SS.SSSZ`); inclusive.
    pub created_after: Option<String>,
    /// Normalized UTC key; exclusive.
    pub created_before: Option<String>,
    /// Normalized UTC key on `metadata.event_at`; inclusive.
    pub event_after: Option<String>,
    /// Normalized UTC key on `metadata.event_at`; exclusive.
    pub event_before: Option<String>,
    /// Exact `metadata.source`.
    pub source: Option<String>,
    /// Any of these in `metadata.tags`.
    pub tags: Vec<String>,
    /// Any of these in `metadata.aliases`.
    pub aliases: Vec<String>,
}

/// Raw, caller-supplied filter values (ISO 8601 dates as typed).
#[derive(Debug, Default, Clone)]
pub struct MetaFilterInput<'a> {
    pub created_after: Option<&'a str>,
    pub created_before: Option<&'a str>,
    pub event_after: Option<&'a str>,
    pub event_before: Option<&'a str>,
    pub source: Option<&'a str>,
    pub tags: Option<&'a [String]>,
    pub aliases: Option<&'a [String]>,
}

/// Normalize an ISO 8601 date or date-time to the derived-key format.
pub fn date_key(name: &str, value: &str) -> Result<String, String> {
    super::metadata::parse_iso8601(value)
        .map(|t| t.format("%Y-%m-%dT%H:%M:%S%.3fZ").to_string())
        .ok_or_else(|| {
            format!(
                "{name} must be ISO 8601 (e.g. 2026-03-01 or 2026-03-01T12:00:00Z), got {value:?}"
            )
        })
}

impl MetaFilter {
    /// Validate and normalize caller input.
    pub fn parse(input: &MetaFilterInput<'_>) -> Result<Self, String> {
        let key = |name: &str, v: Option<&str>| v.map(|v| date_key(name, v)).transpose();
        Ok(Self {
            created_after: key("created_after", input.created_after)?,
            created_before: key("created_before", input.created_before)?,
            event_after: key("event_after", input.event_after)?,
            event_before: key("event_before", input.event_before)?,
            source: input.source.map(str::to_string),
            tags: input.tags.map(<[String]>::to_vec).unwrap_or_default(),
            aliases: input.aliases.map(<[String]>::to_vec).unwrap_or_default(),
        })
    }

    /// Whether any constraint is set.
    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }

    /// Why a row fails the filter (`date_filter` or `metadata_filter`), or `None`.
    pub fn exclusion(
        &self,
        created_utc: &str,
        event_utc: Option<&str>,
        metadata: Option<&Value>,
    ) -> Option<&'static str> {
        let in_range = |k: &str, after: &Option<String>, before: &Option<String>| {
            after.as_deref().is_none_or(|a| k >= a) && before.as_deref().is_none_or(|b| k < b)
        };
        if (self.created_after.is_some() || self.created_before.is_some())
            && (created_utc.is_empty()
                || !in_range(created_utc, &self.created_after, &self.created_before))
        {
            return Some("date_filter");
        }
        if self.event_after.is_some() || self.event_before.is_some() {
            match event_utc {
                Some(k) if in_range(k, &self.event_after, &self.event_before) => {}
                _ => return Some("date_filter"),
            }
        }
        if let Some(want) = &self.source
            && metadata
                .and_then(|m| m.get("source"))
                .and_then(Value::as_str)
                != Some(want)
        {
            return Some("metadata_filter");
        }
        let any_of = |key: &str, wanted: &[String]| {
            wanted.is_empty()
                || metadata
                    .and_then(|m| m.get(key))
                    .and_then(Value::as_array)
                    .is_some_and(|a| {
                        a.iter()
                            .filter_map(Value::as_str)
                            .any(|v| wanted.iter().any(|w| w == v))
                    })
        };
        if !any_of("tags", &self.tags) || !any_of("aliases", &self.aliases) {
            return Some("metadata_filter");
        }
        None
    }

    /// SQL predicates (over alias `m`) and their parameters, for listing.
    pub(crate) fn sql(&self) -> (Vec<String>, Vec<rusqlite::types::Value>) {
        use rusqlite::types::Value as V;
        let mut clauses = Vec::new();
        let mut params = Vec::new();
        let mut date = |col: &str, op: &str, v: &Option<String>, clauses: &mut Vec<String>| {
            if let Some(v) = v {
                clauses.push(format!(
                    "m.{col} IS NOT NULL AND m.{col} <> '' AND m.{col} {op} ?"
                ));
                params.push(V::Text(v.clone()));
            }
        };
        date("created_utc", ">=", &self.created_after, &mut clauses);
        date("created_utc", "<", &self.created_before, &mut clauses);
        date("event_utc", ">=", &self.event_after, &mut clauses);
        date("event_utc", "<", &self.event_before, &mut clauses);
        if let Some(s) = &self.source {
            clauses.push(
                "json_valid(m.metadata) AND json_type(m.metadata, '$.source') = 'text' \
                 AND json_extract(m.metadata, '$.source') = ?"
                    .into(),
            );
            params.push(V::Text(s.clone()));
        }
        for (key, wanted) in [("tags", &self.tags), ("aliases", &self.aliases)] {
            if wanted.is_empty() {
                continue;
            }
            let marks = vec!["?"; wanted.len()].join(", ");
            clauses.push(format!(
                "EXISTS (SELECT 1 FROM json_each(CASE WHEN json_valid(m.metadata) \
                 AND json_type(m.metadata, '$.{key}') = 'array' \
                 THEN json_extract(m.metadata, '$.{key}') ELSE '[]' END) \
                 WHERE type = 'text' AND value IN ({marks}))"
            ));
            params.extend(wanted.iter().cloned().map(V::Text));
        }
        (clauses, params)
    }
}
