//! Plan step 7 (part b): `list_memories` with keyset pagination, date and metadata
//! filters on list and recall, and the local alias/tag index (schema v6). All content
//! is synthetic.

mod helpers;

use helpers::{test_db, test_embedding};
use loci::config::{LociConfig, MaintenanceConfig};
use loci::embedding::EmbeddingProvider;
use loci::memory::filters::{MetaFilter, MetaFilterInput};
use loci::memory::forget::forget_memory;
use loci::memory::list::{ListFilter, StateFilter, list_memories};
use loci::memory::search::{RetrievalMode, SearchConfig, SearchFilter, recall_by_query};
use loci::memory::store::{NewMemory, store_new_memory};
use loci::memory::types::{MemoryType, Scope};
use rusqlite::Connection;
use serde_json::{Value, json};
use std::collections::HashSet;

struct Mem<'a> {
    content: &'a str,
    t: MemoryType,
    scope: Scope,
    group: &'a str,
    created_at: Option<&'a str>,
    meta: Option<Value>,
    seed: u8,
}

impl Default for Mem<'_> {
    fn default() -> Self {
        Mem {
            content: "synthetic memory",
            t: MemoryType::Semantic,
            scope: Scope::Global,
            group: "g",
            created_at: None,
            meta: None,
            seed: 1,
        }
    }
}

fn put(conn: &mut Connection, m: Mem<'_>) -> String {
    let mut new = NewMemory::new(m.content, m.t, m.scope, Some(m.group), 1.0, m.meta.as_ref());
    new.created_at = m.created_at;
    store_new_memory(conn, &new, &test_embedding(m.seed), None)
        .unwrap()
        .id
}

fn meta(input: MetaFilterInput<'_>) -> MetaFilter {
    MetaFilter::parse(&input).unwrap()
}

fn list_all(conn: &Connection, filter: &ListFilter, page: usize) -> Vec<String> {
    let mut out = Vec::new();
    let mut cursor: Option<String> = None;
    loop {
        let p = list_memories(conn, filter, page, cursor.as_deref()).unwrap();
        out.extend(p.items.into_iter().map(|i| i.id));
        match p.next_cursor {
            Some(c) => cursor = Some(c),
            None => return out,
        }
    }
}

fn group_filter(group: &str) -> ListFilter {
    ListFilter {
        group: group.into(),
        ..ListFilter::default()
    }
}

#[test]
fn listing_is_newest_first_across_offsets_and_pages() {
    let mut conn = test_db();
    // 12:00-12:00 is 00:00Z the next day: newer than 23:00Z despite sorting first as text.
    let late = put(
        &mut conn,
        Mem {
            created_at: Some("2026-01-01T12:00:00-12:00"),
            ..Mem::default()
        },
    );
    let early = put(
        &mut conn,
        Mem {
            created_at: Some("2026-01-01T23:00:00+00:00"),
            ..Mem::default()
        },
    );
    let mut ids = Vec::new();
    for i in 0..23 {
        let ts = format!("2025-06-{:02}T10:00:00+00:00", i + 1);
        ids.push(put(
            &mut conn,
            Mem {
                created_at: Some(&ts),
                seed: 10 + i as u8,
                ..Mem::default()
            },
        ));
    }
    let all = list_all(&conn, &group_filter("g"), 10);
    assert_eq!(all.len(), 25);
    assert_eq!(&all[..2], &[late, early]);
    ids.reverse();
    assert_eq!(&all[2..], &ids[..]);
    // Page sizes don't change the sequence.
    assert_eq!(list_all(&conn, &group_filter("g"), 7), all);
}

#[test]
fn pagination_has_no_duplicates_or_skips_when_rows_arrive_between_pages() {
    let mut conn = test_db();
    let mut original = Vec::new();
    for i in 0..25 {
        let ts = format!("2025-06-{:02}T10:00:00+00:00", i + 1);
        original.push(put(
            &mut conn,
            Mem {
                created_at: Some(&ts),
                seed: i as u8,
                ..Mem::default()
            },
        ));
    }
    let f = group_filter("g");
    let first = list_memories(&conn, &f, 10, None).unwrap();
    let mut seen: Vec<String> = first.items.iter().map(|i| i.id.clone()).collect();
    // New rows (newer than the cursor) and a backdated one (older than the cursor).
    for i in 0..5 {
        put(
            &mut conn,
            Mem {
                seed: 100 + i,
                ..Mem::default()
            },
        );
    }
    let backdated = put(
        &mut conn,
        Mem {
            created_at: Some("2025-01-01T00:00:00Z"),
            seed: 120,
            ..Mem::default()
        },
    );
    let mut cursor = first.next_cursor;
    while let Some(c) = cursor {
        let p = list_memories(&conn, &f, 10, Some(&c)).unwrap();
        seen.extend(p.items.into_iter().map(|i| i.id));
        cursor = p.next_cursor;
    }
    let unique: HashSet<&String> = seen.iter().collect();
    assert_eq!(unique.len(), seen.len(), "no duplicates");
    for id in original.iter().chain([&backdated]) {
        assert!(unique.contains(id), "skipped {id}");
    }
}

#[test]
fn a_cursor_is_bound_to_its_filters() {
    let mut conn = test_db();
    for i in 0..5 {
        put(
            &mut conn,
            Mem {
                seed: i,
                ..Mem::default()
            },
        );
    }
    let p = list_memories(&conn, &group_filter("g"), 2, None).unwrap();
    let c = p.next_cursor.unwrap();
    let other = ListFilter {
        memory_type: Some(MemoryType::Semantic),
        ..group_filter("g")
    };
    let err = list_memories(&conn, &other, 2, Some(&c))
        .unwrap_err()
        .to_string();
    assert!(err.contains("does not match these filters"), "{err}");
    assert!(list_memories(&conn, &group_filter("other"), 2, Some(&c)).is_err());
    assert!(list_memories(&conn, &group_filter("g"), 2, Some("zz")).is_err());
    assert!(list_memories(&conn, &group_filter("g"), 2, Some(&c)).is_ok());
}

#[test]
fn group_isolation_holds_in_every_filter_combination() {
    let mut conn = test_db();
    let secret_meta =
        json!({"source": "s", "tags": ["t"], "aliases": ["a"], "event_at": "2026-02-01"});
    let secret = put(
        &mut conn,
        Mem {
            content: "synthetic zebra secret",
            scope: Scope::Group,
            group: "other",
            created_at: Some("2026-02-01T00:00:00Z"),
            meta: Some(secret_meta.clone()),
            ..Mem::default()
        },
    );
    let mine = put(
        &mut conn,
        Mem {
            content: "synthetic zebra mine",
            scope: Scope::Group,
            group: "g",
            created_at: Some("2026-02-01T00:00:00Z"),
            meta: Some(secret_meta),
            seed: 2,
            ..Mem::default()
        },
    );
    let types = [None, Some(MemoryType::Semantic), Some(MemoryType::Entity)];
    let scopes = [None, Some(Scope::Group), Some(Scope::Global)];
    let states = [
        StateFilter::Active,
        StateFilter::Any,
        StateFilter::Superseded,
    ];
    let metas = [
        MetaFilter::default(),
        meta(MetaFilterInput {
            created_after: Some("2026-01-01"),
            ..Default::default()
        }),
        meta(MetaFilterInput {
            event_before: Some("2026-03-01"),
            ..Default::default()
        }),
        meta(MetaFilterInput {
            source: Some("s"),
            ..Default::default()
        }),
        meta(MetaFilterInput {
            tags: Some(&["t".to_string()]),
            ..Default::default()
        }),
        meta(MetaFilterInput {
            aliases: Some(&["a".to_string()]),
            ..Default::default()
        }),
    ];
    let mut saw_mine = 0;
    for t in &types {
        for sc in &scopes {
            for st in states {
                for m in &metas {
                    let f = ListFilter {
                        group: "g".into(),
                        memory_type: *t,
                        scope: *sc,
                        state: st,
                        meta: m.clone(),
                        visibility: None,
                        about: None,
                    };
                    let ids = list_all(&conn, &f, 5);
                    assert!(!ids.contains(&secret), "list leaked with {f:?}");
                    saw_mine += usize::from(ids.contains(&mine));
                    let sf = SearchFilter {
                        memory_type: *t,
                        scope: *sc,
                        group: "g".into(),
                        min_confidence: 0.0,
                        include_superseded: st != StateFilter::Active,
                        expand_relations: true,
                        meta: m.clone(),
                        visibility: None,
                        about: None,
                    };
                    let cfg = SearchConfig {
                        mode: RetrievalMode::Lexical,
                        ..SearchConfig::default()
                    };
                    let json = serde_json::to_string(
                        &recall_by_query(&conn, &[], "zebra", &sf, &cfg).unwrap(),
                    )
                    .unwrap();
                    assert!(!json.contains(&secret), "recall leaked with {sf:?}");
                    // An empty result never widens to other groups.
                    assert!(
                        list_all(
                            &conn,
                            &ListFilter {
                                group: "nobody".into(),
                                ..f.clone()
                            },
                            5
                        )
                        .iter()
                        .all(|id| *id != secret && *id != mine)
                    );
                }
            }
        }
    }
    assert!(
        saw_mine > 0,
        "the caller's own row is listed under matching filters"
    );
}

#[test]
fn date_and_metadata_filters_on_list_and_recall() {
    let mut conn = test_db();
    let a = put(
        &mut conn,
        Mem {
            content: "synthetic zebra a",
            created_at: Some("2026-01-10T00:00:00Z"),
            meta: Some(
                json!({"source": "PROJ-1", "tags": ["deploy", "ci"], "event_at": "2025-12-24"}),
            ),
            ..Mem::default()
        },
    );
    let b = put(
        &mut conn,
        Mem {
            content: "synthetic zebra b",
            created_at: Some("2026-02-10T00:00:00Z"),
            meta: Some(json!({"tags": "deploy", "event_at": "not a date"})),
            seed: 2,
            ..Mem::default()
        },
    );
    let c = put(
        &mut conn,
        Mem {
            content: "synthetic zebra c",
            created_at: Some("2026-03-10T00:00:00+05:00"),
            seed: 3,
            ..Mem::default()
        },
    );
    let cases: Vec<(MetaFilter, Vec<&String>)> = vec![
        (
            meta(MetaFilterInput {
                created_after: Some("2026-02-10"),
                ..Default::default()
            }),
            vec![&c, &b],
        ),
        (
            meta(MetaFilterInput {
                created_before: Some("2026-02-10T00:00:00Z"),
                ..Default::default()
            }),
            vec![&a],
        ),
        (
            meta(MetaFilterInput {
                created_after: Some("2026-03-09T19:00:00Z"),
                ..Default::default()
            }),
            vec![&c],
        ),
        (
            meta(MetaFilterInput {
                event_before: Some("2026-01-01"),
                ..Default::default()
            }),
            vec![&a],
        ),
        (
            meta(MetaFilterInput {
                event_after: Some("2000-01-01"),
                ..Default::default()
            }),
            vec![&a],
        ),
        (
            meta(MetaFilterInput {
                source: Some("PROJ-1"),
                ..Default::default()
            }),
            vec![&a],
        ),
        // b's tags is a string, not an array: not filterable.
        (
            meta(MetaFilterInput {
                tags: Some(&["deploy".to_string(), "x".to_string()]),
                ..Default::default()
            }),
            vec![&a],
        ),
    ];
    for (m, want) in cases {
        let f = ListFilter {
            meta: m.clone(),
            visibility: None,
            about: None,
            ..group_filter("g")
        };
        let got = list_all(&conn, &f, 10);
        assert_eq!(got.iter().collect::<Vec<_>>(), want, "list {m:?}");
        let sf = SearchFilter {
            memory_type: None,
            scope: None,
            group: "g".into(),
            min_confidence: 0.0,
            include_superseded: false,
            expand_relations: false,
            meta: m.clone(),
            visibility: None,
            about: None,
        };
        let cfg = SearchConfig {
            mode: RetrievalMode::Lexical,
            explain: true,
            ..SearchConfig::default()
        };
        let r = recall_by_query(&conn, &[], "zebra", &sf, &cfg).unwrap();
        let mut got: Vec<&String> = r.results.iter().map(|x| &x.id).collect();
        got.sort();
        let mut want = want.clone();
        want.sort();
        assert_eq!(got, want, "recall {m:?}");
        let x = r.explain.unwrap();
        assert!(
            x.excluded
                .iter()
                .all(|e| e.reason == "date_filter" || e.reason == "metadata_filter")
        );
    }
    assert!(
        MetaFilter::parse(&MetaFilterInput {
            created_after: Some("last week"),
            ..Default::default()
        })
        .is_err()
    );
}

#[test]
fn state_filter_lists_each_lifecycle_state() {
    let mut conn = test_db();
    let active = put(
        &mut conn,
        Mem {
            seed: 1,
            ..Mem::default()
        },
    );
    let old = put(
        &mut conn,
        Mem {
            seed: 2,
            ..Mem::default()
        },
    );
    conn.execute(
        "UPDATE memories SET superseded_by = ?1 WHERE id = ?2",
        [&active, &old],
    )
    .unwrap();
    let gone = put(
        &mut conn,
        Mem {
            seed: 3,
            ..Mem::default()
        },
    );
    forget_memory(&mut conn, &gone, None, false).unwrap();
    let state = |s| {
        list_all(
            &conn,
            &ListFilter {
                state: s,
                ..group_filter("g")
            },
            10,
        )
    };
    assert_eq!(state(StateFilter::Active), vec![active.clone()]);
    assert_eq!(state(StateFilter::Superseded), vec![old.clone()]);
    assert_eq!(state(StateFilter::Forgotten), vec![gone.clone()]);
    assert_eq!(state(StateFilter::Any).len(), 3);
    let page = list_memories(
        &conn,
        &ListFilter {
            state: StateFilter::Any,
            ..group_filter("g")
        },
        10,
        None,
    )
    .unwrap();
    let json = serde_json::to_value(&page).unwrap();
    let row = |id: &str| {
        json["items"]
            .as_array()
            .unwrap()
            .iter()
            .find(|r| r["id"] == id)
            .unwrap()
            .clone()
    };
    assert_eq!(row(&old)["state"], "superseded");
    assert_eq!(row(&old)["superseded_by"], active.as_str());
    assert_eq!(row(&gone)["state"], "forgotten");
    assert!(row(&gone).get("superseded_by").is_none());
}

fn terms(conn: &Connection) -> Vec<String> {
    conn.prepare("SELECT text FROM memory_terms ORDER BY rowid")
        .unwrap()
        .query_map([], |r| r.get(0))
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap()
}

#[test]
fn alias_hits_rank_the_entity() {
    let mut conn = test_db();
    let entity = put(
        &mut conn,
        Mem {
            content: "Robert Smith, backend engineer",
            t: MemoryType::Entity,
            meta: Some(
                json!({"entity_type": "person", "name": "Robert Smith", "aliases": ["Bobby", "RS"]}),
            ),
            seed: 1,
            ..Mem::default()
        },
    );
    for i in 0..5 {
        put(
            &mut conn,
            Mem {
                content: &format!("synthetic note {i} about lunch"),
                seed: 10 + i,
                ..Mem::default()
            },
        );
    }
    assert_eq!(terms(&conn), vec!["Robert Smith Bobby RS".to_string()]);
    let f = SearchFilter {
        memory_type: None,
        scope: None,
        group: "g".into(),
        min_confidence: 0.0,
        include_superseded: false,
        expand_relations: false,
        meta: MetaFilter::default(),
        visibility: None,
        about: None,
    };
    // Content never says "Bobby": only the alias channel finds it.
    for (mode, emb) in [
        (RetrievalMode::Lexical, vec![]),
        (RetrievalMode::Hybrid, test_embedding(200)),
    ] {
        let cfg = SearchConfig {
            mode,
            explain: true,
            ..SearchConfig::default()
        };
        let r = recall_by_query(&conn, &emb, "Bobby", &f, &cfg).unwrap();
        assert_eq!(r.results[0].id, entity, "{mode:?}");
        assert_eq!(r.results[0].explain.as_ref().unwrap().term_rank, Some(1));
    }
}

#[test]
fn the_index_follows_remote_puts_hard_deletes_and_rebuilds() {
    let dir = tempfile::tempdir().unwrap();
    let (mut a, mut b) = (test_db(), test_db());
    let tagged = put(
        &mut a,
        Mem {
            meta: Some(json!({"tags": ["alpha"]})),
            seed: 1,
            ..Mem::default()
        },
    );
    let other = put(
        &mut a,
        Mem {
            meta: Some(json!({"tags": ["beta"]})),
            seed: 2,
            ..Mem::default()
        },
    );
    let mut embed = |_: &str| -> anyhow::Result<Vec<f32>> { Ok(test_embedding(3)) };
    loci::sync::run_sync(&mut a, dir.path(), &mut embed).unwrap();
    loci::sync::run_sync(&mut b, dir.path(), &mut embed).unwrap();
    assert_eq!(
        terms(&b),
        vec!["alpha".to_string(), "beta".to_string()],
        "built on remote put"
    );
    // Hard forget on A, applied on B: cleared on both.
    forget_memory(&mut a, &tagged, None, true).unwrap();
    assert_eq!(terms(&a), vec!["beta".to_string()]);
    loci::sync::run_sync(&mut a, dir.path(), &mut embed).unwrap();
    loci::sync::run_sync(&mut b, dir.path(), &mut embed).unwrap();
    assert_eq!(terms(&b), vec!["beta".to_string()]);
    // Cleanup's hard delete clears it too.
    a.execute(
        "UPDATE memories SET confidence = 0.0, created_at = '2000-01-01T00:00:00Z' WHERE id = ?1",
        [&other],
    )
    .unwrap();
    let r = loci::memory::maintenance::cleanup_stale(&mut a, &MaintenanceConfig::default(), false)
        .unwrap();
    assert_eq!(r.deleted, 1);
    assert!(terms(&a).is_empty());
    // Rebuild restores exactly what metadata implies.
    b.execute_batch(
        "DELETE FROM memory_terms; INSERT INTO memory_terms (rowid, text) VALUES (999, 'junk');",
    )
    .unwrap();
    assert_eq!(loci::memory::terms::rebuild(&mut b).unwrap(), 1);
    assert_eq!(terms(&b), vec!["beta".to_string()]);
}

#[test]
fn upgrading_from_v5_backfills_the_index_once() {
    let mut conn = test_db();
    put(
        &mut conn,
        Mem {
            meta: Some(json!({"tags": ["kept"], "aliases": ["x", 5]})),
            ..Mem::default()
        },
    );
    put(
        &mut conn,
        Mem {
            meta: Some(json!({"tags": "not-an-array"})),
            seed: 2,
            ..Mem::default()
        },
    );
    conn.execute_batch(
        "DELETE FROM memory_terms; DROP TRIGGER memory_terms_ai; DROP TRIGGER memory_terms_ad; \
         UPDATE schema_meta SET value = '5' WHERE key = 'schema_version';",
    )
    .unwrap();
    loci::db::migrations::run_migrations(&conn).unwrap();
    assert_eq!(terms(&conn), vec!["x kept".to_string()]);
    assert_eq!(
        loci::db::migrations::get_schema_version(&conn).unwrap(),
        loci::db::migrations::CURRENT_SCHEMA_VERSION
    );
}

#[test]
fn reset_clears_the_index() {
    let home = tempfile::tempdir().unwrap();
    let db = home.path().join("memory.db");
    {
        let mut conn = loci::db::open_database(&db).unwrap();
        put(
            &mut conn,
            Mem {
                meta: Some(json!({"tags": ["t"]})),
                ..Mem::default()
            },
        );
        assert_eq!(terms(&conn).len(), 1);
    }
    let mut child = std::process::Command::new(env!("CARGO_BIN_EXE_loci"))
        .env("HOME", home.path())
        .env("LOCI_DB", &db)
        .env("LOCI_LOG_LEVEL", "warn")
        .arg("reset")
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::null())
        .spawn()
        .unwrap();
    use std::io::Write;
    writeln!(child.stdin.take().unwrap(), "YES").unwrap();
    assert!(child.wait().unwrap().success());
    let conn = loci::db::open_database(&db).unwrap();
    assert!(terms(&conn).is_empty());
}

struct NoModel;
impl EmbeddingProvider for NoModel {
    fn embed(&self, _: &str) -> anyhow::Result<Vec<f32>> {
        anyhow::bail!("embedding model unavailable")
    }
}

#[tokio::test]
async fn the_list_tool_needs_no_model_and_validates_input() {
    use loci::tools::LociTools;
    use loci::tools::list_memories::ListMemoriesParams;
    use rmcp::handler::server::wrapper::Parameters;
    use std::sync::{Arc, Mutex};
    let mut conn = test_db();
    let id = put(
        &mut conn,
        Mem {
            group: "default",
            meta: Some(json!({"tags": ["x"]})),
            ..Mem::default()
        },
    );
    let tools = LociTools::new(
        Arc::new(Mutex::new(conn)),
        Arc::new(NoModel),
        Arc::new(LociConfig::default()),
    );
    let mut p = ListMemoriesParams::default();
    p.filters.tags = Some(vec!["x".into()]);
    let json: Value =
        serde_json::from_str(&tools.list_memories(Parameters(p)).await.unwrap()).unwrap();
    assert_eq!(json["items"][0]["id"], id.as_str());
    for bad in [
        ListMemoriesParams {
            state: Some("weird".into()),
            ..Default::default()
        },
        ListMemoriesParams {
            r#type: Some("weird".into()),
            ..Default::default()
        },
        ListMemoriesParams {
            cursor: Some("00".into()),
            ..Default::default()
        },
    ] {
        assert!(tools.list_memories(Parameters(bad)).await.is_err());
    }
    let mut p = ListMemoriesParams::default();
    p.filters.created_after = Some("yesterday".into());
    assert!(
        tools
            .list_memories(Parameters(p))
            .await
            .unwrap_err()
            .contains("ISO 8601")
    );
}

#[test]
fn now_and_other_non_dates_never_break_inserts_upgrades_or_sync() {
    // SQLite refuses 'now' inside a generated column; legacy rows can hold it.
    let mut conn = test_db();
    let legacy = put(
        &mut conn,
        Mem {
            meta: Some(json!({"event_at": "now"})),
            ..Mem::default()
        },
    );
    let odd = put(
        &mut conn,
        Mem {
            created_at: Some("now"),
            seed: 2,
            ..Mem::default()
        },
    );
    // Upgrade from v5 with such rows present.
    // A real v5 shape: no v6 columns, index, table or triggers, so the migration's
    // ALTER TABLE (where 'now' used to fail) actually runs.
    conn.execute_batch(
        "DROP TRIGGER memory_terms_ai; DROP TRIGGER memory_terms_ad; DROP TRIGGER memory_terms_au; \
         DROP TABLE memory_terms; DROP INDEX idx_memories_created_utc; \
         ALTER TABLE memories DROP COLUMN event_utc; ALTER TABLE memories DROP COLUMN created_utc; \
         UPDATE schema_meta SET value = '5' WHERE key = 'schema_version';",
    )
    .unwrap();
    loci::db::migrations::run_migrations(&conn).unwrap();
    // They are simply not filterable by date.
    let f = ListFilter {
        meta: meta(MetaFilterInput {
            created_after: Some("2000-01-01"),
            ..Default::default()
        }),
        ..group_filter("g")
    };
    let ids = list_all(&conn, &f, 10);
    assert!(ids.contains(&legacy) && !ids.contains(&odd));
    let f = ListFilter {
        meta: meta(MetaFilterInput {
            event_after: Some("2000-01-01"),
            ..Default::default()
        }),
        ..group_filter("g")
    };
    assert!(list_all(&conn, &f, 10).is_empty());
    // A remote put and an import carrying them apply.
    let dir = tempfile::tempdir().unwrap();
    let mut b = test_db();
    let mut embed = |_: &str| -> anyhow::Result<Vec<f32>> { Ok(test_embedding(3)) };
    loci::sync::run_sync(&mut conn, dir.path(), &mut embed).unwrap();
    loci::sync::run_sync(&mut b, dir.path(), &mut embed).unwrap();
    assert_eq!(list_all(&b, &group_filter("g"), 10).len(), 2);
    let data = loci::cli::export::collect_export(&conn).unwrap();
    let mut c = test_db();
    loci::cli::import::import_data(&mut c, &data, &mut |_| Ok(test_embedding(3))).unwrap();
    assert_eq!(list_all(&c, &group_filter("g"), 10).len(), 2);
}

#[test]
fn every_event_at_the_validator_accepts_gets_a_filter_key() {
    let mut conn = test_db();
    for (i, v) in [
        "2026-03-01",
        "2026-03-01T12:00",
        "2026-03-01T12:00Z",
        "2026-03-01T12:00+02:00",
        "2026-03-01T12:00:00",
        "2026-03-01T12:00:00Z",
        "2026-03-01T12:00:00.5-05:00",
    ]
    .iter()
    .enumerate()
    {
        let m = json!({ "event_at": v });
        loci::memory::metadata::validate_caller_metadata(&m).unwrap();
        let id = put(
            &mut conn,
            Mem {
                meta: Some(m),
                seed: i as u8,
                ..Mem::default()
            },
        );
        let key: Option<String> = conn
            .query_row("SELECT event_utc FROM memories WHERE id = ?1", [&id], |r| {
                r.get(0)
            })
            .unwrap();
        let want = loci::memory::filters::date_key("event_at", v).unwrap();
        assert_eq!(key.as_deref(), Some(want.as_str()), "{v}");
    }
}

#[test]
fn an_alias_inside_a_longer_query_still_hits_and_metadata_updates_reindex() {
    let mut conn = test_db();
    let entity = put(
        &mut conn,
        Mem {
            content: "Robert Smith, backend engineer",
            t: MemoryType::Entity,
            meta: Some(json!({"name": "Robert Smith", "aliases": ["Bobby"]})),
            ..Mem::default()
        },
    );
    let f = SearchFilter {
        memory_type: None,
        scope: None,
        group: "g".into(),
        min_confidence: 0.0,
        include_superseded: false,
        expand_relations: false,
        meta: MetaFilter::default(),
        visibility: None,
        about: None,
    };
    let cfg = SearchConfig {
        mode: RetrievalMode::Lexical,
        ..SearchConfig::default()
    };
    let r = recall_by_query(&conn, &[], "what does Bobby work on", &f, &cfg).unwrap();
    assert_eq!(r.results.first().map(|x| &x.id), Some(&entity));
    conn.execute(
        "UPDATE memories SET metadata = ?1 WHERE id = ?2",
        [
            r#"{"name": "Robert Smith", "aliases": ["Rob"]}"#,
            entity.as_str(),
        ],
    )
    .unwrap();
    assert_eq!(terms(&conn), vec!["Robert Smith Rob".to_string()]);
}
