//! split_memory: one long memory becomes atoms in one transaction, with lineage,
//! provenance, per-atom links and no lost link. All content is synthetic.

mod helpers;

use helpers::{dump, test_db, test_embedding};
use loci::memory::review::{ReviewConfig, queue_items};
use loci::memory::split::{Atom, SplitRequest, split};
use loci::memory::store::{NewMemory, store_new_memory};
use loci::memory::types::{MemoryType, Scope};
use loci::memory::visibility::Visibility;
use rusqlite::Connection;

fn put(
    conn: &mut Connection,
    content: &str,
    t: MemoryType,
    scope: Scope,
    group: &str,
    meta: Option<serde_json::Value>,
    seed: u8,
) -> String {
    let new = NewMemory::new(content, t, scope, Some(group), 1.0, meta.as_ref());
    store_new_memory(conn, &new, &test_embedding(seed), None)
        .unwrap()
        .id
}

fn entity(conn: &mut Connection, name: &str, seed: u8) -> String {
    put(
        conn,
        &format!("{name}: a synthetic service"),
        MemoryType::Entity,
        Scope::Global,
        "g",
        Some(serde_json::json!({"name": name, "kind": "service"})),
        seed,
    )
}

fn link(conn: &mut Connection, subject: &str, entity: &str) {
    let tx = conn.transaction().unwrap();
    loci::memory::about::link_tx(&tx, subject, entity, &Visibility::wall("g")).unwrap();
    tx.commit().unwrap();
}

fn links(conn: &Connection, id: &str) -> Vec<String> {
    let mut v: Vec<String> = loci::memory::about::effective_links(conn, id, &Visibility::wall("g"))
        .unwrap()
        .into_iter()
        .map(|l| l.entity)
        .collect();
    v.sort();
    v
}

fn embs(n: usize) -> Vec<Vec<f32>> {
    (0..n).map(|i| test_embedding(40 + i as u8)).collect()
}

#[test]
fn a_split_writes_atoms_with_lineage_provenance_and_their_own_links() {
    let mut conn = test_db();
    let ledger = entity(&mut conn, "billing-ledger", 1);
    let queue = entity(&mut conn, "invoice-queue", 2);
    let cache = entity(&mut conn, "rate-cache", 3);
    let meta = serde_json::json!({"source": "runbook.md", "event_at": "2026-03-01"});
    let src = put(
        &mut conn,
        "synthetic long note: ledger lock, queue depth and cache warmup",
        MemoryType::Semantic,
        Scope::Group,
        "g",
        Some(meta),
        4,
    );
    for e in [&ledger, &queue, &cache] {
        link(&mut conn, &src, e);
    }
    let about_ledger = vec!["billing-ledger".to_string()];
    let about_queue = vec![queue.clone()];
    let own = serde_json::json!({"source": "dashboard 12"});
    let atoms = [
        Atom {
            content: "billing-ledger holds a Redis lock while it books invoices",
            memory_type: MemoryType::Semantic,
            about: &about_ledger,
            metadata: None,
        },
        Atom {
            content: "invoice-queue depth above 10k means the ledger is stalled",
            memory_type: MemoryType::Procedural,
            about: &about_queue,
            metadata: Some(&own),
        },
    ];
    let r = split(
        &mut conn,
        &SplitRequest {
            source_id: &src,
            atoms: &atoms,
            group: "g",
            visibility: None,
        },
        &embs(2),
    )
    .unwrap();
    assert_eq!(r.superseded_by, r.atoms[0].id);
    assert_eq!(
        r.carried_links,
        vec![cache.clone()],
        "the link no atom named goes to the first atom"
    );
    let first = &r.atoms[0].id;
    let second = &r.atoms[1].id;
    let mut want_first = vec![ledger.clone(), cache.clone()];
    want_first.sort();
    assert_eq!(links(&conn, first), want_first);
    assert_eq!(links(&conn, second), vec![queue.clone()]);
    let row = |id: &str| -> (
        Option<String>,
        String,
        String,
        Option<String>,
        Option<String>,
        Option<String>,
    ) {
        conn.query_row(
            "SELECT superseded_by, scope, source_group, json_extract(metadata,'$.split_from'), \
             json_extract(metadata,'$.source'), json_extract(metadata,'$.event_at') FROM memories WHERE id = ?1",
            [id],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?, r.get(5)?)),
        )
        .unwrap()
    };
    assert_eq!(row(&src).0.as_deref(), Some(first.as_str()));
    let f = row(first);
    assert_eq!(
        (f.1.as_str(), f.2.as_str(), f.3.as_deref()),
        ("group", "g", Some(src.as_str()))
    );
    assert_eq!(
        (f.4.as_deref(), f.5.as_deref()),
        (Some("runbook.md"), Some("2026-03-01")),
        "provenance inherited"
    );
    let s = row(second);
    assert_eq!(
        s.4.as_deref(),
        Some("dashboard 12"),
        "an atom's own source wins"
    );
    assert_eq!(s.5.as_deref(), Some("2026-03-01"));
    // The old text stays readable by ID.
    let old: String = conn
        .query_row("SELECT content FROM memories WHERE id = ?1", [&src], |r| {
            r.get(0)
        })
        .unwrap();
    assert!(old.starts_with("synthetic long note"));
    // Ops are the existing kinds only, so an older replica applies them.
    let kinds: std::collections::BTreeSet<String> = conn
        .prepare("SELECT kind FROM op_log")
        .unwrap()
        .query_map([], |r| r.get(0))
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    for k in &kinds {
        assert!(
            ["memory.put", "relation.put", "memory.supersede"].contains(&k.as_str()),
            "{k}"
        );
    }
    // Nothing is reported orphaned: atom 2 holds the queue link.
    let orphans = queue_items(
        &conn,
        "orphaned",
        &Visibility::wall("g"),
        &ReviewConfig::default(),
    )
    .unwrap();
    assert!(orphans.is_empty(), "{orphans:?}");
}

#[test]
fn bad_splits_are_rejected_with_nothing_written() {
    let mut conn = test_db();
    let src = put(
        &mut conn,
        "synthetic source",
        MemoryType::Semantic,
        Scope::Global,
        "g",
        None,
        1,
    );
    let theirs = put(
        &mut conn,
        "synthetic theirs",
        MemoryType::Semantic,
        Scope::Group,
        "other",
        None,
        2,
    );
    let ent = entity(&mut conn, "billing-ledger", 3);
    let none: Vec<String> = vec![];
    let ghost = vec!["no-such-entity".to_string()];
    let reserved = serde_json::json!({"split_from": "x"});
    let a = |c: &'static str| Atom {
        content: c,
        memory_type: MemoryType::Semantic,
        about: &none,
        metadata: None,
    };
    let before = dump(&conn);
    let cases: Vec<(String, Vec<Atom>, &str)> = vec![
        (src.clone(), vec![a("only one")], "at least 2"),
        (src.clone(), vec![a("same"), a("same")], "same content"),
        (
            src.clone(),
            vec![
                a("x"),
                Atom {
                    content: "y",
                    memory_type: MemoryType::Entity,
                    about: &none,
                    metadata: None,
                },
            ],
            "atoms are facts",
        ),
        (
            src.clone(),
            vec![
                a("x"),
                Atom {
                    content: "y",
                    memory_type: MemoryType::Semantic,
                    about: &none,
                    metadata: Some(&reserved),
                },
            ],
            "reserved",
        ),
        (
            src.clone(),
            vec![
                a("x"),
                Atom {
                    content: "y",
                    memory_type: MemoryType::Semantic,
                    about: &ghost,
                    metadata: None,
                },
            ],
            "no entity",
        ),
        (theirs.clone(), vec![a("x"), a("y")], "not found"),
        (ent.clone(), vec![a("x"), a("y")], "entities are anchors"),
        ("missing".to_string(), vec![a("x"), a("y")], "not found"),
    ];
    for (id, atoms, needle) in cases {
        let err = split(
            &mut conn,
            &SplitRequest {
                source_id: &id,
                atoms: &atoms,
                group: "g",
                visibility: None,
            },
            &embs(atoms.len()),
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains(needle), "{needle}: {err}");
        assert_eq!(dump(&conn), before, "rolled back: {needle}");
    }
}

#[test]
fn the_long_queue_lists_long_memories_most_in_demand_first() {
    let mut conn = test_db();
    let long_a = "synthetic ".repeat(100);
    let long_b = "synthetic long note ".repeat(60);
    let quiet = put(
        &mut conn,
        &long_a,
        MemoryType::Semantic,
        Scope::Global,
        "g",
        None,
        1,
    );
    let busy = put(
        &mut conn,
        &long_b,
        MemoryType::Episodic,
        Scope::Global,
        "g",
        None,
        2,
    );
    put(
        &mut conn,
        "a short synthetic note",
        MemoryType::Semantic,
        Scope::Global,
        "g",
        None,
        3,
    );
    put(
        &mut conn,
        &"entity text ".repeat(100),
        MemoryType::Entity,
        Scope::Global,
        "g",
        Some(serde_json::json!({"name": "big-entity", "kind": "service"})),
        4,
    );
    conn.execute(
        "UPDATE memories SET access_count = 5 WHERE id = ?1",
        [&busy],
    )
    .unwrap();
    let items = queue_items(
        &conn,
        "long",
        &Visibility::wall("g"),
        &ReviewConfig::default(),
    )
    .unwrap();
    let ids: Vec<&str> = items.iter().map(|i| i.id.as_str()).collect();
    assert_eq!(
        ids,
        vec![busy.as_str(), quiet.as_str()],
        "entities and short ones are left out"
    );
    assert!(
        items[0].details["fix"]
            .as_str()
            .unwrap()
            .contains("one or two sentences"),
        "episodes get the reduce hint"
    );
}

#[tokio::test]
async fn the_tools_split_and_hint_at_long_stores() {
    use loci::tools::LociTools;
    use rmcp::handler::server::wrapper::Parameters;
    use std::sync::{Arc, Mutex};
    let tools = LociTools::new(
        Arc::new(Mutex::new(test_db())),
        Arc::new(loci::eval::HashEmbedder),
        Arc::new(loci::config::LociConfig::default()),
    );
    let long =
        "synthetic session log: the ledger lock stalled, the queue grew, the cache was cold. "
            .repeat(12);
    let stored: serde_json::Value = serde_json::from_str(
        &tools
            .store_memory(Parameters(
                serde_json::from_value(serde_json::json!({"content": long, "type": "episodic"}))
                    .unwrap(),
            ))
            .await
            .unwrap(),
    )
    .unwrap();
    assert_eq!(stored["too_long"]["limit"], 900, "{stored}");
    let short: serde_json::Value = serde_json::from_str(
        &tools
            .store_memory(Parameters(serde_json::from_value(serde_json::json!({"content": "a short synthetic fact about rollouts", "type": "semantic"})).unwrap()))
            .await
            .unwrap(),
    )
    .unwrap();
    assert!(short.get("too_long").is_none(), "{short}");
    let params = serde_json::from_value(serde_json::json!({
        "source_id": stored["id"],
        "atoms": [
            {"content": "synthetic: the ledger lock stalled the booking run", "type": "episodic"},
            {"content": "synthetic: a cold rate cache slows the first invoices", "type": "semantic", "metadata": {"split_from": "x"}}
        ]
    }))
    .unwrap();
    let err = tools.split_memory(Parameters(params)).await.unwrap_err();
    assert!(err.contains("split_from"), "{err}");
    let params = serde_json::from_value(serde_json::json!({
        "source_id": stored["id"],
        "atoms": [
            {"content": "synthetic: the ledger lock stalled the booking run", "type": "episodic"},
            {"content": "synthetic: a cold rate cache slows the first invoices", "type": "semantic"}
        ]
    }))
    .unwrap();
    let r: serde_json::Value =
        serde_json::from_str(&tools.split_memory(Parameters(params)).await.unwrap()).unwrap();
    assert_eq!(r["atoms"].as_array().unwrap().len(), 2, "{r}");
    assert_eq!(r["superseded_by"], r["atoms"][0]["id"]);
}

async fn tools(conn: Connection) -> loci::tools::LociTools {
    loci::tools::LociTools::new(
        std::sync::Arc::new(std::sync::Mutex::new(conn)),
        std::sync::Arc::new(loci::eval::HashEmbedder),
        std::sync::Arc::new(loci::config::LociConfig::default()),
    )
}

fn atom_pair<'a>(a: &'a [String], b: &'a [String]) -> [Atom<'a>; 2] {
    [
        Atom {
            content: "synthetic: billing-ledger holds a Redis lock while it books",
            memory_type: MemoryType::Semantic,
            about: a,
            metadata: None,
        },
        Atom {
            content: "synthetic: invoice-queue depth over 10k means a stalled ledger",
            memory_type: MemoryType::Procedural,
            about: b,
            metadata: None,
        },
    ]
}

#[test]
fn links_to_entities_the_caller_cant_see_move_too_but_stay_unnamed() {
    let mut conn = test_db();
    let mine = entity(&mut conn, "billing-ledger", 1);
    let meta = serde_json::json!({"name": "secret-svc", "kind": "service"});
    let theirs = put(
        &mut conn,
        "secret-svc: another group's service",
        MemoryType::Entity,
        Scope::Group,
        "other",
        Some(meta),
        2,
    );
    let src = put(
        &mut conn,
        "synthetic shared note",
        MemoryType::Semantic,
        Scope::Global,
        "other",
        None,
        3,
    );
    for e in [&mine, &theirs] {
        let tx = conn.transaction().unwrap();
        loci::memory::about::link_tx(&tx, &src, e, &Visibility::wall("other")).unwrap();
        tx.commit().unwrap();
    }
    let a = vec![mine.clone()];
    let atoms = atom_pair(&a, &a);
    let r = split(
        &mut conn,
        &SplitRequest {
            source_id: &src,
            atoms: &atoms,
            group: "g",
            visibility: None,
        },
        &embs(2),
    )
    .unwrap();
    assert!(
        r.carried_links.is_empty(),
        "nothing visible was left over: {:?}",
        r.carried_links
    );
    assert_eq!(r.hidden_links, 1);
    let all = Visibility::new("", loci::memory::visibility::Mode::Rank, &[]);
    let held: Vec<String> = loci::memory::about::effective_links(&conn, &r.atoms[0].id, &all)
        .unwrap()
        .into_iter()
        .map(|l| l.entity)
        .collect();
    assert!(
        held.contains(&theirs),
        "the other group keeps its link on the head: {held:?}"
    );
}

#[test]
fn atoms_inherit_confidence_and_siblings_are_not_duplicates() {
    let mut conn = test_db();
    let e = entity(&mut conn, "billing-ledger", 1);
    let new = NewMemory::new(
        "synthetic low-confidence note",
        MemoryType::Semantic,
        Scope::Global,
        Some("g"),
        0.4,
        None,
    );
    let src = store_new_memory(&mut conn, &new, &test_embedding(4), None)
        .unwrap()
        .id;
    let a = vec![e.clone()];
    let same = [
        Atom {
            content: "synthetic billing-ledger lock rule one about rare-token-xyz and rare-token-abc",
            memory_type: MemoryType::Semantic,
            about: &a,
            metadata: None,
        },
        Atom {
            content: "synthetic billing-ledger lock rule two about rare-token-xyz and rare-token-abc",
            memory_type: MemoryType::Semantic,
            about: &a,
            metadata: None,
        },
    ];
    // Identical vectors: as similar as two memories get.
    let r = split(
        &mut conn,
        &SplitRequest {
            source_id: &src,
            atoms: &same,
            group: "g",
            visibility: None,
        },
        &[test_embedding(9), test_embedding(9)],
    )
    .unwrap();
    for atom in &r.atoms {
        let c: f64 = conn
            .query_row(
                "SELECT confidence FROM memories WHERE id = ?1",
                [&atom.id],
                |r| r.get(0),
            )
            .unwrap();
        assert!((c - 0.4).abs() < 1e-9, "inherited, not reset: {c}");
    }
    let d = queue_items(
        &conn,
        "duplicates",
        &Visibility::wall("g"),
        &ReviewConfig::default(),
    )
    .unwrap();
    assert!(d.is_empty(), "siblings are not offered for merging: {d:?}");
}

#[tokio::test]
async fn a_corrected_atom_keeps_its_lineage_and_its_links_stay_held() {
    let mut conn = test_db();
    let ledger = entity(&mut conn, "billing-ledger", 1);
    let queue = entity(&mut conn, "invoice-queue", 2);
    let src = put(
        &mut conn,
        "synthetic two-topic note",
        MemoryType::Semantic,
        Scope::Global,
        "default",
        None,
        3,
    );
    for e in [&ledger, &queue] {
        let tx = conn.transaction().unwrap();
        loci::memory::about::link_tx(&tx, &src, e, &Visibility::wall("default")).unwrap();
        tx.commit().unwrap();
    }
    let (a, b) = (vec![ledger.clone()], vec![queue.clone()]);
    let atoms = atom_pair(&a, &b);
    let r = split(
        &mut conn,
        &SplitRequest {
            source_id: &src,
            atoms: &atoms,
            group: "default",
            visibility: None,
        },
        &embs(2),
    )
    .unwrap();
    let second = r.atoms[1].id.clone();
    let db = std::sync::Arc::new(std::sync::Mutex::new(conn));
    let t = loci::tools::LociTools::new(
        db.clone(),
        std::sync::Arc::new(loci::eval::HashEmbedder),
        std::sync::Arc::new(loci::config::LociConfig::default()),
    );
    use rmcp::handler::server::wrapper::Parameters;
    // A correction of atom 2, and a forged lineage, through the tool.
    let fix = serde_json::json!({"content": "synthetic: invoice-queue depth over 20k means a stalled ledger", "type": "procedural", "supersedes": second});
    let v: serde_json::Value = serde_json::from_str(
        &t.store_memory(Parameters(serde_json::from_value(fix).unwrap()))
            .await
            .unwrap(),
    )
    .unwrap();
    let head = v["id"].as_str().unwrap().to_string();
    let forged = serde_json::json!({"content": "synthetic: forged", "type": "semantic", "supersedes": head, "metadata": {"split_from": "someone-else"}});
    let err = t
        .store_memory(Parameters(serde_json::from_value(forged).unwrap()))
        .await
        .unwrap_err();
    assert!(err.contains("split_from"), "{err}");
    let fresh = serde_json::json!({"content": "synthetic: fresh", "type": "semantic", "metadata": {"split_from": src}});
    assert!(
        t.store_memory(Parameters(serde_json::from_value(fresh).unwrap()))
            .await
            .is_err()
    );
    let inspect: serde_json::Value = serde_json::from_str(
        &t.recall_memory(Parameters(
            serde_json::from_value(serde_json::json!({"ids": [head.clone()]})).unwrap(),
        ))
        .await
        .unwrap(),
    )
    .unwrap();
    assert_eq!(
        inspect["results"][0]["metadata"]["split_from"],
        serde_json::json!(src),
        "{inspect}"
    );
    // A version written by an older replica has no split_from; its atom still holds.
    db.lock()
        .unwrap()
        .execute(
            "UPDATE memories SET metadata = json_remove(metadata, '$.split_from') WHERE id = ?1",
            [&head],
        )
        .unwrap();
    let review: serde_json::Value = serde_json::from_str(
        &t.memory_review(Parameters(
            serde_json::from_value(serde_json::json!({"queue": "orphaned"})).unwrap(),
        ))
        .await
        .unwrap(),
    )
    .unwrap();
    assert_eq!(
        review["items"].as_array().map(Vec::len).unwrap_or(0),
        0,
        "the corrected atom still holds the queue link: {review}"
    );
}

#[tokio::test]
async fn too_long_is_not_hinted_on_a_dedup_hit() {
    let t = tools(test_db()).await;
    use rmcp::handler::server::wrapper::Parameters;
    let long = "synthetic dedup log: the ledger lock stalled and the queue grew again. ".repeat(14);
    let p = || {
        serde_json::from_value(serde_json::json!({"content": long, "type": "semantic"})).unwrap()
    };
    let first: serde_json::Value =
        serde_json::from_str(&t.store_memory(Parameters(p())).await.unwrap()).unwrap();
    assert!(first.get("too_long").is_some());
    let again: serde_json::Value =
        serde_json::from_str(&t.store_memory(Parameters(p())).await.unwrap()).unwrap();
    assert_eq!(again["deduplicated"], true, "{again}");
    assert!(again.get("too_long").is_none(), "{again}");
}

#[test]
fn an_atom_split_again_still_holds_its_links() {
    let mut conn = test_db();
    let ledger = entity(&mut conn, "billing-ledger", 1);
    let queue = entity(&mut conn, "invoice-queue", 2);
    let src = put(
        &mut conn,
        "synthetic two-topic note",
        MemoryType::Semantic,
        Scope::Global,
        "g",
        None,
        3,
    );
    for e in [&ledger, &queue] {
        link(&mut conn, &src, e);
    }
    let (a, b) = (vec![ledger.clone()], vec![queue.clone()]);
    let first = split(
        &mut conn,
        &SplitRequest {
            source_id: &src,
            atoms: &atom_pair(&a, &b),
            group: "g",
            visibility: None,
        },
        &embs(2),
    )
    .unwrap();
    // Split atom B again: B1 is about the ledger, B2 holds the queue link.
    let b_atoms = [
        Atom {
            content: "synthetic: queue alert fires at 10k",
            memory_type: MemoryType::Procedural,
            about: &a,
            metadata: None,
        },
        Atom {
            content: "synthetic: queue depth means a stalled ledger",
            memory_type: MemoryType::Procedural,
            about: &b,
            metadata: None,
        },
    ];
    split(
        &mut conn,
        &SplitRequest {
            source_id: &first.atoms[1].id,
            atoms: &b_atoms,
            group: "g",
            visibility: None,
        },
        &[test_embedding(60), test_embedding(61)],
    )
    .unwrap();
    let orphans = queue_items(
        &conn,
        "orphaned",
        &Visibility::wall("g"),
        &ReviewConfig::default(),
    )
    .unwrap();
    assert!(
        orphans.is_empty(),
        "the second-level atom holds the queue link: {orphans:?}"
    );
}
