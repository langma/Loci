//! F6: the `mentions` queue groups missing pairs by entity, most memories first, and
//! leaves out context entities (people, anchors, the org tree). All content is synthetic.

mod helpers;

use helpers::{test_db, test_embedding};
use loci::memory::relations::store_relation;
use loci::memory::review::{ReviewConfig, queue_items};
use loci::memory::store::{NewMemory, store_new_memory, store_with_links};
use loci::memory::types::{MemoryType, Scope};
use loci::memory::visibility::Visibility;
use rusqlite::Connection;
use serde_json::json;

fn vis() -> Visibility {
    Visibility::wall("g")
}

fn entity(conn: &mut Connection, name: &str, kind: &str, seed: u8) -> String {
    let meta = json!({"name": name, "kind": kind});
    let new = NewMemory::new(
        name,
        MemoryType::Entity,
        Scope::Global,
        Some("g"),
        1.0,
        Some(&meta),
    );
    store_new_memory(conn, &new, &test_embedding(seed), Some(0.92))
        .unwrap()
        .id
}

fn fact(conn: &mut Connection, text: &str, seed: u8, about: &[&str]) -> String {
    let new = NewMemory::new(
        text,
        MemoryType::Semantic,
        Scope::Global,
        Some("g"),
        1.0,
        None,
    );
    let about: Vec<String> = about.iter().map(|s| s.to_string()).collect();
    store_with_links(conn, &new, &test_embedding(seed), None, &about, &vis())
        .unwrap()
        .0
        .id
}

fn items(conn: &Connection, cfg: &ReviewConfig) -> Vec<(String, u64)> {
    queue_items(conn, "mentions", &vis(), cfg)
        .unwrap()
        .into_iter()
        .map(|i| (i.id, i.details["memories"].as_u64().unwrap()))
        .collect()
}

#[test]
fn grouped_by_entity_most_memories_first_without_context_entities() {
    let mut conn = test_db();
    let company = entity(&mut conn, "Megacorp", "org", 1);
    let division = entity(&mut conn, "Trustdiv", "org", 2);
    let team = entity(&mut conn, "Teamalpha", "org", 3);
    store_relation(&conn, &division, "part_of", &company).unwrap();
    store_relation(&conn, &team, "part_of", &division).unwrap();
    let svc = entity(&mut conn, "Alphasvc", "service", 4);
    store_relation(&conn, &team, "owns", &svc).unwrap();
    let cache = entity(&mut conn, "Redisbox", "system", 5);
    let metrics = entity(&mut conn, "Metricsdb", "system", 6);
    let person = entity(&mut conn, "Jordan", "person", 7);
    let anchor = entity(&mut conn, "Workspace", "product", 8);
    for i in 0..3u8 {
        fact(
            &mut conn,
            &format!(
                "Alphasvc note {i} for Megacorp Trustdiv Teamalpha: reads Redisbox, Jordan said, in Workspace"
            ),
            20 + i,
            &[&svc],
        );
    }
    fact(&mut conn, "Alphasvc exports to Metricsdb", 30, &[&svc]);
    let cfg = ReviewConfig {
        anchors: vec!["Workspace".into()],
        ..Default::default()
    };
    // Teamalpha is the service's owner, Trustdiv and Megacorp are orgs above orgs,
    // Jordan is a person and Workspace an anchor: none is suggested.
    assert_eq!(items(&conn, &cfg), vec![(cache, 3), (metrics, 1)]);
    let _ = (company, division, team, person, anchor);
}
