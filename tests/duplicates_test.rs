//! F4: the lexical channel of `similar` warnings and the `duplicates` review queue.
//! All content is synthetic.

mod helpers;

use helpers::{similar_embedding, test_db, test_embedding};
use loci::memory::consolidate::{ConsolidateRequest, consolidate};
use loci::memory::review::{ReviewConfig, queue_items};
use loci::memory::store::{NewMemory, StoreMemoryResult, store_new_memory};
use loci::memory::types::{MemoryType, Scope};
use loci::memory::visibility::{Mode, Visibility};
use rusqlite::Connection;

const LESSON: &str = "Shell pitfall: the zsh autoload stub for quuxtool is broken, so quuxtool \
    fails with \"frobnicate definition file not found\"; call /opt/quux/bin/quuxtool directly.";
const PARAPHRASE: &str = "When quuxtool fails with \"frobnicate definition file not found\" \
    (a broken zsh autoload stub), run /opt/quux/bin/quuxtool by its full path instead.";

fn filler(conn: &mut Connection) {
    // A corpus where everyday words are common.
    for i in 0..30u8 {
        let text = format!("Note {i}: the shell on the laptop is zsh, and the file is not found");
        store(conn, &text, "g", MemoryType::Procedural, 100 + i, None);
    }
}

fn store(
    conn: &mut Connection,
    text: &str,
    group: &str,
    t: MemoryType,
    seed: u8,
    lexical: Option<f64>,
) -> StoreMemoryResult {
    store_emb(conn, text, group, t, &test_embedding(seed), lexical)
}

fn store_emb(
    conn: &mut Connection,
    text: &str,
    group: &str,
    t: MemoryType,
    emb: &[f32],
    lexical: Option<f64>,
) -> StoreMemoryResult {
    let vis = Visibility::new("g", Mode::Rank, &[]);
    let mut new = NewMemory::new(text, t, Scope::Global, Some(group), 1.0, None);
    new.similar_threshold = Some(0.80);
    new.similar_lexical = lexical;
    new.visibility = Some(&vis);
    store_new_memory(conn, &new, emb, Some(0.92)).unwrap()
}

fn pairs(conn: &Connection) -> Vec<(String, String, String)> {
    let vis = Visibility::new("g", Mode::Rank, &[]);
    queue_items(conn, "duplicates", &vis, &ReviewConfig::default())
        .unwrap()
        .into_iter()
        .map(|i| {
            (
                i.id,
                i.details["other"].as_str().unwrap().to_string(),
                i.details["via"].as_str().unwrap().to_string(),
            )
        })
        .collect()
}

#[test]
fn a_paraphrase_with_shared_literals_is_reported_lexically() {
    let mut conn = test_db();
    filler(&mut conn);
    store(&mut conn, LESSON, "other", MemoryType::Procedural, 1, None);
    // Orthogonal embeddings: only the lexical channel can see it.
    let off = store(&mut conn, PARAPHRASE, "g", MemoryType::Procedural, 2, None);
    assert!(off.similar.is_empty());
    let json = serde_json::to_value(&off).unwrap();
    assert!(json.get("similar").is_none());

    let mut conn = test_db();
    filler(&mut conn);
    let old2 = store(&mut conn, LESSON, "other", MemoryType::Procedural, 1, None).id;
    let r = store(
        &mut conn,
        PARAPHRASE,
        "g",
        MemoryType::Procedural,
        2,
        Some(0.4),
    );
    assert_eq!(r.similar.len(), 1, "{:?}", r.similar);
    let s = &r.similar[0];
    assert_eq!(s.id, old2);
    assert_eq!(s.via, "lexical");
    assert!(s.lexical.unwrap() >= 0.4);
    assert_eq!(
        s.group.as_deref(),
        Some("other"),
        "a match in another visible group"
    );
    assert!(s.similarity.abs() < 1e-6, "cosine is still reported");

    // The same pair is in the duplicates queue, once, under the newer memory.
    assert_eq!(pairs(&conn), vec![(r.id, old2, "lexical".to_string())]);
}

#[test]
fn a_different_type_is_never_a_duplicate() {
    let mut conn = test_db();
    filler(&mut conn);
    store(&mut conn, LESSON, "g", MemoryType::Procedural, 1, None);
    let r = store(
        &mut conn,
        PARAPHRASE,
        "g",
        MemoryType::Semantic,
        2,
        Some(0.4),
    );
    assert!(r.similar.is_empty());
    assert!(pairs(&conn).is_empty());
}

#[test]
fn vector_pairs_are_listed_and_consolidations_are_not_paired_with_their_sources() {
    let mut conn = test_db();
    let a = store(&mut conn, "alpha fact", "g", MemoryType::Semantic, 1, None).id;
    // Cosine about 0.88: similar, not deduplicated.
    let mut e = test_embedding(1);
    e[2] = 0.55;
    let n: f32 = e.iter().map(|x| x * x).sum::<f32>().sqrt();
    e.iter_mut().for_each(|x| *x /= n);
    let b = store_emb(
        &mut conn,
        "alpha fact again",
        "g",
        MemoryType::Semantic,
        &e,
        None,
    );
    assert!(!b.deduplicated);
    let got = pairs(&conn);
    assert_eq!(got, vec![(b.id.clone(), a.clone(), "vector".to_string())]);

    // A summary that keeps its sources active is not their duplicate.
    let ids = vec![a.clone(), b.id.clone()];
    let c = consolidate(
        &mut conn,
        &ConsolidateRequest {
            source_ids: &ids,
            content: "alpha fact, summarised",
            memory_type: MemoryType::Semantic,
            group: "g",
            visibility: None,
            confidence: 1.0,
            metadata: None,
            supersede_sources: false,
        },
        &similar_embedding(&test_embedding(1)),
    )
    .unwrap();
    let got = pairs(&conn);
    assert!(
        got.iter().all(|(x, y, _)| *x != c.id && *y != c.id),
        "{got:?}"
    );
    assert_eq!(got.len(), 1);
}
