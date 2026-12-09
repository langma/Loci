//! Engine benchmark (plan "Performance"): 10k memories with synthetic normalized
//! embeddings and a hub-heavy relation graph; measures search plus expansion, excluding
//! query embedding and the access-tracking write (`track_access: false`), against a
//! ~50 ms target on a dev laptop. Ignored by default; run with
//! `cargo test --release --test perf_bench -- --ignored --nocapture`. Timings are
//! printed; the assertion only catches gross regressions.

mod helpers;

use helpers::test_db;
use loci::memory::relations::store_relation_with_id;
use loci::memory::search::{RetrievalMode, SearchConfig, SearchFilter, recall_by_query};
use loci::memory::store::{NewMemory, store_new_memory};
use loci::memory::types::{MemoryType, Scope};

/// A deterministic pseudo-random unit vector (xorshift), distinct per seed, so dedup
/// never fires by accident.
fn vector(seed: u64) -> Vec<f32> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut v: Vec<f32> = (0..384)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x % 2000) as f32 / 1000.0 - 1.0
        })
        .collect();
    let n = v.iter().map(|a| a * a).sum::<f32>().sqrt();
    v.iter_mut().for_each(|a| *a /= n);
    v
}

#[test]
#[ignore]
fn search_and_expansion_on_10k_memories() {
    let mut conn = test_db();
    let words = [
        "deploy", "cache", "rust", "sqlite", "vector", "sync", "agent", "memory",
    ];
    let mut entities = Vec::new();
    let started = std::time::Instant::now();
    for i in 0..10_000u64 {
        let t = if i % 10 == 0 {
            MemoryType::Entity
        } else {
            MemoryType::Semantic
        };
        let content = format!(
            "synthetic note {i} about {} and {}",
            words[(i % 8) as usize],
            words[((i / 8) % 8) as usize]
        );
        let new = NewMemory::new(&content, t, Scope::Global, Some("g"), 1.0, None);
        let id = store_new_memory(&mut conn, &new, &vector(i), None)
            .unwrap()
            .id;
        if t == MemoryType::Entity {
            entities.push(id);
        }
    }
    // A hub related to every other entity (about 1,000 edges).
    let hub = entities[0].clone();
    for (n, e) in entities.iter().enumerate().skip(1) {
        store_relation_with_id(
            &conn,
            &format!("rel-{n}"),
            &hub,
            "links",
            e,
            "2026-01-01T00:00:00Z",
        )
        .unwrap();
    }
    eprintln!("setup: {:?}", started.elapsed());

    let filter = SearchFilter {
        memory_type: None,
        scope: None,
        group: "g".into(),
        min_confidence: 0.0,
        include_superseded: false,
        expand_relations: true,
        meta: Default::default(),
    };
    let hybrid = SearchConfig {
        max_results: 10,
        track_access: false,
        ..SearchConfig::default()
    };
    let lexical = SearchConfig {
        mode: RetrievalMode::Lexical,
        ..hybrid.clone()
    };
    let query = vector(0); // nearest to the hub entity
    for (name, cfg, emb) in [
        ("hybrid", &hybrid, &query[..]),
        ("lexical", &lexical, &[][..]),
    ] {
        let mut times = Vec::new();
        for _ in 0..40 {
            let t = std::time::Instant::now();
            let r = recall_by_query(&conn, emb, "deploy cache", &filter, cfg).unwrap();
            times.push(t.elapsed());
            assert!(!r.results.is_empty());
            if name == "hybrid" {
                // The hub is a seed, so expansion walks its ~1,000 edges. Its neighbours
                // are mostly direct candidates already, so few or none surface with
                // `via`; expansion correctness is covered by relation_expansion_test.
                assert!(r.results.iter().any(|x| x.id == hub), "the hub is a seed");
            }
        }
        times.sort();
        let p50 = times[times.len() / 2];
        let p95 = times[times.len() * 95 / 100];
        eprintln!("{name}: p50 {p50:?}, p95 {p95:?} (target ~50 ms)");
        assert!(
            p50.as_millis() < 500,
            "{name} p50 {p50:?}: gross regression"
        );
    }
}
