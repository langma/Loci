//! Fused prompt push (`push.mode = "fused"`): a vector match needs a second signal.
//!
//! On a real store, cosine alone can't tell a topical hit from an in-domain half-match:
//! both sit around 0.4-0.5. A memory qualifies here by sharing a rare prompt term, by
//! being among the closest memories about an entity the prompt names, or by a cosine high
//! enough on its own. Entity memories themselves are never pushed: they describe a tool,
//! they don't answer a turn.

use std::collections::{HashMap, HashSet};

use anyhow::Result;
use rusqlite::{Connection, params};

use super::push::{EpisodicRule, PreparedPrompt, PushConfig};
use super::search::{RetrievalMode, SearchConfig, SearchResult};

/// Prompt terms counted for rarity, at most: one FTS count each.
const MAX_TERMS: usize = 96;
/// Words read from each end of a long prompt for terms, matching the head-and-tail
/// segment cap.
const EDGE_WORDS: usize = 200;
/// Rare-term keyword candidates fetched per prompt.
const LEXICAL_CANDIDATES: usize = 12;
/// Vector neighbours fetched per segment; entities and hidden rows are dropped after.
const NEIGHBOURS: usize = 20;
/// Linked memories considered per mentioned entity, at most.
const MAX_LINKED: usize = 2000;
/// Closest linked memories hydrated per entity before faded ones are dropped, as a
/// multiple of `push.entity_results`.
const ANCHOR_WINDOW: usize = 4;
/// Score bonus for each second signal, so backed matches rank above bare ones.
const SIGNAL_BONUS: f64 = 0.05;

/// What a prompt offers besides its embedding.
#[derive(Debug, Default, Clone)]
pub struct PromptTerms {
    /// Prompt words and adjacent word pairs held by 1 to `rare_share` of the active
    /// memories the caller can see.
    pub rare: HashSet<String>,
    /// Visible active entities of a pushable kind the prompt names.
    pub entities: Vec<String>,
}

fn significant(w: &str) -> bool {
    w.chars().count() >= 3
        && !w.chars().all(|c| c.is_ascii_digit())
        && !super::push::STOPWORDS.contains(&w)
        && !super::push::ASSENT.contains(&w)
}

/// Candidate terms: significant words and pairs of adjacent significant words, split like
/// [`super::lexical::tokens`] so they match its terms. Long prompts give their head and
/// tail; words and pairs interleave so a long prompt still counts pairs.
fn terms(text: &str) -> Vec<String> {
    let runs: Vec<String> = text
        .split(|c: char| !c.is_alphanumeric())
        .filter(|t| !t.is_empty())
        .map(str::to_lowercase)
        .collect();
    // (part, read from its end): a prompt long enough to overflow the budget gives its
    // head and its tail, the tail read backwards so the trailing ask comes first.
    let edges: Vec<(&[String], bool)> = if runs.len() > 2 * EDGE_WORDS {
        vec![
            (&runs[..EDGE_WORDS], false),
            (&runs[runs.len() - EDGE_WORDS..], true),
        ]
    } else if runs.len() > MAX_TERMS / 2 {
        let mid = runs.len() / 2;
        vec![(&runs[..mid], false), (&runs[mid..], true)]
    } else {
        vec![(&runs[..], false)]
    };
    let share = MAX_TERMS / edges.len();
    let mut seen: HashSet<String> = HashSet::new();
    let mut out: Vec<String> = Vec::new();
    for (n, (part, backwards)) in edges.into_iter().enumerate() {
        // The tail takes whatever share the head left unused.
        let limit = if n == 0 { share } else { MAX_TERMS };
        let order: Vec<usize> = if backwards {
            (0..part.len()).rev().collect()
        } else {
            (0..part.len()).collect()
        };
        for i in order {
            if out.len() >= limit {
                break;
            }
            let w = &part[i];
            if significant(w) && seen.insert(w.clone()) {
                out.push(w.clone());
            }
            if i > 0 && significant(&part[i - 1]) && significant(w) {
                let pair = format!("{} {w}", part[i - 1]);
                if out.len() < limit && seen.insert(pair.clone()) {
                    out.push(pair);
                }
            }
        }
    }
    out
}

/// Rare terms and named entities of a cleaned prompt text, counted over what `group`
/// may see, so other walled or isolated groups never shape the result.
pub fn prompt_terms(
    conn: &Connection,
    text: &str,
    group: &str,
    cfg: &PushConfig,
) -> Result<PromptTerms> {
    let vis = cfg.visibility(group);
    let active = format!("m.superseded_by IS NULL AND {}", vis.sql("m"));
    let n: i64 = conn.query_row(
        &format!("SELECT COUNT(*) FROM memories m WHERE {active}"),
        [],
        |r| r.get(0),
    )?;
    let max_df = ((n as f64 * cfg.rare_share).ceil() as i64).max(3);
    let df_sql = format!(
        "SELECT COUNT(*) FROM memories_fts f JOIN memories m ON m.rowid = f.rowid \
         WHERE memories_fts MATCH ?1 AND {active}"
    );
    let mut df = conn.prepare_cached(&df_sql)?;
    let mut rare = HashSet::new();
    for t in terms(text) {
        // Terms are alphanumeric runs joined by one space: quoted, they are a plain
        // phrase and never FTS syntax.
        let count: i64 = df.query_row(params![format!("\"{t}\"")], |r| r.get(0))?;
        if (1..=max_df).contains(&count) {
            rare.insert(t);
        }
    }
    let mut entities = Vec::new();
    if cfg.entity_results > 0 {
        let mut kind = conn.prepare_cached(
            "SELECT CASE WHEN json_valid(metadata) AND json_type(metadata, '$.kind') = 'text' \
             THEN json_extract(metadata, '$.kind') END FROM memories WHERE id = ?1",
        )?;
        for m in super::about::mentions(conn, None, text, &vis, &cfg.link_allow, &cfg.link_deny)? {
            let k: Option<String> = kind.query_row(params![m.id], |r| r.get(0))?;
            if k.is_some_and(|k| cfg.entity_kinds.iter().any(|e| e.eq_ignore_ascii_case(&k))) {
                entities.push(m.id);
            }
        }
    }
    Ok(PromptTerms { rare, entities })
}

/// The prompt's terms if it is worth embedding: long enough, or short with a rare term
/// or a named entity. `None` means push nothing, without loading the model.
pub fn gate(
    conn: &Connection,
    prompt: &str,
    group: &str,
    cfg: &PushConfig,
) -> Result<Option<PromptTerms>> {
    if !super::push::pushable(prompt, cfg) {
        return Ok(None);
    }
    let text = super::push::own_words(prompt);
    let t = prompt_terms(conn, &text, group, cfg)?;
    let long = text.split_whitespace().count() >= cfg.gate_words;
    Ok((long || !t.rare.is_empty() || !t.entities.is_empty()).then_some(t))
}

/// Type and best cosine over `embeddings` of each of `ids` that has a vector, reading
/// each stored vector once.
fn best_cosines(
    conn: &Connection,
    ids: &[String],
    embeddings: &[Vec<f32>],
) -> Result<HashMap<String, (String, f64)>> {
    let mut out = HashMap::new();
    if ids.is_empty() {
        return Ok(out);
    }
    // Two point lookups rather than a join, so the vec0 table is never the outer loop
    // of a scan (the same form as `vector_search_within`).
    let list = serde_json::to_string(ids)?;
    let mut types: HashMap<String, String> = HashMap::new();
    let mut ty = conn.prepare_cached(
        "SELECT id, type FROM memories WHERE id IN (SELECT value FROM json_each(?1))",
    )?;
    for row in ty.query_map(params![list], |r| {
        Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
    })? {
        let (id, t) = row?;
        types.insert(id, t);
    }
    let mut vec = conn.prepare_cached(
        "SELECT id, embedding FROM memories_vec WHERE id IN (SELECT value FROM json_each(?1))",
    )?;
    for row in vec.query_map(params![list], |r| {
        Ok((r.get::<_, String>(0)?, r.get::<_, Vec<u8>>(1)?))
    })? {
        let (id, blob) = row?;
        let Some(t) = types.remove(&id) else { continue };
        let v = super::bytes_to_embedding(&blob);
        let best = embeddings
            .iter()
            .map(|e| {
                v.iter()
                    .zip(e)
                    .map(|(a, b)| f64::from(*a) * f64::from(*b))
                    .sum::<f64>()
            })
            .fold(f64::MIN, f64::max);
        out.insert(id, (t, best));
    }
    Ok(out)
}

/// Fused candidates, best first: vector neighbours of each segment, keyword matches on
/// the rare terms and the closest memories about each named entity, then the rules above.
pub fn candidates(
    conn: &Connection,
    prepared: &PreparedPrompt,
    session: &str,
    group: &str,
    search: &SearchConfig,
    cfg: &PushConfig,
) -> Result<Vec<SearchResult>> {
    let t = match &prepared.fused {
        Some(t) => t.clone(),
        None => prompt_terms(conn, &prepared.text, group, cfg)?,
    };
    let filter = super::push::filter(group, cfg);
    let nearest = SearchConfig {
        max_results: NEIGHBOURS,
        min_similarity: 0.0,
        confidence_weight: 0.0,
        any_word: false,
        token_budget: usize::MAX,
        track_access: false,
        explain: false,
        mode: RetrievalMode::Hybrid,
        ..search.clone()
    };
    let mut pool: HashMap<String, SearchResult> = HashMap::new();
    for emb in &prepared.embeddings {
        for r in super::search::recall_by_query(conn, emb, "", &filter, &nearest)?.results {
            pool.entry(r.id.clone()).or_insert(r);
        }
    }
    if !t.rare.is_empty() {
        let mut words: Vec<&str> = t.rare.iter().flat_map(|r| r.split(' ')).collect();
        words.sort_unstable();
        words.dedup();
        let keyword = SearchConfig {
            max_results: LEXICAL_CANDIDATES,
            any_word: true,
            mode: RetrievalMode::Lexical,
            ..nearest.clone()
        };
        for r in
            super::search::recall_by_query(conn, &[], &words.join(" "), &filter, &keyword)?.results
        {
            pool.entry(r.id.clone()).or_insert(r);
        }
    }
    // Per named entity: its linked memories ranked by closeness to the prompt.
    let vis = cfg.visibility(group);
    let mut anchored: HashSet<String> = HashSet::new();
    for e in &t.entities {
        let linked = super::about::eligible_linked(
            conn,
            std::slice::from_ref(e),
            &vis,
            "m.superseded_by IS NULL",
            MAX_LINKED,
        )?;
        let mut ranked: Vec<(f64, String)> = best_cosines(conn, &linked, &prepared.embeddings)?
            .into_iter()
            .filter(|(_, (ty, _))| ty != "entity")
            .map(|(id, (_, c))| (c, id))
            .collect();
        ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        // Hydration filters nothing, so faded memories are dropped here, as every other
        // channel drops them, before the closest few are taken.
        let near: Vec<String> = ranked
            .into_iter()
            .take(cfg.entity_results * ANCHOR_WINDOW)
            .map(|(_, id)| id)
            .collect();
        let hydrate = SearchConfig {
            track_access: false,
            ..search.clone()
        };
        let fresh = super::search::recall_by_ids_vis(conn, &near, &vis, &hydrate)?
            .results
            .into_iter()
            .filter(|r| r.effective_confidence >= filter.min_confidence)
            .take(cfg.entity_results);
        for r in fresh {
            anchored.insert(r.id.clone());
            pool.entry(r.id.clone()).or_insert(r);
        }
    }

    let ids: Vec<String> = pool.keys().cloned().collect();
    let cosines = best_cosines(conn, &ids, &prepared.embeddings)?;
    let debug = std::env::var_os("LOCI_PUSH_DEBUG").is_some();
    let mut scored: Vec<(f64, SearchResult)> = Vec::new();
    for (id, r) in pool {
        if r.memory_type == "entity" || r.state != "active" {
            continue;
        }
        let Some(&(_, cos)) = cosines.get(&id) else {
            continue;
        };
        let content_terms = super::lexical::tokens(&r.content);
        let rare_hit = t.rare.iter().any(|x| content_terms.contains(x));
        let entity_hit = anchored.contains(&id);
        let signals = u8::from(rare_hit) + u8::from(entity_hit);
        let penalized =
            cos - cfg.hub_penalty * super::push::unopened(conn, &id, session)?.min(10) as f64;
        if debug {
            eprintln!(
                "push-fused\t{id}\t{}\t{cos:.4}\t{penalized:.4}\t{}\t{}",
                r.memory_type,
                u8::from(rare_hit),
                u8::from(entity_hit)
            );
        }
        let needed = match (r.memory_type.as_str(), cfg.episodic) {
            ("episodic", EpisodicRule::Never) => continue,
            ("episodic", EpisodicRule::Double) => 2,
            _ => 1,
        };
        let backed = penalized >= cfg.fused_similarity && signals >= needed;
        if penalized >= cfg.strong_similarity || backed {
            scored.push((penalized + SIGNAL_BONUS * f64::from(signals), r));
        }
    }
    scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.id.cmp(&b.1.id)));
    let mut previews: HashSet<String> = HashSet::new();
    Ok(scored
        .into_iter()
        .map(|(_, r)| r)
        .filter(|r| previews.insert(super::push::preview_of(&r.content)))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn terms_skip_stopwords_and_keep_significant_pairs() {
        let t = terms("commit the changes and push the empty-scene fix");
        assert!(t.contains(&"empty".to_string()));
        assert!(t.contains(&"empty scene".to_string()));
        assert!(t.contains(&"scene fix".to_string()));
        assert!(!t.iter().any(|x| x == "the" || x == "and"));
        assert!(!t.contains(&"changes and".to_string()));
    }

    #[test]
    fn long_prompts_are_bounded_and_keep_pairs_and_the_tail() {
        let mut text: String = (0..20_000).map(|i| format!("word{i} ")).collect();
        text.push_str("closing ask about zebra rollout");
        let t = terms(&text);
        assert_eq!(t.len(), MAX_TERMS);
        assert!(t.iter().any(|x| x.contains(' ')), "pairs are counted");
        assert!(
            t.contains(&"zebra rollout".to_string()),
            "the tail gets its share"
        );
        let short = terms(&format!("{} zebra rollout", "filler ".repeat(500)));
        assert!(
            short.contains(&"zebra rollout".to_string()),
            "the tail is read"
        );
        // 302 runs: the middle split, whose head alone would fill the budget.
        let mid: String =
            (0..300).map(|i| format!("word{i} ")).collect::<String>() + "zebra rollout";
        let t = terms(&mid);
        assert_eq!(t.len(), MAX_TERMS);
        assert!(
            t.contains(&"zebra rollout".to_string()),
            "a mid-length tail is read"
        );
    }
}
