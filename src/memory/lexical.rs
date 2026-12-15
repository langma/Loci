//! Lexical near-duplicate signal: how much rare vocabulary two memories share.
//!
//! Embeddings miss paraphrases that keep the same rare literals (an error message, a
//! path, a flag). A text's terms are its words and adjacent word pairs; a term is rare
//! when it occurs in 2 to [`max_df`] active memories (shared, but not boilerplate). Two
//! memories' score is the IDF weight of the rare terms they share over the smaller of
//! their rare-term weights: 1.0 when one's rare vocabulary is contained in the other's.
//! Used for `similar` warnings on store and the `duplicates` review queue; it never
//! merges anything.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use anyhow::Result;
use rusqlite::Connection;

/// A pair must share at least this many rare terms.
pub const MIN_SHARED: usize = 5;

/// A text's terms: lowercase alphanumeric runs of at least 3 characters that are not all
/// digits, plus every pair of adjacent runs (`"usr bin"`, `"cp i"`), which catches
/// shared literal phrases.
pub fn tokens(text: &str) -> BTreeSet<String> {
    let runs: Vec<String> = text
        .split(|c: char| !c.is_alphanumeric())
        .filter(|t| !t.is_empty())
        .map(str::to_lowercase)
        .collect();
    let mut out: BTreeSet<String> = runs
        .iter()
        .filter(|t| t.chars().count() >= 3 && !t.chars().all(|c| c.is_ascii_digit()))
        .cloned()
        .collect();
    for w in runs.windows(2) {
        out.insert(format!("{} {}", w[0], w[1]));
    }
    out
}

/// A term in more memories than this is boilerplate (a template's words, the user's
/// everyday tools), not evidence of the same lesson: 1% of the corpus, at least 3.
pub fn max_df(n: usize) -> usize {
    (n / 100).max(3)
}

/// BM25 inverse document frequency.
fn idf(n: usize, df: usize) -> f64 {
    let (n, df) = (n as f64, df as f64);
    ((n - df + 0.5) / (df + 0.5) + 1.0).ln()
}

/// An active memory in the corpus.
#[derive(Debug, Clone)]
pub struct Doc {
    pub id: String,
    pub memory_type: String,
    pub scope: String,
    pub source_group: Option<String>,
    pub content: String,
    terms: BTreeSet<String>,
}

/// Every active memory's terms and the document frequency of each term.
#[derive(Debug, Default)]
pub struct Corpus {
    pub docs: Vec<Doc>,
    df: HashMap<String, usize>,
    /// Rare terms -> documents holding them; built on first use.
    index: Option<HashMap<String, Vec<usize>>>,
}

impl Corpus {
    /// Load every active memory. Superseded versions are left out, so a lesson stored
    /// many times doesn't make its own words look common.
    pub fn load(conn: &Connection) -> Result<Self> {
        let mut stmt = conn.prepare(
            "SELECT id, type, scope, source_group, content FROM memories \
             WHERE superseded_by IS NULL ORDER BY id",
        )?;
        let docs = stmt
            .query_map([], |r| {
                let content: String = r.get(4)?;
                Ok(Doc {
                    id: r.get(0)?,
                    memory_type: r.get(1)?,
                    scope: r.get(2)?,
                    source_group: r.get(3)?,
                    terms: tokens(&content),
                    content,
                })
            })?
            .collect::<Result<Vec<_>, _>>()?;
        let mut c = Self {
            docs,
            ..Self::default()
        };
        for d in &c.docs {
            for t in &d.terms {
                *c.df.entry(t.clone()).or_default() += 1;
            }
        }
        Ok(c)
    }

    /// Add a text not stored yet (the store path), counted like any other document.
    /// Returns its index.
    pub fn add(&mut self, doc_id: &str, memory_type: &str, content: &str) -> usize {
        let terms = tokens(content);
        for t in &terms {
            *self.df.entry(t.clone()).or_default() += 1;
        }
        self.docs.push(Doc {
            id: doc_id.to_string(),
            memory_type: memory_type.to_string(),
            scope: String::new(),
            source_group: None,
            content: content.to_string(),
            terms,
        });
        self.index = None;
        self.docs.len() - 1
    }

    fn rare(&self, t: &str) -> bool {
        self.df
            .get(t)
            .is_some_and(|&d| d >= 2 && d <= max_df(self.docs.len()))
    }

    fn weight(&self, t: &str) -> f64 {
        idf(self.docs.len(), self.df.get(t).copied().unwrap_or(0))
    }

    fn rare_weight(&self, i: usize) -> f64 {
        self.docs[i]
            .terms
            .iter()
            .filter(|t| self.rare(t))
            .map(|t| self.weight(t))
            .sum()
    }

    /// Lexical score of documents `a` and `b`, or `None` below [`MIN_SHARED`] shared
    /// rare terms.
    pub fn score(&self, a: usize, b: usize) -> Option<f64> {
        let (da, db) = (&self.docs[a], &self.docs[b]);
        let shared: Vec<&String> = da
            .terms
            .intersection(&db.terms)
            .filter(|t| self.rare(t))
            .collect();
        if shared.len() < MIN_SHARED {
            return None;
        }
        let w: f64 = shared.iter().map(|t| self.weight(t)).sum();
        let base = self.rare_weight(a).min(self.rare_weight(b));
        (base > 0.0).then(|| (w / base).min(1.0))
    }

    /// Documents of the same type sharing at least [`MIN_SHARED`] rare terms with
    /// document `i`, with their score, by index.
    pub fn neighbours(&mut self, i: usize) -> Vec<(usize, f64)> {
        if self.index.is_none() {
            let mut index: HashMap<String, Vec<usize>> = HashMap::new();
            for (j, d) in self.docs.iter().enumerate() {
                for t in d.terms.iter().filter(|t| self.rare(t)) {
                    index.entry(t.clone()).or_default().push(j);
                }
            }
            self.index = Some(index);
        }
        let index = self.index.as_ref().expect("built above");
        let mut shared: BTreeMap<usize, usize> = BTreeMap::new();
        for t in &self.docs[i].terms {
            for &j in index.get(t).into_iter().flatten() {
                if j != i && self.docs[j].memory_type == self.docs[i].memory_type {
                    *shared.entry(j).or_default() += 1;
                }
            }
        }
        shared
            .into_iter()
            .filter(|(_, n)| *n >= MIN_SHARED)
            .filter_map(|(j, _)| self.score(i, j).map(|s| (j, s)))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokens_are_words_and_adjacent_pairs() {
        let t = tokens("Run /usr/bin/diff: not found (2026)");
        let v: Vec<&str> = t.iter().map(String::as_str).collect();
        assert_eq!(
            v,
            [
                "bin",
                "bin diff",
                "diff",
                "diff not",
                "found",
                "found 2026",
                "not",
                "not found",
                "run",
                "run usr",
                "usr",
                "usr bin"
            ]
        );
    }

    #[test]
    fn shared_rare_literals_score_and_boilerplate_does_not() {
        let mut texts = vec![
            "zsh diff fails: function definition file not found; call /usr/bin/diff".to_string(),
            "broken diff in zsh, function definition file not found, use /usr/bin/diff".into(),
            "cp is aliased to cp -i in zsh and hangs".into(),
        ];
        texts.extend((0..20).map(|i| format!("note {i} about zsh")));
        let mut c = Corpus::default();
        for (i, t) in texts.iter().enumerate() {
            c.add(&format!("m{i}"), "procedural", t);
        }
        let n = c.neighbours(0);
        assert_eq!(n.len(), 1, "{n:?}");
        assert_eq!(n[0].0, 1);
        assert!(n[0].1 > 0.5, "{n:?}");
        assert!(c.neighbours(2).is_empty());
    }
}
