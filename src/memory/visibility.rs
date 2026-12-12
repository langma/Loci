//! Which memories a caller's group may see: the `wall` / `rank` policy.
//!
//! One Rust predicate ([`Visibility::sees`]) and its SQL form ([`Visibility::sql`]);
//! a property test checks they agree on every combination.

use serde::Serialize;

/// `storage.group_visibility`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    /// Group-scoped memories are visible only in their own group.
    #[default]
    Wall,
    /// Groups only rank; isolated groups stay walled.
    Rank,
}

impl Mode {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "wall" => Some(Self::Wall),
            "rank" => Some(Self::Rank),
            _ => None,
        }
    }
}

/// The caller's group and the effective policy.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Visibility {
    pub group: String,
    pub mode: Mode,
    pub isolated: Vec<String>,
}

impl Visibility {
    /// The 0.9.0 rule: global everywhere, group-scoped only in its own group.
    pub fn wall(group: &str) -> Self {
        Self {
            group: group.to_string(),
            mode: Mode::Wall,
            isolated: Vec::new(),
        }
    }

    pub fn new(group: &str, mode: Mode, isolated: &[String]) -> Self {
        let mut isolated = isolated.to_vec();
        isolated.sort();
        isolated.dedup();
        Self {
            group: group.to_string(),
            mode,
            isolated,
        }
    }

    pub fn caller_isolated(&self) -> bool {
        self.isolated.iter().any(|g| g == &self.group)
    }

    fn group_isolated(&self, g: Option<&str>) -> bool {
        g.is_some_and(|g| self.isolated.iter().any(|i| i == g))
    }

    /// Whether a memory with this scope and source group is visible. NULL groups count
    /// as non-isolated and never equal the caller.
    pub fn sees(&self, scope: &str, source_group: Option<&str>) -> bool {
        let own = source_group == Some(self.group.as_str());
        match self.mode {
            Mode::Wall => match scope {
                "global" => true,
                "group" => own,
                _ => false,
            },
            Mode::Rank => {
                if self.group_isolated(source_group) {
                    own
                } else if self.caller_isolated() {
                    scope == "global" || own
                } else {
                    scope == "global" || scope == "group"
                }
            }
        }
    }

    /// SQL form of [`Self::sees`] for a memories table aliased `alias`, never NULL.
    /// Group names are inlined as quoted literals.
    pub fn sql(&self, alias: &str) -> String {
        format!("COALESCE({}, 0)", self.sql_raw(alias))
    }

    fn sql_raw(&self, alias: &str) -> String {
        let a = alias;
        let me = quote(&self.group);
        match self.mode {
            Mode::Wall => format!(
                "({a}.scope = 'global' OR ({a}.scope = 'group' AND {a}.source_group = {me}))"
            ),
            Mode::Rank => {
                let not_iso = if self.isolated.is_empty() {
                    "1".to_string()
                } else {
                    let list: Vec<String> = self.isolated.iter().map(|g| quote(g)).collect();
                    format!(
                        "({a}.source_group IS NULL OR {a}.source_group NOT IN ({}))",
                        list.join(", ")
                    )
                };
                if self.caller_isolated() {
                    format!("({a}.source_group = {me} OR ({a}.scope = 'global' AND {not_iso}))")
                } else {
                    format!(
                        "({a}.source_group = {me} OR ({a}.scope IN ('global', 'group') AND {not_iso}))"
                    )
                }
            }
        }
    }
}

fn quote(s: &str) -> String {
    format!("'{}'", s.replace('\'', "''"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rusqlite::Connection;

    #[test]
    fn rust_and_sql_agree_on_every_combination() {
        let conn = Connection::open_in_memory().unwrap();
        conn.execute_batch("CREATE TABLE m (scope TEXT, source_group TEXT);")
            .unwrap();
        let groups = [None, Some("a"), Some("iso"), Some("o'q")];
        for scope in ["global", "group"] {
            for g in groups {
                conn.execute("INSERT INTO m VALUES (?1, ?2)", rusqlite::params![scope, g])
                    .unwrap();
            }
        }
        let isolated = ["iso".to_string(), "o'q".to_string()];
        for mode in [Mode::Wall, Mode::Rank] {
            for caller in ["a", "iso", "b", "o'q"] {
                for iso in [&isolated[..], &[][..]] {
                    let v = Visibility::new(caller, mode, iso);
                    let sql = format!("SELECT scope, source_group, {} FROM m", v.sql("m"));
                    let mut stmt = conn.prepare(&sql).unwrap();
                    let rows = stmt
                        .query_map([], |r| {
                            Ok((
                                r.get::<_, String>(0)?,
                                r.get::<_, Option<String>>(1)?,
                                r.get::<_, bool>(2)?,
                            ))
                        })
                        .unwrap();
                    for row in rows {
                        let (s, g, seen) = row.unwrap();
                        assert_eq!(
                            v.sees(&s, g.as_deref()),
                            seen,
                            "{mode:?} caller={caller} iso={iso:?} scope={s} group={g:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn truth_table() {
        let iso = ["diary".to_string()];
        let rank = |c: &str| Visibility::new(c, Mode::Rank, &iso);
        // Isolated source: only its own group.
        assert!(!rank("rm3").sees("global", Some("diary")));
        assert!(rank("diary").sees("group", Some("diary")));
        // Isolated caller: globals and its own group.
        assert!(rank("diary").sees("global", Some("rm3")));
        assert!(!rank("diary").sees("group", Some("rm3")));
        // Neither isolated: everything.
        assert!(rank("rm3").sees("group", Some("loci")));
        assert!(rank("rm3").sees("group", None));
        // Wall is the 0.9.0 rule.
        let wall = Visibility::wall("rm3");
        assert!(wall.sees("global", Some("diary")));
        assert!(!wall.sees("group", Some("loci")));
        assert!(!wall.sees("group", None));
    }
}
