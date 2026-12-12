//! `loci review`: the `memory_review` queues on the command line.

use anyhow::Result;

use crate::config::LociConfig;

/// Print counts, or one page of `queue`.
pub fn review(
    config: &LociConfig,
    queue: Option<&str>,
    cursor: Option<&str>,
    group: Option<&str>,
    json: bool,
) -> Result<()> {
    let conn = crate::db::open_database(config.resolved_db_path())?;
    let vis = config.visibility(group.unwrap_or(&config.storage.default_group));
    let cfg = crate::memory::review::ReviewConfig {
        link_allow: config.map.link_allow.clone(),
        link_deny: config.map.link_deny.clone(),
        anchors: config.map.anchors.values().flatten().cloned().collect(),
    };
    match queue {
        None => {
            let s = crate::memory::review::summary(&conn, &vis, &cfg)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&s)?);
            } else {
                for (q, c) in &s.counts {
                    println!(
                        "{q:<12} {} errors, {} warnings, {} to do",
                        c.errors, c.warnings, c.todo
                    );
                }
            }
        }
        Some(q) => {
            let p = crate::memory::review::page(&conn, q, cursor, &vis, &cfg)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&p)?);
            } else {
                for i in &p.items {
                    println!("[{}] {} {}", i.severity, i.kind, i.id);
                    if let Some(pr) = &i.preview {
                        println!("    {}", pr.replace('\n', " "));
                    }
                    if !i.details.is_null() {
                        println!("    {}", i.details);
                    }
                }
                println!("{} of {} shown", p.items.len(), p.total);
                if let Some(c) = &p.next_cursor {
                    let g = group
                        .map(|g| format!(" --group '{}'", g.replace('\'', "'\\''")))
                        .unwrap_or_default();
                    println!("next: loci review {q}{g} --cursor {c}");
                }
            }
        }
    }
    Ok(())
}
