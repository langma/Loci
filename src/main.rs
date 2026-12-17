use anyhow::Result;
use clap::{Parser, Subcommand};
use loci::{cli, config, server};
use std::path::PathBuf;
use tracing_subscriber::EnvFilter;

#[derive(Parser)]
#[command(
    name = "loci",
    version,
    about = "Cognitive memory MCP server for AI agents"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

/// `loci pin` subcommands.
#[derive(Subcommand)]
enum PinAction {
    /// Pin a memory (local only; never replicated)
    Add { id: String },
    /// Remove a pin
    Rm { id: String },
    /// List pins and what they resolve to
    Ls,
}

/// `loci relation` subcommands.
#[derive(Subcommand)]
enum RelationAction {
    /// Delete a relation by ID (replicates; the ID never comes back)
    Rm {
        /// Relation ID
        id: String,
    },
}

/// `loci map` subcommands.
#[derive(Subcommand)]
enum MapCommand {
    /// Write catalog rows from source snapshot files, in one transaction; prints a JSON
    /// report. Rows are matched by catalog key, then adopted by name
    Seed {
        /// Snapshot files, at most one per source
        #[arg(required = true)]
        files: Vec<std::path::PathBuf>,
        /// Run the whole seed and roll it back
        #[arg(long)]
        dry_run: bool,
    },
}

#[derive(Subcommand)]
enum Command {
    /// Start the MCP server (transport from config or --transport flag)
    Serve {
        /// Override transport: "stdio" or "http" (Streamable HTTP at /mcp)
        #[arg(long)]
        transport: Option<String>,
        /// HTTP bind address (default server.host, 127.0.0.1)
        #[arg(long)]
        host: Option<String>,
        /// HTTP port (default server.port, 8080)
        #[arg(long)]
        port: Option<u16>,
        /// Client IP range the HTTP transport accepts, CIDR or single address; repeat or
        /// comma-separate. Replaces server.allowed_ips (default: loopback only)
        #[arg(long = "allowed-ip", value_delimiter = ',')]
        allowed_ips: Vec<String>,
        /// Static bearer token HTTP clients must send (Authorization: Bearer <token>).
        /// Visible in the process list: prefer LOCI_TOKEN or server.token
        #[arg(long)]
        token: Option<String>,
    },
    /// Manage the embedding model
    Model {
        #[command(subcommand)]
        action: ModelAction,
    },
    /// Search memories from the terminal
    Search {
        /// Natural language query
        query: String,
        /// Show ranking diagnostics and why candidates were cut (implies --no-track-access)
        #[arg(long)]
        explain: bool,
        /// Don't update access stats of the returned memories (a read that changes no row)
        #[arg(long)]
        no_track_access: bool,
        /// `hybrid` (default) or `lexical` (keywords only; needs no embedding model)
        #[arg(long, default_value = "hybrid")]
        mode: String,
        /// Drop results no keyword matched whose vector similarity is below this, in
        /// [0, 1] (default: retrieval.min_similarity, 0.3; 0 keeps everything)
        #[arg(long)]
        min_similarity: Option<f64>,
    },
    /// List memories newest first, with filters and keyset pagination
    List {
        #[command(flatten)]
        args: Box<cli::list::ListArgs>,
    },
    /// The context map's catalog
    Map {
        #[command(subcommand)]
        command: MapCommand,
    },
    /// Maintenance queues (structure, unlinked, mentions, orphaned, duplicates, misfiled,
    /// recurring, long); counts without a queue. Read-only; fixes go through the MCP write tools
    Review {
        /// Queue to page through
        queue: Option<String>,
        /// next_cursor from the previous page
        #[arg(long)]
        cursor: Option<String>,
        /// Group (default: `[storage] default_group`)
        #[arg(long)]
        group: Option<String>,
        /// Print JSON
        #[arg(long)]
        json: bool,
    },
    /// Print the working-set block (pins, then top facts and procedures) for a
    /// session-start hook; a read that changes nothing
    Context {
        /// Group (default: `[storage] default_group`)
        #[arg(long)]
        group: Option<String>,
        /// Token budget
        #[arg(long, default_value_t = loci::memory::context::DEFAULT_CONTEXT_BUDGET)]
        budget: usize,
        /// Print JSON
        #[arg(long)]
        json: bool,
    },
    /// Push memory context from a client hook (Claude Code hooks, the opencode
    /// plugin, the pi extension); reads the hook JSON from stdin or --input. Never
    /// fails the client: errors print nothing. `loci hook stats` reports the follow-up rate.
    Hook {
        /// session-start, prompt, subagent-start, stop, or stats
        #[arg(value_enum)]
        event: cli::hook::HookEvent,
        /// Output format: claude (hook JSON) or json (for adapters)
        #[arg(long, value_enum, default_value = "claude")]
        format: cli::hook::HookFormat,
        /// Hook input JSON (default: read stdin)
        #[arg(long)]
        input: Option<String>,
        /// Group (default: `[storage] default_group`)
        #[arg(long)]
        group: Option<String>,
        /// Include the workflow guide at session start (for clients that don't show
        /// MCP server instructions, such as pi)
        #[arg(long)]
        guide: bool,
        /// Keyword recall only: no embedding model, ~50 ms instead of ~1 s
        #[arg(long)]
        lexical: bool,
        /// Call this Loci HTTP server (`http://host:port`) instead of the local database;
        /// sends LOCI_TOKEN / server.token as the bearer token. Default: server.remote,
        /// LOCI_REMOTE
        #[arg(long)]
        remote: Option<String>,
        /// With `stats`: print JSON
        #[arg(long)]
        json: bool,
    },
    /// Manage local pins for the working-set context
    Pin {
        #[command(subcommand)]
        action: PinAction,
    },
    /// Manage entity relations
    Relation {
        #[command(subcommand)]
        action: RelationAction,
    },
    /// Display memory statistics
    Stats {
        /// Filter stats to a specific group
        #[arg(long)]
        group: Option<String>,
    },
    /// Inspect a memory by ID
    Inspect {
        /// Memory ID to inspect
        id: String,
    },
    /// Export all memories as JSON
    Export,
    /// Import memories from a JSON file
    Import {
        /// Path to JSON file
        file: PathBuf,
    },
    /// Delete all memories (requires confirmation)
    Reset,
    /// Run maintenance compaction (compact + promote)
    Compact {
        /// Print what would be compacted and promoted, without changing anything
        #[arg(long)]
        dry_run: bool,
        /// Print candidate source bundles (JSON) for an agent to consolidate with
        /// consolidate_memories; changes nothing and needs no model
        #[arg(long, conflicts_with = "dry_run")]
        candidates: bool,
    },
    /// Clean up stale low-confidence memories
    Cleanup {
        /// Preview what would be deleted without actually deleting
        #[arg(long)]
        dry_run: bool,
    },
    /// Replay an evaluation fixture against temporary databases and report retrieval
    /// quality (Recall@k, MRR, correct-state and false-positive rates)
    Eval {
        /// Fixture JSON file(s)
        #[arg(required = true)]
        fixtures: Vec<PathBuf>,
        /// Use the ONNX model instead of the deterministic hashing embedder
        #[arg(long)]
        real_model: bool,
        /// Print the report as JSON
        #[arg(long)]
        json: bool,
        /// Query relevance floor for every fixture, in [0, 1] (to calibrate
        /// retrieval.min_similarity; default 0.3)
        #[arg(long)]
        min_similarity: Option<f64>,
    },
    /// Replicate memories with other machines through a shared directory
    Sync {
        /// Sync directory (default: `[sync] dir` from config)
        dir: Option<PathBuf>,
    },
    /// Run database diagnostics and health check
    Doctor {
        /// Rebuild the local alias/tag index from stored metadata (repair only)
        #[arg(long)]
        rebuild_index: bool,
    },
    /// Re-embed all memories with the currently configured model
    ReEmbed,
}

#[derive(Subcommand)]
enum ModelAction {
    /// Download the embedding model to ~/.loci/models/
    Download,
    /// Check embedding model download and configuration status
    Status,
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();

    // Load config (for log level)
    let config = match config::LociConfig::load() {
        Ok(c) => c,
        // A hook must never fail its client, not even on a broken config.
        Err(e) if matches!(cli.command, Command::Hook { .. }) => {
            eprintln!("loci hook: {e:#}");
            return Ok(());
        }
        Err(e) => return Err(e),
    };
    // One HTTP server serves clients in many directories, so its own cwd means nothing;
    // a hook resolves from the cwd in its input.
    let skip_cwd = match &cli.command {
        Command::Serve { transport, .. } => {
            transport.as_deref().unwrap_or(&config.server.transport) == "http"
        }
        Command::Hook { .. } => true,
        _ => false,
    };
    let mut config = config;
    if !skip_cwd
        && let Some(group) = std::env::current_dir()
            .ok()
            .and_then(|d| config.group_for_dir(&d))
    {
        config.storage.default_group = group;
        config.storage.group_mapped = true;
    }

    // Initialize tracing with the configured log level.
    // Log to stderr so stdout stays clean for MCP JSON-RPC.
    let filter =
        EnvFilter::try_new(&config.server.log_level).unwrap_or_else(|_| EnvFilter::new("info"));
    // ONNX Runtime logs execution-provider capability notes at warn; they are noise
    // (and land in hook output), so only its errors are shown.
    let filter = filter.add_directive("ort=error".parse().expect("static directive"));
    tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(std::io::stderr)
        .init();

    for key in config.deprecated_keys() {
        tracing::warn!(
            key,
            "config key is deprecated and ignored: decay now uses wall-clock half-lives \
             (maintenance.episodic_half_life_days / semantic_half_life_days)"
        );
    }

    match cli.command {
        Command::Serve {
            transport,
            host,
            port,
            allowed_ips,
            token,
        } => {
            let mut config = config;
            if let Some(host) = host {
                config.server.host = host;
            }
            if let Some(port) = port {
                config.server.port = port;
            }
            if !allowed_ips.is_empty() {
                config.server.allowed_ips = allowed_ips;
            }
            if token.is_some() {
                config.server.token = token;
            }
            config.validate()?;
            let transport = transport.as_deref().unwrap_or(&config.server.transport);
            match transport {
                "stdio" => server::serve_stdio(config).await?,
                "http" => server::serve_http(config).await?,
                other => anyhow::bail!("unknown transport '{other}'. Supported: stdio, http"),
            }
        }
        Command::Model { action } => match action {
            ModelAction::Download => {
                cli::model_download(&config.embedding).await?;
            }
            ModelAction::Status => {
                cli::model_status::model_status(&config)?;
            }
        },
        Command::Search {
            query,
            explain,
            no_track_access,
            mode,
            min_similarity,
        } => {
            let mode = mode.parse().map_err(anyhow::Error::msg)?;
            let mut config = config;
            if let Some(m) = min_similarity {
                config.retrieval.min_similarity = m;
                config.validate()?;
            }
            cli::search::search(&config, &query, explain, !no_track_access, mode).await?;
        }
        Command::List { args } => {
            cli::list::list(&config, &args)?;
        }
        Command::Context {
            group,
            budget,
            json,
        } => {
            let conn = loci::db::open_database(config.resolved_db_path())?;
            let group = group.unwrap_or_else(|| config.storage.default_group.clone());
            let block = loci::memory::context::context_at_vis(
                &conn,
                &config.visibility(&group),
                budget,
                None,
                config.half_lives(),
                chrono::Utc::now(),
            )?;
            if json {
                println!("{}", serde_json::to_string_pretty(&block)?);
            } else {
                print!("{}", loci::memory::context::format_context(&block));
            }
        }
        Command::Hook {
            event,
            format,
            input,
            group,
            guide,
            lexical,
            remote,
            json,
        } => {
            let mut config = config;
            if remote.is_some() {
                config.server.remote = remote;
            }
            if event == cli::hook::HookEvent::Stats {
                config.validate()?;
                cli::hook::stats(&config, json).await?;
            } else if let Err(e) = config.validate() {
                // A hook never fails its client, a bad --remote included.
                eprintln!("loci hook: {e:#}");
            } else {
                cli::hook::hook(
                    &config,
                    &cli::hook::HookArgs {
                        event,
                        format,
                        input,
                        group,
                        guide,
                        lexical,
                    },
                )
                .await;
            }
        }
        Command::Pin { action } => {
            let conn = loci::db::open_database(config.resolved_db_path())?;
            match action {
                PinAction::Add { id } => {
                    loci::memory::context::pin(&conn, &id)?;
                    println!("Pinned {id}.");
                }
                PinAction::Rm { id } => {
                    loci::memory::context::unpin(&conn, &id)?;
                    println!("Unpinned {id}.");
                }
                PinAction::Ls => {
                    for p in loci::memory::context::pins(&conn)? {
                        println!("{}  {}", p.memory_id, serde_json::to_string(&p.resolution)?);
                    }
                }
            }
        }
        Command::Relation {
            action: RelationAction::Rm { id },
        } => {
            let mut conn = loci::db::open_database(config.resolved_db_path())?;
            loci::memory::relations::delete_relations(
                &mut conn,
                &[loci::memory::relations::DeleteTarget::Id(id.clone())],
                &config.visibility(&config.storage.default_group),
            )?;
            println!("Deleted relation {id}.");
        }
        Command::Stats { group } => {
            cli::stats::stats(&config, group.as_deref())?;
        }
        Command::Inspect { id } => {
            cli::inspect::inspect(&config, &id)?;
        }
        Command::Export => {
            cli::export::export(&config)?;
        }
        Command::Import { file } => {
            cli::import::import(&config, &file).await?;
        }
        Command::Reset => {
            cli::reset::reset(&config)?;
        }
        Command::Compact {
            dry_run,
            candidates,
        } => {
            if candidates {
                cli::maintenance::candidates(&config)?;
            } else {
                cli::maintenance::compact(&config, dry_run).await?;
            }
        }
        Command::Cleanup { dry_run } => {
            cli::maintenance::cleanup(&config, dry_run)?;
        }
        Command::Eval {
            fixtures,
            real_model,
            json,
            min_similarity,
        } => {
            cli::eval::eval(&config, &fixtures, real_model, json, min_similarity)?;
        }
        Command::Sync { dir } => {
            cli::sync::sync(&config, dir.as_deref())?;
        }
        Command::Map {
            command: MapCommand::Seed { files, dry_run },
        } => {
            cli::map::seed(&config, &files, dry_run)?;
        }
        Command::Review {
            queue,
            cursor,
            group,
            json,
        } => {
            cli::review::review(
                &config,
                queue.as_deref(),
                cursor.as_deref(),
                group.as_deref(),
                json,
            )?;
        }
        Command::Doctor { rebuild_index } => {
            if rebuild_index {
                cli::doctor::rebuild_index(&config)?;
            }
            cli::doctor::doctor(&config)?;
        }
        Command::ReEmbed => {
            cli::re_embed::re_embed(&config).await?;
        }
    }

    Ok(())
}
