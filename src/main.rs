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

#[derive(Subcommand)]
enum Command {
    /// Start the MCP server (transport from config or --transport flag)
    Serve {
        /// Override transport: "stdio" or "sse"
        #[arg(long)]
        transport: Option<String>,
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
    },
    /// List memories newest first, with filters and keyset pagination
    List {
        #[command(flatten)]
        args: Box<cli::list::ListArgs>,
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
    let config = config::LociConfig::load()?;

    // Initialize tracing with the configured log level.
    // Log to stderr so stdout stays clean for MCP JSON-RPC.
    let filter =
        EnvFilter::try_new(&config.server.log_level).unwrap_or_else(|_| EnvFilter::new("info"));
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
        Command::Serve { transport } => {
            let transport = transport.as_deref().unwrap_or(&config.server.transport);
            match transport {
                "stdio" => server::serve_stdio(config).await?,
                "sse" => server::serve_sse(config).await?,
                other => anyhow::bail!("unknown transport '{other}'. Supported: stdio, sse"),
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
        } => {
            let mode = mode.parse().map_err(anyhow::Error::msg)?;
            cli::search::search(&config, &query, explain, !no_track_access, mode).await?;
        }
        Command::List { args } => {
            cli::list::list(&config, &args)?;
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
        Command::Compact { dry_run } => {
            cli::maintenance::compact(&config, dry_run).await?;
        }
        Command::Cleanup { dry_run } => {
            cli::maintenance::cleanup(&config, dry_run)?;
        }
        Command::Eval {
            fixtures,
            real_model,
            json,
        } => {
            cli::eval::eval(&config, &fixtures, real_model, json)?;
        }
        Command::Sync { dir } => {
            cli::sync::sync(&config, dir.as_deref())?;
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
