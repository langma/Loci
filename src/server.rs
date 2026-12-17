//! MCP server initialization for the stdio and Streamable HTTP transports.
//!
//! Provides [`serve_stdio`] and [`serve_http`] entry points that wire up the database,
//! embedding provider, and MCP tool handler into a running server.

use crate::config::LociConfig;
use crate::db;
use crate::embedding;
use crate::tools::LociTools;
use anyhow::Result;
use axum::body::Bytes;
use axum::extract::{ConnectInfo, Path, Request, State};
use axum::http::{StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use rmcp::ServiceExt;
use std::net::SocketAddr;
use std::sync::{Arc, Mutex};

/// Shared server state: database, embedding provider, config.
type SharedState = (
    Arc<Mutex<rusqlite::Connection>>,
    Arc<dyn embedding::EmbeddingProvider>,
    Arc<LociConfig>,
);

/// Shared setup: open DB, create embedding provider, check model version.
/// Returns (db, embedding, config) wrapped in Arc for sharing.
fn setup_shared_state(config: LociConfig) -> Result<SharedState> {
    let db_path = config.resolved_db_path();
    let conn = db::open_database(&db_path)?;
    tracing::info!(db = %db_path.display(), "database ready");

    // Check for embedding model mismatch
    if let Ok(Some(stored_model)) = db::migrations::get_embedding_model(&conn)
        && stored_model != config.embedding.model
    {
        tracing::warn!(
            stored = %stored_model,
            configured = %config.embedding.model,
            "embedding model changed — run `loci re-embed` to update all vectors"
        );
    }

    let db = Arc::new(Mutex::new(conn));

    // Loaded on first use: the server starts, and lexical recall works, without the
    // model files. Store and hybrid recall report "model unavailable" until they exist.
    let embedding: Arc<dyn embedding::EmbeddingProvider> =
        Arc::new(embedding::LazyProvider::new(config.embedding.clone()));

    let config = Arc::new(config);

    Ok((db, embedding, config))
}

/// Start the MCP server over stdio transport.
pub async fn serve_stdio(config: LociConfig) -> Result<()> {
    tracing::info!("starting Loci MCP server on stdio");

    let (db, embedding, config) = setup_shared_state(config)?;

    let tools = LociTools::new(db, embedding, config);
    let transport = rmcp::transport::stdio();

    let server = tools.serve(transport).await?;
    tracing::info!("MCP server running — waiting for client");

    server.waiting().await?;
    tracing::info!("MCP server shut down");

    Ok(())
}

/// Client-admission rules of the HTTP transport.
struct HttpGuard {
    allowed_ips: Vec<ipnet::IpNet>,
    token: Option<String>,
}

/// Compare without an early exit on the first differing byte.
fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    let mut diff = a.len() ^ b.len();
    for i in 0..a.len().max(b.len()) {
        diff |= usize::from(a.get(i).copied().unwrap_or(0) ^ b.get(i).copied().unwrap_or(0));
    }
    diff == 0
}

/// Reject peers outside `allowed_ips`, then requests without the static bearer token.
async fn admit(
    State(guard): State<Arc<HttpGuard>>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    req: Request,
    next: Next,
) -> Response {
    // An IPv4 peer on a dual-stack socket arrives as ::ffff:a.b.c.d.
    let ip = peer.ip().to_canonical();
    if !guard.allowed_ips.iter().any(|net| net.contains(&ip)) {
        tracing::warn!(peer = %ip, "rejected: peer outside server.allowed_ips");
        return (StatusCode::FORBIDDEN, "forbidden").into_response();
    }
    if let Some(token) = &guard.token {
        let given = req
            .headers()
            .get(header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.split_once(' '))
            .filter(|(scheme, _)| scheme.eq_ignore_ascii_case("bearer"))
            .map(|(_, t)| t.trim());
        if !given.is_some_and(|t| constant_time_eq(t.as_bytes(), token.as_bytes())) {
            tracing::warn!(peer = %ip, "rejected: missing or wrong bearer token");
            return (
                StatusCode::UNAUTHORIZED,
                [(header::WWW_AUTHENTICATE, "Bearer")],
                "unauthorized",
            )
                .into_response();
        }
    }
    next.run(req).await
}

/// What the hook route serves from: the same database, model and config as the tools.
#[derive(Clone)]
struct HookState {
    db: Arc<Mutex<rusqlite::Connection>>,
    embedding: Arc<dyn embedding::EmbeddingProvider>,
    config: Arc<LociConfig>,
}

/// `POST /hook/<event>`: `loci hook` for a client on another machine. The body is a
/// [`HookRequest`](crate::cli::hook::HookRequest) the client resolved against its own
/// filesystem; the answer is the computed outcome, which the client formats itself.
async fn hook_route(
    State(state): State<HookState>,
    Path(event): Path<String>,
    body: Bytes,
) -> Response {
    use crate::cli::hook::{Embedder, HookEvent, HookRequest, compute};
    use clap::ValueEnum;

    let Ok(event) = HookEvent::from_str(&event, true) else {
        return (StatusCode::NOT_FOUND, "unknown hook event").into_response();
    };
    let req: HookRequest = if body.is_empty() {
        HookRequest::default()
    } else {
        match serde_json::from_slice(&body) {
            Ok(r) => r,
            Err(e) => {
                return (
                    StatusCode::BAD_REQUEST,
                    format!("invalid hook request: {e}"),
                )
                    .into_response();
            }
        }
    };
    let result = tokio::task::spawn_blocking(move || {
        let group = req
            .group
            .clone()
            .unwrap_or_else(|| state.config.storage.default_group.clone());
        let mut conn = state.db.lock().unwrap_or_else(|e| e.into_inner());
        compute(
            &state.config,
            &mut conn,
            &Embedder::Shared(state.embedding.as_ref()),
            event,
            &req,
            &group,
        )
    })
    .await;
    match result {
        Ok(Ok(outcome)) => axum::Json(outcome).into_response(),
        Ok(Err(e)) => {
            tracing::warn!(error = %format!("{e:#}"), event = ?event, "hook failed");
            (StatusCode::INTERNAL_SERVER_ERROR, "hook failed").into_response()
        }
        Err(e) => {
            tracing::error!(error = %e, "hook task failed");
            (StatusCode::INTERNAL_SERVER_ERROR, "hook failed").into_response()
        }
    }
}

/// Resolve on SIGINT (ctrl-c) or, on unix, SIGTERM.
async fn shutdown_signal() {
    let ctrl_c = async {
        tokio::signal::ctrl_c()
            .await
            .expect("failed to listen for ctrl-c");
    };
    #[cfg(unix)]
    let term = async {
        tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
            .expect("failed to listen for SIGTERM")
            .recv()
            .await;
    };
    #[cfg(not(unix))]
    let term = std::future::pending::<()>();
    tokio::select! {
        _ = ctrl_c => tracing::info!("received SIGINT, shutting down HTTP server"),
        _ = term => tracing::info!("received SIGTERM, shutting down HTTP server"),
    }
}

/// Start the MCP server over Streamable HTTP at `/mcp`, until SIGINT or SIGTERM.
pub async fn serve_http(config: LociConfig) -> Result<()> {
    let bind_addr = format!("{}:{}", config.server.host, config.server.port);
    let listener = tokio::net::TcpListener::bind(&bind_addr).await?;
    serve_http_on(listener, config, shutdown_signal()).await
}

/// Serve on an already bound listener until `shutdown` resolves. Open sessions are
/// closed first, so long-lived streams don't hold the shutdown up.
pub async fn serve_http_on(
    listener: tokio::net::TcpListener,
    config: LociConfig,
    shutdown: impl std::future::Future<Output = ()> + Send + 'static,
) -> Result<()> {
    use rmcp::transport::streamable_http_server::{
        StreamableHttpServerConfig, StreamableHttpService, session::local::LocalSessionManager,
    };

    let addr = listener.local_addr()?;
    let guard = Arc::new(HttpGuard {
        allowed_ips: config.server.parsed_allowed_ips()?,
        token: config.server.token.clone().filter(|t| !t.is_empty()),
    });
    if guard.token.is_none() && !addr.ip().is_loopback() {
        tracing::warn!(
            %addr,
            "HTTP transport is bound beyond loopback without server.token: \
             anyone in server.allowed_ips can read and change every memory"
        );
    }

    let cancel = tokio_util::sync::CancellationToken::new();
    let mut http_config =
        StreamableHttpServerConfig::default().with_cancellation_token(cancel.clone());
    if guard.token.is_some() || !addr.ip().is_loopback() {
        // The Host check defends a token-less loopback server against DNS rebinding. A
        // rebinding page can't know the token, and a server bound beyond loopback is
        // reached under its own hostnames, so there the check would only turn away
        // legitimate clients; allowed_ips and the token do the admitting.
        http_config = http_config.disable_allowed_hosts();
    }

    tracing::info!(
        %addr,
        allowed_ips = ?config.server.allowed_ips,
        token = guard.token.is_some(),
        "starting Loci MCP server on Streamable HTTP"
    );
    let (db, embedding, config) = setup_shared_state(config)?;

    let hook_state = HookState {
        db: db.clone(),
        embedding: embedding.clone(),
        config: config.clone(),
    };
    let service = StreamableHttpService::new(
        move || {
            Ok(LociTools::new(
                db.clone(),
                embedding.clone(),
                config.clone(),
            ))
        },
        LocalSessionManager::default().into(),
        http_config,
    );
    let router = axum::Router::new()
        .nest_service("/mcp", service)
        .route(
            "/hook/{event}",
            axum::routing::post(hook_route).with_state(hook_state),
        )
        .layer(middleware::from_fn_with_state(guard, admit));

    tracing::info!("MCP server listening at http://{addr}/mcp (hooks at /hook/<event>)");
    axum::serve(
        listener,
        router.into_make_service_with_connect_info::<SocketAddr>(),
    )
    .with_graceful_shutdown(async move {
        shutdown.await;
        cancel.cancel();
    })
    .await?;
    tracing::info!("HTTP server shut down");
    Ok(())
}
