//! Kestrel Core — Single Ultra-Light Rust Binary.
//!
//! Combines:
//! 1. CoW Snapshot-Fork Sandbox Engine (Linux OverlayFS + Namespaces + Seccomp-BPF)
//! 2. 5-Stage Live Bottleneck Profiler & Closed-Loop Auto-Tuner
//! 3. Zero-GIL Async Session Router with Radix Prefix-Tree KV Affinity & Straggler Killer
//! 4. Embedded Live Mission Control Telemetry Web Dashboard

use anyhow::{Context, Result};
use axum::extract::{Path, State};
use axum::http::{header, StatusCode};
use axum::response::{Html, IntoResponse};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use clap::{Parser, Subcommand};
use kestrel_profiler::{BottleneckProfiler, ProfilerConfig};
use kestrel_protocol::{
    BatchExecRequest, DaemonTelemetry, DestroyBatchRequest, DestroyBatchResponse, ExecRequest,
    ForkBatchRequest, GuardianStepReport, IsolationPolicy, PrepareSnapshotRequest,
    RegisterWorkerRequest, RouteSessionRequest, SandboxFileReadRequest, SandboxFileWriteRequest,
    StageSample, StragglerPolicy, TreeBranchRequest,
};
use kestrel_router::SessionRouter;
use kestrel_sandbox::SandboxEngine;
use parking_lot::RwLock;
use serde::{Deserialize, Serialize};
use std::fmt::Write as _;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tower_http::cors::CorsLayer;
use tracing::{info, warn};

const DASHBOARD_HTML: &str = include_str!("dashboard.html");

#[derive(Parser)]
#[command(
    name = "kestrel",
    version,
    about = "Ultra-lightweight Rust runtime for Agentic Post-Training (CoW Sandboxes · Zero-Collapse Shield · Zero-GIL Router)"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Start the Kestrel runtime daemon (CoW Sandbox Engine + Profiler + Radix Router + Web UI)
    Daemon {
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        /// TCP port for HTTP API & Mission Control dashboard (set 0 to disable TCP when --unix-socket is given)
        #[arg(long, default_value_t = 7890)]
        port: u16,
        /// Optional Unix Domain Socket path for zero-TCP-overhead local IPC (Linux/macOS)
        #[arg(long)]
        unix_socket: Option<PathBuf>,
        #[arg(long)]
        data_dir: Option<PathBuf>,
        #[arg(long, default_value_t = 15_000)]
        worker_heartbeat_timeout_ms: u64,
    },
    /// Run a native Rust benchmark comparing CoW OverlayFS Snapshot-Fork vs full directory copy
    BenchSandbox {
        /// Number of synthetic repository files in the base snapshot
        #[arg(long, default_value_t = 500)]
        files: usize,
        /// Number of GRPO rollouts to fork in parallel
        #[arg(long, default_value_t = 16)]
        forks: usize,
        /// Number of mid-trajectory tree branches to fork from a mutated rollout
        #[arg(long, default_value_t = 8)]
        tree_branches: usize,
        /// Emit machine-readable JSON
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Query a running Kestrel daemon's live telemetry and bottleneck report
    Status {
        #[arg(long, default_value = "http://127.0.0.1:7890")]
        url: String,
    },
}

struct AppState {
    started_at: Instant,
    sandbox: SandboxEngine,
    profiler: BottleneckProfiler,
    router: SessionRouter,
    guardian_history: RwLock<Vec<GuardianStepReport>>,
}

#[derive(Serialize)]
struct ApiError {
    error: String,
}

fn api_err(code: StatusCode, err: impl std::fmt::Display) -> (StatusCode, Json<ApiError>) {
    (
        code,
        Json(ApiError {
            error: err.to_string(),
        }),
    )
}

#[derive(Deserialize)]
struct CompleteSessionPayload {
    session_id: String,
    latency_ms: f64,
    #[serde(default)]
    group_id: Option<String>,
}

#[derive(Deserialize)]
struct RegisterGroupPayload {
    group_id: String,
    #[serde(default)]
    policy: StragglerPolicy,
}

#[derive(Deserialize)]
struct ReportProgressPayload {
    session_id: String,
    completed_turns: u32,
    #[serde(default)]
    sandbox_id: Option<String>,
    #[serde(default)]
    partial_reward: Option<f64>,
}

#[derive(Deserialize, Default)]
struct WorkerErrorPayload {
    #[serde(default)]
    cooldown_ms: Option<u64>,
}

fn main() -> Result<()> {
    // CRITICAL: Check internal `__ns-worker` mode BEFORE starting any multi-threaded Tokio runtime!
    // Linux requires a single-threaded process to call `unshare(CLONE_NEWUSER)`.
    let raw_args: Vec<String> = std::env::args().collect();
    if raw_args.get(1).map(|s| s.as_str()) == Some("__ns-worker") {
        let runtime_dir = raw_args
            .get(2)
            .map(PathBuf::from)
            .unwrap_or_else(|| std::env::temp_dir().join("kestrel-ns-worker"));
        if let Err(e) = kestrel_sandbox::ns_worker::run_ns_worker_entrypoint(&runtime_dir) {
            eprintln!("kestrel __ns-worker fatal: {}", e);
            std::process::exit(1);
        }
        return Ok(());
    }

    let cli = Cli::parse();
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .context("build tokio runtime")?;

    rt.block_on(async_main(cli))
}

async fn async_main(cli: Cli) -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "kestrel=info,kestrel_sandbox=info".into()),
        )
        .with_target(false)
        .init();

    match cli.command {
        Commands::Daemon {
            host,
            port,
            unix_socket,
            data_dir,
            worker_heartbeat_timeout_ms,
        } => {
            run_daemon(
                host,
                port,
                unix_socket,
                data_dir,
                worker_heartbeat_timeout_ms,
            )
            .await
        }
        Commands::BenchSandbox {
            files,
            forks,
            tree_branches,
            json,
        } => run_bench_sandbox(files, forks, tree_branches, json).await,
        Commands::Status { url } => run_status(&url).await,
    }
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
}

async fn run_daemon(
    host: String,
    port: u16,
    unix_socket: Option<PathBuf>,
    data_dir: Option<PathBuf>,
    heartbeat_timeout_ms: u64,
) -> Result<()> {
    let dir = data_dir.unwrap_or_else(|| std::env::temp_dir().join("kestrel-runtime"));
    let sandbox = SandboxEngine::new(&dir, None).await?;
    let backend = sandbox.backend_kind();
    let state = Arc::new(AppState {
        started_at: Instant::now(),
        sandbox,
        profiler: BottleneckProfiler::new(ProfilerConfig::default()),
        router: SessionRouter::new(heartbeat_timeout_ms),
        guardian_history: RwLock::new(Vec::new()),
    });

    // Background spot-node preemption sweeper
    let sweep_state = Arc::clone(&state);
    tokio::spawn(async move {
        let mut interval = tokio::time::interval(Duration::from_secs(2));
        loop {
            interval.tick().await;
            let evicted = sweep_state.router.sweep_stale_workers();
            for wid in evicted {
                warn!("kestrel-router: evicted stale/preempted worker {}", wid);
            }
        }
    });

    let app = Router::new()
        .route("/", get(serve_dashboard))
        .route("/metrics", get(prometheus_metrics))
        .route("/v1/health", get(health))
        .route("/v1/telemetry", get(telemetry))
        // Snapshots & CoW Sandboxes
        .route("/v1/snapshots", post(prepare_snapshot).get(list_snapshots))
        .route("/v1/sandboxes", get(list_sandboxes))
        .route("/v1/sandboxes/fork", post(fork_sandboxes))
        .route("/v1/sandboxes/branch", post(branch_sandboxes))
        .route("/v1/sandboxes/exec_batch", post(exec_sandbox_batch))
        .route("/v1/sandboxes/destroy_batch", post(destroy_sandbox_batch))
        .route("/v1/sandboxes/:id/exec", post(exec_sandbox))
        .route("/v1/sandboxes/:id/write", post(write_sandbox_file))
        .route("/v1/sandboxes/:id/read", post(read_sandbox_file))
        .route("/v1/sandboxes/:id/diff", get(diff_sandbox))
        .route("/v1/sandboxes/:id", delete(destroy_sandbox))
        // 5-Stage Bottleneck Profiler
        .route("/v1/profiler/sample", post(record_sample))
        .route("/v1/profiler/samples", post(record_samples))
        .route("/v1/profiler/report", get(profiler_report))
        .route("/v1/profiler/reset", post(profiler_reset))
        // Zero-GIL Router, Circuit Breaker & Straggler Killer
        .route("/v1/router/workers", post(register_worker).get(list_workers))
        .route("/v1/router/workers/:id/heartbeat", post(worker_heartbeat))
        .route("/v1/router/workers/:id/drain", post(worker_drain))
        .route("/v1/router/workers/:id/error", post(worker_error))
        .route("/v1/router/workers/:id/evict", post(worker_evict))
        .route("/v1/router/route", post(route_session))
        .route("/v1/router/complete", post(complete_session))
        .route("/v1/router/groups", post(register_group))
        .route("/v1/router/groups/:id/progress", post(report_group_progress))
        .route("/v1/router/groups/:id/stragglers", post(evaluate_stragglers))
        .route("/v1/router/checkpoints", get(list_checkpoints))
        .route("/v1/router/stats", get(router_stats))
        // Live Guardian telemetry feed
        .route("/v1/guardian/step", post(push_guardian_step))
        .route("/v1/guardian/history", get(get_guardian_history))
        .layer(CorsLayer::permissive())
        .with_state(state);

    #[cfg(unix)]
    if let Some(sock_path) = unix_socket {
        if let Some(parent) = sock_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        if sock_path.exists() {
            let _ = std::fs::remove_file(&sock_path);
        }
        let uds = tokio::net::UnixListener::bind(&sock_path)
            .with_context(|| format!("bind unix socket {}", sock_path.display()))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&sock_path, std::fs::Permissions::from_mode(0o600));
        }

        if port == 0 {
            info!(
                "Kestrel v{} daemon listening on unix://{} (sandbox_backend={:?})",
                env!("CARGO_PKG_VERSION"),
                sock_path.display(),
                backend
            );
            let res = serve_unix(uds, app).await;
            let _ = std::fs::remove_file(&sock_path);
            res?;
            return Ok(());
        }

        let addr: SocketAddr = format!("{}:{}", host, port)
            .parse()
            .context("invalid bind address")?;
        let tcp = tokio::net::TcpListener::bind(addr)
            .await
            .with_context(|| format!("bind {}", addr))?;
        info!(
            "Kestrel v{} daemon listening on http://{} AND unix://{} (sandbox_backend={:?})",
            env!("CARGO_PKG_VERSION"),
            addr,
            sock_path.display(),
            backend
        );
        let uds_app = app.clone();
        let uds_task = tokio::spawn(async move {
            let _ = serve_unix(uds, uds_app).await;
        });
        let tcp_res = axum::serve(tcp, app)
            .with_graceful_shutdown(shutdown_signal())
            .await;
        let _ = uds_task.await;
        let _ = std::fs::remove_file(&sock_path);
        tcp_res?;
        return Ok(());
    }

    #[cfg(not(unix))]
    let _ = unix_socket;

    let addr: SocketAddr = format!("{}:{}", host, port)
        .parse()
        .context("invalid bind address")?;
    let listener = tokio::net::TcpListener::bind(addr)
        .await
        .with_context(|| format!("bind {}", addr))?;

    info!(
        "Kestrel v{} daemon listening on http://{} (sandbox_backend={:?}, dashboard=http://{}/)",
        env!("CARGO_PKG_VERSION"),
        addr,
        backend,
        addr
    );
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await?;
    Ok(())
}

#[cfg(unix)]
async fn serve_unix(uds: tokio::net::UnixListener, app: Router) -> Result<()> {
    use hyper::server::conn::http1;
    use hyper_util::rt::TokioIo;
    use tower::Service;

    let shutdown = shutdown_signal();
    tokio::pin!(shutdown);
    loop {
        tokio::select! {
            _ = &mut shutdown => break,
            accept = uds.accept() => {
                let (stream, _) = match accept {
                    Ok(pair) => pair,
                    Err(e) => {
                        warn!("kestrel unix accept error: {}", e);
                        continue;
                    }
                };
                let tower_svc = app.clone();
                tokio::spawn(async move {
                    let io = TokioIo::new(stream);
                    let hyper_svc = hyper::service::service_fn(
                        move |req: hyper::Request<hyper::body::Incoming>| {
                            let mut svc = tower_svc.clone();
                            async move { svc.call(req.map(axum::body::Body::new)).await }
                        },
                    );
                    if let Err(e) = http1::Builder::new()
                        .keep_alive(true)
                        .serve_connection(io, hyper_svc)
                        .await
                    {
                        tracing::debug!("kestrel unix connection closed: {}", e);
                    }
                });
            }
        }
    }
    Ok(())
}

async fn serve_dashboard() -> Html<&'static str> {
    Html(DASHBOARD_HTML)
}

async fn prometheus_metrics(State(st): State<Arc<AppState>>) -> impl IntoResponse {
    let (total_forks, total_tree_branches, mean_fork_ms) = st.sandbox.metrics();
    let prof = st.profiler.report();
    let router = st.router.stats();
    let latest_guard = st.guardian_history.read().last().cloned();

    let mut out = String::with_capacity(2048);
    let _ = writeln!(out, "# HELP kestrel_uptime_seconds Kestrel daemon uptime in seconds.");
    let _ = writeln!(out, "# TYPE kestrel_uptime_seconds gauge");
    let _ = writeln!(out, "kestrel_uptime_seconds {}", st.started_at.elapsed().as_secs());

    let _ = writeln!(out, "# HELP kestrel_snapshots_total Immutable snapshots cached in store.");
    let _ = writeln!(out, "# TYPE kestrel_snapshots_total gauge");
    let _ = writeln!(out, "kestrel_snapshots_total {}", st.sandbox.snapshots_count());

    let _ = writeln!(out, "# HELP kestrel_active_sandboxes Currently active CoW sandboxes.");
    let _ = writeln!(out, "# TYPE kestrel_active_sandboxes gauge");
    let _ = writeln!(out, "kestrel_active_sandboxes {}", st.sandbox.active_sandboxes_count());

    let _ = writeln!(out, "# HELP kestrel_forks_total Cumulative CoW sandbox forks created.");
    let _ = writeln!(out, "# TYPE kestrel_forks_total counter");
    let _ = writeln!(out, "kestrel_forks_total {}", total_forks);

    let _ = writeln!(out, "# HELP kestrel_tree_branches_total Cumulative mid-turn FS+KV tree branches.");
    let _ = writeln!(out, "# TYPE kestrel_tree_branches_total counter");
    let _ = writeln!(out, "kestrel_tree_branches_total {}", total_tree_branches);

    let _ = writeln!(out, "# HELP kestrel_fork_latency_mean_ms Rolling mean CoW fork latency in milliseconds.");
    let _ = writeln!(out, "# TYPE kestrel_fork_latency_mean_ms gauge");
    let _ = writeln!(out, "kestrel_fork_latency_mean_ms {:.4}", mean_fork_ms);

    let _ = writeln!(out, "# HELP kestrel_router_workers_total Total registered inference workers.");
    let _ = writeln!(out, "# TYPE kestrel_router_workers_total gauge");
    let _ = writeln!(out, "kestrel_router_workers_total {}", router.total_workers);
    let _ = writeln!(out, "kestrel_router_workers_healthy {}", router.healthy_workers);
    let _ = writeln!(out, "kestrel_router_workers_draining {}", router.draining_workers);
    let _ = writeln!(out, "kestrel_router_workers_evicted {}", router.evicted_workers);

    let _ = writeln!(out, "# HELP kestrel_router_sessions_total Cumulative sessions routed.");
    let _ = writeln!(out, "# TYPE kestrel_router_sessions_total counter");
    let _ = writeln!(out, "kestrel_router_sessions_total {}", router.total_routed);
    let _ = writeln!(out, "kestrel_router_prefix_hit_rate {:.6}", router.prefix_hit_rate);
    let _ = writeln!(out, "kestrel_router_kv_tokens_saved_total {}", router.estimated_kv_tokens_saved);
    let _ = writeln!(out, "kestrel_router_spot_failovers_total {}", router.spot_failovers);
    let _ = writeln!(out, "kestrel_router_circuit_breakers_tripped_total {}", router.circuit_breakers_tripped);
    let _ = writeln!(out, "kestrel_router_stragglers_cut_total {}", router.stragglers_cut);
    let _ = writeln!(out, "kestrel_router_overhead_mean_us {:.3}", router.mean_router_overhead_us);

    let _ = writeln!(out, "# HELP kestrel_profiler_gpu_efficiency_pct Estimated GPU active efficiency percentage.");
    let _ = writeln!(out, "# TYPE kestrel_profiler_gpu_efficiency_pct gauge");
    let _ = writeln!(
        out,
        "kestrel_profiler_gpu_efficiency_pct {:.3}",
        prof.gpu_utilization_efficiency_pct
    );

    let _ = writeln!(out, "# HELP kestrel_profiler_stage_p50_ms Stage p50 latency in milliseconds.");
    let _ = writeln!(out, "# TYPE kestrel_profiler_stage_p50_ms gauge");
    for s in &prof.stages {
        let label = format!("{:?}", s.stage).to_lowercase();
        let _ = writeln!(out, "kestrel_profiler_stage_p50_ms{{stage=\"{}\"}} {:.4}", label, s.p50_ms);
        let _ = writeln!(out, "kestrel_profiler_stage_p95_ms{{stage=\"{}\"}} {:.4}", label, s.p95_ms);
        let _ = writeln!(out, "kestrel_profiler_stage_share_pct{{stage=\"{}\"}} {:.3}", label, s.share_pct);
    }

    if let Some(g) = latest_guard {
        let _ = writeln!(out, "# HELP kestrel_guardian_kl_train_rollout Latest step Schulman k3 KL divergence.");
        let _ = writeln!(out, "# TYPE kestrel_guardian_kl_train_rollout gauge");
        let _ = writeln!(out, "kestrel_guardian_step {}", g.step);
        let _ = writeln!(out, "kestrel_guardian_kl_train_rollout {:.6}", g.kl_train_rollout);
        let _ = writeln!(out, "kestrel_guardian_entropy {:.6}", g.entropy);
        let _ = writeln!(out, "kestrel_guardian_reward_mean {:.6}", g.reward_mean);
        let _ = writeln!(out, "kestrel_guardian_reward_std {:.6}", g.reward_std);
        if let Some(c) = g.canary_score {
            let _ = writeln!(out, "kestrel_guardian_canary_score {:.6}", c);
        }
    }

    (
        [(header::CONTENT_TYPE, "text/plain; version=0.0.4; charset=utf-8")],
        out,
    )
}

async fn health(State(st): State<Arc<AppState>>) -> impl IntoResponse {
    Json(serde_json::json!({
        "status": "ok",
        "version": env!("CARGO_PKG_VERSION"),
        "uptime_secs": st.started_at.elapsed().as_secs(),
        "sandbox_backend": st.sandbox.backend_kind(),
        "firecracker_available": kestrel_sandbox::firecracker::is_firecracker_available(),
    }))
}

async fn telemetry(State(st): State<Arc<AppState>>) -> impl IntoResponse {
    let (total_forks, total_tree_branches, mean_fork_ms) = st.sandbox.metrics();
    let payload = DaemonTelemetry {
        version: env!("CARGO_PKG_VERSION").to_string(),
        uptime_secs: st.started_at.elapsed().as_secs(),
        sandbox_backend: st.sandbox.backend_kind(),
        snapshots_count: st.sandbox.snapshots_count(),
        active_sandboxes: st.sandbox.active_sandboxes_count(),
        total_forks,
        total_tree_branches,
        mean_fork_ms: (mean_fork_ms * 100.0).round() / 100.0,
        profiler: st.profiler.report(),
        router: st.router.stats(),
        workers: st.router.list_workers(),
        guardian_history: st.guardian_history.read().clone(),
    };
    Json(payload)
}

async fn prepare_snapshot(
    State(st): State<Arc<AppState>>,
    Json(req): Json<PrepareSnapshotRequest>,
) -> impl IntoResponse {
    match st.sandbox.prepare_snapshot(&req) {
        Ok(info) => Ok(Json(info)),
        Err(e) => Err(api_err(StatusCode::BAD_REQUEST, e)),
    }
}

async fn list_snapshots(State(st): State<Arc<AppState>>) -> impl IntoResponse {
    Json(st.sandbox.list_snapshots())
}

async fn list_sandboxes(State(st): State<Arc<AppState>>) -> impl IntoResponse {
    Json(st.sandbox.list_sandboxes())
}

async fn fork_sandboxes(
    State(st): State<Arc<AppState>>,
    Json(req): Json<ForkBatchRequest>,
) -> impl IntoResponse {
    match st.sandbox.fork_batch(&req).await {
        Ok(resp) => Ok(Json(resp)),
        Err(e) => Err(api_err(StatusCode::BAD_REQUEST, e)),
    }
}

async fn branch_sandboxes(
    State(st): State<Arc<AppState>>,
    Json(req): Json<TreeBranchRequest>,
) -> impl IntoResponse {
    match st.sandbox.tree_branch(&req).await {
        Ok(resp) => Ok(Json(resp)),
        Err(e) => Err(api_err(StatusCode::BAD_REQUEST, e)),
    }
}

async fn exec_sandbox_batch(
    State(st): State<Arc<AppState>>,
    Json(req): Json<BatchExecRequest>,
) -> impl IntoResponse {
    match st.sandbox.exec_batch(&req.items).await {
        Ok(resp) => Ok(Json(resp)),
        Err(e) => Err(api_err(StatusCode::BAD_REQUEST, e)),
    }
}

async fn destroy_sandbox_batch(
    State(st): State<Arc<AppState>>,
    Json(req): Json<DestroyBatchRequest>,
) -> impl IntoResponse {
    match st.sandbox.destroy_batch(&req.sandbox_ids).await {
        Ok(destroyed) => Ok(Json(DestroyBatchResponse { destroyed })),
        Err(e) => Err(api_err(StatusCode::BAD_REQUEST, e)),
    }
}

async fn exec_sandbox(
    State(st): State<Arc<AppState>>,
    Path(id): Path<String>,
    Json(req): Json<ExecRequest>,
) -> impl IntoResponse {
    match st.sandbox.exec(&id, &req).await {
        Ok(res) => Ok(Json(res)),
        Err(e) => Err(api_err(StatusCode::BAD_REQUEST, e)),
    }
}

async fn write_sandbox_file(
    State(st): State<Arc<AppState>>,
    Path(id): Path<String>,
    Json(req): Json<SandboxFileWriteRequest>,
) -> impl IntoResponse {
    match st.sandbox.write_file(&id, &req.rel_path, &req.content).await {
        Ok(()) => Ok(Json(serde_json::json!({"ok": true}))),
        Err(e) => Err(api_err(StatusCode::BAD_REQUEST, e)),
    }
}

async fn read_sandbox_file(
    State(st): State<Arc<AppState>>,
    Path(id): Path<String>,
    Json(req): Json<SandboxFileReadRequest>,
) -> impl IntoResponse {
    match st.sandbox.read_file(&id, &req.rel_path).await {
        Ok(res) => Ok(Json(res)),
        Err(e) => Err(api_err(StatusCode::BAD_REQUEST, e)),
    }
}

async fn diff_sandbox(
    State(st): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> impl IntoResponse {
    match st.sandbox.diff(&id).await {
        Ok(entries) => Ok(Json(entries)),
        Err(e) => Err(api_err(StatusCode::BAD_REQUEST, e)),
    }
}

async fn destroy_sandbox(
    State(st): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> impl IntoResponse {
    match st.sandbox.destroy(&id).await {
        Ok(()) => Ok(Json(serde_json::json!({"destroyed": true}))),
        Err(e) => Err(api_err(StatusCode::BAD_REQUEST, e)),
    }
}

async fn record_sample(
    State(st): State<Arc<AppState>>,
    Json(sample): Json<StageSample>,
) -> impl IntoResponse {
    st.profiler.record(sample);
    Json(serde_json::json!({"ok": true}))
}

async fn record_samples(
    State(st): State<Arc<AppState>>,
    Json(samples): Json<Vec<StageSample>>,
) -> impl IntoResponse {
    let n = samples.len();
    st.profiler.record_batch(samples);
    Json(serde_json::json!({"recorded": n}))
}

async fn profiler_report(State(st): State<Arc<AppState>>) -> impl IntoResponse {
    Json(st.profiler.report())
}

async fn profiler_reset(State(st): State<Arc<AppState>>) -> impl IntoResponse {
    st.profiler.reset();
    Json(serde_json::json!({"reset": true}))
}

async fn register_worker(
    State(st): State<Arc<AppState>>,
    Json(req): Json<RegisterWorkerRequest>,
) -> impl IntoResponse {
    Json(st.router.register_worker(req))
}

async fn list_workers(State(st): State<Arc<AppState>>) -> impl IntoResponse {
    Json(st.router.list_workers())
}

async fn worker_heartbeat(
    State(st): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> impl IntoResponse {
    match st.router.heartbeat(&id) {
        Ok(w) => Ok(Json(w)),
        Err(e) => Err(api_err(StatusCode::NOT_FOUND, e)),
    }
}

async fn worker_drain(
    State(st): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> impl IntoResponse {
    match st.router.drain_worker(&id) {
        Ok(w) => Ok(Json(w)),
        Err(e) => Err(api_err(StatusCode::NOT_FOUND, e)),
    }
}

async fn worker_error(
    State(st): State<Arc<AppState>>,
    Path(id): Path<String>,
    payload: Option<Json<WorkerErrorPayload>>,
) -> impl IntoResponse {
    let cooldown = payload.and_then(|p| p.0.cooldown_ms);
    match st.router.report_worker_error(&id, cooldown) {
        Ok(w) => Ok(Json(w)),
        Err(e) => Err(api_err(StatusCode::NOT_FOUND, e)),
    }
}

async fn worker_evict(
    State(st): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> impl IntoResponse {
    let affected = st.router.evict_worker(&id);
    Json(serde_json::json!({"evicted": id, "failed_over_sessions": affected}))
}

async fn route_session(
    State(st): State<Arc<AppState>>,
    Json(req): Json<RouteSessionRequest>,
) -> impl IntoResponse {
    match st.router.route_session(&req) {
        Ok(dec) => Ok(Json(dec)),
        Err(e) => Err(api_err(StatusCode::SERVICE_UNAVAILABLE, e)),
    }
}

async fn complete_session(
    State(st): State<Arc<AppState>>,
    Json(req): Json<CompleteSessionPayload>,
) -> impl IntoResponse {
    st.router
        .complete_session(&req.session_id, req.latency_ms, req.group_id.as_deref());
    Json(serde_json::json!({"ok": true}))
}

async fn register_group(
    State(st): State<Arc<AppState>>,
    Json(req): Json<RegisterGroupPayload>,
) -> impl IntoResponse {
    st.router.register_group(req.group_id, req.policy);
    Json(serde_json::json!({"ok": true}))
}

async fn report_group_progress(
    State(st): State<Arc<AppState>>,
    Path(id): Path<String>,
    Json(req): Json<ReportProgressPayload>,
) -> impl IntoResponse {
    st.router.report_session_progress(
        &id,
        &req.session_id,
        req.completed_turns,
        req.sandbox_id,
        req.partial_reward,
    );
    Json(serde_json::json!({"ok": true}))
}

async fn evaluate_stragglers(
    State(st): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> impl IntoResponse {
    match st.router.evaluate_stragglers(&id) {
        Ok(res) => Ok(Json(res)),
        Err(e) => Err(api_err(StatusCode::NOT_FOUND, e)),
    }
}

async fn list_checkpoints(State(st): State<Arc<AppState>>) -> impl IntoResponse {
    Json(st.router.list_checkpoints())
}

async fn router_stats(State(st): State<Arc<AppState>>) -> impl IntoResponse {
    Json(st.router.stats())
}

async fn push_guardian_step(
    State(st): State<Arc<AppState>>,
    Json(step): Json<GuardianStepReport>,
) -> impl IntoResponse {
    let mut hist = st.guardian_history.write();
    hist.push(step);
    if hist.len() > 500 {
        let drain = hist.len() - 500;
        hist.drain(..drain);
    }
    Json(serde_json::json!({"ok": true}))
}

async fn get_guardian_history(State(st): State<Arc<AppState>>) -> impl IntoResponse {
    Json(st.guardian_history.read().clone())
}

async fn run_bench_sandbox(
    files: usize,
    forks: usize,
    tree_branches: usize,
    json_out: bool,
) -> Result<()> {
    let tmp = std::env::temp_dir().join(format!("kestrel-bench-{}", uuid::Uuid::new_v4().simple()));
    let repo_dir = tmp.join("repo");
    let hidden_dir = tmp.join("hidden_tests");
    let data_dir = tmp.join("kestrel_data");
    std::fs::create_dir_all(&repo_dir)?;
    std::fs::create_dir_all(&hidden_dir)?;

    // Build realistic multi-package repo (~12 KB per file => ~6 MB for 500 files)
    let payload = "# Kestrel synthetic benchmark module\n".repeat(320);
    for i in 0..files {
        let pkg = repo_dir.join(format!("pkg_{:02}", i / 25));
        std::fs::create_dir_all(&pkg)?;
        std::fs::write(
            pkg.join(format!("mod_{:04}.py", i)),
            format!("MODULE_ID = {}\n{}", i, payload),
        )?;
    }
    std::fs::write(
        hidden_dir.join("test_hidden.py"),
        "def test_pass():\n    assert 1 + 1 == 2\n",
    )?;

    // Baseline: fresh full directory copy x `forks` (simulating container/copy env reset)
    let baseline_dir = tmp.join("baseline_copies");
    std::fs::create_dir_all(&baseline_dir)?;
    let t_base = Instant::now();
    for i in 0..forks {
        let dst = baseline_dir.join(format!("copy_{}", i));
        kestrel_sandbox::snapshot::copy_tree(&repo_dir, &dst)?;
    }
    let baseline_total_ms = t_base.elapsed().as_secs_f64() * 1000.0;
    let baseline_per_fork_ms = baseline_total_ms / forks.max(1) as f64;

    // Kestrel: Prepare ONCE, then CoW fork `forks` GRPO rollouts + `tree_branches` mid-turn branches
    let engine = SandboxEngine::new(&data_dir, None).await?;
    let snap = engine.prepare_snapshot(&PrepareSnapshotRequest {
        name: "bench-repo".to_string(),
        source_dir: repo_dir.to_string_lossy().to_string(),
        hidden_tests_dir: Some(hidden_dir.to_string_lossy().to_string()),
    })?;

    let fork_resp = engine
        .fork_batch(&ForkBatchRequest {
            snapshot_id: snap.snapshot_id.clone(),
            count: forks,
            kv_prefix_id: Some("kv_bench_root".to_string()),
            policy: IsolationPolicy::default(),
        })
        .await?;

    // Mutate one sandbox and perform mid-trajectory tree branching
    let parent_id = fork_resp.sandboxes[0].sandbox_id.clone();
    engine
        .write_file(&parent_id, "pkg_00/mod_0000.py", "MODULE_ID = 9999\n")
        .await?;
    let branch_resp = engine
        .tree_branch(&TreeBranchRequest {
            parent_sandbox_id: parent_id,
            count: tree_branches,
            turn_index: 2,
            parent_kv_prefix_id: Some("kv_bench_root/turn2".to_string()),
            keep_parent_active: true,
        })
        .await?;

    let speedup = baseline_total_ms / fork_resp.total_fork_ms.max(0.001);

    // Cleanup sandboxes and temp dir
    for sb in &fork_resp.sandboxes {
        let _ = engine.destroy(&sb.sandbox_id).await;
    }
    for sb in &branch_resp.sandboxes {
        let _ = engine.destroy(&sb.sandbox_id).await;
    }
    let _ = std::fs::remove_dir_all(&tmp);

    if json_out {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "backend": engine.backend_kind(),
                "files": files,
                "repo_bytes": snap.total_bytes,
                "forks": forks,
                "tree_branches": tree_branches,
                "snapshot_prepare_once_ms": (snap.prepare_ms * 100.0).round() / 100.0,
                "baseline_copy_total_ms": (baseline_total_ms * 100.0).round() / 100.0,
                "baseline_copy_per_fork_ms": (baseline_per_fork_ms * 100.0).round() / 100.0,
                "kestrel_cow_total_ms": (fork_resp.total_fork_ms * 100.0).round() / 100.0,
                "kestrel_cow_per_fork_ms": (fork_resp.mean_fork_ms * 100.0).round() / 100.0,
                "kestrel_tree_branch_total_ms": (branch_resp.total_fork_ms * 100.0).round() / 100.0,
                "kestrel_tree_branch_per_fork_ms": (branch_resp.mean_fork_ms * 100.0).round() / 100.0,
                "speedup_vs_full_copy": (speedup * 10.0).round() / 10.0,
            }))?
        );
    } else {
        println!("Kestrel CoW Sandbox Benchmark ({:?})", engine.backend_kind());
        println!(
            "  Repo: {} files ({:.2} MiB) | GRPO Group: G={} | Mid-Turn Tree Branches: {}",
            files,
            snap.total_bytes as f64 / (1024.0 * 1024.0),
            forks,
            tree_branches
        );
        println!("  Snapshot Prepare (1x):      {:>8.2} ms", snap.prepare_ms);
        println!(
            "  Baseline Full Copy ({}x):   {:>8.2} ms  ({:.2} ms / fork)",
            forks, baseline_total_ms, baseline_per_fork_ms
        );
        println!(
            "  Kestrel CoW Fork   ({}x):   {:>8.2} ms  ({:.2} ms / fork)  => {:.1}x FASTER!",
            forks, fork_resp.total_fork_ms, fork_resp.mean_fork_ms, speedup
        );
        println!(
            "  Kestrel Tree Fork  ({}x):   {:>8.2} ms  ({:.2} ms / branch)",
            tree_branches, branch_resp.total_fork_ms, branch_resp.mean_fork_ms
        );
    }
    Ok(())
}

async fn run_status(url: &str) -> Result<()> {
    let endpoint = format!("{}/v1/telemetry", url.trim_end_matches('/'));
    let resp = reqwest::get(&endpoint)
        .await
        .with_context(|| format!("connect to Kestrel daemon at {}", endpoint))?;
    let data: DaemonTelemetry = resp.json().await?;
    println!("Kestrel v{} (uptime {}s)", data.version, data.uptime_secs);
    println!(
        "  Sandbox Backend: {:?} | Snapshots: {} | Active: {} | Forks: {} (mean {:.2} ms)",
        data.sandbox_backend,
        data.snapshots_count,
        data.active_sandboxes,
        data.total_forks,
        data.mean_fork_ms
    );
    println!(
        "  Router Workers: {}/{} healthy | KV Prefix Hit: {:.1}% | KV Saved: {} tok | Stragglers Cut: {}",
        data.router.healthy_workers,
        data.router.total_workers,
        data.router.prefix_hit_rate * 100.0,
        data.router.estimated_kv_tokens_saved,
        data.router.stragglers_cut
    );
    println!(
        "  Profiler GPU Efficiency: {:.1}% | Bottleneck: {:?} ({:.1}%)",
        data.profiler.gpu_utilization_efficiency_pct,
        data.profiler.recommendation.dominant_stage,
        data.profiler.recommendation.dominant_share_pct
    );
    Ok(())
}
