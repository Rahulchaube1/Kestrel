//! Kestrel CoW Snapshot-Fork Sandbox Engine.
//!
//! Automatically selects the fastest kernel isolation backend available:
//! 1. `OverlayFsKernel` — Unprivileged Linux user+mount namespaces + tmpfs-backed
//!    kernel OverlayFS (<1ms per CoW fork, stacked mid-trajectory tree forking,
//!    kernel read-only bind-mounted hidden tests, net/pid/uts/ipc namespaces, seccomp-BPF).
//! 2. `ReflinkCow` / `HardlinkCow` — Portable fallback when userns is disabled.
//! 3. `FirecrackerMicroVm` — Hardware-virtualized KVM microVM driver for cloud clusters.

pub mod fallback;
pub mod firecracker;
pub mod ns_worker;
pub mod seccomp;
pub mod snapshot;

use anyhow::{Context, Result};
use fallback::FallbackBackend;
use kestrel_protocol::{
    DiffEntry, ExecRequest, ExecResult, ForkBatchRequest, ForkBatchResponse,
    PrepareSnapshotRequest, SandboxBackendKind, SandboxFileReadResponse, SandboxInfo, SnapshotInfo,
    TreeBranchRequest,
};
use ns_worker::{
    BranchReplyPayload, ForkItem, ForkReplyItem, WorkerCommand, WorkerEnvelope, WorkerReply,
};
use parking_lot::RwLock;
use snapshot::{now_ms, SnapshotStore};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, Command};
use tokio::sync::{oneshot, Mutex};
use tracing::{info, warn};

/// Async multiplexed RPC client to the persistent single-threaded `kestrel __ns-worker`.
struct NsWorkerClient {
    stdin: Mutex<ChildStdin>,
    pending: Arc<parking_lot::Mutex<HashMap<u64, oneshot::Sender<WorkerReply>>>>,
    next_id: AtomicU64,
    _child: Mutex<Child>,
}

impl NsWorkerClient {
    async fn spawn(worker_bin: &Path, runtime_dir: &Path) -> Result<Self> {
        let mut child = Command::new(worker_bin)
            .arg("__ns-worker")
            .arg(runtime_dir)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .kill_on_drop(true)
            .spawn()
            .with_context(|| format!("spawn ns-worker using {}", worker_bin.display()))?;

        let stdin = child.stdin.take().context("take ns-worker stdin")?;
        let stdout = child.stdout.take().context("take ns-worker stdout")?;
        let mut reader = BufReader::new(stdout);

        // Wait for the single handshake line confirming userns + mountns + tmpfs readiness.
        let mut handshake = String::new();
        let n = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            reader.read_line(&mut handshake),
        )
        .await
        .context("timed out waiting for ns-worker handshake")??;
        if n == 0 {
            anyhow::bail!("ns-worker exited immediately before handshake");
        }
        let reply: WorkerReply =
            serde_json::from_str(handshake.trim()).context("parse ns-worker handshake")?;
        if !reply.ok {
            anyhow::bail!(
                "ns-worker initialization failed: {}",
                reply.error.unwrap_or_else(|| "unknown error".into())
            );
        }

        let pending: Arc<parking_lot::Mutex<HashMap<u64, oneshot::Sender<WorkerReply>>>> =
            Arc::new(parking_lot::Mutex::new(HashMap::new()));
        let pending_reader = Arc::clone(&pending);

        // Dedicated reader task dispatching multiplexed replies by request ID.
        tokio::spawn(async move {
            let mut line = String::new();
            loop {
                line.clear();
                match reader.read_line(&mut line).await {
                    Ok(0) | Err(_) => break,
                    Ok(_) => {
                        if let Ok(rep) = serde_json::from_str::<WorkerReply>(line.trim()) {
                            let tx = pending_reader.lock().remove(&rep.id);
                            if let Some(tx) = tx {
                                let _ = tx.send(rep);
                            }
                        }
                    }
                }
            }
            // Fail any remaining waiters if worker exits unexpectedly
            let mut map = pending_reader.lock();
            for (_, tx) in map.drain() {
                let _ = tx.send(WorkerReply {
                    id: 0,
                    ok: false,
                    error: Some("ns-worker exited unexpectedly".to_string()),
                    payload: serde_json::Value::Null,
                });
            }
        });

        Ok(Self {
            stdin: Mutex::new(stdin),
            pending,
            next_id: AtomicU64::new(1),
            _child: Mutex::new(child),
        })
    }

    async fn call(&self, cmd: WorkerCommand) -> Result<serde_json::Value> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = oneshot::channel();
        self.pending.lock().insert(id, tx);

        let mut line = serde_json::to_string(&WorkerEnvelope { id, cmd })?;
        line.push('\n');
        {
            let mut stdin = self.stdin.lock().await;
            stdin.write_all(line.as_bytes()).await?;
            stdin.flush().await?;
        }

        let reply = rx.await.context("ns-worker channel closed")?;
        if !reply.ok {
            anyhow::bail!(
                "{}",
                reply.error.unwrap_or_else(|| "ns-worker command failed".into())
            );
        }
        Ok(reply.payload)
    }
}

enum EngineBackend {
    OverlayWorker(Box<NsWorkerClient>),
    Fallback(FallbackBackend),
}

/// Unified high-speed CoW Sandbox Engine.
pub struct SandboxEngine {
    snapshots: SnapshotStore,
    backend: EngineBackend,
    sandboxes: RwLock<HashMap<String, SandboxInfo>>,
    total_forks: AtomicU64,
    total_tree_branches: AtomicU64,
    cumulative_fork_us: AtomicU64,
}

impl SandboxEngine {
    /// Initialize Kestrel's sandbox engine, preferring native Linux kernel OverlayFS namespaces.
    pub async fn new(data_dir: impl AsRef<Path>, worker_binary: Option<PathBuf>) -> Result<Self> {
        let data_dir = data_dir.as_ref();
        std::fs::create_dir_all(data_dir)?;
        let snapshots = SnapshotStore::new(data_dir)?;
        let runtime_dir = data_dir.join(format!("runtime_{}", std::process::id()));

        let backend = Self::init_backend(&runtime_dir, data_dir, worker_binary).await?;
        Ok(Self {
            snapshots,
            backend,
            sandboxes: RwLock::new(HashMap::new()),
            total_forks: AtomicU64::new(0),
            total_tree_branches: AtomicU64::new(0),
            cumulative_fork_us: AtomicU64::new(0),
        })
    }

    async fn init_backend(
        runtime_dir: &Path,
        data_dir: &Path,
        worker_binary: Option<PathBuf>,
    ) -> Result<EngineBackend> {
        #[cfg(target_os = "linux")]
        {
            let force_fallback = std::env::var("KESTREL_FORCE_FALLBACK")
                .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                .unwrap_or(false);
            if !force_fallback {
                let candidate = worker_binary.or_else(|| {
                    std::env::current_exe().ok().filter(|p| {
                        p.file_name()
                            .and_then(|n| n.to_str())
                            .map(|n| n == "kestrel")
                            .unwrap_or(false)
                    })
                });
                if let Some(bin) = candidate {
                    match NsWorkerClient::spawn(&bin, runtime_dir).await {
                        Ok(client) => {
                            info!(
                                "kestrel-sandbox: native Linux kernel OverlayFS + namespace + seccomp-BPF backend active"
                            );
                            return Ok(EngineBackend::OverlayWorker(Box::new(client)));
                        }
                        Err(e) => {
                            warn!(
                                "kestrel-sandbox: OverlayFS ns-worker unavailable ({}); falling back to Reflink/Hardlink CoW",
                                e
                            );
                        }
                    }
                }
            }
        }
        #[cfg(not(target_os = "linux"))]
        let _ = (runtime_dir, worker_binary);
        let fb = FallbackBackend::new(data_dir)?;
        Ok(EngineBackend::Fallback(fb))
    }

    pub fn backend_kind(&self) -> SandboxBackendKind {
        match &self.backend {
            EngineBackend::OverlayWorker(_) => SandboxBackendKind::OverlayFsKernel,
            EngineBackend::Fallback(fb) => fb.backend_kind(),
        }
    }

    pub fn prepare_snapshot(&self, req: &PrepareSnapshotRequest) -> Result<SnapshotInfo> {
        self.snapshots.prepare(req)
    }

    pub fn list_snapshots(&self) -> Vec<SnapshotInfo> {
        self.snapshots.list()
    }

    pub fn snapshots_count(&self) -> usize {
        self.snapshots.count()
    }

    pub fn active_sandboxes_count(&self) -> usize {
        self.sandboxes.read().len()
    }

    pub fn list_sandboxes(&self) -> Vec<SandboxInfo> {
        self.sandboxes.read().values().cloned().collect()
    }

    pub fn metrics(&self) -> (u64, u64, f64) {
        let forks = self.total_forks.load(Ordering::Relaxed);
        let branches = self.total_tree_branches.load(Ordering::Relaxed);
        let us = self.cumulative_fork_us.load(Ordering::Relaxed);
        let mean_ms = if forks > 0 {
            (us as f64 / forks as f64) / 1000.0
        } else {
            0.0
        };
        (forks, branches, mean_ms)
    }

    /// Fork `count` isolated CoW sandboxes from an immutable snapshot (for GRPO rollouts).
    pub async fn fork_batch(&self, req: &ForkBatchRequest) -> Result<ForkBatchResponse> {
        let snap = self
            .snapshots
            .get(&req.snapshot_id)
            .ok_or_else(|| anyhow::anyhow!("snapshot not found: {}", req.snapshot_id))?;
        let count = req.count.clamp(1, 256);
        let root_kv = req
            .kv_prefix_id
            .clone()
            .unwrap_or_else(|| format!("kv_root_{}", &snap.content_sha256[..12]));

        let t0 = Instant::now();
        let mut created = Vec::with_capacity(count);

        match &self.backend {
            EngineBackend::OverlayWorker(worker) => {
                let mut items = Vec::with_capacity(count);
                for _ in 0..count {
                    let sbid = format!("sb_{}", &uuid::Uuid::new_v4().simple().to_string()[..12]);
                    items.push(ForkItem {
                        sandbox_id: sbid,
                        lowerdirs: vec![snap.snapshot_path.clone()],
                        hidden_tests_path: snap.hidden_tests_path.clone(),
                        policy: req.policy.clone(),
                    });
                }
                let val = worker.call(WorkerCommand::ForkBatch { items }).await?;
                let replies: Vec<ForkReplyItem> = serde_json::from_value(val)?;
                for rep in replies {
                    let info = SandboxInfo {
                        sandbox_id: rep.sandbox_id.clone(),
                        snapshot_id: snap.snapshot_id.clone(),
                        parent_sandbox_id: None,
                        kv_prefix_id: root_kv.clone(),
                        turn_index: 0,
                        layer_depth: rep.layer_depth,
                        backend: SandboxBackendKind::OverlayFsKernel,
                        fork_ms: rep.fork_ms,
                        has_hidden_tests: snap.hidden_tests_path.is_some(),
                        created_at_ms: now_ms(),
                    };
                    self.cumulative_fork_us
                        .fetch_add((rep.fork_ms * 1000.0) as u64, Ordering::Relaxed);
                    self.total_forks.fetch_add(1, Ordering::Relaxed);
                    self.sandboxes
                        .write()
                        .insert(info.sandbox_id.clone(), info.clone());
                    created.push(info);
                }
            }
            EngineBackend::Fallback(fb) => {
                for _ in 0..count {
                    let sbid = format!("sb_{}", &uuid::Uuid::new_v4().simple().to_string()[..12]);
                    let fork_ms = fb.fork(
                        sbid.clone(),
                        Path::new(&snap.snapshot_path),
                        snap.hidden_tests_path.as_ref().map(PathBuf::from),
                        req.policy.clone(),
                        1,
                    )?;
                    let info = SandboxInfo {
                        sandbox_id: sbid.clone(),
                        snapshot_id: snap.snapshot_id.clone(),
                        parent_sandbox_id: None,
                        kv_prefix_id: root_kv.clone(),
                        turn_index: 0,
                        layer_depth: 1,
                        backend: fb.backend_kind(),
                        fork_ms,
                        has_hidden_tests: snap.hidden_tests_path.is_some(),
                        created_at_ms: now_ms(),
                    };
                    self.cumulative_fork_us
                        .fetch_add((fork_ms * 1000.0) as u64, Ordering::Relaxed);
                    self.total_forks.fetch_add(1, Ordering::Relaxed);
                    self.sandboxes.write().insert(sbid, info.clone());
                    created.push(info);
                }
            }
        }

        let total_fork_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let mean_fork_ms = total_fork_ms / created.len().max(1) as f64;
        Ok(ForkBatchResponse {
            sandboxes: created,
            total_fork_ms,
            mean_fork_ms,
            backend: self.backend_kind(),
            checkpoint_layer_id: None,
        })
    }

    /// Mid-trajectory Tree Fork: freezes parent FS state and simultaneously forks
    /// `count` child sandboxes AND child KV-prefix node IDs in O(1) without copying files.
    pub async fn tree_branch(&self, req: &TreeBranchRequest) -> Result<ForkBatchResponse> {
        let parent = self
            .sandboxes
            .read()
            .get(&req.parent_sandbox_id)
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("parent sandbox not found: {}", req.parent_sandbox_id))?;

        let count = req.count.clamp(1, 64);
        let child_ids: Vec<String> = (0..count)
            .map(|_| format!("sb_{}", &uuid::Uuid::new_v4().simple().to_string()[..12]))
            .collect();
        let parent_kv = req
            .parent_kv_prefix_id
            .clone()
            .unwrap_or_else(|| parent.kv_prefix_id.clone());

        let t0 = Instant::now();
        let (ckpt_id, child_items) = match &self.backend {
            EngineBackend::OverlayWorker(worker) => {
                let val = worker
                    .call(WorkerCommand::FreezeAndBranch {
                        parent_sandbox_id: req.parent_sandbox_id.clone(),
                        child_ids: child_ids.clone(),
                        keep_parent_active: req.keep_parent_active,
                    })
                    .await?;
                let payload: BranchReplyPayload = serde_json::from_value(val)?;
                let mapped = payload
                    .children
                    .into_iter()
                    .map(|c| (c.sandbox_id, c.layer_depth, c.fork_ms))
                    .collect::<Vec<_>>();
                (payload.checkpoint_layer_id, mapped)
            }
            EngineBackend::Fallback(fb) => {
                fb.branch(&req.parent_sandbox_id, child_ids.clone())?
            }
        };

        if !req.keep_parent_active {
            self.sandboxes.write().remove(&req.parent_sandbox_id);
        }

        let mut created = Vec::with_capacity(child_items.len());
        for (idx, (cid, depth, fork_ms)) in child_items.into_iter().enumerate() {
            let child_kv = format!("{}/t{}_b{}", parent_kv, req.turn_index, idx);
            let info = SandboxInfo {
                sandbox_id: cid.clone(),
                snapshot_id: parent.snapshot_id.clone(),
                parent_sandbox_id: Some(parent.sandbox_id.clone()),
                kv_prefix_id: child_kv,
                turn_index: req.turn_index,
                layer_depth: depth,
                backend: self.backend_kind(),
                fork_ms,
                has_hidden_tests: parent.has_hidden_tests,
                created_at_ms: now_ms(),
            };
            self.cumulative_fork_us
                .fetch_add((fork_ms * 1000.0) as u64, Ordering::Relaxed);
            self.total_forks.fetch_add(1, Ordering::Relaxed);
            self.total_tree_branches.fetch_add(1, Ordering::Relaxed);
            self.sandboxes.write().insert(cid, info.clone());
            created.push(info);
        }

        let total_fork_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let mean_fork_ms = total_fork_ms / created.len().max(1) as f64;
        Ok(ForkBatchResponse {
            sandboxes: created,
            total_fork_ms,
            mean_fork_ms,
            backend: self.backend_kind(),
            checkpoint_layer_id: Some(ckpt_id),
        })
    }

    pub async fn exec(&self, sandbox_id: &str, req: &ExecRequest) -> Result<ExecResult> {
        match &self.backend {
            EngineBackend::OverlayWorker(worker) => {
                let val = worker
                    .call(WorkerCommand::Exec {
                        sandbox_id: sandbox_id.to_string(),
                        request: req.clone(),
                    })
                    .await?;
                Ok(serde_json::from_value(val)?)
            }
            EngineBackend::Fallback(fb) => fb.exec(sandbox_id, req).await,
        }
    }

    pub async fn read_file(
        &self,
        sandbox_id: &str,
        rel_path: &str,
    ) -> Result<SandboxFileReadResponse> {
        match &self.backend {
            EngineBackend::OverlayWorker(worker) => {
                let val = worker
                    .call(WorkerCommand::ReadFile {
                        sandbox_id: sandbox_id.to_string(),
                        rel_path: rel_path.to_string(),
                    })
                    .await?;
                Ok(serde_json::from_value(val)?)
            }
            EngineBackend::Fallback(fb) => {
                let content = fb.read_file(sandbox_id, rel_path)?;
                Ok(SandboxFileReadResponse {
                    rel_path: rel_path.to_string(),
                    bytes: content.len(),
                    content,
                })
            }
        }
    }

    pub async fn write_file(
        &self,
        sandbox_id: &str,
        rel_path: &str,
        content: &str,
    ) -> Result<()> {
        match &self.backend {
            EngineBackend::OverlayWorker(worker) => {
                worker
                    .call(WorkerCommand::WriteFile {
                        sandbox_id: sandbox_id.to_string(),
                        rel_path: rel_path.to_string(),
                        content: content.to_string(),
                    })
                    .await?;
                Ok(())
            }
            EngineBackend::Fallback(fb) => fb.write_file(sandbox_id, rel_path, content),
        }
    }

    pub async fn diff(&self, sandbox_id: &str) -> Result<Vec<DiffEntry>> {
        match &self.backend {
            EngineBackend::OverlayWorker(worker) => {
                let val = worker
                    .call(WorkerCommand::Diff {
                        sandbox_id: sandbox_id.to_string(),
                    })
                    .await?;
                Ok(serde_json::from_value(val)?)
            }
            EngineBackend::Fallback(fb) => fb.diff(sandbox_id),
        }
    }

    pub async fn exec_batch(
        &self,
        items: &[kestrel_protocol::BatchExecItem],
    ) -> Result<kestrel_protocol::BatchExecResponse> {
        let t0 = Instant::now();
        let n = items.len();
        if n == 0 {
            return Ok(kestrel_protocol::BatchExecResponse {
                results: Vec::new(),
                wall_ms: 0.0,
                sequential_equiv_ms: 0.0,
            });
        }

        // Fan out all commands concurrently over the persistent multiplexed ns-worker (or async fallback)
        // while preserving deterministic input ordering.
        let mut futs = Vec::with_capacity(n);
        for item in items {
            futs.push(self.exec(&item.sandbox_id, &item.request));
        }

        // Poll all futures concurrently without adding external crate dependencies.
        let results = join_all_results(futs).await?;
        let sequential_equiv_ms: f64 = results.iter().map(|r| r.duration_ms).sum();
        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(kestrel_protocol::BatchExecResponse {
            results,
            wall_ms,
            sequential_equiv_ms,
        })
    }

    pub async fn destroy(&self, sandbox_id: &str) -> Result<()> {
        self.sandboxes.write().remove(sandbox_id);
        match &self.backend {
            EngineBackend::OverlayWorker(worker) => {
                let _ = worker
                    .call(WorkerCommand::Destroy {
                        sandbox_id: sandbox_id.to_string(),
                    })
                    .await;
            }
            EngineBackend::Fallback(fb) => fb.destroy(sandbox_id),
        }
        Ok(())
    }

    pub async fn destroy_batch(&self, sandbox_ids: &[String]) -> Result<usize> {
        let mut destroyed = 0usize;
        for sid in sandbox_ids {
            if self.destroy(sid).await.is_ok() {
                destroyed += 1;
            }
        }
        Ok(destroyed)
    }
}

/// Zero-dependency order-preserving concurrent future join helper using std::future::poll_fn.
async fn join_all_results<F, T>(futs: Vec<F>) -> Result<Vec<T>>
where
    F: std::future::Future<Output = Result<T>>,
{
    let mut pinned: Vec<std::pin::Pin<Box<F>>> = futs.into_iter().map(Box::pin).collect();
    let mut slots: Vec<Option<T>> = (0..pinned.len()).map(|_| None).collect();
    let mut remaining = pinned.len();

    std::future::poll_fn(|cx| {
        for i in 0..pinned.len() {
            if slots[i].is_some() {
                continue;
            }
            match pinned[i].as_mut().poll(cx) {
                std::task::Poll::Ready(Ok(val)) => {
                    slots[i] = Some(val);
                    remaining -= 1;
                }
                std::task::Poll::Ready(Err(e)) => {
                    return std::task::Poll::Ready(Err(e));
                }
                std::task::Poll::Pending => {}
            }
        }
        if remaining == 0 {
            let out: Vec<T> = slots.drain(..).map(|opt| opt.unwrap()).collect();
            std::task::Poll::Ready(Ok(out))
        } else {
            std::task::Poll::Pending
        }
    })
    .await
}
