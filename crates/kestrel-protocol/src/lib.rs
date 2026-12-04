//! Shared wire protocol and telemetry schemas for Kestrel.
//!
//! All HTTP API payloads, internal namespace-worker IPC frames, profiler stage
//! metrics, router requests, and live Guardian snapshots are strongly typed here.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Supported Copy-on-Write / microVM sandbox isolation backends.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SandboxBackendKind {
    /// Native Linux kernel OverlayFS inside unprivileged user + mount namespaces.
    OverlayFsKernel,
    /// Native macOS Apple Silicon APFS zero-copy directory `clonefile(2)` CoW snapshots.
    ApfsClonefile,
    /// Filesystem reflink (`FICLONE`) CoW snapshots (Btrfs/XFS).
    ReflinkCow,
    /// Portable hardlink CoW fallback for restricted environments.
    HardlinkCow,
    /// Firecracker microVM snapshot/restore driver for cloud multi-tenant clusters.
    FirecrackerMicroVm,
}

/// Security and resource isolation policy enforced on every sandbox execution.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IsolationPolicy {
    /// Isolate network namespace (`CLONE_NEWNET`) so outbound traffic fails closed.
    #[serde(default = "default_true")]
    pub isolate_network: bool,
    /// Isolate PID namespace (`CLONE_NEWPID`) so sandbox code cannot see host processes.
    #[serde(default = "default_true")]
    pub isolate_pid: bool,
    /// Enforce seccomp-BPF syscall filter blocking privilege escalation & escape syscalls.
    #[serde(default = "default_true")]
    pub enable_seccomp: bool,
    /// Strip sensitive host environment secrets (`*_KEY`, `*_TOKEN`, `*_SECRET`, `AWS_*`, etc.).
    #[serde(default = "default_true")]
    pub sanitize_env: bool,
    /// Hard wall-clock timeout in milliseconds per command execution.
    #[serde(default = "default_timeout_ms")]
    pub timeout_ms: u64,
    /// Soft/hard CPU time limit in seconds (`RLIMIT_CPU`).
    #[serde(default = "default_cpu_limit_secs")]
    pub cpu_limit_secs: u64,
    /// Address-space / memory limit in MiB (`RLIMIT_AS`), 0 = unlimited.
    #[serde(default = "default_memory_limit_mb")]
    pub memory_limit_mb: u64,
    /// Max file size in MiB (`RLIMIT_FSIZE`).
    #[serde(default = "default_max_file_size_mb")]
    pub max_file_size_mb: u64,
    /// Max open file descriptors (`RLIMIT_NOFILE`).
    #[serde(default = "default_max_open_files")]
    pub max_open_files: u64,
}

fn default_true() -> bool {
    true
}
fn default_timeout_ms() -> u64 {
    30_000
}
fn default_cpu_limit_secs() -> u64 {
    30
}
fn default_memory_limit_mb() -> u64 {
    2048
}
fn default_max_file_size_mb() -> u64 {
    128
}
fn default_max_open_files() -> u64 {
    512
}

impl Default for IsolationPolicy {
    fn default() -> Self {
        Self {
            isolate_network: true,
            isolate_pid: true,
            enable_seccomp: true,
            sanitize_env: true,
            timeout_ms: default_timeout_ms(),
            cpu_limit_secs: default_cpu_limit_secs(),
            memory_limit_mb: default_memory_limit_mb(),
            max_file_size_mb: default_max_file_size_mb(),
            max_open_files: default_max_open_files(),
        }
    }
}

/// Request to prepare an immutable task environment snapshot ONCE.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PrepareSnapshotRequest {
    /// Human-readable task/environment name (e.g., `swe-django-11099`).
    pub name: String,
    /// Path to the task workspace directory on disk.
    pub source_dir: String,
    /// Optional path to a hidden evaluation test harness mounted strictly read-only.
    #[serde(default)]
    pub hidden_tests_dir: Option<String>,
}

/// Metadata describing an immutable prepared snapshot.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SnapshotInfo {
    pub snapshot_id: String,
    pub name: String,
    pub content_sha256: String,
    pub snapshot_path: String,
    pub hidden_tests_path: Option<String>,
    pub file_count: u64,
    pub total_bytes: u64,
    pub prepare_ms: f64,
    pub created_at_ms: u64,
}

/// Request to fork `count` CoW sandboxes for a GRPO rollout group.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ForkBatchRequest {
    pub snapshot_id: String,
    #[serde(default = "default_one")]
    pub count: usize,
    #[serde(default)]
    pub kv_prefix_id: Option<String>,
    #[serde(default)]
    pub policy: IsolationPolicy,
}

fn default_one() -> usize {
    1
}

/// Request to freeze a mid-trajectory sandbox and branch both FS state and KV prefix.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TreeBranchRequest {
    pub parent_sandbox_id: String,
    #[serde(default = "default_branch_count")]
    pub count: usize,
    pub turn_index: u32,
    #[serde(default)]
    pub parent_kv_prefix_id: Option<String>,
    /// Keep parent sandbox active on top of the frozen checkpoint layer.
    #[serde(default = "default_true")]
    pub keep_parent_active: bool,
}

fn default_branch_count() -> usize {
    4
}

/// Active sandbox instance metadata.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SandboxInfo {
    pub sandbox_id: String,
    pub snapshot_id: String,
    pub parent_sandbox_id: Option<String>,
    pub kv_prefix_id: String,
    pub turn_index: u32,
    pub layer_depth: usize,
    pub backend: SandboxBackendKind,
    pub fork_ms: f64,
    pub has_hidden_tests: bool,
    pub created_at_ms: u64,
}

/// Batch fork or tree-branch response with precise microsecond-accurate latency telemetry.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ForkBatchResponse {
    pub sandboxes: Vec<SandboxInfo>,
    pub total_fork_ms: f64,
    pub mean_fork_ms: f64,
    pub backend: SandboxBackendKind,
    pub checkpoint_layer_id: Option<String>,
}

/// Request to execute a command inside an isolated sandbox.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExecRequest {
    pub command: String,
    #[serde(default)]
    pub args: Vec<String>,
    /// Run via `sh -c <command>` when `args` is empty and `shell` is true.
    #[serde(default = "default_true")]
    pub shell: bool,
    #[serde(default)]
    pub cwd_rel: Option<String>,
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    #[serde(default)]
    pub timeout_ms: Option<u64>,
    /// If true, exposes the kernel-enforced read-only hidden test harness at `.kestrel_tests`.
    #[serde(default)]
    pub mount_hidden_tests: bool,
}

/// Result of executing a command inside a sandbox.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExecResult {
    pub sandbox_id: String,
    pub exit_code: i32,
    pub stdout: String,
    pub stderr: String,
    pub duration_ms: f64,
    pub timed_out: bool,
    pub seccomp_active: bool,
    pub network_isolated: bool,
    pub hidden_tests_readonly: bool,
}

/// One execution item inside a parallel `exec_batch` request.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchExecItem {
    pub sandbox_id: String,
    #[serde(flatten)]
    pub request: ExecRequest,
}

/// Execute multiple sandbox commands concurrently in a single daemon roundtrip.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchExecRequest {
    pub items: Vec<BatchExecItem>,
}

/// Parallel batch execution response preserving input item order.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchExecResponse {
    pub results: Vec<ExecResult>,
    pub wall_ms: f64,
    pub sequential_equiv_ms: f64,
}

/// Destroy multiple sandboxes in a single daemon roundtrip.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DestroyBatchRequest {
    pub sandbox_ids: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DestroyBatchResponse {
    pub destroyed: usize,
}

/// Request to write or read a single file inside an active sandbox workspace.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SandboxFileWriteRequest {
    pub rel_path: String,
    pub content: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SandboxFileReadRequest {
    pub rel_path: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SandboxFileReadResponse {
    pub rel_path: String,
    pub content: String,
    pub bytes: usize,
}

/// File change type discovered in a sandbox CoW upper layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiffKind {
    CreatedOrModified,
    Deleted,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiffEntry {
    pub path: String,
    pub kind: DiffKind,
    pub size_bytes: u64,
}

// ============================================================================
// 5-Stage Bottleneck Profiler & Auto-Tuner Protocol
// ============================================================================

/// The 5 stages of an end-to-end Agentic RL post-training step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StageKind {
    Trainer,
    WeightSync,
    PrefillDecode,
    CpuRouter,
    SandboxEnv,
}

impl StageKind {
    pub const ALL: [StageKind; 5] = [
        StageKind::Trainer,
        StageKind::WeightSync,
        StageKind::PrefillDecode,
        StageKind::CpuRouter,
        StageKind::SandboxEnv,
    ];

    pub fn display_name(&self) -> &'static str {
        match self {
            StageKind::Trainer => "Trainer (Backward/Opt)",
            StageKind::WeightSync => "Weight Sync",
            StageKind::PrefillDecode => "Prefill / Decode",
            StageKind::CpuRouter => "CPU Session Router",
            StageKind::SandboxEnv => "Sandbox Env Exec",
        }
    }
}

/// A single timing observation recorded for a pipeline stage.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StageSample {
    pub stage: StageKind,
    pub duration_ms: f64,
    #[serde(default)]
    pub step: Option<u64>,
    #[serde(default)]
    pub tokens: Option<u64>,
    #[serde(default)]
    pub metadata: BTreeMap<String, String>,
}

/// Aggregated latency distribution for one stage over the rolling window.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StageSummary {
    pub stage: StageKind,
    pub display_name: String,
    pub sample_count: usize,
    pub total_ms: f64,
    pub mean_ms: f64,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub p99_ms: f64,
    pub max_ms: f64,
    pub share_pct: f64,
}

/// Closed-loop tuning directive calculated by Kestrel's live auto-tuner.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AutoTuneRecommendation {
    pub dominant_stage: StageKind,
    pub dominant_share_pct: f64,
    pub severity: String,
    pub summary: String,
    pub actions: Vec<String>,
    pub recommended_sandbox_concurrency: usize,
    pub recommended_async_staleness: u32,
    pub recommended_straggler_cutoff_ms: u64,
    pub enable_tree_forking: bool,
    pub target_trainer_worker_ratio: f64,
}

/// Full 5-stage bottleneck profiling snapshot.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BottleneckReport {
    pub stages: Vec<StageSummary>,
    pub total_profiled_ms: f64,
    pub gpu_utilization_efficiency_pct: f64,
    pub recommendation: AutoTuneRecommendation,
}

// ============================================================================
// Zero-GIL Async Session Router & Elastic Worker Pool Protocol
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkerStatus {
    Healthy,
    Draining,
    Evicted,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegisterWorkerRequest {
    pub worker_id: String,
    /// OpenAI / SGLang / vLLM base URL (e.g., `http://10.0.1.5:8000`).
    pub endpoint: String,
    #[serde(default = "default_engine_type")]
    pub engine: String,
    #[serde(default = "default_max_concurrent")]
    pub max_concurrent: usize,
    #[serde(default)]
    pub spot_instance: bool,
    #[serde(default)]
    pub tags: Vec<String>,
}

fn default_engine_type() -> String {
    "vllm".to_string()
}

fn default_max_concurrent() -> usize {
    64
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkerNode {
    pub worker_id: String,
    pub endpoint: String,
    pub engine: String,
    pub status: WorkerStatus,
    pub max_concurrent: usize,
    pub active_requests: usize,
    pub spot_instance: bool,
    pub last_heartbeat_ms: u64,
    pub total_routed: u64,
    pub prefix_hits: u64,
    pub failovers: u64,
    pub avg_latency_ms: f64,
    #[serde(default)]
    pub consecutive_errors: u32,
    #[serde(default)]
    pub circuit_open_until_ms: Option<u64>,
}

/// Routing request with prefix-tree KV affinity key.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RouteSessionRequest {
    pub session_id: String,
    /// Prefix segments (e.g., `[system_hash, task_id, turn_1_hash]`) for Radix KV affinity.
    pub prefix_key: Vec<String>,
    #[serde(default)]
    pub estimated_prefix_tokens: u64,
    #[serde(default)]
    pub group_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RouteSessionDecision {
    pub session_id: String,
    pub worker_id: String,
    pub endpoint: String,
    pub prefix_cache_hit: bool,
    pub matched_prefix_depth: usize,
    pub estimated_kv_tokens_saved: u64,
    pub router_overhead_us: u64,
}

/// Straggler-killer policy for a GRPO rollout group.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StragglerPolicy {
    pub group_size: usize,
    /// Fraction of rollouts that must finish before straggler cutoff engages (e.g., 0.75).
    #[serde(default = "default_quorum_ratio")]
    pub quorum_ratio: f64,
    /// Multiplier over median finished latency before cutting tail rollouts (e.g., 2.2x).
    #[serde(default = "default_straggler_mult")]
    pub median_multiplier: f64,
    /// Minimum grace window in ms before any rollout can be cut.
    #[serde(default = "default_min_grace_ms")]
    pub min_grace_ms: u64,
    /// Hard maximum wait per group in ms.
    #[serde(default = "default_hard_cap_ms")]
    pub hard_cap_ms: u64,
}

fn default_quorum_ratio() -> f64 {
    0.75
}
fn default_straggler_mult() -> f64 {
    2.2
}
fn default_min_grace_ms() -> u64 {
    500
}
fn default_hard_cap_ms() -> u64 {
    60_000
}

impl Default for StragglerPolicy {
    fn default() -> Self {
        Self {
            group_size: 16,
            quorum_ratio: default_quorum_ratio(),
            median_multiplier: default_straggler_mult(),
            min_grace_ms: default_min_grace_ms(),
            hard_cap_ms: default_hard_cap_ms(),
        }
    }
}

/// Preserved partial trajectory checkpoint when a straggler rollout is cut early.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PartialCheckpoint {
    pub session_id: String,
    pub group_id: String,
    pub sandbox_id: Option<String>,
    pub completed_turns: u32,
    pub partial_reward: Option<f64>,
    pub elapsed_ms: f64,
    pub reason: String,
    pub created_at_ms: u64,
}

/// Live router telemetry summary.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RouterStats {
    pub total_workers: usize,
    pub healthy_workers: usize,
    #[serde(default)]
    pub draining_workers: usize,
    pub evicted_workers: usize,
    pub total_routed: u64,
    pub total_prefix_hits: u64,
    pub prefix_hit_rate: f64,
    pub estimated_kv_tokens_saved: u64,
    pub spot_failovers: u64,
    #[serde(default)]
    pub circuit_breakers_tripped: u64,
    pub stragglers_cut: u64,
    pub partial_checkpoints_saved: usize,
    pub radix_nodes: usize,
    pub mean_router_overhead_us: f64,
}

// ============================================================================
// Guardian Telemetry Push Schema (for Live Web Dashboard & Daemon State)
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GuardianStepReport {
    pub step: u64,
    pub status: String,
    pub kl_train_rollout: f64,
    pub entropy: f64,
    pub reward_mean: f64,
    pub reward_std: f64,
    pub canary_score: Option<f64>,
    pub action_taken: Option<String>,
    pub timestamp_ms: u64,
}

/// Overall daemon telemetry bundle returned by `/v1/telemetry` for the live dashboard.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DaemonTelemetry {
    pub version: String,
    pub uptime_secs: u64,
    pub sandbox_backend: SandboxBackendKind,
    pub snapshots_count: usize,
    pub active_sandboxes: usize,
    pub total_forks: u64,
    pub total_tree_branches: u64,
    pub mean_fork_ms: f64,
    pub profiler: BottleneckReport,
    pub router: RouterStats,
    pub workers: Vec<WorkerNode>,
    pub guardian_history: Vec<GuardianStepReport>,
}
