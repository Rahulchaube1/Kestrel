# Changelog

All notable changes to **Kestrel** are documented here.

## [0.2.0] - 2026-12-03

### Added
- **Zero-TCP Unix Domain Socket (UDS) Transport & Parallel Batch Execution**:
  - Added `--unix-socket <PATH>` to `kestrel daemon` (lean HTTP/1.1 keep-alive over `tokio::net::UnixListener` with `0600` permissions and graceful `SIGTERM`/`SIGINT` socket cleanup) and `use_unix_socket=True` on `KestrelClient`, `AsyncKestrelClient`, `SandboxEngine`, and `AsyncSandboxEngine`.
  - Added single-roundtrip parallel `POST /v1/sandboxes/exec_batch` and `POST /v1/sandboxes/destroy_batch` endpoints, upgrading `SandboxGroup.exec_batch()`, `SandboxGroup.evaluate_hidden_batch()`, and `make_kestrel_reward_fn` (TRL) — achieving **1.92× faster** `G=16` CPU-bound `unittest` grading on a 2-vCPU host (saturating 96% of cores, scaling linearly on multi-core nodes) and **10×+** concurrency speedup on I/O-bound tool commands.
- **macOS Apple Silicon APFS `clonefile(2)` Backend** *(Closes #4)*:
  - Added single-syscall zero-copy directory & file cloning via native macOS `clonefile(2)` (`SandboxBackendKind::ApfsClonefile`) for local Apple Silicon RL development.
- **Frontier Training–Inference Mismatch (TIM) Stabilizers (`kestrel.guardian.tim_stabilizer`)**:
  - Added `TIMStabilizer`, `compute_tis_weights` (Token-TIS & GSPO/Seq-TIS), `compute_icepop_mask` (IcePop / Masked IS), `compute_dapo_advantages` (GRPO / Dr.GRPO / DAPO dynamic dead-group filtering), and `compute_score_centered_advantages`.
- **Drop-In `verl` / `OpenRLHF` / `SkyRL` Integration (`kestrel.integrations.verl`)** *(Closes #1)*:
  - Added `KestrelVerlRewardManager` (DataProto-compatible parallel CoW grading + DAPO + LiveGuardian) and `KestrelOpenRLHFEnv` (multi-turn stateful CoW pool with mid-turn tree branching).
- **Prometheus `/metrics` Endpoint & CLI** *(Closes #3)*:
  - Added native `GET /metrics` (Prometheus 0.0.4 text format) on `kestrel daemon` and `kestrel-rl metrics` CLI command covering sandbox, router, 5-stage profiler, and Guardian telemetry.
- **Router Anti-Cascade Circuit Breaker & Graceful Worker Draining**:
  - Added `POST /v1/router/workers/:id/drain` (`Draining` status), `POST /v1/router/workers/:id/error` (3-error cooldown circuit breaker with automatic half-open recovery & global-blackout fallback), and bounded partial-checkpoint ring buffer (`2,000` max).
- **Hugging Face `--hf-model` Pre-Flight Flag** *(Closes #2)*:
  - Wired `kestrel-rl preflight --hf-model MODEL_OR_PATH` with lazy `AutoTokenizer` loading and strict JSON-safe error output under `--json`.
- **VS Code & Open VSX Extension `v0.2.0` (`editors/vscode/`)**:
  - Added `kestrel.yaml` JSON Schema autocomplete & validation (`schemas/kestrel.schema.json`), Hugging Face model pre-flight quick-pick, live Prometheus `/metrics` editor viewer, mixed-precision YAML export, Guardian status bar alerts, and monochrome Mission Control styling.

## [0.1.0] - 2026-12-03

### Added
- **CoW Snapshot-Fork Engine (`kestrel-sandbox`)**:
  - Content-addressed SHA-256 prepare-once snapshots with optional hidden evaluation suites.
  - Persistent Linux unprivileged user+mount namespace + tmpfs-backed **Kernel OverlayFS** worker achieving `~0.15 ms/fork` (`226×–3,560×` faster than full directory copies).
  - Mid-trajectory **Freeze-and-Branch** stacked OverlayFS + KV-prefix tree forking (`~0.35–0.57 ms/branch`).
  - Kernel-enforced read-only hidden test bind mounts (`MS_BIND | MS_RDONLY`), `CLONE_NEWNET` / `CLONE_NEWPID` / `CLONE_NEWUTS` / `CLONE_NEWIPC`, `setrlimit`, secret env stripping, and native `x86_64`/`aarch64` **Seccomp-BPF** syscall filtering.
  - Firecracker microVM HTTP-over-Unix-socket snapshot/restore driver and portable Reflink/Hardlink CoW fallback.
- **Zero-Collapse Safety Shield (`kestrel.preflight` & `kestrel.guardian`)**:
  - `LossMaskXRay` detecting system/user/tool leakage, masked EOS, zero assistant gradient, pre-shifted labels, and BPE boundary retokenization drift across ChatML, Qwen3, Llama-3, DeepSeek, and HuggingFace tokenizers.
  - `PerLayerMismatchCompiler` with real BF16/FP8 (E4M3/E5M2)/NVFP4 (E2M1)/INT8 quantization math, outlier layer promotion, and vLLM/SGLang/Halo config export.
  - `RewardHackGuard` running 6 live adversarial exploit probes inside real kernel sandboxes.
  - `LiveGuardian` (Schulman k3 KL, entropy collapse, GRPO zero-variance dead groups, auto-throttle & automatic checkpoint rollback) + `BrownfieldCanaryGuard`.
- **5-Stage Bottleneck Auto-Tuner & Zero-GIL Radix Router (`kestrel-profiler`, `kestrel-router`)**:
  - Live sliding-window p50/p95/p99 profiler across all 5 RL stages + closed-loop auto-tuner.
  - `7.4 µs` Radix Prefix-Tree KV affinity router, elastic spot-node eviction failover, and adaptive straggler killer with partial checkpoint preservation.
  - Embedded real-time Mission Control Web Dashboard served at `/` directly from the **5.1 MB** `kestrel` binary.
- **Integrations & Multi-Channel Distribution**:
  - 10-line drop-in hooks for HuggingFace **TRL**, **Halo / FSDP2**, **Unsloth**, **SGLang**, and **vLLM**.
  - **VS Code Marketplace & Open VSX Extension** (`editors/vscode/`, packaged `.vsix`), `install.sh`, `Dockerfile` (GHCR), Homebrew formula, PyPI `kestrel-rl`, crates.io workspace metadata, and automated tag release pipeline.
