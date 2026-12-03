# Changelog

All notable changes to **Kestrel** are documented here.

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
