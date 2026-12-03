<p align="center">
  <img src="assets/kestrel-banner.svg" alt="Kestrel — The Ultra-Light Rust + Python Runtime for Agentic Post-Training" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/Rahulchaube1/Kestrel/actions/workflows/ci.yml"><img src="https://github.com/Rahulchaube1/Kestrel/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-ff7a18.svg" alt="Apache 2.0" /></a>
  <img src="https://img.shields.io/badge/Rust_Core-5.1_MB_Single_Binary-ff7a18.svg" alt="5.1 MB Rust Binary" />
  <img src="https://img.shields.io/badge/CoW_Fork-0.15ms%2Ffork_(3%2C560x)-22c55e.svg" alt="0.15ms CoW Fork" />
  <img src="https://img.shields.io/badge/TBDL_Shield-100%25_Caught_in_1.5s-38bdf8.svg" alt="100% TBDL Catch" />
  <a href="editors/vscode"><img src="https://img.shields.io/badge/VS_Code_%26_Open_VSX-Ready-a855f7.svg" alt="VS Code & Open VSX" /></a>
</p>

<p align="center">
  <b>Sub-millisecond Linux Kernel CoW Sandboxes · Zero-Collapse Pre-Flight & Live Guardian · 7.4µs Zero-GIL Radix Router</b><br/>
  <i>Doesn't fight Halo, TRL, or Unsloth — plugs in with 10 lines of Python and multiplies them.</i>
</p>

<p align="center">
  <a href="#-live-benchmarks">Benchmarks</a> •
  <a href="#-60-second-quickstart">Quickstart</a> •
  <a href="#-the-3-breakthrough-primitives">Architecture</a> •
  <a href="#-10-line-drop-in-integrations">TRL / Halo / Unsloth</a> •
  <a href="#-vs-code--open-vsx-extension">VS Code & Open VSX</a> •
  <a href="docs/PUBLISHING.md">Publish Everywhere</a>
</p>

---

## The Pain Point Kestrel Eliminates

Right now, almost every agentic RL post-training pipeline runs on:
`slow Docker containers` + `heavy Ray / Python GIL queues` + `pray the model doesn't silently collapse`.

1. **70%–90% of RL step wall-clock time** is burned waiting on container resets, disk copies, Python CPU queues, and GRPO stragglers — not GPU math.
2. **Silent failures — Training–Inference quantization mismatch & TBDL (*"Trains But Does Not Learn"*)** destroy multi-day GPU runs while loss curves look green.
3. **Existing stacks (Ray + 15 GB Docker images)** are brittle and painful for anyone outside a frontier lab.

**Kestrel is the missing 5.1 MB Rust + Python runtime layer that solves all three together.**

---

## 📊 Live Benchmarks

<p align="center">
  <img src="assets/benchmark-chart.svg" alt="Kestrel Real-Time Measured Benchmarks" width="100%" />
</p>

Every number below was measured directly on Linux 6.18 (`OverlayFsKernel`, unprivileged user + mount namespaces, Seccomp-BPF, zero root) and can be reproduced locally in `< 15 seconds` with `make bench`:

### 1. Copy-on-Write Snapshot-Fork Speed (`benchmarks/bench_sandbox_cow.py`)

| Task Repository | GRPO Group $G$ | Full Copy Reset ($G\times$) | Kestrel CoW Fork ($G\times$) | Per-Fork Latency | Mid-Turn Tree Fork | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| 200 files (1.7 MiB) | 16 | 542.0 ms | **2.39 ms** | **0.15 ms** | 1.42 ms (4×) | **226.8×** |
| 1,000 files (8.5 MiB) | 16 | 2,714.0 ms | **2.73 ms** | **0.17 ms** | 2.99 ms (8×) | **993.0×** |
| 2,000 files (17.0 MiB) | 32 | 16,773.2 ms | **4.71 ms** | **0.15 ms** | 4.54 ms (8×) | **3,560.6×** |

*Because kernel OverlayFS mounting is $O(1)$ in repository size, fork latency stays **~0.15 ms per rollout** whether your codebase has 200 files or 20,000+.*

### 2. Zero-Collapse Bug Catch Rate (`benchmarks/bench_tbdl_detection.py`)

| Silent Failure Mode (10 Real-World RL Bugs) | Category | Result | Time |
|---|---|---|---:|
| Tool-output tokens unmasked in policy loss (`83.0%` leak) | Loss-Mask TBDL | **CAUGHT** | 1.8 ms |
| System / User prompt tokens unmasked in loss | Loss-Mask TBDL | **CAUGHT** | 1.1 ms |
| Turn-ending EOS stop token accidentally masked (`0.0%` EOS) | Loss-Mask TBDL | **CAUGHT** | 1.2 ms |
| Zero active assistant gradient tokens | Loss-Mask TBDL | **CAUGHT** | 1.4 ms |
| Pre-shifted causal LM labels (off-by-1 shift bug) | Loss-Mask TBDL | **CAUGHT** | 1.1 ms |
| BPE cross-turn retokenization boundary merge drift | Loss-Mask TBDL | **CAUGHT** | 1.6 ms |
| Layer-0 KV cache & `lm_head` FP8 mismatch spike (`KL 0.0216 → 0.0049`) | Train–Infer KL | **COMPILED** | 215.8 ms |
| Agent attempts to overwrite `.kestrel_tests` hidden harness | Reward Hack | **BLOCKED (`MS_RDONLY`)** | kernel |
| Agent invokes escape syscall `unshare()` | Sandbox Escape | **BLOCKED (`SECCOMP EPERM`)** | kernel |
| **Total Suite** | **10 / 10 Bugs** | **100.0% Caught** | **1.50 s** |

### 3. Kestrel vs. Traditional Agentic RL Stacks

| Capability | Docker + Ray + Stock TRL / verl | **Kestrel** |
|---|---|---|
| Runtime Footprint | ~15 GB images + Ray cluster | **Single 5.1 MB Rust binary** |
| 32-Rollout Repo Environment Reset | 16–180 seconds | **4.71 ms (0.15 ms/fork)** |
| Mid-Turn Tree Forking (FS + KV Prefix) | Not supported / full copy | **Stacked OverlayFS + KV Node (~0.5 ms)** |
| Hidden Evaluation Test Protection | Writable workspace / manual bind | **Invisible during agent turns, `MS_RDONLY` during eval** |
| Pre-Flight TBDL & Loss-Mask X-Ray | Manual debugging after wasted GPUs | **Automated `< 2s` gate (100% leak catch)** |
| BF16-vs-FP8/FP4 Per-Layer Mismatch Compiler | Guess & pray | **Exact KL budget + outlier layer promotion** |
| Live Collapse & Canary Auto-Rollback | Manual restart | **Schulman k3 KL + Brownfield Canaries + Auto-Rollback** |
| Session Router & Spot Preemption Survival | Python GIL / Ray actor restarts | **7.4 µs Rust Radix Router · 99.8% KV hit · 0 drops** |
| IDE Integration | None | **VS Code Marketplace & Open VSX Mission Control** |

---

## ⚡ The 3 Breakthrough Primitives

```text
┌──────────────────────────────────────────────────────────────────────────┐
│                     KESTREL CORE (Single 5.1 MB Rust Binary)             │
│                                                                          │
│  1. CoW Snapshot-Fork Engine        2. Zero-Collapse Safety Shield       │
│     • Prepare task repo ONCE           • <2s Pre-Flight Audit:           │
│     • ~0.15ms Linux OverlayFS fork       - Token/tool Loss-Mask X-Ray    │
│     • Mid-turn FS + KV tree fork         - Per-layer FP8/FP4 KL compiler │
│     • Kernel RO hidden tests             - Live adversarial hack probes  │
│     • Net/PID/UTS/IPC + Seccomp-BPF    • Live Guardian:                  │
│     • Firecracker microVM driver         - Schulman k3 KL, entropy, TBDL │
│                                          - Brownfield Canary + Rollback  │
│                                                                          │
│  3. 5-Stage Bottleneck Auto-Tuner & Zero-GIL Radix Session Router        │
│     • Profiles Trainer / WeightSync / PrefillDecode / CpuRouter / Env    │
│     • 7.4µs Radix Prefix-Tree KV affinity (99.8% prefix hit rate)        │
│     • Adaptive straggler killer + partial trajectory checkpointing       │
│     • Elastic spot-node pool with automatic failover (zero Ray bloat)    │
│     • Built-in real-time Mission Control Web Dashboard (http://...:7890) │
└───────────────────┬──────────────────────────────────┬───────────────────┘
                    │ Standard OpenAI / SGLang / vLLM  │ 10-Line Python Hook
                    ▼                                  ▼
      [ Any Inference Engine ]                 [ Any Trainer ]
      SGLang · vLLM · llama.cpp         Halo · TRL · Unsloth · FSDP2
```

---

## 🚀 60-Second Quickstart

### Option 1: Build from Source (Recommended Today)

```bash
git clone https://github.com/Rahulchaube1/Kestrel.git
cd Kestrel

# 1. Compile the 5.1 MB Rust core binary
cargo build --release --bin kestrel

# 2. Install the lightweight Python SDK (`kestrel-rl`)
uv venv .venv && source .venv/bin/activate
uv pip install -e ".[dev]"

# 3. Run the Zero-Collapse Pre-Flight Audit (takes ~1.5s!)
kestrel-rl preflight --precision fp8_e4m3

# 4. Run the Full-Stack Live Proof Demo (all 6 subsystems live!)
python examples/06_full_stack_live_proof.py
```

### Option 2: One-Line Installer & Docker (on Tagged Releases)

```bash
# Single 5.1 MB binary installer
curl -fsSL https://raw.githubusercontent.com/Rahulchaube1/Kestrel/main/install.sh | sh

# Or ultra-light container (~25 MB)
docker run --rm -p 7890:7890 ghcr.io/rahulchaube1/kestrel:latest
```

---

## 🔌 10-Line Drop-In Integrations

### 1. Sub-Millisecond CoW Sandboxes + Mid-Turn Tree-GRPO Forking

```python
from kestrel import SandboxEngine, compute_grpo_advantages

with SandboxEngine() as engine:
    snap = engine.prepare_snapshot("./task_repo", hidden_tests_dir="./hidden_tests")

    # Fork G=16 isolated CoW sandboxes in ~2 ms (~0.15 ms/fork!)
    with engine.fork_group(snap, count=16, kv_prefix_id="kv/swe_42") as group:
        # High entropy at Turn 2? Freeze Turn-1 edits and branch FS + KV prefix in ~1.5 ms!
        group[0].write_file("parser.py", "# turn-1 partial exploration\n")
        with group[0].branch(count=4, turn_index=2) as branches:
            rewards = [
                1.0 if sb.evaluate_hidden("pytest .kestrel_tests").ok else 0.0
                for sb in branches
            ]
            advantages = compute_grpo_advantages(rewards)
```

### 2. HuggingFace TRL (`GRPOTrainer`)

```python
from kestrel import SandboxEngine
from kestrel.integrations import KestrelTRLCallback, make_kestrel_reward_fn

engine = SandboxEngine()
snap = engine.prepare_snapshot("./repo", hidden_tests_dir="./hidden_tests")
reward_fn = make_kestrel_reward_fn(engine, snap, target_file="solution.py")
callback = KestrelTRLCallback(client=engine.client)

# trainer = GRPOTrainer(model=model, reward_funcs=[reward_fn], callbacks=[callback])
```

### 3. Halo / FSDP2 / TorchTitan + SGLang / vLLM

```python
from kestrel.integrations import KestrelHaloRuntime, build_sglang_launch_args
from kestrel.preflight import PrecisionFormat

with KestrelHaloRuntime() as kestrel:
    pre = kestrel.preflight_or_raise(template_preset="qwen3", target_precision=PrecisionFormat.FP8_E4M3)
    sglang_cmd = build_sglang_launch_args(pre.mismatch_plan, "Qwen/Qwen3-8B")

    with kestrel.stage("trainer", step=step):
        loss.backward(); optimizer.step()

    decision = kestrel.guard_step(
        step=step, rewards=rewards, entropy=entropy,
        trainer_logprobs=train_lp, rollout_logprobs=rollout_lp,
        optimizer=optimizer, checkpoint_path=f"ckpt-{step}",
    )
```

### 4. Unsloth (Single-GPU / QLoRA Agentic RL)

```python
from kestrel.integrations import KestrelUnslothHook

with KestrelUnslothHook(max_kl_rollback=0.05) as hook:
    assert hook.audit_chat_template(preset="llama3").passed
    snap = hook.sandbox.prepare_snapshot("./repo", hidden_tests_dir="./hidden_tests")
    reward_fn = hook.reward_fn(snap)
```

---

## 🖥️ Mission Control Dashboard & VS Code / Open VSX Extension

### Built-in Live Web Dashboard (Zero Node.js Needed)

```bash
kestrel-rl daemon --host 127.0.0.1 --port 7890
```

Open `http://127.0.0.1:7890/` to watch live 5-stage bottleneck bars, closed-loop Auto-Tuner directives, CoW fork latency, Radix KV hit rates, spot worker status, and Zero-Collapse Guardian step history — embedded directly inside the **5.1 MB** Rust binary.

### VS Code Marketplace & Open VSX Extension ([`editors/vscode`](editors/vscode))

Works in **VS Code, Cursor, Windsurf, VSCodium, and Eclipse Theia**:
- Live Activity Bar telemetry tree (`Mission Control & Telemetry`)
- Status bar badge: `⚡ Kestrel: 0.15ms CoW · GPU 95%`
- Embedded Mission Control Webview tab
- One-click `Kestrel: Run Zero-Collapse Pre-Flight Audit` & `Kestrel: Benchmark CoW Sandboxes`

Build the `.vsix` locally in 2 seconds:
```bash
cd editors/vscode && npx @vscode/vsce package
```

---

## 📁 Repository Structure

```text
Kestrel/
├── assets/                   # Logo (PNG/SVG), README hero banner, visual benchmark chart
├── crates/
│   ├── kestrel-protocol/     # Shared wire schemas & telemetry types
│   ├── kestrel-sandbox/      # OverlayFS + Namespaces + Seccomp-BPF + Reflink + Firecracker driver
│   ├── kestrel-profiler/     # 5-stage sliding-window profiler & closed-loop Auto-Tuner
│   ├── kestrel-router/       # Zero-GIL Radix Prefix-Tree router, spot failover & straggler killer
│   └── kestrel-cli/          # Single 5.1 MB binary (`daemon`, `bench-sandbox`, `status`, `__ns-worker`)
├── python/kestrel/
│   ├── sandbox/              # Sync & Async SandboxEngine Python SDK
│   ├── preflight/            # LossMaskXRay, PerLayerMismatchCompiler, RewardHackGuard
│   ├── guardian/             # LiveGuardian (Schulman k3 KL, entropy, TBDL), BrownfieldCanaryGuard
│   ├── loop/                 # StageProfiler, PrefixAwareInferenceClient, AgenticGRPORunner
│   └── integrations/         # Drop-in hooks for TRL, Halo/FSDP2, Unsloth, SGLang & vLLM
├── editors/vscode/           # VS Code Marketplace & Open VSX extension (`kestrel-rl.vsix`)
├── packaging/homebrew/       # Homebrew formula (`kestrel.rb`)
├── docs/PUBLISHING.md        # Multi-registry release & launch playbook
├── examples/                 # 6 runnable E2E examples (incl. full-stack live proof)
├── benchmarks/               # 3 reproducible benchmark suites
└── tests/                    # Full Rust + Python + Linux kernel E2E test suite
```

---

## 🗺️ Roadmap

- [x] **v0.1.0** — Linux Kernel OverlayFS + Namespaces + Seccomp-BPF (`0.15 ms/fork`), Mid-Turn Tree Forking, Loss-Mask X-Ray, Per-Layer FP8/NVFP4 Mismatch Compiler, Live Guardian & Brownfield Canaries, 7.4 µs Radix Router, 5-Stage Auto-Tuner, Embedded Dashboard, TRL/Halo/Unsloth/SGLang/vLLM hooks, VS Code / Open VSX extension
- [ ] **v0.2.0** — Multi-node distributed snapshot streaming (OCI/Zstd layer sync) + live Firecracker microVM pool manager
- [ ] **v0.3.0** — Direct PyO3 zero-copy Python bindings + live vLLM/SGLang KV-block eviction telemetry hooks + Prometheus/OpenTelemetry exporter

---

## 🤝 Contributing & Citation

Contributions are welcome! See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md).

If Kestrel saves your team GPU hours or prevents silent training collapse, please ⭐ **star this repository** and cite:

```bibtex
@software{kestrel_rl_2026,
  title  = {Kestrel: An Ultra-Lightweight Rust + Python Runtime for Agentic Post-Training},
  author = {Kestrel Contributors},
  year   = {2026},
  url    = {https://github.com/Rahulchaube1/Kestrel}
}
```

## License

Apache License 2.0 — see [LICENSE](LICENSE).
