<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/kestrel-hero-dark.png" />
    <source media="(prefers-color-scheme: light)" srcset="assets/kestrel-hero-light.png" />
    <img alt="Kestrel — Ultra-light Rust and Python runtime for agentic post-training" src="assets/kestrel-hero-dark.png" width="100%" />
  </picture>
</p>

<p align="center">
  <a href="https://github.com/Rahulchaube1/Kestrel/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/Rahulchaube1/Kestrel/ci.yml?branch=main&style=flat-square&label=CI&color=111111&labelColor=262626" alt="CI" /></a>
  <a href="https://github.com/Rahulchaube1/Kestrel/releases"><img src="https://img.shields.io/github/v/release/Rahulchaube1/Kestrel?style=flat-square&label=Release&color=111111&labelColor=262626" alt="Release" /></a>
  <a href="https://colab.research.google.com/github/Rahulchaube1/Kestrel/blob/main/notebooks/kestrel_quickstart.ipynb"><img src="https://img.shields.io/badge/Colab-60s_Quickstart-111111?style=flat-square&labelColor=262626" alt="Open in Colab" /></a>
  <a href="https://doi.org/10.5281/zenodo.24802662"><img src="https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24802662-111111?style=flat-square&labelColor=262626" alt="DOI 10.5281/zenodo.24802662" /></a>
  <a href="https://rahulchaube1.github.io/Kestrel/"><img src="https://img.shields.io/badge/Docs-Interactive_Site-111111?style=flat-square&labelColor=262626" alt="Interactive Site" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-111111?style=flat-square&labelColor=262626" alt="License: Apache 2.0" /></a>
  <img src="https://img.shields.io/badge/Binary-5.1_MB_Rust-111111?style=flat-square&labelColor=262626" alt="5.1 MB Rust Binary" />
  <a href="editors/vscode"><img src="https://img.shields.io/badge/IDE-VS_Code_%26_Open_VSX-111111?style=flat-square&labelColor=262626" alt="VS Code and Open VSX" /></a>
</p>

<p align="center">
  <a href="https://rahulchaube1.github.io/Kestrel/">Interactive Docs</a> &nbsp;·&nbsp;
  <a href="https://doi.org/10.5281/zenodo.24802662">Published Paper (DOI)</a> &nbsp;·&nbsp;
  <a href="https://colab.research.google.com/github/Rahulchaube1/Kestrel/blob/main/notebooks/kestrel_agentic_rl_research_study.ipynb">Colab Research Study</a> &nbsp;·&nbsp;
  <a href="#benchmarks">Benchmarks</a> &nbsp;·&nbsp;
  <a href="#architecture">Architecture</a> &nbsp;·&nbsp;
  <a href="#quickstart">Quickstart</a> &nbsp;·&nbsp;
  <a href="docs/PUBLISHING.md">Distribution</a>
</p>

---

**Kestrel** is an ultra-lightweight **Rust and Python execution, sandboxing, and safety runtime** for agentic reinforcement learning and post-training. It plugs into any trainer (**Halo, TRL, Unsloth, TorchTitan, FSDP2**) and any inference engine (**SGLang, vLLM, llama.cpp**) via a 10-line Python hook and a single **5.1 MB** compiled Rust binary.

Most agentic RL stacks spend **70%–90% of step wall-clock time** on container startup, filesystem copies, Python queueing overhead, and GRPO stragglers, while silent bugs — **token loss-mask leakage (TBDL)** and **trainer–rollout quantization drift** — quietly degrade runs without failing dashboards. Kestrel solves environment resets, safety verification, and session orchestration as a single universal runtime layer.

<p align="center">
  <img alt="Kestrel v0.2.0 live Linux OverlayFS CoW benchmark (3,560.6x faster) and Zero-Collapse Pre-Flight Audit" src="assets/kestrel-demo.gif" width="92%" />
</p>

---

## Benchmarks

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/kestrel-benchmarks-dark.png" />
    <source media="(prefers-color-scheme: light)" srcset="assets/kestrel-benchmarks-light.png" />
    <img alt="Kestrel Environment Reset Latency and Runtime Efficiency Benchmarks" src="assets/kestrel-benchmarks-dark.png" width="100%" />
  </picture>
</p>

All measurements below were captured directly on Linux 6.18 using Kestrel's unprivileged `OverlayFsKernel` backend (namespaces + Seccomp-BPF, zero Docker, zero root) and can be reproduced locally in under 15 seconds via `make bench`.

### 1. Copy-on-Write Snapshot-Fork Latency (`benchmarks/bench_sandbox_cow.py`)

| Task Repository | GRPO Group $G$ | Full Copy Reset ($G\times$) | Kestrel CoW Fork ($G\times$) | Per-Fork Latency | Mid-Turn Tree Fork | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| 200 files (1.7 MiB) | 16 | 542.0 ms | **2.39 ms** | **0.15 ms** | 1.42 ms (4×) | **226.8×** |
| 1,000 files (8.5 MiB) | 16 | 2,714.0 ms | **2.73 ms** | **0.17 ms** | 2.99 ms (8×) | **993.0×** |
| 2,000 files (17.0 MiB) | 32 | 16,773.2 ms | **4.71 ms** | **0.15 ms** | 4.54 ms (8×) | **3,560.6×** |

Because Linux Kernel OverlayFS mounts are $O(1)$ with respect to repository size, per-fork latency remains **~0.15 ms** regardless of codebase size.

### 2. Zero-Collapse Pre-Flight Detection (`benchmarks/bench_tbdl_detection.py`)

| Synthetic Failure Mode | Category | Result | Time |
|---|---|---|---:|
| Tool-output tokens unmasked in policy loss (`83.0%` leak) | Loss-Mask TBDL | Caught | 1.8 ms |
| System / user prompt tokens unmasked in loss | Loss-Mask TBDL | Caught | 1.1 ms |
| Turn-ending EOS stop token masked (`0.0%` coverage) | Loss-Mask TBDL | Caught | 1.2 ms |
| Zero active assistant gradient tokens | Loss-Mask TBDL | Caught | 1.4 ms |
| Pre-shifted causal LM labels (off-by-1 shift) | Loss-Mask TBDL | Caught | 1.1 ms |
| BPE cross-turn retokenization boundary merge drift | Loss-Mask TBDL | Caught | 1.6 ms |
| Layer-0 KV cache & `lm_head` FP8 KL spike (`0.0216 → 0.0049`) | Train–Infer KL | Compiled | 215.8 ms |
| Agent overwrites hidden evaluation test file | Reward Hack | Blocked (`MS_RDONLY`) | kernel |
| Agent invokes escape syscall `unshare()` | Sandbox Escape | Blocked (`SECCOMP EPERM`) | kernel |
| **Total Suite** | **10 / 10 Bugs** | **100.0% Caught** | **1.50 s** |

### 3. Comparison with Conventional Agentic RL Stacks

| Capability | Docker + Ray + Stock TRL / verl | Kestrel |
|---|---|---|
| Runtime footprint | ~15 GB container images + Ray cluster | Single **5.1 MB** Rust binary |
| 32-rollout repository environment reset | 16–180 seconds | **4.71 ms** (`0.15 ms/fork`) |
| Mid-trajectory tree forking (FS + KV prefix) | Full copy / manual | Stacked OverlayFS + KV node (`~0.5 ms`) |
| Hidden test harness protection | Shared writable workspace | Absent during agent turns, `MS_RDONLY` during eval |
| Pre-flight loss-mask & TBDL verification | Post-hoc debugging | Automated `< 2 s` gate (`0.00%` leak guarantee) |
| BF16 vs. FP8/FP4 quantization calibration | Manual trial and error | Per-layer KL compiler + outlier promotion |
| Collapse & capability regression protection | Manual checkpoint inspection | Schulman k3 KL + Brownfield Canaries + auto-rollback |
| Session routing & spot-node failover | Python GIL queues / Ray actor restarts | **7.4 µs** Rust Radix router (`99.8%` KV hit, 0 drops) |
| Developer observability | External stack | Embedded dashboard + VS Code / Open VSX extension |

---

## Architecture

```text
┌──────────────────────────────────────────────────────────────────────────┐
│                     KESTREL CORE (Single 5.1 MB Rust Binary)             │
│                                                                          │
│  1. CoW Snapshot-Fork Engine        2. Zero-Collapse Safety Shield       │
│     • Content-addressed snapshots      • Pre-Flight Audit (< 2 s):       │
│     • ~0.15 ms Kernel OverlayFS          - Token/tool Loss-Mask X-Ray    │
│     • Stacked FS + KV tree fork          - Per-layer FP8/FP4 KL compiler │
│     • Kernel RO hidden tests             - Live adversarial hack probes  │
│     • Net/PID/UTS/IPC + Seccomp-BPF    • Live Guardian:                  │
│     • Firecracker microVM driver         - Schulman k3 KL, entropy, TBDL │
│                                          - Brownfield Canary + rollback  │
│                                                                          │
│  3. 5-Stage Bottleneck Auto-Tuner & Zero-GIL Radix Session Router        │
│     • Profiles Trainer / WeightSync / PrefillDecode / CpuRouter / Env    │
│     • 7.4 µs Radix Prefix-Tree KV affinity (99.8% prefix hit rate)       │
│     • Adaptive GRPO straggler killer + partial trajectory checkpoints    │
│     • Elastic spot-node pool with automatic failover (zero Ray bloat)    │
│     • Embedded Mission Control web dashboard (http://127.0.0.1:7890)     │
└───────────────────┬──────────────────────────────────┬───────────────────┘
                    │ Standard OpenAI / SGLang / vLLM  │ 10-Line Python Hook
                    ▼                                  ▼
      [ Any Inference Engine ]                 [ Any Trainer ]
      SGLang · vLLM · llama.cpp         Halo · TRL · Unsloth · FSDP2
```

### Core Primitives

1. **CoW Snapshot-Fork Engine (`kestrel-sandbox`)** — Prepares each task workspace once as a content-addressed SHA-256 snapshot and forks $G = 8\text{–}64$ isolated rollouts via unprivileged Linux `CLONE_NEWUSER | CLONE_NEWNS` + private `tmpfs`-backed Kernel OverlayFS. Supports freeze-and-branch mid-trajectory tree forking, kernel-enforced read-only hidden test bind mounts (`MS_BIND | MS_RDONLY`), `CLONE_NEWNET` network isolation, native `x86_64`/`aarch64` Seccomp-BPF filtering, Firecracker microVM snapshot/restore, and portable Reflink/Hardlink CoW fallback.
2. **Zero-Collapse Safety Shield (`kestrel.preflight`, `kestrel.guardian`)** — Runs a pre-flight gate before Step 1 covering multi-turn chat-template loss-mask auditing (`chatml`, `qwen3`, `llama3`, `deepseek`, and HuggingFace tokenizers), exact BF16-vs-FP8/NVFP4/INT8 per-layer KL compilation with outlier layer promotion, and 6 live adversarial exploit probes. During training, tracks Schulman k3 KL divergence, entropy collapse, GRPO zero-variance dead groups, and Brownfield Canary regression probes with automatic LR throttling and checkpoint rollback.
3. **Zero-GIL Session Router & 5-Stage Auto-Tuner (`kestrel-router`, `kestrel-profiler`)** — Routes multi-turn sessions through a Rust Radix Prefix Tree (`7.4 µs` mean latency) for SGLang RadixAttention / vLLM prefix cache affinity, survives spot-node preemptions with zero dropped sessions, cuts GRPO tail stragglers while preserving partial checkpoints, and profiles all 5 RL pipeline stages live.

---

## Quickstart

### Install the Single Binary

```bash
curl -fsSL https://raw.githubusercontent.com/Rahulchaube1/Kestrel/main/install.sh | sh
```

### Or Build from Source

```bash
git clone https://github.com/Rahulchaube1/Kestrel.git
cd Kestrel

# 1. Build the 5.1 MB Rust runtime binary
cargo build --release --bin kestrel

# 2. Install the Python SDK (`kestrel-rl`)
uv venv .venv && source .venv/bin/activate
uv pip install -e ".[dev]"
```

> **Ubuntu 24.04 note:** Ubuntu 24.04 restricts unprivileged user namespaces via AppArmor by default. To enable the native `OverlayFsKernel` backend (instead of automatic POSIX fallback), run once on your host:
> ```bash
> sudo sysctl -w kernel.apparmor_restrict_unprivileged_userns=0
> ```

### Verify Your Environment Before Step 1

```bash
# Run the full Pre-Flight Audit (Loss-Mask X-Ray + FP8/BF16 KL Compiler + 6 Kernel Exploit Probes)
kestrel-rl preflight --precision fp8_e4m3 --export-precision rollout_precision.yaml

# Run the full-stack live proof across all 6 subsystems
python examples/06_full_stack_live_proof.py

# Reproduce all 3 benchmarks locally
make bench
```

---

## Integrations

### 1. Sub-Millisecond CoW Sandboxes & Mid-Turn Tree-GRPO

```python
from kestrel import SandboxEngine, compute_grpo_advantages

with SandboxEngine() as engine:
    snap = engine.prepare_snapshot("./task_repo", hidden_tests_dir="./hidden_tests")

    # Fork G=16 isolated CoW sandboxes (~2 ms total, ~0.15 ms/fork)
    with engine.fork_group(snap, count=16, kv_prefix_id="kv/swe_42") as group:
        # Freeze Turn-1 edits and branch both OverlayFS state and KV prefix in ~1.5 ms
        group[0].write_file("parser.py", "# turn-1 exploration\n")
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
    pre = kestrel.preflight_or_raise(
        template_preset="qwen3",
        target_precision=PrecisionFormat.FP8_E4M3,
        kl_budget=0.005,
    )
    sglang_cmd = build_sglang_launch_args(pre.mismatch_plan, "Qwen/Qwen3-8B")

    with kestrel.stage("trainer", step=step):
        loss.backward()
        optimizer.step()

    decision = kestrel.guard_step(
        step=step,
        rewards=rewards,
        entropy=entropy,
        trainer_logprobs=train_lp,
        rollout_logprobs=rollout_lp,
        optimizer=optimizer,
        checkpoint_path=f"ckpt-{step}",
    )
```

### 4. Unsloth (Single-GPU / QLoRA)

```python
from kestrel.integrations import KestrelUnslothHook

with KestrelUnslothHook(max_kl_rollback=0.05) as hook:
    assert hook.audit_chat_template(preset="llama3").passed
    snap = hook.sandbox.prepare_snapshot("./repo", hidden_tests_dir="./hidden_tests")
    reward_fn = hook.reward_fn(snap)
```

### 5. `verl` / `OpenRLHF` / `SkyRL` + Frontier TIM Stabilization (TIS, IcePop, DAPO)

```python
from kestrel import KestrelVerlRewardManager, SandboxEngine, TIMStabilizer

with SandboxEngine(use_unix_socket=True) as engine:
    snap = engine.prepare_snapshot("./repo", hidden_tests_dir="./hidden_tests")
    reward_mgr = KestrelVerlRewardManager(engine, snap, target_file="solution.py")
    # Single-roundtrip parallel CoW grading + DAPO dead-group filtering
    batch = reward_mgr.score_batch(completions, group_size=16)

stabilizer = TIMStabilizer(mode="hybrid", tis_cap=2.0, icepop_low=0.5, icepop_high=2.5)
tim = stabilizer.stabilize(trainer_logprobs, rollout_logprobs)  # Token/Seq-TIS + IcePop mask
```

---

## Mission Control, Prometheus & IDE Extension

### Embedded Web Dashboard & Prometheus `/metrics`

```bash
kestrel-rl daemon --host 127.0.0.1 --port 7890 --unix-socket /tmp/kestrel.sock
kestrel-rl metrics --url http://127.0.0.1:7890   # or scrape GET /metrics from Prometheus/Grafana
```

Open `http://127.0.0.1:7890/` for live 5-stage bottleneck bars, closed-loop Auto-Tuner directives, CoW fork latency, Radix KV cache hit rates, elastic spot worker & circuit-breaker status, and Guardian step history — embedded directly inside the **5.3 MB** Rust binary with zero frontend build dependencies.

### VS Code Marketplace & Open VSX ([`editors/vscode`](editors/vscode))

Compatible with **VS Code, Cursor, Windsurf, VSCodium, and Eclipse Theia**:

- Live Activity Bar telemetry sidebar (`Mission Control & Telemetry`) with Router circuit-breaker & Guardian alerts
- Status bar indicator (`Kestrel: 0.15ms CoW · GPU 95%`) with live `THROTTLE` / `ROLLBACK` highlighting
- Built-in **`kestrel.yaml` JSON Schema** autocomplete and validation (`schemas/kestrel.schema.json`)
- Command Palette actions for **Pre-Flight Audit (`--hf-model`)**, **Export Mixed-Precision YAML**, **Inspect Prometheus `/metrics`**, **CoW Sandbox Benchmark**, **Mission Control Webview**, and Daemon Start/Stop

Install the prebuilt `kestrel-rl.vsix` from [GitHub Releases](https://github.com/Rahulchaube1/Kestrel/releases), or package locally:

```bash
cd editors/vscode && npx @vscode/vsce package
```

---

## Repository Layout

```text
Kestrel/
├── assets/                   # Brand marks & adaptive dark/light hero + benchmark figures
├── crates/
│   ├── kestrel-protocol/     # Shared wire, batch-exec & telemetry schemas
│   ├── kestrel-sandbox/      # OverlayFS + Namespaces + Seccomp-BPF + macOS APFS clonefile + Firecracker
│   ├── kestrel-profiler/     # 5-stage sliding-window profiler & closed-loop Auto-Tuner
│   ├── kestrel-router/       # Zero-GIL Radix Prefix-Tree router, circuit breaker, spot failover & straggler killer
│   └── kestrel-cli/          # Single 5.3 MB binary (`daemon` TCP+UDS, `/metrics`, `bench-sandbox`, `status`, `__ns-worker`)
├── python/kestrel/
│   ├── sandbox/              # Sync & Async SandboxEngine SDK (UDS + single-roundtrip exec_batch)
│   ├── preflight/            # LossMaskXRay (`--hf-model`), PerLayerMismatchCompiler, RewardHackGuard
│   ├── guardian/             # LiveGuardian (Schulman k3 KL, rollback), BrownfieldCanaryGuard, TIMStabilizer (TIS/IcePop/DAPO)
│   ├── loop/                 # StageProfiler, PrefixAwareInferenceClient, AgenticGRPORunner
│   └── integrations/         # Drop-in hooks for TRL, verl, OpenRLHF, SkyRL, Halo/FSDP2, Unsloth, SGLang & vLLM
├── editors/vscode/           # VS Code Marketplace & Open VSX extension v0.2.0 + kestrel.yaml JSON Schema
├── packaging/homebrew/       # Homebrew formula (`kestrel.rb`)
├── notebooks/                # Google Colab 60s Quickstart & full IEEE Research Study notebook
├── paper/                    # IEEE two-column research paper (PDF, LaTeX, DOCX), arXiv bundle & raw JSON results
├── docs/PUBLISHING.md        # Multi-registry release workflow (PyPI, crates.io, VSCE, Open VSX, GHCR)
├── examples/                 # 6 runnable examples including full-stack live proof
├── benchmarks/               # 3 reproducible benchmark suites
└── tests/                    # Rust + Python + Linux kernel E2E test suite
```

---

## Research Paper & Reproducible Google Colab Study

The full systems paper — ***Kestrel: A Lightweight Rust and Python Execution, Sandboxing, and Safety Runtime for Agentic Post-Training*** (IEEE conference format, Times New Roman, 7 pages) — is officially published on **Zenodo (CERN / OpenAIRE)** with a permanent DataCite DOI alongside a self-contained Google Colab project that reproduces every table and figure live:

- **Published Record (DOI):** [https://doi.org/10.5281/zenodo.24802662](https://doi.org/10.5281/zenodo.24802662) *(All versions: [10.5281/zenodo.24802661](https://doi.org/10.5281/zenodo.24802661))*
- **Direct PDF:** [paper/Kestrel_IEEE_Paper.pdf](paper/Kestrel_IEEE_Paper.pdf) · [Web Mirror](https://rahulchaube1.github.io/Kestrel/Kestrel_IEEE_Paper.pdf)
- **Editable Manuscript:** [paper/kestrel_ieee.tex](paper/kestrel_ieee.tex) (IEEEtran LaTeX + BibTeX) · [paper/Kestrel_IEEE_Paper.docx](paper/Kestrel_IEEE_Paper.docx) (Word)
- **Google Colab Study:** [Run All 5 Experiments in Google Colab](https://colab.research.google.com/github/Rahulchaube1/Kestrel/blob/main/notebooks/kestrel_agentic_rl_research_study.ipynb) (`notebooks/kestrel_agentic_rl_research_study.ipynb`)
- **Artifact Scripts & Raw Data:** [paper/run_experiments.py](paper/run_experiments.py) · [paper/generate_figures.py](paper/generate_figures.py) · [paper/results/experiment_results.json](paper/results/experiment_results.json)

---

## Roadmap

- **v0.1.0 (Released)** — Linux Kernel OverlayFS + Namespaces + Seccomp-BPF (`0.15 ms/fork`), mid-turn tree forking, Loss-Mask X-Ray, Per-Layer FP8/NVFP4 Mismatch Compiler, Live Guardian & Brownfield Canaries, `7.4 µs` Radix Router, 5-stage Auto-Tuner, embedded dashboard, TRL/Halo/Unsloth/SGLang/vLLM hooks, VS Code / Open VSX extension.
- **v0.2.0 (Released)** — Zero-TCP Unix Domain Socket IPC (`--unix-socket`), single-roundtrip parallel `exec_batch` / `destroy_batch`, macOS Apple Silicon APFS `clonefile(2)` backend, frontier `TIMStabilizer` (Token/Seq-TIS, IcePop/MIS, DAPO dead-group filtering, Score-Centering), `verl` / `OpenRLHF` / `SkyRL` adapters, Prometheus `/metrics`, Router anti-cascade circuit breaker & worker draining, `--hf-model` Pre-Flight CLI, and VS Code / Open VSX `v0.2.0` (`kestrel.yaml` JSON Schema + HF audit + Prometheus inspector).
- **v0.3.0** — Multi-node OCI/Zstd snapshot layer streaming, managed Firecracker microVM pool daemon, and direct PyO3 zero-copy Python bindings.

---

## Contributing, Security & Citation

- **Contributing:** See [CONTRIBUTING.md](CONTRIBUTING.md) (`make lint && make test`).
- **Security:** See [SECURITY.md](SECURITY.md) for Kestrel's kernel isolation threat model and vulnerability disclosure process.
- **Distribution:** See [docs/PUBLISHING.md](docs/PUBLISHING.md) for automated PyPI, crates.io, VS Code Marketplace, Open VSX, Homebrew, and GHCR publishing.

```bibtex
@article{chaube2026kestrel,
  title     = {Kestrel: A Lightweight Rust and Python Execution, Sandboxing, and Safety Runtime for Agentic Post-Training},
  author    = {Chaube, Rahul},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24802662},
  url       = {https://doi.org/10.5281/zenodo.24802662}
}
```

---

## Author

Built and maintained by **Rahul Chaube** ([ORCID](https://orcid.org/0009-0005-1518-6295)).

[Portfolio](https://www.rahulchaube1.com/) · [GitHub](https://github.com/Rahulchaube1) · [LinkedIn](https://www.linkedin.com/in/rahulchaube1) · [Hugging Face](https://huggingface.co/oncody) · [X](https://x.com/RahulChaube_) · [EverestQ](https://www.everestqai.com/) · [Contact](https://www.rahulchaube1.com/contact)

---

Licensed under the [Apache License 2.0](LICENSE).
