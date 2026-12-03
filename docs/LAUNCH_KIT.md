# Kestrel Organic Launch & Growth Playbook

Authentic, engineer-to-engineer launch materials designed to earn real stars, forks, contributors, and production adoption across the AI post-training & Rust systems ecosystems.

---

## Step 1: Set the GitHub Social Preview Image (30 Seconds — Highest ROI)

1. Open **https://github.com/Rahulchaube1/Kestrel/settings**
2. Scroll to **Social preview** → click **Edit** → **Upload an image...**
3. Upload [`assets/kestrel-social-preview.png`](../assets/kestrel-social-preview.png) (`1280×640`, pure black OpenAI-style card).
4. Every share on X, LinkedIn, HN, Reddit, Slack, and Discord will now render this high-contrast product card.

---

## Step 2: Publish Everywhere with One Tag (2 Minutes)

Add your personal tokens under **Settings → Secrets and variables → Actions** (`PYPI_API_TOKEN`, `CARGO_REGISTRY_TOKEN`, `VSCE_PAT`, `OVSX_PAT` — see [`docs/PUBLISHING.md`](PUBLISHING.md)), then tag `v0.1.1`:
```bash
git tag -a v0.1.1 -m "Kestrel v0.1.1 — Multi-Registry Launch" && git push origin v0.1.1
```

---

## Step 3: Copy-Pasteable Community Launch Posts

### 1. Show HN (`https://news.ycombinator.com/submit`)

- **Title:** `Show HN: Kestrel – A 5.1 MB Rust runtime for Agentic RL (0.15ms OverlayFS CoW forks)`
- **URL:** `https://github.com/Rahulchaube1/Kestrel`
- **First Comment (post immediately after submitting):**
  > Hi HN — I built Kestrel because agentic RL post-training today spends 70%–90% of wall-clock time on slow Docker container resets, Python queueing overhead, and silent collapse bugs (tool-output loss-mask leakage & BF16-vs-FP8/FP4 mismatch).
  >
  > Instead of building another PyTorch trainer, Kestrel is a single 5.1 MB Rust binary + lightweight Python SDK that plugs into TRL, Halo, Unsloth, FSDP2, vLLM, and SGLang:
  >
  > 1. **Sub-millisecond CoW Sandboxes (`kestrel-sandbox`):** A persistent single-threaded Linux `ns-worker` inside `CLONE_NEWUSER | CLONE_NEWNS` with private `tmpfs`-backed Kernel OverlayFS (`poll(2)` multiplexed parallel execs, `CLONE_NEWNET`/`CLONE_NEWPID`, raw `x86_64`/`aarch64` seccomp-BPF filter, and per-exec read-only bind-mounted hidden test harnesses). On a 2,000-file repo (`G=32`), batch fork drops from `16,773 ms` (full copy) to **`4.71 ms` (`0.15 ms/fork` — 3,560× faster)**, plus freeze-and-branch stacked OverlayFS for mid-turn Tree-GRPO.
  > 2. **Zero-Collapse Pre-Flight & Live Guardian:** Token-level multi-turn Loss-Mask X-Ray (catches tool-output leaks, masked EOS, pre-shifted labels, BPE boundary merge drift), IEEE BF16/FP8/NVFP4 per-layer KL compiler, 6 live kernel exploit probes, and Schulman k3 KL + Brownfield Canary auto-rollback.
  > 3. **7.4 µs Zero-GIL Radix Router & 5-Stage Auto-Tuner:** Prefix-tree KV affinity routing, spot-node preemption failover, straggler killing with partial checkpoints, and an embedded web UI.
  >
  > Everything is reproducible locally in ~15s (`make bench`) or in the 60s Colab notebook linked in the README. Would love systems and RL feedback!

### 2. Reddit — `r/LocalLLaMA`

- **Title:** `I built Kestrel: a 5.1 MB Rust runtime that makes agentic GRPO sandboxes 3,560× faster (0.15ms OverlayFS forks) and catches silent TBDL bugs before Step 1`
- **Body:** Include `assets/kestrel-benchmarks-dark.png`, link to `https://github.com/Rahulchaube1/Kestrel`, highlight the 10-line Unsloth + TRL drop-in hooks, zero Docker/Ray bloat, and 60-second Colab notebook.

### 3. Reddit — `r/MachineLearning` (`[P]` Tag)

- **Title:** `[P] Kestrel: O(1) Linux OverlayFS CoW Sandboxes, Mid-Turn Tree-GRPO Forking, and Automated Pre-Flight TBDL/KL Mismatch Shield (5.1 MB Rust + Python)`
- **Body:** Emphasize the reproducible benchmark methodology (`benchmarks/`), Schulman k3 unbiased KL estimator, IEEE E4M3/E5M2/NVFP4 per-layer sensitivity compilation, and hidden read-only `MS_BIND | MS_RDONLY` anti-reward-hacking guarantees.

### 4. Reddit — `r/rust`

- **Title:** `Kestrel: Single 5.1 MB Rust binary running unprivileged Linux OverlayFS CoW sandboxes (0.15 ms/fork), raw Seccomp-BPF, and a 7.4 µs Radix KV router for AI RL`
- **Body:** Share the Rust architecture highlights: checking `__ns-worker` before initializing Tokio so `unshare(CLONE_NEWUSER)` succeeds single-threaded, `poll(2)` multiplexed parallel child execs with `statvfs`-preserving `MS_REMOUNT | MS_BIND | MS_RDONLY`, hand-crafted BPF filter bytecode, and Axum + embedded HTML dashboard in 5.1 MB LTO release build.

### 5. X / Twitter Launch Thread (Attach `assets/kestrel-social-preview.png` to Post 1, `assets/kestrel-benchmarks-dark.png` to Post 2)

1. **Post 1:**
   > Agentic RL post-training shouldn't require 15 GB Docker images, brittle Ray clusters, and praying your run doesn't silently collapse.
   >
   > Today I'm open-sourcing **Kestrel** — a single **5.1 MB Rust binary + Python SDK** that plugs into TRL, Halo, Unsloth, vLLM & SGLang:
   > • 0.15 ms Linux OverlayFS CoW forks (3,560× faster)
   > • Mid-turn FS + KV tree forking
   > • Automated TBDL & FP8/FP4 KL safety shield
   > • 7.4 µs Radix KV router + VS Code / Open VSX extension
   >
   > Apache-2.0: https://github.com/Rahulchaube1/Kestrel
2. **Post 2 (Benchmark):**
   > Because Linux Kernel OverlayFS mounting is O(1) in repo size, forking 32 isolated rollouts of a 2,000-file codebase takes **4.71 ms** total (`0.15 ms/fork`) vs `16,773 ms` for full copies — with zero root privileges, `CLONE_NEWNET`, `Seccomp-BPF`, and kernel read-only hidden tests (`MS_RDONLY`).
3. **Post 3 (Zero-Collapse Shield):**
   > Before Step 1 burns a single GPU dollar, `kestrel-rl preflight` runs in ~1.5s:
   > 1. Loss-Mask X-Ray proves 0.00% system/user/tool leakage & 100% EOS coverage
   > 2. Per-Layer Mismatch Compiler pinpoints Layer-0 KV / `lm_head` outliers & exports stable FP8/BF16 vLLM/SGLang configs
   > 3. Runs 6 live kernel exploit probes inside the sandbox
4. **Post 4 (Drop-in):**
   > Doesn't fight your trainer — multiplies it. 10 lines for TRL, Halo, or Unsloth + a live Mission Control dashboard & VS Code / Open VSX extension. Try it in 60s via the Colab notebook or `curl -fsSL https://raw.githubusercontent.com/Rahulchaube1/Kestrel/main/install.sh | sh`.

### 6. Awesome-Lists PR Targets (High-Intent Organic Traffic)

Open clean 1-line PRs adding Kestrel to:
- `awesome-llm-post-training` / `awesome-rlhf`
- `rust-unofficial/awesome-rust` (under Virtualization / Machine Learning)
- `e2b-dev/awesome-ai-agents` / `kyrolabs/awesome-agents`
- HuggingFace TRL / Unsloth / vLLM / SGLang community showcase threads
