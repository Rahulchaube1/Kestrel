# Kestrel v0.2.0 — Organic Growth & GitHub Trending Launch Playbook

GitHub does not push new repositories to feeds automatically; repositories reach **GitHub Trending** (and snowball to hundreds/thousands of organic stars) when external developer traffic lands on the repo within a focused **24–48 hour launch window**.

## Step 0 — 2-Minute Repo Polish Before Posting (Do Once)

1. **Upload the Custom Social Preview Image (Huge CTR boost on X, LinkedIn, HN, Discord):**
   - Go to **GitHub → `Rahulchaube1/Kestrel` → Settings → Social preview → Edit → Upload an image**
   - Upload **`assets/kestrel-social-preview.png`** (`1280×640`).
   - *(Right now GitHub shows a plain default card when shared — uploading this immediately turns every link share into a clean dark benchmark card.)*
2. **Optional — Publish `kestrel-rl` to PyPI & `rahulchaube1.kestrel-rl` to VS Code Marketplace / Open VSX:**
   - Add `PYPI_API_TOKEN`, `CARGO_REGISTRY_TOKEN`, `VSCE_PAT`, and `OVSX_PAT` under **Settings → Secrets and variables → Actions** and click **Re-run all jobs** on the `v0.2.0` release workflow.

---

## Step 1 — Launch Posts (Human Engineer Tone, Zero AI Hype)

Post **all four within the same 6-hour window (Tuesday–Thursday, 8:30–10:30 AM US Eastern / 7:00–9:00 PM IST)** to maximize concurrent velocity toward **GitHub Trending (Rust & Python)**.

### 1. Hacker News (`https://news.ycombinator.com/submit`)

- **Title:**
  ```text
  Show HN: Kestrel – A 5.3 MB Rust runtime for agentic RL (0.15ms OverlayFS forks)
  ```
- **URL:** `https://github.com/Rahulchaube1/Kestrel`
- **First Comment (post immediately after submitting):**
  ```text
  Hi HN, I built Kestrel after hitting the same two walls while working on multi-turn coding RL (GRPO/RLVR):

  1. Environment resets eat most of wall-clock time. Booting 16–32 fresh Docker containers or copying a repo per prompt takes seconds to minutes, while the GPUs sit idle.
  2. Silent bugs ("Trains But Does Not Learn") burn hours before anyone notices: tool-output tokens leaking into the policy loss, masked EOS tokens, BPE cross-turn merge drift, or BF16-vs-FP8 KL divergence on Layer-0 KV / lm_head.

  Kestrel is a single 5.3 MB Rust binary + Python SDK that plugs into TRL, verl, OpenRLHF, Halo, Unsloth, vLLM, and SGLang without replacing your trainer or serving engine:

  - Unprivileged Linux Kernel OverlayFS CoW worker (`__ns-worker`): inspects `argv[1]` before Tokio starts so the worker stays single-threaded and can call `unshare(CLONE_NEWUSER | CLONE_NEWNS)`, mount a private tmpfs for `upperdir`/`workdir` (works even inside overlay-backed cloud VMs / Colab), and multiplex concurrent child processes via `poll(2)`. Forking 32 isolated sandboxes on a 2,000-file repo takes 4.71 ms (0.15 ms/fork vs 16.7 s full copy). On macOS Apple Silicon it falls back to native `clonefile(2)` APFS zero-copy cloning.
  - Mid-turn freeze-and-branch Tree-GRPO: detaches parent merged mount, freezes its upperdir as an immutable lowerdir, and branches child sandboxes + KV-prefix IDs in <1 ms.
  - Hidden test isolation: test dirs stay unmounted during agent turns and are bind-mounted `MS_BIND | MS_REMOUNT | MS_RDONLY` only during hidden grading, alongside `CLONE_NEWNET` and a 22-syscall Seccomp-BPF filter.
  - Pre-flight & live shield: audits multi-turn chat-template loss masks (`--hf-model` supported), compiles per-layer BF16/FP8/NVFP4 mixed-precision plans, provides TIS/IcePop/DAPO/Score-Centering stabilizers, and runs a 7.4 us Rust Radix prefix-tree router with circuit breakers, UDS transport, and Prometheus `/metrics`.

  Everything is Apache-2.0 with a 60s Colab notebook and a technical report on Zenodo (DOI: 10.5281/zenodo.24802662). Happy to answer questions on the Linux namespace/OverlayFS worker or seccomp implementation.
  ```

---

### 2. Reddit `r/LocalLLaMA` (`https://reddit.com/r/LocalLLaMA/submit`)

- **Attach:** `assets/kestrel-demo.gif`
- **Title:**
  ```text
  Built a 5.3 MB Rust runtime for GRPO/RLVR coding agents: 0.15ms Linux OverlayFS sandboxes (3,560x faster than copies) + TBDL/FP8 pre-flight shield for TRL, verl, Unsloth & vLLM
  ```
- **Body:**
  ```text
  If you've tried running multi-turn coding RL (GRPO / DAPO / RLVR) on a local box or cluster, you've probably hit two bottlenecks: waiting forever on Docker/directory resets between rollouts, and silent runs that "train but don't learn" because tool outputs leaked into the loss mask or FP8 rollouts drifted from BF16 weights.

  I open-sourced Kestrel (Apache-2.0) — a single 5.3 MB Rust binary + Python SDK that plugs into TRL, verl, OpenRLHF, Halo, Unsloth, vLLM, and SGLang:

  - CoW Snapshot-Fork Sandboxes: Prepares a task repo once and forks G=16–64 isolated sandboxes via unprivileged Linux OverlayFS + namespaces + Seccomp-BPF (no Docker, no root). 32 forks on a 2,000-file repo take 4.71 ms (0.15 ms/fork). Supports macOS Apple Silicon APFS `clonefile(2)` too.
  - Mid-turn Tree-GRPO: Branches both OverlayFS filesystem state and KV-prefix IDs at high-entropy turns (cut redundant Turn-0 executions by 66.7% in our study).
  - Pre-Flight & TIM Shield: Checks chat-template loss masks (supports `--hf-model`), compiles per-layer BF16/FP8/NVFP4 rollout configs, runs 6 live kernel anti-reward-hack probes (`MS_RDONLY` hidden tests, `CLONE_NEWNET`, Seccomp `EPERM`), and includes Token/Seq-TIS, IcePop, DAPO dead-group filtering, and Score-Centering.
  - Fast Runtime: Unix Domain Socket IPC, single-roundtrip parallel `exec_batch`, 7.4 us Rust Radix KV router with spot failover + circuit breakers, and Prometheus `/metrics`.

  Repo: https://github.com/Rahulchaube1/Kestrel
  Reproducible Google Colab (runs free): https://colab.research.google.com/github/Rahulchaube1/Kestrel/blob/main/notebooks/kestrel_agentic_rl_research_study.ipynb
  Paper (Zenodo DOI): https://doi.org/10.5281/zenodo.24802662

  Would love feedback from anyone running TRL/verl/Unsloth GRPO pipelines.
  ```

---

### 3. Reddit `r/rust` (`https://reddit.com/r/rust/submit`)

- **Attach:** `assets/kestrel-demo.gif`
- **Title:**
  ```text
  Kestrel: A 5.3 MB Rust runtime using single-threaded unshare(CLONE_NEWUSER) + tmpfs OverlayFS + raw Seccomp-BPF to fork 32 isolated sandboxes in 4.7ms
  ```
- **Body:**
  ```text
  Sharing a systems project I built in Rust for agentic reinforcement learning post-training.

  The core trick in `kestrel-sandbox` is handling Linux's rule that `unshare(CLONE_NEWUSER)` cannot be called from a multi-threaded process (like Tokio): the single `kestrel` binary checks `argv[1]` before initializing Tokio, spawns itself as a persistent single-threaded `__ns-worker`, mounts a private `tmpfs` for OverlayFS `upperdir`/`workdir` (which bypasses Linux's nested-overlayfs restriction inside Docker/cloud VMs), and multiplexes concurrent child processes + hard `SIGKILL` process-group timeouts over `poll(2)` while installing a hand-crafted `x86_64`/`aarch64` Seccomp-BPF filter.

  Also includes a zero-GIL Radix prefix-tree router (`kestrel-router`) with circuit breakers, a lean HTTP/1.1 Unix Domain Socket Axum listener, Prometheus `/metrics`, and macOS APFS `clonefile(2)` support.

  Code (Apache-2.0): https://github.com/Rahulchaube1/Kestrel
  ```

---

### 4. X / Twitter (`@RahulChaube_`)

- **Attach:** `assets/kestrel-demo.gif`
- **Post 1:**
  ```text
  Most time in agentic RL (GRPO on coding tasks) isn't spent on GPU math. It's burned on Docker resets, disk copies, and debugging silent loss-mask/FP8 collapse.

  I built & open-sourced Kestrel (v0.2.0, Apache-2.0): a 5.3 MB Rust + Python runtime for TRL, verl, OpenRLHF, Unsloth, vLLM & SGLang.

  - 32 isolated 2,000-file OverlayFS sandboxes forked in 4.71 ms (0.15 ms/fork, 3,560x vs copy)
  - Mid-turn FS + KV tree forking (-66.7% redundant Turn-0 runs)
  - Pre-flight TBDL mask audit + BF16/FP8/NVFP4 KL compiler + TIS/IcePop/DAPO stabilizers
  - 7.4 us Rust Radix KV router + UDS IPC + Prometheus /metrics

  Repo: https://github.com/Rahulchaube1/Kestrel
  Paper (DOI): https://doi.org/10.5281/zenodo.24802662
  ```
- **Reply 2 (attach `assets/kestrel-benchmarks-dark.png`):**
  ```text
  You can reproduce all 5 experiments in a free Google Colab (no GPU required):
  https://colab.research.google.com/github/Rahulchaube1/Kestrel/blob/main/notebooks/kestrel_agentic_rl_research_study.ipynb

  Prebuilt Linux x86_64, Linux ARM64 (GH200), macOS Apple Silicon (APFS clonefile) binaries, Python wheel, and VS Code / Cursor .vsix are live in v0.2.0 Releases.
  ```

---

## Step 2 — Permanent Organic Traffic (Submit Short PRs to Curated Lists)

Open clean 1-line PRs adding Kestrel to high-star curated repositories (each brings steady weekly search/star traffic):
1. `dipakkr/awesome-ai-engineering` (22k+ stars)
2. `rust-unofficial/awesome-rust` (48k+ stars — under Systems / Sandboxing or Machine Learning)
3. `e2b-dev/awesome-ai-agents` / `kyrolabs/awesome-agents`
4. `Hannibal046/Awesome-LLM` / `opendilab/awesome-RLHF`
5. Community show-and-tell channels: **Unsloth Discord**, **vLLM Slack/Discord**, **SGLang Discord**, and **Hugging Face Discord (`#trl`)**.
