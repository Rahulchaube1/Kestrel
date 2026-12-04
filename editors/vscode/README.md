# Kestrel for VS Code, Cursor, Windsurf & Open VSX

Ultra-lightweight **Agentic Post-Training Runtime & Mission Control** inside your IDE — built for **TRL, verl, OpenRLHF, SkyRL, Halo, Unsloth, vLLM, and SGLang**.

## Features

- **Live Telemetry Sidebar:** Monitor Linux Kernel OverlayFS / macOS APFS CoW fork latency (`~0.15 ms/fork`), 5-stage RL bottleneck breakdown, Radix KV prefix cache hit rates, elastic spot-node & circuit-breaker health, and Zero-Collapse Guardian alerts in real time.
- **Built-in `kestrel.yaml` JSON Schema:** Automatic key completion and inline validation for `kestrel.yaml` / `kestrel.json` configs.
- **One-Click Pre-Flight & Hugging Face Audit:** Run `kestrel-rl preflight` or audit any live Hugging Face `AutoTokenizer` (`--hf-model`) to catch TBDL loss-mask leaks, compile BF16/FP8/NVFP4 mixed-precision rollout configs, and verify kernel anti-reward-hack isolation before Step 1.
- **Prometheus `/metrics` Inspector:** Open live Prometheus 0.0.4 metrics directly in an editor buffer.
- **Embedded Mission Control Webview & Live Status Bar:** Real-time GPU efficiency and automatic `THROTTLE` / `ROLLBACK` status-bar alerts.

## Requirements

Install the 5.3 MB Rust binary and Python SDK from [github.com/Rahulchaube1/Kestrel](https://github.com/Rahulchaube1/Kestrel) (Research Paper DOI: `10.5281/zenodo.24802662`):

```bash
curl -fsSL https://raw.githubusercontent.com/Rahulchaube1/Kestrel/main/install.sh | sh
pip install kestrel-rl
```

## Commands

- `Kestrel: Run Zero-Collapse Pre-Flight Audit`
- `Kestrel: Run Pre-Flight Audit on Hugging Face Model...`
- `Kestrel: Export Mixed-Precision Rollout YAML (FP8/NVFP4)`
- `Kestrel: Inspect Live Prometheus /metrics`
- `Kestrel: Open Mission Control Dashboard`
- `Kestrel: Start Runtime Daemon`
- `Kestrel: Stop Runtime Daemon`
- `Kestrel: Benchmark CoW Sandboxes`
- `Kestrel: Initialize kestrel.yaml`
- `Kestrel: Refresh Live Telemetry`
