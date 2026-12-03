# Contributing to Kestrel

Thank you for helping make Agentic Post-Training 100× faster, lighter, and mathematically safer!

## Architecture Overview

Kestrel is structured as a minimal Rust workspace paired with a zero-bloat Python SDK:

- `crates/kestrel-protocol` — Shared wire & telemetry schemas
- `crates/kestrel-sandbox` — CoW Snapshot-Fork Engine (Linux OverlayFS + Namespaces + Seccomp-BPF + Firecracker)
- `crates/kestrel-profiler` — 5-Stage Live Bottleneck Profiler & Closed-Loop Auto-Tuner
- `crates/kestrel-router` — Zero-GIL Radix Prefix-Tree Session Router, Elastic Worker Pool & Straggler Killer
- `crates/kestrel-cli` — Single ~5 MB `kestrel` binary with embedded Mission Control dashboard
- `python/kestrel` — `kestrel-rl` Python SDK (`sandbox`, `preflight`, `guardian`, `loop`, `integrations`)

## Local Development Setup

```bash
# 1. Build the Rust core binary
cargo build --release --bin kestrel

# 2. Create Python environment and install in editable mode
uv venv .venv
uv pip install --python .venv/bin/python -e ".[dev]"

# 3. Run full test suite (Rust + Python + kernel E2E)
make test

# 4. Run linters (clippy + ruff)
make lint
```

## Pull Request Checklist

1. `cargo test --workspace` passes with zero warnings.
2. `cargo clippy --workspace --all-targets -- -D warnings` passes cleanly.
3. `pytest -v` passes all sandbox, preflight, guardian, router, and integration tests.
4. `ruff check python tests benchmarks examples` passes cleanly.
5. Benchmarks reflect real measured numbers if you modify hot paths.
