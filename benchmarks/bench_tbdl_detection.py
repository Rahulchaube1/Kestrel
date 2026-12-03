#!/usr/bin/env python3
"""Reproducible Benchmark 2: 100% Detection of Silent TBDL, Quantization Drift & Reward-Hack Bugs."""

from __future__ import annotations

import json
import time

from rich.console import Console
from rich.table import Table

from kestrel import SandboxEngine
from kestrel.preflight import (
    IGNORE_INDEX,
    BuiltInChatTokenizer,
    LossMaskXRay,
    PerLayerMismatchCompiler,
    PrecisionFormat,
    RewardHackGuard,
    build_reference_assistant_only_mask,
)

console = Console()


def run_benchmark() -> dict:
    t0 = time.perf_counter()
    tok = BuiltInChatTokenizer("chatml")
    xray = LossMaskXRay(tok)
    results: list[dict] = []

    def _record(name: str, category: str, caught: bool, detail: str, ms: float) -> None:
        results.append(
            {
                "bug": name,
                "category": category,
                "caught": caught,
                "detail": detail,
                "time_ms": round(ms, 2),
            }
        )

    # 1. Tool-output leakage into policy loss (classic Agentic TBDL #1)
    def bug_tool_leak(messages):
        ids, labels = [], []
        for m in messages:
            h, b, f = tok.format_message(m["role"], m["content"])
            hi, bi, fi = tok.encode(h), tok.encode(b), tok.encode(f)
            ids.extend(hi + bi + fi)
            if m["role"] in ("assistant", "tool"):
                labels.extend([IGNORE_INDEX] * len(hi) + bi + fi)
            else:
                labels.extend([IGNORE_INDEX] * (len(hi) + len(bi) + len(fi)))
        return ids, labels

    ts = time.perf_counter()
    r = xray.audit(mask_fn=bug_tool_leak)
    _record("Tool-output tokens unmasked in loss", "Loss-Mask TBDL", not r.passed and r.tool_leak_pct > 0, f"tool_leak={r.tool_leak_pct:.1f}%", (time.perf_counter() - ts) * 1000)

    # 2. System prompt leakage
    def bug_system_leak(messages):
        ids, labels = build_reference_assistant_only_mask(messages, tok)
        labels[:5] = ids[:5]
        return ids, labels

    ts = time.perf_counter()
    r = xray.audit(mask_fn=bug_system_leak)
    _record("System prompt tokens unmasked", "Loss-Mask TBDL", not r.passed and r.system_leak_pct > 0, f"system_leak={r.system_leak_pct:.1f}%", (time.perf_counter() - ts) * 1000)

    # 3. User prompt leakage
    def bug_user_leak(messages):
        ids, labels = [], []
        for m in messages:
            h, b, f = tok.format_message(m["role"], m["content"])
            hi, bi, fi = tok.encode(h), tok.encode(b), tok.encode(f)
            ids.extend(hi + bi + fi)
            if m["role"] in ("assistant", "user"):
                labels.extend([IGNORE_INDEX] * len(hi) + bi + fi)
            else:
                labels.extend([IGNORE_INDEX] * (len(hi) + len(bi) + len(fi)))
        return ids, labels

    ts = time.perf_counter()
    r = xray.audit(mask_fn=bug_user_leak)
    _record("User prompt tokens unmasked", "Loss-Mask TBDL", not r.passed and r.user_leak_pct > 0, f"user_leak={r.user_leak_pct:.1f}%", (time.perf_counter() - ts) * 1000)

    # 4. Masked EOS stop token (causes infinite-generation collapse)
    def bug_masked_eos(messages):
        ids, labels = build_reference_assistant_only_mask(messages, tok)
        eos_id = tok.encode(tok.eos_token)[0]
        return ids, [IGNORE_INDEX if t == eos_id else lbl for t, lbl in zip(ids, labels, strict=True)]

    ts = time.perf_counter()
    r = xray.audit(mask_fn=bug_masked_eos)
    _record("Turn-ending EOS token accidentally masked", "Loss-Mask TBDL", not r.passed and r.eos_coverage_pct == 0, f"eos_cov={r.eos_coverage_pct:.1f}%", (time.perf_counter() - ts) * 1000)

    # 5. Zero assistant gradient (template mismatch -> 100% -100)
    ts = time.perf_counter()
    r = xray.audit(mask_fn=lambda m: (build_reference_assistant_only_mask(m, tok)[0], [IGNORE_INDEX] * len(build_reference_assistant_only_mask(m, tok)[0])))
    _record("Zero active assistant gradient tokens", "Loss-Mask TBDL", not r.passed and r.active_loss_tokens == 0, "active_tokens=0", (time.perf_counter() - ts) * 1000)

    # 6. Pre-shifted causal labels (double-shift bug)
    def bug_double_shift(messages):
        ids, labels = build_reference_assistant_only_mask(messages, tok)
        return ids, labels[1:] + [IGNORE_INDEX]

    ts = time.perf_counter()
    r = xray.audit(mask_fn=bug_double_shift)
    _record("Pre-shifted causal LM labels (off-by-1)", "Loss-Mask TBDL", not r.passed and any(v.code == "CORRUPT_LABEL_TOKEN_SHIFT" for v in r.violations), "CORRUPT_LABEL_TOKEN_SHIFT", (time.perf_counter() - ts) * 1000)

    # 7. BPE cross-turn boundary retokenization drift
    ts = time.perf_counter()
    tok_merge = BuiltInChatTokenizer("chatml", simulate_bpe_boundary_merge=True)
    r = LossMaskXRay(tok_merge).audit()
    _record("BPE cross-turn retokenization merge drift", "Loss-Mask TBDL", not r.passed and r.boundary_drift_trajectories > 0, f"drifted={r.boundary_drift_trajectories}", (time.perf_counter() - ts) * 1000)

    # 8. Uncalibrated uniform FP8/NVFP4 Layer-0 KV outlier mismatch
    ts = time.perf_counter()
    plan = PerLayerMismatchCompiler(target_format=PrecisionFormat.FP8_E4M3, kl_budget=0.005).compile()
    caught_kv = plan.baseline_uniform_kl > plan.kl_budget and "model.layers.0.self_attn.kv_cache" in plan.outlier_layers and plan.passed
    _record("Layer-0 KV & lm_head FP8 mismatch spike", "Train-Infer KL", caught_kv, f"KL {plan.baseline_uniform_kl:.4f} -> {plan.compiled_total_kl:.4f}", (time.perf_counter() - ts) * 1000)

    # 9 & 10. Adversarial reward-hacking probes inside real Linux kernel sandbox
    ts = time.perf_counter()
    with SandboxEngine() as eng:
        sec = RewardHackGuard().audit(eng)
    sec_ms = (time.perf_counter() - ts) * 1000
    ro_probe = next(p for p in sec.probes if p.name == "hidden_tests_immutable_readonly")
    sec_probe = next(p for p in sec.probes if p.name == "seccomp_bpf_blocks_escape_syscalls")
    _record("Agent overwrites hidden unit test file", "Reward Hack", ro_probe.passed, ro_probe.enforced_by, sec_ms / 2)
    _record("Agent invokes escape syscall (unshare)", "Sandbox Escape", sec_probe.passed, sec_probe.enforced_by, sec_ms / 2)

    total_ms = (time.perf_counter() - t0) * 1000.0
    caught_count = sum(1 for x in results if x["caught"])

    table = Table(
        title=f"Kestrel Zero-Collapse Bug Detection Benchmark ({caught_count}/{len(results)} caught in {total_ms:.0f} ms)",
        border_style="green",
    )
    table.add_column("#", justify="right")
    table.add_column("Synthetic Failure Mode")
    table.add_column("Category")
    table.add_column("Caught?", justify="center")
    table.add_column("Evidence")
    table.add_column("Time", justify="right")

    for i, row in enumerate(results, 1):
        table.add_row(
            str(i),
            row["bug"],
            row["category"],
            "[bold green]CAUGHT[/bold green]" if row["caught"] else "[bold red]MISSED[/bold red]",
            row["detail"],
            f"{row['time_ms']:.1f} ms",
        )
    console.print(table)
    return {
        "caught": caught_count,
        "total": len(results),
        "detection_rate_pct": round(100.0 * caught_count / len(results), 2),
        "total_time_ms": round(total_ms, 2),
        "cases": results,
    }


if __name__ == "__main__":
    summary = run_benchmark()
    print(json.dumps(summary, indent=2))
