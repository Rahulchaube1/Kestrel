"""Tests for Kestrel's Zero-Collapse Pre-Flight Audit (Loss-Mask X-Ray, Mismatch Compiler, RewardHackGuard)."""

from __future__ import annotations

import numpy as np
import pytest

from kestrel.preflight import (
    IGNORE_INDEX,
    BuiltInChatTokenizer,
    LossMaskXRay,
    PerLayerMismatchCompiler,
    PrecisionFormat,
    build_reference_assistant_only_mask,
    compute_distribution_mismatch,
    quantize_dequantize,
    run_preflight,
)


@pytest.mark.parametrize("preset", ["chatml", "qwen3", "llama3", "deepseek"])
def test_reference_mask_passes_zero_leakage_across_templates(preset: str) -> None:
    tok = BuiltInChatTokenizer(preset)
    xray = LossMaskXRay(tok)
    rep = xray.audit()
    assert rep.passed, f"Expected clean pass for {preset}, got violations: {rep.violations}"
    assert rep.system_leak_pct == 0.0
    assert rep.user_leak_pct == 0.0
    assert rep.tool_leak_pct == 0.0
    assert rep.assistant_coverage_pct == 100.0
    assert rep.eos_coverage_pct == 100.0


def test_detects_tool_output_leakage_tbdl() -> None:
    tok = BuiltInChatTokenizer("chatml")

    def buggy_tool_leak_mask(messages):
        # Bug: developer forgot to mask `tool` role tokens!
        out_ids, out_labels = [], []
        for msg in messages:
            h, b, f = tok.format_message(msg["role"], msg["content"])
            h_i, b_i, f_i = tok.encode(h), tok.encode(b), tok.encode(f)
            out_ids.extend(h_i + b_i + f_i)
            if msg["role"] in ("assistant", "tool"):
                out_labels.extend([IGNORE_INDEX] * len(h_i) + b_i + f_i)
            else:
                out_labels.extend([IGNORE_INDEX] * (len(h_i) + len(b_i) + len(f_i)))
        return out_ids, out_labels

    rep = LossMaskXRay(tok).audit(mask_fn=buggy_tool_leak_mask)
    assert not rep.passed
    assert rep.tool_leak_pct > 50.0
    codes = {v.code for v in rep.violations}
    assert "TOOL_OUTPUT_LEAKAGE" in codes


def test_detects_missing_eos_zero_grad_and_shifted_labels() -> None:
    tok = BuiltInChatTokenizer("chatml")

    # Bug 1: EOS accidentally masked as -100
    def buggy_masked_eos(messages):
        ids, labels = build_reference_assistant_only_mask(messages, tok)
        eos_id = tok.encode(tok.eos_token)[0]
        labels = [IGNORE_INDEX if t == eos_id else lbl for t, lbl in zip(ids, labels, strict=True)]
        return ids, labels

    r1 = LossMaskXRay(tok).audit(mask_fn=buggy_masked_eos)
    assert not r1.passed
    assert r1.eos_coverage_pct == 0.0
    assert "MISSING_EOS_IN_LOSS" in {v.code for v in r1.violations}

    # Bug 2: Zero assistant gradient (100% masked)
    def buggy_all_masked(messages):
        ids, _ = build_reference_assistant_only_mask(messages, tok)
        return ids, [IGNORE_INDEX] * len(ids)

    r2 = LossMaskXRay(tok).audit(mask_fn=buggy_all_masked)
    assert not r2.passed
    assert "ZERO_ASSISTANT_GRADIENT" in {v.code for v in r2.violations}

    # Bug 3: Pre-shifted labels (common causal LM bug)
    def buggy_preshifted(messages):
        ids, labels = build_reference_assistant_only_mask(messages, tok)
        shifted = labels[1:] + [IGNORE_INDEX]
        return ids, shifted

    r3 = LossMaskXRay(tok).audit(mask_fn=buggy_preshifted)
    assert not r3.passed
    assert "CORRUPT_LABEL_TOKEN_SHIFT" in {v.code for v in r3.violations}


def test_detects_bpe_boundary_merge_retokenization_drift() -> None:
    tok = BuiltInChatTokenizer("chatml", simulate_bpe_boundary_merge=True)
    rep = LossMaskXRay(tok).audit()
    assert not rep.passed
    assert rep.boundary_drift_trajectories >= 1
    assert "RETOKENIZATION_BOUNDARY_DRIFT" in {v.code for v in rep.violations}


def test_per_layer_mismatch_compiler_pinpoints_outliers_and_meets_kl_budget() -> None:
    compiler = PerLayerMismatchCompiler(target_format=PrecisionFormat.FP8_E4M3, kl_budget=0.005)
    plan = compiler.compile()
    assert plan.passed
    assert plan.baseline_uniform_kl > plan.kl_budget
    assert plan.compiled_total_kl <= plan.kl_budget
    assert "model.layers.0.self_attn.kv_cache" in plan.outlier_layers
    assert "lm_head" in plan.outlier_layers
    assert plan.estimated_speedup_vs_bf16 > 1.2
    assert plan.vllm_config["enable_prefix_caching"] is True
    assert "layer_precision_overrides" in plan.sglang_config


def test_quantize_dequantize_and_live_logprob_audit() -> None:
    rng = np.random.default_rng(7)
    logits = rng.normal(0.0, 2.0, size=(32, 128)).astype(np.float32)
    bf16 = quantize_dequantize(logits, PrecisionFormat.BF16)
    fp8 = quantize_dequantize(logits, PrecisionFormat.FP8_E4M3)
    fp4 = quantize_dequantize(logits, PrecisionFormat.NVFP4)

    m_bf16 = compute_distribution_mismatch(logits, bf16)
    m_fp8 = compute_distribution_mismatch(logits, fp8)
    m_fp4 = compute_distribution_mismatch(logits, fp4)
    # Tighter precision must strictly yield lower KL divergence
    assert m_bf16["kl_mean"] < m_fp8["kl_mean"] < m_fp4["kl_mean"]

    live = PerLayerMismatchCompiler.audit_live_logprobs(logits, fp8, kl_budget=0.05)
    assert live["passed"]


def test_full_preflight_gate_end_to_end() -> None:
    report = run_preflight(
        template_preset="qwen3",
        target_precision=PrecisionFormat.FP8_E4M3,
        kl_budget=0.005,
        run_security_audit=True,
    )
    assert report.passed
    assert report.security is not None
    assert report.security.passed
    assert len(report.security.probes) == 6
