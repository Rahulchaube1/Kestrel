"""Unified `kestrel preflight` Zero-Collapse Gate.

Combines all three pre-training checks into one sub-2-minute automated gate:
  1. Loss-Mask X-Ray (TBDL detector)
  2. Per-Layer Training-Inference Mismatch Compiler (BF16 vs FP8/FP4/INT8)
  3. Anti-Reward-Hack Sandbox Security Audit
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kestrel.preflight.loss_mask_xray import (
    BuiltInChatTokenizer,
    ChatTemplateAdapter,
    LossMaskAuditReport,
    LossMaskXRay,
)
from kestrel.preflight.mismatch_compiler import (
    LayerCalibrationSpec,
    MixedPrecisionPlan,
    PerLayerMismatchCompiler,
    PrecisionFormat,
)
from kestrel.preflight.reward_hack_guard import RewardHackAuditReport, RewardHackGuard
from kestrel.sandbox.engine import IsolationPolicy, SandboxEngine


@dataclass
class PreflightReport:
    passed: bool
    duration_secs: float
    loss_mask: LossMaskAuditReport
    mismatch_plan: MixedPrecisionPlan
    security: RewardHackAuditReport | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "duration_secs": round(self.duration_secs, 3),
            "loss_mask": self.loss_mask.to_dict(),
            "mismatch_plan": self.mismatch_plan.to_dict(),
            "security": self.security.to_dict() if self.security else None,
        }


def run_preflight(
    *,
    template_preset: str = "chatml",
    tokenizer: ChatTemplateAdapter | None = None,
    mask_fn: Callable[[Sequence[dict[str, str]]], tuple[Sequence[int], Sequence[int]]] | None = None,
    trajectories: Sequence[Sequence[dict[str, str]]] | None = None,
    target_precision: PrecisionFormat | str = PrecisionFormat.NVFP4,
    kl_budget: float = 0.005,
    calibration_layers: list[LayerCalibrationSpec] | None = None,
    run_security_audit: bool = True,
    sandbox_engine: SandboxEngine | None = None,
    source_dir: str | Path | None = None,
    hidden_tests_dir: str | Path | None = None,
    policy: IsolationPolicy | None = None,
) -> PreflightReport:
    """Execute Kestrel's complete Zero-Collapse Pre-Flight Audit before spending GPU compute."""
    t0 = time.perf_counter()

    # 1. Loss-Mask X-Ray
    tok = tokenizer or BuiltInChatTokenizer(template_preset)
    xray = LossMaskXRay(tok)
    loss_report = xray.audit(mask_fn=mask_fn, trajectories=trajectories)

    # 2. Per-Layer Training–Inference Mismatch Compiler
    fmt = (
        target_precision
        if isinstance(target_precision, PrecisionFormat)
        else PrecisionFormat(target_precision)
    )
    compiler = PerLayerMismatchCompiler(target_format=fmt, kl_budget=kl_budget)
    mp_plan = compiler.compile(layers=calibration_layers)

    # 3. Anti-Reward-Hack Sandbox Security Audit
    sec_report: RewardHackAuditReport | None = None
    if run_security_audit:
        guard = RewardHackGuard()
        if sandbox_engine is not None:
            sec_report = guard.audit(
                sandbox_engine,
                source_dir=source_dir,
                hidden_tests_dir=hidden_tests_dir,
                policy=policy,
            )
        else:
            with SandboxEngine() as eng:
                sec_report = guard.audit(
                    eng,
                    source_dir=source_dir,
                    hidden_tests_dir=hidden_tests_dir,
                    policy=policy,
                )

    passed = (
        loss_report.passed
        and mp_plan.passed
        and (sec_report.passed if sec_report is not None else True)
    )
    return PreflightReport(
        passed=passed,
        duration_secs=time.perf_counter() - t0,
        loss_mask=loss_report,
        mismatch_plan=mp_plan,
        security=sec_report,
    )
