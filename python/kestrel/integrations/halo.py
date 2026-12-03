"""10-line drop-in runtime hook for Halo, FSDP2, and TorchTitan RL post-training loops."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import yaml

from kestrel.client import KestrelClient
from kestrel.guardian.monitor import (
    GuardianDecision,
    GuardianThresholds,
    LiveGuardian,
    VerifiedCheckpoint,
)
from kestrel.loop.profiler import StageProfiler
from kestrel.preflight.audit import PreflightReport, run_preflight
from kestrel.preflight.mismatch_compiler import PrecisionFormat
from kestrel.sandbox.engine import SandboxEngine


class KestrelHaloRuntime:
    """Universal 10-line drop-in runtime multiplying Halo / FSDP2 / TorchTitan trainers.

    Provides:
      - Pre-flight gate (`preflight_or_raise`) compiling verified BF16/FP8/FP4 rollout configs
      - Sub-10ms CoW `SandboxEngine`
      - 5-stage live bottleneck profiling (`stage("trainer")`, `stage("weight_sync")`, ...)
      - Live Zero-Collapse Guardian with automatic optimizer throttling & checkpoint rollback
    """

    def __init__(
        self,
        *,
        daemon_url: str | None = None,
        data_dir: str | Path | None = None,
        thresholds: GuardianThresholds | None = None,
        rollback_callback: Callable[[VerifiedCheckpoint], None] | None = None,
    ) -> None:
        self.client = KestrelClient(base_url=daemon_url, data_dir=data_dir)
        self.sandbox = SandboxEngine(client=self.client)
        self.profiler = StageProfiler(client=self.client)
        self.guardian = LiveGuardian(
            thresholds=thresholds,
            rollback_callback=rollback_callback,
            daemon_client=self.client,
        )
        self.last_preflight: PreflightReport | None = None

    def preflight_or_raise(
        self,
        *,
        template_preset: str = "chatml",
        mask_fn: Any = None,
        target_precision: PrecisionFormat | str = PrecisionFormat.NVFP4,
        kl_budget: float = 0.005,
        source_dir: str | Path | None = None,
        hidden_tests_dir: str | Path | None = None,
    ) -> PreflightReport:
        """Run the full Zero-Collapse Pre-Flight gate before Step 1; raises if critical bugs exist."""
        report = run_preflight(
            template_preset=template_preset,
            mask_fn=mask_fn,
            target_precision=target_precision,
            kl_budget=kl_budget,
            run_security_audit=True,
            sandbox_engine=self.sandbox,
            source_dir=source_dir,
            hidden_tests_dir=hidden_tests_dir,
        )
        self.last_preflight = report
        if not report.passed:
            issues = [v.code for v in report.loss_mask.violations]
            if not report.mismatch_plan.passed:
                issues.append(
                    f"KL_BUDGET_EXCEEDED({report.mismatch_plan.compiled_total_kl:.5f}>{kl_budget})"
                )
            if report.security and not report.security.passed:
                issues.extend(f"SEC_FAIL:{p.name}" for p in report.security.probes if not p.passed)
            raise RuntimeError(f"Kestrel Pre-Flight Gate BLOCKED training start: {issues}")
        return report

    def export_rollout_precision_yaml(self, out_path: str | Path) -> Path:
        """Write compiled Halo/vLLM/SGLang mixed-precision rollout config to YAML."""
        if self.last_preflight is None:
            raise RuntimeError("Run `preflight_or_raise()` before exporting mixed-precision config.")
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            yaml.safe_dump(self.last_preflight.mismatch_plan.to_dict(), sort_keys=False),
            encoding="utf-8",
        )
        return p

    @contextmanager
    def stage(self, name: str, *, step: int | None = None) -> Iterator[None]:
        with self.profiler.stage(name, step=step):
            yield

    def guard_step(
        self,
        step: int,
        *,
        rewards: Sequence[float],
        entropy: float,
        trainer_logprobs: Sequence[float] | None = None,
        rollout_logprobs: Sequence[float] | None = None,
        kl_train_rollout: float | None = None,
        group_rewards: Sequence[Sequence[float]] | None = None,
        grad_norm: float | None = None,
        optimizer: Any = None,
        checkpoint_path: str | None = None,
        canary_generate_fn: Callable[[str], str] | None = None,
    ) -> GuardianDecision:
        """Observe one Halo/FSDP2 RL step and auto-throttle optimizer or trigger rollback."""
        decision = self.guardian.observe_step(
            step=step,
            rewards=rewards,
            entropy=entropy,
            kl_train_rollout=kl_train_rollout,
            trainer_logprobs=trainer_logprobs,
            rollout_logprobs=rollout_logprobs,
            group_rewards=group_rewards,
            grad_norm=grad_norm,
            checkpoint_path=checkpoint_path,
            canary_generate_fn=canary_generate_fn,
        )
        if decision.throttle is not None and optimizer is not None:
            for pg in getattr(optimizer, "param_groups", []):
                if "lr" in pg:
                    pg["lr"] *= decision.throttle.lr_multiplier
        return decision

    def bottleneck_report(self) -> dict[str, Any]:
        return self.profiler.report()

    def close(self) -> None:
        self.client.close()

    def __enter__(self) -> KestrelHaloRuntime:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
