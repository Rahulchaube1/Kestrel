"""Live Zero-Collapse Safety Shield — Real-Time Drift Detection, Auto-Throttle & Rollback.

Continuously tracks step-level RL health invariants:
  - Trainer-vs-Rollout KL divergence (Schulman k3 unbiased estimator from token logprobs)
  - Policy entropy collapse & entropy explosion
  - Reward variance collapse (GRPO zero-variance dead groups -> TBDL)
  - Gradient norm spikes & importance-ratio clipping saturation
  - Periodic Brownfield Canary Guard regression probes

Automatically throttles hyperparameters (LR, KL beta, async staleness) on warnings
and rolls back to the last verified checkpoint on severe collapse or canary regression.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np

from kestrel.client import KestrelClient
from kestrel.guardian.canary import BrownfieldCanaryGuard, CanaryEvalResult


class HealthStatus(str, Enum):
    HEALTHY = "HEALTHY"
    WARNING = "WARNING"
    THROTTLE = "THROTTLE"
    ROLLBACK_REQUIRED = "ROLLBACK_REQUIRED"


@dataclass
class GuardianThresholds:
    max_kl_warn: float = 0.025
    max_kl_rollback: float = 0.08
    min_entropy: float = 0.08
    max_entropy: float = 4.5
    entropy_drop_warn_ratio: float = 0.45
    max_zero_var_group_ratio: float = 0.85
    max_grad_norm: float = 15.0
    max_clip_fraction: float = 0.35
    canary_every_n_steps: int = 25


@dataclass
class VerifiedCheckpoint:
    step: int
    path: str
    kl_train_rollout: float
    entropy: float
    reward_mean: float
    canary_score: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ThrottleDirective:
    lr_multiplier: float = 1.0
    kl_beta_multiplier: float = 1.0
    max_async_staleness: int | None = None
    reason: str = ""


@dataclass
class GuardianDecision:
    step: int
    status: HealthStatus
    kl_train_rollout: float
    entropy: float
    reward_mean: float
    reward_std: float
    zero_var_group_ratio: float
    grad_norm: float | None
    clip_fraction: float | None
    canary: CanaryEvalResult | None
    reasons: list[str] = field(default_factory=list)
    throttle: ThrottleDirective | None = None
    rolled_back_to: VerifiedCheckpoint | None = None

    def to_daemon_payload(self) -> dict[str, Any]:
        action: str | None = None
        if self.rolled_back_to is not None:
            action = f"ROLLBACK -> step {self.rolled_back_to.step} ({self.rolled_back_to.path})"
        elif self.throttle is not None:
            action = f"THROTTLE lr×{self.throttle.lr_multiplier:.2f}, beta×{self.throttle.kl_beta_multiplier:.2f}"
        return {
            "step": self.step,
            "status": self.status.value,
            "kl_train_rollout": round(self.kl_train_rollout, 6),
            "entropy": round(self.entropy, 6),
            "reward_mean": round(self.reward_mean, 6),
            "reward_std": round(self.reward_std, 6),
            "canary_score": self.canary.aggregate_score if self.canary else None,
            "action_taken": action,
            "timestamp_ms": int(time.time() * 1000),
        }


def compute_schulman_k3_kl(
    trainer_logprobs: Sequence[float] | np.ndarray,
    rollout_logprobs: Sequence[float] | np.ndarray,
) -> float:
    """Compute unbiased Schulman k3 KL estimator: E[(r - 1) - log(r)] where r = pi_rollout / pi_train."""
    lp_t = np.asarray(trainer_logprobs, dtype=np.float64)
    lp_r = np.asarray(rollout_logprobs, dtype=np.float64)
    if lp_t.size == 0 or lp_r.size == 0:
        return 0.0
    log_ratio = np.clip(lp_r - lp_t, -20.0, 20.0)
    ratio = np.exp(log_ratio)
    k3 = (ratio - 1.0) - log_ratio
    return float(np.mean(np.maximum(k3, 0.0)))


class LiveGuardian:
    """Zero-Collapse Live Safety Shield with automatic throttling and checkpoint rollback."""

    def __init__(
        self,
        thresholds: GuardianThresholds | None = None,
        *,
        canary_guard: BrownfieldCanaryGuard | None = None,
        rollback_callback: Callable[[VerifiedCheckpoint], None] | None = None,
        daemon_client: KestrelClient | None = None,
    ) -> None:
        self.thresholds = thresholds or GuardianThresholds()
        self.canary_guard = canary_guard or BrownfieldCanaryGuard()
        self.rollback_callback = rollback_callback
        self.daemon_client = daemon_client
        self.verified_checkpoints: list[VerifiedCheckpoint] = []
        self.history: list[GuardianDecision] = []
        self._baseline_entropy: float | None = None
        self._consecutive_dead_steps = 0

    def register_checkpoint(
        self,
        step: int,
        path: str,
        *,
        kl_train_rollout: float = 0.0,
        entropy: float = 1.0,
        reward_mean: float = 0.0,
        canary_score: float | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> VerifiedCheckpoint:
        ckpt = VerifiedCheckpoint(
            step=step,
            path=path,
            kl_train_rollout=kl_train_rollout,
            entropy=entropy,
            reward_mean=reward_mean,
            canary_score=canary_score,
            metadata=metadata or {},
        )
        self.verified_checkpoints.append(ckpt)
        return ckpt

    @property
    def last_verified_checkpoint(self) -> VerifiedCheckpoint | None:
        return self.verified_checkpoints[-1] if self.verified_checkpoints else None

    def observe_step(
        self,
        step: int,
        *,
        rewards: Sequence[float] | np.ndarray,
        entropy: float,
        kl_train_rollout: float | None = None,
        trainer_logprobs: Sequence[float] | np.ndarray | None = None,
        rollout_logprobs: Sequence[float] | np.ndarray | None = None,
        group_rewards: Sequence[Sequence[float]] | None = None,
        grad_norm: float | None = None,
        clip_fraction: float | None = None,
        canary_generate_fn: Callable[[str], str] | None = None,
        checkpoint_path: str | None = None,
    ) -> GuardianDecision:
        """Observe one RL step, detect collapse/TBDL signals, and trigger throttle or rollback."""
        rew = np.asarray(rewards, dtype=np.float64)
        rew_mean = float(np.mean(rew)) if rew.size > 0 else 0.0
        rew_std = float(np.std(rew)) if rew.size > 0 else 0.0

        # Compute exact KL from raw logprobs if provided
        if kl_train_rollout is None:
            if trainer_logprobs is not None and rollout_logprobs is not None:
                kl = compute_schulman_k3_kl(trainer_logprobs, rollout_logprobs)
            else:
                kl = 0.0
        else:
            kl = float(kl_train_rollout)

        # Compute fraction of GRPO groups with zero reward variance (all 0s or all 1s -> zero advantage!)
        if group_rewards:
            dead = sum(1 for g in group_rewards if len(g) > 1 and float(np.std(g)) < 1e-8)
            zero_var_ratio = dead / len(group_rewards)
        else:
            zero_var_ratio = 1.0 if (rew.size > 1 and rew_std < 1e-8) else 0.0

        if self._baseline_entropy is None and entropy > 0:
            self._baseline_entropy = float(entropy)

        # Evaluate Brownfield Canary Guard on schedule (and at Step 0 baseline)
        canary_res: CanaryEvalResult | None = None
        if canary_generate_fn is not None and (
            step == 0
            or self.canary_guard.baseline_score is None
            or (step % max(self.thresholds.canary_every_n_steps, 1) == 0)
        ):
            canary_res = self.canary_guard.evaluate(step, canary_generate_fn)

        th = self.thresholds
        reasons: list[str] = []
        severity = 0  # 0=HEALTHY, 1=WARNING, 2=THROTTLE, 3=ROLLBACK_REQUIRED

        # 1. NaN / Inf guard
        if not np.isfinite(kl) or not np.isfinite(entropy) or (grad_norm is not None and not np.isfinite(grad_norm)):
            reasons.append("Non-finite NaN/Inf detected in KL, entropy, or gradient norm.")
            severity = 3

        # 2. Trainer–Rollout KL mismatch spike
        if kl >= th.max_kl_rollback:
            reasons.append(f"Severe trainer–rollout KL gap spike: {kl:.5f} >= {th.max_kl_rollback:.5f}")
            severity = max(severity, 3)
        elif kl >= th.max_kl_warn:
            reasons.append(f"Elevated trainer–rollout KL gap: {kl:.5f} >= {th.max_kl_warn:.5f}")
            severity = max(severity, 2)

        # 3. Entropy collapse or explosion
        if entropy <= th.min_entropy:
            reasons.append(f"Policy entropy collapsed: {entropy:.4f} <= {th.min_entropy:.4f}")
            severity = max(severity, 3)
        elif entropy >= th.max_entropy:
            reasons.append(f"Policy entropy exploded: {entropy:.4f} >= {th.max_entropy:.4f}")
            severity = max(severity, 3)
        elif self._baseline_entropy and entropy < self._baseline_entropy * th.entropy_drop_warn_ratio:
            reasons.append(
                f"Rapid entropy drop: {entropy:.4f} (< {th.entropy_drop_warn_ratio:.0%} of baseline {self._baseline_entropy:.4f})"
            )
            severity = max(severity, 2)

        # 4. GRPO zero-variance dead groups (silent TBDL)
        if zero_var_ratio >= th.max_zero_var_group_ratio:
            self._consecutive_dead_steps += 1
            reasons.append(
                f"GRPO dead-group ratio {zero_var_ratio:.0%} (consecutive={self._consecutive_dead_steps})"
            )
            severity = max(severity, 2 if self._consecutive_dead_steps >= 3 else 1)
        else:
            self._consecutive_dead_steps = 0

        # 5. Gradient norm & PPO/GRPO clipping saturation
        if grad_norm is not None and grad_norm >= th.max_grad_norm:
            reasons.append(f"Gradient norm spike: {grad_norm:.2f} >= {th.max_grad_norm:.2f}")
            severity = max(severity, 2)
        if clip_fraction is not None and clip_fraction >= th.max_clip_fraction:
            reasons.append(f"Importance ratio clipping saturation: {clip_fraction:.2%} >= {th.max_clip_fraction:.2%}")
            severity = max(severity, 2)

        # 6. Brownfield Canary regression
        if canary_res is not None and canary_res.regressed:
            reasons.append(
                f"Brownfield Canary regression: score={canary_res.aggregate_score:.2%} "
                f"(delta={canary_res.delta_vs_baseline:+.2%}, failed={canary_res.failing_probes})"
            )
            severity = max(severity, 3)

        status_map = {
            0: HealthStatus.HEALTHY,
            1: HealthStatus.WARNING,
            2: HealthStatus.THROTTLE,
            3: HealthStatus.ROLLBACK_REQUIRED,
        }
        status = status_map[severity]

        throttle: ThrottleDirective | None = None
        rolled_back: VerifiedCheckpoint | None = None

        if status == HealthStatus.HEALTHY and checkpoint_path:
            self.register_checkpoint(
                step=step,
                path=checkpoint_path,
                kl_train_rollout=kl,
                entropy=entropy,
                reward_mean=rew_mean,
                canary_score=canary_res.aggregate_score if canary_res else None,
            )
        elif status == HealthStatus.THROTTLE:
            throttle = ThrottleDirective(
                lr_multiplier=0.5,
                kl_beta_multiplier=1.5,
                max_async_staleness=1,
                reason="; ".join(reasons),
            )
        elif status == HealthStatus.ROLLBACK_REQUIRED:
            target = self.last_verified_checkpoint
            if target is not None:
                rolled_back = target
                if self.rollback_callback is not None:
                    self.rollback_callback(target)
            throttle = ThrottleDirective(
                lr_multiplier=0.5,
                kl_beta_multiplier=2.0,
                max_async_staleness=1,
                reason="Post-rollback stabilization: " + "; ".join(reasons),
            )

        decision = GuardianDecision(
            step=step,
            status=status,
            kl_train_rollout=kl,
            entropy=entropy,
            reward_mean=rew_mean,
            reward_std=rew_std,
            zero_var_group_ratio=zero_var_ratio,
            grad_norm=grad_norm,
            clip_fraction=clip_fraction,
            canary=canary_res,
            reasons=reasons,
            throttle=throttle,
            rolled_back_to=rolled_back,
        )
        self.history.append(decision)

        # Stream to live Rust daemon dashboard if connected
        if self.daemon_client is not None:
            try:
                self.daemon_client.push_guardian_step(decision.to_daemon_payload())
            except Exception:
                pass

        return decision
