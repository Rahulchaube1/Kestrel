"""Frontier Training-Inference Mismatch (TIM) & Off-Policy RL Stabilizers.

Implements production 2026 off-policy RL stabilization algorithms that pair with
Kestrel's Pre-Flight Per-Layer Mismatch Compiler and LiveGuardian:

1. Token-level & Sequence-level Truncated Importance Sampling (Token-TIS / Seq-TIS)
   for bounding BF16-trainer vs. FP8/NVFP4-rollout importance ratios.
2. IcePop / Masked Importance Sampling (MIS) to zero gradient contributions on
   divergent outlier tokens or MoE routing mismatches.
3. DAPO / Dr.GRPO group advantage computation with zero-variance dead-group filtering.
4. Score-Centering off-policy drift cancellation orthogonal to IS weighting.

Zero required GPU dependencies (pure NumPy core with automatic PyTorch Tensor
pass-through when ``torch`` is installed).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from kestrel.guardian.monitor import compute_schulman_k3_kl


@dataclass(frozen=True)
class TISResult:
    """Result of Token-level or Sequence-level Truncated Importance Sampling."""

    weights: np.ndarray
    raw_ratios: np.ndarray
    truncated_fraction: float
    max_raw_ratio: float
    effective_sample_size: float
    level: str


@dataclass(frozen=True)
class IcePopResult:
    """Result of IcePop / Masked Importance Sampling (MIS)."""

    mask: np.ndarray
    weights: np.ndarray
    masked_fraction: float
    active_fraction: float
    kl_k3: float
    level: str


@dataclass(frozen=True)
class DAPOAdvantageResult:
    """Group-relative advantages with DAPO dynamic dead-group filtering."""

    advantages: np.ndarray
    active_group_mask: np.ndarray
    dead_group_ratio: float
    kept_groups: int
    total_groups: int


@dataclass(frozen=True)
class TIMStabilizationReport:
    """Combined off-policy TIM stabilization weights, mask, and diagnostics."""

    weights: np.ndarray
    mask: np.ndarray
    kl_k3: float
    max_is_ratio: float
    truncated_fraction: float
    masked_fraction: float
    active_fraction: float
    effective_sample_size: float
    mode: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "kl_k3": round(self.kl_k3, 6),
            "max_is_ratio": round(self.max_is_ratio, 4),
            "truncated_fraction": round(self.truncated_fraction, 6),
            "masked_fraction": round(self.masked_fraction, 6),
            "active_fraction": round(self.active_fraction, 6),
            "effective_sample_size": round(self.effective_sample_size, 2),
        }


def _to_f64(arr: Sequence[float] | np.ndarray) -> np.ndarray:
    if hasattr(arr, "detach") and hasattr(arr, "cpu"):
        return arr.detach().cpu().numpy().astype(np.float64)
    return np.asarray(arr, dtype=np.float64)


def _ess(weights: np.ndarray) -> float:
    w = np.asarray(weights, dtype=np.float64).ravel()
    s1 = float(np.sum(w))
    s2 = float(np.sum(w * w))
    if s2 <= 1e-18:
        return 0.0
    return (s1 * s1) / s2


def compute_tis_weights(
    trainer_logprobs: Sequence[float] | np.ndarray,
    rollout_logprobs: Sequence[float] | np.ndarray,
    *,
    cap: float = 2.0,
    level: str = "token",
    response_mask: Sequence[float] | np.ndarray | None = None,
) -> TISResult:
    """Compute Token-TIS or Sequence-level (GSPO/Seq-TIS) truncated IS weights.

    Given ``lp_train = log pi_train(a|s)`` and ``lp_rollout = log pi_rollout(a|s)``,
    computes importance ratio ``r = exp(lp_train - lp_rollout)`` and truncates at
    ``cap`` (i.e. ``min(r, cap)``). For ``level='sequence'`` on 2D ``[B, T]`` arrays,
    uses geometric-mean per-token sequence ratio ``exp(mean_t(lp_t - lp_r))`` to avoid
    exponential length variance (GSPO / Seq-TIS).
    """
    lp_t = _to_f64(trainer_logprobs)
    lp_r = _to_f64(rollout_logprobs)
    if lp_t.shape != lp_r.shape:
        raise ValueError(f"logprob shapes must match: {lp_t.shape} vs {lp_r.shape}")
    if cap <= 0:
        raise ValueError("cap must be positive")

    mask = np.ones_like(lp_t, dtype=np.float64) if response_mask is None else _to_f64(response_mask)
    log_diff = np.clip((lp_t - lp_r) * mask, -20.0, 20.0)

    if level == "sequence" and lp_t.ndim == 2:
        lengths = np.maximum(np.sum(mask, axis=-1, keepdims=True), 1.0)
        seq_log_ratio = np.sum(log_diff, axis=-1, keepdims=True) / lengths
        raw = np.exp(np.clip(seq_log_ratio, -20.0, 20.0))
        weights = np.minimum(raw, cap) * mask
        active = mask > 0
        trunc_frac = float(np.mean(raw.repeat(lp_t.shape[1], axis=1)[active] > cap)) if np.any(active) else 0.0
        max_r = float(np.max(raw)) if raw.size > 0 else 1.0
        ess = _ess(np.minimum(raw.ravel(), cap))
        return TISResult(
            weights=weights,
            raw_ratios=raw.squeeze(-1),
            truncated_fraction=trunc_frac,
            max_raw_ratio=max_r,
            effective_sample_size=ess,
            level="sequence",
        )

    raw = np.exp(log_diff)
    weights = np.minimum(raw, cap) * mask
    active = mask > 0
    trunc_frac = float(np.mean(raw[active] > cap)) if np.any(active) else 0.0
    max_r = float(np.max(raw[active])) if np.any(active) else 1.0
    ess = _ess(weights[active]) if np.any(active) else 0.0
    return TISResult(
        weights=weights,
        raw_ratios=raw,
        truncated_fraction=trunc_frac,
        max_raw_ratio=max_r,
        effective_sample_size=ess,
        level="token",
    )


def compute_icepop_mask(
    trainer_logprobs: Sequence[float] | np.ndarray,
    rollout_logprobs: Sequence[float] | np.ndarray,
    *,
    low: float = 0.5,
    high: float = 2.0,
    level: str = "token",
    response_mask: Sequence[float] | np.ndarray | None = None,
) -> IcePopResult:
    """Compute IcePop / Masked Importance Sampling (MIS) gradient mask & weights.

    Zeros gradient contribution on tokens (or full sequences) whose trainer/rollout
    importance ratio ``r = pi_train / pi_rollout`` falls outside ``[low, high]``,
    suppressing FP8 quantization spikes and MoE expert-routing mismatches.
    """
    if low <= 0 or high <= low:
        raise ValueError(f"Expected 0 < low < high, got [{low}, {high}]")
    lp_t = _to_f64(trainer_logprobs)
    lp_r = _to_f64(rollout_logprobs)
    base_mask = np.ones_like(lp_t, dtype=np.float64) if response_mask is None else _to_f64(response_mask)
    log_diff = np.clip((lp_t - lp_r) * base_mask, -20.0, 20.0)

    if level == "sequence" and lp_t.ndim == 2:
        lengths = np.maximum(np.sum(base_mask, axis=-1, keepdims=True), 1.0)
        seq_ratio = np.exp(np.clip(np.sum(log_diff, axis=-1, keepdims=True) / lengths, -20.0, 20.0))
        in_band = (seq_ratio >= low) & (seq_ratio <= high)
        keep_mask = base_mask * in_band.astype(np.float64)
        weights = np.clip(seq_ratio, low, high) * keep_mask
    else:
        ratio = np.exp(log_diff)
        in_band = (ratio >= low) & (ratio <= high)
        keep_mask = base_mask * in_band.astype(np.float64)
        weights = ratio * keep_mask

    total_active = float(np.sum(base_mask > 0))
    kept_active = float(np.sum(keep_mask > 0))
    active_frac = kept_active / total_active if total_active > 0 else 0.0
    masked_frac = 1.0 - active_frac

    sel = base_mask > 0
    kl = compute_schulman_k3_kl(lp_t[sel], lp_r[sel]) if np.any(sel) else 0.0
    return IcePopResult(
        mask=keep_mask,
        weights=weights,
        masked_fraction=masked_frac,
        active_fraction=active_frac,
        kl_k3=kl,
        level=level,
    )


def compute_dapo_advantages(
    group_rewards: Sequence[Sequence[float]] | np.ndarray,
    *,
    eps: float = 1e-6,
    drop_zero_variance: bool = True,
    normalize_std: bool = True,
) -> DAPOAdvantageResult:
    """Compute GRPO / Dr.GRPO / DAPO advantages with dynamic dead-group filtering.

    Args:
        group_rewards: 2D array or list of reward groups of shape ``[num_groups, G]``.
        eps: Numerical stabilizer in denominator.
        drop_zero_variance: When True (DAPO dynamic sampling), marks groups where all
            rollouts got identical rewards (std < 1e-8) as inactive so zero-signal
            groups do not dilute batch loss or poison gradient variance.
        normalize_std: True for standard GRPO/DAPO; False for Dr.GRPO (unbiased
            mean-centered advantage without difficulty-bias std division).
    """
    arr = np.asarray(group_rewards, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    means = np.mean(arr, axis=-1, keepdims=True)
    stds = np.std(arr, axis=-1, keepdims=True)
    is_live = (stds.squeeze(-1) >= 1e-8) if drop_zero_variance else np.ones(arr.shape[0], dtype=bool)

    centered = arr - means
    if normalize_std:
        adv = centered / (stds + eps)
    else:
        adv = centered

    if drop_zero_variance:
        adv = np.where(is_live[:, None], adv, 0.0)

    kept = int(np.sum(is_live))
    total = int(arr.shape[0])
    dead_ratio = 1.0 - (kept / total) if total > 0 else 0.0
    return DAPOAdvantageResult(
        advantages=adv,
        active_group_mask=is_live,
        dead_group_ratio=dead_ratio,
        kept_groups=kept,
        total_groups=total,
    )


def compute_score_centered_advantages(
    rewards: Sequence[float] | np.ndarray,
    trainer_logprobs: Sequence[float] | np.ndarray,
    rollout_logprobs: Sequence[float] | np.ndarray,
    *,
    center_strength: float = 1.0,
) -> np.ndarray:
    """Apply Score-Centering drift cancellation to stabilize off-policy RL under TIM.

    Subtracts the importance-weighted baseline ``E_pi_train[R]`` estimated via
    self-normalized importance weights, canceling the first-order off-policy drift
    term induced by BF16/FP8 trainer-inference numerical mismatch.
    """
    r = _to_f64(rewards)
    lp_t = _to_f64(trainer_logprobs)
    lp_r = _to_f64(rollout_logprobs)

    if lp_t.ndim == 2:
        seq_log_w = np.clip(np.mean(lp_t - lp_r, axis=-1), -10.0, 10.0)
    else:
        seq_log_w = np.clip(lp_t - lp_r, -10.0, 10.0)

    # Self-normalized importance weights under trainer policy
    shifted = seq_log_w - np.max(seq_log_w)
    snis = np.exp(shifted)
    snis /= np.maximum(np.sum(snis), 1e-12)

    expected_trainer_reward = float(np.sum(snis * r))
    empirical_mean = float(np.mean(r))
    baseline = (1.0 - center_strength) * empirical_mean + center_strength * expected_trainer_reward
    return r - baseline


class TIMStabilizer:
    """Unified off-policy Training-Inference Mismatch stabilizer for GRPO/DAPO/GSPO.

    Supports ``mode`` in ``{"tis", "seq_tis", "icepop", "seq_icepop", "hybrid"}``.
    In ``hybrid`` mode (recommended default for FP8/NVFP4 rollouts), applies
    IcePop outlier masking AND caps surviving importance ratios via TIS.
    """

    def __init__(
        self,
        mode: str = "hybrid",
        *,
        tis_cap: float = 2.0,
        icepop_low: float = 0.5,
        icepop_high: float = 2.5,
    ) -> None:
        if mode not in {"tis", "seq_tis", "icepop", "seq_icepop", "hybrid"}:
            raise ValueError(f"Unsupported TIMStabilizer mode: {mode}")
        self.mode = mode
        self.tis_cap = tis_cap
        self.icepop_low = icepop_low
        self.icepop_high = icepop_high

    def stabilize(
        self,
        trainer_logprobs: Sequence[float] | np.ndarray,
        rollout_logprobs: Sequence[float] | np.ndarray,
        *,
        response_mask: Sequence[float] | np.ndarray | None = None,
    ) -> TIMStabilizationReport:
        lp_t = _to_f64(trainer_logprobs)
        lp_r = _to_f64(rollout_logprobs)
        base_mask = np.ones_like(lp_t, dtype=np.float64) if response_mask is None else _to_f64(response_mask)
        sel = base_mask > 0
        kl = compute_schulman_k3_kl(lp_t[sel], lp_r[sel]) if np.any(sel) else 0.0

        if self.mode in {"tis", "seq_tis"}:
            lvl = "sequence" if self.mode == "seq_tis" else "token"
            res = compute_tis_weights(lp_t, lp_r, cap=self.tis_cap, level=lvl, response_mask=base_mask)
            return TIMStabilizationReport(
                weights=res.weights,
                mask=base_mask,
                kl_k3=kl,
                max_is_ratio=res.max_raw_ratio,
                truncated_fraction=res.truncated_fraction,
                masked_fraction=0.0,
                active_fraction=1.0 if np.any(sel) else 0.0,
                effective_sample_size=res.effective_sample_size,
                mode=self.mode,
            )

        if self.mode in {"icepop", "seq_icepop"}:
            lvl = "sequence" if self.mode == "seq_icepop" else "token"
            ice = compute_icepop_mask(
                lp_t, lp_r, low=self.icepop_low, high=self.icepop_high, level=lvl, response_mask=base_mask
            )
            active = ice.mask > 0
            return TIMStabilizationReport(
                weights=ice.weights,
                mask=ice.mask,
                kl_k3=kl,
                max_is_ratio=float(np.max(ice.weights[active])) if np.any(active) else 0.0,
                truncated_fraction=0.0,
                masked_fraction=ice.masked_fraction,
                active_fraction=ice.active_fraction,
                effective_sample_size=_ess(ice.weights[active]) if np.any(active) else 0.0,
                mode=self.mode,
            )

        # Hybrid: IcePop band mask + TIS cap on surviving tokens
        ice = compute_icepop_mask(
            lp_t, lp_r, low=self.icepop_low, high=self.icepop_high, level="token", response_mask=base_mask
        )
        tis = compute_tis_weights(lp_t, lp_r, cap=self.tis_cap, level="token", response_mask=ice.mask)
        return TIMStabilizationReport(
            weights=tis.weights,
            mask=ice.mask,
            kl_k3=kl,
            max_is_ratio=tis.max_raw_ratio,
            truncated_fraction=tis.truncated_fraction,
            masked_fraction=ice.masked_fraction,
            active_fraction=ice.active_fraction,
            effective_sample_size=tis.effective_sample_size,
            mode="hybrid",
        )
