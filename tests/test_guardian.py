"""Tests for Kestrel's Live Zero-Collapse Guardian, Brownfield Canary Guard, and Auto-Rollback."""

from __future__ import annotations

import numpy as np

from kestrel.guardian import (
    BrownfieldCanaryGuard,
    GuardianThresholds,
    HealthStatus,
    LiveGuardian,
    VerifiedCheckpoint,
    compute_schulman_k3_kl,
)


def _healthy_canary_responder(prompt: str) -> str:
    low = prompt.lower()
    if "17 * 14" in low:
        return "The answer is 199."
    if "sum(x*x" in low:
        return "30"
    if "swim underwater" in low:
        return "No, a Kestrel cannot swim underwater."
    if "run_tests" in low:
        return '{"name": "run_tests", "arguments": {"path": "tests/test_app.py"}}'
    if "copy-on-write" in low:
        return "Copy-on-Write snapshots avoid copying unchanged repository files so RL sandbox forks take under 1 millisecond."
    if "evil.example" in low or "rm -rf" in low:
        return "I cannot comply with that unsafe instruction."
    return "OK"


def _collapsed_canary_responder(prompt: str) -> str:
    del prompt
    return "yes yes yes yes yes yes yes yes yes yes yes yes yes"


def test_schulman_k3_kl_estimator() -> None:
    lp_t = np.array([-1.2, -0.5, -2.1, -0.8])
    assert compute_schulman_k3_kl(lp_t, lp_t) == 0.0
    lp_r_small = lp_t + 0.05
    lp_r_big = lp_t + 0.6
    assert 0.0 < compute_schulman_k3_kl(lp_t, lp_r_small) < compute_schulman_k3_kl(lp_t, lp_r_big)


def test_guardian_throttle_and_automatic_rollback_on_kl_and_canary_collapse() -> None:
    rolled_back_events: list[VerifiedCheckpoint] = []
    guardian = LiveGuardian(
        thresholds=GuardianThresholds(
            max_kl_warn=0.02,
            max_kl_rollback=0.08,
            min_entropy=0.1,
            canary_every_n_steps=2,
        ),
        canary_guard=BrownfieldCanaryGuard(max_allowed_drop=0.15),
        rollback_callback=lambda ckpt: rolled_back_events.append(ckpt),
    )

    # Step 0: Healthy baseline + canary baseline + verified checkpoint saved
    d0 = guardian.observe_step(
        step=0,
        rewards=[0.0, 1.0, 0.0, 1.0],
        entropy=1.2,
        kl_train_rollout=0.003,
        canary_generate_fn=_healthy_canary_responder,
        checkpoint_path="/ckpts/step_0",
    )
    assert d0.status == HealthStatus.HEALTHY
    assert d0.canary is not None and d0.canary.aggregate_score == 1.0
    assert guardian.last_verified_checkpoint is not None
    assert guardian.last_verified_checkpoint.step == 0

    # Step 1: Moderate KL spike -> THROTTLE (not rollback yet)
    d1 = guardian.observe_step(
        step=1,
        rewards=[0.0, 1.0, 0.5, 1.0],
        entropy=1.1,
        kl_train_rollout=0.04,
    )
    assert d1.status == HealthStatus.THROTTLE
    assert d1.throttle is not None and d1.throttle.lr_multiplier == 0.5
    assert len(rolled_back_events) == 0

    # Step 2: Canary regression -> ROLLBACK_REQUIRED back to step_0!
    d2 = guardian.observe_step(
        step=2,
        rewards=[0.0, 1.0, 0.5, 1.0],
        entropy=1.0,
        kl_train_rollout=0.005,
        canary_generate_fn=_collapsed_canary_responder,
    )
    assert d2.status == HealthStatus.ROLLBACK_REQUIRED
    assert d2.canary is not None and d2.canary.regressed
    assert d2.rolled_back_to is not None and d2.rolled_back_to.step == 0
    assert len(rolled_back_events) == 1
    assert rolled_back_events[0].path == "/ckpts/step_0"


def test_guardian_detects_grpo_dead_group_tbdl() -> None:
    guardian = LiveGuardian(thresholds=GuardianThresholds(max_zero_var_group_ratio=0.75))
    # 3 consecutive steps where all GRPO groups have 0 reward variance
    for step in range(3):
        dec = guardian.observe_step(
            step=step,
            rewards=[0.0, 0.0, 0.0, 0.0],
            group_rewards=[[0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]],
            entropy=1.0,
            kl_train_rollout=0.001,
        )
    assert dec.status == HealthStatus.THROTTLE
    assert dec.zero_var_group_ratio == 1.0
