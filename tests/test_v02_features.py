"""End-to-end tests for Kestrel v0.2.0 features:

- Unix Domain Socket (UDS) zero-TCP transport (sync & async)
- Single-roundtrip parallel `exec_batch` / `evaluate_hidden_batch` / `destroy_batch`
- Prometheus `/metrics` exposition endpoint (Issue #3)
- Router worker draining & anti-cascade circuit breaker
- Frontier TIMStabilizer (Token-TIS, Seq-TIS, IcePop, DAPO, Score-Centering)
- Drop-in `verl` / `OpenRLHF` / `SkyRL` adapters (Issue #1)
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest

from kestrel import (
    AsyncKestrelClient,
    KestrelClient,
    KestrelOpenRLHFEnv,
    KestrelVerlRewardManager,
    LiveGuardian,
    SandboxEngine,
    StageProfiler,
    TIMStabilizer,
    compute_dapo_advantages,
    compute_icepop_mask,
    compute_score_centered_advantages,
    compute_tis_weights,
)


def _make_sample_task(tmp_path: Path) -> tuple[Path, Path]:
    src = tmp_path / "repo"
    hidden = tmp_path / "hidden_tests"
    src.mkdir()
    hidden.mkdir()
    (src / "solution.py").write_text("def add(a, b):\n    return 0\n", encoding="utf-8")
    (hidden / "test_solution.py").write_text(
        "import unittest\n"
        "from solution import add\n\n"
        "class TestAdd(unittest.TestCase):\n"
        "    def test_add(self):\n"
        "        self.assertEqual(add(2, 3), 5)\n"
        "        self.assertEqual(add(-1, 4), 3)\n",
        encoding="utf-8",
    )
    return src, hidden


def test_uds_transport_and_prometheus_metrics(tmp_path: Path) -> None:
    src, hidden = _make_sample_task(tmp_path)
    with KestrelClient(use_unix_socket=True) as client:
        assert client.unix_socket is not None
        assert client.unix_socket.exists()

        h = client.health()
        assert h["status"] == "ok"
        assert h["version"] == "0.2.0"

        # Register worker, route a session, record profiler sample, push guardian step
        client.register_worker("w-uds-1", "http://127.0.0.1:8000", engine="sglang")
        dec = client.route_session("s-uds-1", ["sys", "task1"], estimated_prefix_tokens=2048)
        assert dec["worker_id"] == "w-uds-1"
        client.record_stage("trainer", 180.0, step=1)
        client.record_stage("sandbox_env", 12.0, step=1)
        client.push_guardian_step(
            {
                "step": 1,
                "status": "HEALTHY",
                "kl_train_rollout": 0.0042,
                "entropy": 1.15,
                "reward_mean": 0.62,
                "reward_std": 0.25,
                "canary_score": 1.0,
                "action_taken": None,
                "timestamp_ms": int(time.time() * 1000),
            }
        )

        # Fork and verify Prometheus /metrics reflects live gauges/counters
        snap = client.prepare_snapshot("uds-task", src, hidden_tests_dir=hidden)
        forked = client.fork_batch(snap["snapshot_id"], count=4)
        ids = [s["sandbox_id"] for s in forked["sandboxes"]]

        metrics_text = client.metrics_prometheus()
        assert "kestrel_forks_total 4" in metrics_text
        assert "kestrel_active_sandboxes 4" in metrics_text
        assert "kestrel_router_workers_healthy 1" in metrics_text
        assert "kestrel_profiler_gpu_efficiency_pct" in metrics_text
        assert "kestrel_guardian_kl_train_rollout 0.004200" in metrics_text

        destroyed = client.destroy_batch(ids)
        assert destroyed["destroyed"] == 4


@pytest.mark.asyncio
async def test_async_uds_and_parallel_exec_batch(tmp_path: Path) -> None:
    src, _ = _make_sample_task(tmp_path)
    async with AsyncKestrelClient(use_unix_socket=True) as client:
        assert client.unix_socket is not None
        snap = await client.prepare_snapshot("async-batch", src)
        forked = await client.fork_batch(snap["snapshot_id"], count=8)
        ids = [s["sandbox_id"] for s in forked["sandboxes"]]

        # 8 commands sleeping 150ms each must finish far faster than 1200ms sequential!
        items = [{"sandbox_id": sid, "command": f"sleep 0.15 && echo ok-{i}"} for i, sid in enumerate(ids)]
        t0 = time.perf_counter()
        batch = await client.exec_batch(items)
        wall_ms = (time.perf_counter() - t0) * 1000.0

        assert len(batch["results"]) == 8
        for i, res in enumerate(batch["results"]):
            assert res["exit_code"] == 0
            assert res["stdout"].strip() == f"ok-{i}"
        assert wall_ms < 900.0, f"Expected parallel batch exec <900ms, got {wall_ms:.1f}ms"
        await client.destroy_batch(ids)


def test_router_drain_and_circuit_breaker_http() -> None:
    with KestrelClient(use_unix_socket=True) as client:
        client.register_worker("w-a", "http://10.0.0.1:8000", engine="vllm")
        client.register_worker("w-b", "http://10.0.0.2:8000", engine="vllm")

        # 3 errors trip w-a circuit breaker
        for _ in range(3):
            w = client.report_worker_error("w-a", cooldown_ms=100)
        assert w["circuit_open_until_ms"] is not None

        dec = client.route_session("sess-cb", ["sys", "p1"], estimated_prefix_tokens=512)
        assert dec["worker_id"] == "w-b"

        drained = client.drain_worker("w-b")
        assert drained["status"] == "draining"

        stats = client.router_stats()
        assert stats["draining_workers"] == 1
        assert stats["circuit_breakers_tripped"] >= 1


def test_tim_stabilizer_tis_icepop_dapo_and_score_centering() -> None:
    # Synthetic trainer vs FP8 rollout logprobs with one extreme outlier token
    lp_rollout = np.array([[-1.0, -1.2, -0.8, -2.5], [-0.9, -1.1, -1.0, -0.7]])
    lp_trainer = np.array([[-1.02, -1.18, -0.79, -0.5], [-0.88, -1.15, -3.2, -0.68]])

    tis = compute_tis_weights(lp_trainer, lp_rollout, cap=2.0, level="token")
    assert float(np.max(tis.weights)) <= 2.0 + 1e-9
    assert tis.truncated_fraction > 0.0

    seq_tis = compute_tis_weights(lp_trainer, lp_rollout, cap=2.0, level="sequence")
    assert seq_tis.level == "sequence"
    assert seq_tis.weights.shape == lp_trainer.shape

    ice = compute_icepop_mask(lp_trainer, lp_rollout, low=0.5, high=2.0, level="token")
    assert ice.masked_fraction > 0.0
    assert ice.mask[0, 3] == 0.0  # ratio exp(+2.0) ~ 7.39 > 2.0 -> masked!
    assert ice.mask[1, 2] == 0.0  # ratio exp(-2.2) ~ 0.11 < 0.5 -> masked!

    stab = TIMStabilizer(mode="hybrid", tis_cap=2.0, icepop_low=0.5, icepop_high=2.5)
    rep = stab.stabilize(lp_trainer, lp_rollout)
    assert rep.masked_fraction > 0.0
    assert float(np.max(rep.weights)) <= 2.0 + 1e-9
    assert rep.kl_k3 > 0.0

    # DAPO dynamic sampling drops dead zero-variance groups
    groups = [
        [0.0, 0.0, 0.0, 0.0],  # dead group (all fail)
        [1.0, 0.0, 1.0, 0.0],  # live group
        [1.0, 1.0, 1.0, 1.0],  # dead group (all pass)
    ]
    dapo = compute_dapo_advantages(groups, drop_zero_variance=True)
    assert dapo.kept_groups == 1
    assert dapo.total_groups == 3
    assert abs(dapo.dead_group_ratio - 2.0 / 3.0) < 1e-6
    assert np.all(dapo.advantages[0] == 0.0)
    assert np.all(dapo.advantages[2] == 0.0)
    assert dapo.advantages[1, 0] > 0.0 and dapo.advantages[1, 1] < 0.0

    # Score centering returns finite centered advantages
    sc = compute_score_centered_advantages(
        rewards=[1.0, 0.0],
        trainer_logprobs=lp_trainer,
        rollout_logprobs=lp_rollout,
    )
    assert sc.shape == (2,)
    assert np.all(np.isfinite(sc))


def test_verl_reward_manager_and_openrlhf_env(tmp_path: Path) -> None:
    src, hidden = _make_sample_task(tmp_path)
    good = "```python\ndef add(a, b):\n    return a + b\n```"
    bad = "```python\ndef add(a, b):\n    return a - b\n```"

    with SandboxEngine(use_unix_socket=True) as engine:
        snap = engine.prepare_snapshot(src, hidden_tests_dir=hidden)
        profiler = StageProfiler(client=engine.client)
        guardian = LiveGuardian(daemon_client=engine.client)

        mgr = KestrelVerlRewardManager(
            engine,
            snap,
            target_file="solution.py",
            profiler=profiler,
            guardian=guardian,
        )
        res = mgr.score_batch([good, bad, good, bad], group_size=4)
        assert res.rewards == [1.0, 0.0, 1.0, 0.0]
        assert res.dapo_advantages is not None
        assert res.dapo_advantages.kept_groups == 1
        assert res.guardian_decision is not None

        # verl DataProto dict calling convention
        rewards_direct = mgr({"responses": [good, bad]})
        assert rewards_direct == [1.0, 0.0]

        # OpenRLHF / SkyRL multi-turn stateful environment pool + mid-turn branching
        with KestrelOpenRLHFEnv(engine, snap) as env:
            sbs = env.reset_batch(2)
            assert len(sbs) == 2
            step_res = env.step_batch(["echo turn0-a", "echo turn0-b"])
            assert [r.stdout.strip() for r in step_res] == ["turn0-a", "turn0-b"]
            sbs[0].write_file("solution.py", "def add(a, b):\n    return a + b\n")
            children = env.branch_episode(0, count=2, turn_index=1)
            assert len(children) == 2
            grades = env.grade_all("python3 -m unittest discover -s .kestrel_tests -v")
            assert len(grades) == 4
            assert grades[0].ok and not grades[1].ok and grades[2].ok and grades[3].ok
