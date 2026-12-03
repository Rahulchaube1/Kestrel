"""End-to-end tests for Rust Daemon, Radix Router, Straggler Killer, 5-Stage Profiler, and AgenticGRPORunner."""

from __future__ import annotations

import time
from collections.abc import Sequence
from pathlib import Path

import httpx
import pytest

from kestrel import (
    AgenticGRPORunner,
    AgentTaskSpec,
    AsyncKestrelClient,
    GenerationResponse,
    KestrelClient,
    StageProfiler,
)


def test_rust_router_radix_affinity_spot_failover_stragglers_and_profiler() -> None:
    with KestrelClient() as client:
        # 1. Verify live embedded dashboard serves HTML cleanly
        html_resp = httpx.get(f"{client.base_url}/")
        assert html_resp.status_code == 200
        assert "Kestrel Mission Control" in html_resp.text

        # 2. Register 2 spot inference workers
        client.register_worker("sglang-0", "http://10.0.0.10:30000", engine="sglang", spot_instance=True)
        client.register_worker("sglang-1", "http://10.0.0.11:30000", engine="sglang", spot_instance=True)

        prefix = ["sys_swe", "task_42", "turn_1"]
        r1 = client.route_session("s1", prefix, estimated_prefix_tokens=2048, group_id="g1")
        r2 = client.route_session("s2", prefix, estimated_prefix_tokens=2048, group_id="g1")
        assert not r1["prefix_cache_hit"]
        assert r2["prefix_cache_hit"]
        assert r2["worker_id"] == r1["worker_id"]
        assert r2["estimated_kv_tokens_saved"] == 2048

        # 3. Spot preemption failover
        ev = client.evict_worker(r1["worker_id"])
        assert len(ev["failed_over_sessions"]) == 2
        r3 = client.route_session("s3", prefix, estimated_prefix_tokens=2048, group_id="g1")
        assert r3["worker_id"] != r1["worker_id"]

        # 4. Straggler killer + partial checkpoint
        client.register_group(
            "g_strag",
            {
                "group_size": 4,
                "quorum_ratio": 0.75,
                "median_multiplier": 1.5,
                "min_grace_ms": 15,
                "hard_cap_ms": 5000,
            },
        )
        for i in range(4):
            sid = f"gs_{i}"
            client.route_session(sid, ["sys"], estimated_prefix_tokens=256, group_id="g_strag")
            if i < 3:
                client.complete_session(sid, latency_ms=10.0, group_id="g_strag")
            else:
                client.report_group_progress("g_strag", sid, completed_turns=2, sandbox_id="sb_slow", partial_reward=0.35)
        time.sleep(0.04)
        strag = client.evaluate_stragglers("g_strag")
        assert strag["quorum_met"]
        assert strag["straggler_session_ids"] == ["gs_3"]
        ckpts = client.list_checkpoints()
        assert len(ckpts) == 1 and ckpts[0]["completed_turns"] == 2

        # 5. Live 5-stage Bottleneck Profiler + Auto-Tuner
        prof = StageProfiler(client=client)
        for step in range(5):
            prof.record("trainer", 80.0, step=step)
            prof.record("sandbox_env", 420.0, step=step)
            prof.record("prefill_decode", 120.0, step=step)
        rep = prof.report()
        assert rep["recommendation"]["dominant_stage"] == "sandbox_env"
        assert rep["recommendation"]["recommended_sandbox_concurrency"] >= 32

        # 6. Full daemon telemetry reflects everything live
        tel = client.telemetry()
        assert tel["router"]["spot_failovers"] == 2
        assert tel["router"]["stragglers_cut"] == 1


class _DeterministicSWEPolicy:
    """Realistic multi-turn coding agent policy that explores, forks at high entropy, and fixes a bug."""

    def __init__(self) -> None:
        self._branch_attempts = 0

    async def generate(
        self,
        messages: Sequence[dict[str, str]],
        *,
        prefix_key: list[str],
        group_id: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 512,
    ) -> GenerationResponse:
        del prefix_key, group_id, temperature, max_tokens
        tool_turns = sum(1 for m in messages if m["role"] == "tool")
        if tool_turns == 0:
            # Turn 0: Inspect buggy file (high entropy triggers mid-trajectory Tree Fork!)
            return GenerationResponse(
                text='{"tool": "read_file", "path": "math_utils.py"}',
                logprobs=[-0.4, -0.6],
                mean_entropy=1.35,
            )
        if tool_turns == 1:
            # Turn 1: Half the branches produce the real fix, half produce an incorrect fix
            self._branch_attempts += 1
            if self._branch_attempts % 2 == 1:
                code = "def factorial(n):\n    res = 1\n    for i in range(2, n + 1):\n        res *= i\n    return res\n"
            else:
                code = "def factorial(n):\n    return n * 2\n"
            import json

            return GenerationResponse(
                text=json.dumps({"tool": "edit_file", "path": "math_utils.py", "content": code}),
                logprobs=[-0.2, -0.3],
                mean_entropy=0.45,
            )
        return GenerationResponse(
            text='{"tool": "finish", "summary": "Updated factorial implementation."}',
            logprobs=[-0.1],
            mean_entropy=0.15,
        )


@pytest.mark.asyncio
async def test_agentic_grpo_runner_with_mid_turn_tree_forking(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    hidden = tmp_path / "hidden"
    repo.mkdir()
    hidden.mkdir()

    (repo / "math_utils.py").write_text("def factorial(n):\n    return 0\n", encoding="utf-8")
    (hidden / "test_math.py").write_text(
        "import unittest\n"
        "from math_utils import factorial\n"
        "class T(unittest.TestCase):\n"
        "    def test_fact(self):\n"
        "        self.assertEqual(factorial(5), 120)\n"
        "        self.assertEqual(factorial(0), 1)\n",
        encoding="utf-8",
    )

    task = AgentTaskSpec(
        task_id="swe-factorial",
        repo_dir=repo,
        hidden_tests_dir=hidden,
        prompt="Fix factorial(n) in math_utils.py so all unit tests pass.",
    )

    async with AsyncKestrelClient() as daemon:
        runner = AgenticGRPORunner(
            daemon_client=daemon,
            policy=_DeterministicSWEPolicy(),
            max_turns=4,
            tree_fork_entropy_threshold=1.0,
            tree_branch_factor=2,
        )
        batch = await runner.run_group(task, group_size=2, step=1)
        # 2 root rollouts + 2 * 2 mid-turn tree branches = 6 total trajectories!
        assert len(batch.trajectories) == 6
        assert batch.tree_branches_created == 4
        assert batch.fork_ms < 50.0
        assert 0.0 < batch.pass_rate < 1.0
        # Non-trivial GRPO advantages (mean ~ 0, positive for passing, negative for failing)
        assert abs(sum(batch.advantages)) < 1e-4
        assert any(t.passed_hidden_tests and t.advantage > 0 for t in batch.trajectories)
        assert any(not t.passed_hidden_tests and t.advantage < 0 for t in batch.trajectories)

        # Verify profiler telemetry streamed to Rust daemon
        prof = await daemon.profiler_report()
        assert prof["total_profiled_ms"] > 0.0
