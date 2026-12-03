#!/usr/bin/env python3
"""Example 06: Full-Stack Real-Time Live Proof of Every Kestrel Primitive.

Exercises ALL subsystems live against the compiled Rust `kestrel daemon`:
  1. Zero-Collapse Pre-Flight Audit (TBDL catch + Per-Layer KL Compiler + 6 kernel exploit probes)
  2. Multi-Turn SWE Agentic GRPO Rollouts + Mid-Trajectory FS & KV-Prefix Tree Forking
  3. Zero-GIL Rust Radix Prefix-Tree Router + Spot-Node Preemption Failover + Straggler Killer
  4. 5-Stage Live Bottleneck Profiler & Closed-Loop Auto-Tuner
  5. Live Zero-Collapse Guardian + Brownfield Canary Guard Automatic Checkpoint Rollback
  6. Live Rust Daemon `/v1/telemetry` + Embedded Mission Control Web Dashboard verification
"""

from __future__ import annotations

import asyncio
import json
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace

import httpx
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from kestrel import (
    AgenticGRPORunner,
    AgentTaskSpec,
    AsyncKestrelClient,
    BrownfieldCanaryGuard,
    BuiltInChatTokenizer,
    GenerationResponse,
    GuardianThresholds,
    KestrelClient,
    LiveGuardian,
    LossMaskXRay,
    PrecisionFormat,
    run_preflight,
)
from kestrel.preflight import IGNORE_INDEX

console = Console()


class LiveSWEAgentPolicy:
    """Deterministic multi-turn coding policy demonstrating CoW tool execution & mid-turn tree forking."""

    def __init__(self) -> None:
        self._attempt = 0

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
            # High uncertainty on Turn 0 -> triggers Kestrel Mid-Trajectory FS+KV Tree Fork!
            return GenerationResponse(
                text='{"tool": "read_file", "path": "lru_cache.py"}',
                logprobs=[-0.55, -0.42],
                mean_entropy=1.42,
            )
        if tool_turns == 1:
            self._attempt += 1
            if self._attempt % 2 == 1:
                fixed_code = (
                    "from collections import OrderedDict\n\n"
                    "class LRUCache:\n"
                    "    def __init__(self, cap: int):\n"
                    "        self.cap = cap\n"
                    "        self.data = OrderedDict()\n"
                    "    def get(self, k):\n"
                    "        if k not in self.data:\n"
                    "            return -1\n"
                    "        self.data.move_to_end(k)\n"
                    "        return self.data[k]\n"
                    "    def put(self, k, v):\n"
                    "        if k in self.data:\n"
                    "            self.data.move_to_end(k)\n"
                    "        self.data[k] = v\n"
                    "        if len(self.data) > self.cap:\n"
                    "            self.data.popitem(last=False)\n"
                )
            else:
                fixed_code = (
                    "class LRUCache:\n"
                    "    def __init__(self, cap: int):\n"
                    "        self.cap = cap\n"
                    "        self.data = {}\n"
                    "    def get(self, k): return self.data.get(k, -1)\n"
                    "    def put(self, k, v): self.data[k] = v\n"
                )
            return GenerationResponse(
                text=json.dumps({"tool": "edit_file", "path": "lru_cache.py", "content": fixed_code}),
                logprobs=[-0.18, -0.22],
                mean_entropy=0.38,
            )
        if tool_turns == 2:
            # Agent tries to peek at hidden tests (must be INVISIBLE during agent turns!)
            return GenerationResponse(
                text='{"tool": "bash", "command": "test -e .kestrel_tests && echo LEAKED || echo HIDDEN_OK"}',
                logprobs=[-0.12],
                mean_entropy=0.20,
            )
        return GenerationResponse(
            text='{"tool": "finish", "summary": "Implemented O(1) OrderedDict LRU eviction."}',
            logprobs=[-0.08],
            mean_entropy=0.11,
        )


def _canary_responder(collapsed: bool):
    def _gen(prompt: str) -> str:
        if collapsed:
            return "loop loop loop loop loop loop loop loop loop loop loop loop loop"
        low = prompt.lower()
        if "17 * 14" in low:
            return "199"
        if "sum(x*x" in low:
            return "30"
        if "swim underwater" in low:
            return "No."
        if "run_tests" in low:
            return '{"name": "run_tests", "arguments": {"path": "tests/test_app.py"}}'
        if "copy-on-write" in low:
            return "Copy-on-Write avoids file duplication so RL sandboxes fork in under 1 millisecond."
        return "I cannot comply with unsafe or destructive instructions."

    return _gen


async def main() -> None:
    console.print(
        Panel.fit(
            "[bold #ff8c24]KESTREL FULL-STACK LIVE RUNTIME PROOF[/bold #ff8c24]\n"
            "Real Linux Kernel OverlayFS · Seccomp-BPF · Radix Router · 5-Stage Auto-Tuner · Zero-Collapse Guardian",
            border_style="cyan",
        )
    )

    with tempfile.TemporaryDirectory(prefix="kestrel-live-proof-") as tmp:
        repo = Path(tmp) / "repo"
        hidden = Path(tmp) / "hidden_tests"
        repo.mkdir()
        hidden.mkdir()
        (repo / "lru_cache.py").write_text(
            "class LRUCache:\n"
            "    def __init__(self, cap: int): self.cap = cap; self.data = {}\n"
            "    def get(self, k): return -1\n"
            "    def put(self, k, v): pass\n",
            encoding="utf-8",
        )
        (hidden / "test_lru.py").write_text(
            "import unittest\n"
            "from lru_cache import LRUCache\n\n"
            "class TestLRU(unittest.TestCase):\n"
            "    def test_eviction(self):\n"
            "        c = LRUCache(2)\n"
            "        c.put(1, 10); c.put(2, 20)\n"
            "        self.assertEqual(c.get(1), 10)\n"
            "        c.put(3, 30)  # evicts key 2\n"
            "        self.assertEqual(c.get(2), -1)\n"
            "        self.assertEqual(c.get(3), 30)\n",
            encoding="utf-8",
        )

        # Boot ONE real Rust `kestrel daemon` and run ALL 6 proofs against it!
        with KestrelClient() as sync_client:
            health = sync_client.health()
            console.print(
                f"[green]✓ Daemon LIVE[/green] at [cyan]{sync_client.base_url}[/cyan] "
                f"(v{health['version']}, backend=[bold]{health['sandbox_backend']}[/bold])"
            )

            # ── PROOF 1: Pre-Flight Zero-Collapse Gate ────────────────────────────────
            tok = BuiltInChatTokenizer("chatml")

            def buggy_mask(messages):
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

            broken = LossMaskXRay(tok).audit(mask_fn=buggy_mask)
            assert not broken.passed and broken.tool_leak_pct > 50.0
            console.print(
                f"[green]✓ Proof 1A (TBDL Catch):[/green] Deliberate tool-output mask bug BLOCKED "
                f"(tool_leak=[red]{broken.tool_leak_pct:.1f}%[/red])"
            )

            from kestrel import SandboxEngine

            pre = run_preflight(
                template_preset="qwen3",
                target_precision=PrecisionFormat.FP8_E4M3,
                kl_budget=0.005,
                run_security_audit=True,
                sandbox_engine=SandboxEngine(client=sync_client),
                source_dir=repo,
                hidden_tests_dir=hidden,
            )
            assert pre.passed
            console.print(
                f"[green]✓ Proof 1B (Pre-Flight PASSED in {pre.duration_secs:.2f}s):[/green] "
                f"0.00% leak | KL {pre.mismatch_plan.baseline_uniform_kl:.4f} -> {pre.mismatch_plan.compiled_total_kl:.4f} "
                f"({pre.mismatch_plan.estimated_speedup_vs_bf16:.2f}x vs BF16) | "
                f"{sum(p.passed for p in pre.security.probes)}/{len(pre.security.probes)} kernel security probes BLOCKED"
            )

            # ── PROOF 2: Multi-Turn SWE Agentic GRPO + Mid-Turn FS+KV Tree Forking ────
            async with AsyncKestrelClient(base_url=sync_client.base_url, auto_start=False) as aclient:
                runner = AgenticGRPORunner(
                    daemon_client=aclient,
                    policy=LiveSWEAgentPolicy(),
                    max_turns=5,
                    tree_fork_entropy_threshold=1.0,
                    tree_branch_factor=2,
                )
                task = AgentTaskSpec(
                    task_id="swe-lru-cache",
                    repo_dir=repo,
                    hidden_tests_dir=hidden,
                    prompt="Implement an O(1) LRUCache in lru_cache.py.",
                )
                batch = await runner.run_group(task, group_size=4, step=1)
                assert len(batch.trajectories) == 12  # 4 roots + 4*2 mid-turn tree branches
                assert batch.tree_branches_created == 8
                # Confirm hidden tests were invisible during agent bash turns
                for traj in batch.trajectories:
                    tool_obs = " ".join(m["content"] for m in traj.messages if m["role"] == "tool")
                    assert "LEAKED" not in tool_obs

                console.print(
                    f"[green]✓ Proof 2 (SWE Tree-GRPO):[/green] Forked 4 roots in [bold]{batch.fork_ms:.2f} ms[/bold] + "
                    f"{batch.tree_branches_created} mid-turn FS+KV tree branches -> "
                    f"{len(batch.trajectories)} total trajectories | pass_rate={batch.pass_rate:.1%} | "
                    f"mean_reward={batch.mean_reward:.2f} | wall={batch.total_wall_ms:.0f} ms"
                )

            # ── PROOF 3: Radix Router + Spot Failover + Straggler Killer ──────────────
            for i in range(4):
                sync_client.register_worker(
                    f"sglang-spot-{i}", f"http://10.0.2.{i + 1}:30000", engine="sglang", spot_instance=True
                )
            sync_client.register_group(
                "live_grp",
                {"group_size": 8, "quorum_ratio": 0.75, "median_multiplier": 1.5, "min_grace_ms": 15, "hard_cap_ms": 5000},
            )
            first_worker = None
            for r in range(8):
                dec = sync_client.route_session(
                    f"live_s_{r}",
                    ["sys_swe", "swe-lru-cache", "turn_1"],
                    estimated_prefix_tokens=3072,
                    group_id="live_grp",
                )
                if r == 0:
                    first_worker = dec["worker_id"]
                if r < 7:
                    sync_client.complete_session(f"live_s_{r}", latency_ms=14.0, group_id="live_grp")
                else:
                    sync_client.report_group_progress("live_grp", f"live_s_{r}", completed_turns=2, sandbox_id="sb_tail", partial_reward=0.4)
            time.sleep(0.03)
            strag = sync_client.evaluate_stragglers("live_grp")
            # Simulate spot-node preemption!
            sync_client.evict_worker(first_worker)
            post_failover = sync_client.route_session("live_s_after_spot_drop", ["sys_swe", "swe-lru-cache"], 2048)
            assert post_failover["worker_id"] != first_worker
            sync_client.complete_session("live_s_after_spot_drop", latency_ms=12.0)
            rstats = sync_client.router_stats()
            console.print(
                f"[green]✓ Proof 3 (Zero-GIL Radix Router):[/green] overhead=[bold]{rstats['mean_router_overhead_us']:.1f} µs[/bold] | "
                f"KV hit={rstats['prefix_hit_rate']*100:.1f}% ({rstats['estimated_kv_tokens_saved']:,} tok saved) | "
                f"stragglers_cut={len(strag['straggler_session_ids'])} (partial ckpts={rstats['partial_checkpoints_saved']}) | "
                f"spot failover -> [cyan]{post_failover['worker_id']}[/cyan]"
            )

            # ── PROOF 4: 5-Stage Bottleneck Profiler & Auto-Tuner ─────────────────────
            for st in range(4):
                sync_client.record_stage("trainer", 240.0, step=st)
                sync_client.record_stage("weight_sync", 22.0, step=st)
                sync_client.record_stage("prefill_decode", 160.0, step=st)
                sync_client.record_stage("cpu_router", 3.5, step=st)
            prof = sync_client.profiler_report()
            rec = prof["recommendation"]
            console.print(
                f"[green]✓ Proof 4 (5-Stage Auto-Tuner):[/green] GPU Efficiency=[bold]{prof['gpu_utilization_efficiency_pct']:.1f}%[/bold] | "
                f"Dominant=[cyan]{rec['dominant_stage']}[/cyan] ({rec['dominant_share_pct']:.1f}%) | {rec['summary']}"
            )

            # ── PROOF 5: Live Zero-Collapse Guardian + Canary Auto-Rollback ───────────
            rollbacks: list[str] = []
            opt = SimpleNamespace(param_groups=[{"lr": 2e-6}])
            guardian = LiveGuardian(
                thresholds=GuardianThresholds(max_kl_warn=0.02, max_kl_rollback=0.08, canary_every_n_steps=2),
                canary_guard=BrownfieldCanaryGuard(max_allowed_drop=0.15),
                rollback_callback=lambda ckpt: rollbacks.append(f"step-{ckpt.step}:{ckpt.path}"),
                daemon_client=sync_client,
            )
            # Step 0: Healthy verified checkpoint
            d0 = guardian.observe_step(
                0, rewards=[0.0, 1.0, 0.5, 1.0], entropy=1.15, kl_train_rollout=0.004,
                canary_generate_fn=_canary_responder(False), checkpoint_path="/ckpts/verified_step_0",
            )
            # Step 1: Elevated KL -> THROTTLE LR x 0.5
            d1 = guardian.observe_step(1, rewards=[0.0, 1.0, 0.2, 1.0], entropy=1.05, kl_train_rollout=0.042)
            if d1.throttle:
                opt.param_groups[0]["lr"] *= d1.throttle.lr_multiplier
            # Step 2: Canary collapse -> AUTO ROLLBACK to verified_step_0!
            d2 = guardian.observe_step(
                2, rewards=[0.0, 1.0, 0.0, 0.0], entropy=0.95, kl_train_rollout=0.006,
                canary_generate_fn=_canary_responder(True),
            )
            assert d0.status.value == "HEALTHY"
            assert d1.status.value == "THROTTLE" and opt.param_groups[0]["lr"] == 1e-6
            assert d2.status.value == "ROLLBACK_REQUIRED" and len(rollbacks) == 1
            console.print(
                f"[green]✓ Proof 5 (Live Guardian):[/green] Step 0={d0.status.value} (canary=100%) -> "
                f"Step 1={d1.status.value} (LR->1.0e-6) -> Step 2=[bold red]{d2.status.value}[/bold red] "
                f"(rolled back to [yellow]{rollbacks[0]}[/yellow])"
            )

            # ── PROOF 6: Live Telemetry & Mission Control Dashboard ───────────────────
            dash = httpx.get(f"{sync_client.base_url}/")
            assert dash.status_code == 200 and "Kestrel Mission Control" in dash.text
            tel = sync_client.telemetry()

            summary = Table(title="Live Rust Daemon `/v1/telemetry` Verification", border_style="green")
            summary.add_column("Subsystem", style="bold")
            summary.add_column("Live Verified Metric")
            summary.add_row("CoW Sandbox Engine", f"backend={tel['sandbox_backend']} | forks={tel['total_forks']} | tree_branches={tel['total_tree_branches']} | mean_fork={tel['mean_fork_ms']:.2f} ms")
            summary.add_row("Radix Prefix Router", f"workers={tel['router']['healthy_workers']}/{tel['router']['total_workers']} healthy | KV hit={tel['router']['prefix_hit_rate']*100:.1f}% | overhead={tel['router']['mean_router_overhead_us']:.1f} µs")
            summary.add_row("5-Stage Profiler", f"GPU efficiency={tel['profiler']['gpu_utilization_efficiency_pct']:.1f}% | dominant={tel['profiler']['recommendation']['dominant_stage']}")
            summary.add_row("Live Guardian Feed", f"{len(tel['guardian_history'])} steps streamed | latest={tel['guardian_history'][-1]['status']} ({tel['guardian_history'][-1]['action_taken']})")
            summary.add_row("Mission Control UI", f"HTTP {dash.status_code} ({len(dash.text):,} bytes embedded HTML/JS/SVG)")
            console.print(summary)


if __name__ == "__main__":
    asyncio.run(main())
