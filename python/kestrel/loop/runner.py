"""Agentic GRPO & Mid-Turn Tree-GRPO Rollout Runner.

Orchestrates real multi-turn agent trajectories inside Kestrel CoW sandboxes:
  - Forks G isolated CoW sandboxes in <10ms
  - Executes agent tool calls (`bash`, `edit_file`, `read_file`) safely
  - Automatically triggers mid-trajectory FS + KV-prefix Tree Forking at high-entropy turns
  - Evaluates rewards against the kernel-enforced read-only hidden test harness
  - Computes exact GRPO group-normalized advantages ready for TRL / Halo / Unsloth / FSDP2
"""

from __future__ import annotations

import asyncio
import json
import re
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from kestrel.client import AsyncKestrelClient
from kestrel.loop.inference import AsyncPolicyBackend, compute_prefix_segments
from kestrel.loop.profiler import StageProfiler
from kestrel.sandbox.engine import AsyncSandbox, AsyncSandboxEngine, IsolationPolicy


@dataclass
class AgentTaskSpec:
    """Defines a verifiable agentic RL task environment."""

    task_id: str
    repo_dir: Path | str
    hidden_tests_dir: Path | str
    prompt: str
    eval_command: str = "python3 -m unittest discover -s .kestrel_tests -v"
    system_prompt: str = (
        "You are an expert autonomous software engineer. Solve the task using JSON tool calls:\n"
        '  {"tool": "read_file", "path": "file.py"}\n'
        '  {"tool": "edit_file", "path": "file.py", "content": "..."}\n'
        '  {"tool": "bash", "command": "..."}\n'
        '  {"tool": "finish", "summary": "..."}'
    )


@dataclass
class TrajectoryRecord:
    rollout_id: str
    sandbox_id: str
    parent_sandbox_id: str | None
    kv_prefix_id: str
    messages: list[dict[str, str]]
    rollout_logprobs: list[float]
    mean_entropy: float
    turns_taken: int
    reward: float
    advantage: float = 0.0
    passed_hidden_tests: bool = False
    eval_output: str = ""
    diff_files: list[str] = field(default_factory=list)
    wall_ms: float = 0.0


@dataclass
class GRPOGroupBatch:
    group_id: str
    task_id: str
    trajectories: list[TrajectoryRecord]
    fork_ms: float
    tree_branches_created: int
    mean_reward: float
    reward_std: float
    pass_rate: float
    total_wall_ms: float

    @property
    def rewards(self) -> list[float]:
        return [t.reward for t in self.trajectories]

    @property
    def advantages(self) -> list[float]:
        return [t.advantage for t in self.trajectories]


def parse_tool_call(text: str) -> dict[str, Any] | None:
    """Parse a JSON tool invocation from an assistant turn (supports fenced or inline JSON)."""
    # Try fenced ```json ... ``` or <tool_call>...</tool_call> first
    for pat in (
        r"<tool_call>\s*(\{.*?\})\s*</tool_call>",
        r"```json\s*(\{.*?\})\s*```",
        r"(\{[^{}]*\"tool\"\s*:.*\})",
    ):
        m = re.search(pat, text, flags=re.DOTALL)
        if m:
            try:
                obj = json.loads(m.group(1))
                if isinstance(obj, dict) and "tool" in obj:
                    return obj
            except Exception:
                continue
    # Fallback: try whole text
    try:
        obj = json.loads(text.strip())
        if isinstance(obj, dict) and "tool" in obj:
            return obj
    except Exception:
        pass
    return None


def compute_grpo_advantages(rewards: list[float], eps: float = 1e-6) -> list[float]:
    """Compute group-normalized GRPO advantages A_i = (r_i - mean(r)) / (std(r) + eps)."""
    if not rewards:
        return []
    arr = np.asarray(rewards, dtype=np.float64)
    mean = float(np.mean(arr))
    std = float(np.std(arr))
    if std < 1e-8:
        return [0.0 for _ in rewards]
    return [float((r - mean) / (std + eps)) for r in rewards]


class AgenticGRPORunner:
    """Async multi-turn agent rollout orchestrator with CoW sandboxes & mid-turn Tree Forking."""

    def __init__(
        self,
        daemon_client: AsyncKestrelClient,
        policy: AsyncPolicyBackend,
        *,
        max_turns: int = 6,
        tree_fork_entropy_threshold: float | None = None,
        tree_branch_factor: int = 2,
        isolation_policy: IsolationPolicy | None = None,
    ) -> None:
        self.daemon = daemon_client
        self.sandbox_engine = AsyncSandboxEngine(client=daemon_client)
        self.profiler = StageProfiler(async_client=daemon_client)
        self.policy = policy
        self.max_turns = max_turns
        self.tree_fork_entropy_threshold = tree_fork_entropy_threshold
        self.tree_branch_factor = tree_branch_factor
        self.isolation_policy = isolation_policy or IsolationPolicy()

    async def _execute_tool(self, sb: AsyncSandbox, call: dict[str, Any]) -> tuple[str, bool]:
        """Run one tool action inside the isolated CoW sandbox. Returns `(observation, finished)`."""
        tool = str(call.get("tool", "")).lower()
        if tool == "finish":
            return f"Agent finished: {call.get('summary', '')}", True

        if tool == "read_file":
            path = str(call.get("path", ""))
            try:
                content = await sb.read_file(path)
                return content[:4000], False
            except Exception as e:
                return f"read_file error: {e}", False

        if tool == "edit_file":
            path = str(call.get("path", ""))
            content = str(call.get("content", ""))
            try:
                await sb.write_file(path, content)
                return f"Successfully wrote {len(content)} bytes to {path}.", False
            except Exception as e:
                return f"edit_file error: {e}", False

        if tool == "bash":
            cmd = str(call.get("command", ""))
            res = await sb.exec(cmd, timeout_ms=10_000)
            out = (res.stdout + ("\n" + res.stderr if res.stderr else "")).strip()
            return f"[exit={res.exit_code}, {res.duration_ms:.1f}ms]\n{out[:4000]}", False

        return f"Unknown tool: {tool!r}", False

    async def _run_episode(
        self,
        sb: AsyncSandbox,
        task: AgentTaskSpec,
        group_id: str,
        initial_messages: list[dict[str, str]],
        start_turn: int,
        allow_tree_fork: bool,
        step: int,
        extra_trajectories: list[TrajectoryRecord],
        branch_counter: list[int],
    ) -> TrajectoryRecord:
        t0 = time.perf_counter()
        messages = [dict(m) for m in initial_messages]
        all_logprobs: list[float] = []
        turn_entropies: list[float] = []
        turns_taken = start_turn
        branched_once = False

        for turn in range(start_turn, self.max_turns):
            turns_taken = turn + 1
            prefix_key = compute_prefix_segments(messages, kv_prefix_id=sb.kv_prefix_id)

            async with self.profiler.astage("prefill_decode", step=step):
                gen = await self.policy.generate(
                    messages,
                    prefix_key=prefix_key,
                    group_id=group_id,
                )

            messages.append({"role": "assistant", "content": gen.text})
            all_logprobs.extend(gen.logprobs)
            turn_entropies.append(gen.mean_entropy)

            call = parse_tool_call(gen.text)
            if call is None:
                break

            async with self.profiler.astage("sandbox_env", step=step):
                obs, finished = await self._execute_tool(sb, call)

            if finished:
                break

            messages.append({"role": "tool", "content": obs})

            # Mid-trajectory Tree Forking: if policy uncertainty is high after an informative turn,
            # simultaneously fork FS state (stacked OverlayFS) and KV prefix ID!
            if (
                allow_tree_fork
                and not branched_once
                and self.tree_fork_entropy_threshold is not None
                and gen.mean_entropy >= self.tree_fork_entropy_threshold
                and turn + 1 < self.max_turns
            ):
                branched_once = True
                async with self.profiler.astage("sandbox_env", step=step):
                    children, _ = await sb.branch(
                        count=self.tree_branch_factor,
                        turn_index=turn + 1,
                        keep_parent_active=True,
                    )
                branch_counter[0] += len(children)
                # Run forked child branches in parallel without recursive re-branching
                child_tasks = [
                    self._run_episode(
                        child_sb,
                        task,
                        group_id,
                        messages,
                        turn + 1,
                        allow_tree_fork=False,
                        step=step,
                        extra_trajectories=extra_trajectories,
                        branch_counter=branch_counter,
                    )
                    for child_sb in children
                ]
                child_results = await asyncio.gather(*child_tasks)
                extra_trajectories.extend(child_results)

        # Evaluate verifiable reward against kernel-enforced READ-ONLY hidden test suite!
        async with self.profiler.astage("sandbox_env", step=step):
            eval_res = await sb.evaluate_hidden(task.eval_command, timeout_ms=15_000)
            diffs = await sb.diff()
            await sb.destroy()

        passed = eval_res.ok
        # Smooth partial formatting credit + primary binary verifiable test reward
        reward = 1.0 if passed else (0.1 if diffs else 0.0)

        return TrajectoryRecord(
            rollout_id=f"roll_{uuid.uuid4().hex[:10]}",
            sandbox_id=sb.sandbox_id,
            parent_sandbox_id=sb.parent_sandbox_id,
            kv_prefix_id=sb.kv_prefix_id,
            messages=messages,
            rollout_logprobs=all_logprobs,
            mean_entropy=float(np.mean(turn_entropies)) if turn_entropies else 0.0,
            turns_taken=turns_taken,
            reward=reward,
            passed_hidden_tests=passed,
            eval_output=(eval_res.stdout + "\n" + eval_res.stderr).strip()[:1000],
            diff_files=[d.path for d in diffs],
            wall_ms=(time.perf_counter() - t0) * 1000.0,
        )

    async def run_group(
        self,
        task: AgentTaskSpec,
        *,
        group_size: int = 8,
        step: int = 0,
    ) -> GRPOGroupBatch:
        """Execute a full parallel GRPO rollout group on `task`."""
        t_start = time.perf_counter()
        group_id = f"grp_{task.task_id}_{uuid.uuid4().hex[:8]}"

        async with self.profiler.astage("sandbox_env", step=step):
            snap = await self.sandbox_engine.prepare_snapshot(
                task.repo_dir,
                name=task.task_id,
                hidden_tests_dir=task.hidden_tests_dir,
            )
            sandboxes, fork_ms = await self.sandbox_engine.fork_group(
                snap,
                count=group_size,
                kv_prefix_id=f"kv/{task.task_id}",
                policy=self.isolation_policy,
            )

        await self.daemon.register_group(group_id, {"group_size": group_size})

        init_msgs = [
            {"role": "system", "content": task.system_prompt},
            {"role": "user", "content": task.prompt},
        ]

        extra_trajectories: list[TrajectoryRecord] = []
        branch_counter = [0]

        root_trajs = await asyncio.gather(
            *[
                self._run_episode(
                    sb,
                    task,
                    group_id,
                    init_msgs,
                    start_turn=0,
                    allow_tree_fork=True,
                    step=step,
                    extra_trajectories=extra_trajectories,
                    branch_counter=branch_counter,
                )
                for sb in sandboxes
            ]
        )

        all_trajs = list(root_trajs) + extra_trajectories
        rewards = [t.reward for t in all_trajs]
        advs = compute_grpo_advantages(rewards)
        for t, a in zip(all_trajs, advs, strict=True):
            t.advantage = a

        mean_r = float(np.mean(rewards)) if rewards else 0.0
        std_r = float(np.std(rewards)) if rewards else 0.0
        pass_rate = sum(1 for t in all_trajs if t.passed_hidden_tests) / max(len(all_trajs), 1)

        return GRPOGroupBatch(
            group_id=group_id,
            task_id=task.task_id,
            trajectories=all_trajs,
            fork_ms=fork_ms,
            tree_branches_created=branch_counter[0],
            mean_reward=mean_r,
            reward_std=std_r,
            pass_rate=pass_rate,
            total_wall_ms=(time.perf_counter() - t_start) * 1000.0,
        )
