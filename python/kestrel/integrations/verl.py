"""Drop-in integrations for verl, OpenRLHF, and SkyRL rollout & reward workers.

Replaces slow Docker/Ray container resets in distributed RLHF/RLVR clusters with
Kestrel's <1 ms Linux Kernel OverlayFS CoW sandboxes, single-roundtrip parallel
``evaluate_hidden_batch`` grading, DAPO dead-group filtering, and LiveGuardian
collapse protection (closes Issue #1).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from kestrel.guardian.monitor import GuardianDecision, LiveGuardian
from kestrel.guardian.tim_stabilizer import DAPOAdvantageResult, compute_dapo_advantages
from kestrel.integrations.trl import extract_python_code_block
from kestrel.loop.profiler import StageProfiler
from kestrel.sandbox.engine import ExecResult, IsolationPolicy, Sandbox, SandboxEngine, Snapshot


@dataclass
class VerlBatchScoreResult:
    """Output returned by ``KestrelVerlRewardManager.score_batch``."""

    rewards: list[float]
    exec_results: list[ExecResult]
    dapo_advantages: DAPOAdvantageResult | None
    wall_ms: float
    fork_ms: float
    guardian_decision: GuardianDecision | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class KestrelVerlRewardManager:
    """Drop-in ``verl`` / ``OpenRLHF`` / ``SkyRL`` batch reward manager.

    Compatible with ``verl``'s ``RewardManager`` callable convention as well as
    standalone ``score_batch(completions, group_size=G)`` invocations.

    Example:
        ```python
        mgr = KestrelVerlRewardManager(engine, snapshot, target_file="solution.py")
        rewards = mgr(completions, group_size=16)  # Forks 16 CoW sandboxes & grades in parallel!
        ```
    """

    def __init__(
        self,
        engine: SandboxEngine,
        snapshot: Snapshot | str,
        *,
        target_file: str = "solution.py",
        eval_command: str = "python3 -m unittest discover -s .kestrel_tests -v",
        apply_fn: Callable[[Sandbox, str], None] | None = None,
        reward_parser: Callable[[ExecResult], float] | None = None,
        policy: IsolationPolicy | None = None,
        profiler: StageProfiler | None = None,
        guardian: LiveGuardian | None = None,
        timeout_ms: int = 10_000,
    ) -> None:
        self.engine = engine
        self.snapshot = snapshot
        self.target_file = target_file
        self.eval_command = eval_command
        self.apply_fn = apply_fn
        self.reward_parser = reward_parser or (lambda res: 1.0 if res.ok else 0.0)
        self.policy = policy
        self.profiler = profiler
        self.guardian = guardian
        self.timeout_ms = timeout_ms
        self._step = 0

    def score_batch(
        self,
        completions: Sequence[str],
        *,
        group_size: int | None = None,
        step: int | None = None,
        entropy: float | None = None,
        kl_train_rollout: float | None = None,
        drop_zero_variance: bool = True,
    ) -> VerlBatchScoreResult:
        """Fork ``len(completions)`` CoW sandboxes, write patches, and grade in parallel."""
        if not completions:
            return VerlBatchScoreResult(
                rewards=[],
                exec_results=[],
                dapo_advantages=None,
                wall_ms=0.0,
                fork_ms=0.0,
            )

        t0 = time.perf_counter()
        with self.engine.fork_group(
            self.snapshot, count=len(completions), policy=self.policy
        ) as group:
            fork_ms = group.total_fork_ms
            for sb, comp in zip(group, completions, strict=True):
                if self.apply_fn is not None:
                    self.apply_fn(sb, comp)
                else:
                    sb.write_file(self.target_file, extract_python_code_block(comp))

            # Single-roundtrip parallel execution inside Rust daemon + ns-worker poll(2) loop
            exec_results = group.evaluate_hidden_batch(
                self.eval_command, timeout_ms=self.timeout_ms
            )

        rewards = [float(self.reward_parser(r)) for r in exec_results]
        wall_ms = (time.perf_counter() - t0) * 1000.0

        cur_step = self._step if step is None else step
        self._step = cur_step + 1

        if self.profiler is not None:
            self.profiler.record("sandbox_env", wall_ms, step=cur_step)

        dapo_res: DAPOAdvantageResult | None = None
        grouped_rewards: list[list[float]] | None = None
        if group_size and group_size > 1 and len(rewards) % group_size == 0:
            grouped_rewards = [
                rewards[i : i + group_size] for i in range(0, len(rewards), group_size)
            ]
            dapo_res = compute_dapo_advantages(
                grouped_rewards, drop_zero_variance=drop_zero_variance
            )

        guard_decision: GuardianDecision | None = None
        if self.guardian is not None:
            guard_decision = self.guardian.observe_step(
                step=cur_step,
                rewards=rewards,
                entropy=1.0 if entropy is None else entropy,
                kl_train_rollout=kl_train_rollout,
                group_rewards=grouped_rewards,
            )

        return VerlBatchScoreResult(
            rewards=rewards,
            exec_results=exec_results,
            dapo_advantages=dapo_res,
            wall_ms=round(wall_ms, 3),
            fork_ms=round(fork_ms, 3),
            guardian_decision=guard_decision,
            metadata={
                "backend": group.backend,
                "count": len(completions),
            },
        )

    def __call__(
        self,
        data_or_completions: Any,
        *,
        group_size: int | None = None,
        **kwargs: Any,
    ) -> list[float]:
        """Callable entry point compatible with verl DataProto dicts or plain completion lists."""
        if isinstance(data_or_completions, dict) and "responses" in data_or_completions:
            completions = [str(x) for x in data_or_completions["responses"]]
        elif hasattr(data_or_completions, "non_tensor_batch") and "responses" in getattr(
            data_or_completions, "non_tensor_batch", {}
        ):
            completions = [str(x) for x in data_or_completions.non_tensor_batch["responses"]]
        else:
            completions = [str(x) for x in data_or_completions]
        return self.score_batch(completions, group_size=group_size, **kwargs).rewards


class KestrelOpenRLHFEnv:
    """Multi-turn stateful agent environment pool for OpenRLHF / SkyRL async rollouts.

    Wraps a Kestrel ``SandboxEngine`` snapshot and exposes ``reset_batch(G)``,
    ``step_batch(commands)``, ``branch(idx, count)``, and ``grade_all(eval_cmd)``
    with zero-copy CoW forking and single-roundtrip parallel teardown.
    """

    def __init__(
        self,
        engine: SandboxEngine,
        snapshot: Snapshot | str,
        *,
        policy: IsolationPolicy | None = None,
        timeout_ms: int = 10_000,
    ) -> None:
        self.engine = engine
        self.snapshot = snapshot
        self.policy = policy
        self.timeout_ms = timeout_ms
        self._active: list[Sandbox] = []

    @property
    def sandboxes(self) -> list[Sandbox]:
        return self._active

    def reset_batch(self, count: int) -> list[Sandbox]:
        """Destroy any previous episodes and CoW-fork ``count`` fresh isolated sandboxes."""
        self.close()
        group = self.engine.fork_group(self.snapshot, count=count, policy=self.policy)
        self._active = list(group.sandboxes)
        return self._active

    def step_batch(
        self, commands: Sequence[str], *, timeout_ms: int | None = None
    ) -> list[ExecResult]:
        """Run one tool command per active episode concurrently in a single daemon call."""
        if len(commands) != len(self._active):
            raise ValueError(
                f"Expected {len(self._active)} commands matching active sandboxes, got {len(commands)}"
            )
        t_ms = self.timeout_ms if timeout_ms is None else timeout_ms
        items = [
            {
                "sandbox_id": sb.sandbox_id,
                "command": cmd,
                "timeout_ms": t_ms,
                "mount_hidden_tests": False,
            }
            for sb, cmd in zip(self._active, commands, strict=True)
        ]
        return self.engine.exec_batch(items)

    def branch_episode(self, index: int, count: int = 4, *, turn_index: int = 1) -> list[Sandbox]:
        """Mid-trajectory Tree-GRPO branch from episode ``index`` without copying base files."""
        parent = self._active[index]
        children = list(parent.branch(count=count, turn_index=turn_index).sandboxes)
        self._active.extend(children)
        return children

    def grade_all(
        self, eval_command: str, *, timeout_ms: int | None = None
    ) -> list[ExecResult]:
        """Evaluate all active episodes concurrently with kernel MS_RDONLY hidden tests."""
        t_ms = self.timeout_ms if timeout_ms is None else timeout_ms
        items = [
            {
                "sandbox_id": sb.sandbox_id,
                "command": eval_command,
                "timeout_ms": t_ms,
                "mount_hidden_tests": True,
            }
            for sb in self._active
        ]
        return self.engine.exec_batch(items)

    def close(self) -> None:
        if self._active:
            ids = [sb.sandbox_id for sb in self._active if not sb._destroyed]
            if ids:
                self.engine.client.destroy_batch(ids)
            for sb in self._active:
                sb._destroyed = True
            self._active.clear()

    def __enter__(self) -> KestrelOpenRLHFEnv:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
