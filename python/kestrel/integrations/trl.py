"""10-line drop-in integration for HuggingFace TRL (`GRPOTrainer`)."""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Sequence
from typing import Any

from kestrel.client import KestrelClient
from kestrel.guardian.monitor import GuardianDecision, HealthStatus, LiveGuardian
from kestrel.loop.profiler import StageProfiler
from kestrel.sandbox.engine import IsolationPolicy, Sandbox, SandboxEngine, Snapshot


def extract_python_code_block(completion: str) -> str:
    """Extract the last fenced Python code block (or raw text) from an LLM completion."""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", completion, flags=re.DOTALL)
    if blocks:
        return blocks[-1]
    return completion


def make_kestrel_reward_fn(
    engine: SandboxEngine,
    snapshot: Snapshot | str,
    *,
    target_file: str = "solution.py",
    eval_command: str = "python3 -m unittest discover -s .kestrel_tests -v",
    apply_completion_fn: Callable[[Sandbox, str], None] | None = None,
    policy: IsolationPolicy | None = None,
    profiler: StageProfiler | None = None,
    timeout_ms: int = 10_000,
) -> Callable[..., list[float]]:
    """Create a TRL `GRPOTrainer`-compatible reward function backed by <10ms CoW sandboxes.

    Example:
        ```python
        reward_fn = make_kestrel_reward_fn(engine, snapshot, target_file="app.py")
        trainer = GRPOTrainer(model=model, reward_funcs=[reward_fn], callbacks=[KestrelTRLCallback(...)])
        ```
    """

    def kestrel_reward_fn(
        prompts: Sequence[Any],
        completions: Sequence[Any],
        **kwargs: Any,
    ) -> list[float]:
        del prompts, kwargs
        texts: list[str] = []
        for comp in completions:
            if isinstance(comp, str):
                texts.append(comp)
            elif isinstance(comp, list) and comp and isinstance(comp[-1], dict):
                texts.append(str(comp[-1].get("content", "")))
            else:
                texts.append(str(comp))

        if not texts:
            return []

        t0 = time.perf_counter()
        rewards: list[float] = []
        with engine.fork_group(snapshot, count=len(texts), policy=policy) as group:
            valid_indices: list[int] = []
            valid_sandboxes: list[Sandbox] = []
            for idx, (sb, comp_text) in enumerate(zip(group, texts, strict=True)):
                try:
                    if apply_completion_fn is not None:
                        apply_completion_fn(sb, comp_text)
                    else:
                        code = extract_python_code_block(comp_text)
                        sb.write_file(target_file, code)
                    valid_indices.append(idx)
                    valid_sandboxes.append(sb)
                except Exception:
                    pass

            rewards = [0.0] * len(texts)
            if valid_sandboxes:
                items = [
                    {
                        "sandbox_id": sb.sandbox_id,
                        "command": eval_command,
                        "timeout_ms": timeout_ms,
                        "mount_hidden_tests": True,
                    }
                    for sb in valid_sandboxes
                ]
                results = engine.exec_batch(items)
                for idx, res in zip(valid_indices, results, strict=True):
                    rewards[idx] = 1.0 if res.ok else 0.0

        if profiler is not None:
            profiler.record("sandbox_env", (time.perf_counter() - t0) * 1000.0)
        return rewards

    return kestrel_reward_fn


class KestrelTRLCallback:
    """Drop-in HuggingFace / TRL `TrainerCallback` adding 5-stage profiling & Zero-Collapse Guardian.

    Duck-typed cleanly to `transformers.TrainerCallback` so it works with zero import overhead
    whether or not `transformers`/`trl` are installed.
    """

    def __init__(
        self,
        guardian: LiveGuardian | None = None,
        client: KestrelClient | None = None,
        *,
        canary_generate_fn: Callable[[str], str] | None = None,
        stop_on_rollback_without_checkpoint: bool = True,
    ) -> None:
        self.client = client
        self.guardian = guardian or LiveGuardian(daemon_client=client)
        self.profiler = StageProfiler(client=client)
        self.canary_generate_fn = canary_generate_fn
        self.stop_on_rollback_without_checkpoint = stop_on_rollback_without_checkpoint
        self._step_start: float | None = None
        self.decisions: list[GuardianDecision] = []

    def on_step_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        del args, state, kwargs
        self._step_start = time.perf_counter()
        return control

    def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        del args, kwargs
        if self._step_start is not None:
            dt_ms = (time.perf_counter() - self._step_start) * 1000.0
            step = int(getattr(state, "global_step", 0))
            self.profiler.record("trainer", dt_ms, step=step)
            self._step_start = None
        return control

    def on_log(
        self,
        args: Any,
        state: Any,
        control: Any,
        logs: dict[str, Any] | None = None,
        optimizer: Any = None,
        **kwargs: Any,
    ) -> Any:
        del args, kwargs
        if not logs:
            return control
        step = int(getattr(state, "global_step", 0))
        kl = float(logs.get("kl", logs.get("kestrel/kl_train_rollout", 0.0)))
        entropy = float(logs.get("entropy", logs.get("policy/entropy", 1.0)))
        rew = float(logs.get("reward", logs.get("rewards/mean", 0.0)))
        rew_std = float(logs.get("reward_std", logs.get("rewards/std", 0.25)))
        grad_norm = logs.get("grad_norm")
        clip_frac = logs.get("clip_ratio", logs.get("clip_fraction"))

        # Reconstruct synthetic 2-point sample matching logged mean/std when raw group rewards unavailable
        rewards_sample = [rew - rew_std, rew + rew_std] if rew_std > 0 else [rew, rew]
        ckpt_path = f"checkpoint-{step}" if logs.get("checkpoint_saved") else None

        decision = self.guardian.observe_step(
            step=step,
            rewards=rewards_sample,
            entropy=entropy,
            kl_train_rollout=kl,
            grad_norm=float(grad_norm) if grad_norm is not None else None,
            clip_fraction=float(clip_frac) if clip_frac is not None else None,
            canary_generate_fn=self.canary_generate_fn,
            checkpoint_path=ckpt_path,
        )
        self.decisions.append(decision)

        # Apply live LR throttle directly to PyTorch optimizer if provided
        if decision.throttle is not None and optimizer is not None:
            for pg in getattr(optimizer, "param_groups", []):
                if "lr" in pg:
                    pg["lr"] *= decision.throttle.lr_multiplier

        if decision.status == HealthStatus.ROLLBACK_REQUIRED:
            if decision.rolled_back_to is None and self.stop_on_rollback_without_checkpoint:
                if hasattr(control, "should_training_stop"):
                    control.should_training_stop = True

        return control
