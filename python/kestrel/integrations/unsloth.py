"""Drop-in integration for Unsloth single-GPU / QLoRA agentic RL post-training."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from kestrel.client import KestrelClient
from kestrel.guardian.monitor import GuardianThresholds, LiveGuardian
from kestrel.integrations.trl import KestrelTRLCallback, make_kestrel_reward_fn
from kestrel.preflight.loss_mask_xray import (
    BuiltInChatTokenizer,
    HFTokenizerAdapter,
    LossMaskAuditReport,
    LossMaskXRay,
)
from kestrel.sandbox.engine import SandboxEngine, Snapshot


class KestrelUnslothHook:
    """Ergonomic adapter for Unsloth `FastLanguageModel` + `GRPOTrainer` runs.

    Tightens KL drift thresholds for 4-bit QLoRA adapters (which are extra sensitive
    to training-inference quantization mismatch) and verifies multi-turn chat templates.
    """

    def __init__(
        self,
        *,
        daemon_url: str | None = None,
        max_kl_rollback: float = 0.05,
        canary_generate_fn: Callable[[str], str] | None = None,
    ) -> None:
        self.client = KestrelClient(base_url=daemon_url)
        self.sandbox = SandboxEngine(client=self.client)
        self.guardian = LiveGuardian(
            thresholds=GuardianThresholds(
                max_kl_warn=max_kl_rollback * 0.4,
                max_kl_rollback=max_kl_rollback,
            ),
            daemon_client=self.client,
        )
        self.callback = KestrelTRLCallback(
            guardian=self.guardian,
            client=self.client,
            canary_generate_fn=canary_generate_fn,
        )

    def audit_chat_template(
        self,
        tokenizer: Any = None,
        *,
        preset: str = "chatml",
        mask_fn: Any = None,
    ) -> LossMaskAuditReport:
        adapter = (
            HFTokenizerAdapter(tokenizer, preset=preset)
            if tokenizer is not None
            else BuiltInChatTokenizer(preset=preset)
        )
        return LossMaskXRay(adapter).audit(mask_fn=mask_fn)

    def reward_fn(
        self,
        snapshot: Snapshot | str,
        *,
        target_file: str = "solution.py",
        eval_command: str = "python3 -m unittest discover -s .kestrel_tests -v",
    ) -> Callable[..., list[float]]:
        return make_kestrel_reward_fn(
            self.sandbox,
            snapshot,
            target_file=target_file,
            eval_command=eval_command,
            profiler=self.callback.profiler,
        )

    def close(self) -> None:
        self.client.close()

    def __enter__(self) -> KestrelUnslothHook:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
