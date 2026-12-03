#!/usr/bin/env python3
"""Example 02: 10-Line Drop-In HuggingFace TRL GRPOTrainer Integration."""

from __future__ import annotations

import tempfile
from pathlib import Path
from types import SimpleNamespace

from kestrel import SandboxEngine
from kestrel.integrations import KestrelTRLCallback, make_kestrel_reward_fn


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="kestrel-ex02-") as tmp:
        repo = Path(tmp) / "repo"
        hidden = Path(tmp) / "hidden"
        repo.mkdir()
        hidden.mkdir()
        (repo / "solution.py").write_text("def fib(n): return 0\n", encoding="utf-8")
        (hidden / "test_fib.py").write_text(
            "import unittest\nfrom solution import fib\n"
            "class T(unittest.TestCase):\n"
            "    def test_fib(self): self.assertEqual([fib(i) for i in range(6)], [0, 1, 1, 2, 3, 5])\n",
            encoding="utf-8",
        )

        # --- Drop-in Kestrel + TRL integration ---
        with SandboxEngine() as engine:
            snap = engine.prepare_snapshot(repo, hidden_tests_dir=hidden)
            reward_fn = make_kestrel_reward_fn(engine, snap, target_file="solution.py")
            callback = KestrelTRLCallback(client=engine.client)

            # In real TRL usage:
            #   trainer = GRPOTrainer(model=model, reward_funcs=[reward_fn], callbacks=[callback])
            #   trainer.train()

            # Simulate one GRPOTrainer step grading 4 completions & logging to Guardian:
            completions = [
                "```python\ndef fib(n):\n    a, b = 0, 1\n    for _ in range(n): a, b = b, a + b\n    return a\n```",
                "```python\ndef fib(n): return n\n```",
                "```python\ndef fib(n): return 1 if n else 0\n```",
                "```python\ndef fib(n):\n    return n if n < 2 else fib(n-1) + fib(n-2)\n```",
            ]
            rewards = reward_fn(["Implement fib(n)"] * 4, completions)
            state = SimpleNamespace(global_step=1)
            control = SimpleNamespace(should_training_stop=False)
            callback.on_log(
                None,
                state,
                control,
                logs={"kl": 0.004, "entropy": 1.15, "reward": sum(rewards) / len(rewards), "reward_std": 0.5},
            )
            print(f"[TRL + Kestrel] Graded rewards: {rewards} | Guardian: {callback.decisions[-1].status.value}")


if __name__ == "__main__":
    main()
