"""Tests for drop-in TRL, Halo/FSDP2, Unsloth, and SGLang/vLLM integrations."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from kestrel.integrations import (
    KestrelHaloRuntime,
    KestrelTRLCallback,
    KestrelUnslothHook,
    build_sglang_launch_args,
    build_vllm_launch_args,
    make_kestrel_reward_fn,
    register_inference_fleet,
)
from kestrel.preflight import PrecisionFormat
from kestrel.sandbox import SandboxEngine


def _make_coding_task(tmp_path: Path) -> tuple[Path, Path]:
    repo = tmp_path / "repo"
    hidden = tmp_path / "hidden"
    repo.mkdir()
    hidden.mkdir()
    (repo / "solution.py").write_text("def double(x): return x\n", encoding="utf-8")
    (hidden / "test_sol.py").write_text(
        "import unittest\nfrom solution import double\n"
        "class T(unittest.TestCase):\n"
        "    def test_d(self): self.assertEqual(double(21), 42)\n",
        encoding="utf-8",
    )
    return repo, hidden


def test_trl_reward_fn_and_callback(tmp_path: Path) -> None:
    repo, hidden = _make_coding_task(tmp_path)
    with SandboxEngine() as engine:
        snap = engine.prepare_snapshot(repo, hidden_tests_dir=hidden)
        reward_fn = make_kestrel_reward_fn(engine, snap, target_file="solution.py")

        completions = [
            "Here is the fix:\n```python\ndef double(x):\n    return x * 2\n```",
            "```python\ndef double(x):\n    return x + 1\n```",
        ]
        rewards = reward_fn(["prompt", "prompt"], completions)
        assert rewards == [1.0, 0.0]

        cb = KestrelTRLCallback(client=engine.client)
        state = SimpleNamespace(global_step=1)
        control = SimpleNamespace(should_training_stop=False)
        opt = SimpleNamespace(param_groups=[{"lr": 1e-5}])

        cb.on_step_begin(None, state, control)
        cb.on_step_end(None, state, control)
        # Healthy log
        cb.on_log(None, state, control, logs={"kl": 0.002, "entropy": 1.0, "reward": 0.5, "reward_std": 0.5}, optimizer=opt)
        assert opt.param_groups[0]["lr"] == 1e-5

        # Severe KL spike without checkpoint stops training cleanly & throttles LR
        state.global_step = 2
        cb.on_log(None, state, control, logs={"kl": 0.25, "entropy": 0.9, "reward": 0.1, "reward_std": 0.1}, optimizer=opt)
        assert opt.param_groups[0]["lr"] < 1e-5
        assert control.should_training_stop is True


def test_halo_runtime_preflight_export_and_sglang_vllm_flags(tmp_path: Path) -> None:
    repo, hidden = _make_coding_task(tmp_path)
    with KestrelHaloRuntime() as rt:
        report = rt.preflight_or_raise(
            template_preset="chatml",
            target_precision=PrecisionFormat.FP8_E4M3,
            kl_budget=0.005,
            source_dir=repo,
            hidden_tests_dir=hidden,
        )
        assert report.passed

        yaml_path = rt.export_rollout_precision_yaml(tmp_path / "rollout_precision.yaml")
        assert yaml_path.exists()

        vllm_args = build_vllm_launch_args(report.mismatch_plan, "Qwen/Qwen3-8B", port=8000)
        sglang_args = build_sglang_launch_args(report.mismatch_plan, "Qwen/Qwen3-8B", port=30000)
        assert "--enable-prefix-caching" in vllm_args
        assert "sglang.launch_server" in sglang_args

        fleet = register_inference_fleet(rt.client, ["http://10.0.0.1:30000", "http://10.0.0.2:30000"])
        assert len(fleet) == 2

        with rt.stage("trainer", step=1):
            pass
        with rt.stage("weight_sync", step=1):
            pass
        assert rt.bottleneck_report()["total_profiled_ms"] >= 0.0


def test_unsloth_hook(tmp_path: Path) -> None:
    repo, hidden = _make_coding_task(tmp_path)
    with KestrelUnslothHook() as hook:
        audit = hook.audit_chat_template(preset="llama3")
        assert audit.passed
        snap = hook.sandbox.prepare_snapshot(repo, hidden_tests_dir=hidden)
        fn = hook.reward_fn(snap)
        assert fn(["p"], ["```python\ndef double(x): return 2 * x\n```"]) == [1.0]
