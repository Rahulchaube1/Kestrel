#!/usr/bin/env python3
"""Example 03: 10-Line Drop-In Halo / FSDP2 / TorchTitan Hook with Pre-Flight & Bottleneck Auto-Tuner."""

from __future__ import annotations

import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

from kestrel.integrations import KestrelHaloRuntime, build_sglang_launch_args
from kestrel.preflight import PrecisionFormat


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="kestrel-ex03-") as tmp:
        with KestrelHaloRuntime() as kestrel:
            # 1. Pre-flight gate before Step 1 (0% mask leak + compiled FP8/BF16 rollout config + sandbox audit)
            pre = kestrel.preflight_or_raise(
                template_preset="qwen3",
                target_precision=PrecisionFormat.FP8_E4M3,
                kl_budget=0.005,
            )
            cfg_file = kestrel.export_rollout_precision_yaml(Path(tmp) / "halo_rollout_precision.yaml")
            sglang_cmd = " ".join(build_sglang_launch_args(pre.mismatch_plan, "Qwen/Qwen3-8B"))
            print(f"[Halo + Kestrel] Pre-flight PASSED in {pre.duration_secs:.2f}s -> {cfg_file.name}")
            print(f"[Halo + Kestrel] Compiled SGLang command: {sglang_cmd}")

            # 2. Wrap your Halo/FSDP2 training loop stages
            optimizer = SimpleNamespace(param_groups=[{"lr": 2e-6}])
            for step in range(3):
                with kestrel.stage("prefill_decode", step=step):
                    time.sleep(0.015)
                with kestrel.stage("sandbox_env", step=step):
                    time.sleep(0.005)
                with kestrel.stage("trainer", step=step):
                    time.sleep(0.030)
                with kestrel.stage("weight_sync", step=step):
                    time.sleep(0.004)

                decision = kestrel.guard_step(
                    step=step,
                    rewards=[0.0, 1.0, 0.0, 1.0],
                    entropy=1.1 - step * 0.05,
                    kl_train_rollout=0.003 + step * 0.001,
                    optimizer=optimizer,
                    checkpoint_path=f"/checkpoints/halo_step_{step}",
                )
                print(f"  Step {step}: Guardian={decision.status.value} | LR={optimizer.param_groups[0]['lr']:.2e}")

            rep = kestrel.bottleneck_report()
            rec = rep["recommendation"]
            print(
                f"[Auto-Tuner] GPU Efficiency={rep['gpu_utilization_efficiency_pct']:.1f}% | "
                f"Dominant={rec['dominant_stage']} ({rec['dominant_share_pct']:.1f}%) | {rec['summary']}"
            )


if __name__ == "__main__":
    main()
