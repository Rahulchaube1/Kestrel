"""5-Stage Live Bottleneck Profiler Bridge (Python <-> Rust `kestrel-profiler`)."""

from __future__ import annotations

import time
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from typing import Any

from kestrel.client import AsyncKestrelClient, KestrelClient

VALID_STAGES = frozenset({"trainer", "weight_sync", "prefill_decode", "cpu_router", "sandbox_env"})


class StageProfiler:
    """Profiles all 5 stages of an Agentic RL step and streams samples to the Rust daemon.

    Stages:
      - `trainer`: GPU forward/backward/optimizer math
      - `weight_sync`: Trainer-to-inference weight broadcast
      - `prefill_decode`: LLM rollout generation
      - `cpu_router`: Session queueing, tokenization, and routing
      - `sandbox_env`: CoW sandbox fork, tool exec, and hidden test evaluation
    """

    def __init__(
        self,
        client: KestrelClient | None = None,
        async_client: AsyncKestrelClient | None = None,
    ) -> None:
        self.client = client
        self.async_client = async_client
        self.local_samples: dict[str, list[float]] = {s: [] for s in VALID_STAGES}

    def record(
        self,
        stage: str,
        duration_ms: float,
        *,
        step: int | None = None,
        tokens: int | None = None,
    ) -> None:
        if stage not in VALID_STAGES:
            raise ValueError(f"Unknown stage {stage!r}. Must be one of {sorted(VALID_STAGES)}")
        self.local_samples[stage].append(float(duration_ms))
        if self.client is not None:
            self.client.record_stage(stage, duration_ms, step=step, tokens=tokens)

    async def arecord(
        self,
        stage: str,
        duration_ms: float,
        *,
        step: int | None = None,
        tokens: int | None = None,
    ) -> None:
        if stage not in VALID_STAGES:
            raise ValueError(f"Unknown stage {stage!r}. Must be one of {sorted(VALID_STAGES)}")
        self.local_samples[stage].append(float(duration_ms))
        if self.async_client is not None:
            await self.async_client.record_stage(stage, duration_ms, step=step, tokens=tokens)
        elif self.client is not None:
            self.client.record_stage(stage, duration_ms, step=step, tokens=tokens)

    @contextmanager
    def stage(
        self,
        name: str,
        *,
        step: int | None = None,
        tokens: int | None = None,
    ) -> Iterator[None]:
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.record(name, (time.perf_counter() - t0) * 1000.0, step=step, tokens=tokens)

    @asynccontextmanager
    async def astage(
        self,
        name: str,
        *,
        step: int | None = None,
        tokens: int | None = None,
    ) -> AsyncIterator[None]:
        t0 = time.perf_counter()
        try:
            yield
        finally:
            await self.arecord(name, (time.perf_counter() - t0) * 1000.0, step=step, tokens=tokens)

    def report(self) -> dict[str, Any]:
        """Fetch live 5-stage BottleneckReport + AutoTuneRecommendation from Rust daemon."""
        if self.client is not None:
            return self.client.profiler_report()
        # Fallback local summary when used offline without a daemon
        totals = {s: sum(vals) for s, vals in self.local_samples.items()}
        grand = sum(totals.values())
        dominant = max(totals, key=lambda k: totals[k]) if grand > 0 else "trainer"
        return {
            "total_profiled_ms": round(grand, 2),
            "stages": [
                {
                    "stage": s,
                    "sample_count": len(vals),
                    "total_ms": round(sum(vals), 2),
                    "mean_ms": round(sum(vals) / len(vals), 2) if vals else 0.0,
                    "share_pct": round((sum(vals) / grand) * 100.0, 2) if grand > 0 else 0.0,
                }
                for s, vals in self.local_samples.items()
            ],
            "recommendation": {
                "dominant_stage": dominant,
                "dominant_share_pct": round((totals[dominant] / grand) * 100.0, 2) if grand > 0 else 0.0,
            },
        }

    async def areport(self) -> dict[str, Any]:
        if self.async_client is not None:
            return await self.async_client.profiler_report()
        return self.report()
