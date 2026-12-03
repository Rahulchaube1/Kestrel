"""Universal Prefix-Aware Inference Client for vLLM, SGLang, llama.cpp, and OpenAI APIs.

Routes every generation turn through Kestrel's Zero-GIL Rust Radix Prefix-Tree Router
for maximum KV-cache reuse across GRPO siblings & mid-turn tree forks, with automatic
spot-worker preemption failover.
"""

from __future__ import annotations

import hashlib
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx
import numpy as np

from kestrel.client import AsyncKestrelClient


@dataclass
class GenerationResponse:
    text: str
    token_ids: list[int] = field(default_factory=list)
    logprobs: list[float] = field(default_factory=list)
    mean_entropy: float = 0.0
    worker_id: str = "local"
    prefix_cache_hit: bool = False
    estimated_kv_tokens_saved: int = 0
    latency_ms: float = 0.0
    finish_reason: str = "stop"


class AsyncPolicyBackend(Protocol):
    async def generate(
        self,
        messages: Sequence[dict[str, str]],
        *,
        prefix_key: list[str],
        group_id: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 512,
    ) -> GenerationResponse:
        ...


def compute_prefix_segments(messages: Sequence[dict[str, str]], kv_prefix_id: str | None = None) -> list[str]:
    """Derive deterministic Radix prefix segments from message history + tree KV prefix ID."""
    segs: list[str] = []
    if kv_prefix_id:
        segs.extend(p for p in kv_prefix_id.split("/") if p)
    for msg in messages:
        digest = hashlib.blake2b(
            f"{msg.get('role','')}:{msg.get('content','')}".encode(), digest_size=6
        ).hexdigest()
        segs.append(f"{msg.get('role','u')}_{digest}")
    return segs


class PrefixAwareInferenceClient:
    """Async OpenAI/SGLang/vLLM inference client backed by Kestrel's Rust Radix Router."""

    def __init__(
        self,
        daemon_client: AsyncKestrelClient,
        *,
        model: str,
        api_key: str = "EMPTY",
        timeout: float = 120.0,
        max_failover_retries: int = 2,
    ) -> None:
        self.daemon = daemon_client
        self.model = model
        self.api_key = api_key
        self.max_failover_retries = max_failover_retries
        self._http = httpx.AsyncClient(
            timeout=timeout,
            limits=httpx.Limits(max_connections=256, max_keepalive_connections=64),
        )

    async def aclose(self) -> None:
        await self._http.aclose()

    async def generate(
        self,
        messages: Sequence[dict[str, str]],
        *,
        prefix_key: list[str],
        group_id: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 512,
        return_logprobs: bool = True,
    ) -> GenerationResponse:
        est_tokens = sum(max(1, len(m.get("content", "")) // 4) for m in messages)
        last_err: Exception | None = None

        for attempt in range(self.max_failover_retries + 1):
            session_id = f"sess_{uuid.uuid4().hex[:12]}"
            decision = await self.daemon.route_session(
                session_id=session_id,
                prefix_key=prefix_key,
                estimated_prefix_tokens=est_tokens,
                group_id=group_id,
            )
            endpoint = decision["endpoint"].rstrip("/")
            worker_id = decision["worker_id"]
            t0 = time.perf_counter()

            payload: dict[str, Any] = {
                "model": self.model,
                "messages": list(messages),
                "temperature": temperature,
                "max_tokens": max_tokens,
                "logprobs": return_logprobs,
                "top_logprobs": 5 if return_logprobs else None,
            }
            payload = {k: v for k, v in payload.items() if v is not None}

            try:
                resp = await self._http.post(
                    f"{endpoint}/v1/chat/completions",
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "X-Kestrel-Session-ID": session_id,
                        "X-Kestrel-Prefix-Depth": str(decision["matched_prefix_depth"]),
                    },
                    json=payload,
                )
                resp.raise_for_status()
                body = resp.json()
                latency_ms = (time.perf_counter() - t0) * 1000.0
                await self.daemon.complete_session(session_id, latency_ms, group_id=group_id)

                choice = body["choices"][0]
                text = choice["message"].get("content") or ""
                finish_reason = choice.get("finish_reason", "stop")

                logprobs: list[float] = []
                entropies: list[float] = []
                lp_block = (choice.get("logprobs") or {}).get("content") or []
                for tok_info in lp_block:
                    if "logprob" in tok_info and tok_info["logprob"] is not None:
                        logprobs.append(float(tok_info["logprob"]))
                    top_lps = tok_info.get("top_logprobs") or []
                    if top_lps:
                        vals = np.array([float(x["logprob"]) for x in top_lps], dtype=np.float64)
                        probs = np.exp(vals)
                        probs = probs / max(float(np.sum(probs)), 1e-12)
                        entropies.append(float(-np.sum(probs * np.log(np.maximum(probs, 1e-12)))))

                mean_ent = float(np.mean(entropies)) if entropies else 0.0
                return GenerationResponse(
                    text=text,
                    logprobs=logprobs,
                    mean_entropy=mean_ent,
                    worker_id=worker_id,
                    prefix_cache_hit=bool(decision["prefix_cache_hit"]),
                    estimated_kv_tokens_saved=int(decision["estimated_kv_tokens_saved"]),
                    latency_ms=latency_ms,
                    finish_reason=finish_reason,
                )
            except (httpx.ConnectError, httpx.ReadTimeout, httpx.RemoteProtocolError) as e:
                last_err = e
                # Spot node died mid-request! Evict it in Rust router and transparently fail over!
                await self.daemon._req("POST", f"/v1/router/workers/{worker_id}/evict")
                if attempt >= self.max_failover_retries:
                    break

        raise RuntimeError(f"Inference request failed after spot failover retries: {last_err}")
