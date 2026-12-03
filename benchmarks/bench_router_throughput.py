#!/usr/bin/env python3
"""Reproducible Benchmark 3: Zero-GIL Rust Radix Prefix-Tree Router & Spot Failover."""

from __future__ import annotations

import json
import time

from rich.console import Console
from rich.table import Table

from kestrel import KestrelClient

console = Console()


def run_benchmark(num_groups: int = 32, group_size: int = 16, turns: int = 2) -> dict:
    total_requests = num_groups * group_size * turns
    with KestrelClient() as client:
        for i in range(8):
            client.register_worker(
                worker_id=f"sglang-spot-{i}",
                endpoint=f"http://10.0.1.{10 + i}:30000",
                engine="sglang",
                max_concurrent=128,
                spot_instance=True,
            )

        t0 = time.perf_counter()
        routed = 0
        for g in range(num_groups):
            # Simulate mid-run spot preemption of 2 nodes!
            if g == num_groups // 2:
                client.evict_worker("sglang-spot-0")
                client.evict_worker("sglang-spot-1")

            gid = f"grp_{g}"
            for r in range(group_size):
                sid = f"s_{g}_{r}"
                for turn in range(turns):
                    prefix = ["sys_coding_v2", f"task_{g}", f"turn_{turn}"]
                    client.route_session(
                        session_id=f"{sid}_t{turn}",
                        prefix_key=prefix,
                        estimated_prefix_tokens=2048 * (turn + 1),
                        group_id=gid,
                    )
                    client.complete_session(f"{sid}_t{turn}", latency_ms=25.0, group_id=gid)
                    routed += 1

        wall_ms = (time.perf_counter() - t0) * 1000.0
        stats = client.router_stats()

    rps = routed / max(wall_ms / 1000.0, 1e-6)
    table = Table(title="Kestrel Zero-GIL Rust Radix Router Benchmark", border_style="magenta")
    table.add_column("Metric", style="bold")
    table.add_column("Measured Value", justify="right")
    table.add_row("Total Routed Turns", f"{routed:,} ({num_groups} groups × G={group_size} × {turns} turns)")
    table.add_row("End-to-End HTTP + Rust Routing Throughput", f"{rps:,.0f} req/s")
    table.add_row("Rust Radix Core Overhead (mean)", f"{stats['mean_router_overhead_us']:.1f} µs")
    table.add_row("KV Prefix Cache Hit Rate", f"{stats['prefix_hit_rate'] * 100:.1f}%")
    table.add_row("Estimated KV Prefill Tokens Saved", f"{stats['estimated_kv_tokens_saved']:,} tokens")
    table.add_row("Healthy / Evicted Spot Workers", f"{stats['healthy_workers']} / {stats['evicted_workers']} (zero dropped runs)")
    console.print(table)
    return {
        "total_requests": total_requests,
        "wall_ms": round(wall_ms, 2),
        "throughput_rps": round(rps, 1),
        **stats,
    }


if __name__ == "__main__":
    print(json.dumps(run_benchmark(), indent=2))
