#!/usr/bin/env python3
"""Reproducible Benchmark 1: CoW Kernel OverlayFS Snapshot-Fork vs Full Environment Reset."""

from __future__ import annotations

import json
import shutil
import tempfile
import time
from pathlib import Path

from rich.console import Console
from rich.table import Table

from kestrel import SandboxEngine

console = Console()


def run_benchmark() -> list[dict]:
    configs = [
        (200, 16, 4),
        (1000, 16, 8),
        (2000, 32, 8),
    ]
    rows: list[dict] = []

    with SandboxEngine() as engine:
        backend = engine.backend
        for n_files, g_size, n_branches in configs:
            with tempfile.TemporaryDirectory(prefix="kestrel-bench-py-") as tmp:
                tmp_p = Path(tmp)
                repo = tmp_p / "repo"
                hidden = tmp_p / "hidden"
                repo.mkdir()
                hidden.mkdir()

                payload = "# Kestrel CoW benchmark payload line\n" * 240  # ~8.4 KB/file
                for i in range(n_files):
                    pkg = repo / f"pkg_{i // 40:02d}"
                    pkg.mkdir(exist_ok=True)
                    (pkg / f"mod_{i:04d}.py").write_text(f"ID = {i}\n{payload}", encoding="utf-8")
                (hidden / "test_eval.py").write_text("assert True\n", encoding="utf-8")

                # Baseline: Full directory copy x G (lower bound on Docker/tar reset)
                t0 = time.perf_counter()
                base_out = tmp_p / "copies"
                base_out.mkdir()
                for i in range(g_size):
                    shutil.copytree(repo, base_out / f"env_{i}")
                baseline_ms = (time.perf_counter() - t0) * 1000.0

                # Kestrel: Prepare snapshot ONCE + CoW fork G rollouts + mid-turn tree branches
                snap = engine.prepare_snapshot(repo, name=f"repo-{n_files}", hidden_tests_dir=hidden)
                with engine.fork_group(snap, count=g_size, kv_prefix_id=f"kv/{n_files}") as group:
                    cow_total_ms = group.total_fork_ms
                    cow_per_fork_ms = group.mean_fork_ms

                    group[0].write_file("pkg_00/mod_0000.py", "ID = 999999\n")
                    with group[0].branch(count=n_branches, turn_index=2) as branches:
                        branch_total_ms = branches.total_fork_ms
                        branch_per_ms = branches.mean_fork_ms

                speedup = baseline_ms / max(cow_total_ms, 0.001)
                rows.append(
                    {
                        "backend": backend,
                        "files": n_files,
                        "repo_mb": round(snap.total_bytes / (1024 * 1024), 2),
                        "grpo_group_size": g_size,
                        "prepare_once_ms": round(snap.prepare_ms, 2),
                        "baseline_copy_total_ms": round(baseline_ms, 2),
                        "kestrel_cow_total_ms": round(cow_total_ms, 2),
                        "kestrel_cow_per_fork_ms": round(cow_per_fork_ms, 3),
                        "tree_branches": n_branches,
                        "tree_branch_total_ms": round(branch_total_ms, 2),
                        "tree_branch_per_fork_ms": round(branch_per_ms, 3),
                        "speedup_vs_copy": round(speedup, 1),
                    }
                )

    table = Table(title=f"Kestrel CoW Snapshot-Fork Benchmark (backend={rows[0]['backend']})", border_style="cyan")
    table.add_column("Repo Size")
    table.add_column("GRPO G", justify="right")
    table.add_column("Full Copy (G×)", justify="right")
    table.add_column("Kestrel CoW (G×)", justify="right")
    table.add_column("Per-Fork", justify="right")
    table.add_column("Tree Fork", justify="right")
    table.add_column("Speedup", justify="right", style="bold green")

    for r in rows:
        table.add_row(
            f"{r['files']} files ({r['repo_mb']:.1f} MiB)",
            str(r["grpo_group_size"]),
            f"{r['baseline_copy_total_ms']:.1f} ms",
            f"{r['kestrel_cow_total_ms']:.2f} ms",
            f"{r['kestrel_cow_per_fork_ms']:.2f} ms",
            f"{r['tree_branch_total_ms']:.2f} ms ({r['tree_branches']}×)",
            f"{r['speedup_vs_copy']:.1f}×",
        )
    console.print(table)
    return rows


if __name__ == "__main__":
    data = run_benchmark()
    print(json.dumps(data, indent=2))
