#!/usr/bin/env python3
"""Example 04: Mid-Trajectory Tree-GRPO Forking (Simultaneous OverlayFS + KV-Prefix Tree)."""

from __future__ import annotations

import tempfile
from pathlib import Path

from kestrel import SandboxEngine


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="kestrel-ex04-") as tmp:
        repo = Path(tmp) / "repo"
        hidden = Path(tmp) / "hidden"
        repo.mkdir()
        hidden.mkdir()
        (repo / "sort.py").write_text("def sort_nums(xs): return xs\n", encoding="utf-8")
        (hidden / "test_sort.py").write_text(
            "import unittest\nfrom sort import sort_nums\n"
            "class T(unittest.TestCase):\n"
            "    def test_s(self): self.assertEqual(sort_nums([3, 1, 2]), [1, 2, 3])\n",
            encoding="utf-8",
        )

        with SandboxEngine() as engine:
            snap = engine.prepare_snapshot(repo, name="tree-sort", hidden_tests_dir=hidden)
            with engine.fork(snap, kv_prefix_id="kv/sort/root") as root_sb:
                # Turn 1: Agent writes a diagnostic trace file before deciding on implementation
                root_sb.exec("echo 'analyzed failing test' > diagnosis.log")

                # High entropy at Turn 2 -> freeze Turn 1 FS layer & branch 4 rollouts + KV prefixes!
                with root_sb.branch(count=4, turn_index=2) as branches:
                    print(
                        f"[Tree-GRPO] Branched 4 rollouts from Turn-1 checkpoint "
                        f"({branches.checkpoint_layer_id}) in {branches.total_fork_ms:.2f} ms!"
                    )
                    candidates = [
                        "def sort_nums(xs): return sorted(xs)\n",
                        "def sort_nums(xs): return list(reversed(xs))\n",
                        "def sort_nums(xs): return sorted(xs, reverse=True)\n",
                        "def sort_nums(xs):\n    out = list(xs)\n    out.sort()\n    return out\n",
                    ]
                    for sb, code in zip(branches, candidates, strict=True):
                        sb.write_file("sort.py", code)
                        ev = sb.evaluate_hidden("python3 -m unittest discover -s .kestrel_tests")
                        print(
                            f"  {sb.sandbox_id} (depth={sb.layer_depth}, kv={sb.kv_prefix_id}): "
                            f"diagnosis={sb.read_file('diagnosis.log').strip()!r} -> reward={1.0 if ev.ok else 0.0}"
                        )


if __name__ == "__main__":
    main()
