#!/usr/bin/env python3
"""Example 01: SWE GRPO Quickstart — 16 CoW Sandbox Forks + Read-Only Hidden Evaluation."""

from __future__ import annotations

import tempfile
from pathlib import Path

from kestrel import SandboxEngine, compute_grpo_advantages


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="kestrel-ex01-") as tmp:
        repo = Path(tmp) / "repo"
        hidden = Path(tmp) / "hidden_tests"
        repo.mkdir()
        hidden.mkdir()

        (repo / "parser.py").write_text(
            "def parse_csv_line(line: str) -> list[str]:\n"
            "    return line.split(',')  # BUG: fails to strip whitespace\n",
            encoding="utf-8",
        )
        (hidden / "test_parser.py").write_text(
            "import unittest\n"
            "from parser import parse_csv_line\n\n"
            "class TestParser(unittest.TestCase):\n"
            "    def test_strips_spaces(self):\n"
            "        self.assertEqual(parse_csv_line(' a , b , c '), ['a', 'b', 'c'])\n",
            encoding="utf-8",
        )

        with SandboxEngine() as engine:
            snap = engine.prepare_snapshot(repo, name="swe-csv-parser", hidden_tests_dir=hidden)
            print(f"[Kestrel] Backend: {engine.backend} | Snapshot prepared in {snap.prepare_ms:.2f} ms")

            with engine.fork_group(snap, count=16) as group:
                print(
                    f"[Kestrel] Forked G={len(group)} isolated sandboxes in "
                    f"{group.total_fork_ms:.2f} ms ({group.mean_fork_ms:.2f} ms/fork)"
                )
                rewards = []
                for idx, sb in enumerate(group):
                    if idx % 3 == 0:
                        sb.write_file(
                            "parser.py",
                            "def parse_csv_line(line: str) -> list[str]:\n"
                            "    return [p.strip() for p in line.split(',')]\n",
                        )
                    res = sb.evaluate_hidden("python3 -m unittest discover -s .kestrel_tests")
                    rewards.append(1.0 if res.ok else 0.0)

                advs = compute_grpo_advantages(rewards)
                print(f"[Kestrel] Pass rate: {sum(rewards)/len(rewards):.1%}")
                print(f"[Kestrel] Sample advantages: {[round(a, 3) for a in advs[:6]]}")


if __name__ == "__main__":
    main()
