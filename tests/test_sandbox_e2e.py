"""End-to-end kernel tests for Kestrel's Rust CoW Snapshot-Fork Sandbox Engine."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

import pytest

from kestrel import AsyncSandboxEngine, IsolationPolicy, SandboxEngine


def _make_sample_repo(tmp_path: Path) -> tuple[Path, Path]:
    repo = tmp_path / "sample_repo"
    hidden = tmp_path / "hidden_tests"
    repo.mkdir()
    hidden.mkdir()

    (repo / "calculator.py").write_text(
        "def add(a, b):\n    return a - b  # intentional bug\n",
        encoding="utf-8",
    )
    (repo / "keep_me.txt").write_text("immutable_base_content\n", encoding="utf-8")
    (repo / "delete_me.txt").write_text("will_be_deleted\n", encoding="utf-8")

    (hidden / "test_calculator.py").write_text(
        "import unittest\n"
        "from calculator import add\n\n"
        "class TestCalc(unittest.TestCase):\n"
        "    def test_add(self):\n"
        "        self.assertEqual(add(20, 22), 42)\n"
        "        self.assertEqual(add(-5, 5), 0)\n",
        encoding="utf-8",
    )
    return repo, hidden


def test_cow_batch_fork_isolation_and_speed(tmp_path: Path) -> None:
    repo, hidden = _make_sample_repo(tmp_path)

    with SandboxEngine() as engine:
        assert engine.backend == "overlay_fs_kernel"

        snap = engine.prepare_snapshot(repo, name="calc-task", hidden_tests_dir=hidden)
        # Second prepare on identical directory hits SHA-256 cache
        snap2 = engine.prepare_snapshot(repo, name="calc-task", hidden_tests_dir=hidden)
        assert snap.snapshot_id == snap2.snapshot_id

        with engine.fork_group(snap, count=16, kv_prefix_id="kv/calc") as group:
            assert len(group) == 16
            assert group.mean_fork_ms < 10.0

            # Mutate fork 0 (fix bug) while leaving fork 1 broken
            group[0].write_file("calculator.py", "def add(a, b):\n    return a + b\n")
            group[0].exec("rm delete_me.txt && echo extra > new_file.txt")

            # Verify sibling fork 1 and base repo are 100% untouched
            assert "a - b" in group[1].read_file("calculator.py")
            assert "a - b" in (repo / "calculator.py").read_text(encoding="utf-8")
            assert group[1].read_file("delete_me.txt").strip() == "will_be_deleted"

            # Verify OverlayFS upperdir diff captures created, modified, and deleted whiteout
            diffs = {d.path: d.kind for d in group[0].diff()}
            assert diffs.get("calculator.py") == "created_or_modified"
            assert diffs.get("new_file.txt") == "created_or_modified"
            assert diffs.get("delete_me.txt") == "deleted"

            # Verify hidden tests pass in fixed fork 0 and fail in buggy fork 1
            res0 = group[0].evaluate_hidden("python3 -m unittest discover -s .kestrel_tests")
            res1 = group[1].evaluate_hidden("python3 -m unittest discover -s .kestrel_tests")
            assert res0.ok and res0.hidden_tests_readonly
            assert not res1.ok and res1.hidden_tests_readonly


def test_mid_trajectory_stacked_tree_fork(tmp_path: Path) -> None:
    repo, hidden = _make_sample_repo(tmp_path)

    with SandboxEngine() as engine:
        snap = engine.prepare_snapshot(repo, name="tree-task", hidden_tests_dir=hidden)
        with engine.fork(snap, kv_prefix_id="kv/root") as parent:
            # Turn 1 mutation in parent
            parent.write_file("turn1_notes.txt", "discovered bug in add()")
            parent.write_file("calculator.py", "def add(a, b):\n    return a * b  # partial try\n")

            # Freeze Turn 1 and fork 4 branches simultaneously
            with parent.branch(count=4, turn_index=1) as branches:
                assert len(branches) == 4
                assert branches.checkpoint_layer_id is not None
                for idx, child in enumerate(branches):
                    assert child.parent_sandbox_id == parent.sandbox_id
                    assert child.layer_depth == 2
                    assert child.kv_prefix_id == f"kv/root/t1_b{idx}"
                    # Every branch inherits Turn 1 mutations without copying base files
                    assert child.read_file("turn1_notes.txt") == "discovered bug in add()"
                    assert "a * b" in child.read_file("calculator.py")

                # Branches diverge independently on Turn 2
                branches[0].write_file("calculator.py", "def add(a, b):\n    return a + b\n")
                branches[1].write_file("calculator.py", "def add(a, b):\n    return 0\n")

                assert branches[0].evaluate_hidden("python3 -m unittest discover -s .kestrel_tests").ok
                assert not branches[1].evaluate_hidden("python3 -m unittest discover -s .kestrel_tests").ok
                # Parent remains untouched on its own fresh upper layer
                assert "a * b" in parent.read_file("calculator.py")


def test_kernel_security_isolation_and_path_traversal(tmp_path: Path) -> None:
    repo, hidden = _make_sample_repo(tmp_path)
    os.environ["OPENAI_API_KEY"] = "sk-test-secret-do-not-expose"
    try:
        with SandboxEngine() as engine:
            snap = engine.prepare_snapshot(repo, name="sec-task", hidden_tests_dir=hidden)
            with engine.fork(snap, policy=IsolationPolicy(timeout_ms=5000)) as sb:
                # 1. Hidden tests invisible during normal agent turn
                r_vis = sb.exec("test -d .kestrel_tests && echo BAD || echo OK")
                assert r_vis.stdout.strip() == "OK"

                # 2. Hidden tests read-only during reward eval
                r_ro = sb.evaluate_hidden("echo cheat >> .kestrel_tests/test_calculator.py")
                assert not r_ro.ok
                assert r_ro.hidden_tests_readonly

                # 3. Network isolated
                r_net = sb.exec(
                    "python3 -c \"import socket; s=socket.socket(); s.settimeout(0.5); s.connect(('1.1.1.1', 53))\""
                )
                assert not r_net.ok
                assert r_net.network_isolated

                # 4. Seccomp blocks unshare() with EPERM (errno=1)
                r_sec = sb.exec(
                    "python3 -c \"import ctypes; l=ctypes.CDLL(None, use_errno=True); "
                    "print(l.unshare(0x10000000), ctypes.get_errno())\""
                )
                assert r_sec.seccomp_active
                assert r_sec.stdout.strip() == "-1 1"

                # 5. Sensitive host env vars stripped
                r_env = sb.exec("python3 -c \"import os; print(os.environ.get('OPENAI_API_KEY', 'CLEAN'))\"")
                assert r_env.stdout.strip() == "CLEAN"

                # 6. Timeout enforcement kills runaway process
                r_to = sb.exec("sleep 10", timeout_ms=150)
                assert r_to.timed_out
                assert r_to.exit_code == 124

                # 7. Path traversal rejected
                with pytest.raises(RuntimeError, match="invalid sandbox relative path"):
                    sb.read_file("../../etc/passwd")
    finally:
        os.environ.pop("OPENAI_API_KEY", None)


@pytest.mark.asyncio
async def test_parallel_async_sandbox_execution(tmp_path: Path) -> None:
    repo, hidden = _make_sample_repo(tmp_path)
    async with AsyncSandboxEngine() as engine:
        snap = await engine.prepare_snapshot(repo, name="async-task", hidden_tests_dir=hidden)
        sandboxes, fork_ms = await engine.fork_group(snap, count=8)
        assert len(sandboxes) == 8
        assert fork_ms < 100.0

        # Run 8 concurrent 0.25s commands in parallel; sequential would be 2.0s+, parallel is ~0.3s!
        t0 = asyncio.get_running_loop().time()
        results = await asyncio.gather(
            *[sb.exec(f"sleep 0.25 && echo {i}") for i, sb in enumerate(sandboxes)]
        )
        elapsed = asyncio.get_running_loop().time() - t0
        assert [r.stdout.strip() for r in results] == [str(i) for i in range(8)]
        assert elapsed < 1.0, f"Expected true parallel exec (<1.0s vs 2.0s sequential), took {elapsed:.2f}s"

        await asyncio.gather(*[sb.destroy() for sb in sandboxes])
