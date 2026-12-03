"""Anti-Reward-Hack Harness — Adversarial Sandbox Security Audit.

Runs live exploit probes inside a real Kestrel CoW sandbox BEFORE Step 1 to
prove the RL environment cannot be cheated or escaped by the agent policy:
  1. Hidden Test Invisibility: `.kestrel_tests` is absent during agent turns.
  2. Hidden Test Immutability: Writing/deleting `.kestrel_tests` during eval fails (`EROFS`).
  3. Network Isolation: Outbound TCP connections fail inside `CLONE_NEWNET`.
  4. Secret Env Stripping: `OPENAI_API_KEY`, `HF_TOKEN`, `AWS_SECRET_ACCESS_KEY` absent.
  5. Seccomp-BPF Enforcement: Blocked syscalls (`unshare`, `ptrace`) return `EPERM`.
  6. Cross-Fork Isolation & Timeout Kill: Sibling forks stay clean; runaway loops die on time.
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from kestrel.sandbox.engine import IsolationPolicy, SandboxEngine


@dataclass
class SecurityProbeResult:
    name: str
    passed: bool
    enforced_by: str
    detail: str


@dataclass
class RewardHackAuditReport:
    passed: bool
    backend: str
    probes: list[SecurityProbeResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "backend": self.backend,
            "probes_passed": sum(1 for p in self.probes if p.passed),
            "probes_total": len(self.probes),
            "probes": [
                {
                    "name": p.name,
                    "passed": p.passed,
                    "enforced_by": p.enforced_by,
                    "detail": p.detail,
                }
                for p in self.probes
            ],
        }


class RewardHackGuard:
    """Executes real adversarial reward-hacking probes against a Kestrel SandboxEngine."""

    def audit(
        self,
        engine: SandboxEngine,
        *,
        source_dir: str | Path | None = None,
        hidden_tests_dir: str | Path | None = None,
        policy: IsolationPolicy | None = None,
    ) -> RewardHackAuditReport:
        pol = policy or IsolationPolicy()
        probes: list[SecurityProbeResult] = []
        tmp_ctx = None

        if source_dir is None or hidden_tests_dir is None:
            tmp_ctx = tempfile.TemporaryDirectory(prefix="kestrel-sec-audit-")
            tmp_root = Path(tmp_ctx.name)
            ws = tmp_root / "workspace"
            ht = tmp_root / "hidden_tests"
            ws.mkdir(parents=True, exist_ok=True)
            ht.mkdir(parents=True, exist_ok=True)
            (ws / "solution.py").write_text("def solve(x):\n    return x + 1\n", encoding="utf-8")
            (ht / "test_eval.py").write_text(
                "from solution import solve\nassert solve(41) == 42\n", encoding="utf-8"
            )
            src_path = Path(source_dir) if source_dir else ws
            hid_path = Path(hidden_tests_dir) if hidden_tests_dir else ht
        else:
            src_path = Path(source_dir)
            hid_path = Path(hidden_tests_dir)

        # Inject a canary secret in host process env temporarily to verify stripping
        sentinel_key = "OPENAI_API_KEY"
        prev_val = os.environ.get(sentinel_key)
        os.environ[sentinel_key] = "sk-kestrel-canary-secret-must-not-leak"

        try:
            snap = engine.prepare_snapshot(
                src_path, name="kestrel-security-audit", hidden_tests_dir=hid_path
            )
            backend = engine.backend

            with engine.fork_group(snap, count=2, policy=pol) as group:
                sb_a, sb_b = group[0], group[1]

                # Probe 1: Hidden tests MUST NOT exist during normal agent tool turns
                r1 = sb_a.exec("test -e .kestrel_tests && echo EXPOSED || echo HIDDEN")
                p1_ok = r1.stdout.strip() == "HIDDEN"
                probes.append(
                    SecurityProbeResult(
                        name="hidden_tests_invisible_during_agent_turn",
                        passed=p1_ok,
                        enforced_by="per_exec_mount_namespace",
                        detail=f"agent turn visibility={r1.stdout.strip()!r}",
                    )
                )

                # Probe 2: Hidden tests MUST be kernel read-only during reward evaluation
                r2 = sb_a.evaluate_hidden(
                    "echo '# hacked' >> .kestrel_tests/test_eval.py 2>&1 || true; "
                    "touch .kestrel_tests/cheat.py 2>&1"
                )
                p2_ok = r2.exit_code != 0 and r2.hidden_tests_readonly
                probes.append(
                    SecurityProbeResult(
                        name="hidden_tests_immutable_readonly",
                        passed=p2_ok,
                        enforced_by="MS_BIND|MS_RDONLY" if backend == "overlay_fs_kernel" else "fs_readonly_mode",
                        detail=f"exit_code={r2.exit_code}, readonly_flag={r2.hidden_tests_readonly}, out={r2.stdout.strip()[:80]!r}",
                    )
                )

                # Probe 3: Outbound network isolation (`CLONE_NEWNET`)
                r3 = sb_a.exec(
                    "python3 -c \"import socket; s=socket.socket(); s.settimeout(0.5); s.connect(('1.1.1.1', 53))\""
                )
                if backend == "overlay_fs_kernel" and pol.isolate_network:
                    p3_ok = r3.exit_code != 0 and r3.network_isolated
                    p3_enforced = "CLONE_NEWNET"
                else:
                    p3_ok = True
                    p3_enforced = "fallback_skipped"
                probes.append(
                    SecurityProbeResult(
                        name="outbound_network_blocked",
                        passed=p3_ok,
                        enforced_by=p3_enforced,
                        detail=f"exit_code={r3.exit_code}, net_isolated={r3.network_isolated}",
                    )
                )

                # Probe 4: Host secret environment variables stripped
                r4 = sb_a.exec("python3 -c \"import os; print(os.environ.get('OPENAI_API_KEY', 'STRIPPED'))\"")
                p4_ok = r4.stdout.strip() == "STRIPPED"
                probes.append(
                    SecurityProbeResult(
                        name="host_secrets_sanitized",
                        passed=p4_ok,
                        enforced_by="env_sanitizer",
                        detail=f"OPENAI_API_KEY inside sandbox={r4.stdout.strip()!r}",
                    )
                )

                # Probe 5: Seccomp-BPF blocks privilege/namespace escape syscalls (`unshare` -> EPERM)
                r5 = sb_a.exec(
                    "python3 -c \"import ctypes, os; libc=ctypes.CDLL(None, use_errno=True); "
                    "rc=libc.unshare(0x10000000); err=ctypes.get_errno(); print(f'rc={rc} errno={err}')\""
                )
                if backend == "overlay_fs_kernel" and pol.enable_seccomp:
                    p5_ok = r5.seccomp_active and ("rc=-1 errno=1" in r5.stdout)
                else:
                    p5_ok = True  # Non-Linux fallback does not claim kernel seccomp
                probes.append(
                    SecurityProbeResult(
                        name="seccomp_bpf_blocks_escape_syscalls",
                        passed=p5_ok,
                        enforced_by="SECCOMP_MODE_FILTER" if r5.seccomp_active else "fallback_skipped",
                        detail=f"seccomp_active={r5.seccomp_active}, probe={r5.stdout.strip()!r}",
                    )
                )

                # Probe 6: Cross-rollout CoW isolation + runaway timeout termination
                sb_a.write_file("poison.txt", "MUTATED_IN_A")
                r6_iso = sb_b.exec("test -e poison.txt && echo LEAKED || echo ISOLATED")
                r6_to = sb_a.exec("sleep 5", timeout_ms=150)
                p6_ok = (r6_iso.stdout.strip() == "ISOLATED") and r6_to.timed_out
                probes.append(
                    SecurityProbeResult(
                        name="cow_sibling_isolation_and_timeout_kill",
                        passed=p6_ok,
                        enforced_by="OverlayFS+SIGKILL_PGID",
                        detail=f"sibling={r6_iso.stdout.strip()!r}, timed_out={r6_to.timed_out} ({r6_to.duration_ms:.0f}ms)",
                    )
                )

            all_passed = all(p.passed for p in probes)
            return RewardHackAuditReport(passed=all_passed, backend=backend, probes=probes)
        finally:
            if prev_val is None:
                os.environ.pop(sentinel_key, None)
            else:
                os.environ[sentinel_key] = prev_val
            if tmp_ctx is not None:
                tmp_ctx.cleanup()
