"""Ergonomic Python API for Kestrel's Rust CoW Snapshot-Fork Sandbox Engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from kestrel.client import AsyncKestrelClient, KestrelClient


@dataclass
class IsolationPolicy:
    """Kernel isolation & resource limits enforced per sandbox execution."""

    isolate_network: bool = True
    isolate_pid: bool = True
    enable_seccomp: bool = True
    sanitize_env: bool = True
    timeout_ms: int = 30_000
    cpu_limit_secs: int = 30
    memory_limit_mb: int = 2048
    max_file_size_mb: int = 128
    max_open_files: int = 512

    def to_dict(self) -> dict[str, Any]:
        return {
            "isolate_network": self.isolate_network,
            "isolate_pid": self.isolate_pid,
            "enable_seccomp": self.enable_seccomp,
            "sanitize_env": self.sanitize_env,
            "timeout_ms": self.timeout_ms,
            "cpu_limit_secs": self.cpu_limit_secs,
            "memory_limit_mb": self.memory_limit_mb,
            "max_file_size_mb": self.max_file_size_mb,
            "max_open_files": self.max_open_files,
        }


@dataclass(frozen=True)
class Snapshot:
    snapshot_id: str
    name: str
    content_sha256: str
    file_count: int
    total_bytes: int
    prepare_ms: float
    has_hidden_tests: bool


@dataclass(frozen=True)
class ExecResult:
    sandbox_id: str
    exit_code: int
    stdout: str
    stderr: str
    duration_ms: float
    timed_out: bool
    seccomp_active: bool
    network_isolated: bool
    hidden_tests_readonly: bool

    @property
    def ok(self) -> bool:
        return self.exit_code == 0 and not self.timed_out


@dataclass(frozen=True)
class DiffEntry:
    path: str
    kind: str
    size_bytes: int


@dataclass
class Sandbox:
    """An isolated Copy-on-Write sandbox fork backed by Kestrel's Rust OverlayFS engine."""

    sandbox_id: str
    snapshot_id: str
    parent_sandbox_id: str | None
    kv_prefix_id: str
    turn_index: int
    layer_depth: int
    backend: str
    fork_ms: float
    has_hidden_tests: bool
    _client: KestrelClient = field(repr=False)
    _destroyed: bool = field(default=False, repr=False)

    def exec(
        self,
        command: str,
        *,
        args: list[str] | None = None,
        shell: bool = True,
        cwd_rel: str | None = None,
        env: dict[str, str] | None = None,
        timeout_ms: int | None = None,
    ) -> ExecResult:
        """Execute an agent tool command inside the isolated sandbox (hidden tests invisible)."""
        raw = self._client.exec_sandbox(
            self.sandbox_id,
            command=command,
            args=args,
            shell=shell,
            cwd_rel=cwd_rel,
            env=env,
            timeout_ms=timeout_ms,
            mount_hidden_tests=False,
        )
        return ExecResult(**raw)

    def evaluate_hidden(
        self,
        command: str,
        *,
        args: list[str] | None = None,
        shell: bool = True,
        env: dict[str, str] | None = None,
        timeout_ms: int | None = None,
    ) -> ExecResult:
        """Execute reward verification with the hidden test harness mounted strictly READ-ONLY."""
        raw = self._client.exec_sandbox(
            self.sandbox_id,
            command=command,
            args=args,
            shell=shell,
            env=env,
            timeout_ms=timeout_ms,
            mount_hidden_tests=True,
        )
        return ExecResult(**raw)

    def write_file(self, rel_path: str, content: str) -> None:
        self._client.write_file(self.sandbox_id, rel_path, content)

    def read_file(self, rel_path: str) -> str:
        return str(self._client.read_file(self.sandbox_id, rel_path)["content"])

    def diff(self) -> list[DiffEntry]:
        raw = self._client.diff_sandbox(self.sandbox_id)
        return [DiffEntry(**item) for item in raw]

    def branch(
        self,
        count: int = 4,
        *,
        turn_index: int | None = None,
        kv_prefix_id: str | None = None,
        keep_parent_active: bool = True,
    ) -> SandboxGroup:
        """Freeze this sandbox's mutated state and CoW-branch `count` child rollouts + KV prefixes."""
        resp = self._client.tree_branch(
            parent_sandbox_id=self.sandbox_id,
            count=count,
            turn_index=turn_index if turn_index is not None else self.turn_index + 1,
            parent_kv_prefix_id=kv_prefix_id or self.kv_prefix_id,
            keep_parent_active=keep_parent_active,
        )
        children = [
            Sandbox(
                sandbox_id=s["sandbox_id"],
                snapshot_id=s["snapshot_id"],
                parent_sandbox_id=s["parent_sandbox_id"],
                kv_prefix_id=s["kv_prefix_id"],
                turn_index=s["turn_index"],
                layer_depth=s["layer_depth"],
                backend=s["backend"],
                fork_ms=s["fork_ms"],
                has_hidden_tests=s["has_hidden_tests"],
                _client=self._client,
            )
            for s in resp["sandboxes"]
        ]
        return SandboxGroup(
            sandboxes=children,
            total_fork_ms=resp["total_fork_ms"],
            mean_fork_ms=resp["mean_fork_ms"],
            backend=resp["backend"],
            checkpoint_layer_id=resp.get("checkpoint_layer_id"),
        )

    def destroy(self) -> None:
        if not self._destroyed:
            self._client.destroy_sandbox(self.sandbox_id)
            self._destroyed = True

    def __enter__(self) -> Sandbox:
        return self

    def __exit__(self, *_: object) -> None:
        self.destroy()


@dataclass
class SandboxGroup:
    """A batch of CoW-forked sandboxes for a GRPO rollout group or mid-turn tree branch."""

    sandboxes: list[Sandbox]
    total_fork_ms: float
    mean_fork_ms: float
    backend: str
    checkpoint_layer_id: str | None = None

    def __len__(self) -> int:
        return len(self.sandboxes)

    def __getitem__(self, idx: int) -> Sandbox:
        return self.sandboxes[idx]

    def __iter__(self):
        return iter(self.sandboxes)

    def exec_batch(
        self,
        command: str | list[str],
        *,
        timeout_ms: int | None = None,
        mount_hidden_tests: bool = False,
    ) -> list[ExecResult]:
        """Run a command (or per-sandbox command list) concurrently across the entire group."""
        if not self.sandboxes:
            return []
        cmds = [command] * len(self.sandboxes) if isinstance(command, str) else list(command)
        if len(cmds) != len(self.sandboxes):
            raise ValueError(
                f"Expected {len(self.sandboxes)} commands for group, got {len(cmds)}"
            )
        items: list[dict[str, Any]] = []
        for sb, cmd in zip(self.sandboxes, cmds, strict=True):
            item: dict[str, Any] = {
                "sandbox_id": sb.sandbox_id,
                "command": cmd,
                "mount_hidden_tests": mount_hidden_tests,
            }
            if timeout_ms is not None:
                item["timeout_ms"] = timeout_ms
            items.append(item)
        resp = self.sandboxes[0]._client.exec_batch(items)
        return [ExecResult(**r) for r in resp["results"]]

    def evaluate_hidden_batch(
        self,
        command: str | list[str],
        *,
        timeout_ms: int | None = None,
    ) -> list[ExecResult]:
        """Grade every rollout in the group concurrently with kernel MS_RDONLY hidden tests."""
        return self.exec_batch(command, timeout_ms=timeout_ms, mount_hidden_tests=True)

    def destroy_all(self) -> None:
        if not self.sandboxes:
            return
        ids = [sb.sandbox_id for sb in self.sandboxes if not sb._destroyed]
        if ids:
            self.sandboxes[0]._client.destroy_batch(ids)
            for sb in self.sandboxes:
                sb._destroyed = True

    def __enter__(self) -> SandboxGroup:
        return self

    def __exit__(self, *_: object) -> None:
        self.destroy_all()


class SandboxEngine:
    """High-level synchronous Kestrel CoW Snapshot-Fork Sandbox Engine."""

    def __init__(
        self,
        client: KestrelClient | None = None,
        *,
        daemon_url: str | None = None,
        data_dir: str | Path | None = None,
        unix_socket: str | Path | None = None,
        use_unix_socket: bool = False,
    ) -> None:
        self._owns_client = client is None
        self.client = client or KestrelClient(
            base_url=daemon_url,
            data_dir=data_dir,
            unix_socket=unix_socket,
            use_unix_socket=use_unix_socket,
        )

    @property
    def backend(self) -> str:
        return str(self.client.health()["sandbox_backend"])

    def prepare_snapshot(
        self,
        source_dir: str | Path,
        *,
        name: str | None = None,
        hidden_tests_dir: str | Path | None = None,
    ) -> Snapshot:
        src = Path(source_dir).resolve()
        raw = self.client.prepare_snapshot(
            name=name or src.name,
            source_dir=src,
            hidden_tests_dir=hidden_tests_dir,
        )
        return Snapshot(
            snapshot_id=raw["snapshot_id"],
            name=raw["name"],
            content_sha256=raw["content_sha256"],
            file_count=raw["file_count"],
            total_bytes=raw["total_bytes"],
            prepare_ms=raw["prepare_ms"],
            has_hidden_tests=raw.get("hidden_tests_path") is not None,
        )

    def fork_group(
        self,
        snapshot: Snapshot | str,
        count: int = 16,
        *,
        kv_prefix_id: str | None = None,
        policy: IsolationPolicy | None = None,
    ) -> SandboxGroup:
        snap_id = snapshot.snapshot_id if isinstance(snapshot, Snapshot) else snapshot
        resp = self.client.fork_batch(
            snapshot_id=snap_id,
            count=count,
            kv_prefix_id=kv_prefix_id,
            policy=policy.to_dict() if policy else None,
        )
        sandboxes = [
            Sandbox(
                sandbox_id=s["sandbox_id"],
                snapshot_id=s["snapshot_id"],
                parent_sandbox_id=s["parent_sandbox_id"],
                kv_prefix_id=s["kv_prefix_id"],
                turn_index=s["turn_index"],
                layer_depth=s["layer_depth"],
                backend=s["backend"],
                fork_ms=s["fork_ms"],
                has_hidden_tests=s["has_hidden_tests"],
                _client=self.client,
            )
            for s in resp["sandboxes"]
        ]
        return SandboxGroup(
            sandboxes=sandboxes,
            total_fork_ms=resp["total_fork_ms"],
            mean_fork_ms=resp["mean_fork_ms"],
            backend=resp["backend"],
            checkpoint_layer_id=resp.get("checkpoint_layer_id"),
        )

    def fork(
        self,
        snapshot: Snapshot | str,
        *,
        kv_prefix_id: str | None = None,
        policy: IsolationPolicy | None = None,
    ) -> Sandbox:
        return self.fork_group(snapshot, count=1, kv_prefix_id=kv_prefix_id, policy=policy)[0]

    def exec_batch(self, items: list[dict[str, Any]]) -> list[ExecResult]:
        """Execute commands across multiple sandboxes concurrently in a single Rust daemon call."""
        resp = self.client.exec_batch(items)
        return [ExecResult(**r) for r in resp["results"]]

    def close(self) -> None:
        if self._owns_client:
            self.client.close()

    def __enter__(self) -> SandboxEngine:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class AsyncSandbox:
    """Async handle to an isolated CoW sandbox fork for parallel multi-turn RL rollouts."""

    def __init__(self, raw: dict[str, Any], client: AsyncKestrelClient) -> None:
        self.sandbox_id: str = raw["sandbox_id"]
        self.snapshot_id: str = raw["snapshot_id"]
        self.parent_sandbox_id: str | None = raw["parent_sandbox_id"]
        self.kv_prefix_id: str = raw["kv_prefix_id"]
        self.turn_index: int = raw["turn_index"]
        self.layer_depth: int = raw["layer_depth"]
        self.backend: str = raw["backend"]
        self.fork_ms: float = raw["fork_ms"]
        self.has_hidden_tests: bool = raw["has_hidden_tests"]
        self._client = client
        self._destroyed = False

    async def exec(
        self,
        command: str,
        *,
        args: list[str] | None = None,
        shell: bool = True,
        cwd_rel: str | None = None,
        env: dict[str, str] | None = None,
        timeout_ms: int | None = None,
    ) -> ExecResult:
        raw = await self._client.exec_sandbox(
            self.sandbox_id,
            command=command,
            args=args,
            shell=shell,
            cwd_rel=cwd_rel,
            env=env,
            timeout_ms=timeout_ms,
            mount_hidden_tests=False,
        )
        return ExecResult(**raw)

    async def evaluate_hidden(
        self,
        command: str,
        *,
        args: list[str] | None = None,
        shell: bool = True,
        env: dict[str, str] | None = None,
        timeout_ms: int | None = None,
    ) -> ExecResult:
        raw = await self._client.exec_sandbox(
            self.sandbox_id,
            command=command,
            args=args,
            shell=shell,
            env=env,
            timeout_ms=timeout_ms,
            mount_hidden_tests=True,
        )
        return ExecResult(**raw)

    async def write_file(self, rel_path: str, content: str) -> None:
        await self._client.write_file(self.sandbox_id, rel_path, content)

    async def read_file(self, rel_path: str) -> str:
        return str((await self._client.read_file(self.sandbox_id, rel_path))["content"])

    async def diff(self) -> list[DiffEntry]:
        return [DiffEntry(**item) for item in await self._client.diff_sandbox(self.sandbox_id)]

    async def branch(
        self,
        count: int = 4,
        *,
        turn_index: int | None = None,
        kv_prefix_id: str | None = None,
        keep_parent_active: bool = True,
    ) -> tuple[list[AsyncSandbox], float]:
        resp = await self._client.tree_branch(
            parent_sandbox_id=self.sandbox_id,
            count=count,
            turn_index=turn_index if turn_index is not None else self.turn_index + 1,
            parent_kv_prefix_id=kv_prefix_id or self.kv_prefix_id,
            keep_parent_active=keep_parent_active,
        )
        return [AsyncSandbox(s, self._client) for s in resp["sandboxes"]], float(
            resp["total_fork_ms"]
        )

    async def destroy(self) -> None:
        if not self._destroyed:
            await self._client.destroy_sandbox(self.sandbox_id)
            self._destroyed = True


class AsyncSandboxEngine:
    """Async Kestrel SandboxEngine for high-concurrency GRPO rollout loops."""

    def __init__(
        self,
        client: AsyncKestrelClient | None = None,
        *,
        daemon_url: str | None = None,
        data_dir: str | Path | None = None,
        unix_socket: str | Path | None = None,
        use_unix_socket: bool = False,
    ) -> None:
        self._owns_client = client is None
        self.client = client or AsyncKestrelClient(
            base_url=daemon_url,
            data_dir=data_dir,
            unix_socket=unix_socket,
            use_unix_socket=use_unix_socket,
        )

    async def exec_batch(self, items: list[dict[str, Any]]) -> list[ExecResult]:
        """Execute commands across multiple sandboxes concurrently in one Rust daemon call."""
        resp = await self.client.exec_batch(items)
        return [ExecResult(**r) for r in resp["results"]]

    async def prepare_snapshot(
        self,
        source_dir: str | Path,
        *,
        name: str | None = None,
        hidden_tests_dir: str | Path | None = None,
    ) -> Snapshot:
        src = Path(source_dir).resolve()
        raw = await self.client.prepare_snapshot(
            name=name or src.name,
            source_dir=src,
            hidden_tests_dir=hidden_tests_dir,
        )
        return Snapshot(
            snapshot_id=raw["snapshot_id"],
            name=raw["name"],
            content_sha256=raw["content_sha256"],
            file_count=raw["file_count"],
            total_bytes=raw["total_bytes"],
            prepare_ms=raw["prepare_ms"],
            has_hidden_tests=raw.get("hidden_tests_path") is not None,
        )

    async def fork_group(
        self,
        snapshot: Snapshot | str,
        count: int = 16,
        *,
        kv_prefix_id: str | None = None,
        policy: IsolationPolicy | None = None,
    ) -> tuple[list[AsyncSandbox], float]:
        snap_id = snapshot.snapshot_id if isinstance(snapshot, Snapshot) else snapshot
        resp = await self.client.fork_batch(
            snapshot_id=snap_id,
            count=count,
            kv_prefix_id=kv_prefix_id,
            policy=policy.to_dict() if policy else None,
        )
        return [AsyncSandbox(s, self.client) for s in resp["sandboxes"]], float(
            resp["total_fork_ms"]
        )

    async def aclose(self) -> None:
        if self._owns_client:
            await self.client.aclose()

    async def __aenter__(self) -> AsyncSandboxEngine:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()
