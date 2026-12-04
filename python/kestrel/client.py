"""Low-latency HTTP client and lifecycle manager for the Kestrel Rust daemon."""

from __future__ import annotations

import atexit
import os
import shutil
import socket
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import httpx


def find_kestrel_binary() -> Path:
    """Locate the compiled single-binary Rust `kestrel` executable."""
    env_bin = os.environ.get("KESTREL_BIN")
    if env_bin:
        p = Path(env_bin)
        if p.exists() and os.access(p, os.X_OK):
            return p

    # Check repo build outputs relative to this package
    repo_root = Path(__file__).resolve().parents[2]
    for rel in ("target/release/kestrel", "target/debug/kestrel"):
        cand = repo_root / rel
        if cand.exists() and os.access(cand, os.X_OK):
            return cand

    which = shutil.which("kestrel")
    if which:
        return Path(which)

    raise FileNotFoundError(
        "Could not locate the compiled `kestrel` Rust binary. "
        "Run `cargo build --release --bin kestrel` or set KESTREL_BIN=/path/to/kestrel."
    )


def _pick_free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


class KestrelDaemonProcess:
    """Manages an embedded local `kestrel daemon` subprocess (TCP and/or Unix Domain Socket)."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int | None = None,
        data_dir: str | Path | None = None,
        worker_heartbeat_timeout_ms: int = 15_000,
        unix_socket: str | Path | None = None,
        use_unix_socket: bool = False,
    ) -> None:
        self.host = host
        self._owned_tmp = data_dir is None
        self.data_dir = (
            Path(data_dir)
            if data_dir is not None
            else Path(tempfile.mkdtemp(prefix="kestrel-daemon-"))
        )
        self.worker_heartbeat_timeout_ms = worker_heartbeat_timeout_ms
        if unix_socket is not None:
            self.unix_socket: Path | None = Path(unix_socket)
        elif use_unix_socket and os.name == "posix":
            self.unix_socket = self.data_dir / "kestrel.sock"
        else:
            self.unix_socket = None

        if self.unix_socket is not None and port is None:
            self.port = 0
            self.base_url = "http://kestrel.local"
        else:
            self.port = port if port is not None else _pick_free_port(host)
            self.base_url = f"http://{self.host}:{self.port}"
        self._proc: subprocess.Popen[bytes] | None = None

    def start(self, timeout_s: float = 10.0) -> str:
        if self._proc is not None and self._proc.poll() is None:
            return self.base_url

        binary = find_kestrel_binary()
        cmd = [
            str(binary),
            "daemon",
            "--host",
            self.host,
            "--port",
            str(self.port),
            "--data-dir",
            str(self.data_dir),
            "--worker-heartbeat-timeout-ms",
            str(self.worker_heartbeat_timeout_ms),
        ]
        if self.unix_socket is not None:
            cmd.extend(["--unix-socket", str(self.unix_socket)])
        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        atexit.register(self.stop)

        transport = (
            httpx.HTTPTransport(uds=str(self.unix_socket))
            if self.unix_socket is not None
            else None
        )
        deadline = time.monotonic() + timeout_s
        last_err: Exception | None = None
        with httpx.Client(base_url=self.base_url, transport=transport, timeout=0.5) as probe:
            while time.monotonic() < deadline:
                if self._proc.poll() is not None:
                    stderr = (
                        self._proc.stderr.read().decode("utf-8", errors="replace")
                        if self._proc.stderr
                        else ""
                    )
                    raise RuntimeError(f"kestrel daemon exited prematurely: {stderr}")
                try:
                    r = probe.get("/v1/health")
                    if r.status_code == 200:
                        return self.base_url
                except Exception as e:
                    last_err = e
                time.sleep(0.03)

        self.stop()
        raise TimeoutError(f"Timed out waiting for kestrel daemon at {self.base_url}: {last_err}")

    def stop(self) -> None:
        if self._proc is not None:
            if self._proc.poll() is None:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
                    self._proc.wait(timeout=2.0)
            self._proc = None
        if self._owned_tmp and self.data_dir.exists():
            shutil.rmtree(self.data_dir, ignore_errors=True)

    def __enter__(self) -> KestrelDaemonProcess:
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()


class KestrelClient:
    """Synchronous client for the Kestrel Rust runtime daemon (TCP or zero-TCP Unix Domain Socket)."""

    def __init__(
        self,
        base_url: str | None = None,
        auto_start: bool = True,
        data_dir: str | Path | None = None,
        timeout: float = 60.0,
        unix_socket: str | Path | None = None,
        use_unix_socket: bool = False,
    ) -> None:
        self._daemon: KestrelDaemonProcess | None = None
        resolved_uds: Path | None = Path(unix_socket) if unix_socket is not None else None
        if base_url is None and resolved_uds is None:
            if not auto_start:
                env_uds = os.environ.get("KESTREL_UNIX_SOCKET")
                if env_uds:
                    resolved_uds = Path(env_uds)
                    base_url = "http://kestrel.local"
                else:
                    base_url = os.environ.get("KESTREL_URL", "http://127.0.0.1:7890")
            else:
                self._daemon = KestrelDaemonProcess(
                    data_dir=data_dir,
                    use_unix_socket=use_unix_socket,
                )
                base_url = self._daemon.start()
                resolved_uds = self._daemon.unix_socket
        elif resolved_uds is not None:
            if auto_start and not resolved_uds.exists():
                self._daemon = KestrelDaemonProcess(
                    data_dir=data_dir,
                    unix_socket=resolved_uds,
                )
                base_url = self._daemon.start()
            else:
                base_url = base_url or "http://kestrel.local"

        self.unix_socket: Path | None = resolved_uds
        self.base_url = (base_url or "http://kestrel.local").rstrip("/")
        transport = (
            httpx.HTTPTransport(uds=str(resolved_uds)) if resolved_uds is not None else None
        )
        self._http = httpx.Client(base_url=self.base_url, transport=transport, timeout=timeout)

    def close(self) -> None:
        self._http.close()
        if self._daemon is not None:
            self._daemon.stop()
            self._daemon = None

    def __enter__(self) -> KestrelClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _req(self, method: str, path: str, **kwargs: Any) -> Any:
        resp = self._http.request(method, path, **kwargs)
        if resp.status_code >= 400:
            detail = resp.text
            try:
                detail = resp.json().get("error", detail)
            except Exception:
                pass
            raise RuntimeError(f"Kestrel API {method} {path} failed ({resp.status_code}): {detail}")
        return resp.json()

    # Health, Telemetry & Prometheus Metrics
    def health(self) -> dict[str, Any]:
        return self._req("GET", "/v1/health")

    def telemetry(self) -> dict[str, Any]:
        return self._req("GET", "/v1/telemetry")

    def metrics_prometheus(self) -> str:
        """Fetch raw Prometheus 0.0.4 text exposition metrics from `GET /metrics`."""
        resp = self._http.get("/metrics")
        resp.raise_for_status()
        return resp.text

    # Snapshots & Sandboxes
    def prepare_snapshot(
        self,
        name: str,
        source_dir: str | Path,
        hidden_tests_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "name": name,
            "source_dir": str(Path(source_dir).resolve()),
        }
        if hidden_tests_dir is not None:
            payload["hidden_tests_dir"] = str(Path(hidden_tests_dir).resolve())
        return self._req("POST", "/v1/snapshots", json=payload)

    def list_snapshots(self) -> list[dict[str, Any]]:
        return self._req("GET", "/v1/snapshots")

    def fork_batch(
        self,
        snapshot_id: str,
        count: int = 1,
        kv_prefix_id: str | None = None,
        policy: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"snapshot_id": snapshot_id, "count": count}
        if kv_prefix_id is not None:
            payload["kv_prefix_id"] = kv_prefix_id
        if policy is not None:
            payload["policy"] = policy
        return self._req("POST", "/v1/sandboxes/fork", json=payload)

    def tree_branch(
        self,
        parent_sandbox_id: str,
        count: int = 4,
        turn_index: int = 1,
        parent_kv_prefix_id: str | None = None,
        keep_parent_active: bool = True,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "parent_sandbox_id": parent_sandbox_id,
            "count": count,
            "turn_index": turn_index,
            "keep_parent_active": keep_parent_active,
        }
        if parent_kv_prefix_id is not None:
            payload["parent_kv_prefix_id"] = parent_kv_prefix_id
        return self._req("POST", "/v1/sandboxes/branch", json=payload)

    def exec_sandbox(
        self,
        sandbox_id: str,
        command: str,
        args: list[str] | None = None,
        shell: bool = True,
        cwd_rel: str | None = None,
        env: dict[str, str] | None = None,
        timeout_ms: int | None = None,
        mount_hidden_tests: bool = False,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "command": command,
            "args": args or [],
            "shell": shell,
            "env": env or {},
            "mount_hidden_tests": mount_hidden_tests,
        }
        if cwd_rel is not None:
            payload["cwd_rel"] = cwd_rel
        if timeout_ms is not None:
            payload["timeout_ms"] = timeout_ms
        return self._req("POST", f"/v1/sandboxes/{sandbox_id}/exec", json=payload)

    def exec_batch(self, items: list[dict[str, Any]]) -> dict[str, Any]:
        """Execute commands across multiple sandboxes concurrently in one daemon roundtrip."""
        return self._req("POST", "/v1/sandboxes/exec_batch", json={"items": items})

    def write_file(self, sandbox_id: str, rel_path: str, content: str) -> dict[str, Any]:
        return self._req(
            "POST",
            f"/v1/sandboxes/{sandbox_id}/write",
            json={"rel_path": rel_path, "content": content},
        )

    def read_file(self, sandbox_id: str, rel_path: str) -> dict[str, Any]:
        return self._req(
            "POST",
            f"/v1/sandboxes/{sandbox_id}/read",
            json={"rel_path": rel_path},
        )

    def diff_sandbox(self, sandbox_id: str) -> list[dict[str, Any]]:
        return self._req("GET", f"/v1/sandboxes/{sandbox_id}/diff")

    def destroy_sandbox(self, sandbox_id: str) -> dict[str, Any]:
        return self._req("DELETE", f"/v1/sandboxes/{sandbox_id}")

    def destroy_batch(self, sandbox_ids: list[str]) -> dict[str, Any]:
        """Destroy multiple sandboxes in a single daemon roundtrip."""
        return self._req("POST", "/v1/sandboxes/destroy_batch", json={"sandbox_ids": sandbox_ids})

    # Profiler
    def record_stage(
        self,
        stage: str,
        duration_ms: float,
        step: int | None = None,
        tokens: int | None = None,
        metadata: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "stage": stage,
            "duration_ms": float(duration_ms),
            "metadata": metadata or {},
        }
        if step is not None:
            payload["step"] = step
        if tokens is not None:
            payload["tokens"] = tokens
        return self._req("POST", "/v1/profiler/sample", json=payload)

    def profiler_report(self) -> dict[str, Any]:
        return self._req("GET", "/v1/profiler/report")

    def profiler_reset(self) -> dict[str, Any]:
        return self._req("POST", "/v1/profiler/reset")

    # Router & Straggler Killer
    def register_worker(
        self,
        worker_id: str,
        endpoint: str,
        engine: str = "vllm",
        max_concurrent: int = 64,
        spot_instance: bool = False,
        tags: list[str] | None = None,
    ) -> dict[str, Any]:
        return self._req(
            "POST",
            "/v1/router/workers",
            json={
                "worker_id": worker_id,
                "endpoint": endpoint,
                "engine": engine,
                "max_concurrent": max_concurrent,
                "spot_instance": spot_instance,
                "tags": tags or [],
            },
        )

    def list_workers(self) -> list[dict[str, Any]]:
        return self._req("GET", "/v1/router/workers")

    def worker_heartbeat(self, worker_id: str) -> dict[str, Any]:
        return self._req("POST", f"/v1/router/workers/{worker_id}/heartbeat")

    def drain_worker(self, worker_id: str) -> dict[str, Any]:
        return self._req("POST", f"/v1/router/workers/{worker_id}/drain")

    def report_worker_error(self, worker_id: str, cooldown_ms: int | None = None) -> dict[str, Any]:
        payload = {"cooldown_ms": cooldown_ms} if cooldown_ms is not None else {}
        return self._req("POST", f"/v1/router/workers/{worker_id}/error", json=payload)

    def evict_worker(self, worker_id: str) -> dict[str, Any]:
        return self._req("POST", f"/v1/router/workers/{worker_id}/evict")

    def route_session(
        self,
        session_id: str,
        prefix_key: list[str],
        estimated_prefix_tokens: int = 0,
        group_id: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "session_id": session_id,
            "prefix_key": prefix_key,
            "estimated_prefix_tokens": estimated_prefix_tokens,
        }
        if group_id is not None:
            payload["group_id"] = group_id
        return self._req("POST", "/v1/router/route", json=payload)

    def complete_session(
        self, session_id: str, latency_ms: float, group_id: str | None = None
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "session_id": session_id,
            "latency_ms": float(latency_ms),
        }
        if group_id is not None:
            payload["group_id"] = group_id
        return self._req("POST", "/v1/router/complete", json=payload)

    def register_group(self, group_id: str, policy: dict[str, Any] | None = None) -> dict[str, Any]:
        return self._req(
            "POST",
            "/v1/router/groups",
            json={"group_id": group_id, "policy": policy or {}},
        )

    def report_group_progress(
        self,
        group_id: str,
        session_id: str,
        completed_turns: int,
        sandbox_id: str | None = None,
        partial_reward: float | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "session_id": session_id,
            "completed_turns": completed_turns,
        }
        if sandbox_id is not None:
            payload["sandbox_id"] = sandbox_id
        if partial_reward is not None:
            payload["partial_reward"] = partial_reward
        return self._req("POST", f"/v1/router/groups/{group_id}/progress", json=payload)

    def evaluate_stragglers(self, group_id: str) -> dict[str, Any]:
        return self._req("POST", f"/v1/router/groups/{group_id}/stragglers")

    def list_checkpoints(self) -> list[dict[str, Any]]:
        return self._req("GET", "/v1/router/checkpoints")

    def router_stats(self) -> dict[str, Any]:
        return self._req("GET", "/v1/router/stats")

    # Guardian telemetry feed
    def push_guardian_step(self, report: dict[str, Any]) -> dict[str, Any]:
        return self._req("POST", "/v1/guardian/step", json=report)


class AsyncKestrelClient:
    """High-concurrency async client for the Kestrel Rust runtime daemon (TCP or UDS)."""

    def __init__(
        self,
        base_url: str | None = None,
        auto_start: bool = True,
        data_dir: str | Path | None = None,
        timeout: float = 60.0,
        unix_socket: str | Path | None = None,
        use_unix_socket: bool = False,
    ) -> None:
        self._daemon: KestrelDaemonProcess | None = None
        resolved_uds: Path | None = Path(unix_socket) if unix_socket is not None else None
        if base_url is None and resolved_uds is None:
            if not auto_start:
                env_uds = os.environ.get("KESTREL_UNIX_SOCKET")
                if env_uds:
                    resolved_uds = Path(env_uds)
                    base_url = "http://kestrel.local"
                else:
                    base_url = os.environ.get("KESTREL_URL", "http://127.0.0.1:7890")
            else:
                self._daemon = KestrelDaemonProcess(
                    data_dir=data_dir,
                    use_unix_socket=use_unix_socket,
                )
                base_url = self._daemon.start()
                resolved_uds = self._daemon.unix_socket
        elif resolved_uds is not None:
            if auto_start and not resolved_uds.exists():
                self._daemon = KestrelDaemonProcess(
                    data_dir=data_dir,
                    unix_socket=resolved_uds,
                )
                base_url = self._daemon.start()
            else:
                base_url = base_url or "http://kestrel.local"

        self.unix_socket: Path | None = resolved_uds
        self.base_url = (base_url or "http://kestrel.local").rstrip("/")
        transport = (
            httpx.AsyncHTTPTransport(uds=str(resolved_uds)) if resolved_uds is not None else None
        )
        self._http = httpx.AsyncClient(
            base_url=self.base_url,
            transport=transport,
            timeout=timeout,
            limits=httpx.Limits(max_connections=256, max_keepalive_connections=64),
        )

    async def aclose(self) -> None:
        await self._http.aclose()
        if self._daemon is not None:
            self._daemon.stop()
            self._daemon = None

    async def __aenter__(self) -> AsyncKestrelClient:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    async def _req(self, method: str, path: str, **kwargs: Any) -> Any:
        resp = await self._http.request(method, path, **kwargs)
        if resp.status_code >= 400:
            detail = resp.text
            try:
                detail = resp.json().get("error", detail)
            except Exception:
                pass
            raise RuntimeError(f"Kestrel API {method} {path} failed ({resp.status_code}): {detail}")
        return resp.json()

    async def health(self) -> dict[str, Any]:
        return await self._req("GET", "/v1/health")

    async def telemetry(self) -> dict[str, Any]:
        return await self._req("GET", "/v1/telemetry")

    async def metrics_prometheus(self) -> str:
        resp = await self._http.get("/metrics")
        resp.raise_for_status()
        return resp.text

    async def prepare_snapshot(
        self,
        name: str,
        source_dir: str | Path,
        hidden_tests_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "name": name,
            "source_dir": str(Path(source_dir).resolve()),
        }
        if hidden_tests_dir is not None:
            payload["hidden_tests_dir"] = str(Path(hidden_tests_dir).resolve())
        return await self._req("POST", "/v1/snapshots", json=payload)

    async def fork_batch(
        self,
        snapshot_id: str,
        count: int = 1,
        kv_prefix_id: str | None = None,
        policy: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"snapshot_id": snapshot_id, "count": count}
        if kv_prefix_id is not None:
            payload["kv_prefix_id"] = kv_prefix_id
        if policy is not None:
            payload["policy"] = policy
        return await self._req("POST", "/v1/sandboxes/fork", json=payload)

    async def tree_branch(
        self,
        parent_sandbox_id: str,
        count: int = 4,
        turn_index: int = 1,
        parent_kv_prefix_id: str | None = None,
        keep_parent_active: bool = True,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "parent_sandbox_id": parent_sandbox_id,
            "count": count,
            "turn_index": turn_index,
            "keep_parent_active": keep_parent_active,
        }
        if parent_kv_prefix_id is not None:
            payload["parent_kv_prefix_id"] = parent_kv_prefix_id
        return await self._req("POST", "/v1/sandboxes/branch", json=payload)

    async def exec_sandbox(
        self,
        sandbox_id: str,
        command: str,
        args: list[str] | None = None,
        shell: bool = True,
        cwd_rel: str | None = None,
        env: dict[str, str] | None = None,
        timeout_ms: int | None = None,
        mount_hidden_tests: bool = False,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "command": command,
            "args": args or [],
            "shell": shell,
            "env": env or {},
            "mount_hidden_tests": mount_hidden_tests,
        }
        if cwd_rel is not None:
            payload["cwd_rel"] = cwd_rel
        if timeout_ms is not None:
            payload["timeout_ms"] = timeout_ms
        return await self._req("POST", f"/v1/sandboxes/{sandbox_id}/exec", json=payload)

    async def exec_batch(self, items: list[dict[str, Any]]) -> dict[str, Any]:
        return await self._req("POST", "/v1/sandboxes/exec_batch", json={"items": items})

    async def write_file(self, sandbox_id: str, rel_path: str, content: str) -> dict[str, Any]:
        return await self._req(
            "POST",
            f"/v1/sandboxes/{sandbox_id}/write",
            json={"rel_path": rel_path, "content": content},
        )

    async def read_file(self, sandbox_id: str, rel_path: str) -> dict[str, Any]:
        return await self._req(
            "POST",
            f"/v1/sandboxes/{sandbox_id}/read",
            json={"rel_path": rel_path},
        )

    async def diff_sandbox(self, sandbox_id: str) -> list[dict[str, Any]]:
        return await self._req("GET", f"/v1/sandboxes/{sandbox_id}/diff")

    async def destroy_sandbox(self, sandbox_id: str) -> dict[str, Any]:
        return await self._req("DELETE", f"/v1/sandboxes/{sandbox_id}")

    async def destroy_batch(self, sandbox_ids: list[str]) -> dict[str, Any]:
        return await self._req(
            "POST", "/v1/sandboxes/destroy_batch", json={"sandbox_ids": sandbox_ids}
        )

    async def record_stage(
        self,
        stage: str,
        duration_ms: float,
        step: int | None = None,
        tokens: int | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"stage": stage, "duration_ms": float(duration_ms)}
        if step is not None:
            payload["step"] = step
        if tokens is not None:
            payload["tokens"] = tokens
        return await self._req("POST", "/v1/profiler/sample", json=payload)

    async def profiler_report(self) -> dict[str, Any]:
        return await self._req("GET", "/v1/profiler/report")

    async def register_worker(self, **kwargs: Any) -> dict[str, Any]:
        return await self._req("POST", "/v1/router/workers", json=kwargs)

    async def drain_worker(self, worker_id: str) -> dict[str, Any]:
        return await self._req("POST", f"/v1/router/workers/{worker_id}/drain")

    async def report_worker_error(
        self, worker_id: str, cooldown_ms: int | None = None
    ) -> dict[str, Any]:
        payload = {"cooldown_ms": cooldown_ms} if cooldown_ms is not None else {}
        return await self._req("POST", f"/v1/router/workers/{worker_id}/error", json=payload)

    async def route_session(
        self,
        session_id: str,
        prefix_key: list[str],
        estimated_prefix_tokens: int = 0,
        group_id: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "session_id": session_id,
            "prefix_key": prefix_key,
            "estimated_prefix_tokens": estimated_prefix_tokens,
        }
        if group_id is not None:
            payload["group_id"] = group_id
        return await self._req("POST", "/v1/router/route", json=payload)

    async def complete_session(
        self, session_id: str, latency_ms: float, group_id: str | None = None
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"session_id": session_id, "latency_ms": float(latency_ms)}
        if group_id is not None:
            payload["group_id"] = group_id
        return await self._req("POST", "/v1/router/complete", json=payload)

    async def register_group(self, group_id: str, policy: dict[str, Any] | None = None) -> dict[str, Any]:
        return await self._req(
            "POST", "/v1/router/groups", json={"group_id": group_id, "policy": policy or {}}
        )

    async def report_group_progress(
        self,
        group_id: str,
        session_id: str,
        completed_turns: int,
        sandbox_id: str | None = None,
        partial_reward: float | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "session_id": session_id,
            "completed_turns": completed_turns,
        }
        if sandbox_id is not None:
            payload["sandbox_id"] = sandbox_id
        if partial_reward is not None:
            payload["partial_reward"] = partial_reward
        return await self._req("POST", f"/v1/router/groups/{group_id}/progress", json=payload)

    async def evaluate_stragglers(self, group_id: str) -> dict[str, Any]:
        return await self._req("POST", f"/v1/router/groups/{group_id}/stragglers")

    async def router_stats(self) -> dict[str, Any]:
        return await self._req("GET", "/v1/router/stats")

    async def push_guardian_step(self, report: dict[str, Any]) -> dict[str, Any]:
        return await self._req("POST", "/v1/guardian/step", json=report)
