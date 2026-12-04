"""Kestrel Developer CLI — `kestrel-rl init | preflight | bench | daemon | status`."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import yaml
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from kestrel.client import KestrelClient, find_kestrel_binary
from kestrel.preflight.audit import run_preflight
from kestrel.preflight.mismatch_compiler import PrecisionFormat

console = Console()

DEFAULT_KESTREL_YAML = """# Kestrel Agentic Post-Training Runtime Configuration
version: 1
project: my-agentic-rl-run

sandbox:
  backend: auto            # auto -> overlay_fs_kernel -> reflink_cow -> firecracker_micro_vm
  isolate_network: true
  isolate_pid: true
  enable_seccomp: true
  sanitize_env: true
  timeout_ms: 30000

preflight:
  template_preset: chatml  # chatml | qwen3 | llama3 | deepseek
  target_precision: nvfp4  # nvfp4 | fp8_e4m3 | fp8_e5m2 | int8 | bf16
  kl_budget: 0.005
  run_security_audit: true

guardian:
  max_kl_warn: 0.025
  max_kl_rollback: 0.08
  min_entropy: 0.08
  canary_every_n_steps: 25

router:
  daemon_url: http://127.0.0.1:7890
  quorum_ratio: 0.75
  straggler_median_multiplier: 2.2
"""


def _cmd_init(args: argparse.Namespace) -> int:
    out = Path(args.path)
    if out.exists() and not args.force:
        console.print(f"[yellow]Config already exists at {out} (use --force to overwrite).[/yellow]")
        return 1
    out.write_text(DEFAULT_KESTREL_YAML, encoding="utf-8")
    console.print(
        Panel.fit(
            f"[bold green]Initialized Kestrel workspace config:[/bold green] [cyan]{out}[/cyan]\n\n"
            "Next steps:\n"
            "  1. Run [bold]kestrel-rl preflight[/bold] to verify 0% loss-mask leakage, compile mixed-precision,\n"
            "     and probe sandbox anti-reward-hack isolation.\n"
            "  2. Run [bold]kestrel-rl bench[/bold] to benchmark native Linux kernel OverlayFS CoW forks.\n"
            "  3. Run [bold]kestrel-rl daemon[/bold] to start the Rust runtime & Mission Control dashboard.",
            title="[bold #ff8c24]KESTREL[/bold #ff8c24]",
            border_style="cyan",
        )
    )
    return 0


def _cmd_preflight(args: argparse.Namespace) -> int:
    if not args.json:
        console.print("[bold cyan]Running Kestrel Zero-Collapse Pre-Flight Audit...[/bold cyan]")

    tokenizer = None
    if args.hf_model:
        try:
            from transformers import AutoTokenizer
        except ImportError:
            msg = "Install kestrel-rl[torch] (or transformers) to use --hf-model."
            if args.json:
                print(json.dumps({"passed": False, "error": msg}))
            else:
                console.print(msg, style="red", markup=False)
            return 2
        from kestrel.preflight.loss_mask_xray import HFTokenizerAdapter

        tokenizer = HFTokenizerAdapter(
            AutoTokenizer.from_pretrained(args.hf_model),
            preset=args.template,
        )

    report = run_preflight(
        tokenizer=tokenizer,
        template_preset=args.template,
        target_precision=PrecisionFormat(args.precision),
        kl_budget=args.kl_budget,
        run_security_audit=not args.skip_security,
        source_dir=args.source_dir,
        hidden_tests_dir=args.hidden_tests_dir,
    )

    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
        return 0 if report.passed else 2

    # 1. Loss-Mask X-Ray table
    lm = report.loss_mask
    t_lm = Table(title="1. Loss-Mask X-Ray (TBDL Detector)", border_style="cyan")
    t_lm.add_column("Metric", style="bold")
    t_lm.add_column("Measured", justify="right")
    t_lm.add_column("Status", justify="center")
    t_lm.add_row("System Token Leakage", f"{lm.system_leak_pct:.2f}%", "[green]PASS[/green]" if lm.system_leak_pct == 0 else "[red]LEAK[/red]")
    t_lm.add_row("User Token Leakage", f"{lm.user_leak_pct:.2f}%", "[green]PASS[/green]" if lm.user_leak_pct == 0 else "[red]LEAK[/red]")
    t_lm.add_row("Tool Output Leakage", f"{lm.tool_leak_pct:.2f}%", "[green]PASS[/green]" if lm.tool_leak_pct == 0 else "[red]LEAK[/red]")
    t_lm.add_row("Assistant Loss Coverage", f"{lm.assistant_coverage_pct:.2f}%", "[green]PASS[/green]" if lm.assistant_coverage_pct >= 95 else "[red]FAIL[/red]")
    t_lm.add_row("Turn EOS Coverage", f"{lm.eos_coverage_pct:.2f}%", "[green]PASS[/green]" if lm.eos_coverage_pct == 100 else "[red]FAIL[/red]")
    t_lm.add_row("Retokenization Drift", str(lm.boundary_drift_trajectories), "[green]PASS[/green]" if lm.boundary_drift_trajectories == 0 else "[red]DRIFT[/red]")
    console.print(t_lm)

    # 2. Per-Layer Mismatch Compiler table
    mp = report.mismatch_plan
    t_mp = Table(
        title=(
            f"2. Per-Layer Mismatch Compiler (target={mp.target_format.value}, "
            f"KL {mp.baseline_uniform_kl:.5f} -> {mp.compiled_total_kl:.5f} <= {mp.kl_budget}, "
            f"est. {mp.estimated_speedup_vs_bf16:.2f}x vs BF16)"
        ),
        border_style="magenta",
    )
    t_mp.add_column("Layer", style="bold")
    t_mp.add_column("Kurtosis", justify="right")
    t_mp.add_column("Selected", justify="center")
    t_mp.add_column("Decision")
    for lr in mp.layer_results:
        if lr.is_outlier or args.verbose:
            style = "yellow" if lr.is_outlier else "green"
            t_mp.add_row(lr.layer_name, f"{lr.kurtosis:.1f}", f"[{style}]{lr.selected_format.value}[/{style}]", lr.reason)
    if not mp.outlier_layers and not args.verbose:
        t_mp.add_row("(all layers)", "—", f"[green]{mp.target_format.value}[/green]", "No outlier layers needed promotion")
    console.print(t_mp)

    # 3. Anti-Reward-Hack Security Harness table
    if report.security is not None:
        sec = report.security
        t_sec = Table(title=f"3. Anti-Reward-Hack Sandbox Audit (backend={sec.backend})", border_style="yellow")
        t_sec.add_column("Adversarial Probe", style="bold")
        t_sec.add_column("Enforced By")
        t_sec.add_column("Result", justify="center")
        t_sec.add_column("Evidence")
        for p in sec.probes:
            t_sec.add_row(
                p.name,
                p.enforced_by,
                "[green]BLOCKED[/green]" if p.passed else "[red]VULNERABLE[/red]",
                p.detail[:75],
            )
        console.print(t_sec)

    if args.export_precision:
        out_p = Path(args.export_precision)
        out_p.write_text(yaml.safe_dump(mp.to_dict(), sort_keys=False), encoding="utf-8")
        console.print(f"[cyan]Exported mixed-precision rollout config -> {out_p}[/cyan]")

    verdict = (
        f"[bold green]PRE-FLIGHT PASSED[/bold green] in {report.duration_secs:.2f}s — Safe to launch RL training."
        if report.passed
        else f"[bold red]PRE-FLIGHT BLOCKED[/bold red] in {report.duration_secs:.2f}s — Fix critical violations before spending GPU compute."
    )
    console.print(Panel.fit(verdict, border_style="green" if report.passed else "red"))
    return 0 if report.passed else 2


def _cmd_bench(args: argparse.Namespace) -> int:
    binary = find_kestrel_binary()
    cmd = [
        str(binary),
        "bench-sandbox",
        "--files",
        str(args.files),
        "--forks",
        str(args.forks),
        "--tree-branches",
        str(args.tree_branches),
    ]
    if args.json:
        cmd.append("--json")
    return subprocess.call(cmd)


def _cmd_daemon(args: argparse.Namespace) -> int:
    binary = find_kestrel_binary()
    cmd = [
        str(binary),
        "daemon",
        "--host",
        args.host,
        "--port",
        str(args.port),
    ]
    if args.unix_socket:
        cmd.extend(["--unix-socket", args.unix_socket])
    if args.data_dir:
        cmd.extend(["--data-dir", args.data_dir])
    return subprocess.call(cmd)


def _cmd_status(args: argparse.Namespace) -> int:
    with KestrelClient(base_url=args.url, unix_socket=args.unix_socket, auto_start=False) as client:
        data = client.telemetry()
    if args.json:
        print(json.dumps(data, indent=2))
        return 0
    prof = data["profiler"]
    rec = prof["recommendation"]
    console.print(
        Panel.fit(
            f"[bold]Kestrel v{data['version']}[/bold] (up {data['uptime_secs']}s) · Backend: [cyan]{data['sandbox_backend']}[/cyan]\n"
            f"Sandboxes: active={data['active_sandboxes']}, total_forks={data['total_forks']} "
            f"(mean [green]{data['mean_fork_ms']:.2f} ms[/green]), tree_branches={data['total_tree_branches']}\n"
            f"Router: {data['router']['healthy_workers']}/{data['router']['total_workers']} workers healthy, "
            f"KV prefix hit=[cyan]{data['router']['prefix_hit_rate']*100:.1f}%[/cyan], "
            f"stragglers_cut={data['router']['stragglers_cut']}, spot_failovers={data['router']['spot_failovers']}\n"
            f"GPU Efficiency: [bold]{prof['gpu_utilization_efficiency_pct']:.1f}%[/bold] · "
            f"Bottleneck: [yellow]{rec['dominant_stage']}[/yellow] ({rec['dominant_share_pct']:.1f}%)",
            title="[bold #ff8c24]KESTREL LIVE STATUS[/bold #ff8c24]",
            border_style="cyan",
        )
    )
    return 0


def _cmd_metrics(args: argparse.Namespace) -> int:
    with KestrelClient(base_url=args.url, unix_socket=args.unix_socket, auto_start=False) as client:
        print(client.metrics_prometheus(), end="")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="kestrel-rl",
        description="Kestrel — Ultra-light Rust + Python runtime for Agentic Post-Training",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init", help="Generate a starter kestrel.yaml configuration")
    p_init.add_argument("--path", default="kestrel.yaml")
    p_init.add_argument("--force", action="store_true")
    p_init.set_defaults(func=_cmd_init)

    p_pre = sub.add_parser("preflight", help="Run the Zero-Collapse Pre-Flight Audit (<2 min gate)")
    p_pre.add_argument("--hf-model", default=None, help="Hugging Face AutoTokenizer model ID or local path")
    p_pre.add_argument("--template", default="chatml", choices=["chatml", "qwen3", "llama3", "deepseek"])
    p_pre.add_argument("--precision", default="nvfp4", choices=["nvfp4", "fp8_e4m3", "fp8_e5m2", "int8", "bf16"])
    p_pre.add_argument("--kl-budget", type=float, default=0.005)
    p_pre.add_argument("--source-dir", default=None)
    p_pre.add_argument("--hidden-tests-dir", default=None)
    p_pre.add_argument("--skip-security", action="store_true")
    p_pre.add_argument("--export-precision", default=None, help="Write compiled mixed-precision YAML to path")
    p_pre.add_argument("--verbose", action="store_true")
    p_pre.add_argument("--json", action="store_true")
    p_pre.set_defaults(func=_cmd_preflight)

    p_bench = sub.add_parser("bench", help="Benchmark native CoW OverlayFS Snapshot-Fork vs full copy")
    p_bench.add_argument("--files", type=int, default=500)
    p_bench.add_argument("--forks", type=int, default=16)
    p_bench.add_argument("--tree-branches", type=int, default=8)
    p_bench.add_argument("--json", action="store_true")
    p_bench.set_defaults(func=_cmd_bench)

    p_daemon = sub.add_parser("daemon", help="Launch Kestrel Rust runtime daemon & live web dashboard")
    p_daemon.add_argument("--host", default="127.0.0.1")
    p_daemon.add_argument("--port", type=int, default=7890)
    p_daemon.add_argument("--unix-socket", default=None, help="Optional Unix domain socket path for zero-TCP IPC")
    p_daemon.add_argument("--data-dir", default=None)
    p_daemon.set_defaults(func=_cmd_daemon)

    p_st = sub.add_parser("status", help="Inspect live daemon telemetry and bottleneck report")
    p_st.add_argument("--url", default="http://127.0.0.1:7890")
    p_st.add_argument("--unix-socket", default=None)
    p_st.add_argument("--json", action="store_true")
    p_st.set_defaults(func=_cmd_status)

    p_met = sub.add_parser("metrics", help="Print live Prometheus /metrics exposition text")
    p_met.add_argument("--url", default="http://127.0.0.1:7890")
    p_met.add_argument("--unix-socket", default=None)
    p_met.set_defaults(func=_cmd_metrics)

    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
