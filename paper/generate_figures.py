#!/usr/bin/env python3
"""Generate IEEE-Standard Times New Roman (Liberation Serif) Vector Figures for Kestrel Paper.

Reads verified empirical measurements from `paper/results/experiment_results.json`
and outputs crisp vector PDF + 300 DPI PNG figures sized precisely for IEEEtran
single-column (3.45 in) and double-column (7.16 in) layouts.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import matplotlib.patches as patches
import matplotlib.pyplot as plt

matplotlib.use("Agg")

PAPER_DIR = Path(__file__).resolve().parent
RESULTS_PATH = PAPER_DIR / "results" / "experiment_results.json"
FIG_DIR = PAPER_DIR / "figures"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.2,
        "axes.titlesize": 8.6,
        "axes.labelsize": 8.2,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.0,
        "axes.linewidth": 0.75,
        "lines.linewidth": 1.35,
        "lines.markersize": 4.2,
        "axes.edgecolor": "#111111",
        "axes.facecolor": "#FFFFFF",
        "figure.facecolor": "#FFFFFF",
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def _save(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def make_fig1_architecture() -> None:
    """Fig. 1: Clean IEEE technical block diagram of Kestrel's single-binary runtime architecture."""
    fig, ax = plt.subplots(figsize=(7.16, 2.85))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 44)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc="#FFFFFF", ec="#111111", lw=0.85, title_sz=7.6, body_sz=6.4):
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.3,rounding_size=0.7", facecolor=fc, edgecolor=ec, linewidth=lw
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 2.1, title, ha="center", va="top", fontsize=title_sz, fontweight="bold", color="#111111")
        ax.text(x + w / 2, y + (h - 3.8) / 2, body, ha="center", va="center", fontsize=body_sz, color="#222222", linespacing=1.30)

    outer = patches.FancyBboxPatch(
        (1.5, 14.2), 97.0, 28.0, boxstyle="round,pad=0.35,rounding_size=0.9", facecolor="#F8F9FA", edgecolor="#111111", linewidth=1.1
    )
    ax.add_patch(outer)
    ax.text(50, 40.5, "KESTREL CORE RUNTIME  (Single 5.1 MB Rust Binary + Python SDK)", ha="center", va="center", fontsize=8.4, fontweight="bold", color="#111111")

    box(
        3.2, 16.0, 30.0, 22.0,
        "1. CoW Snapshot-Fork Engine",
        "• Content-addressed SHA-256 base\n"
        "• Single-threaded Linux ns-worker\n"
        "• OverlayFS + tmpfs (~0.12 ms/fork)\n"
        "• Freeze-and-branch FS+KV tree\n"
        "• MS_RDONLY hidden test harness\n"
        "• CLONE_NEWNET + Seccomp-BPF",
    )
    box(
        35.0, 16.0, 30.0, 22.0,
        "2. Zero-Collapse Safety Shield",
        "• Loss-Mask X-Ray (TBDL gate)\n"
        "• BPE boundary-drift detector\n"
        "• BF16/FP8/NVFP4 per-layer KL\n"
        "  outlier compiler\n"
        "• Schulman k3 KL & entropy guard\n"
        "• Brownfield Canaries + rollback",
    )
    box(
        66.8, 16.0, 30.0, 22.0,
        "3. Zero-GIL Router & Auto-Tuner",
        "• Radix Prefix-Tree KV affinity\n"
        "  (7.1–8.9 µs core latency)\n"
        "• Elastic spot-worker failover\n"
        "• Adaptive GRPO straggler killer\n"
        "  + partial trajectory checkpoints\n"
        "• 5-stage live bottleneck profiler",
    )

    box(
        3.2, 1.2, 44.0, 8.2,
        "Inference Engines (OpenAI / Prefix API)",
        "vLLM (APC)  ·  SGLang (RadixAttention)  ·  llama.cpp",
        fc="#F0F0F0", title_sz=7.5, body_sz=6.6,
    )
    box(
        52.8, 1.2, 44.0, 8.2,
        "Post-Training Trainers (10-Line Python Hook)",
        "TRL (GRPOTrainer)  ·  Halo / FSDP2  ·  Unsloth  ·  TorchTitan",
        fc="#F0F0F0", title_sz=7.5, body_sz=6.6,
    )

    arrow_kw = dict(arrowstyle="<->", color="#111111", lw=0.95, mutation_scale=9)
    ax.annotate("", xy=(25.2, 14.0), xytext=(25.2, 9.7), arrowprops=arrow_kw)
    ax.annotate("", xy=(74.8, 14.0), xytext=(74.8, 9.7), arrowprops=arrow_kw)
    ax.text(26.5, 11.8, "Radix KV Routing & Logprobs", fontsize=6.5, va="center", color="#333333")
    ax.text(76.1, 11.8, "Rewards, Profiler & Rollback", fontsize=6.5, va="center", color="#333333")

    _save(fig, "fig1_architecture")


def make_fig2_cow_scaling(data: dict) -> None:
    """Fig. 2: 3-panel empirical CoW sandbox scaling (repo size, group size, parallel exec)."""
    exp1 = data["exp1_cow_scaling"]
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.30))

    ax = axes[0]
    rs = exp1["repo_sweep"]
    files = [r["files"] for r in rs]
    copy_m = [r["copy_mean_ms"] for r in rs]
    copy_s = [r["copy_std_ms"] for r in rs]
    cow_m = [r["cow_mean_ms"] for r in rs]
    cow_s = [r["cow_std_ms"] for r in rs]
    tree_m = [r["tree_branch_8x_ms"] for r in rs]

    ax.errorbar(files, copy_m, yerr=copy_s, fmt="-s", color="#666666", capsize=2.2, label="Full Copy (16×)")
    ax.errorbar(files, cow_m, yerr=cow_s, fmt="-o", color="#111111", capsize=2.2, label="Kestrel CoW (16×)")
    ax.plot(files, tree_m, "--^", color="#1F4E79", label="Tree Branch (8×)")
    ax.set_yscale("log")
    ax.set_xlabel("Repository Size (files)")
    ax.set_ylabel("Batch Reset Latency (ms)")
    ax.set_title("(a) Repository Scale (G = 16)")
    ax.grid(True, which="major", linestyle=":", linewidth=0.5, color="#CCCCCC")
    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#CCCCCC", loc="center right")

    ax = axes[1]
    gs = exp1["group_sweep"]
    g_vals = [r["group_size"] for r in gs]
    g_tot = [r["cow_total_ms"] for r in gs]
    g_pf = [r["per_fork_ms"] for r in gs]
    ax.bar(range(len(g_vals)), g_tot, width=0.55, color="#111111", edgecolor="#111111")
    ax.set_xticks(range(len(g_vals)))
    ax.set_xticklabels([str(g) for g in g_vals])
    ax.set_xlabel("GRPO Group Size (G)")
    ax.set_ylabel("Total Fork Time (ms)")
    ax.set_title("(b) Group Scaling (500 files)")
    ax.grid(True, axis="y", linestyle=":", linewidth=0.5, color="#CCCCCC")
    for idx, (tot, pf) in enumerate(zip(g_tot, g_pf, strict=True)):
        ax.text(idx, tot + max(g_tot) * 0.03, f"{pf:.2f}ms", ha="center", va="bottom", fontsize=6.4, color="#222222")
    ax.set_ylim(0, max(g_tot) * 1.24)

    ax = axes[2]
    ps = exp1["parallel_sweep"]
    concs = [r["concurrency"] for r in ps]
    wall = [r["wall_ms"] for r in ps]
    seq = [r["sequential_equiv_ms"] for r in ps]
    ax.plot(concs, seq, "--s", color="#777777", label="Sequential Equiv.")
    ax.plot(concs, wall, "-o", color="#111111", label="Kestrel Parallel")
    ax.set_xlabel("Concurrent Sandboxes (C)")
    ax.set_ylabel("Wall-Clock Time (ms)")
    ax.set_title("(c) Parallel Tool Execution")
    ax.set_xticks(concs)
    ax.grid(True, linestyle=":", linewidth=0.5, color="#CCCCCC")
    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#CCCCCC", loc="upper left")

    fig.tight_layout(w_pad=1.2)
    _save(fig, "fig2_cow_scaling")


def make_fig3_kl_pareto(data: dict) -> None:
    """Fig. 3: Single-column dual-axis Mismatch Compiler Pareto frontier (Speedup & BF16 Outlier Count)."""
    pts = data["exp4_mismatch_pareto"]["fp8_e4m3"]
    fig, ax = plt.subplots(figsize=(3.45, 2.35))

    budgets = [p["kl_budget"] for p in pts]
    speedups = [p["speedup_vs_bf16"] for p in pts]
    compiled_kl = [p["compiled_kl"] for p in pts]
    bf16_cnt = [p["bf16_layers"] for p in pts]

    l1 = ax.plot(budgets, speedups, "-o", color="#111111", label="Compiled Speedup vs. BF16")
    ax.set_xscale("log")
    ax.set_xlabel(r"Allowed Aggregate KL Budget ($\epsilon_{\mathrm{KL}}$)")
    ax.set_ylabel("Est. Rollout Speedup (×)")
    ax.set_ylim(1.40, 2.12)
    ax.grid(True, which="major", linestyle=":", linewidth=0.5, color="#CCCCCC")

    for b, sp, n_bf in zip(budgets, speedups, bf16_cnt, strict=True):
        if b == 0.001:
            ax.annotate(f"{sp:.2f}× ({n_bf} BF16)", xy=(b, sp), xytext=(-2, 11),
                        textcoords="offset points", ha="left", fontsize=6.2, color="#111111")
        elif b == 0.005:
            ax.annotate(f"{sp:.2f}× ({n_bf} BF16)", xy=(b, sp), xytext=(-14, 9),
                        textcoords="offset points", ha="center", fontsize=6.2, color="#111111")
        elif b == 0.02:
            ax.annotate(f"{sp:.2f}× ({n_bf} BF16)", xy=(b, sp), xytext=(0, 7),
                        textcoords="offset points", ha="center", fontsize=6.2, color="#111111")

    ax2 = ax.twinx()
    l2 = ax2.plot(budgets, [k * 1e3 for k in compiled_kl], "--^", color="#1F4E79", linewidth=1.1, label="Achieved KL (×10⁻³)")
    ax2.axhline(21.64, linestyle=":", color="#8B0000", linewidth=0.9, label="Uniform FP8 KL (21.6×10⁻³)")
    ax2.set_ylabel(r"Aggregate KL ($\times 10^{-3}$)", color="#1F4E79")
    ax2.tick_params(axis="y", labelcolor="#1F4E79")
    ax2.set_ylim(0, 26.0)

    ax.set_title("Per-Layer Mismatch Compiler Pareto Frontier")
    lines = l1 + l2 + [plt.Line2D([0], [0], linestyle=":", color="#8B0000", lw=0.9)]
    labels = ["Speedup vs. BF16", r"Compiled KL ($\times 10^{-3}$)", r"Uniform FP8 KL (21.6$\times 10^{-3}$)"]
    ax.legend(lines, labels, loc="upper left", fontsize=6.0, frameon=True, facecolor="#FFFFFF", edgecolor="#CCCCCC")

    fig.tight_layout()
    _save(fig, "fig3_kl_pareto")


def make_fig4_guardian_and_router(data: dict) -> None:
    """Fig. 4: Double-column empirical Live Guardian rollback trace + Radix Router scaling."""
    exp5 = data["exp5_router_guardian"]
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.82))

    ax = axes[0]
    tr = exp5["guardian_trace"]
    steps = [r["step"] for r in tr]
    kls = [r["kl"] for r in tr]
    ents = [r["entropy"] for r in tr]

    h1 = ax.plot(steps, kls, "-o", color="#111111", label=r"Train–Rollout KL ($k_3$)")
    h2 = ax.axhline(0.025, linestyle=":", color="#555555", linewidth=0.9, label="Throttle (0.025)")
    h3 = ax.axhline(0.080, linestyle="--", color="#8B0000", linewidth=0.9, label="Rollback (0.080)")
    ax.set_xlabel("RL Training Step")
    ax.set_ylabel("KL Divergence")
    ax.set_ylim(-0.005, 0.145)
    ax.set_xticks(steps)
    ax.grid(True, linestyle=":", linewidth=0.5, color="#CCCCCC")

    ax2 = ax.twinx()
    h4 = ax2.plot(steps, ents, "--^", color="#1F4E79", linewidth=1.1, markersize=3.6, label="Policy Entropy (H)")
    ax2.set_ylabel("Policy Entropy (nats)", color="#1F4E79")
    ax2.tick_params(axis="y", labelcolor="#1F4E79")
    ax2.set_ylim(0.0, 1.55)

    ax.annotate("Throttle\n(LR×0.5)", xy=(6, 0.039), xytext=(2.4, 0.048), fontsize=6.4,
                arrowprops=dict(arrowstyle="->", color="#222222", lw=0.75))
    ax.annotate("Rollback → Step 8\n(KL+Canary Collapse)", xy=(9, 0.116), xytext=(2.6, 0.114), fontsize=6.4,
                fontweight="bold", color="#8B0000",
                arrowprops=dict(arrowstyle="->", color="#8B0000", lw=0.85))
    ax.set_title("(a) Live Guardian Drift & Auto-Rollback Trace", pad=30)

    handles = h1 + [h2, h3] + h4
    labels = [r"Train–Rollout KL ($k_3$)", "Throttle (0.025)", "Rollback (0.080)", "Entropy (H)"]
    ax.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.03), ncol=2,
              fontsize=6.1, frameon=True, facecolor="#FFFFFF", edgecolor="#CCCCCC")

    ax = axes[1]
    rp = exp5["router_scaling"]
    turns = [r["total_routed"] for r in rp]
    hit_pct = [r["prefix_hit_rate_pct"] for r in rp]
    kv_m = [r["kv_tokens_saved"] / 1e6 for r in rp]
    oh_us = [r["mean_overhead_us"] for r in rp]

    bars = ax.bar(range(len(turns)), kv_m, width=0.52, color="#111111")
    ax.set_xticks(range(len(turns)))
    ax.set_xticklabels([f"{t}\n({o:.1f}µs)" for t, o in zip(turns, oh_us, strict=True)])
    ax.set_xlabel("Routed Multi-Turn Sessions (Mean Rust Overhead)")
    ax.set_ylabel("Est. KV Prefill Saved (M tokens)")
    ax.set_title("(b) Zero-GIL Radix Router (2/8 Spot Evicted)", pad=30)
    ax.grid(True, axis="y", linestyle=":", linewidth=0.5, color="#CCCCCC")
    for bar, hp in zip(bars, hit_pct, strict=True):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(kv_m) * 0.03, f"{hp:.1f}% hit",
                ha="center", va="bottom", fontsize=6.6, fontweight="bold")
    ax.set_ylim(0, max(kv_m) * 1.22)

    fig.tight_layout(w_pad=1.6)
    _save(fig, "fig4_guardian_and_router")


def main() -> None:
    data = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    make_fig1_architecture()
    make_fig2_cow_scaling(data)
    make_fig3_kl_pareto(data)
    make_fig4_guardian_and_router(data)
    print(f"Regenerated all 4 polished IEEE figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
