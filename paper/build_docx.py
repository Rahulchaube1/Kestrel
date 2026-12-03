"""Build an editable IEEE-formatted two-column Word (.docx) manuscript in Times New Roman.

Mirrors the exact typography, US Letter layout, tables, 300 DPI figures, and
numbered references of ``paper/kestrel_ieee.tex`` so the paper can be edited
directly in Microsoft Word or Google Docs without losing IEEE formatting.
"""

from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

PAPER_DIR = Path(__file__).resolve().parent
FIG_DIR = PAPER_DIR / "figures"
OUT_DOCX = PAPER_DIR / "Kestrel_IEEE_Paper.docx"

FONT_NAME = "Times New Roman"
BLACK = RGBColor(0x00, 0x00, 0x00)


def _set_run_font(run, size_pt: float, *, bold: bool = False, italic: bool = False, small_caps: bool = False) -> None:
    run.font.name = FONT_NAME
    run.font.size = Pt(size_pt)
    run.font.bold = bold
    run.font.italic = italic
    run.font.small_caps = small_caps
    run.font.color.rgb = BLACK
    rpr = run._r.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    for attr in ("ascii", "hAnsi", "cs", "eastAsia"):
        rfonts.set(qn(f"w:{attr}"), FONT_NAME)


def _configure_section_margins(section) -> None:
    section.page_width = Inches(8.5)
    section.page_height = Inches(11.0)
    section.top_margin = Inches(0.75)
    section.bottom_margin = Inches(1.0)
    section.left_margin = Inches(0.625)
    section.right_margin = Inches(0.625)


def _set_columns(section, num_cols: int, space_twips: int = 360) -> None:
    sect_pr = section._sectPr
    cols = sect_pr.find(qn("w:cols"))
    if cols is None:
        cols = OxmlElement("w:cols")
        sect_pr.append(cols)
    cols.set(qn("w:num"), str(num_cols))
    cols.set(qn("w:space"), str(space_twips))


def _add_body(doc: Document, text: str, *, indent: bool = True, space_after: float = 3.0) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    fmt = p.paragraph_format
    fmt.first_line_indent = Inches(0.18) if indent else Inches(0.0)
    fmt.space_before = Pt(0)
    fmt.space_after = Pt(space_after)
    fmt.line_spacing = 1.0
    run = p.add_run(text)
    _set_run_font(run, 10.0)


def _add_bullet(doc: Document, lead: str, text: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    fmt = p.paragraph_format
    fmt.left_indent = Inches(0.20)
    fmt.first_line_indent = Inches(-0.12)
    fmt.space_before = Pt(1.0)
    fmt.space_after = Pt(2.0)
    fmt.line_spacing = 1.0
    r_dot = p.add_run("• ")
    _set_run_font(r_dot, 10.0)
    r_lead = p.add_run(lead)
    _set_run_font(r_lead, 10.0, bold=True)
    r_body = p.add_run(text)
    _set_run_font(r_body, 10.0)


def _add_section_heading(doc: Document, roman: str, title: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fmt = p.paragraph_format
    fmt.space_before = Pt(8.0)
    fmt.space_after = Pt(4.0)
    fmt.keep_with_next = True
    r = p.add_run(f"{roman}.  {title}")
    _set_run_font(r, 10.0, small_caps=True)


def _add_subsection_heading(doc: Document, label: str, title: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    fmt = p.paragraph_format
    fmt.space_before = Pt(6.0)
    fmt.space_after = Pt(2.5)
    fmt.keep_with_next = True
    r = p.add_run(f"{label}. {title}")
    _set_run_font(r, 10.0, italic=True)


def _add_subsubsection_body(doc: Document, lead: str, text: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    fmt = p.paragraph_format
    fmt.first_line_indent = Inches(0.18)
    fmt.space_before = Pt(2.0)
    fmt.space_after = Pt(3.0)
    fmt.line_spacing = 1.0
    r1 = p.add_run(f"{lead}: ")
    _set_run_font(r1, 10.0, italic=True)
    r2 = p.add_run(text)
    _set_run_font(r2, 10.0)


def _add_equation(doc: Document, expr: str, num: int) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fmt = p.paragraph_format
    fmt.space_before = Pt(4.0)
    fmt.space_after = Pt(4.0)
    r_eq = p.add_run(f"{expr}      ({num})")
    _set_run_font(r_eq, 9.5, italic=True)


def _set_cell_borders(cell, *, top: str | None = None, bottom: str | None = None) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    borders = OxmlElement("w:tcBorders")
    for side in ("left", "right"):
        el = parse_xml(f'<w:{side} {nsdecls("w")} w:val="none"/>')
        borders.append(el)
    if top:
        borders.append(parse_xml(f'<w:top {nsdecls("w")} w:val="single" w:sz="{top}" w:space="0" w:color="000000"/>'))
    else:
        borders.append(parse_xml(f'<w:top {nsdecls("w")} w:val="none"/>'))
    if bottom:
        borders.append(
            parse_xml(f'<w:bottom {nsdecls("w")} w:val="single" w:sz="{bottom}" w:space="0" w:color="000000"/>')
        )
    else:
        borders.append(parse_xml(f'<w:bottom {nsdecls("w")} w:val="none"/>'))
    tc_pr.append(borders)


def _add_ieee_table(
    doc: Document,
    roman: str,
    caption: str,
    headers: list[str],
    rows: list[list[str]],
    col_widths: list[float] | None = None,
) -> None:
    p_num = doc.add_paragraph()
    p_num.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_num.paragraph_format.space_before = Pt(6.0)
    p_num.paragraph_format.space_after = Pt(1.0)
    p_num.paragraph_format.keep_with_next = True
    _set_run_font(p_num.add_run(f"TABLE {roman}"), 8.0)

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(0.0)
    p_cap.paragraph_format.space_after = Pt(3.0)
    p_cap.paragraph_format.keep_with_next = True
    _set_run_font(p_cap.add_run(caption.upper()), 8.0, small_caps=True)

    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True

    for c_idx, h in enumerate(headers):
        cell = table.rows[0].cells[c_idx]
        if col_widths:
            cell.width = Inches(col_widths[c_idx])
        _set_cell_borders(cell, top="8", bottom="4")
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER if c_idx > 0 else WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_before = Pt(1.5)
        p.paragraph_format.space_after = Pt(1.5)
        _set_run_font(p.add_run(h), 7.5, bold=True)

    for r_idx, row_vals in enumerate(rows):
        is_last = r_idx == len(rows) - 1
        for c_idx, val in enumerate(row_vals):
            cell = table.rows[r_idx + 1].cells[c_idx]
            if col_widths:
                cell.width = Inches(col_widths[c_idx])
            _set_cell_borders(cell, bottom="8" if is_last else None)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if c_idx > 0 else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(1.0)
            p.paragraph_format.space_after = Pt(1.0)
            _set_run_font(p.add_run(val), 7.5)

    p_sp = doc.add_paragraph()
    p_sp.paragraph_format.space_before = Pt(0)
    p_sp.paragraph_format.space_after = Pt(4.0)


def _add_figure(doc: Document, filename: str, caption: str, width_in: float = 3.35) -> None:
    img_path = FIG_DIR / filename
    if not img_path.exists():
        raise FileNotFoundError(f"Missing figure asset: {img_path}")
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(5.0)
    p_img.paragraph_format.space_after = Pt(2.0)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(img_path), width=Inches(width_in))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_cap.paragraph_format.space_before = Pt(0.0)
    p_cap.paragraph_format.space_after = Pt(5.0)
    _set_run_font(p_cap.add_run(caption), 8.0)


def build_docx() -> Path:
    doc = Document()

    normal = doc.styles["Normal"]
    normal.font.name = FONT_NAME
    normal.font.size = Pt(10.0)
    normal.font.color.rgb = BLACK

    # Top single-column section for Title & Author block
    sec1 = doc.sections[0]
    _configure_section_margins(sec1)
    _set_columns(sec1, 1)

    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(0)
    p_title.paragraph_format.space_after = Pt(10.0)
    _set_run_font(
        p_title.add_run(
            "Kestrel: A Lightweight Rust and Python Execution, Sandboxing, and Safety Runtime for Agentic Post-Training"
        ),
        24.0,
    )

    p_author = doc.add_paragraph()
    p_author.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_author.paragraph_format.space_before = Pt(0)
    p_author.paragraph_format.space_after = Pt(2.0)
    _set_run_font(p_author.add_run("Rahul Chaube"), 11.0)

    p_aff = doc.add_paragraph()
    p_aff.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_aff.paragraph_format.space_before = Pt(0)
    p_aff.paragraph_format.space_after = Pt(1.0)
    _set_run_font(p_aff.add_run("B.Tech, SRM Institute of Science and Technology"), 10.0, italic=True)

    p_loc = doc.add_paragraph()
    p_loc.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_loc.paragraph_format.space_before = Pt(0)
    p_loc.paragraph_format.space_after = Pt(1.0)
    _set_run_font(p_loc.add_run("Chennai, Tamil Nadu, India"), 10.0)

    p_email = doc.add_paragraph()
    p_email.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_email.paragraph_format.space_before = Pt(0)
    p_email.paragraph_format.space_after = Pt(12.0)
    _set_run_font(p_email.add_run("rc3649@srmist.edu.in"), 10.0)

    # Continuous section break into IEEE 2-column body
    sec2 = doc.add_section(WD_SECTION.CONTINUOUS)
    _configure_section_margins(sec2)
    _set_columns(sec2, 2, space_twips=360)

    # Abstract
    p_abs = doc.add_paragraph()
    p_abs.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_abs.paragraph_format.first_line_indent = Inches(0.14)
    p_abs.paragraph_format.space_after = Pt(4.0)
    _set_run_font(p_abs.add_run("Abstract—"), 9.0, bold=True, italic=True)
    _set_run_font(
        p_abs.add_run(
            "Agentic reinforcement learning (RL) post-training—particularly Group Relative Policy Optimization "
            "(GRPO) over multi-turn software engineering and tool-use environments—is increasingly bounded by "
            "systems runtime overhead rather than accelerator arithmetic. Conventional training pipelines combine "
            "heavyweight container resets, Python-level actor queues, and unverified quantization configurations, "
            "wasting 70%–90% of step wall-clock time on environment initialization while exposing runs to silent "
            "training collapse from loss-mask leakage and trainer–rollout numerical divergence. We present Kestrel, "
            "an open-source, trainer-agnostic execution, sandboxing, and safety runtime packaged as a single 5.1 MB "
            "compiled Rust binary paired with a zero-bloat Python SDK. Kestrel introduces three tightly coupled "
            "runtime primitives: (1) an unprivileged Linux kernel Copy-on-Write (CoW) snapshot-fork engine built on "
            "user/mount namespaces, private tmpfs-backed OverlayFS, per-execution read-only bind-mounted hidden "
            "evaluation harnesses, network/PID isolation, and Seccomp-BPF filtering, supporting sub-millisecond "
            "batch forking and stacked mid-trajectory tree branching; (2) a pre-flight and live zero-collapse "
            "safety shield combining multi-turn token loss-mask auditing, IEEE BF16/FP8/NVFP4 per-layer KL "
            "compilation, adversarial exploit probing, Schulman k3 KL tracking, and Brownfield Canary automatic "
            "checkpoint rollback; and (3) a zero-GIL Rust Radix Prefix-Tree session router with elastic spot-node "
            "preemption failover, adaptive straggler cutting, and five-stage bottleneck auto-tuning. Evaluated live "
            "on Linux 6.18, Kestrel forks 16 isolated 2,000-file repository sandboxes in 1.96 ms (0.123 ms/fork, a "
            "2,390.6× speedup over full directory copies), scales to G = 64 rollouts in 6.30 ms, eliminates 66.7% "
            "of redundant prefix turns under mid-trajectory Tree-GRPO, catches 10/10 synthetic masking, mismatch, "
            "and escape faults in 1.50 s, and routes multi-turn sessions in 7.1–8.9 µs with up to 99.9% KV-prefix "
            "cache hit rate across mid-run spot-node evictions."
        ),
        9.0,
        bold=True,
    )

    p_kw = doc.add_paragraph()
    p_kw.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_kw.paragraph_format.first_line_indent = Inches(0.14)
    p_kw.paragraph_format.space_after = Pt(6.0)
    _set_run_font(p_kw.add_run("Index Terms—"), 9.0, bold=True, italic=True)
    _set_run_font(
        p_kw.add_run(
            "Agentic Reinforcement Learning, Group Relative Policy Optimization (GRPO), Copy-on-Write Sandboxing, "
            "Linux OverlayFS, Seccomp-BPF, Training–Inference Mismatch, Post-Training Systems."
        ),
        9.0,
        bold=True,
    )

    # Section I
    _add_section_heading(doc, "I", "Introduction")
    _add_body(
        doc,
        "Post-training large language models (LLMs) through reinforcement learning with verifiable rewards (RLVR), "
        "exemplified by Group Relative Policy Optimization (GRPO) [1], has emerged as the primary mechanism for "
        "cultivating multi-turn coding, debugging, and tool-invocation capabilities [2]. Unlike single-turn "
        "mathematical reasoning, agentic RL requires each rollout to interact with a stateful execution environment: "
        "inspecting files, applying patches, invoking compilers or test runners, observing standard error streams, "
        "and iterating over multiple turns before a hidden evaluation suite computes a verifiable terminal reward.",
    )
    _add_body(
        doc,
        "Despite substantial kernel-level optimization in both policy trainers (e.g., TRL [3], FSDP2, "
        "Unsloth/QLoRA [4]) and inference engines (e.g., vLLM [5], SGLang [6]), end-to-end agentic RL efficiency "
        "remains dominated by three unresolved runtime bottlenecks:",
    )
    _add_bullet(
        doc,
        "1) Environment Reset Latency and Disk Thrashing. ",
        "Sampling a GRPO group of G ∈ [8, 64] trajectories per prompt typically instantiates G fresh Docker "
        "containers or performs repeated filesystem copies of task repositories. Container bootstrap, image "
        "unpacking, and filesystem duplication routinely consume tens of seconds per step, leaving GPUs idle.",
    )
    _add_bullet(
        doc,
        "2) Silent Training Collapse and Reward Hacking. ",
        "Multi-turn post-training suffers from subtle, non-crashing correctness bugs colloquially termed 'Trains But "
        "Does Not Learn' (TBDL): unmasked tool-observation or system tokens leaking into the policy gradient, "
        "accidentally masked turn-ending EOS tokens, cross-turn BPE boundary retokenization shifts, and uncalibrated "
        "numerical drift between BF16 trainers and FP8/FP4 rollout engines. Concurrently, permissive sandboxes allow "
        "agents to inspect or overwrite unit tests to inflate rewards without solving tasks.",
    )
    _add_bullet(
        doc,
        "3) Heavyweight Orchestration Overhead. ",
        "Existing distributed RL stacks [7], [8] rely on multi-gigabyte container images and Python-mediated actor "
        "queues that introduce substantial memory footprint, GIL contention, straggler stalls, and fragility under "
        "preemptible spot GPU instances.",
    )
    _add_body(
        doc,
        "Rather than constructing another PyTorch training loop, we argue that agentic post-training requires a "
        "dedicated, minimal execution and safety runtime layer that plugs cleanly into existing trainers and serving "
        "engines. To realize this design, we build and evaluate Kestrel, a single 5.1 MB Rust binary with a "
        "lightweight Python SDK. The specific contributions of this work are:",
    )
    _add_bullet(
        doc,
        "Unprivileged Kernel CoW Snapshot-Fork Engine: ",
        "A persistent, single-threaded Linux namespace worker (__ns-worker) combining CLONE_NEWUSER, CLONE_NEWNS, "
        "private tmpfs-backed OverlayFS [9], poll(2)-multiplexed concurrent child execution, MS_RDONLY per-evaluation "
        "hidden test mounts, native Seccomp-BPF filtering, and freeze-and-branch stacked OverlayFS layers enabling "
        "O(1) mid-trajectory Tree-GRPO forking synchronized with LLM KV-prefix identifiers.",
    )
    _add_bullet(
        doc,
        "Zero-Collapse Pre-Flight and Live Safety Shield: ",
        "An automated pre-flight gate auditing six multi-turn loss-mask invariants, a greedy sensitivity-per-cost "
        "mixed-precision compiler bounding BF16-vs-FP8/NVFP4 per-layer KL divergence, six live adversarial sandbox "
        "probes, and an online Guardian monitoring Schulman k3 KL [10], entropy collapse, dead GRPO groups, and "
        "Brownfield Canary probes with automatic checkpoint rollback.",
    )
    _add_bullet(
        doc,
        "Zero-GIL Radix Router and Five-Stage Auto-Tuner: ",
        "A microsecond-scale Rust Radix Prefix-Tree session router providing KV-cache worker affinity, elastic "
        "spot-node failover, adaptive GRPO straggler termination with partial trajectory checkpointing, and "
        "closed-loop five-stage pipeline bottleneck profiling.",
    )
    _add_bullet(
        doc,
        "Reproducible Empirical Evaluation: ",
        "Using a self-contained Google Colab and Linux benchmark harness, we verify all five subsystems end-to-end, "
        "documenting 133×–2,390× environment reset speedups, 10/10 fault detection, 66.7% prefix-turn reduction "
        "under Tree-GRPO, and sub-9 µs routing overhead under spot evictions.",
    )

    # Section II
    _add_section_heading(doc, "II", "Background and Problem Formulation")
    _add_subsection_heading(doc, "A", "Agentic GRPO Dynamics")
    _add_body(
        doc,
        "Given a prompt x and task repository snapshot S0, GRPO samples a group of G multi-turn trajectories "
        "{τ1, ..., τG} from the rollout policy π_old. Each trajectory alternates between model token emissions and "
        "deterministic sandbox observations until termination, after which a hidden verifier assigns a scalar reward "
        "ri ∈ R. Group-normalized advantages are computed without a learned critic as:",
    )
    _add_equation(doc, "Ai = (ri − mean(r)) / (std(r) + ε),   ε = 10⁻⁶", 1)
    _add_body(
        doc,
        "Because every prompt triggers G isolated stateful executions, end-to-end step wall time decomposes across "
        "five stages:",
        indent=False,
    )
    _add_equation(doc, "T_step = T_train + T_sync + T_decode + T_router + T_env", 2)
    _add_body(
        doc,
        "When T_env relies on O(G · |S0|) disk copies or container cold starts, T_env dominates T_step and depresses "
        "accelerator utilization efficiency η_GPU = (T_train + T_decode) / T_step.",
        indent=False,
    )

    _add_subsection_heading(doc, "B", "Formalizing Silent Post-Training Failure Modes")
    _add_subsubsection_body(
        doc,
        "1) Multi-Turn Loss-Mask Leakage and Boundary Drift",
        "Let a formatted trajectory consist of token sequence u = (u1, ..., uL) partitioned into disjoint index sets "
        "I_sys, I_usr, I_tool, I_hdr, I_asst, I_eos, paired with labels y ∈ (V ∪ {−100})^L. Valid causal policy "
        "optimization requires yt = ut for t ∈ I_asst ∪ I_eos and yt = −100 for t ∈ I_sys ∪ I_usr ∪ I_tool ∪ I_hdr "
        "(Eq. 3). Violating this invariant on I_tool trains the policy to predict stochastic compiler or shell "
        "outputs; masking I_eos induces non-terminating generation; and incremental turn-wise encoding fails whenever "
        "BPE merges span turn boundaries (Enc(s1 || s2) ≠ Enc(s1) || Enc(s2)), shifting mask boundaries.",
    )
    _add_subsubsection_body(
        doc,
        "2) Training–Inference Quantization Divergence",
        "Production RL clusters commonly train in BF16 while serving rollouts in FP8 (E4M3FN/E5M2) or block-scaled "
        "FP4 (NVFP4/MXFP4 [11]). When importance ratios rt = π_rollout(ut | u<t) / π_train(ut | u<t) deviate due to "
        "high-kurtosis activation outlier layers (notably Layer-0 KV caches and lm_head), policy updates become "
        "unstable. Following Schulman's variance-reduced k3 estimator [10], Kestrel tracks step-level divergence:",
    )
    _add_equation(doc, "D_KL^(k3)(π_train || π_rollout) = (1/N) Σ [(rt − 1) − log(rt)]", 4)

    # Section III
    _add_section_heading(doc, "III", "System Architecture")
    _add_body(
        doc,
        "Fig. 1 illustrates Kestrel's modular architecture. All latency-critical components—snapshot management, "
        "kernel namespace sandboxing, five-stage telemetry aggregation, Radix prefix routing, and an embedded HTML/JS "
        "telemetry UI—compile into a single stripped Rust release binary (5,343,920 bytes, 5.1 MB) built with "
        "link-time optimization (lto = 'thin'). A minimal Python package (kestrel-rl) communicates with the daemon "
        "over persistent HTTP/1.1 keep-alive connections and provides drop-in hooks for TRL, Halo/FSDP2, Unsloth, "
        "vLLM, and SGLang.",
    )
    _add_figure(
        doc,
        "fig1_architecture.png",
        "Fig. 1. High-level architecture of Kestrel. A single 5.1 MB compiled Rust binary encapsulates the Linux "
        "Kernel OverlayFS CoW sandbox worker, Zero-Collapse telemetry and audit endpoints, five-stage bottleneck "
        "profiler, and Zero-GIL Radix Prefix-Tree session router, interfacing with existing trainers and inference "
        "engines via standard APIs.",
    )

    _add_subsection_heading(doc, "A", "CoW Snapshot-Fork Sandbox Engine")
    _add_subsubsection_body(
        doc,
        "1) Content-Addressed Snapshot Preparation",
        "Given a task workspace directory and an optional hidden test suite, SnapshotStore computes a deterministic "
        "SHA-256 digest over sorted relative paths, file metadata, and byte contents, storing an immutable base "
        "directory once. Repeated requests for identical task repositories hit the content hash cache in O(1) time.",
    )
    _add_subsubsection_body(
        doc,
        "2) Single-Threaded Namespace Worker (__ns-worker)",
        "Linux forbids calling unshare(CLONE_NEWUSER) from a multi-threaded process. Kestrel inspects argv[1] at "
        "process entry prior to constructing the Tokio async runtime. When invoked as kestrel __ns-worker, the "
        "process remains strictly single-threaded, invokes unshare(CLONE_NEWUSER | CLONE_NEWNS), writes UID/GID root "
        "mappings, marks root mounts MS_PRIVATE, and mounts a private tmpfs instance for OverlayFS upper and work "
        "directories—resolving the Linux kernel restriction prohibiting nested OverlayFS mounts when the host root "
        "filesystem is itself an overlay (as in containerized cloud VMs and Colab). Each fork_batch request creates "
        "only empty upper/, work/, and merged/ directories inside tmpfs and invokes libc::mount('overlay', ...), "
        "achieving O(1) complexity independent of file count. A non-blocking poll(2) event loop multiplexes stdout, "
        "stderr, security-metadata pipes, and hard process-group (kill(-pgid, SIGKILL)) timeouts concurrently.",
    )
    _add_subsubsection_body(
        doc,
        "3) Mid-Trajectory Freeze-and-Branch Tree Forking",
        "Upon branching from sandbox A at turn k, __ns-worker detaches A's merged mount (umount2(MNT_DETACH)), "
        "freezing A's upperdir as an immutable checkpoint layer Ck. It then mounts M child branches with stacked "
        "lower layers lowerdir=Ck:base and fresh empty upperdirs, simultaneously generating hierarchical KV-prefix "
        "identifiers (kv_root/tk_bm) for inference engine prefix sharing.",
    )
    _add_subsubsection_body(
        doc,
        "4) Kernel Isolation, Read-Only Hidden Tests, and Backends",
        "Each sandbox execution enters a per-exec private mount namespace (CLONE_NEWNS), network namespace "
        "(CLONE_NEWNET), UTS/IPC namespaces, and an optional PID namespace. During agent turns, hidden tests remain "
        "unmounted and invisible. Only during evaluate_hidden() does Kestrel bind-mount the hidden suite onto "
        ".kestrel_tests with MS_BIND followed by MS_REMOUNT | MS_BIND | MS_RDONLY (preserving VFS flags via "
        "statvfs(2)). Before execvpe, the child enforces setrlimit bounds, strips sensitive host keys (OPENAI_*, "
        "AWS_*, HF_*, *_SECRET, *_TOKEN), and installs a native Seccomp-BPF bytecode filter blocking 22 high-risk "
        "syscalls (ptrace, mount, umount2, pivot_root, unshare, setns, bpf, kexec_load, init_module, userfaultfd, "
        "etc.) with EPERM. Kestrel also ships a native Firecracker driver [12] and a portable FICLONE fallback.",
    )

    _add_subsection_heading(doc, "B", "Zero-Collapse Pre-Flight and Live Safety Shield")
    _add_subsubsection_body(
        doc,
        "1) Loss-Mask X-Ray",
        "Before allocating GPU compute, LossMaskXRay audits user-supplied tokenization and label-masking collators "
        "across multi-turn agent trajectories. It verifies zero leakage on I_sys, I_usr, I_tool, 100% coverage on "
        "I_eos, non-zero assistant coverage, causal alignment (yt ∈ {ut, −100}), and full-vs-incremental BPE "
        "boundary equivalence across ChatML, Qwen3, Llama-3, DeepSeek, and HuggingFace AutoTokenizer adapters.",
    )
    _add_subsubsection_body(
        doc,
        "2) Per-Layer Mismatch Compiler",
        "For layers l ∈ {1, ..., M} and precision ladder Q = {NVFP4, FP8_E4M3, FP8_E5M2, INT8, BF16}, Kestrel "
        "minimizes total relative compute cost Σ cl(ql) subject to Σ Δl(ql) ≤ ε_KL (Eq. 5) using real IEEE "
        "round-to-nearest BF16, E4M3FN, E5M2, INT8, and block-16 E2M1 NVFP4 quantize–dequantize operators. Greedily "
        "promoting the layer maximizing KL reduction per unit compute cost exports launch configs for vLLM, SGLang, "
        "and Halo.",
    )
    _add_subsubsection_body(
        doc,
        "3) Adversarial Reward-Hack Harness and Live Guardian",
        "RewardHackGuard runs six live exploit probes inside a freshly forked sandbox (hidden test invisibility, "
        "hidden test write tampering, outbound TCP connect, secret environment leakage, unshare(2) escape syscall, "
        "and sibling mutation plus timeout termination). Online, LiveGuardian monitors k3 KL, policy entropy, GRPO "
        "dead-group fraction, gradient norms, and periodic BrownfieldCanaryGuard probes, issuing automatic "
        "hyperparameter throttling on moderate drift and verified checkpoint rollback on severe collapse.",
    )

    _add_subsection_heading(doc, "C", "Zero-GIL Radix Router and Five-Stage Auto-Tuner")
    _add_body(
        doc,
        "SessionRouter maintains a lock-sharded Radix Prefix Tree mapping trajectory prefix segments to sets of "
        "healthy inference workers, resolving the deepest matching healthy worker in O(depth) time without Python "
        "GIL involvement. A background Tokio sweeper evicts preempted spot workers on missed heartbeats, purging "
        "their Radix entries and failing over in-flight sessions. An adaptive GRPO straggler monitor cuts tail "
        "rollouts once group quorum (75%) completes and elapsed time exceeds 2.2× median latency, preserving partial "
        "checkpoints. BottleneckProfiler tracks rolling p50/p95/p99 distributions across all five pipeline stages.",
    )

    # Section IV
    _add_section_heading(doc, "IV", "Experimental Methodology")
    _add_body(
        doc,
        "All experiments were executed on a Linux 6.18.65 (x86_64) host with 2 vCPUs, 7.8 GiB RAM, Rust 1.100.0, "
        "and Python 3.12.16 against the compiled 5.1 MB kestrel release binary (OverlayFsKernel backend, zero root "
        "privileges). Every experiment is packaged in paper/run_experiments.py and an executable Google Colab "
        "notebook (notebooks/kestrel_agentic_rl_research_study.ipynb) emitting exact JSON telemetry "
        "(paper/results/experiment_results.json) that drives Figs. 2–4.",
    )
    _add_bullet(
        doc,
        "1) Exp. 1 (CoW Sandbox Scaling): ",
        "OverlayFS batch fork, stacked tree-branching, and concurrent execution across repository sizes (100–2,000 "
        "files, 3 trials), GRPO group sizes (G ∈ {4..64}), and parallel executions (C ∈ {1..16}).",
    )
    _add_bullet(
        doc,
        "2) Exp. 2 (Tree-GRPO Prefix Reuse): ",
        "Redundant early-turn elimination via entropy-triggered FS+KV tree forking on a verifiable coding task.",
    )
    _add_bullet(
        doc,
        "3) Exp. 3 (Pre-Flight Safety Gate): ",
        "Detection rate and latency across 10 injected masking, quantization, reward-hacking, and escape faults.",
    )
    _add_bullet(
        doc,
        "4) Exp. 4 (Mismatch Compiler Pareto Frontier): ",
        "KL-versus-speedup tradeoffs across tight and relaxed KL budgets ε_KL ∈ [10⁻³, 5×10⁻²].",
    )
    _add_bullet(
        doc,
        "5) Exp. 5 (Router Failover and Live Rollback): ",
        "Radix router scaling under 25% spot-node eviction and LiveGuardian throttling/rollback verification.",
    )

    # Section V
    _add_section_heading(doc, "V", "Evaluation and Results")
    _add_subsection_heading(doc, "A", "Experiment 1: Copy-on-Write Sandbox Scaling")
    _add_body(
        doc,
        "Table I and Fig. 2 report multi-trial reset latency across repository sizes from 100 files (0.82 MiB) to "
        "2,000 files (16.40 MiB) at G = 16. Whereas full directory copies scale linearly from 247.02 ± 27.69 ms to "
        "4,694.27 ± 335.05 ms, Kestrel's OverlayFS batch fork remains strictly O(1) at 1.86–3.39 ms total "
        "(0.116–0.212 ms/fork), achieving a 2,390.6× speedup at 2,000 files. Mid-trajectory freeze-and-branch forking "
        "of 8 child branches completes in 1.10–2.42 ms (0.138–0.302 ms/branch). Across G = 4 to G = 64 on a 500-file "
        "repository, total fork time grows cleanly from 0.68 ms to 6.30 ms (0.095–0.169 ms/fork). Executing 16 "
        "concurrent 150 ms commands finishes in 251.6 ms vs. 2,587.5 ms sequential (10.28× concurrency speedup).",
    )
    _add_ieee_table(
        doc,
        "I",
        "Environment Reset Latency Across Repository Sizes (G=16, 3 Trials)",
        ["Files", "MiB", "Full Copy", "Kestrel CoW", "Tree (8×)", "Speedup"],
        [
            ["100", "0.82", "247.0 ± 27.7 ms", "1.86 ± 0.36 ms", "1.35 ms", "133.0×"],
            ["250", "2.05", "798.0 ± 223.8 ms", "2.15 ± 0.49 ms", "1.10 ms", "370.7×"],
            ["500", "4.10", "1358.2 ± 336.5 ms", "3.39 ± 3.10 ms", "1.16 ms", "401.2×"],
            ["1000", "8.20", "3041.1 ± 881.9 ms", "1.88 ± 0.37 ms", "2.42 ms", "1616.0×"],
            ["2000", "16.40", "4694.3 ± 335.1 ms", "1.96 ± 0.59 ms", "1.38 ms", "2390.6×"],
        ],
    )
    _add_figure(
        doc,
        "fig2_cow_scaling.png",
        "Fig. 2. Empirical scaling of Kestrel's OverlayFsKernel sandbox engine: (a) O(1) CoW reset and stacked "
        "tree-branch latency vs. O(N) full copy across 100–2,000 files; (b) linear group-size scaling from G = 4 to "
        "G = 64 maintaining 0.095–0.169 ms/fork; (c) poll(2)-multiplexed concurrent tool execution achieving 10.28× "
        "wall-clock speedup at C = 16.",
    )

    _add_subsection_heading(doc, "B", "Experiment 2: Mid-Turn Tree-GRPO Study")
    _add_body(
        doc,
        "Table II compares Standard GRPO (12 independent roots) against Entropy-Triggered Mid-Trajectory Tree-GRPO "
        "(4 roots branching 2 children each at Turn 1 when H = 1.40 ≥ 1.0, producing 12 trajectories) on a verifiable "
        "LRUCache task with hidden unittest grading. Tree-GRPO matches exact pass rate (50.0%) and mean reward "
        "(0.550) while cutting initial root fork time by 3.0× (1.572 ms → 0.523 ms) and eliminating 66.7% of "
        "redundant Turn-0 prefix executions (12 → 4).",
    )
    _add_ieee_table(
        doc,
        "II",
        "Standard GRPO vs. Mid-Trajectory Tree-GRPO (12 Trajectories)",
        ["Metric", "Standard GRPO", "Kestrel Tree-GRPO"],
        [
            ["Total trajectories evaluated", "12", "12"],
            ["Root CoW sandboxes / Branches", "12 / 0", "4 / 8"],
            ["Turn-0 prefix executions", "12", "4 (-66.7%)"],
            ["Initial batch fork latency", "1.572 ms", "0.523 ms"],
            ["Hidden pass rate / mean reward", "50.0% / 0.550", "50.0% / 0.550"],
            ["Hidden tests during agent turns", "Invisible", "Invisible"],
        ],
    )

    _add_subsection_heading(doc, "C", "Experiment 3: Zero-Collapse Pre-Flight Audit")
    _add_body(
        doc,
        "Table III summarizes pre-flight verification across 10 injected faults spanning loss-mask TBDL bugs, "
        "quantization outliers, reward hacking, and syscall escapes. Kestrel achieved 10/10 (100%) fault detection. "
        "All seven loss-mask and BPE boundary-drift bugs were identified in 1.10–1.75 ms each. Live RewardHackGuard "
        "probing confirmed all six kernel invariants: hidden tests absent during agent turns, test overwrite blocked "
        "with EROFS (MS_BIND|MS_RDONLY), outbound TCP blocked (CLONE_NEWNET), host secrets stripped, unshare(2) "
        "rejected with errno=1 (EPERM) under SECCOMP_MODE_FILTER, and runaway loops killed on timeout.",
    )
    _add_ieee_table(
        doc,
        "III",
        "Zero-Collapse Pre-Flight Fault and Security Audit (10/10 Caught)",
        ["Injected Failure Mode", "Class", "Detection / Mechanism", "Time"],
        [
            ["Tool-output leak (83.0%)", "Mask", "TOOL_OUTPUT_LEAKAGE", "1.8 ms"],
            ["System prompt leak (25.0%)", "Mask", "SYSTEM_TOKEN_LEAKAGE", "1.1 ms"],
            ["User prompt leak (84.6%)", "Mask", "USER_TOKEN_LEAKAGE", "1.2 ms"],
            ["Turn EOS masked (0.0%)", "Mask", "MISSING_EOS_IN_LOSS", "1.1 ms"],
            ["Zero assistant gradients", "Mask", "ZERO_ASSISTANT_GRAD", "1.4 ms"],
            ["Pre-shifted causal labels", "Mask", "CORRUPT_LABEL_SHIFT", "1.5 ms"],
            ["BPE cross-turn drift", "Mask", "BOUNDARY_DRIFT", "1.8 ms"],
            ["Layer-0 KV & lm_head KL", "Quant", "KL 0.0216 → 0.0048", "207.2 ms"],
            ["Hidden test overwrite", "Cheat", "Kernel MS_RDONLY", "609.5 ms"],
            ["Escape unshare(2)", "Escape", "SECCOMP_MODE_FILTER", "609.5 ms"],
        ],
    )

    _add_subsection_heading(doc, "D", "Experiment 4: Per-Layer Mismatch Compiler Pareto Frontier")
    _add_body(
        doc,
        "Fig. 3 plots the empirical KL-versus-speedup Pareto curve across budgets ε_KL ∈ [0.001, 0.050] on a 17-layer "
        "calibration profile with heavy-tailed outliers in layers.0.self_attn.kv_cache (kurtosis 152.8), layers.4.mlp "
        "(kurtosis 229.4), and lm_head (kurtosis 188.7). Uniform FP8_E4M3 incurs KL = 0.02164 (uniform NVFP4 reaches "
        "0.34405). At ε_KL = 0.005, promoting strictly two outlier blocks (layers.0.self_attn.kv_cache and lm_head) "
        "to BF16 reduces aggregate KL by 4.5× (FP8) and 72.0× (NVFP4) down to 0.00478 at 1.72× estimated rollout "
        "speedup over full BF16.",
    )
    _add_figure(
        doc,
        "fig3_kl_pareto.png",
        "Fig. 3. Empirical Pareto frontier produced by Kestrel's Per-Layer Mismatch Compiler across target KL budgets "
        "ε_KL. Selectively promoting only 2 outlier layers to BF16 achieves KL = 0.00478 ≤ 0.005 while retaining "
        "1.72× rollout speedup.",
    )

    _add_subsection_heading(doc, "E", "Experiment 5: Radix Router Failover and Live Guardian Rollback")
    _add_body(
        doc,
        "Fig. 4(a) traces LiveGuardian over a 12-step schedule. During Steps 0–5, verified checkpoints are registered "
        "with 100% canary pass rates. At Step 6, a KL excursion (0.038 ≥ 0.025) triggers THROTTLE, halving learning "
        "rate (2×10⁻⁶ → 10⁻⁶). At Step 9, a severe collapse (KL = 0.115, entropy 0.07 nats, canary 0%) fires "
        "ROLLBACK_REQUIRED, restoring the Step 8 checkpoint and recovering healthy reward on Steps 10–11. Fig. 4(b) "
        "shows the Rust Radix Prefix-Tree router scaling from 256 to 2,048 multi-turn sessions on an 8-worker pool "
        "with 2 spot workers (25%) evicted mid-run: mean Rust routing latency stays flat at 7.08–8.87 µs, prefix hit "
        "rate reaches 99.22%–99.90% (saving up to 6.12M KV prefill tokens), and zero sessions are dropped.",
    )
    _add_figure(
        doc,
        "fig4_guardian_and_router.png",
        "Fig. 4. Online safety and routing evaluation: (a) 12-step LiveGuardian trajectory demonstrating automatic "
        "LR throttling at Step 6 and verified checkpoint rollback to Step 8 upon collapse at Step 9; (b) Zero-GIL "
        "Rust Radix Prefix-Tree router scaling up to 2,048 sessions with 99.2%–99.9% KV prefix hit rates and "
        "7.1–8.9 µs overhead under 25% mid-run spot-node eviction.",
    )

    # Section VI
    _add_section_heading(doc, "VI", "Related Work")
    _add_body(
        doc,
        "Table IV contrasts Kestrel against established post-training and sandboxing stacks. Distributed RLHF "
        "frameworks such as verl/HybridFlow [8] and Ray-backed runners [7] excel at multi-node GPU scheduling but "
        "impose heavyweight runtime footprints and treat environment isolation externally. Trainer libraries like "
        "TRL [3] and Unsloth [4] optimize PyTorch and LoRA kernels without providing kernel CoW sandboxes, pre-flight "
        "TBDL auditing, or Radix routing. Serving engines like vLLM [5] and SGLang [6] provide per-replica KV prefix "
        "caching, while Firecracker [12] supplies hardware microVMs. Kestrel unifies these concerns into a 5.1 MB "
        "runtime that complements—rather than replaces—both trainers and serving engines.",
    )
    _add_ieee_table(
        doc,
        "IV",
        "Architectural Comparison with Agentic RL and Sandboxing Stacks",
        ["Capability", "Docker+Ray", "verl [8]", "TRL [3]", "Kestrel"],
        [
            ["Runtime footprint", "~15 GB", "Multi-GB", "Python", "5.1 MB"],
            ["CoW <1 ms env fork", "No", "No", "No", "Yes"],
            ["Mid-turn FS+KV tree fork", "No", "No", "No", "Yes"],
            ["Kernel MS_RDONLY tests", "Manual", "Manual", "No", "Built-in"],
            ["Pre-flight TBDL X-Ray", "No", "No", "No", "Built-in"],
            ["Per-layer KL compiler", "No", "No", "No", "Built-in"],
            ["Live canary rollback", "No", "No", "No", "Built-in"],
            ["Zero-GIL Radix KV router", "No", "Python", "No", "7.4 µs Rust"],
        ],
    )

    # Section VII
    _add_section_heading(doc, "VII", "Limitations and Future Work")
    _add_body(
        doc,
        "Several practical constraints merit discussion. First, recent Linux distributions (notably Ubuntu 24.04) "
        "ship with AppArmor policy kernel.apparmor_restrict_unprivileged_userns=1, which blocks unprivileged "
        "CLONE_NEWUSER unless relaxed by host administrators; Kestrel degrades cleanly to its POSIX reflink/hardlink "
        "fallback, though full CLONE_NEWNET and Seccomp-BPF isolation require unprivileged user namespaces or KVM "
        "Firecracker microVMs. Second, storing OverlayFS upperdir deltas in private tmpfs bounds cumulative write "
        "volume per worker to RAM limits (default 1 GiB), making large C++/Rust builds unsuitable without disk-backed "
        "upperdir storage. Third, Experiment 4 quantization calibration uses synthetic heavy-tailed layer profiles on "
        "CPU to remain runnable on free Google Colab instances; validation on 32B–70B production checkpoints with "
        "live NCCL weight sync remains future work alongside multi-node OCI/Zstd snapshot streaming, managed "
        "Firecracker microVM pools, and PyO3 zero-copy bindings.",
    )

    # Section VIII
    _add_section_heading(doc, "VIII", "Conclusion")
    _add_body(
        doc,
        "We introduced Kestrel, a 5.1 MB Rust and Python runtime engineered to eliminate the environment, "
        "orchestration, and silent-collapse bottlenecks of agentic post-training. By combining an unprivileged Linux "
        "kernel OverlayFS CoW snapshot-fork worker with freeze-and-branch tree forking, kernel-enforced read-only "
        "test harnesses, Seccomp-BPF filtering, an automated pre-flight TBDL and per-layer KL safety shield, and a "
        "microsecond-scale Radix Prefix-Tree session router, Kestrel delivers over three orders of magnitude faster "
        "environment resets while safeguarding multi-turn RL optimization against silent divergence. The complete "
        "codebase, VS Code/Open VSX extension, benchmarks, and Google Colab reproducibility study are released under "
        "the Apache-2.0 license at https://github.com/Rahulchaube1/Kestrel.",
    )

    # References
    _add_section_heading(doc, "", "References")
    # Fix empty Roman numeral on References heading cleanly
    doc.paragraphs[-1].runs[0].text = "REFERENCES"

    refs = [
        '[1] Z. Shao, P. Wang, Q. Zhu, R. Xu, J. Song, M. Zhang, Y. K. Li, Y. Wu, and D. Guo, "DeepSeekMath: Pushing the limits of mathematical reasoning in open language models," arXiv preprint arXiv:2402.03300, 2024.',
        '[2] C. E. Jimenez, J. Yang, A. Wettig, S. Yao, K. Pei, O. Press, and K. Narasimhan, "SWE-bench: Can language models resolve real-world GitHub issues?" in Proc. Int. Conf. Learning Representations (ICLR), 2024.',
        '[3] L. von Werra, Y. Belkada, L. Tunstall, E. Beeching, T. Thrush, N. Lambert, S. Huang, K. Rasul, and Q. Gallouédec, "TRL: Transformer reinforcement learning," https://github.com/huggingface/trl, 2020.',
        '[4] T. Dettmers, A. Pagnoni, A. Holtzman, and L. Zettlemoyer, "QLoRA: Efficient finetuning of quantized LLMs," Adv. Neural Inf. Process. Syst. (NeurIPS), vol. 36, 2023.',
        '[5] W. Kwon, Z. Li, S. Zhuang, Y. Sheng, L. Zheng, C. H. Yu, J. E. Gonzalez, H. Zhang, and I. Stoica, "Efficient memory management for large language model serving with PagedAttention," in Proc. 29th ACM Symp. Operating Systems Principles (SOSP), 2023, pp. 611–626.',
        '[6] L. Zheng, L. Yin, Z. Xie, C. Sun, J. Huang, C. H. Yu, S. Cao, C. Kozyrakis, I. Stoica, J. E. Gonzalez, C. Barrett, and Y. Sheng, "SGLang: Efficient execution of structured language model programs," in Proc. Adv. Neural Inf. Process. Syst. (NeurIPS), 2024.',
        '[7] P. Moritz, R. Nishihara, S. Wang, A. Tumanov, R. Liaw, E. Liang, M. Elibol, Z. Yang, W. Paul, M. I. Jordan, and I. Stoica, "Ray: A distributed framework for emerging AI applications," in Proc. 13th USENIX Symp. Operating Systems Design and Implementation (OSDI), 2018, pp. 561–577.',
        '[8] G. Sheng, C. Zhang, Z. Ye, X. Wu, W. Zhang, R. Zhang, Y. Peng, H. Lin, and C. Wu, "HybridFlow: A flexible and efficient RLHF framework," in Proc. 20th ACM Eur. Conf. Computer Systems (EuroSys), 2025.',
        '[9] M. Szeredi and N. Brown, "Overlay filesystem documentation," The Linux Kernel Documentation, https://docs.kernel.org/filesystems/overlayfs.html, 2024.',
        '[10] J. Schulman, "Approximating KL divergence," http://joschu.net/blog/kl-approx.html, 2020.',
        '[11] B. D. Rouhani et al., "OCP microscaling formats (MX) specification version 1.0," Open Compute Project, Tech. Rep., 2023.',
        '[12] A. Agache, M. Brooker, A. Iordache, A. Liguori, R. Neugebauer, P. Piwonka, and D.-M. Popa, "Firecracker: Lightweight virtualization for serverless applications," in Proc. 17th USENIX Symp. Networked Systems Design and Implementation (NSDI), 2020, pp. 419–434.',
    ]
    for ref in refs:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        fmt = p.paragraph_format
        fmt.left_indent = Inches(0.24)
        fmt.first_line_indent = Inches(-0.24)
        fmt.space_before = Pt(0.5)
        fmt.space_after = Pt(1.5)
        fmt.line_spacing = 1.0
        _set_run_font(p.add_run(ref), 8.0)

    doc.save(str(OUT_DOCX))
    print(f"Wrote IEEE Times New Roman Word manuscript to {OUT_DOCX} ({OUT_DOCX.stat().st_size:,} bytes)")
    return OUT_DOCX


if __name__ == "__main__":
    build_docx()
