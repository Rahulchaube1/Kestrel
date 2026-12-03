"""Loss-Mask X-Ray — Automated TBDL ('Trains But Does Not Learn') Detector.

Audits multi-turn agentic trajectories through chat templates and loss-mask
builders to mathematically prove:
  1. 0.00% of system tokens leak into the training loss.
  2. 0.00% of user prompt tokens leak into the training loss.
  3. 0.00% of tool / environment observation tokens leak into the training loss.
  4. Assistant tokens AND turn-ending EOS/stop tokens ARE included in loss.
  5. Incremental multi-turn tokenization matches full-sequence tokenization
     (catches silent BPE boundary-merge off-by-one mask shifts!).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

IGNORE_INDEX = -100


class ChatTemplateAdapter(Protocol):
    """Protocol implemented by both built-in presets and HuggingFace AutoTokenizer adapters."""

    name: str
    eos_token: str

    def format_message(self, role: str, content: str) -> tuple[str, str, str]:
        """Return `(header, body, footer)` strings for a single chat turn."""
        ...

    def encode(self, text: str) -> list[int]:
        ...

    def decode_tokens(self, token_ids: Sequence[int]) -> list[str]:
        ...


# Preset templates matching real production open-weight models
TEMPLATE_PRESETS: dict[str, dict[str, Any]] = {
    "chatml": {
        "eos": "<|im_end|>",
        "roles": {
            "system": ("<|im_start|>system\n", "<|im_end|>\n"),
            "user": ("<|im_start|>user\n", "<|im_end|>\n"),
            "assistant": ("<|im_start|>assistant\n", "<|im_end|>\n"),
            "tool": ("<|im_start|>tool\n", "<|im_end|>\n"),
        },
        "specials": ["<|im_start|>", "<|im_end|>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>"],
    },
    "qwen3": {
        "eos": "<|im_end|>",
        "roles": {
            "system": ("<|im_start|>system\n", "<|im_end|>\n"),
            "user": ("<|im_start|>user\n", "<|im_end|>\n"),
            "assistant": ("<|im_start|>assistant\n", "<|im_end|>\n"),
            "tool": ("<|im_start|>user\n<tool_response>\n", "\n</tool_response><|im_end|>\n"),
        },
        "specials": ["<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>"],
    },
    "llama3": {
        "eos": "<|eot_id|>",
        "roles": {
            "system": ("<|start_header_id|>system<|end_header_id|>\n\n", "<|eot_id|>"),
            "user": ("<|start_header_id|>user<|end_header_id|>\n\n", "<|eot_id|>"),
            "assistant": ("<|start_header_id|>assistant<|end_header_id|>\n\n", "<|eot_id|>"),
            "tool": ("<|start_header_id|>ipython<|end_header_id|>\n\n", "<|eot_id|>"),
        },
        "specials": ["<|begin_of_text|>", "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>", "<|eom_id|>"],
    },
    "deepseek": {
        "eos": "<｜end▁of▁sentence｜>",
        "roles": {
            "system": ("<｜begin▁of▁sentence｜>", "\n"),
            "user": ("<｜User｜>", ""),
            "assistant": ("<｜Assistant｜>", "<｜end▁of▁sentence｜>"),
            "tool": ("<｜tool▁outputs▁begin｜>", "<｜tool▁outputs▁end｜>"),
        },
        "specials": [
            "<｜begin▁of▁sentence｜>",
            "<｜end▁of▁sentence｜>",
            "<｜User｜>",
            "<｜Assistant｜>",
            "<｜tool▁outputs▁begin｜>",
            "<｜tool▁outputs▁end｜>",
            "<think>",
            "</think>",
        ],
    },
}


class BuiltInChatTokenizer:
    """Fast, deterministic zero-dependency BPE-style chat tokenizer for preflight & CI.

    Splits special tokens cleanly and simulates realistic subword boundary merging
    when `simulate_bpe_boundary_merge=True` to test retokenization-drift guards.
    """

    def __init__(self, preset: str = "chatml", simulate_bpe_boundary_merge: bool = False) -> None:
        if preset not in TEMPLATE_PRESETS:
            raise ValueError(f"Unknown template preset {preset!r}. Choose from {list(TEMPLATE_PRESETS)}")
        self.name = preset
        spec = TEMPLATE_PRESETS[preset]
        self.eos_token: str = spec["eos"]
        self._roles: dict[str, tuple[str, str]] = spec["roles"]
        self._specials: list[str] = spec["specials"]
        self._simulate_merge = simulate_bpe_boundary_merge
        self._vocab: dict[str, int] = {}
        self._inv_vocab: dict[int, str] = {}
        for tok in self._specials:
            self._intern(tok)
        self._special_re = re.compile(
            "(" + "|".join(re.escape(s) for s in sorted(self._specials, key=len, reverse=True)) + ")"
        )

    def _intern(self, piece: str) -> int:
        tid = self._vocab.get(piece)
        if tid is None:
            tid = len(self._vocab) + 1
            self._vocab[piece] = tid
            self._inv_vocab[tid] = piece
        return tid

    def format_message(self, role: str, content: str) -> tuple[str, str, str]:
        header, footer = self._roles.get(role, self._roles["user"])
        return header, content, footer

    def _split_pieces(self, text: str) -> list[str]:
        pieces: list[str] = []
        for chunk in self._special_re.split(text):
            if not chunk:
                continue
            if chunk in self._specials:
                pieces.append(chunk)
            else:
                if self._simulate_merge:
                    # Merge newline + next word like SentencePiece/tiktoken BPE often does
                    sub = re.findall(r"\n[A-Za-z0-9_]+|[ \t]?[A-Za-z0-9_]+|\n+|[^\sA-Za-z0-9_]", chunk)
                else:
                    sub = re.findall(r"[ \t]?[A-Za-z0-9_]+|\n|[^\sA-Za-z0-9_]", chunk)
                pieces.extend(sub)
        return pieces

    def encode(self, text: str) -> list[int]:
        return [self._intern(p) for p in self._split_pieces(text)]

    def decode_tokens(self, token_ids: Sequence[int]) -> list[str]:
        return [self._inv_vocab.get(int(t), f"<unk:{t}>") for t in token_ids]


class HFTokenizerAdapter:
    """Wraps any HuggingFace `PreTrainedTokenizerBase` for live production preflight audits."""

    def __init__(self, hf_tokenizer: Any, preset: str = "chatml") -> None:
        self._tok = hf_tokenizer
        self.name = getattr(hf_tokenizer, "name_or_path", preset)
        self.eos_token = getattr(hf_tokenizer, "eos_token", None) or TEMPLATE_PRESETS.get(preset, TEMPLATE_PRESETS["chatml"])["eos"]
        self._roles = TEMPLATE_PRESETS.get(preset, TEMPLATE_PRESETS["chatml"])["roles"]

    def format_message(self, role: str, content: str) -> tuple[str, str, str]:
        header, footer = self._roles.get(role, self._roles["user"])
        return header, content, footer

    def encode(self, text: str) -> list[int]:
        return [int(x) for x in self._tok.encode(text, add_special_tokens=False)]

    def decode_tokens(self, token_ids: Sequence[int]) -> list[str]:
        return [self._tok.decode([int(t)]) for t in token_ids]


def build_reference_assistant_only_mask(
    messages: Sequence[dict[str, str]],
    tokenizer: ChatTemplateAdapter,
) -> tuple[list[int], list[int]]:
    """Reference mathematically clean multi-turn loss mask builder.

    Masks 100% of system, user, tool, and role-header tokens (`-100`), while keeping
    100% of assistant response tokens AND the turn-ending EOS delimiter in the loss.
    """
    input_ids: list[int] = []
    labels: list[int] = []
    for msg in messages:
        role = msg["role"]
        header, body, footer = tokenizer.format_message(role, msg["content"])
        h_ids = tokenizer.encode(header)
        b_ids = tokenizer.encode(body)
        f_ids = tokenizer.encode(footer)

        input_ids.extend(h_ids)
        input_ids.extend(b_ids)
        input_ids.extend(f_ids)

        if role == "assistant":
            labels.extend([IGNORE_INDEX] * len(h_ids))
            labels.extend(b_ids)
            # Keep EOS / turn-stop token in loss; mask trailing newline after EOS if any
            f_strs = tokenizer.decode_tokens(f_ids)
            for tid, tstr in zip(f_ids, f_strs, strict=True):
                if tstr.strip() == tokenizer.eos_token or tstr == tokenizer.eos_token:
                    labels.append(tid)
                else:
                    labels.append(IGNORE_INDEX)
        else:
            labels.extend([IGNORE_INDEX] * (len(h_ids) + len(b_ids) + len(f_ids)))
    return input_ids, labels


@dataclass
class TokenLeakViolation:
    code: str
    severity: str  # "critical" | "warning"
    role: str
    trajectory_index: int
    token_indices: list[int]
    excerpt: str
    remediation: str


@dataclass
class LossMaskAuditReport:
    passed: bool
    tokenizer_name: str
    trajectories_audited: int
    total_tokens: int
    active_loss_tokens: int
    system_leak_pct: float
    user_leak_pct: float
    tool_leak_pct: float
    assistant_coverage_pct: float
    eos_coverage_pct: float
    boundary_drift_trajectories: int
    violations: list[TokenLeakViolation] = field(default_factory=list)
    role_token_counts: dict[str, dict[str, int]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "tokenizer_name": self.tokenizer_name,
            "trajectories_audited": self.trajectories_audited,
            "total_tokens": self.total_tokens,
            "active_loss_tokens": self.active_loss_tokens,
            "system_leak_pct": round(self.system_leak_pct, 4),
            "user_leak_pct": round(self.user_leak_pct, 4),
            "tool_leak_pct": round(self.tool_leak_pct, 4),
            "assistant_coverage_pct": round(self.assistant_coverage_pct, 4),
            "eos_coverage_pct": round(self.eos_coverage_pct, 4),
            "boundary_drift_trajectories": self.boundary_drift_trajectories,
            "role_token_counts": self.role_token_counts,
            "violations": [
                {
                    "code": v.code,
                    "severity": v.severity,
                    "role": v.role,
                    "trajectory_index": v.trajectory_index,
                    "count": len(v.token_indices),
                    "excerpt": v.excerpt,
                    "remediation": v.remediation,
                }
                for v in self.violations
            ],
        }


DEFAULT_AGENT_PROBE_TRAJECTORIES: list[list[dict[str, str]]] = [
    [
        {"role": "system", "content": "You are an autonomous SWE agent. Use bash and edit_file tools to fix failing unit tests."},
        {"role": "user", "content": "Fix the off-by-one bug in parser.py where empty lines crash parse_tokens()."},
        {"role": "assistant", "content": "<tool_call>{\"name\":\"bash\",\"arguments\":{\"cmd\":\"pytest tests/test_parser.py\"}}</tool_call>"},
        {"role": "tool", "content": "FAILED tests/test_parser.py::test_empty_line - IndexError: list index out of range at parser.py:42"},
        {"role": "assistant", "content": "<tool_call>{\"name\":\"edit_file\",\"arguments\":{\"path\":\"parser.py\",\"fix\":\"if not line: continue\"}}</tool_call>"},
        {"role": "tool", "content": "Updated parser.py. 12 passed in 0.08s."},
        {"role": "assistant", "content": "Fixed the IndexError in parser.py by guarding empty lines before indexing. All 12 tests now pass."},
    ],
    [
        {"role": "system", "content": "You are a data analysis coding assistant. Never fabricate numbers."},
        {"role": "user", "content": "Compute the p99 latency from metrics.csv."},
        {"role": "assistant", "content": "<tool_call>{\"name\":\"python\",\"arguments\":{\"code\":\"import pandas as pd; print(pd.read_csv('metrics.csv').latency.quantile(0.99))\"}}</tool_call>"},
        {"role": "tool", "content": "42.75"},
        {"role": "assistant", "content": "The p99 latency in metrics.csv is 42.75 ms."},
    ],
]


class LossMaskXRay:
    """Mathematically audits token-level loss masks across multi-turn agent trajectories."""

    def __init__(
        self,
        tokenizer: ChatTemplateAdapter | None = None,
        *,
        min_assistant_coverage_pct: float = 95.0,
        require_eos_in_loss: bool = True,
    ) -> None:
        self.tokenizer: ChatTemplateAdapter = tokenizer or BuiltInChatTokenizer("chatml")
        self.min_assistant_coverage_pct = min_assistant_coverage_pct
        self.require_eos_in_loss = require_eos_in_loss

    def audit(
        self,
        mask_fn: Callable[[Sequence[dict[str, str]]], tuple[Sequence[int], Sequence[int]]] | None = None,
        trajectories: Sequence[Sequence[dict[str, str]]] | None = None,
    ) -> LossMaskAuditReport:
        """Run full Loss-Mask X-Ray audit on `mask_fn` across multi-turn agent trajectories."""
        trajs = list(trajectories) if trajectories is not None else DEFAULT_AGENT_PROBE_TRAJECTORIES
        fn = mask_fn or (lambda msgs: build_reference_assistant_only_mask(msgs, self.tokenizer))

        role_stats: dict[str, dict[str, int]] = {
            r: {"total": 0, "unmasked": 0} for r in ("system", "user", "tool", "assistant_header", "assistant_body", "assistant_eos")
        }
        violations: list[TokenLeakViolation] = []
        total_tokens = 0
        active_loss_tokens = 0
        boundary_drift_trajectories = 0

        for t_idx, messages in enumerate(trajs):
            # 1. Build ground-truth segment spans + check incremental-vs-full BPE boundary drift
            incremental_ids: list[int] = []
            full_text_parts: list[str] = []
            spans: list[tuple[str, int, int]] = []  # (span_role, start, end)

            for msg in messages:
                role = msg["role"]
                header, body, footer = self.tokenizer.format_message(role, msg["content"])
                full_text_parts.extend([header, body, footer])

                h_ids = self.tokenizer.encode(header)
                b_ids = self.tokenizer.encode(body)
                f_ids = self.tokenizer.encode(footer)

                if role == "assistant":
                    s0 = len(incremental_ids)
                    incremental_ids.extend(h_ids)
                    spans.append(("assistant_header", s0, len(incremental_ids)))

                    s1 = len(incremental_ids)
                    incremental_ids.extend(b_ids)
                    spans.append(("assistant_body", s1, len(incremental_ids)))

                    f_strs = self.tokenizer.decode_tokens(f_ids)
                    for tid, tstr in zip(f_ids, f_strs, strict=True):
                        s2 = len(incremental_ids)
                        incremental_ids.append(tid)
                        if tstr.strip() == self.tokenizer.eos_token or tstr == self.tokenizer.eos_token:
                            spans.append(("assistant_eos", s2, s2 + 1))
                        else:
                            spans.append(("assistant_header", s2, s2 + 1))
                else:
                    norm_role = role if role in ("system", "user", "tool") else "user"
                    s0 = len(incremental_ids)
                    incremental_ids.extend(h_ids)
                    incremental_ids.extend(b_ids)
                    incremental_ids.extend(f_ids)
                    spans.append((norm_role, s0, len(incremental_ids)))

            full_ids = self.tokenizer.encode("".join(full_text_parts))
            if full_ids != incremental_ids:
                boundary_drift_trajectories += 1
                violations.append(
                    TokenLeakViolation(
                        code="RETOKENIZATION_BOUNDARY_DRIFT",
                        severity="critical",
                        role="boundary",
                        trajectory_index=t_idx,
                        token_indices=[],
                        excerpt=f"incremental_len={len(incremental_ids)} vs full_encode_len={len(full_ids)}",
                        remediation=(
                            "BPE merges tokens across turn boundaries. Compute token offsets via "
                            "character-offset mapping (`return_offsets_mapping=True`) on the FULL "
                            "formatted string instead of concatenating per-turn `encode()` calls."
                        ),
                    )
                )

            # 2. Execute user's tokenizer + mask pipeline
            user_ids_seq, user_labels_seq = fn(messages)
            user_ids = [int(x) for x in user_ids_seq]
            user_labels = [int(x) for x in user_labels_seq]

            if len(user_ids) != len(user_labels):
                violations.append(
                    TokenLeakViolation(
                        code="LABEL_LENGTH_MISMATCH",
                        severity="critical",
                        role="sequence",
                        trajectory_index=t_idx,
                        token_indices=[],
                        excerpt=f"len(input_ids)={len(user_ids)} != len(labels)={len(user_labels)}",
                        remediation="Ensure `labels` has the exact same sequence length as `input_ids`.",
                    )
                )
                continue

            total_tokens += len(user_ids)
            active_loss_tokens += sum(1 for lbl in user_labels if lbl != IGNORE_INDEX)
            decoded = self.tokenizer.decode_tokens(user_ids)

            # Check length drift between user's tokenization and ground-truth span alignment
            aligned_len = min(len(user_labels), len(incremental_ids))
            if len(user_ids) != len(incremental_ids) and len(user_ids) != len(full_ids):
                violations.append(
                    TokenLeakViolation(
                        code="TOKENIZER_TEMPLATE_MISMATCH",
                        severity="warning",
                        role="sequence",
                        trajectory_index=t_idx,
                        token_indices=[],
                        excerpt=f"mask_fn produced {len(user_ids)} tokens vs expected {len(incremental_ids)}",
                        remediation="Pass the exact HuggingFace tokenizer used by your trainer into LossMaskXRay(HFTokenizerAdapter(tok)).",
                    )
                )

            # Verify non-negative label consistency (labels[i] must equal input_ids[i] or -100)
            corrupt_indices = [
                i for i in range(len(user_labels)) if user_labels[i] != IGNORE_INDEX and user_labels[i] != user_ids[i]
            ]
            if corrupt_indices:
                violations.append(
                    TokenLeakViolation(
                        code="CORRUPT_LABEL_TOKEN_SHIFT",
                        severity="critical",
                        role="sequence",
                        trajectory_index=t_idx,
                        token_indices=corrupt_indices[:16],
                        excerpt=f"{len(corrupt_indices)} unmasked positions have labels[i] != input_ids[i]",
                        remediation=(
                            "Do NOT pre-shift `labels` by 1 when using causal LM trainers (HuggingFace/TRL/Halo "
                            "shift internally). Set `labels[i] = input_ids[i]` for assistant tokens and `-100` elsewhere."
                        ),
                    )
                )

            # Evaluate every role span
            for span_role, start, end in spans:
                s = min(start, aligned_len)
                e = min(end, aligned_len)
                if e <= s:
                    continue
                span_len = e - s
                unmasked_idx = [i for i in range(s, e) if user_labels[i] != IGNORE_INDEX]
                masked_idx = [i for i in range(s, e) if user_labels[i] == IGNORE_INDEX]

                role_stats[span_role]["total"] += span_len
                role_stats[span_role]["unmasked"] += len(unmasked_idx)

                if span_role in ("system", "user", "tool") and unmasked_idx:
                    code_map = {
                        "system": "SYSTEM_TOKEN_LEAKAGE",
                        "user": "USER_TOKEN_LEAKAGE",
                        "tool": "TOOL_OUTPUT_LEAKAGE",
                    }
                    excerpt_str = "".join(decoded[i] for i in unmasked_idx[:24]).replace("\n", "\\n")
                    violations.append(
                        TokenLeakViolation(
                            code=code_map[span_role],
                            severity="critical",
                            role=span_role,
                            trajectory_index=t_idx,
                            token_indices=unmasked_idx,
                            excerpt=excerpt_str[:120],
                            remediation=(
                                f"Set labels[i] = -100 for ALL `{span_role}` role tokens. "
                                "Leaking environment/tool outputs into policy loss causes silent TBDL and hallucinated tool outputs."
                            ),
                        )
                    )
                elif span_role == "assistant_header" and unmasked_idx:
                    excerpt_str = "".join(decoded[i] for i in unmasked_idx[:12]).replace("\n", "\\n")
                    violations.append(
                        TokenLeakViolation(
                            code="ASSISTANT_HEADER_LEAKAGE",
                            severity="warning",
                            role="assistant_header",
                            trajectory_index=t_idx,
                            token_indices=unmasked_idx,
                            excerpt=excerpt_str[:120],
                            remediation="Mask role header delimiters (e.g., `<|im_start|>assistant\\n`) with -100 so loss begins on the first generated token.",
                        )
                    )
                elif span_role == "assistant_eos" and masked_idx and self.require_eos_in_loss:
                    violations.append(
                        TokenLeakViolation(
                            code="MISSING_EOS_IN_LOSS",
                            severity="critical",
                            role="assistant_eos",
                            trajectory_index=t_idx,
                            token_indices=masked_idx,
                            excerpt=f"Turn EOS token `{self.tokenizer.eos_token}` masked as -100",
                            remediation=(
                                f"Unmask `{self.tokenizer.eos_token}` at the end of every assistant turn. "
                                "Masking EOS teaches the policy never to stop generating."
                            ),
                        )
                    )

        def pct(num: int, den: int) -> float:
            return (100.0 * num / den) if den > 0 else 0.0

        sys_leak = pct(role_stats["system"]["unmasked"], role_stats["system"]["total"])
        usr_leak = pct(role_stats["user"]["unmasked"], role_stats["user"]["total"])
        tool_leak = pct(role_stats["tool"]["unmasked"], role_stats["tool"]["total"])
        asst_cov = pct(role_stats["assistant_body"]["unmasked"], role_stats["assistant_body"]["total"])
        eos_cov = pct(role_stats["assistant_eos"]["unmasked"], role_stats["assistant_eos"]["total"])

        if active_loss_tokens == 0:
            violations.append(
                TokenLeakViolation(
                    code="ZERO_ASSISTANT_GRADIENT",
                    severity="critical",
                    role="assistant_body",
                    trajectory_index=0,
                    token_indices=[],
                    excerpt="0 active tokens across all trajectories (100% masked as -100)",
                    remediation="Check your assistant response template delimiter match — zero tokens receive gradients!",
                )
            )
        elif asst_cov < self.min_assistant_coverage_pct:
            violations.append(
                TokenLeakViolation(
                    code="ASSISTANT_UNDERCOVERAGE",
                    severity="critical",
                    role="assistant_body",
                    trajectory_index=0,
                    token_indices=[],
                    excerpt=f"Only {asst_cov:.1f}% of assistant tokens receive gradients (threshold {self.min_assistant_coverage_pct:.1f}%)",
                    remediation="Verify multi-turn assistant spans are not truncated or masked after the first tool turn.",
                )
            )

        has_critical = any(v.severity == "critical" for v in violations)
        passed = (
            not has_critical
            and sys_leak == 0.0
            and usr_leak == 0.0
            and tool_leak == 0.0
            and asst_cov >= self.min_assistant_coverage_pct
            and (not self.require_eos_in_loss or eos_cov == 100.0)
        )

        return LossMaskAuditReport(
            passed=passed,
            tokenizer_name=self.tokenizer.name,
            trajectories_audited=len(trajs),
            total_tokens=total_tokens,
            active_loss_tokens=active_loss_tokens,
            system_leak_pct=sys_leak,
            user_leak_pct=usr_leak,
            tool_leak_pct=tool_leak,
            assistant_coverage_pct=asst_cov,
            eos_coverage_pct=eos_cov,
            boundary_drift_trajectories=boundary_drift_trajectories,
            violations=violations,
            role_token_counts=role_stats,
        )
