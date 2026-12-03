#!/usr/bin/env python3
"""Example 05: Catching Silent TBDL (Tool-Output Loss Leakage) in <10ms Before Step 1."""

from __future__ import annotations

from kestrel.preflight import IGNORE_INDEX, BuiltInChatTokenizer, LossMaskXRay


def main() -> None:
    tok = BuiltInChatTokenizer("chatml")

    # Classic real-world agentic RL bug: tool output tokens accidentally left unmasked in `labels`!
    def broken_agent_collator(messages):
        input_ids, labels = [], []
        for m in messages:
            h, b, f = tok.format_message(m["role"], m["content"])
            hi, bi, fi = tok.encode(h), tok.encode(b), tok.encode(f)
            input_ids.extend(hi + bi + fi)
            if m["role"] in ("assistant", "tool"):  # <-- BUG: `tool` MUST be -100!
                labels.extend([IGNORE_INDEX] * len(hi) + bi + fi)
            else:
                labels.extend([IGNORE_INDEX] * (len(hi) + len(bi) + len(fi)))
        return input_ids, labels

    report = LossMaskXRay(tok).audit(mask_fn=broken_agent_collator)
    print(f"Passed: {report.passed}")
    print(f"Tool output token leakage: {report.tool_leak_pct:.2f}% (MUST be 0.00%)")
    for v in report.violations:
        print(f"  [{v.severity.upper()}] {v.code}: {v.excerpt!r}")
        print(f"      Fix: {v.remediation}")


if __name__ == "__main__":
    main()
