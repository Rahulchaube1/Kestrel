"""CLI tests for --hf-model preflight tokenizer wiring (Issue #2) and JSON safety."""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

from kestrel.cli import main


def test_hf_model_wires_tokenizer_into_preflight(monkeypatch) -> None:
    auto = MagicMock()
    tok = auto.from_pretrained.return_value
    tok.name_or_path = "local-model"
    tok.eos_token = "</s>"
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoTokenizer=auto))
    run = MagicMock(return_value=SimpleNamespace(passed=True, to_dict=lambda: {"passed": True}))
    monkeypatch.setattr("kestrel.cli.run_preflight", run)

    assert main(["preflight", "--hf-model", "local-model", "--json", "--skip-security"]) == 0
    auto.from_pretrained.assert_called_once_with("local-model")
    assert run.call_args.kwargs["tokenizer"]._tok is tok


def test_missing_transformers_has_actionable_error(monkeypatch, capsys) -> None:
    monkeypatch.setitem(sys.modules, "transformers", None)
    run = MagicMock()
    monkeypatch.setattr("kestrel.cli.run_preflight", run)

    assert main(["preflight", "--hf-model", "local-model"]) == 2
    run.assert_not_called()
    assert "kestrel-rl[torch]" in capsys.readouterr().out


def test_missing_transformers_json_mode_stays_valid_json(monkeypatch, capsys) -> None:
    monkeypatch.setitem(sys.modules, "transformers", None)
    run = MagicMock()
    monkeypatch.setattr("kestrel.cli.run_preflight", run)

    assert main(["preflight", "--hf-model", "local-model", "--json"]) == 2
    run.assert_not_called()
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["passed"] is False
    assert "kestrel-rl[torch]" in parsed["error"]
