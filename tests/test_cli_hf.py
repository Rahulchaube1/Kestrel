import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

from kestrel.cli import main


def test_hf_model_wires_tokenizer_into_preflight(monkeypatch):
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


def test_missing_transformers_has_actionable_error(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "transformers", None)
    run = MagicMock()
    monkeypatch.setattr("kestrel.cli.run_preflight", run)
    assert main(["preflight", "--hf-model", "local-model"]) == 2
    run.assert_not_called()
    assert "kestrel-rl[torch]" in capsys.readouterr().out
