import json
from types import SimpleNamespace
from unittest.mock import MagicMock

from kestrel.cli import main


def test_preflight_json_is_a_single_parseable_document(monkeypatch, capsys):
    report = SimpleNamespace(passed=True, to_dict=lambda: {"passed": True})
    monkeypatch.setattr("kestrel.cli.run_preflight", MagicMock(return_value=report))
    assert main(["preflight", "--json", "--skip-security"]) == 0
    assert json.loads(capsys.readouterr().out) == {"passed": True}
