import importlib.util
import json
from pathlib import Path
from unittest.mock import Mock

import pytest


def test_rejected_candidate_cannot_export(tmp_path, monkeypatch):
    script = (
        Path(__file__).resolve().parents[1]
        / "scripts/release_candidate.py"
    )
    spec = importlib.util.spec_from_file_location(
        "release_candidate_under_test", script
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    reports = tmp_path / "reports"
    reports.mkdir()
    (reports / "retraining_latest.json").write_text(
        json.dumps({"promoted": False}),
        encoding="utf-8",
    )

    # Existing release files must remain unchanged.
    release = tmp_path / "release"
    release.mkdir()
    manifest = release / "manifest.json"
    original = b'{"existing_champion": true}\n'
    manifest.write_bytes(original)

    exporter = Mock()
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(module.subprocess, "run", exporter)

    with pytest.raises(
        SystemExit,
        match="BLOCKED — The challenger did not pass promotion",
    ):
        module.main()

    exporter.assert_not_called()
    assert manifest.read_bytes() == original
