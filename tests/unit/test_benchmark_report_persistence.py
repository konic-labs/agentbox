import os
from datetime import UTC, datetime
from pathlib import Path

import pytest

from agentbox.benchmark.schema import BenchmarkReport


@pytest.mark.parametrize("ext", ["json", "md"])
def test_report_replacement_preserves_existing_artifact_on_commit_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ext: str
) -> None:
    path = tmp_path / f"report.{ext}"
    path.write_text("last successful report", encoding="utf-8")
    now = datetime.now(UTC)
    report = BenchmarkReport(
        report_id="new",
        suite_id="suite",
        suite_version="1",
        agentbox_version="test",
        started_at=now,
        finished_at=now,
    )
    save = report.save_json if ext == "json" else report.save_markdown

    def deny_replace(src: Path, dest: Path) -> None:
        assert Path(src).parent == path.parent and dest == path
        assert path.read_text(encoding="utf-8") == "last successful report"
        raise PermissionError("replace denied")

    monkeypatch.setattr(os, "replace", deny_replace)
    with pytest.raises(PermissionError, match="replace denied"):
        save(path)
    assert path.read_text(encoding="utf-8") == "last successful report"
    assert list(tmp_path.iterdir()) == [path]
