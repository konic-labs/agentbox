from datetime import UTC, datetime
from pathlib import Path

import pytest
from typer.testing import CliRunner

from agentbox.benchmark.compare import compare_reports
from agentbox.benchmark.schema import BenchmarkReport
from agentbox.cli.main import app
from agentbox.errors import SuiteIntegrityError


def _report(content_hash: str | None) -> BenchmarkReport:
    now = datetime.now(UTC)
    return BenchmarkReport(
        report_id="local",
        suite_id="suite",
        suite_version="1",
        suite_content_hash=content_hash,
        agentbox_version="test",
        started_at=now,
        finished_at=now,
    )


@pytest.mark.parametrize(("old_hash", "new_hash"), [(None, None), ("a", "b"), ("a", None)])
def test_strict_compare_requires_matching_present_hashes(
    old_hash: str | None, new_hash: str | None
) -> None:
    a, b = _report(old_hash), _report(new_hash)

    result = compare_reports(a, b)
    assert not result.hash_match
    assert any("content_hash" in warning for warning in result.warnings)
    with pytest.raises(SuiteIntegrityError, match="content_hash"):
        compare_reports(a, b, require_hash_match=True)


def test_strict_compare_accepts_matching_hashes() -> None:
    assert compare_reports(_report("a"), _report("a"), require_hash_match=True).hash_match


def test_cli_can_gate_on_hash_integrity(tmp_path: Path) -> None:
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    _report("before").save_json(a)
    _report("after").save_json(b)

    runner = CliRunner()
    args = ["--json", "bench", "compare", str(a), str(b)]
    assert runner.invoke(app, args).exit_code == 0
    result = runner.invoke(app, [*args, "--require-hash-match"])
    assert result.exit_code == 2
    assert "content_hash" in result.stderr
