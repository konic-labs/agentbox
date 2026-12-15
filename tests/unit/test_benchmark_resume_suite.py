from pathlib import Path

import pytest

from agentbox.benchmark.loader import load_suite, save_suite
from agentbox.benchmark.runner import BenchmarkRunner
from agentbox.benchmark.schema import BenchmarkRunConfig, BenchmarkSuite, BenchmarkSuiteManifest
from agentbox.errors import SuiteIntegrityError
from agentbox.tasks.schema import Task, VerifierSpec


def _suite(description: str = "first version") -> BenchmarkSuite:
    return BenchmarkSuite(
        manifest=BenchmarkSuiteManifest(suite_id="s", name="suite"),
        tasks=[
            Task(task_id="a", description=description, verifier=VerifierSpec(type="pytest")),
            Task(task_id="b", description="extra task", verifier=VerifierSpec(type="pytest")),
        ],
    ).freeze()


async def test_resume_rejects_revised_tasks_before_overwriting_report(tmp_path: Path) -> None:
    config = BenchmarkRunConfig(suite=_suite(), models=[], output_dir=tmp_path)
    await BenchmarkRunner(config).run()
    report_path = tmp_path / "report.json"
    original = report_path.read_bytes()

    config.suite = _suite("updated wording")
    config.resume = True
    with pytest.raises(SuiteIntegrityError, match="resume"):
        await BenchmarkRunner(config).run()
    assert report_path.read_bytes() == original


async def test_snapshot_and_resume_use_the_effective_task_selection(tmp_path: Path) -> None:
    source = save_suite(_suite(), tmp_path / "source")
    suite = load_suite(source)
    suite.tasks = suite.tasks[:1]
    out = tmp_path / "results"
    config = BenchmarkRunConfig(suite=suite, models=[], output_dir=out)
    report = await BenchmarkRunner(config).run()

    snapshot = load_suite(out / "suite_snapshot")
    assert snapshot.task_ids() == ["a"]
    assert snapshot.verify_integrity(strict=True)
    assert report.suite_content_hash == snapshot.manifest.content_hash

    config.resume = True
    resumed = await BenchmarkRunner(config).run()
    assert resumed.suite_content_hash == report.suite_content_hash


async def test_snapshot_round_trips_textual_bytes_declared_as_binary(tmp_path: Path) -> None:
    suite = _suite()
    suite.tasks[0].binary_files["binary.txt"] = "dGV4dA=="
    suite = suite.freeze()

    config = BenchmarkRunConfig(suite=suite, models=[], output_dir=tmp_path)
    await BenchmarkRunner(config).run()

    snapshot = load_suite(tmp_path / "suite_snapshot")
    assert snapshot.tasks[0].binary_files == suite.tasks[0].binary_files
    assert snapshot.verify_integrity(strict=True)
