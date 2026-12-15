from collections.abc import Iterator
from pathlib import Path

import pytest

from agentbox.export import export
from agentbox.trajectory.io import iter_trajectories, write_jsonl
from agentbox.trajectory.schema import Message, Trajectory
from agentbox.types import FinalStatus


def _trajectory() -> Trajectory:
    return Trajectory(
        task_id="x",
        run_id="offline",
        messages=[Message(role="assistant", content="output")],
        reward=1.0,
        final_status=FinalStatus.SUCCESS,
    )


@pytest.mark.parametrize("extension", [".jsonl", ".jsonl.gz"])
def test_failed_export_leaves_the_previous_dataset_intact(tmp_path: Path, extension: str) -> None:
    destination = tmp_path / f"dataset{extension}"
    write_jsonl([_trajectory()], destination)
    previous = destination.read_bytes()

    def interrupted() -> Iterator[Trajectory]:
        yield _trajectory()
        raise RuntimeError("source disappeared")

    with pytest.raises(RuntimeError, match="source disappeared"):
        export(interrupted(), "chat", destination)

    assert destination.read_bytes() == previous
    assert list(tmp_path.iterdir()) == [destination]


def test_streaming_export_can_read_the_existing_destination(tmp_path: Path) -> None:
    destination = tmp_path / "dataset.jsonl"
    write_jsonl([_trajectory()], destination)

    result = export(iter_trajectories(destination), "chat", destination)

    assert result.rows == 1
    assert '"content": "output"' in destination.read_text()
