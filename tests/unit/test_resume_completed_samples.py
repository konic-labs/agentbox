from pathlib import Path

from agentbox.trajectory.io import completed_samples, iter_trajectories
from agentbox.trajectory.schema import Trajectory
from agentbox.types import FinalStatus


def test_completed_samples_only_counts_readable_trajectories(tmp_path: Path) -> None:
    traj = Trajectory(
        task_id="finished",
        run_id="offline",
        sample_index=2,
        messages=[],
        reward=1.0,
        final_status=FinalStatus.SUCCESS,
    )
    path = tmp_path / "trajs.jsonl"
    path.write_text(
        '{"task_id":"unfinished","sample_index":1}\n'
        "[]\n"
        '{"task_id":"bad-index","sample_index":"unknown"}\n'
        f"{traj.to_json()}\n",
        encoding="utf-8",
    )

    readable = {(t.task_id, t.sample_index) for t in iter_trajectories(path)}
    assert readable == {("finished", 2)}
    assert completed_samples(path) == readable
