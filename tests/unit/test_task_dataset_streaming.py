import json
import tracemalloc
from pathlib import Path

from agentbox.tasks.loader import iter_tasks


def test_dedupe_disabled_does_not_accumulate_task_ids(tmp_path: Path) -> None:
    path = tmp_path / "tasks.jsonl"
    count = 20_000
    row = {"task_id": "repeat", "description": "example task", "verifier": {"type": "pytest"}}
    with path.open("w", encoding="utf-8") as out:
        out.write(json.dumps(row) + "\n")
        for i in range(count):
            out.write(json.dumps({**row, "task_id": f"task-{i}"}) + "\n")
        out.write(json.dumps(row) + "\n")

    tracemalloc.start()
    try:
        assert sum(1 for _ in iter_tasks(path, dedupe=False)) == count + 2
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 1024 * 1024, f"task stream retained {peak} bytes"
