import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from agentbox.errors import TaskValidationError
from agentbox.tasks.loader import iter_tasks


def test_parquet_embedded_json_uses_dataset_error_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "tasks.parquet"
    path.touch()
    valid = {"task_id": "good", "description": "example", "verifier": {"type": "pytest"}}
    rows = [{"task": "{"}, {"task": valid}]
    batch = SimpleNamespace(to_pylist=lambda: rows)
    pyarrow = ModuleType("pyarrow")
    parquet = ModuleType("pyarrow.parquet")
    parquet.__dict__["ParquetFile"] = lambda _: SimpleNamespace(iter_batches=lambda **kw: [batch])
    pyarrow.__dict__["parquet"] = parquet
    monkeypatch.setitem(sys.modules, "pyarrow", pyarrow)
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", parquet)

    assert [task.task_id for task in iter_tasks(path)] == ["good"]
    with pytest.raises(TaskValidationError, match="tasks.parquet"):
        list(iter_tasks(path, strict=True))
