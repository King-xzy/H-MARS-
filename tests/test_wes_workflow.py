"""Tests for the WES service workflow."""

import json

from hmars.data.repository import WarehouseRepository
from hmars.wes.wave_service import WESService, save_wes_result


def test_wes_service_run_and_save(tmp_path) -> None:
    """WES service should produce tasks, waves, summaries, and JSON output."""

    state = WarehouseRepository("data/sample").load_state()
    result = WESService(current_time=10).run(state)

    assert result["tasks"]
    assert result["waves"]
    assert len(result["tasks"]) == len(state.orders)
    assert sum(len(wave.tasks) for wave in result["waves"]) == len(result["tasks"])

    output_path = save_wes_result(result, output_dir=str(tmp_path))
    with open(output_path, "r", encoding="utf-8") as file:
        saved = json.load(file)

    assert saved["task_summary"]["task_count"] == len(state.orders)
    assert saved["wave_summary"]["total_task_count"] == len(state.orders)
