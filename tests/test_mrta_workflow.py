"""Tests for Repository to WES to MRTA workflow."""

import json

from hmars.algorithms.task_allocator import TaskAllocator, save_allocation_result
from hmars.data.repository import WarehouseRepository
from hmars.wes.wave_service import WESService


def test_mrta_workflow_and_save(tmp_path) -> None:
    """WES waves should feed MRTA plans and save as JSON."""

    state = WarehouseRepository("data/sample").load_state()
    wes_result = WESService(current_time=0).run(state)
    allocator = TaskAllocator()
    plans = allocator.allocate_waves(wes_result["waves"], state.robots, state.warehouse_map)
    summary = allocator.summarize_plans(plans)
    result = {
        "wave_count": len(wes_result["waves"]),
        "plan_count": len(plans),
        "plans": plans,
        "summary": summary,
    }

    output_path = save_allocation_result(result, output_dir=str(tmp_path))
    with open(output_path, "r", encoding="utf-8") as file:
        saved = json.load(file)

    assert wes_result["waves"]
    assert plans
    assert summary["plan_count"] > 0
    assert saved["plan_count"] == len(plans)
    assert saved["summary"]["best_plan_id"]
