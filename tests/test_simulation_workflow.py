"""Workflow integration tests for simulation."""

from pathlib import Path

from hmars.core.models import SchedulePlan
from hmars.data.repository import WarehouseRepository
from hmars.orchestration.graph_runner import HMARSLangGraphRunner
from hmars.orchestration.workflow import _run_simulation
from hmars.simulation import SimulationService, save_simulation_result


def test_simulation_after_langgraph_best_plan(tmp_path) -> None:
    final_state = HMARSLangGraphRunner(data_dir="data/sample", use_real_llm_if_available=False).run()
    plan = SchedulePlan(**final_state["best_plan"])
    state = WarehouseRepository("data/sample").load_state()
    result = SimulationService().run(state, plan)
    saved = save_simulation_result(result, str(tmp_path))
    workflow_result = _run_simulation("data/sample", final_state)

    assert final_state["best_plan"]
    assert result.frames
    assert Path(saved).exists()
    assert workflow_result["success"] is True
