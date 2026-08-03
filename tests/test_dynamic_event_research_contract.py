"""Research contracts for exogenous, pre-registered dynamic events."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

from hmars.agents.dispatcher_agent import DispatcherAgent
from hmars.core.enums import EventType
from hmars.core.models import SchedulePlan, SimulationEvent
from hmars.data.repository import WarehouseRepository
from hmars.llm.schemas import LLMResponse
from hmars.mcp_tools.tool_chain import ToolChainRunner
from hmars.simulation.runtime_state import RuntimeStateStore
from hmars.simulation.simulation_service import SimulationConfig, SimulationService
from scripts.research.dataset_factory import (
    DEFAULT_SCALES,
    ScenarioRequest,
    generate_research_dataset,
    validate_research_dataset,
)


FUTURE_EVENT_SENTINEL = "future-event-must-not-enter-planning"


class _PlanningBoundaryRegistry:
    def __init__(self) -> None:
        self.payloads: dict[str, dict] = {}
        self.state = {
            "warehouse_map": {
                "width": 4,
                "height": 4,
                "obstacles": [],
                "narrow_aisles": [],
                "workstations": [{"x": 3, "y": 3}],
                "delivery_points": [{"x": 3, "y": 2}],
                "charging_zones": [{"x": 0, "y": 3}],
                "congestion_zones": [],
            },
            "orders": [],
            "robots": [],
            "shelves": [],
            "chargers": [],
            "items": [],
            "events": [
                {
                    "event_id": FUTURE_EVENT_SENTINEL,
                    "event_type": "robot_fault",
                    "trigger_time": 99,
                    "target_id": "r-secret",
                    "description": FUTURE_EVENT_SENTINEL,
                    "payload": {"secret": FUTURE_EVENT_SENTINEL},
                }
            ],
            "rules": [],
        }
        self.plan = {
            "plan_id": "candidate_001",
            "strategy_name": "boundary_test",
            "assignments": [],
            "metrics": {
                "hard_constraint_feasible": True,
                "hard_violation_count": 0,
                "canonical_score": 1.0,
                "game_total_score": 1.0,
                "assigned_task_count": 0,
                "unassigned_task_count": 0,
                "assignment_fingerprint": "a" * 64,
            },
        }

    def run_tool(self, name, payload, context=None):
        self.payloads[name] = deepcopy(payload)
        results = {
            "warehouse_state_tool": {
                "state": deepcopy(self.state),
                "summary": {},
            },
            "wes_tool": {"waves": [], "tasks": []},
            "task_allocator_tool": {
                "plans": [deepcopy(self.plan)],
                "summary": {},
            },
            "path_planner_tool": {
                "path_planned_plans": [deepcopy(self.plan)],
                "summary": {},
            },
            "traffic_analysis_tool": {
                "analyzed_plans": [deepcopy(self.plan)],
                "summary": {},
            },
            "charging_scheduler_tool": {
                "analyzed_plans": [deepcopy(self.plan)],
                "summary": {},
            },
            "rule_rag_tool": {
                "checked_plans": [deepcopy(self.plan)],
                "rule_check_results": [],
                "summary": {},
            },
            "game_scoring_tool": {
                "best_plan": deepcopy(self.plan),
                "scored_plans": [deepcopy(self.plan)],
                "summary": {
                    "best_plan_id": self.plan["plan_id"],
                    "best_strategy": self.plan["strategy_name"],
                    "best_score": 1.0,
                },
            },
        }
        return SimpleNamespace(
            success=True,
            error=None,
            result=results[name],
        )

    def list_tools(self):
        return []

    def save_logs(self):
        return "tool-log.json"

    def get_call_logs(self):
        return []


class _CapturingLLMService:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def run_prompt(
        self,
        prompt_name,
        variables,
        response_format="text",
        metadata=None,
    ):
        self.calls.append(
            {
                "prompt_name": prompt_name,
                "variables": deepcopy(variables),
                "metadata": deepcopy(metadata or {}),
            }
        )
        return LLMResponse(
            request_id="boundary-test",
            provider="mock",
            model="boundary-test",
            content=json.dumps(
                {
                    "reason": "Planning boundary verified.",
                    "selected_plan_id": "candidate_001",
                }
            ),
            success=True,
        )


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_future_events_are_absent_from_wes_mrta_mapf_and_agent_inputs() -> None:
    registry = _PlanningBoundaryRegistry()
    chain = ToolChainRunner(registry)
    result = chain.run_full_scheduling_chain(
        data_dir="unused",
        optimization_profile={"save_artifacts": False},
    )

    assert registry.payloads["warehouse_state_tool"]["include_events"] is False
    assert registry.payloads["wes_tool"]["state"]["events"] == []
    assert "events" not in registry.payloads["task_allocator_tool"]
    assert "events" not in registry.payloads["path_planner_tool"]
    for tool_name in (
        "traffic_analysis_tool",
        "charging_scheduler_tool",
        "rule_rag_tool",
        "game_scoring_tool",
    ):
        state = registry.payloads[tool_name].get("state")
        if state is not None:
            assert state["events"] == []
    assert FUTURE_EVENT_SENTINEL not in json.dumps(
        result,
        ensure_ascii=False,
    )
    assert result["planning_boundary"]["future_event_payloads_visible"] is False

    llm = _CapturingLLMService()
    state = {
        "run_id": "boundary-run",
        "data_dir": "unused",
        "user_goal": "schedule without future-event leakage",
        "metadata": {},
        "a2a_opinions": [],
        "a2a_messages": [],
        "graph_events": [],
    }
    DispatcherAgent(llm, registry, chain).run(state)
    assert llm.calls
    assert FUTURE_EVENT_SENTINEL not in json.dumps(
        llm.calls,
        ensure_ascii=False,
    )
    assert FUTURE_EVENT_SENTINEL not in json.dumps(
        state,
        ensure_ascii=False,
    )


def test_dynamic_event_schedule_is_preregistered_and_scale_relative(
    tmp_path: Path,
) -> None:
    small = generate_research_dataset(
        tmp_path / "small",
        ScenarioRequest(
            topology_id="asymmetric_bottleneck",
            profile_id="mixed_risk",
            scale=DEFAULT_SCALES["small"],
            seed=31,
            event_regime="standard_dynamic",
        ),
    )
    large = generate_research_dataset(
        tmp_path / "large",
        ScenarioRequest(
            topology_id="asymmetric_bottleneck",
            profile_id="mixed_risk",
            scale=DEFAULT_SCALES["large"],
            seed=31,
            event_regime="standard_dynamic",
        ),
    )
    small_events = _json(small.dataset_dir / "events.json")
    large_events = _json(large.dataset_dir / "events.json")

    for generated, payload in ((small, small_events), (large, large_events)):
        registration = payload["event_registration"]
        assert registration["schedule_policy"] == "workload_proxy_fraction_v1"
        assert registration["selection_boundary"].startswith(
            "All event times and targets are derived only"
        )
        assert max(
            item["trigger_time"] for item in payload["events"]
        ) <= registration["workload_horizon_proxy"]
        blocked = next(
            item
            for item in payload["events"]
            if item["event_type"] == "aisle_blocked"
        )
        blocked_registration = blocked["payload"]["registration"]
        assert blocked_registration["selection_seed"] == 31
        assert blocked_registration["selection_algorithm"] == (
            "seeded_uniform_choice_v1"
        )
        assert blocked["payload"]["blocked_cells"][0] in (
            blocked_registration["candidate_cells"]
        )
        assert generated.validation.metrics[
            "scheduled_event_count"
        ] == len(payload["events"])
        assert validate_research_dataset(generated.dataset_dir).valid

    assert (
        small_events["event_registration"]["workload_horizon_proxy"]
        < large_events["event_registration"]["workload_horizon_proxy"]
    )
    assert [item["trigger_time"] for item in small_events["events"]] != [
        item["trigger_time"] for item in large_events["events"]
    ]


def test_high_disruption_urgent_order_is_explicit_workstation_handoff(
    tmp_path: Path,
) -> None:
    generated = generate_research_dataset(
        tmp_path / "high",
        ScenarioRequest(
            topology_id="multi_resource",
            profile_id="deadline_pressure",
            scale=DEFAULT_SCALES["small"],
            seed=19,
            event_regime="high_disruption",
        ),
    )
    payload = _json(generated.dataset_dir / "events.json")
    warehouse_map = _json(generated.dataset_dir / "map.json")
    workstations = set(
        (item["x"], item["y"])
        for item in warehouse_map["workstations"]
    )
    urgent = next(
        item
        for item in payload["events"]
        if item["event_type"] == "urgent_order_inserted"
    )

    assert urgent["payload"]["event_subtype"] == "workstation_handoff"
    assert urgent["payload"]["registration"]["task_semantics"] == (
        "shelf_pickup_to_workstation_handoff"
    )
    assert (
        urgent["payload"]["workstation_location"]["x"],
        urgent["payload"]["workstation_location"]["y"],
    ) in workstations
    assert generated.validation.metrics["urgent_event_subtypes"] == [
        "workstation_handoff"
    ]


def test_urgent_runtime_task_defaults_to_workstation_and_direct_delivery_is_explicit() -> None:
    state = WarehouseRepository("data/sample").load_state()
    store = RuntimeStateStore([], [], warehouse_state=state)
    item_id = state.items[0].item_id
    shelf = next(
        candidate
        for candidate in state.shelves
        if item_id in candidate.item_ids
    )

    workstation_event = SimulationEvent(
        event_id="urgent-workstation",
        event_type=EventType.URGENT_ORDER_INSERTED,
        trigger_time=5,
        target_id="urgent_workstation_order",
        description="urgent workstation handoff",
        payload={
            "item_id": item_id,
            "pickup_location": shelf.position.model_dump(mode="json"),
        },
    )
    workstation_task_id = SimulationService._add_urgent_runtime_task(
        state,
        store,
        workstation_event,
        5,
    )
    workstation_task = store.get_task(str(workstation_task_id))
    assert workstation_task is not None
    assert workstation_task.delivery_location in state.warehouse_map.workstations
    assert workstation_task.metadata["event_subtype"] == "workstation_handoff"
    assert workstation_task.metadata["destination_resource_type"] == "workstation"

    invalid_direct_event = SimulationEvent(
        event_id="urgent-direct-invalid",
        event_type=EventType.URGENT_ORDER_INSERTED,
        trigger_time=6,
        target_id="urgent_direct_invalid",
        description="missing explicit direct-delivery destination",
        payload={
            "event_subtype": "direct_delivery",
            "item_id": item_id,
        },
    )
    assert (
        SimulationService._add_urgent_runtime_task(
            state,
            store,
            invalid_direct_event,
            6,
        )
        is None
    )

    direct_event = SimulationEvent(
        event_id="urgent-direct",
        event_type=EventType.URGENT_ORDER_INSERTED,
        trigger_time=7,
        target_id="urgent_direct_order",
        description="explicit direct delivery",
        payload={
            "event_subtype": "direct_delivery",
            "item_id": item_id,
            "delivery_location": (
                state.warehouse_map.delivery_points[0].model_dump(mode="json")
            ),
        },
    )
    direct_task_id = SimulationService._add_urgent_runtime_task(
        state,
        store,
        direct_event,
        7,
    )
    direct_task = store.get_task(str(direct_task_id))
    assert direct_task is not None
    assert direct_task.delivery_location in state.warehouse_map.delivery_points
    assert direct_task.metadata["event_subtype"] == "direct_delivery"
    assert direct_task.metadata["destination_resource_type"] == "delivery_point"


def test_ineffective_blocked_aisle_event_is_retained_without_fake_replan() -> None:
    state = WarehouseRepository("data/sample").load_state()
    state.events = [
        SimulationEvent(
            event_id="ineffective-aisle",
            event_type=EventType.AISLE_BLOCKED,
            trigger_time=2,
            target_id="aisle_cell_0_0",
            description="registered aisle cell outside every future path",
            payload={"blocked_cells": [{"x": 0, "y": 0}]},
        )
    ]
    result = SimulationService(
        SimulationConfig(
            end_time=2,
            enable_event_injection=True,
            enable_replanning=True,
        )
    ).run(
        state,
        SchedulePlan(
            plan_id="empty-plan",
            strategy_name="event-contract",
            assignments=[],
        ),
    )

    exposure = result.event_exposures[0]
    assert exposure["scheduled"] is True
    assert exposure["injected"] is True
    assert exposure["effective"] is False
    assert exposure["affected_robot_ids"] == []
    assert exposure["affected_task_ids"] == []
    assert exposure["replan_triggered"] is False
    assert result.replan_results == []
