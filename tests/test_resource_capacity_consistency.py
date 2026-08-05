"""Planning/runtime regression tests for the shared capacity schema."""

from __future__ import annotations

import pytest

from hmars.algorithms.hard_constraint_validator import HardConstraintValidator
from hmars.core.enums import RobotStatus
from hmars.core.models import (
    Charger,
    PathStep,
    Position,
    Robot,
    RobotPath,
    ScheduleAssignment,
    SchedulePlan,
    Task,
    WarehouseMap,
    WarehouseState,
)
from hmars.core.resource_capacity import (
    capacity_for,
    normalized_capacity_schema,
    physical_charger_capacity_for,
    resource_capacity_map,
)
from hmars.simulation.resource_capacity import capacity_for as legacy_capacity_for
from hmars.simulation.runtime_conflicts import RuntimeConflictAnalyzer
from hmars.simulation.runtime_reservations import _resource_capacity_map
from hmars.simulation.runtime_state import RuntimeStateStore
from hmars.simulation.schemas import RuntimeRobotState, SimulationFrame


LOCATION = Position(x=2, y=2)


def _map(
    metadata: dict,
    *,
    resource_type: str = "workstation",
) -> WarehouseMap:
    return WarehouseMap(
        width=6,
        height=6,
        obstacles=[],
        narrow_aisles=[],
        workstations=[LOCATION] if resource_type == "workstation" else [],
        delivery_points=[LOCATION] if resource_type == "delivery" else [],
        charging_zones=[LOCATION] if resource_type == "charger" else [],
        congestion_zones=[],
        metadata=metadata,
    )


def _planning_result(
    metadata: dict,
    robot_count: int,
    *,
    resource_type: str = "workstation",
    chargers_override: list[Charger] | None = None,
):
    warehouse_map = _map(metadata, resource_type=resource_type)
    chargers = chargers_override if chargers_override is not None else (
        [Charger(charger_id="charger-1", position=LOCATION)]
        if resource_type == "charger"
        else []
    )
    tasks = [
        Task(
            task_id=f"task-{index}",
            order_id=f"order-{index}",
            pickup_location=LOCATION,
            delivery_location=LOCATION,
            required_payload=1,
            priority=1,
            deadline=10,
        )
        for index in range(robot_count)
    ]
    robots = [
        Robot(
            robot_id=f"robot-{index}",
            position=LOCATION,
            battery=100,
            max_payload=10,
        )
        for index in range(robot_count)
    ]
    assignments = [
        ScheduleAssignment(
            task_id=task.task_id,
            order_id=task.order_id,
            robot_id=robot.robot_id,
            planned_start_time=0,
            planned_end_time=0,
            path=RobotPath(
                robot_id=robot.robot_id,
                path=[PathStep(t=0, position=LOCATION)],
                distance=0,
                estimated_time=0,
            ),
        )
        for task, robot in zip(tasks, robots)
    ]
    return HardConstraintValidator().validate(
        SchedulePlan(
            plan_id=f"planning-{resource_type}-{robot_count}",
            strategy_name="capacity-regression",
            assignments=assignments,
        ),
        {
            "tasks": tasks,
            "robots": robots,
            "warehouse_map": warehouse_map,
            "chargers": chargers,
        },
    )


def _runtime_report(
    metadata: dict,
    robot_count: int,
    *,
    resource_type: str = "workstation",
    chargers_override: list[Charger] | None = None,
):
    warehouse_map = _map(metadata, resource_type=resource_type)
    chargers = chargers_override if chargers_override is not None else (
        [Charger(charger_id="charger-1", position=LOCATION)]
        if resource_type == "charger"
        else []
    )
    robots = [
        RuntimeRobotState(
            robot_id=f"robot-{index}",
            position=LOCATION,
            battery=100,
            status=RobotStatus.BUSY,
            current_task_id=f"task-{index}",
        )
        for index in range(robot_count)
    ]
    return RuntimeConflictAnalyzer(warehouse_map, chargers).analyze(
        [
            SimulationFrame(
                time_step=0,
                robot_states=robots,
                task_states=[],
            )
        ]
    )


@pytest.mark.parametrize(
    "metadata",
    [
        {
            "facility_capacities": {
                "workstations": {"2,2": 3},
            }
        },
        {
            "resource_capacities": {
                "workstation": {"2,2": 3},
            }
        },
        {
            "resource_capacities": {
                "workstations": {"default": 1},
            },
            "facility_capacities": {
                "workstations": {"2,2": 3},
            },
        },
    ],
    ids=("plural-facility", "singular-legacy", "exact-before-default"),
)
def test_planning_and_runtime_apply_the_same_workstation_capacity(
    metadata: dict,
) -> None:
    within_planning = _planning_result(metadata, 3)
    overflow_planning = _planning_result(metadata, 4)
    within_runtime = _runtime_report(metadata, 3)
    overflow_runtime = _runtime_report(metadata, 4)

    assert within_planning.feasible is True
    assert "resource_capacity_conflict" not in {
        item.code for item in within_planning.hard_violations
    }
    assert "resource_capacity_conflict" in {
        item.code for item in overflow_planning.hard_violations
    }
    assert within_runtime.shared_resource_waits == 0
    assert overflow_runtime.shared_resource_waits == 1
    assert overflow_runtime.shared_resource_capacity_overflow_samples == 1


def test_charger_zone_capacity_is_spatial_not_implicit_per_id_capacity() -> None:
    metadata = {
        "facility_capacities": {
            "charging_zones": {"2,2": 3},
        }
    }
    warehouse_map = _map(metadata, resource_type="charger")
    charger = Charger(charger_id="charger-1", position=LOCATION)
    capacities, types = resource_capacity_map(warehouse_map, [charger])
    reservation_capacities, reservation_types = _resource_capacity_map(
        warehouse_map,
        [charger],
    )
    state = WarehouseState(
        warehouse_map=warehouse_map,
        orders=[],
        robots=[],
        shelves=[],
        chargers=[charger],
        items=[],
    )
    store = RuntimeStateStore([], [], warehouse_state=state)

    assert capacity_for(metadata, "charger", (2, 2), 1) == 3
    assert legacy_capacity_for(metadata, "charger", (2, 2), 1) == 3
    assert physical_charger_capacity_for(metadata, (2, 2), 1) == 1
    assert capacities[(2, 2)] == reservation_capacities[(2, 2)] == 3
    assert types[(2, 2)] == reservation_types[(2, 2)] == "charger"
    assert store.charger_state["charger-1"]["capacity"] == 1
    assert _planning_result(metadata, 3, resource_type="charger").feasible is True
    assert "resource_capacity_conflict" in {
        item.code
        for item in _planning_result(
            metadata,
            4,
            resource_type="charger",
        ).hard_violations
    }
    assert _runtime_report(
        metadata,
        3,
        resource_type="charger",
    ).shared_resource_waits == 0
    assert _runtime_report(
        metadata,
        4,
        resource_type="charger",
    ).shared_resource_waits == 1


def test_colocated_physical_chargers_have_one_canonical_summed_capacity() -> None:
    warehouse_map = _map({}, resource_type="charger")
    chargers = [
        Charger(charger_id=charger_id, position=LOCATION)
        for charger_id in ("charger-1", "charger-2")
    ]

    capacities, resource_types = resource_capacity_map(
        warehouse_map,
        chargers,
    )
    reservation_capacities, reservation_types = _resource_capacity_map(
        warehouse_map,
        chargers,
    )
    two_robot_planning = _planning_result(
        {},
        2,
        resource_type="charger",
        chargers_override=chargers,
    )
    one_charger_planning = _planning_result(
        {},
        2,
        resource_type="charger",
        chargers_override=chargers[:1],
    )
    two_robot_runtime = _runtime_report(
        {},
        2,
        resource_type="charger",
        chargers_override=chargers,
    )
    one_charger_runtime = _runtime_report(
        {},
        2,
        resource_type="charger",
        chargers_override=chargers[:1],
    )

    assert capacities[LOCATION.x, LOCATION.y] == 2
    assert reservation_capacities[LOCATION.x, LOCATION.y] == 2
    assert resource_types[LOCATION.x, LOCATION.y] == "charger"
    assert reservation_types[LOCATION.x, LOCATION.y] == "charger"
    assert two_robot_planning.feasible is True
    assert one_charger_planning.feasible is True
    assert two_robot_runtime.shared_resource_waits == 0
    assert one_charger_runtime.shared_resource_waits == 0


def test_runtime_store_enforces_each_physical_charger_identity_capacity() -> None:
    warehouse_map = _map(
        {
            "facility_capacities": {
                "charging_zones": {"2,2": 2},
            }
        },
        resource_type="charger",
    )
    chargers = [
        Charger(charger_id=charger_id, position=LOCATION)
        for charger_id in ("charger-1", "charger-2")
    ]
    store = RuntimeStateStore(
        [],
        [],
        warehouse_state=WarehouseState(
            warehouse_map=warehouse_map,
            orders=[],
            robots=[],
            shelves=[],
            chargers=chargers,
            items=[],
        ),
    )

    assert store.charger_state["charger-1"]["capacity"] == 1
    assert store.charger_state["charger-2"]["capacity"] == 1
    assert store.occupy_charger("charger-1", "r1") is True
    assert store.occupy_charger("charger-1", "r2") is False
    assert store.occupy_charger("charger-2", "r2") is True


def test_explicit_charger_schema_can_raise_per_identity_capacity() -> None:
    metadata = {
        "facility_capacities": {
            "charging_zones": {"2,2": 5},
        },
        "resource_capacities": {
            "chargers": {"2,2": 2},
        },
    }

    assert physical_charger_capacity_for(metadata, (2, 2), 1) == 2


def test_normalized_schema_does_not_relabel_charging_zones_as_chargers() -> None:
    schema = normalized_capacity_schema(
        {
            "facility_capacities": {
                "charging_zones": {"2,2": 3},
                "chargers": {"4,4": 1},
            }
        }
    )

    assert schema["charging_zones"] == {"2,2": 3}
    assert schema["chargers"] == {"4,4": 1}
