"""Contract tests for terminal egress and fixed home-parking semantics."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from hmars.core.models import (
    PathStep,
    Position,
    RobotPath,
    RobotTaskSequence,
    TerminalEgressPlan,
)
from hmars.data.loaders import load_warehouse_state
from scripts.research.dataset_factory import (
    DEFAULT_SCALES,
    GENERATOR_VERSION,
    TERMINAL_PARKING_POLICY,
    TERMINAL_PARKING_SEMANTICS_VERSION,
    TOPOLOGY_IDS,
    ScenarioRequest,
    generate_research_dataset,
    validate_research_dataset,
)


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _point(value: dict) -> tuple[int, int]:
    return int(value["x"]), int(value["y"])


def test_robot_task_sequence_terminal_egress_is_optional_and_typed() -> None:
    legacy_payload = {"robot_id": "robot_001", "task_sequence": ["task_001"]}
    legacy = RobotTaskSequence.model_validate(legacy_payload)

    assert legacy.terminal_egress is None
    assert legacy.model_dump()["terminal_egress"] is None

    egress = TerminalEgressPlan(
        egress_id="egress_robot_001_task_001",
        robot_id="robot_001",
        after_task_id="task_001",
        planned_start_time=41,
        planned_end_time=43,
        path=RobotPath(
            robot_id="robot_001",
            path=[
                PathStep(t=41, position=Position(x=8, y=4)),
                PathStep(t=42, position=Position(x=7, y=4)),
                PathStep(t=43, position=Position(x=6, y=4)),
            ],
            distance=2.0,
            estimated_time=2,
        ),
        destination_id="parking_001",
        destination_position=Position(x=6, y=4),
        hold_until=120,
        expected_movement_edges=2,
        expected_energy_consumption=0.4,
        provenance={"terminal_semantics_version": 1},
    )
    sequence = RobotTaskSequence(
        robot_id="robot_001",
        task_sequence=["task_001"],
        terminal_egress=egress,
    )
    restored = RobotTaskSequence.model_validate(sequence.model_dump(mode="json"))

    assert restored.terminal_egress is not None
    assert restored.terminal_egress.destination_type == "parking_bay"
    assert restored.terminal_egress.destination_id == "parking_001"
    assert restored.terminal_egress.path.path[-1].position == Position(x=6, y=4)
    assert restored.terminal_egress.hold_until == 120


@pytest.mark.parametrize("topology_id", TOPOLOGY_IDS)
def test_generated_home_parking_is_legal_unique_and_loaded_into_robot_metadata(
    tmp_path: Path,
    topology_id: str,
) -> None:
    generated = generate_research_dataset(
        tmp_path / topology_id,
        ScenarioRequest(
            topology_id=topology_id,
            profile_id="balanced",
            scale=DEFAULT_SCALES["small"],
            seed=17,
        ),
    )
    map_data = _json(generated.dataset_dir / "map.json")
    definition = _json(generated.scenario_definition_path)
    robot_rows = _csv(generated.dataset_dir / "robots.csv")
    terminal = map_data["metadata"]["terminal_parking"]
    bays = terminal["bays"]
    bay_by_id = {
        str(bay["parking_id"]): _point(bay["position"])
        for bay in bays
    }
    bay_points = set(bay_by_id.values())
    obstacles = {_point(value) for value in map_data["obstacles"]}
    narrow_cells = {
        _point(value)
        for aisle in map_data["narrow_aisles"]
        for value in aisle
    }
    facilities = {
        _point(value)
        for key in ("workstations", "delivery_points", "charging_zones")
        for value in map_data[key]
    }
    congestion = {_point(value) for value in map_data["congestion_zones"]}

    assert terminal["semantics_version"] == TERMINAL_PARKING_SEMANTICS_VERSION
    assert terminal["policy"] == TERMINAL_PARKING_POLICY
    assert definition["terminal_semantics_version"] >= 1
    assert definition["terminal_parking_policy"] == TERMINAL_PARKING_POLICY
    assert definition["generator_version"] == GENERATOR_VERSION
    assert len(bay_by_id) == len(bays) == 16
    assert len(bay_points) == len(bays)
    assert bay_points.isdisjoint(obstacles)
    assert bay_points.isdisjoint(facilities)
    assert bay_points.isdisjoint(narrow_cells)
    assert bay_points.isdisjoint(congestion)
    assert all(int(bay["capacity"]) == 1 for bay in bays)
    assert {
        f"{point[0]},{point[1]}"
        for point in bay_points
    } == set(map_data["metadata"]["resource_capacities"]["parking_bays"])

    home_ids = [row["home_parking_id"] for row in robot_rows]
    assert len(home_ids) == len(set(home_ids)) == len(robot_rows)
    for row in robot_rows:
        robot_point = int(row["x"]), int(row["y"])
        assert robot_point == bay_by_id[row["home_parking_id"]]

    state = load_warehouse_state(str(generated.dataset_dir))
    for robot in state.robots:
        home_parking_id = robot.metadata["home_parking_id"]
        assert (robot.position.x, robot.position.y) == bay_by_id[home_parking_id]

    report = validate_research_dataset(generated.dataset_dir)
    assert report.metrics["terminal_semantics_version"] >= 1
    assert report.metrics["terminal_parking_policy"] == TERMINAL_PARKING_POLICY
    assert report.metrics["terminal_parking_bay_count"] == 16
    assert report.metrics["assigned_home_parking_count"] == len(robot_rows)
    assert report.metrics["terminal_parking_narrow_aisle_overlap_count"] == 0


def test_validator_rejects_tampered_terminal_semantics_and_illegal_bay(
    tmp_path: Path,
) -> None:
    generated = generate_research_dataset(
        tmp_path / "scenario",
        ScenarioRequest(
            topology_id="parallel_standard",
            profile_id="balanced",
            scale=DEFAULT_SCALES["small"],
            seed=7,
        ),
    )
    map_path = generated.dataset_dir / "map.json"
    map_data = _json(map_path)
    map_data["metadata"]["terminal_parking"]["semantics_version"] = 2
    map_data["metadata"]["terminal_parking"]["bays"][0]["position"] = dict(
        map_data["workstations"][0]
    )
    map_path.write_text(
        json.dumps(map_data, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )

    report = validate_research_dataset(generated.dataset_dir, strict=False)

    assert not report.valid
    assert any(
        error.startswith("invalid_terminal_parking_semantics_version")
        for error in report.errors
    )
    assert any(error.startswith("terminal_parking_on_facility") for error in report.errors)
    assert "layout_hash_mismatch" in report.errors
    assert "artifact_hash_mismatch" in report.errors
    assert "dataset_hash_mismatch" in report.errors


def test_validator_rejects_duplicate_robot_home_parking_binding(tmp_path: Path) -> None:
    generated = generate_research_dataset(
        tmp_path / "scenario",
        ScenarioRequest(
            topology_id="dense_narrow",
            profile_id="balanced",
            scale=DEFAULT_SCALES["small"],
            seed=9,
        ),
    )
    robot_path = generated.dataset_dir / "robots.csv"
    robot_rows = _csv(robot_path)
    robot_rows[1]["home_parking_id"] = robot_rows[0]["home_parking_id"]
    _write_csv(robot_path, robot_rows)

    report = validate_research_dataset(generated.dataset_dir, strict=False)

    assert not report.valid
    assert "duplicate_robot_home_parking_bindings" in report.errors
    assert any(
        error.startswith("robot_home_parking_position_mismatch")
        for error in report.errors
    )
    assert "artifact_hash_mismatch" in report.errors
    assert "dataset_hash_mismatch" in report.errors
