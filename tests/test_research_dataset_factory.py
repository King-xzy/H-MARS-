"""Tests for deterministic, topology-independent research datasets."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from hmars.data.loaders import load_warehouse_state
from scripts.research.dataset_factory import (
    DEFAULT_SCALES,
    PROFILE_IDS,
    REQUIRED_ARTIFACTS,
    SYNTHETIC_DATA_ORIGIN,
    TOPOLOGY_IDS,
    DatasetValidationError,
    ScenarioRequest,
    ScenarioScale,
    build_scenario_requests,
    generate_dataset_matrix,
    generate_research_dataset,
    validate_research_dataset,
)


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


@pytest.mark.parametrize("topology_id", TOPOLOGY_IDS)
def test_each_topology_is_loadable_connected_and_auditable(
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

    assert generated.validation.valid
    assert validate_research_dataset(generated.dataset_dir).valid
    assert generated.validation.metrics["connected_free_cells"] == generated.validation.metrics["free_cells"]
    assert generated.validation.metrics["unreachable_order_count"] == 0
    assert generated.validation.metrics["minimum_robot_spawn_manhattan_separation"] >= 2
    assert len(generated.layout_hash) == 64
    assert len(generated.dataset_hash) == 64
    assert all((generated.dataset_dir / name).is_file() for name in REQUIRED_ARTIFACTS)
    assert generated.scenario_definition_path.is_file()

    state = load_warehouse_state(str(generated.dataset_dir))
    assert len(state.robots) == 8
    assert len(state.orders) == 40
    assert state.warehouse_map.metadata["layout_id"] == generated.layout_id
    assert state.warehouse_map.metadata["layout_hash"] == generated.layout_hash


def test_five_topologies_have_independent_geometry_and_hashes(tmp_path: Path) -> None:
    generated = [
        generate_research_dataset(
            tmp_path / topology_id,
            ScenarioRequest(
                topology_id=topology_id,
                profile_id="balanced",
                scale=DEFAULT_SCALES["small"],
                seed=4,
            ),
        )
        for topology_id in TOPOLOGY_IDS
    ]

    maps = [_json(item.dataset_dir / "map.json") for item in generated]
    assert len({item.layout_id for item in generated}) == len(TOPOLOGY_IDS)
    assert len({item.layout_hash for item in generated}) == len(TOPOLOGY_IDS)
    assert len(
        {
            json.dumps(map_data["obstacles"], sort_keys=True, separators=(",", ":"))
            for map_data in maps
        }
    ) == len(TOPOLOGY_IDS)
    assert all(map_data["narrow_aisles"] for map_data in maps)
    assert all(map_data["workstations"] for map_data in maps)
    assert all(map_data["delivery_points"] for map_data in maps)
    assert all(map_data["charging_zones"] for map_data in maps)


@pytest.mark.parametrize("profile_id", PROFILE_IDS)
def test_each_load_profile_changes_controlled_input_and_remains_valid(
    tmp_path: Path,
    profile_id: str,
) -> None:
    generated = generate_research_dataset(
        tmp_path / profile_id,
        ScenarioRequest(
            topology_id="parallel_standard",
            profile_id=profile_id,
            scale=DEFAULT_SCALES["small"],
            seed=29,
        ),
    )
    orders = _csv(generated.dataset_dir / "orders.csv")
    robots = _csv(generated.dataset_dir / "robots.csv")

    assert generated.validation.valid
    assert len(orders) == 40
    assert len(robots) == 8
    assert all(1 <= int(row["priority"]) <= 10 for row in orders)
    assert all(int(row["deadline"]) > int(row["created_time"]) for row in orders)
    assert all(0 <= float(row["battery"]) <= 100 for row in robots)


def test_same_request_is_byte_deterministic_but_seed_changes_dataset_hash(
    tmp_path: Path,
) -> None:
    request = ScenarioRequest(
        topology_id="dense_narrow",
        profile_id="mixed_risk",
        scale=DEFAULT_SCALES["medium"],
        seed=108,
        event_regime="standard_dynamic",
    )
    first = generate_research_dataset(tmp_path / "first", request)
    second = generate_research_dataset(tmp_path / "second", request)
    third = generate_research_dataset(
        tmp_path / "third",
        ScenarioRequest(
            topology_id=request.topology_id,
            profile_id=request.profile_id,
            scale=request.scale,
            seed=request.seed + 1,
            event_regime=request.event_regime,
        ),
    )

    assert first.layout_hash == second.layout_hash == third.layout_hash
    assert first.dataset_hash == second.dataset_hash
    assert first.dataset_hash != third.dataset_hash
    for name in (*REQUIRED_ARTIFACTS, "scenario_definition.json"):
        assert (first.dataset_dir / name).read_bytes() == (second.dataset_dir / name).read_bytes()


@pytest.mark.parametrize(
    ("scale_name", "robot_count", "order_count"),
    (("small", 8, 40), ("medium", 12, 60), ("large", 16, 80)),
)
def test_standard_scales_generate_declared_entity_counts(
    tmp_path: Path,
    scale_name: str,
    robot_count: int,
    order_count: int,
) -> None:
    generated = generate_research_dataset(
        tmp_path / scale_name,
        ScenarioRequest(
            topology_id="multi_resource",
            profile_id="energy_pressure",
            scale=DEFAULT_SCALES[scale_name],
            seed=61,
        ),
    )
    definition = _json(generated.scenario_definition_path)

    assert definition["counts"]["robots"] == robot_count
    assert definition["counts"]["orders"] == order_count
    assert generated.validation.metrics["robot_count"] == robot_count
    assert generated.validation.metrics["order_count"] == order_count


def test_pickups_inventory_facilities_and_capacities_are_consistent(tmp_path: Path) -> None:
    generated = generate_research_dataset(
        tmp_path / "scenario",
        ScenarioRequest(
            topology_id="asymmetric_bottleneck",
            profile_id="congestion_pressure",
            scale=DEFAULT_SCALES["large"],
            seed=81,
        ),
    )
    map_data = _json(generated.dataset_dir / "map.json")
    orders = _csv(generated.dataset_dir / "orders.csv")
    shelves = {row["shelf_id"]: row for row in _csv(generated.dataset_dir / "shelves.csv")}
    items = {row["item_id"] for row in _csv(generated.dataset_dir / "items.csv")}
    deliveries = {(row["x"], row["y"]) for row in map_data["delivery_points"]}
    chargers = {(row["x"], row["y"]) for row in map_data["charging_zones"]}

    assert deliveries.isdisjoint(chargers)
    for group_name, group in (
        ("workstations", map_data["workstations"]),
        ("delivery_points", map_data["delivery_points"]),
        ("charging_zones", map_data["charging_zones"]),
    ):
        capacities = map_data["metadata"]["facility_capacities"][group_name]
        runtime_capacities = map_data["metadata"]["resource_capacities"][group_name]
        assert all(capacities[f"{point['x']},{point['y']}"] > 0 for point in group)
        assert runtime_capacities == capacities
    assert map_data["metadata"]["narrow_aisle_capacities"] == {
        str(index): 1
        for index, _ in enumerate(map_data["narrow_aisles"])
    }
    for order in orders:
        shelf = shelves[order["shelf_id"]]
        assert (order["pickup_x"], order["pickup_y"]) == (shelf["x"], shelf["y"])
        assert order["item_id"] in set(shelf["item_ids"].split(";"))
        assert order["item_id"] in items


def test_validator_rejects_obstacle_facility_overlap_and_tampering(tmp_path: Path) -> None:
    generated = generate_research_dataset(
        tmp_path / "scenario",
        ScenarioRequest(
            topology_id="sparse_wide",
            profile_id="balanced",
            scale=DEFAULT_SCALES["small"],
            seed=2,
        ),
    )
    map_path = generated.dataset_dir / "map.json"
    map_data = _json(map_path)
    map_data["obstacles"].append(dict(map_data["charging_zones"][0]))
    map_path.write_text(
        json.dumps(map_data, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )

    report = validate_research_dataset(generated.dataset_dir, strict=False)

    assert not report.valid
    assert any(error.startswith("invalid_facility_position:charging_zones") for error in report.errors)
    assert "artifact_hash_mismatch" in report.errors
    assert "layout_hash_mismatch" in report.errors
    with pytest.raises(DatasetValidationError):
        validate_research_dataset(generated.dataset_dir)


def test_synthetic_origin_is_explicit_and_never_claims_physical_measurement(
    tmp_path: Path,
) -> None:
    generated = generate_research_dataset(
        tmp_path / "scenario",
        ScenarioRequest(
            topology_id="parallel_standard",
            profile_id="deadline_pressure",
            scale=DEFAULT_SCALES["small"],
            seed=6,
        ),
    )
    definition = _json(generated.scenario_definition_path)
    map_data = _json(generated.dataset_dir / "map.json")
    warehouse = _json(generated.dataset_dir / "warehouse.json")

    assert definition["data_origin"] == SYNTHETIC_DATA_ORIGIN
    assert definition["synthetic"] is True
    assert definition["physical_measurement"] is False
    assert "不是对真实仓库的现场测量" in definition["disclosure"]
    assert map_data["metadata"]["physical_measurement"] is False
    assert warehouse["metadata"]["data_origin"] == SYNTHETIC_DATA_ORIGIN


def test_campaign_case_and_matrix_are_composable_without_running_algorithms(
    tmp_path: Path,
) -> None:
    requests = build_scenario_requests(
        topology_ids=("sparse_wide", "multi_resource"),
        profile_ids=("balanced",),
        scales=(ScenarioScale("pilot", 4, 12),),
        seeds=(1, 2),
    )
    generated = generate_dataset_matrix(tmp_path / "matrix", requests)
    cases = [item.campaign_case() for item in generated]

    assert len(requests) == len(generated) == len(cases) == 4
    assert len({case["case_id"] for case in cases}) == 4
    assert all(case["metadata"]["data_origin"] == SYNTHETIC_DATA_ORIGIN for case in cases)
    assert all(len(case["parameters"]["dataset_hash"]) == 64 for case in cases)
    assert all(
        case["parameters"]["terminal_semantics_version"] == 1
        for case in cases
    )
    assert all(
        case["parameters"]["terminal_parking_policy"] == "fixed_home_bay"
        for case in cases
    )
    assert all(Path(case["metadata"]["dataset_path"]).is_dir() for case in cases)


def test_generation_refuses_to_overwrite_existing_dataset(tmp_path: Path) -> None:
    target = tmp_path / "existing"
    target.mkdir()
    (target / "keep.txt").write_text("do not overwrite", encoding="utf-8")
    request = ScenarioRequest(
        topology_id="sparse_wide",
        profile_id="balanced",
        scale=DEFAULT_SCALES["small"],
        seed=1,
    )

    with pytest.raises(FileExistsError, match="must be empty"):
        generate_research_dataset(target, request)
    assert (target / "keep.txt").read_text(encoding="utf-8") == "do not overwrite"
