"""Data loaders for H-MARS sample and future warehouse datasets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, TypeVar

import pandas as pd
from pydantic import ValidationError as PydanticValidationError

from hmars.core.enums import ChargerStatus, EventType, OrderStatus, OrderType, RobotStatus
from hmars.core.exceptions import DataLoadError
from hmars.core.models import (
    Charger,
    Item,
    Order,
    Position,
    Robot,
    Shelf,
    SimulationEvent,
    WarehouseMap,
    WarehouseState,
)

T = TypeVar("T")


def load_items(path: str) -> list[Item]:
    """Load item records from CSV."""

    rows = _read_csv_records(path)
    return [_build_model(Item, _clean_record(row)) for row in rows]


def load_shelves(path: str) -> list[Shelf]:
    """Load shelf records from CSV and split semicolon item IDs."""

    rows = _read_csv_records(path)
    shelves: list[Shelf] = []
    for row in rows:
        record = _clean_record(row)
        shelves.append(
            _build_model(
                Shelf,
                {
                    "shelf_id": record["shelf_id"],
                    "position": {"x": record["x"], "y": record["y"]},
                    "item_ids": _split_semicolon(record.get("item_ids", "")),
                },
            )
        )
    return shelves


def load_chargers(path: str) -> list[Charger]:
    """Load charging pile records from CSV."""

    rows = _read_csv_records(path)
    chargers: list[Charger] = []
    for row in rows:
        record = _clean_record(row)
        chargers.append(
            _build_model(
                Charger,
                {
                    "charger_id": record["charger_id"],
                    "position": {"x": record["x"], "y": record["y"]},
                    "status": _enum_value(record["status"], ChargerStatus),
                    "occupied_by": _none_if_blank(record.get("occupied_by")),
                    "charging_rate": record["charging_rate"],
                },
            )
        )
    return chargers


def load_robots(path: str) -> list[Robot]:
    """Load robot state records from CSV."""

    rows = _read_csv_records(path)
    robots: list[Robot] = []
    for row in rows:
        record = _clean_record(row)
        robots.append(
            _build_model(
                Robot,
                {
                    "robot_id": record["robot_id"],
                    "position": {"x": record["x"], "y": record["y"]},
                    "battery": record["battery"],
                    "max_payload": record["max_payload"],
                    "current_load": record["current_load"],
                    "status": _enum_value(record["status"], RobotStatus),
                    "assigned_task_id": _none_if_blank(record.get("assigned_task_id")),
                    "speed": record["speed"],
                    "metadata": {
                        "source": "sample_csv",
                        **(
                            {"home_parking_id": str(record["home_parking_id"])}
                            if record.get("home_parking_id") is not None
                            else {}
                        ),
                    },
                },
            )
        )
    return robots


def load_orders(path: str) -> list[Order]:
    """Load order records from CSV."""

    rows = _read_csv_records(path)
    orders: list[Order] = []
    for row in rows:
        record = _clean_record(row)
        orders.append(
            _build_model(
                Order,
                {
                    "order_id": record["order_id"],
                    "item_id": record["item_id"],
                    "shelf_id": record["shelf_id"],
                    "pickup_location": {"x": record["pickup_x"], "y": record["pickup_y"]},
                    "delivery_location": {"x": record["delivery_x"], "y": record["delivery_y"]},
                    "priority": record["priority"],
                    "deadline": record["deadline"],
                    "weight": record["weight"],
                    "order_type": _enum_value(record["order_type"], OrderType),
                    "status": _enum_value(record.get("status", OrderStatus.PENDING.value), OrderStatus),
                    "created_time": record["created_time"],
                },
            )
        )
    return orders


def load_map(path: str) -> WarehouseMap:
    """Load warehouse map topology from JSON."""

    data = _read_json(path)
    try:
        data["obstacles"] = [_position_dict(p) for p in data.get("obstacles", [])]
        data["narrow_aisles"] = [
            [_position_dict(p) for p in aisle] for aisle in data.get("narrow_aisles", [])
        ]
        for key in ["workstations", "delivery_points", "charging_zones", "congestion_zones"]:
            data[key] = [_position_dict(p) for p in data.get(key, [])]
        return WarehouseMap(**data)
    except (KeyError, TypeError, PydanticValidationError) as exc:
        raise DataLoadError(f"Invalid warehouse map in {path}: {exc}") from exc


def load_events(path: str) -> list[SimulationEvent]:
    """Load simulation events from JSON."""

    data = _read_json(path)
    raw_events = data.get("events")
    if not isinstance(raw_events, list):
        raise DataLoadError(f"events.json must contain an 'events' list: {path}")
    events: list[SimulationEvent] = []
    for event in raw_events:
        record = dict(event)
        record["event_type"] = _enum_value(record["event_type"], EventType)
        events.append(_build_model(SimulationEvent, record))
    return events


def load_rules(path: str) -> list[str]:
    """Load rule lines from Markdown without inventing rules."""

    rule_path = Path(path)
    if not rule_path.exists():
        raise DataLoadError(f"Rules file not found: {rule_path}")
    try:
        lines = rule_path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise DataLoadError(f"Cannot read rules file {rule_path}: {exc}") from exc
    rules: list[str] = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("- "):
            rules.append(stripped[2:].strip())
        elif stripped and stripped[0].isdigit() and ". " in stripped:
            rules.append(stripped.split(". ", 1)[1].strip())
    return rules


def load_warehouse_state(data_dir: str) -> WarehouseState:
    """Load the complete warehouse state from one data directory."""

    root = Path(data_dir)
    if not root.exists():
        raise DataLoadError(f"Data directory not found: {root}")
    return WarehouseState(
        warehouse_map=load_map(str(root / "map.json")),
        orders=load_orders(str(root / "orders.csv")),
        robots=load_robots(str(root / "robots.csv")),
        shelves=load_shelves(str(root / "shelves.csv")),
        chargers=load_chargers(str(root / "chargers.csv")),
        items=load_items(str(root / "items.csv")),
        events=load_events(str(root / "events.json")),
        rules=load_rules(str(root / "rules.md")),
    )


def _read_csv_records(path: str) -> list[dict[str, Any]]:
    csv_path = Path(path)
    if not csv_path.exists():
        raise DataLoadError(f"CSV file not found: {csv_path}")
    try:
        return pd.read_csv(csv_path, keep_default_na=False).to_dict(orient="records")
    except Exception as exc:
        raise DataLoadError(f"Cannot read CSV file {csv_path}: {exc}") from exc


def _read_json(path: str) -> dict[str, Any]:
    json_path = Path(path)
    if not json_path.exists():
        raise DataLoadError(f"JSON file not found: {json_path}")
    try:
        with json_path.open("r", encoding="utf-8") as file:
            data = json.load(file)
    except (json.JSONDecodeError, OSError) as exc:
        raise DataLoadError(f"Cannot read JSON file {json_path}: {exc}") from exc
    if not isinstance(data, dict):
        raise DataLoadError(f"JSON root must be an object: {json_path}")
    return data


def _clean_record(row: dict[str, Any]) -> dict[str, Any]:
    return {key: _none_if_blank(value) for key, value in row.items()}


def _none_if_blank(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, float) and pd.isna(value):
        return None
    if isinstance(value, str) and value.strip() == "":
        return None
    return value


def _enum_value(value: Any, enum_cls: type) -> str:
    if value is None:
        raise DataLoadError(f"Missing enum value for {enum_cls.__name__}")
    normalized = str(value).strip().lower()
    for member in enum_cls:
        if normalized in {member.value.lower(), member.name.lower()}:
            return member.value
    allowed = ", ".join(member.value for member in enum_cls)
    raise DataLoadError(f"Invalid {enum_cls.__name__} value '{value}', expected one of: {allowed}")


def _split_semicolon(value: Any) -> list[str]:
    if value is None:
        return []
    return [part.strip() for part in str(value).split(";") if part.strip()]


def _position_dict(value: Any) -> dict[str, int]:
    if isinstance(value, Position):
        return value.model_dump()
    if isinstance(value, dict):
        return {"x": int(value["x"]), "y": int(value["y"])}
    if isinstance(value, list | tuple) and len(value) == 2:
        return {"x": int(value[0]), "y": int(value[1])}
    raise DataLoadError(f"Invalid position value: {value}")


def _build_model(model_cls: type[T], data: dict[str, Any]) -> T:
    try:
        return model_cls(**data)
    except PydanticValidationError as exc:
        raise DataLoadError(f"Invalid {model_cls.__name__} data: {data}. Error: {exc}") from exc
