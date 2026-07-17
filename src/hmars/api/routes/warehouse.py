"""Warehouse state routes."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from hmars.api.schemas import WarehouseSummaryResponse
from hmars.data.repository import WarehouseRepository

router = APIRouter(prefix="/api/v1/warehouse", tags=["warehouse"])


@router.get("/summary", response_model=WarehouseSummaryResponse)
def warehouse_summary(data_dir: str = Query("data/sample")) -> WarehouseSummaryResponse:
    """Load, validate, and summarize warehouse state."""

    try:
        repository = WarehouseRepository(data_dir)
        state = repository.load_state()
        summary = repository.summarize()
        summary.update(
            {
                "warehouse_map": state.warehouse_map.model_dump(mode="json"),
                "robots": [
                    {
                        "robot_id": robot.robot_id,
                        "position": robot.position.model_dump(mode="json"),
                        "battery": robot.battery,
                        "status": robot.status,
                        "max_payload": robot.max_payload,
                        "available": str(robot.status).lower().endswith("idle"),
                    }
                    for robot in state.robots
                ],
                "orders": [
                    {
                        "order_id": order.order_id,
                        "priority": order.priority,
                        "deadline": order.deadline,
                        "item_id": order.item_id,
                        "pickup_location": order.pickup_location.model_dump(mode="json"),
                        "delivery_location": order.delivery_location.model_dump(mode="json"),
                        "order_type": order.order_type,
                        "status": order.status,
                    }
                    for order in state.orders
                ],
                "chargers": [
                    {
                        "charger_id": charger.charger_id,
                        "position": charger.position.model_dump(mode="json"),
                        "status": charger.status,
                        "charging_rate": charger.charging_rate,
                        "occupied": str(charger.status).lower().endswith("occupied"),
                    }
                    for charger in state.chargers
                ],
                "shelves": [shelf.model_dump(mode="json") for shelf in state.shelves],
            }
        )
        return WarehouseSummaryResponse(
            data_dir=data_dir,
            summary=summary,
            validation_messages=repository.validate(),
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Cannot load warehouse data: {exc}") from exc
