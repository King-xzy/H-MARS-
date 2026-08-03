# H-MARS Module 1 Data Schema

## CSV Tables

`items.csv`: `item_id`, `name`, `category`, `weight`, `fragile`

`shelves.csv`: `shelf_id`, `x`, `y`, `item_ids`

`chargers.csv`: `charger_id`, `x`, `y`, `status`, `occupied_by`, `charging_rate`

`robots.csv`: `robot_id`, `x`, `y`, `battery`, `max_payload`, `current_load`, `status`, `assigned_task_id`, `speed`

`orders.csv`: `order_id`, `item_id`, `shelf_id`, `pickup_x`, `pickup_y`, `delivery_x`, `delivery_y`, `priority`, `deadline`, `weight`, `order_type`, `created_time`

## JSON And Markdown

`map.json` describes a 30x30 grid with obstacles, narrow aisles, workstations, delivery points, charging zones, congestion zones, and metadata.

`events.json` stores exogenous simulation and replanning events. Research
datasets additionally store `event_registration`: workload-relative schedule
policy, scheduled-event hash, and the topology-only seeded target-selection
evidence. Planning consumers receive an event-free projection; only
`SimulationService.EventInjector` reads the complete list at runtime.

`rules.md` stores warehouse rules for the future RuleRAGAgent. The loader extracts Markdown bullet rules without inventing policy text.

## Core Pydantic Models

Core models live in `src/hmars/core/models.py`.

- `WarehouseState` is the full snapshot consumed by later modules.
- `Order` is transformed into `Task` by the WES layer.
- `Robot`, `Charger`, `Shelf`, `Item`, and `WarehouseMap` support allocation and planning.
- `RobotPath`, `Conflict`, `SchedulePlan`, `SimulationResult`, `ReplanResult`, and `DispatchReport` are reserved for algorithms, simulation, agents, and reporting.
- `AgentOpinion` and `ToolCallRecord` reserve structured observability for A2A and MCP-style tool calls.
