# MRTA Design

## Position In H-MARS

MRTA belongs to the robot scheduling computation layer. It consumes WES `TaskWave` objects and robot state from `WarehouseState`, then produces candidate `SchedulePlan` objects for later path planning, MCP tools, agent debate, and reporting.

## TaskWave To SchedulePlan

`TaskWave.tasks` contains executable tasks released by WES. MRTA evaluates each task against available robots and emits `SchedulePlan.assignments`. Each assignment links one task to one robot. In module 3, `ScheduleAssignment.path` remains `None`; path planning is handled by later A*, MAPF, CBS, and RHCR modules.

## nearest_greedy

The nearest greedy strategy sorts tasks by WES effective priority and deadline, then chooses the closest feasible unused robot by Manhattan distance. It is deterministic and easy to explain, but it may miss globally better assignments.

## auction_based

The auction allocator creates one bid for every robot-task pair. A bid is a utility score, not money. Feasible bids are sorted by score, and the allocator accepts the highest bids while enforcing one robot per task and, by default, one task per robot per wave.

## OR-Tools / CP-SAT

`ORToolsAllocator` attempts to import `ortools.sat.python.cp_model`. If available, it creates binary assignment variables, constrains each task to at most one robot, constrains each robot to at most `max_tasks_per_robot`, and maximizes total utility. If OR-Tools is missing or solving fails, it falls back to auction allocation and marks the strategy as `ortools_cp_sat_fallback_auction`.

## game_balanced

The current game-balanced strategy is an initial deterministic approximation. It starts from robot-task score, adds a small energy reserve bonus, applies a small distance balance penalty, and selects the best feasible unused robot. A later game-scoring module will replace this with richer multi-objective bargaining.

## Feasibility Checks

Robot-task feasibility checks include:

- Fault robots are unavailable
- Offline robots are unavailable
- Busy robots are not queued in this module
- Charging robots are reserved
- Payload must satisfy task required payload
- Battery at or below 5% is hard-infeasible
- Battery below the low threshold remains feasible but receives warnings and score penalties

## Score Components

Robot-task score combines:

- `priority_score`
- `deadline_score`
- `distance_score`
- `battery_score`
- `payload_score`
- `order_type_score`
- `penalty`
- `estimated_distance`

These components are stored for explanation, reporting, and future JudgeAgent deliberation.

## Why No Paths Yet

Module 3 only estimates distance using Manhattan distance. It does not generate `RobotPath` because real path planning requires obstacle-aware A*, time-expanded reservations, MAPF conflict handling, CBS, and RHCR replanning. Those are separate modules.

## MAPF Integration

The next path planning module can take a selected `SchedulePlan`, read each `ScheduleAssignment`, then generate paths for the assigned robot-task pairs. The current `path=None` field is the intended insertion point.

## MCP Tool And JudgeAgent Integration

The allocator returns multiple candidate plans with strategy names, metrics, violations, assignment reasons, and total scores. A future `TaskAllocatorTool` can wrap this service, while `JudgeAgent` can compare plan metrics and explanations without parsing free-form logs.
