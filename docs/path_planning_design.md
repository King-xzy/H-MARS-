# Path Planning Design

## Position In H-MARS

Path planning belongs to the robot scheduling computation layer. It follows WES and MRTA: WES creates tasks, MRTA assigns tasks to robots, and path planning fills `ScheduleAssignment.path` with executable `RobotPath` values.

## Why MAPF After MRTA

MRTA decides who should do what. It does not decide how robots physically move. Once several robots are assigned, their routes can collide at vertices or on opposing edges. MAPF adds the time-space reasoning needed to reduce those conflicts.

## A*

`AStarPathPlanner` plans one obstacle-aware grid path using Manhattan distance as the heuristic. It supports robot-to-goal and robot-to-pickup-to-delivery paths. It is the single-agent baseline.

## Time-Expanded A*

`TimeExpandedAStarPlanner` plans in `(x, y, t)` state space. It supports wait actions, avoids reserved vertices and edges, and observes explicit CBS-style constraints.

## Reservation Table

`ReservationTable` records time-space occupancy:

- Vertex reservations: a cell occupied at a time
- Edge reservations: a transition occupied at a time
- Vertex constraints for CBS branches
- Edge constraints for CBS branches

It is the bridge between single-agent planning and multi-agent conflict avoidance.

## Prioritized MAPF

`PrioritizedMAPFPlanner` sorts assignments by task priority, deadline, and allocation score. It plans the first robot with Time-Expanded A*, reserves that path, then plans later robots around prior reservations.

## CBS

`CBSPlanner` implements a bounded conflict-based search framework:

1. Build initial independent paths
2. Detect the first vertex or edge conflict
3. Create child nodes with constraints for each conflicting robot
4. Replan the constrained robot
5. Expand lower-cost nodes first

If the bounded search cannot solve the plan, it falls back to Prioritized MAPF and records the fallback.

## RHCR

`RHCRPlanner` is a runnable rolling-window approximation. It first creates full paths using Prioritized MAPF, then checks each rolling time window for conflicts. Later simulation and traffic modules can replace the local replan section with online replanning.

## Boundary With Traffic Control

This module avoids basic path conflicts. It does not implement traffic pricing, detailed narrow-aisle right-of-way, congestion tolls, deadlock recovery, or charging-aware movement. Those belong to later traffic, energy, and simulation modules.

## MCP Tool Integration

A future `PathPlannerTool` can wrap `PathPlanningService.plan_paths()` and expose `planner_name`, `max_time`, assignment inputs, planned paths, metrics, and violations as structured tool I/O.

## Agent Evidence

TrafficSafetyAgent and JudgeAgent can use path metrics as evidence: path distance, max path time, planned/failed counts, conflict counts, fallback flags, and each `RobotPath` step sequence.
