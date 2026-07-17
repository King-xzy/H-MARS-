# Traffic Management Design

## Position In H-MARS

Traffic management sits after path planning in the robot scheduling computation layer. It turns planned `RobotPath` objects into safety evidence for downstream traffic control, MCP tools, TrafficSafetyAgent, JudgeAgent, and reports.

## Why Analyze After Path Planning

MAPF reduces conflicts, but enterprise RCS logic still needs richer checks: charger-zone crowding, workstation congestion, narrow aisle usage, deadlock-like waiting patterns, and congestion hotspots. These are plan-level risks, not merely shortest-path outputs.

## Vertex Conflict

A vertex conflict occurs when two or more robots occupy the same cell at the same time.

## Edge Conflict

An edge conflict occurs when two robots swap positions over the same edge at the same time.

## Narrow Aisle Conflict

Narrow aisles are constrained resources. The detector flags simultaneous occupancy and opposite-direction movement inside configured `WarehouseMap.narrow_aisles`.

## Charger Zone Conflict

Charging zones are treated as traffic-sensitive areas. Multiple robots entering the same charger or nearby cell at the same time is reported as a traffic risk. Charging optimization itself is reserved for the next module.

## Workstation Congestion

Workstations and delivery points are monitored for clustering. If several robots gather near the same point at the same time, the plan receives a congestion warning.

## Congestion Pricing

`CongestionPricing` assigns higher costs to frequently occupied cells. It adds extra weights for narrow aisles, charger zones, workstation/delivery areas, and configured congestion zones. Current module computes costs only; future planners can use these prices for rerouting.

## Deadlock Risk

`DeadlockDetector` uses engineering approximations:

- Repeated waits near other robots
- Opposite-direction movement in narrow aisles
- Dense local blocking clusters

It does not claim formal deadlock proof; it provides actionable risk evidence.

## Right Of Way

`RightOfWayManager` scores involved robots by task priority, deadline urgency, urgent order type, assignment score, and waiting compensation proxy. It grants one robot priority and recommends waiting or review actions for others.

## TrafficManager Actions

`TrafficManager` can recommend:

- `priority_pass`
- `wait`
- `reroute`
- `replan`
- `manual_review`

The actions are structured dataclasses and are saved with the traffic analysis result.

## Boundary With Charging

This module detects charger-zone traffic risk. It does not model battery consumption, charging queues, opportunity charging, or charging resource games. Those belong to the next energy and charging module.

## MCP Tool Integration

A future `TrafficManagerTool` can wrap `TrafficService.analyze_plan()` and expose conflicts, congestion pricing, deadlock risks, right-of-way decisions, and recommended actions as structured tool output.

## Agent Evidence

TrafficSafetyAgent and JudgeAgent can use `traffic_conflict_count`, `traffic_severity_score`, `deadlock_risk_count`, `congestion_hotspot_count`, right-of-way decisions, and violations as evidence for supporting, rejecting, or modifying candidate plans.
