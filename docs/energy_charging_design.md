# Energy And Charging Design

## Position In H-MARS

Energy and charging analysis belongs to the robot scheduling computation layer. It runs after traffic analysis and provides structured evidence for ChargingResourceAgent, JudgeAgent, future MCP tools, and simulation.

## Why Scheduling Cannot Only Use Distance

A short route may still be unsafe if the assigned robot has low battery, carries heavy payload, passes congested zones, or cannot return to a charger. H-MARS therefore evaluates both travel efficiency and energy feasibility.

## BatteryModel Consumption

`BatteryModel` estimates:

- Base movement consumption from path distance
- Payload consumption from distance and required payload
- Turn penalty from direction changes
- Congestion penalty from `RobotPath.congestion_risk`

If a path is missing, the model falls back to Manhattan distance from robot to pickup to delivery.

## Pre-Task And Post-Task Feasibility

The current module evaluates planned assignment feasibility by estimating post-task remaining battery. If remaining battery is below reserve, the assignment is infeasible.

## Battery Thresholds

- `critical_battery_threshold`: urgent charging risk
- `low_battery_threshold`: robot should avoid risky or long tasks
- `safe_battery_threshold`: target level for safe task continuation
- `reserve_battery`: hard reserve needed after task completion

## ChargingScheduler Priority

Charging priority combines current battery, estimated post-task battery, energy risk level, and task priority proxy. Critical robots and robots that would fall below safe battery are prioritized.

## Opportunity Charging

Opportunity charging recommends short charging for idle or unused robots that are near available chargers and below an opportunity threshold. This reduces future queue pressure without interrupting assigned tasks.

## Charging Resource Game

When chargers are limited, robots compete for charging resources. The current module uses priority ordering and queue recommendations; the later GameScoring module can compare tradeoffs between throughput, safety, and charging fairness.

## Relationship With TrafficService

TrafficService detects charger-zone congestion and traffic risk. ChargingService uses robot states, charger availability, and planned paths to evaluate energy risk. It does not perform traffic rerouting.

## GameScoring Integration

Future GameScoring can use `energy_risk_score`, `charge_now_count`, queue counts, infeasible assignment counts, and remaining battery evidence as objective terms.

## MCP Tool Integration

A future `BatteryModelTool` or `ChargingSchedulerTool` can wrap `ChargingService.analyze_plan()` and expose structured metrics, charging decisions, and violations.

## Agent Evidence

ChargingResourceAgent and JudgeAgent can use robot energy details, high-risk assignments, charging decisions, queue estimates, and opportunity charging recommendations as debate evidence.
