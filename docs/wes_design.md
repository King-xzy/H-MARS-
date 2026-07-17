# WES Design

## Position In H-MARS

The WES layer sits between business warehouse data and robot scheduling computation. It consumes `WarehouseState.orders` and produces executable `Task` and `TaskWave` objects for downstream MRTA, MAPF, MCP tools, LangGraph workflows, simulation, metrics, and reports.

## Order And Task

`Order` is a business demand from WMS-like data. It describes item, shelf, pickup, delivery, priority, deadline, type, and creation time.

`Task` is a robot-executable unit. It carries pickup and delivery targets, payload requirement, priority, deadline, and WES metadata. This module creates one task per order and stores `order_type`, `effective_priority`, `deadline_urgency`, `waiting_compensation`, source order ID, item ID, and shelf ID in `Task.metadata`.

## TaskWave

`TaskWave` is a dispatch batch. Enterprise warehouses usually do not release every order one by one; they group work into waves that can be sent to allocation and planning modules. H-MARS keeps waves explicit so MRTA can compare strategies, operators can inspect workload, and Agent workflows can debate structured candidates.

## Effective Priority

`effective_priority` is deterministic and normalized to `[0.0, 1.0]`:

```text
0.40 * normalized_priority
+ 0.30 * deadline_urgency
+ 0.20 * order_type_boost
+ 0.10 * waiting_compensation
```

The raw priority is assumed to be 1 to 10.

## Deadline Urgency

Deadline urgency grows as the deadline approaches. Expired or due-now orders score `1.0`; very distant deadlines trend toward `0.0`.

## Waiting Compensation

Waiting compensation increases with elapsed time since `created_time`. It prevents normal orders from being permanently starved by urgent orders.

## Wave Strategy

The planner creates waves in this order:

1. `urgent_wave`: urgent order type, high effective priority, or near deadline
2. `fragile_wave`: fragile goods requiring safer downstream path choices
3. `heavy_wave`: heavy goods requiring payload-aware allocation
4. `normal_wave`: remaining tasks

If a bucket exceeds `max_tasks_per_wave`, it is split into deterministic overflow waves. Every wave sorts tasks by effective priority descending and deadline ascending.

## MRTA Integration

The next MRTA module can consume `TaskWave.tasks` directly. Each task already has payload, pickup, delivery, priority, deadline, and metadata needed to score robot suitability.

## LangGraph Agent State

The WES result is a structured dictionary:

```text
tasks: list[Task]
waves: list[TaskWave]
task_summary: dict
wave_summary: dict
```

This shape can become part of a future LangGraph state without requiring agents to parse free-form text.
