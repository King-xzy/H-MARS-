# H-MARS Architecture

H-MARS uses a six-layer architecture for enterprise-grade warehouse scheduling.

## 1. Business Data Layer

Owns orders, robots, shelves, items, maps, chargers, rules, and exception events. Module 1 establishes this layer with Pydantic models and sample data loaders.

## 2. Warehouse Execution Layer

Will generate order waves, convert orders into executable robot tasks, and manage task status transitions for picking and delivery.

## 3. Robot Scheduling Computation Layer

Will implement MRTA, auction allocation, CP-SAT optimization, A*, time-expanded A*, prioritized MAPF, CBS, RHCR, reservation tables, conflict detection, traffic management, battery modeling, charging scheduling, game scoring, and metrics.

## 4. LLM Multi-Agent Collaboration Layer

Will coordinate DispatcherAgent, OrderPriorityAgent, RobotResourceAgent, TrafficSafetyAgent, ChargingResourceAgent, RuleRAGAgent, JudgeAgent, and ReportAgent.

## 5. Simulation And Replanning Layer

Will execute warehouse simulations, inject robot faults, blocked aisles, urgent inserted orders, charger occupation, abnormal battery drops, and trigger dynamic replanning.

## 6. Visualization And Reporting Layer

Will expose FastAPI endpoints, Streamlit dashboards, schedule traces, conflict views, metrics, Agent logs, and dispatch reports.
