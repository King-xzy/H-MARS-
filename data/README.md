# H-MARS Data Directory

`data/sample` contains the baseline warehouse dataset for module 1. It is intentionally richer than a toy example so later WES, MRTA, MAPF, charging, rule retrieval, simulation, and reporting modules can reuse the same data contract.

Files:

- `items.csv`: item catalog
- `shelves.csv`: shelf positions and stored item IDs
- `chargers.csv`: charging pile state
- `robots.csv`: robot fleet snapshot
- `orders.csv`: incoming order pool
- `map.json`: 30x30 warehouse topology
- `events.json`: exception events for future simulation and replanning
- `rules.md`: warehouse rules used later by RuleRAGAgent
