# Game Scoring Design

## Position In H-MARS

Game scoring is the deterministic evidence layer before JudgeAgent. It compares multiple analyzed `SchedulePlan` candidates after MRTA, path planning, traffic analysis, and charging analysis.

## Why Compare Multiple Candidates

The best assignment score is not always the best warehouse plan. A plan can be fast but unsafe, short but energy-risky, or urgent-order friendly but unfair to normal orders. H-MARS therefore evaluates candidate tradeoffs together.

## Multi-Objective Utility

`GameScoring` computes a normalized utility from order fulfillment, deadline satisfaction, path efficiency, traffic safety, energy safety, charging efficiency, load balance, rule compliance, replan risk, and violation penalties.

## Objectives

Order fulfillment rewards assigned and path-planned tasks.

Deadline satisfaction uses assignment score, priority, effective priority, and deadline proximity.

Path efficiency rewards shorter distance and lower max path time.

Traffic safety penalizes conflicts, traffic severity, deadlock risk, and narrow aisle issues.

Energy safety penalizes energy risk, infeasible assignments, low-battery robots, and critical robots.

Charging efficiency penalizes charging queues and lightly rewards opportunity charging.

Load balance penalizes overusing a small subset of robots.

Rule compliance currently uses violation count as a placeholder until RAG rule checks arrive.

Replan risk penalizes `replan_required`, `manual_review`, critical traffic, and energy infeasibility.

## Pareto Analysis

`ParetoAnalyzer` extracts positive objectives and marks a plan as dominated if another plan is no worse on every objective and better on at least one.

## Nash-Like Balance

`BalanceAnalyzer` approximates balance by rewarding high objective mean, low objective variance, and avoiding any objective below a minimum threshold.

## MCP Tool Relationship

Future `GameScoringTool` can wrap `GameScoringService.score_plans()` and expose score breakdowns, ranked plans, Pareto fronts, balance analysis, and recommendation evidence.

## JudgeAgent Evidence

JudgeAgent can use `GameScoreBreakdown`, `PlanComparisonResult`, Pareto front IDs, weak objectives, and decision reasons to produce a transparent final dispatch decision.
